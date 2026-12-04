"""
What the maternal and newborn modules share, so that the six modules work as one:

- `MaternalModule`, their base: TLO's parameters for the current period (2010-2014, then 2015 on), and one queue of
  all their events, run in the order of TLO's queue (by day, then in the order scheduled), from whichever of them
  runs first each day; events that TLO's health system schedules for the same day run after it, as in TLO.
- `Table`: TLO's dictionaries of per-person information (`mother_and_newborn_info`, `newborn_care_info`), as arrays.
- The helpers TLO's modules call: whether an intervention can be delivered, the risk of death from several causes,
  the scaling of linear models, and the outcome counter.
"""
import heapq

import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Module
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of

__all__ = ['MaternalModule', 'MaternalHSI', 'Table', 'Events', 'generate_mnh_outcome_counter', 'check_int_deliverable',
           'calculate_risk_of_death_from_causes', 'check_for_risk_of_death_from_cause_maternal',
           'check_for_risk_of_death_from_cause_neonatal', 'scale_linear_model_at_initialisation', 'alive_now', 'pick',
           'randint', 'passes', 'concat', 'equipment']

logger_detail = logging.getLogger('tlo.methods.labour.detail')

OUTCOMES = [
    # Early/abortive outcomes
    'ectopic_unruptured', 'ectopic_ruptured', 'multiple_pregnancy', 'twin_birth', 'placenta_praevia', 'spontaneous_abortion',
    'induced_abortion', 'complicated_spontaneous_abortion', 'complicated_induced_abortion', 'induced_abortion_injury',
    'induced_abortion_sepsis', 'induced_abortion_haemorrhage', 'induced_abortion_other_comp', 'spontaneous_abortion_sepsis',
    'spontaneous_abortion_haemorrhage', 'spontaneous_abortion_other_comp',
    # Antenatal onset outcomes
    'an_anaemia_mild', 'an_anaemia_moderate', 'an_anaemia_severe', 'gest_diab', 'mild_pre_eclamp', 'mild_gest_htn',
    'severe_pre_eclamp', 'eclampsia', 'severe_gest_htn', 'syphilis', 'PROM', 'clinical_chorioamnionitis', 'placental_abruption',
    'mild_mod_antepartum_haemorrhage', 'severe_antepartum_haemorrhage', 'antenatal_stillbirth',
    # Intrapartum/postpartum onset outcomes
    'obstruction_cpd', 'obstruction_malpos_malpres', 'obstruction_other', 'obstructed_labour', 'uterine_rupture',
    'sepsis_intrapartum', 'sepsis_endometritis', 'sepsis_urinary_tract', 'sepsis_skin_soft_tissue', 'sepsis_postnatal',
    'intrapartum_stillbirth', 'early_preterm_labour', 'late_preterm_labour', 'post_term_labour', 'pph_uterine_atony',
    'pph_retained_placenta', 'pph_other', 'primary_postpartum_haemorrhage', 'secondary_postpartum_haemorrhage',
    'vesicovaginal_fistula', 'rectovaginal_fistula', 'pn_anaemia_mild', 'pn_anaemia_moderate', 'pn_anaemia_severe',
    # Newborn outcomes
    'congenital_heart_anomaly', 'limb_or_musculoskeletal_anomaly', 'urogenital_anomaly', 'digestive_anomaly', 'other_anomaly',
    'mild_enceph', 'moderate_enceph', 'severe_enceph', 'respiratory_distress_syndrome', 'not_breathing_at_birth',
    'low_birth_weight', 'macrosomia', 'small_for_gestational_age', 'early_onset_sepsis', 'late_onset_sepsis',
    # Death outcomes
    'direct_mat_death', 'six_week_survivors', 'induced_abortion_m_death', 'spontaneous_abortion_m_death',
    'ectopic_pregnancy_m_death', 'severe_gestational_hypertension_m_death', 'severe_pre_eclampsia_m_death', 'eclampsia_m_death',
    'antepartum_haemorrhage_m_death', 'antenatal_sepsis_m_death', 'intrapartum_sepsis_m_death', 'postpartum_sepsis_m_death',
    'uterine_rupture_m_death', 'postpartum_haemorrhage_m_death', 'secondary_postpartum_haemorrhage_m_death',
    'early_onset_sepsis_n_death', 'late_onset_sepsis_n_death', 'encephalopathy_n_death',
    'neonatal_respiratory_depression_n_death', 'preterm_other_n_death', 'respiratory_distress_syndrome_n_death',
    'congenital_heart_anomaly_n_death', 'limb_or_musculoskeletal_anomaly_n_death', 'urogenital_anomaly_n_death',
    'digestive_anomaly_n_death', 'other_anomaly_n_death',
    # Service coverage outcomes
    'anc0', 'anc1', 'anc2', 'anc3', 'anc4', 'anc5', 'anc6', 'anc7', 'anc8', 'anc8+', 'home_birth_delivery', 'hospital_delivery',
    'health_centre_delivery', 'm_pnc0', 'm_pnc1', 'm_pnc2', 'm_pnc3+', 'n_pnc0', 'n_pnc1', 'n_pnc2', 'n_pnc3+']


def generate_mnh_outcome_counter():
    """ A counter of maternal and newborn outcomes, all zero (TLO's function of the same name) """
    return {'counter': {k: 0 for k in OUTCOMES}, 'outcomes': list(OUTCOMES)}


# --- Arrays and draws

def concat(*arrays):
    return ss.uids(np.concatenate([np.asarray(a, dtype=np.int64) for a in arrays])) if arrays else ss.uids()


def alive_now(sim, uids):
    """ Whether each person is alive, counting those who died today as dead (TLO's `is_alive` after `do_death()`) """
    ppl = sim.people
    return ppl.alive.raw[uids] & (ppl.ti_dead.raw[uids] != sim.ti)


def pick(u, p):
    """ The index each uniform draw picks from probabilities `p` (one list, or one row per draw), as `rng.choice()` """
    p = np.asarray(p, dtype=float)
    cum = np.cumsum(p, axis=-1)
    cum = cum / cum[..., -1:]
    if cum.ndim == 1:
        return np.minimum(np.searchsorted(cum, u, side='right'), len(cum) - 1)
    return np.minimum((u[:, None] >= cum).sum(axis=1), cum.shape[1] - 1)


def randint(u, low, high):
    """ Integers from `low` to `high` (exclusive) from uniform draws, as `rng.randint(low, high)` """
    return (np.asarray(low) + np.floor(u * (np.asarray(high) - np.asarray(low)))).astype(np.int64)


def equipment(hs, *names, pkgs=()):
    """ Item codes of equipment, from descriptions and package names (as Python ints, which `add_equipment()` takes) """
    codes = set(hs.equipment.parse(set(names)))
    for p in pkgs:
        codes |= hs.equipment.from_pkg_names(p)
    return {int(c) for c in codes}


def passes(uids):
    """ Index arrays splitting a batch into passes with each person at most once, in order (TLO runs HSIs one by one) """
    uids = np.asarray(uids)
    if len(uids) == len(np.unique(uids)):
        yield np.arange(len(uids))
        return
    order = np.argsort(uids, kind='stable')
    s = uids[order]
    first = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    rank = np.empty(len(uids), dtype=int)
    rank[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
    for k in range(rank.max() + 1):
        yield np.flatnonzero(rank == k)


class Table:
    """
    Information kept for some people outside the population, as TLO's dictionaries: each field is an array over every
    person (a default, a float for dates in days, or an object array for labels), and `has` says who has an entry
    """
    def __init__(self, **fields):
        self.defaults = fields
        self.n = 0
        self.has = np.zeros(0, dtype=bool)
        for name, default in fields.items():
            setattr(self, name, np.zeros(0, dtype=self.dtype(default)))

    @staticmethod
    def dtype(default):
        if isinstance(default, bool):
            return bool
        if isinstance(default, (int, np.integer)):
            return np.int64
        if isinstance(default, float):
            return float
        return object

    def grow(self, n):
        """ Room for n people """
        if n <= self.n:
            return
        size = max(n, 2 * self.n, 1024)
        self.has = np.concatenate([self.has, np.zeros(size - self.n, dtype=bool)])
        for name, default in self.defaults.items():
            old = getattr(self, name)
            new = np.empty(size - self.n, dtype=self.dtype(default))
            new[:] = default
            setattr(self, name, np.concatenate([old, new]))
        self.n = size

    def reset(self, uids, names=None):
        """ Give these people an entry, with the defaults of these fields (default: all) """
        self.has[uids] = True
        for name in names or self.defaults:
            getattr(self, name)[uids] = self.defaults[name]

    def store(self, uids, name, day):
        """ Store a date for those with an entry (TLO's `store_dalys_in_mni()`) """
        uids = np.asarray(uids, dtype=np.int64)
        getattr(self, name)[uids[self.has[uids]]] = day


# --- The events of the six modules, in TLO's order

class Events:
    """ The maternal modules' events for individuals, as TLO's queue: by day, then in the order they were scheduled """
    def __init__(self):
        self.heap = []
        self.n = 0 # Breaks ties between the entries of one event

    def schedule(self, day, fn, uids=None, queued=0):
        """ Run `fn(uids)` (or `fn()`) on a day; `queued` is its place in TLO's queue (`sim.next_in_queue()`) """
        if uids is not None:
            uids = np.asarray(uids, dtype=np.int64)
            if not len(uids):
                return
            days = np.broadcast_to(np.asarray(day, dtype=np.int64), len(uids))
            for d in np.unique(days):
                heapq.heappush(self.heap, (int(d), queued, self.n, fn, uids[days == d]))
                self.n += 1
        else:
            heapq.heappush(self.heap, (int(day), queued, self.n, fn, None))
            self.n += 1

    def run(self, day, before=np.inf):
        """
        Run every event due before this day, and those due on it queued before a place in the queue, in order; events
        of the same kind one after another run as one batch
        """
        due = lambda: self.heap and (self.heap[0][0] < day or (self.heap[0][0] == day and self.heap[0][1] < before))
        while due():
            _, _, _, fn, uids = heapq.heappop(self.heap)
            if uids is None:
                fn()
                continue
            batch = [uids]
            while due() and self.heap[0][3] == fn and self.heap[0][4] is not None:
                batch.append(heapq.heappop(self.heap)[4])
            fn(ss.uids(np.concatenate(batch)))


class MaternalModule(Module):
    """
    The base of the six maternal and newborn modules: `cp` is TLO's `current_parameters` (each parameter's value for
    2010-2014, then from 2015), and `schedule()` puts an event in their shared queue (kept by PregnancySupervisor)
    """
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name)
        self.current_parameters = {}

    @property
    def cp(self):
        return self.current_parameters

    @property
    def ps(self):
        return self.sim.pregnancysupervisor

    @property
    def events(self):
        """ The queue of all the maternal modules' events """
        return self.sim.__dict__.setdefault('maternal_events', Events())

    def start(self):
        """ The scaling of the linear models, before the first maternal event """
        if self.other('pregnancysupervisor') is not None:
            self.ps.scale_all_models()

    @property
    def mni(self):
        return self.sim.pregnancysupervisor.mother_and_newborn_info

    @property
    def counter(self):
        return self.sim.pregnancysupervisor.mnh_outcome_counter

    @property
    def props(self):
        return props_of(self.sim)

    def update_current_parameter_dictionary(self, list_position):
        """ Each parameter's value for a period: a list's first (2010-2014) or second (2015 on) value (TLO's function of the same name) """
        for key, value in self.pars.items():
            if isinstance(value, list):
                if not value or len(value) == 1 or key in ('interventions_under_analysis', 'all_interventions'):
                    self.cp[key] = value
                else:
                    self.cp[key] = value[list_position]
            elif list_position == 0:
                self.cp[key] = value

    def schedule(self, day, fn, uids=None):
        self.events.schedule(day, fn, uids, queued=self.sim.next_in_queue())

    def run_queued(self, before):
        """ The events of the six modules due today that TLO queued before one of their regular events """
        self.start()
        self.events.run(self.day, before)

    def step(self):
        self.start()
        self.events.run(self.day)

    def finish_step(self):
        """ The events TLO's health system scheduled for today, which TLO runs after it, on the same day """
        super().finish_step()
        self.events.run(self.day)

    def alive(self, uids):
        return alive_now(self.sim, uids)

    def u(self, uids, rng=None):
        return (rng or self.rng).rvs(uids)

    def chance(self, uids, p, rng=None):
        """ Whether each person has an outcome of probability p (an array or a number) """
        return self.u(uids, rng) < p


class MaternalHSI(HSI):
    """
    An HSI of the maternal modules: `run(uids, info)` is called once for each person (in passes, for anyone due twice);
    it may return the index into FOOTPRINTS of the footprint each person used (-1 for none, -2 for the one scheduled),
    as TLO's `apply()` may return another footprint
    """
    def apply(self, uids, info):
        out = None
        for idx in passes(uids):
            r = self.run(ss.uids(uids[idx]), info[idx])
            if r is not None:
                if out is None:
                    out = np.full(len(uids), -2, dtype=np.int64)
                out[idx] = r
        if out is not None: # -2 in run()'s result: the footprint scheduled
            out = np.where(out == -2, self.expected(info), out)
        return out

    def expected(self, info):
        """ The index of the footprint each entry was scheduled with (0, unless an HSI keeps it in `info`) """
        return np.zeros(len(info), dtype=np.int64)

    def run(self, uids, info):
        raise NotImplementedError

    @property
    def location(self):
        """ TLO's `deliv_location`: 'hc' (health centre) at level 1a, else 'hp' (hospital) """
        return 'hc' if self.level == '1a' else 'hp'

    @property
    def merged_level(self):
        """ TLO's ACCEPTED_FACILITY_LEVEL once the HSI is scheduled, with levels 1b and 2 merged as '2' """
        return '2' if self.level in ('1b', '2') else self.level


# --- TLO's helper functions

ANALYSES = {'AntenatalCare_Outpatient': ('alternative_anc_quality', 'anc_availability_probability'),
            'AntenatalCare_Inpatient': ('alternative_ip_anc_quality', 'ip_anc_availability_probability'),
            'AntenatalCare_FollowUp': ('alternative_ip_anc_quality', 'ip_anc_availability_probability'),
            'DeliveryCare_Basic': ('alternative_bemonc_availability', 'bemonc_cons_availability'),
            'DeliveryCare_Neonatal': ('alternative_bemonc_availability', 'bemonc_cons_availability'),
            'DeliveryCare_Comprehensive': ('alternative_cemonc_availability', 'cemonc_cons_availability'),
            'PostnatalCare_Maternal': ('alternative_pnc_quality', 'pnc_availability_probability'),
            'PostnatalCare_Comprehensive': ('alternative_pnc_quality', 'pnc_availability_probability'),
            'PostnatalCare_Neonatal': ('alternative_pnc_quality', 'pnc_availability_probability')} # Whether each treatment is being analysed, and its chance of delivery


def analysis_delivery(self, hsi, uids, name, dx_test):
    """ During an analysis, whether an intervention is delivered to each person; None if there is no analysis """
    ps, la = self.sim.pregnancysupervisor.cp, self.sim.labour.cp
    if ps['interventions_analysis'] and ps['ps_analysis_in_progress'] and name in ps['interventions_under_analysis']:
        out = self.rng.rvs(uids) < ps['intervention_analysis_availability']
        if dx_test is not None: # A test always finds those who have the condition
            test = self.sim.healthsystem.dx_manager.dx_tests[dx_test][0]
            arr = props_of(self.sim)[test.property]
            out &= arr[uids].astype(bool) if test.target_categories is None else np.isin(arr[uids], arr.code(test.target_categories))
        return out
    elif la['la_analysis_in_progress'] or (ps['ps_analysis_in_progress'] and not ps['interventions_under_analysis']):
        params = ps if 'AntenatalCare' in hsi.TREATMENT_ID else la
        active, prob = ANALYSES.get(hsi.TREATMENT_ID, (None, None))
        if active and params[active]:
            return self.rng.rvs(uids) < params[prob]
        # TLO bug (kept to match TLO): interventions of treatments that aren't being analysed are not delivered at all; fix: deliver them as usual
        return np.zeros(len(uids), dtype=bool)
    return None


def scaled_odds(self, model, women, target, **ext):
    """ The intercept that gives a model (of odds, with an intercept of 1) a mean odds of `target` over these women """
    mean = model(self, women, **ext).mean()
    mean = mean / (1.0 - mean)
    return target / mean if (target != 0 and mean != 0 and not np.isnan(mean)) else 1.0


def check_int_deliverable(self, hsi, uids, name=None, q_param=None, cons=None, opt_cons=None, equipment=None, dx_test=None):
    """
    Whether an intervention can be delivered to each person in an HSI: if the health worker would (one draw for each
    of `q_param`), the essential consumables are available, and the diagnostic test (if any) is positive. Equipment
    is recorded for those the worker would treat. During an analysis, delivery has a set chance instead (see `analysis_delivery()`).
    """
    uids = ss.uids(uids)
    n = len(uids)
    override = analysis_delivery(self, hsi, uids, name, dx_test)
    if override is not None:
        return override
    quality = np.ones(n, dtype=bool)
    for v in q_param or []:
        quality &= self.rng.rvs(uids) < v
    if equipment is not None:
        hsi.add_equipment(uids[quality], {int(e) if not isinstance(e, str) else e for e in equipment})
    consumables = np.ones(n, dtype=bool) if cons is None else hsi.get_consumables(uids, cons, opt_cons)
    if cons is None and opt_cons is not None:
        hsi.get_consumables(uids, [], opt_cons)
    test = np.ones(n, dtype=bool) if dx_test is None else np.asarray(hsi.run_dx_test(dx_test, uids), dtype=bool)
    return quality & consumables & test


def log_mni_for_maternal_death(self, uids):
    """ What the mni says about the care of each woman who has died (TLO's function of the same name) """
    if logger_detail.isEnabledFor(logging.INFO):
        mni = self.mni
        for u in uids:
            logger_detail.info(key='death_mni', data={k: bool(getattr(mni, k)[u]) for k in ['didnt_seek_care', 'cons_not_avail', 'comp_not_avail', 'hcw_not_avail']})


def calculate_risk_of_death_from_causes(self, uids, risks, target):
    """
    Who dies of one or more causes, and of which (TLO's function of the same name, for many people at once): the risk
    of death is 1 - prod(1 - risk), and the cause is drawn in proportion to the risks. Returns an object array of
    causes, None for those who survive.
    """
    out = np.full(len(uids), None, dtype=object)
    if not risks or not len(uids):
        return out
    names = list(risks)
    r = np.column_stack([risks[c] for c in names])
    at_risk = (r > 0).any(axis=1) # TLO only draws for those with a cause (with a risk of 0 they can't die anyway)
    dies = at_risk & (self.rng.rvs(uids) < 1.0 - np.prod(1.0 - r, axis=1))
    if dies.any():
        idx = pick(self.rng.rvs(uids)[dies], r[dies] / r[dies].sum(axis=1, keepdims=True))
        out[dies] = np.array(names, dtype=object)[idx]
        counter = self.sim.pregnancysupervisor.mnh_outcome_counter
        for c in out[dies]:
            counter[f'{c}_{target}_death'] += 1
    return out


def check_for_risk_of_death_from_cause_maternal(self, uids, timing):
    """
    Who dies of the complications they have, and of which, at a point in pregnancy, labour or after (timing
    'antenatal', 'intrapartum' or 'postnatal'), with risks by the module asking (TLO's function of the same name)
    """
    uids = ss.uids(uids)
    sim = self.sim
    p = props_of(sim)
    mni = self.mni
    ps_htn, pn_htn = p['ps_htn_disorders'], p['pn_htn_disorders']
    post = timing == 'postnatal'
    spe = mni.new_onset_spe[uids] & ((ps_htn[uids] == ps_htn.code('severe_pre_eclamp')) if not post else (pn_htn[uids] == pn_htn.code('severe_pre_eclamp')))
    ec = (ps_htn[uids] == ps_htn.code('eclampsia')) if not post else (pn_htn[uids] == pn_htn.code('eclampsia'))
    none = lambda arr: arr[uids] != arr.code('none')
    has = { # The causes each woman is at risk of, in TLO's order
        'severe_pre_eclampsia': spe,
        'eclampsia': ec,
        'antepartum_haemorrhage': (none(p['ps_antepartum_haemorrhage']) & (not post)) | (none(p['la_antepartum_haem']) & (timing == 'intrapartum')),
        'antenatal_sepsis': p['ps_chorioamnionitis'][uids] & (not post),
        'intrapartum_sepsis': p['la_sepsis'][uids] & (timing == 'intrapartum'),
        'postpartum_sepsis': (p['la_sepsis_pp'][uids] | p['pn_sepsis_late_postpartum'][uids]) & post,
        'uterine_rupture': p['la_uterine_rupture'][uids] & (timing == 'intrapartum'),
        'postpartum_haemorrhage': p['la_postpartum_haem'][uids] & post,
        'secondary_postpartum_haemorrhage': p['pn_postpartum_haem_secondary'][uids] & post,
    }
    rr_anaemia = sim.labour.cp['rr_death_from_haem_with_anaemia']
    anaemic = lambda name: np.where(none(p[name]), rr_anaemia, 1.0)
    name = type(self).__name__
    if name == 'Labour': # TLO counts chorioamnionitis as intrapartum sepsis in labour
        has['antenatal_sepsis'] = has['antenatal_sepsis'] | has.pop('intrapartum_sepsis')
    risks = {}
    for cause, mask in has.items():
        if not mask.any():
            continue
        if name == 'PregnancySupervisor':
            r = np.full(len(uids), self.cp[f'prob_{cause}_death'])
            if cause == 'antepartum_haemorrhage':
                r *= anaemic('ps_anaemia_in_pregnancy')
        elif name == 'Labour':
            if cause == 'antenatal_sepsis':
                cause = 'intrapartum_sepsis'
            ext = dict(received_blood_transfusion=mni.received_blood_transfusion[uids], mode_of_delivery=mni.mode_of_delivery[uids],
                       chorio_in_preg=mni.chorio_in_preg[uids])
            if cause == 'secondary_postpartum_haemorrhage':
                r = self.la_linear_models['postpartum_haemorrhage_death'](self, uids, **ext) * anaemic('pn_anaemia_following_pregnancy')
            else:
                r = self.la_linear_models[f'{cause}_death'](self, uids, **ext)
                if cause == 'postpartum_haemorrhage':
                    r = r * anaemic('pn_anaemia_following_pregnancy')
                elif cause == 'antepartum_haemorrhage':
                    r = r * anaemic('ps_anaemia_in_pregnancy')
        else: # PostnatalSupervisor
            r = np.full(len(uids), self.cp[f'cfr_{cause}'])
            if cause == 'secondary_postpartum_haemorrhage':
                r *= anaemic('pn_anaemia_following_pregnancy')
        risks[cause] = np.where(mask, r, 0.0)
    return calculate_risk_of_death_from_causes(self, uids, risks, target='m')


ANOMALIES = {'congenital_heart_anomaly': 1, 'limb_or_musculoskeletal_anomaly': 2, 'urogenital_anomaly': 4,
             'digestive_anomaly': 8, 'other_anomaly': 16} # Their bits in nb_congenital_anomaly


def check_for_risk_of_death_from_cause_neonatal(self, uids):
    """ Which newborns die of the complications they have, and of which (TLO's function of the same name) """
    uids = ss.uids(uids)
    p = props_of(self.sim)
    week_one = ~self.nci.passed_through_week_one[uids]
    enceph = p['nb_encephalopathy'][uids] != p['nb_encephalopathy'].code('none')
    rds = p['nb_preterm_respiratory_distress'][uids]
    has = {
        'early_onset_sepsis': p['nb_early_onset_neonatal_sepsis'][uids] | p['pn_sepsis_early_neonatal'][uids],
        'late_onset_sepsis': p['pn_sepsis_late_neonatal'][uids],
        'encephalopathy': week_one & enceph,
        'neonatal_respiratory_depression': week_one & p['nb_not_breathing_at_birth'][uids] & ~enceph & ~rds,
        'preterm_other': week_one & (p['nb_early_preterm'][uids] | p['nb_late_preterm'][uids]),
        'respiratory_distress_syndrome': week_one & rds,
    }
    anomaly = p['nb_congenital_anomaly'][uids]
    for cause, bit in ANOMALIES.items():
        has[cause] = week_one & ((anomaly & bit) != 0)
    risks = {}
    for cause, mask in has.items():
        if mask.any():
            lm = self.nb_linear_models.get(f'{cause}_death')
            r = lm(self, uids) if lm is not None else np.full(len(uids), self.cp[f'cfr_{cause}'])
            risks[cause] = np.where(mask, r, 0.0)
    return calculate_risk_of_death_from_causes(self, uids, risks, target='n')


def scale_linear_model_at_initialisation(self, model, parameter_key):
    """
    Scale the intercept of a linear model so that its mean over the women aged 15-49 is the target rate in its
    parameter (TLO's function of the same name)
    """
    d = self.sim.demography
    alive = self.sim.people.alive.uids
    women = alive[self.sim.people.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]
    cp = self.cp
    ext = dict(year=self.date.year, mode_of_delivery=np.full(len(women), False), delivery_setting=np.full(len(women), 'none', dtype=object))

    def scaled(target, logistic):
        mean = model(self, women, **ext).mean()
        if logistic:
            mean = mean / (1.0 - mean)
        return 1.0 * (target / mean) if (target != 0 and mean != 0 and not np.isnan(mean)) else 1.0

    target = cp[parameter_key]
    if parameter_key not in ('prob_spontaneous_abortion_per_month', 'baseline_prob_early_labour_onset'):
        cp[parameter_key] = 1
        cp[parameter_key] = scaled(target, 'odds' in parameter_key)
    else: # These models' intercepts are by gestational age (see pregnancy_supervisor_lm.py)
        cp[parameter_key] = [1] * len(target)
        cp[parameter_key] = [scaled(item, False) for item in target]
