"""
Childhood diarrhoea (as TLO's `tlo.methods.diarrhoea`): episodes caused by one of ten pathogens, each watery or bloody,
with or without dehydration, lasting days to weeks, ending in recovery or death; treatment with zinc, oral or IV fluids
and antibiotics can prevent the death and end the episode sooner.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import DAYS_IN_YEAR, Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.symptommanager import Symptom

__all__ = ['Diarrhoea']

logger = logging.getLogger('tlo.methods.diarrhoea')
logger.setLevel(logging.INFO)

PATHOGENS = ['rotavirus', 'shigella', 'adenovirus', 'cryptosporidium', 'campylobacter', 'ETEC', 'sapovirus', 'norovirus', 'astrovirus', 'tEPEC']
DEHYDRATION = ['none', 'some', 'severe']


def first_outcome(probs, u):
    """ For each row of independent, mutually exclusive chances (scaled down if they add to more than 1), the index of the outcome a uniform draw `u` gives, or -1 for none (TLO's `sample_outcome()`) """
    total = probs.sum(axis=1, keepdims=True)
    probs = np.where(total >= 1.0, probs / total, probs)
    hit = np.cumsum(probs, axis=1) > u[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)


def one_by_one(uids, fn):
    """
    Call `fn(uids, rows)` for the first entry of each person, then for the next entry of those with more, and so on, so
    that someone with several entries of an HSI on one day is seen once for each, one after another (as TLO's HSIs,
    one per person); returns the masks `fn` returns (e.g. blank footprints), combined
    """
    out = np.zeros(len(uids), bool)
    rows = np.arange(len(uids))
    while len(rows):
        first = rows[np.unique(uids[rows], return_index=True)[1]]
        res = fn(ss.uids(uids[first]), first)
        if res is not None:
            out[first] = res
        rows = np.setdiff1d(rows, first)
    return out


class Diarrhoea(Module):
    """ Diarrhoea in children under 5, by pathogen """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Hiv', 'Lifestyle', 'NewbornOutcomes', 'SymptomManager', 'Wasting'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    ADDITIONAL_DEPENDENCIES = {'Alri', 'Epi', 'Stunting'}
    CAUSES_OF_DEATH = {f'Diarrhoea_{path}': Cause('Childhood Diarrhoea', 'Diarrheal diseases') for path in PATHOGENS}
    CAUSES_OF_DISABILITY = {'Diarrhoea': Cause('Childhood Diarrhoea', 'Diarrheal diseases')}
    SYMPTOMS = [Symptom(s) for s in ['diarrhoea', 'fever', 'vomiting']] # Generic symptoms, whose definitions the SymptomManager keeps; declared so that this module can cause them

    def __init__(self, name='diarrhoea', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_Diarrhoea', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('gi_has_diarrhoea'),
            ss.CatArr('gi_pathogen', PATHOGENS),
            ss.CatArr('gi_type', ['watery', 'bloody']),
            ss.CatArr('gi_dehydration', DEHYDRATION),
            ss.BoolArr('persistent_diarrhoea_status'),
            ss.IntArr('gi_number_of_episodes', default=0),
            ss.FloatArr('gi_date_of_onset'),
            ss.FloatArr('gi_scheduled_date_recovery'),
            ss.FloatArr('gi_scheduled_date_death'),
            ss.FloatArr('gi_date_end_of_last_episode'),
            ss.FloatArr('gi_treatment_date'),
            ss.FloatArr('ti_onset', label='Day of a scheduled onset (TLO: DiarrhoeaIncidentCase)'),
            ss.IntArr('ti_onset_pathogen', default=-1, label='The pathogen of the scheduled onset'),
            ss.FloatArr('ti_cure', label='Day of a scheduled cure (TLO: DiarrhoeaCureEvent)'),
        )
        self.rng = ss.random(name='diarrhoea')
        self.rng_draw = ss.random(name='diarrhoea_draws') # Pathogens and days
        self.unreported_dalys = [] # (uids, days * weight) of the episodes ended, until HealthBurden asks for them
        self.outpatient = HSI_Diarrhoea_Treatment_Outpatient(self)
        self.inpatient = HSI_Diarrhoea_Treatment_Inpatient(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        self.props = props_of(self.sim)
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = {d: hb.get_daly_weight(c) for d, c in [('none', 32), ('some', 35), ('severe', 34)]}
        code = self.sim.healthsystem.get_item_code_from_item_name
        ors = code('ORS, sachet')
        self.cons = dict(ORS={ors: 2}, Treatment_Severe_Dehydration={ors: 2, code('Giving set iv administration + needle 15 drops/ml_each_CMST'): 1,
                                                                     code("ringer's lactate (Hartmann's solution), 1000 ml_12_IDA"): 1000},
                         Zinc=code('Zinc, tablet, 20 mg'),
                         Antibiotics_for_Dysentery={code('Ciprofloxacin 250mg_100_CMST'): 1680, code('Paracetamol syrup 120mg/5ml_0.0119047619047619_CMST'): 70})
        self.sim.healthsystem.dx_manager.register_dx_test(imci_severe_dehydration_visual_inspection=DxTest(
            property='gi_dehydration', target_categories=['severe'], sensitivity=p.sensitivity_severe_dehydration_visual_inspection,
            specificity=p.specificity_severe_dehydration_visual_inspection))

        # The incidence of each pathogen, scaled so that its mean among 0-year-olds at the start is the base rate (TLO's `Models`)
        alive = self.sim.people.alive.uids
        babies = alive[self.sim.demography.age_years[alive] == 0]
        rr = self.incidence_rr(babies)
        mean = rr.mean() if len(babies) else np.nan
        self.base_rates = np.array([p[f'base_inc_rate_diarrhoea_by_{path}'] for path in PATHOGENS]) # [pathogen, age group]
        self.intercepts = np.array([target / (target * mean) if (target != 0 and mean > 0) else 1.0 for target in self.base_rates[:, 0]])
        self.regular(self.poll, months=int(p.main_polling_frequency))
        return

    def incidence_rr(self, uids):
        """ The effect of everything but age on the incidence of every pathogen (TLO's linear model, without age) """
        p, props = self.pars, self.props
        age = self.sim.people.age[uids]
        rr = np.where(~props['li_no_access_handwashing'][uids], p.rr_diarrhoea_HHhandwashing, 1.0)
        rr *= np.where(~props['li_no_clean_drinking_water'][uids], p.rr_diarrhoea_clean_water, 1.0)
        rr *= np.where(~props['li_unimproved_sanitation'][uids], p.rr_diarrhoea_improved_sanitation, 1.0)
        rr *= np.where(self.untreated_hiv(uids, art='not'), p.rr_diarrhoea_untreated_HIV, 1.0)
        rr *= np.where(self.sam(uids), p.rr_diarrhoea_SAM, 1.0)
        bf = props['nb_breastfeeding_status']
        status = bf[uids]
        rr *= np.where((status == bf.code('none')) & (age < 0.5), p['rr_diarrhoea_exclusive_vs_no_breastfeeding_<6mo'], 1.0)
        rr *= np.where((status == bf.code('non_exclusive')) & (age < 0.5), p['rr_diarrhoea_exclusive_vs_partial_breastfeeding_<6mo'], 1.0)
        rr *= np.where((status == bf.code('none')) & (age > 0.5) & (age < 1), p.rr_diarrhoea_any_vs_no_breastfeeding_6_11mo, 1.0)
        return rr

    def untreated_hiv(self, uids, art='on_VL_suppressed'):
        """ HIV positive and (by default) not virally suppressed; with `art='not'`, not on ART """
        props = self.props
        on = props['hv_art'][uids] == props['hv_art'].code(art)
        return props['hv_inf'][uids] & (on if art == 'not' else ~on)

    def sam(self, uids):
        am = self.props['un_clinical_acute_malnutrition']
        return am[uids] == am.code('SAM')

    def step(self):
        self.onsets()
        self.ends()
        return

    def poll(self):
        """ TLO's `DiarrhoeaPollingEvent`: who will have an episode of which pathogen in the next 3 months, onset on a random day """
        p = self.pars
        alive = self.sim.people.alive.uids
        sm = self.sim.symptommanager
        end = self.gi_date_end_of_last_episode[alive]
        ok = (self.sim.demography.age_years[alive] < 5) & ~self.gi_has_diarrhoea[alive] & ((end < self.day) | np.isnan(end)) & ~sm.has(alive, 'diarrhoea')
        uids = alive[ok]
        n_days = self.days_from_now(months=int(p.main_polling_frequency)) - self.day
        years = self.sim.demography.age_years[uids]
        age_effect = np.where(years == 0, 0, np.where(years == 1, 1, 2))
        inc = self.intercepts[None, :] * self.base_rates[:, age_effect].T * np.where(years > 4, 0.0, self.incidence_rr(uids))[:, None]
        probs = 1 - np.exp(-inc * n_days / DAYS_IN_YEAR)
        which = first_outcome(probs, self.rng.rvs(uids))
        new = uids[which >= 0]
        self.ti_onset_pathogen[new] = which[which >= 0]
        self.ti_onset[new] = self.day + np.floor(self.rng_draw.rvs(new) * (n_days - 1)) # TLO's random_date(), to the day before the next poll

    def onsets(self):
        """ TLO's `DiarrhoeaIncidentCase`: the type, dehydration, duration and outcome of each new episode, and its symptoms """
        p = self.pars
        uids = (self.ti_onset == self.day).uids
        if not len(uids):
            return
        path = self.ti_onset_pathogen[uids]
        self.ti_onset[uids] = np.nan
        young = self.sim.demography.age_years[uids] < 5 # TLO: no episode for a child who has turned 5 since the poll
        uids, path = uids[young], path[young]
        if not len(uids):
            return
        props = self.props
        age = self.sim.people.age[uids]
        years = self.sim.demography.age_years[uids]
        hiv = self.untreated_hiv(uids)
        sam = self.sam(uids)
        par = lambda name: np.array([p[f'{name}_{x}'] for x in PATHOGENS])[path]
        rng = lambda: self.rng.rvs(uids)

        # Duration: acute, prolonged, or (of those prolonged) persistent
        haz = props['un_HAZ_category']
        persistent_if_prolonged = p.prob_prolonged_to_persistent_diarr * np.where(age > 0.5, p['rr_bec_persistent_age>6mo'], 1.0)
        persistent_if_prolonged *= np.where(haz[uids] == haz.code('HAZ<-3'), p.rr_bec_persistent_stunted, 1.0) * np.where(sam, p.rr_bec_persistent_SAM, 1.0) * np.where(hiv, p.rr_bec_persistent_HIV, 1.0)
        prolonged = rng() < par('prob_prolonged_diarr')
        persistent = prolonged & (rng() < persistent_if_prolonged)
        lo = np.where(persistent, p.min_dur_persistent, np.where(prolonged, p.min_dur_prolonged, p.min_dur_acute))
        hi = np.where(persistent, p.max_dur_persistent, np.where(prolonged, p.min_dur_persistent, p.min_dur_prolonged))
        duration = (lo + np.floor(self.rng_draw.rvs(uids) * (hi - lo))).astype(int)

        bloody = rng() >= par('proportion_AWD_in')
        rota = (path == PATHOGENS.index('rotavirus')) & props['va_rota_all_doses'][uids]
        rr_severe = np.where(rota, np.where(years < 1, p.rr_severe_dehydration_due_to_rotavirus_with_R1_under1yo, p.rr_severe_dehydration_due_to_rotavirus_with_R1_over1yo),
                             p.relative_prob_severe_dehydration_no_vaccine)
        dehydrated = rng() < par('prob_dehydration_by')
        severe = dehydrated & (rng() < p.probability_of_severe_dehydration_if_some_dehydration * rr_severe)
        dehydration = np.where(severe, 2, np.where(dehydrated, 1, 0))
        long = duration >= p.persistent_diarrhoea_threshold_days
        outcome = self.day + duration
        dies = rng() < self.prob_death(path, bloody, long, dehydration, age, props['ri_current_infection_status'][uids], hiv, sam)

        self.gi_has_diarrhoea[uids] = True
        self.gi_pathogen[uids] = path
        self.gi_type[uids] = bloody.astype(int)
        self.gi_dehydration[uids] = dehydration
        self.persistent_diarrhoea_status[uids] = long
        self.gi_date_of_onset[uids] = self.day
        self.gi_date_end_of_last_episode[uids] = outcome + int(p.days_between_treatment_and_cure)
        self.gi_scheduled_date_recovery[uids] = np.where(dies, np.nan, outcome)
        self.gi_scheduled_date_death[uids] = np.where(dies, outcome, np.nan)
        self.gi_treatment_date[uids] = np.nan
        sm = self.sim.symptommanager
        sm.change_symptom(uids, 'diarrhoea', '+', self)
        for s in ['fever', 'vomiting']:
            has = rng() < par(f'prob_{s}_by')
            sm.change_symptom(uids[has], s, '+', self)
        if logger.isEnabledFor(logging.INFO):
            start = self.sim.t.start.to_pandas()
            for i, uid in enumerate(uids):
                logger.info(key='incident_case', description='each incicdent case of diarrhoea',
                            data={'person_id': int(uid), 'age_years': int(years[i]), 'pathogen': PATHOGENS[path[i]], 'type': ['watery', 'bloody'][int(bloody[i])],
                                  'dehydration': DEHYDRATION[dehydration[i]], 'duration_longer_than_13days': bool(long[i]),
                                  'date_of_outcome': start + pd.Timedelta(days=int(outcome[i])), 'will_die': bool(dies[i])})
        self.gi_number_of_episodes[uids] = self.gi_number_of_episodes[uids] + 1

    def prob_death(self, path, bloody, long, dehydration, age, alri, hiv, sam):
        """ The chance an episode is lethal (TLO's `Models.prob_death()`), for arrays of each argument """
        p = self.pars
        risk = np.full(len(path), p.case_fatality_rate_AWD * p.adjustment_factor_on_cfr)
        risk *= np.where(bloody, p.rr_diarr_death_bloody, 1.0)
        risk *= np.where(path == PATHOGENS.index('cryptosporidium'), p.rr_diarr_death_cryptosporidium, np.where(path == PATHOGENS.index('shigella'), p.rr_diarr_death_shigella, 1.0))
        risk *= np.where(long, p.rr_diarr_death_if_duration_longer_than_13_days, 1.0)
        risk *= np.where(dehydration == 2, p.rr_diarr_death_severe_dehydration, 1.0)
        risk *= np.where(age < 2.0, 1.0, np.where(age < 5.0, p.rr_diarr_death_age24to59mo, 0.0))
        risk *= np.where(alri, p.rr_diarr_death_alri, 1.0) * np.where(hiv, p.rr_diarr_death_untreated_HIV, 1.0) * np.where(sam, p.rr_diarr_death_SAM, 1.0)
        return np.where(~bloody & (dehydration == 0), 0.0, risk)

    def in_episode(self, uids):
        """ Whether each person is in an episode of diarrhoea caused by this module """
        caused = self.sim.symptommanager.caused_by(uids, 'diarrhoea', self)
        return caused & self.gi_has_diarrhoea[uids] & (self.gi_date_of_onset[uids] <= self.day) & (self.day <= self.gi_date_end_of_last_episode[uids])

    def ends(self):
        """ TLO's `DiarrhoeaCureEvent`, `DiarrhoeaNaturalRecoveryEvent` and `DiarrhoeaDeathEvent` due today """
        cured = (self.ti_cure == self.day).uids
        self.ti_cure[cured] = np.nan
        self.end_episode(cured[self.in_episode(cured)], 'cure')
        recover = (self.gi_scheduled_date_recovery == self.day).uids
        self.end_episode(recover, 'recovery')
        die = (self.gi_scheduled_date_death == self.day).uids
        self.end_episode(die[np.isnan(self.gi_scheduled_date_recovery[die])], 'death')

    def end_episode(self, uids, outcome):
        """ The end of an episode: logged, its disability stored, then the death, or the symptoms and properties reset """
        if not len(uids):
            return
        if logger.isEnabledFor(logging.INFO):
            start = self.sim.t.start.to_pandas()
            for uid, onset in zip(uids, self.gi_date_of_onset[uids]):
                logger.info(key='end_of_case', data={'person_id': int(uid), 'date_of_onset': start + pd.Timedelta(days=int(onset)), 'outcome': outcome},
                            description='information when a case is ended by recovery, cure or death.')
        if hasattr(self, 'daly_wts'):
            wts = np.array([self.daly_wts[d] for d in DEHYDRATION])[self.gi_dehydration[uids]]
            self.unreported_dalys.append((uids, wts * (self.day - self.gi_date_of_onset[uids])))
        if outcome == 'death':
            path = self.gi_pathogen[uids]
            for i in np.unique(path):
                self.sim.demography.do_death(uids[path == i], f'Diarrhoea_{PATHOGENS[i]}')
            return
        self.sim.symptommanager.clear_symptoms(uids, self)
        self.gi_has_diarrhoea[uids] = False
        self.persistent_diarrhoea_status[uids] = False
        for arr in [self.gi_pathogen, self.gi_type, self.gi_dehydration]:
            arr[uids] = -1
        for arr in [self.gi_date_of_onset, self.gi_scheduled_date_recovery, self.gi_scheduled_date_death, self.gi_treatment_date]:
            arr[uids] = np.nan

    def report_daly_values(self):
        """ The disability of the episodes ended since the last report, over the days of the past month (TLO's `report_daly_values()`) """
        today = self.date.to_pandas() - pd.DateOffset(days=1)
        days_last_month = (today - (today - pd.DateOffset(months=1))).days
        out = np.zeros(self.sim.people.uid.len_used)
        for uids, vals in self.unreported_dalys:
            np.add.at(out, uids, vals)
        self.unreported_dalys = []
        return out[self.sim.people.alive.uids] / days_last_month

    def do_at_generic_first_appt(self, uids, hsi):
        """ A child with diarrhoea is assessed for danger signs (severe dehydration), and treated as an in- or outpatient """
        p = self.pars
        uids = uids[(self.sim.demography.age_years[uids] <= 5) & self.sim.symptommanager.has(uids, 'diarrhoea')]
        if not len(uids):
            return
        danger = hsi.run_dx_test('imci_severe_dehydration_visual_inspection', uids).astype(bool)
        inpatient = danger & (self.rng.rvs(uids) < p.prob_hospitalization_on_danger_signs)
        hs = self.sim.healthsystem
        hs.schedule(self.inpatient, uids[inpatient], priority=0)
        hs.schedule(self.outpatient, uids[~inpatient], priority=0)

    def do_treatment(self, uids, hsi):
        """ Zinc, fluids and (for bloody diarrhoea) antibiotics, which may prevent a death and bring a cure sooner (TLO's `do_treatment()`) """
        p = self.pars
        uids = uids[self.in_episode(uids)]
        if not len(uids):
            return
        age = self.sim.people.age[uids]
        zinc = np.zeros(len(uids), bool)
        for dose in [100, 200]:
            rows = (age < 0.5) == (dose == 100)
            zinc[rows] = hsi.get_consumables(uids[rows], {self.cons['Zinc']: dose})
        severe = self.gi_dehydration[uids] == 2
        fluids = hsi.get_consumables(uids, self.cons['Treatment_Severe_Dehydration' if hsi is self.inpatient else 'ORS'])
        if_severe = p.prob_WHOPlanC_cures_dehydration_if_severe_dehydration if hsi is self.inpatient else p.prob_ORS_cures_dehydration_if_severe_dehydration
        prob_remove = np.where(fluids, np.where(severe, if_severe, p.prob_ORS_cures_dehydration_if_non_severe_dehydration), p.prob_remove_dehydration_no_treatment)
        dehydration = self.gi_dehydration[uids]
        after = np.where(self.rng.rvs(uids) < prob_remove, 0, dehydration)
        bloody = self.gi_type[uids] == 1
        antibiotics = np.zeros(len(uids), bool)
        antibiotics[bloody] = hsi.get_consumables(uids[bloody], self.cons['Antibiotics_for_Dysentery'])
        prob_clear = np.where(antibiotics, p.prob_antibiotic_cures_dysentery, p.prob_clear_bacterial_infection_no_treatment)
        bloody_after = bloody & ~(self.rng.rvs(uids) < prob_clear)

        will_die = ~np.isnan(self.gi_scheduled_date_death[uids])
        props = self.props
        args = dict(path=self.gi_pathogen[uids], long=self.persistent_diarrhoea_status[uids], age=age, alri=props['ri_current_infection_status'][uids],
                    hiv=self.untreated_hiv(uids), sam=self.sam(uids))
        before = self.prob_death(bloody=bloody, dehydration=dehydration, **args)
        now = self.prob_death(bloody=bloody_after, dehydration=after, **args)
        prevents = np.where(before != 0, 1.0 - now / np.where(before != 0, before, 1.0), 1.0) # The chance that treatment blocks a death that was to come
        saved = will_die & (self.rng.rvs(uids) < prevents)
        self.gi_scheduled_date_death[uids[saved]] = np.nan
        cure_days = int(p.days_between_treatment_and_cure) - np.where(zinc, int(p.number_of_days_reduced_duration_with_zinc), 0)
        cure = np.full(len(uids), np.nan)
        cure[saved] = self.day + cure_days[saved]
        sooner = ~will_die & zinc # Zinc brings the recovery forward
        cure[sooner] = np.fmax(self.day, self.gi_scheduled_date_recovery[uids[sooner]] - int(p.number_of_days_reduced_duration_with_zinc)) # Today if there is no recovery date (already saved), as TLO's max(date, NaT)
        self.ti_cure[uids] = np.fmin(self.ti_cure[uids], cure) # The first cure to come counts (TLO checks at each that the episode is still on)
        self.gi_treatment_date[uids] = self.day
        due = uids[self.ti_cure[uids] <= self.day] # A cure due today happens today, after the health system (as in TLO)
        self.ti_cure[due] = np.nan
        self.end_episode(due[self.in_episode(due)], 'cure')

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_currently': self.count_by_sex_and_age(self.gi_has_diarrhoea[alive])}


class HSI_Diarrhoea_Treatment_Outpatient(HSI):
    """ Treatment as an outpatient (also for diarrhoea caused by another module, for which it does nothing) """
    TREATMENT_ID = 'Diarrhoea_Treatment_Outpatient'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}]

    def apply(self, uids, info):
        one_by_one(uids, lambda u, rows: self.module.do_treatment(u, self))


class HSI_Diarrhoea_Treatment_Inpatient(HSI):
    """ Treatment as an in-patient, for those with danger signs """
    TREATMENT_ID = 'Diarrhoea_Treatment_Inpatient'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{}]
    BEDDAYS_FOOTPRINT = {'general_bed': 2}

    def apply(self, uids, info):
        self.add_equipment(uids, {'Infusion pump', 'Drip stand'})
        one_by_one(uids, lambda u, rows: self.module.do_treatment(u, self))


class DiarrhoeaPropertiesOfOtherModules(Module):
    """ The properties of other modules that this one reads, with fixed values, in their place (for tests) """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Alri', 'Epi', 'Hiv', 'Stunting', 'Wasting'}

    def __init__(self, name='diarrhoeapropertiesofothermodules', **kwargs):
        super().__init__(name=name)
        self.define_states(
            ss.BoolArr('hv_inf'), ss.CatArr('hv_art', ['not', 'on_VL_suppressed', 'on_not_VL_suppressed'], default='not'),
            ss.BoolArr('ri_current_infection_status'),
            ss.CatArr('nb_breastfeeding_status', ['none', 'non_exclusive', 'exclusive'], default='non_exclusive'),
            ss.CatArr('un_clinical_acute_malnutrition', ['MAM', 'SAM', 'well'], default='well'),
            ss.CatArr('un_HAZ_category', ['HAZ<-3', '-3<=HAZ<-2', 'HAZ>=-2'], default='HAZ>=-2'),
            ss.BoolArr('va_rota_all_doses'),
        )
