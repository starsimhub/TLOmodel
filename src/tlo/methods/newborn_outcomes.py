"""
NewbornOutcomes: the newborn at and just after birth (as TLO's `tlo.methods.newborn_outcomes`): prematurity, birth
weight and size, congenital anomalies, early-onset sepsis, encephalopathy, respiratory distress and failure to
breathe, breastfeeding, the newborn's postnatal check and neonatal ward, death from these, and later disability.

Its `on_birth()` does, for each newborn, what TLO's does, including the rest of the other maternal modules' work at
a birth (in TLO's order: Labour's first, then PregnancySupervisor's, PostnatalSupervisor's and
CareOfWomenDuringPregnancy's once the last baby of a pregnancy is born).
"""
import functools

import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.methods import newborn_outcomes_lm as lm
from tlo.core import DAYS_IN_YEAR, Cause, read_pars, resources
from tlo.methods.pregnancy_helper_functions import (ANOMALIES, MaternalHSI, MaternalModule, Table, check_for_risk_of_death_from_cause_neonatal, check_int_deliverable,
                                         pick, randint)

__all__ = ['NewbornOutcomes']

logger = logging.getLogger('tlo.methods.newborn_outcomes')
logger.setLevel(logging.INFO)

DISAB = ['none', 'mild_motor_and_cog', 'mild_motor', 'moderate_motor', 'severe_motor']
BREASTFEEDING = ['none', 'non_exclusive', 'exclusive']
NEONATAL = Cause('Neonatal Disorders', 'Neonatal disorders')
CONGENITAL = Cause('Congenital birth defects', 'Congenital birth defects')
NCI_DEFAULTS = dict(ga_at_birth=0, maternal_chorio=False, maternal_gest_diab='none', vit_k=False, tetra_eye_d=False, proph_abx=False,
                    abx_for_prom_given=False, corticosteroids_given=False, delivery_setting=None, sepsis_postnatal=False,
                    passed_through_week_one=False, will_receive_pnc='none')
WEIGHTS = {'Retinopathy of Prematurity': ('nb_retinopathy_prem', dict(mild='mild_vision_rptb', moderate='moderate_vision_rptb', severe='severe_vision_rptb', blindness='blindness_rptb')),
           'Neonatal Encephalopathy': ('nb_encephalopathy_disab', dict(mild_motor='mild_motor_enceph', mild_motor_and_cog='mild_motor_cognitive_enceph',
                                                                       moderate_motor='moderate_motor_enceph', severe_motor='severe_motor_enceph')),
           'Neonatal Sepsis Long term Disability': ('nb_neonatal_sepsis_disab', dict(mild_motor='mild_motor_sepsis', mild_motor_and_cog='mild_motor_cognitive_sepsis',
                                                                                     moderate_motor='moderate_motor_sepsis', severe_motor='severe_motor_sepsis')),
           'Preterm Birth Disability': ('nb_preterm_birth_disab', dict(mild_motor='mild_motor_preterm', mild_motor_and_cog='mild_motor_cognitive_preterm',
                                                                       moderate_motor='moderate_motor_preterm', severe_motor='severe_motor_preterm'))}
DALY_CODES = dict(mild_motor_cognitive_preterm=357, mild_motor_preterm=371, moderate_motor_preterm=378, severe_motor_preterm=383, mild_vision_rptb=404,
                  moderate_vision_rptb=405, severe_vision_rptb=402, blindness_rptb=386, mild_motor_cognitive_enceph=419, mild_motor_enceph=416,
                  moderate_motor_enceph=411, severe_motor_enceph=410, mild_motor_sepsis=431, moderate_motor_sepsis=438, severe_motor_sepsis=435,
                  mild_motor_cognitive_sepsis=441)


class NewbornOutcomes(MaternalModule):
    """ Newborns' complications at birth, and their care in the first days """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    ADDITIONAL_DEPENDENCIES = {'CareOfWomenDuringPregnancy', 'Labour', 'PostnatalSupervisor', 'PregnancySupervisor'}
    CAUSES_OF_DEATH = {**{c: NEONATAL for c in ['early_onset_sepsis', 'late_onset_sepsis', 'encephalopathy', 'neonatal_respiratory_depression', 'preterm_other',
                                               'respiratory_distress_syndrome']}, **{c: CONGENITAL for c in ANOMALIES}}
    CAUSES_OF_DISABILITY = {c: NEONATAL for c in WEIGHTS}

    def __init__(self, name='newbornoutcomes', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_NewbornOutcomes' / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('nb_is_twin'),
            ss.IntArr('nb_twin_sibling_id', default=-1),
            ss.BoolArr('nb_early_preterm'),
            ss.BoolArr('nb_late_preterm'),
            ss.CatArr('nb_preterm_birth_disab', DISAB, default='none'),
            ss.IntArr('nb_congenital_anomaly', default=0, label='Bitset of congenital anomalies'),
            ss.BoolArr('nb_early_onset_neonatal_sepsis'),
            ss.BoolArr('nb_inj_abx_neonatal_sepsis'),
            ss.BoolArr('nb_supp_care_neonatal_sepsis'),
            ss.CatArr('nb_neonatal_sepsis_disab', DISAB, default='none'),
            ss.BoolArr('nb_preterm_respiratory_distress'),
            ss.BoolArr('nb_not_breathing_at_birth'),
            ss.BoolArr('nb_received_neonatal_resus'),
            ss.CatArr('nb_encephalopathy', ['none', 'mild_enceph', 'moderate_enceph', 'severe_enceph'], default='none'),
            ss.CatArr('nb_encephalopathy_disab', DISAB, default='none'),
            ss.CatArr('nb_retinopathy_prem', ['none', 'mild', 'moderate', 'severe', 'blindness'], default='none'),
            ss.CatArr('nb_low_birth_weight_status', ['extremely_low_birth_weight', 'very_low_birth_weight', 'low_birth_weight', 'normal_birth_weight', 'macrosomia'],
                   default='normal_birth_weight'),
            ss.CatArr('nb_size_for_gestational_age', ['small_for_gestational_age', 'average_for_gestational_age', 'large_for_gestational_age'], default='average_for_gestational_age'),
            ss.BoolArr('nb_early_init_breastfeeding'),
            ss.CatArr('nb_breastfeeding_status', BREASTFEEDING, default='none'),
            ss.BoolArr('nb_kangaroo_mother_care'),
            ss.BoolArr('nb_clean_birth'),
            ss.BoolArr('nb_death_after_birth'),
            ss.IntArr('nb_pnc_check', default=0),
        )
        self.rng = ss.random(name='newborn_outcomes')
        self.nci = Table(**NCI_DEFAULTS) # TLO's newborn_care_info
        self.nb_linear_models = dict(early_onset_neonatal_sepsis=lm.predict_early_onset_neonatal_sepsis, encephalopathy=lm.predict_encephalopathy,
                                     rds_preterm=lm.predict_rds_preterm, preterm_other_death=lm.predict_preterm_birth_other_death,
                                     neonatal_respiratory_depression_death=lm.predict_not_breathing_at_birth_death, encephalopathy_death=lm.predict_enceph_death,
                                     early_onset_sepsis_death=lm.predict_neonatal_sepsis_death, respiratory_distress_syndrome_death=lm.predict_respiratory_distress_death)
        self.pnc_hsi = HSI_NewbornOutcomes_ReceivesPostnatalCheck(self)
        self.ward_hsi = HSI_NewbornOutcomes_NeonatalWardInpatientCare(self)
        return

    def init_post(self):
        super().init_post()
        self.nci.grow(self.sim.people.uid.len_used)
        self.update_current_parameter_dictionary(list_position=0)
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_weights = {k: hb.get_daly_weight(c) for k, c in DALY_CODES.items()}
        code = self.sim.healthsystem.get_item_code_from_item_name
        items = lambda d: {code(k): v for k, v in d.items()}
        iv = {'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
              'Disposables gloves, powder free, 100 pieces per box': 1}
        self.items = dict(iv_drug_equipment=items(iv), vitamin_k=items({'vitamin K1  (phytomenadione) 1 mg/ml, 1 ml, inj._100_IDA': 1}),
                          eye_care=items({'Tetracycline eye ointment, 1 %, tube 5 mg': 5}),
                          sepsis_supportive_care_core=items({'Benzylpenicillin 1g (1MU), PFR_Each_CMST': 1, 'Gentamicin 40mg/ml, 2ml_each_CMST': 1,
                                                             'Oxygen, 1000 liters, primarily with oxygen cylinders': 5760}),
                          sepsis_supportive_care_optional=items({'Dextrose (glucose) 5%, 1000ml_each_CMST': 500, 'Tube, feeding CH 8_each_CMST': 1, **iv}),
                          sepsis_abx=items({'Benzylpenicillin 1g (1MU), PFR_Each_CMST': 1, 'Gentamicin 40mg/ml, 2ml_each_CMST': 1}))
        return

    def mother(self, uids):
        return ss.uids(np.abs(self.sim.demography.mother_id[uids]))

    @functools.cached_property
    def death_events(self):
        """ TLO's InstantaneousDeath, for each cause """
        return {c: functools.partial(self.instantaneous_death, cause=c) for c in self.CAUSES_OF_DEATH}

    def instantaneous_death(self, uids, cause):
        self.sim.demography.do_death(uids[self.alive(uids)], cause)

    # --- At birth

    def on_birth(self, mothers, children):
        self.nci.grow(self.sim.people.uid.len_used)
        co = self.other('contraception')
        if co is not None and co.direct: # TLO's direct births have the defaults
            return
        p, P, mni = self.cp, self.props, self.mni
        self.sim.labour.further_on_birth_labour(mothers)
        mult = P['ps_multiple_pregnancy'][mothers]
        tc = mni.twin_count[mothers]
        first, second = mult & (tc == 0), mult & (tc == 1)
        self.nb_is_twin[children[first | second]] = True
        mni.twin_count[mothers[first]] = 1
        mni.twin_count[mothers[second]] = 2

        bw = mni.birth_weight[mothers]
        self.nb_low_birth_weight_status[children] = list(bw)
        self.counter['low_birth_weight'] += int(np.isin(bw, ['low_birth_weight', 'very_low_birth_weight', 'extremely_low_birth_weight']).sum())
        self.counter['macrosomia'] += int((bw == 'macrosomia').sum())
        size = mni.birth_size[mothers]
        self.nb_size_for_gestational_age[children] = list(size)
        self.counter['small_for_gestational_age'] += int((size == 'small_for_gestational_age').sum())
        state = mni.labour_state[mothers]
        self.nb_early_preterm[children] = state == 'early_preterm_labour'
        self.nb_late_preterm[children] = state == 'late_preterm_labour'

        nci = self.nci
        nci.reset(children)
        nci.ga_at_birth[children] = P['ps_gestational_age_in_weeks'][mothers].astype(int)
        nci.maternal_chorio[children] = mni.chorio_in_preg[mothers]
        nci.maternal_gest_diab[children] = P['ps_gest_diab'].labels(mothers)
        nci.abx_for_prom_given[children] = mni.abx_for_prom_given[mothers]
        nci.corticosteroids_given[children] = mni.corticosteroids_given[mothers]
        setting = mni.delivery_setting[mothers]
        nci.delivery_setting[children] = setting
        self.nb_clean_birth[children[mni.clean_birth_practices[mothers]]] = True
        home = setting == 'home_birth'
        self.breast_feeding(children[home], mothers[home], 'hb')
        self.breast_feeding(children[~home], mothers[~home], 'hf')
        self.apply_risk_of_congenital_anomaly(children)
        self.apply_risk_of_preterm_respiratory_distress_syndrome(children[self.nb_early_preterm[children] | self.nb_late_preterm[children]])
        self.apply_risk_of_neonatal_infection_and_sepsis(children)
        self.apply_risk_of_encephalopathy(children, 'on_birth')
        self.apply_risk_of_not_breathing_at_birth(children)
        self.schedule_pnc(children, mothers)
        self.apply_effect_of_neonatal_resus(children[~home], mothers[~home])
        self.set_death_status(children[nci.will_receive_pnc[children] != 'early'])

        mult = P['ps_multiple_pregnancy'][mothers]
        last = ~mult | (mni.twin_count[mothers] == 2) | mni.single_twin_still_birth[mothers]
        done = mothers[last]
        self.ps.further_on_birth_pregnancy_supervisor(done)
        self.sim.postnatalsupervisor.further_on_birth_postnatal_supervisor(done)
        self.sim.careofwomenduringpregnancy.further_on_birth_care_of_women_in_pregnancy(done)

    def breast_feeding(self, children, mothers, setting):
        p, mni = self.cp, self.mni
        mult = self.props['ps_multiple_pregnancy'][mothers]
        tc = mni.twin_count[mothers]
        draw = ~self.nb_is_twin[children] | (mult & (tc == 1))
        c, mo = children[draw], mothers[draw]
        kind = pick(self.u(c), p['prob_breastfeeding_type'])
        self.nb_breastfeeding_status[c] = kind
        fed = c[kind > 0]
        self.nb_early_init_breastfeeding[fed[self.chance(fed, p[f'prob_early_breastfeeding_{setting}'])]] = True
        one = mult[draw] & (tc[draw] == 1)
        mni.bf_status_twin_one[mo[one]] = np.array(BREASTFEEDING, dtype=object)[kind[one]]
        mni.eibf_status_twin_one[mo[one]] = self.nb_early_init_breastfeeding[c[one]]
        two = ~draw & mult & (tc == 2)
        self.nb_breastfeeding_status[children[two]] = list(mni.bf_status_twin_one[mothers[two]])
        self.nb_early_init_breastfeeding[children[two]] = mni.eibf_status_twin_one[mothers[two]]
        fed = children[self.nb_breastfeeding_status[children] != 0]
        self.schedule(self.days_from_now(months=int(p['breastfeeding_update_interval_neonates'])), self.breastfeeding_status_update_event_six_months, fed)

    def apply_risk_of_congenital_anomaly(self, uids):
        p = self.cp
        for (cause, bit), key in zip(ANOMALIES.items(), ['heart', 'limb_musc_skeletal', 'urogenital', 'digestive', 'other']):
            new = uids[self.chance(uids, p[f'prob_{key}_anomaly' if key != 'heart' else 'prob_congenital_heart_anomaly'])]
            self.nb_congenital_anomaly[new] = self.nb_congenital_anomaly[new] | bit
            self.counter[cause] += len(new)

    def eval(self, model, uids):
        nci = self.nci
        return self.chance(uids, self.nb_linear_models[model](self, uids, received_corticosteroids=nci.corticosteroids_given[uids],
                                                              received_abx_for_prom=nci.abx_for_prom_given[uids], maternal_chorioamnionitis=nci.maternal_chorio[uids]))

    def apply_risk_of_neonatal_infection_and_sepsis(self, uids):
        new = uids[self.eval('early_onset_neonatal_sepsis', uids)]
        self.nb_early_onset_neonatal_sepsis[new] = True
        self.counter['early_onset_sepsis'] += len(new)

    def apply_risk_of_encephalopathy(self, uids, timing):
        new = self.eval('encephalopathy', uids) if timing == 'on_birth' else self.chance(uids, self.cp['prob_enceph_no_resus'])
        new = uids[new & (self.nb_encephalopathy[uids] == 0)]
        sev = pick(self.u(new), self.cp['prob_enceph_severity']) + 1
        self.nb_encephalopathy[new] = sev
        for s in sev:
            self.counter[self.nb_encephalopathy.categories[s]] += 1

    def apply_risk_of_preterm_respiratory_distress_syndrome(self, uids):
        new = uids[self.eval('rds_preterm', uids)]
        self.nb_preterm_respiratory_distress[new] = True
        self.counter['respiratory_distress_syndrome'] += len(new)

    def apply_risk_of_not_breathing_at_birth(self, uids):
        sure = (self.nb_encephalopathy[uids] != 0) | self.nb_preterm_respiratory_distress[uids]
        self.nb_not_breathing_at_birth[uids[sure]] = True
        rest = uids[~sure]
        new = rest[self.chance(rest, self.cp['prob_failure_to_transition'])]
        self.nb_not_breathing_at_birth[new] = True
        self.counter['not_breathing_at_birth'] += len(new)

    def apply_effect_of_neonatal_resus(self, uids, mothers):
        need = self.nb_not_breathing_at_birth[uids]
        uids, mothers = uids[need], mothers[need]
        resus = self.mni.neo_will_receive_resus_if_needed[mothers]
        self.nb_received_neonatal_resus[uids[resus]] = True
        self.apply_risk_of_encephalopathy(uids[~resus], 'after_birth')

    def schedule_pnc(self, uids, mothers):
        """ Whether each newborn will have a postnatal check, early (in the first 2 days) or late (from PostnatalSupervisor) """
        p, mni, nci = self.cp, self.mni, self.nci
        comp = self.nb_early_onset_neonatal_sepsis[uids] | (self.nb_encephalopathy[uids] != 0) | self.nb_early_preterm[uids] | self.nb_late_preterm[uids]
        twin_one = mni.pnc_twin_one[mothers]
        seek = self.chance(uids, np.where(comp, p['prob_care_seeking_for_complication'], p['prob_pnc_check_newborn'])) | (twin_one != 'none')
        early = seek & ((pick(self.u(uids), p['prob_timings_pnc_newborns']) == 0) | (twin_one == 'early'))
        nci.will_receive_pnc[uids[early]] = 'early'
        first = early & self.props['ps_multiple_pregnancy'][mothers] & (mni.twin_count[mothers] == 1)
        mni.pnc_twin_one[mothers[first]] = 'early'
        self.schedule_pnc_check(uids[early], self.day + p['postnatal_check_early_event_min_days'], self.day + p['postnatal_check_early_event_max_days'])
        nci.will_receive_pnc[uids[seek & ~early]] = 'late'

    def schedule_pnc_check(self, uids, topen, tclose=None):
        """ The newborn's postnatal check: at a hospital for those born in one, else at a health centre """
        hosp = self.nci.has[uids] & (self.nci.delivery_setting[uids] == 'hospital')
        levels = np.where(hosp, np.array(['1b', '2'], dtype=object)[randint(self.u(uids), 0, 2)], '1a')
        topen = np.broadcast_to(topen, len(uids))
        for lvl in np.unique(levels):
            rows = levels == lvl
            self.sim.healthsystem.schedule(self.pnc_hsi, uids[rows], topen=topen[rows], tclose=None if tclose is None else np.broadcast_to(tclose, len(uids))[rows],
                                           priority=0, level=lvl)

    def set_death_status(self, uids):
        """ Death from the newborn's complications (scattered over days for prematurity, and over a lifetime for anomalies), then the week one event """
        p, P, mni, nci = self.cp, self.props, self.mni, self.nci
        causes = check_for_risk_of_death_from_cause_neonatal(self, uids)
        dead = causes != None # noqa: E711
        d = uids[dead]
        self.nb_death_after_birth[d] = True
        nci.has[d] = False
        for c in np.unique(causes[dead]):
            these = d[causes[dead] == c]
            if c == 'preterm_other':
                days = pick(self.u(these), p['prob_preterm_death_by_day'])
            elif 'anomaly' in c:
                groups = [(0, 6), (7, 28), (29, 364), (DAYS_IN_YEAR, 5 * DAYS_IN_YEAR - 1), (5 * DAYS_IN_YEAR, 10 * DAYS_IN_YEAR - 1),
                          (10 * DAYS_IN_YEAR, 15 * DAYS_IN_YEAR - 1), (15 * DAYS_IN_YEAR, 70 * DAYS_IN_YEAR - 1)]
                g = pick(self.u(these), p['prob_cba_death_by_age_group'])
                lo, hi = np.array([int(a) for a, _ in groups])[g], np.array([int(b) for _, b in groups])[g]
                days = randint(self.u(these), lo, hi)
            else:
                days = np.zeros(len(these), dtype=int)
            self.sim.demography.do_death(these[days == 0], c) # Today's deaths now (as TLO's event for today, which runs before the day ends)
            self.schedule(self.day + days[days > 0], self.death_events[c], these[days > 0])
        s = uids[~dead]
        for name in ['nb_early_onset_neonatal_sepsis', 'pn_sepsis_early_neonatal', 'pn_sepsis_late_neonatal']:
            P[name][s] = False
        self.scheduled_week_one_postnatal_event(uids[nci.has[uids] & ~nci.passed_through_week_one[uids]])
        mothers = self.mother(uids)
        mult = P['ps_multiple_pregnancy'][mothers]
        gone = ~self.alive(mothers) & mni.has[mothers] & (~mult | (mni.twin_count[mothers] == 2))
        mni.has[mothers[gone]] = False

    def scheduled_week_one_postnatal_event(self, uids):
        since = (self.day - self.sim.demography.date_of_birth[uids]).astype(int)
        day = np.array([2, 3, 4, 5, 6])[pick(self.u(uids), self.cp['prob_day_reaches_week_one_event'])]
        day = np.where(day + since > 6, 1, day)
        self.schedule(self.day + day, self.sim.postnatalsupervisor.postnatal_week_one_neonatal_event, uids)

    def set_disability_status(self, uids):
        """ At the end of the neonatal period: long-term disability after prematurity, encephalopathy or sepsis """
        p, nci = self.cp, self.nci
        uids = uids[nci.has[uids]]
        ga = nci.ga_at_birth[uids]

        def disability(rows, mild, modsev, arr):
            u = uids[rows]
            m = self.chance(u, p[mild])
            arr[u[m]] = pick(self.u(u[m]), p[f'prob_dist_{mild[5:]}']) + 1
            rest = u[~m]
            s = self.chance(rest, p[modsev])
            arr[rest[s]] = pick(self.u(rest[s]), p[f'prob_dist_{modsev[5:]}']) + 3

        for rows, w, retino in [(ga < 32, '<32weeks', 'early'), ((ga >= 32) & (ga < 37), '32_36weeks', 'late')]:
            disability(rows, f'prob_mild_disability_preterm_{w}', f'prob_mod_severe_disability_preterm_{w}', self.nb_preterm_birth_disab)
            u = uids[rows]
            r = u[self.chance(u, p[f'prob_retinopathy_preterm_{retino}'])]
            self.nb_retinopathy_prem[r] = pick(self.u(r), p['prob_retinopathy_severity_no_treatment'])
        disability(self.nb_encephalopathy[uids] != 0, 'prob_mild_impairment_post_enceph', 'prob_mod_severe_impairment_post_enceph', self.nb_encephalopathy_disab)
        disability(self.nb_early_onset_neonatal_sepsis[uids] | nci.sepsis_postnatal[uids], 'prob_mild_impairment_post_sepsis',
                   'prob_mod_severe_impairment_post_sepsis', self.nb_neonatal_sepsis_disab)
        nci.has[uids] = False

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        out = {}
        for cause, (prop, keys) in WEIGHTS.items():
            arr = self[prop]
            w = np.array([self.daly_weights[keys[c]] if c in keys else 0.0 for c in arr.categories])
            out[cause] = w[arr[alive]]
        total = sum(out.values())
        scale = np.where(total > 0, np.clip(total, 0, 1) / np.where(total > 0, total, 1), 1.0)
        return {c: v * scale for c, v in out.items()}

    # --- Interventions

    def deliver(self, hsi, uids, **kw):
        return check_int_deliverable(self, hsi, uids, **kw)

    def essential_newborn_care(self, hsi, uids):
        self.nci.tetra_eye_d[uids[hsi.get_consumables(uids, self.items['eye_care'])]] = True
        self.nci.vit_k[uids[hsi.get_consumables(uids, self.items['vitamin_k'], self.items['iv_drug_equipment'])]] = True

    def kangaroo_mother_care(self, hsi, uids):
        # TLO bug (kept to match TLO): '!= normal or != macrosomia' is always true, so every newborn is assessed; fix: 'and'
        self.nb_kangaroo_mother_care[uids[self.deliver(hsi, uids, name='kmc', q_param=[self.cp['prob_kmc_available']])]] = True

    def hiv_screening_for_at_risk_newborns(self, uids):
        hiv = self.other('hiv')
        if hiv is not None and hasattr(hiv, 'decide_whether_hiv_test_for_infant'): # Not the dummy
            hiv.decide_whether_hiv_test_for_infant(self.mother(uids), uids)

    def assessment_and_treatment_newborn_sepsis(self, hsi, uids):
        lp, P = self.sim.labour.cp, self.props
        uids = uids[self.nb_early_onset_neonatal_sepsis[uids] | P['pn_sepsis_late_neonatal'][uids] | P['pn_sepsis_early_neonatal'][uids]]
        q = [lp['prob_hcw_avail_iv_abx'], lp[f'mean_hcw_competence_{hsi.location}']]
        if hsi.merged_level != '1a':
            ok = self.deliver(hsi, uids, name='neo_sepsis_treatment_supp_care', q_param=q, cons=self.items['sepsis_supportive_care_core'], opt_cons=self.items['sepsis_supportive_care_optional'],
                              equipment={'Drip stand', 'Infusion pump'})
            self.nb_supp_care_neonatal_sepsis[uids[ok]] = True
        else:
            ok = self.deliver(hsi, uids, name='neo_sepsis_treatment_abx', q_param=q, cons=self.items['sepsis_abx'], opt_cons=self.items['iv_drug_equipment'], equipment={'Drip stand', 'Infusion pump'})
            self.nb_inj_abx_neonatal_sepsis[uids[ok]] = True

    def link_twins(self, child_one, child_two, mothers):
        self.nb_twin_sibling_id[child_one] = child_two
        self.nb_twin_sibling_id[child_two] = child_one
        self.props['ps_multiple_pregnancy'][mothers] = False
        if logger.isEnabledFor(logging.INFO):
            for a, b, m in zip(child_one, child_two, mothers):
                logger.info(key='twin_birth', data={'twin_1_id': a, 'twin_2_id': b, 'mother_id': m, 'date_of_delivery': self.date.to_pandas()},
                            description='A record of each birth of twin pairs')
        self.counter['twin_birth'] += len(mothers)
        self.props['la_parity'][mothers] += 1

    # --- Events

    def breastfeeding_status_update_event_six_months(self, uids):
        p = self.cp
        uids = uids[self.alive(uids)]
        was = self.nb_breastfeeding_status[uids].copy()
        for code, key in [(2, 'prob_breastfeeding_status_change_6m_exclusive'), (1, 'prob_breastfeeding_status_change_6m_nonexclusive')]:
            these = uids[was == code]
            self.nb_breastfeeding_status[these] = np.array([1, 0])[pick(self.u(these), p[key])]
        self.schedule(self.days_from_now(months=int(p['breastfeeding_update_interval_after_6mo'])), self.breastfeeding_status_update_event_two_years, uids[was != 0])

    def breastfeeding_status_update_event_two_years(self, uids):
        self.nb_breastfeeding_status[uids[self.alive(uids)]] = 'none'


class HSI_NewbornOutcomes_ReceivesPostnatalCheck(MaternalHSI):
    """ A newborn's postnatal check: treatment of sepsis, essential newborn care, then the risk of death, and the neonatal ward if needed """
    TREATMENT_ID = 'PostnatalCare_Neonatal'
    FOOTPRINTS = [{'Under5OPD': 1}]

    def did_not_run(self, uids, info):
        self.never_ran(uids, info)
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def run(self, uids, info):
        m = self.module
        nci = m.nci
        uids = uids[m.alive(uids) & ~m.nb_death_after_birth[uids] & nci.has[uids]]
        if logger.isEnabledFor(logging.INFO):
            for u, s, n, t in zip(uids, nci.delivery_setting[uids], m.nb_pnc_check[uids], nci.will_receive_pnc[uids]):
                logger.info(key='postnatal_check', data={'person_id': u, 'delivery_setting': str(s), 'visit_number': n, 'timing': t})
        m.nb_pnc_check[uids] += 1
        m.assessment_and_treatment_newborn_sepsis(self, uids)
        first = uids[m.nb_pnc_check[uids] == 1]
        m.essential_newborn_care(self, first)
        m.kangaroo_mother_care(self, first)
        m.hiv_screening_for_at_risk_newborns(first)
        m.set_death_status(uids)
        ward = uids[m.nb_early_onset_neonatal_sepsis[uids] | (m.nb_encephalopathy[uids] != 0) | m.nb_early_preterm[uids] | m.nb_late_preterm[uids]
                    | m.nb_kangaroo_mother_care[uids]]
        levels = np.full(len(ward), self.merged_level, dtype=object) if self.merged_level != '1a' else np.array(['1b', '2'], dtype=object)[randint(m.u(ward), 0, 2)]
        for lvl in np.unique(levels):
            self.hs.schedule(m.ward_hsi, ward[levels == lvl], topen=m.day, priority=0, level=lvl)

    def never_ran(self, uids, info):
        m = self.module
        m.set_death_status(uids[m.nci.has[uids]])


class HSI_NewbornOutcomes_NeonatalWardInpatientCare(MaternalHSI):
    TREATMENT_ID = 'PostnatalCare_Neonatal_Inpatient'
    FOOTPRINTS = [{}]

    def did_not_run(self, uids, info):
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'general_bed': self.module.pars.neonatal_ward_beddays})

    def run(self, uids, info):
        return None
