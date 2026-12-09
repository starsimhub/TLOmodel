"""
Bladder cancer (as TLO's `tlo.methods.bladder_cancer`): stages tis_t1, t2p and metastatic, with blood in the urine or
pelvic pain leading to a cystoscopy, treatment, and palliative care when metastatic.
"""
import numpy as np
from tlo import logging

from tlo.methods.cancers import Cancer, Investigation, PalliativeCare, PostTreatmentCheck, StartTreatment
from tlo.core import Cause, resources
from tlo.lm import props_of
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom

__all__ = ['BladderCancer']

logger = logging.getLogger('tlo.methods.bladder_cancer')
logger.setLevel(logging.INFO)


class BladderCancer(Cancer):
    """ Bladder cancer, polled every month (heavy S. haematobium infection, if Schisto is present, raises the risk) """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Schisto'}
    CAUSES_OF_DEATH = {'BladderCancer': Cause('Cancer (Bladder)', 'Bladder cancer')}
    CAUSES_OF_DISABILITY = {'BladderCancer': Cause('Cancer (Bladder)', 'Bladder cancer')}
    PREFIX = 'bc'
    STAGES = ['none', 'tis_t1', 't2p', 'metastatic']
    RESOURCE = 'ResourceFile_Bladder_Cancer'
    PROGRESSION = dict(t2p=('r_t2p_bladder_cancer_tis_t1', 'rr_t2p_bladder_cancer_undergone_curative_treatment'),
                       metastatic=('r_metastatic_t2p_bladder_cancer', 'rr_metastatic_undergone_curative_treatment'))
    INIT = dict(stages='init_prop_bladder_cancer_stage',
                symptoms=dict(blood_urine='init_prop_blood_urine_bladder_cancer_by_stage', pelvic_pain='init_prop_pelvic_pain_bladder_cancer_by_stage'),
                diagnosed=('blood_urine', 'init_prop_with_blood_urine_diagnosed_bladder_cancer_by_stage'),
                treated='init_prop_treatment_status_bladder_cancer',
                treated_stage='t2p') # TLO bug (kept to match TLO), see Cancer.init_post()
    DALY_STAGES = ['tis_t1', 't2p']
    # TLO bug (kept to match TLO): the delay to the first poll is in days by its name but used as months (it is 0); fix: days
    POLL = dict(every='main_polling_frequency_months', start='delay_initial_main_polling_event_days')
    LOG = dict(every=dict(months=1), since=dict(months=1), groups=['total', 'undiagnosed', 'diagnosed', 'treatment'])
    DEATH = 'r_death_bladder_cancer'
    DEATH_LABEL = 'bladder_cancer'
    CAUSE = 'BladderCancer'
    LOGGER = logger

    def __init__(self, name='bladdercancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        p = self.pars
        self.SYMPTOMS = [Symptom('blood_urine', odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_blood_urine, no_healthcareseeking_in_children=True),
                         Symptom('pelvic_pain', odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_pelvic_pain, no_healthcareseeking_in_children=True)]
        self.investigations = [HSI_BladderCancer_Investigation_Following_Blood_Urine(self), HSI_BladderCancer_Investigation_Following_pelvic_pain(self)]
        self.start_treatment = HSI_BladderCancer_StartTreatment(self)
        self.post_treatment_check = HSI_BladderCancer_PostTreatmentCheck(self)
        self.palliative_care = HSI_BladderCancer_PalliativeCare(self)
        return

    def age_effect(self, uids):
        p = self.pars
        return self.age_bands(uids, [(30, 49, p.rp_bladder_cancer_age3049), (50, 69, p.rp_bladder_cancer_age5069), (70, 120, p.rp_bladder_cancer_agege70), (0, 14, 0.0)])

    def schisto_effect(self, uids):
        """ The relative risk of heavy S. haematobium infection (1 without Schisto) """
        sh = props_of(self.sim).get('ss_sh_infection_status')
        return 1.0 if sh is None else np.where(sh[uids] == sh.code('Heavy-infection'), self.pars.rp_bladder_cancer_schisto_h, 1.0)

    def init_prob(self, alive):
        p = self.pars
        return (sum(p.init_prop_bladder_cancer_stage) * np.where(self.sim.lifestyle.li_tob[alive], p.rp_bladder_cancer_tobacco, 1) * self.age_effect(alive)
                * self.schisto_effect(alive))

    def onset_prob(self, alive):
        p = self.pars
        # TLO bug (kept to match TLO): onset uses the relative prevalences by age (rp_bladder_cancer_age*), not the rate ratios rr_tis_t1_bladder_cancer_none_age*
        return (p.r_tis_t1_bladder_cancer_none * self.age_effect(alive) * np.where(self.sim.lifestyle.li_tob[alive], p.rr_tis_t1_bladder_cancer_none_tobacco, 1)
                * self.schisto_effect(alive))

    def symptom_probs(self, alive):
        p = self.pars
        return dict(blood_urine=p.r_blood_urine_tis_t1_bladder_cancer * self.by_stage(alive, [0, 1, p.rr_blood_urine_t2p_bladder_cancer, p.rr_blood_urine_metastatic_bladder_cancer]),
                    pelvic_pain=p.r_pelvic_pain_tis_t1_bladder_cancer * self.by_stage(alive, [0, 1, p.rr_pelvic_pain_t2p_bladder_cancer, p.rr_pelvic_pain_metastatic_bladder_cancer]))

    def register_dx_tests(self, dx):
        p = self.pars
        for s in ['blood_urine', 'pelvic_pain']:
            dx.register_dx_test(**{f'cystoscopy_for_bladder_cancer_given_{s}': DxTest(
                property='bc_status', sensitivity=p[f'sensitivity_of_cystoscopy_for_bladder_cancer_{s}'], target_categories=self.STAGES[1:])})

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.bc_status[alive], self.bc_status.code(['tis_t1', 't2p', 'metastatic'])))}


class HSI_BladderCancer_Investigation_Following_Blood_Urine(Investigation):
    TREATMENT_ID = 'BladderCancer_Investigation'
    SYMPTOM = 'blood_urine'
    DX_TEST = 'cystoscopy_for_bladder_cancer_given_blood_urine'
    CONSUMABLES = ('screening_cystoscopy_core', 'screening_biopsy_endoscopy_cystoscopy_optional')
    USED_EQUIPMENT = {'Cystoscope', 'Ordinary Microscope', 'Ultrasound scanning machine', 'Analyser, Haematology', 'Analyser, Chemistry',
                      'X-ray machine', 'Sample Rack', 'Safety Goggles'}


class HSI_BladderCancer_Investigation_Following_pelvic_pain(HSI_BladderCancer_Investigation_Following_Blood_Urine):
    SYMPTOM = 'pelvic_pain'
    DX_TEST = 'cystoscopy_for_bladder_cancer_given_pelvic_pain'


class HSI_BladderCancer_StartTreatment(StartTreatment):
    TREATMENT_ID = 'BladderCancer_Treatment'
    BEDDAYS = 'beddays_treatment'
    FIRST_CHECK = ('years', 'post_treatment_check_interval_months') # TLO bug (kept to match TLO): months used as years; fix: 'months'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'Analyser, Hormones', 'X-ray machine', 'Ultrasound scanning machine',
                      'Cystoscope', 'Sample Rack', 'Ordinary Microscope', 'Safety Goggles'}
    LAST_STAGE_WARNING = 'Cancer is metastatic - aborting HSI_BladderCancer_StartTreatment,scheduling HSI_BladderCancer_PalliativeCare'


class HSI_BladderCancer_PostTreatmentCheck(PostTreatmentCheck):
    TREATMENT_ID = 'BladderCancer_Treatment'
    NEXT_CHECK = ('years', 'post_treatment_followup_interval_months') # TLO bug (kept to match TLO): months used as years; fix: 'months'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine', 'Ultrasound scanning machine', 'Cystoscope',
                      'Sample Rack', 'Safety Goggles'}


class HSI_BladderCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'BladderCancer_PalliativeCare'
    BEDDAYS = 'beddays_palliative_care'
    INTERVAL = 'palliative_care_repeat_interval_months'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine',
                      'Ultrasound scanning machine', 'Sample Rack', 'Safety Goggles'}
