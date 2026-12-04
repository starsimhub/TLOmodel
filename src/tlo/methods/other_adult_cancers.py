"""
Other adult cancers (as TLO's `tlo.methods.other_adult_cancers`): stages site_confined, local_ln and metastatic, with
an early symptom leading to an investigation, treatment, and palliative care when metastatic.
"""
import numpy as np
from tlo import logging

from tlo.methods.cancers import Cancer, Investigation, PalliativeCare, PostTreatmentCheck, StartTreatment
from tlo.core import Cause, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom

__all__ = ['OtherAdultCancer']

logger = logging.getLogger('tlo.methods.other_adult_cancers')
logger.setLevel(logging.INFO)

SYMPTOM = 'early_other_adult_ca_symptom'
GBD_CAUSES = ['Other malignant neoplasms', 'Nasopharynx cancer', 'Other pharynx cancer', 'Gallbladder and biliary tract cancer', 'Pancreatic cancer',
              'Malignant skin melanoma', 'Non-melanoma skin cancer', 'Ovarian cancer', 'Testicular cancer', 'Kidney cancer', 'Thyroid cancer',
              'Mesothelioma', 'Hodgkin lymphoma', 'Non-Hodgkin lymphoma', 'Multiple myeloma', 'Leukemia', 'Other neoplasms', 'Uterine cancer',
              'Colon and rectum cancer', 'Lip and oral cavity cancer', 'Stomach cancer', 'Liver cancer']


class OtherAdultCancer(Cancer):
    """ Other adult cancers, polled every month; HIV that isn't virally suppressed raises the risk of onset, if Hiv is in the sim """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}
    CAUSES_OF_DEATH = {'OtherAdultCancer': Cause('Cancer (Other)', GBD_CAUSES)}
    CAUSES_OF_DISABILITY = {'OtherAdultCancer': Cause('Cancer (Other)', GBD_CAUSES)}
    PREFIX = 'oac'
    STAGES = ['none', 'site_confined', 'local_ln', 'metastatic']
    RESOURCE = 'ResourceFile_Other_Adult_Cancers'
    PROGRESSION = dict(local_ln=('r_local_ln_site_confined_other_adult_ca', 'rr_local_ln_other_adult_ca_undergone_curative_treatment'),
                       metastatic=('r_metastatic_local_ln', 'rr_metastatic_undergone_curative_treatment'))
    INIT = dict(stages='in_prop_other_adult_cancer_stage', symptoms={SYMPTOM: 'init_prop_early_other_adult_ca_symptom_other_adult_cancer_by_stage'},
                diagnosed=(SYMPTOM, 'init_prop_with_early_other_adult_ca_symptom_diagnosed_by_stage'),
                treated='init_prop_treatment_status_other_adult_cancer',
                treated_stage='site_confined') # TLO bug (kept to match TLO), see Cancer.init_post()
    DALY_STAGES = ['site_confined', 'local_ln']
    PALLIATIVE_WEIGHT = 'treated'
    POLL = dict(every='main_polling_event_frequency_months', start='initial_polling_start_months')
    LOG = dict(every=dict(days=30), since=dict(days=29), groups=['total', 'undiagnosed', 'diagnosed', 'treatment', 'palliative'],
               description='The summary information for the other adult cancer modules')
    DEATH = 'r_death_other_adult_cancer'
    DEATH_LABEL = 'other_adult_cancer'
    CAUSE = 'OtherAdultCancer'
    LOGGER = logger
    MIN_AGE = 'min_age_adult_cancer'

    def __init__(self, name='otheradultcancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        self.SYMPTOMS = [Symptom(SYMPTOM, odds_ratio_health_seeking_in_adults=self.pars.odds_ratio_health_seeking_in_adults_early_other_adult_ca_symptom,
                                 no_healthcareseeking_in_children=True)]
        self.investigations = [HSI_OtherAdultCancer_Investigation_Following_early_other_adult_ca_symptom(self)]
        self.start_treatment = HSI_OtherAdultCancer_StartTreatment(self)
        self.post_treatment_check = HSI_OtherAdultCancer_PostTreatmentCheck(self)
        self.palliative_care = HSI_OtherAdultCancer_PalliativeCare(self)
        return

    def init_prob(self, alive):
        p = self.pars
        return sum(p.in_prop_other_adult_cancer_stage) * self.age_bands(
            alive, [(30, 49, p.rp_other_adult_cancer_age3049), (50, 69, p.rp_other_adult_cancer_age5069), (70, 120, p.rp_other_adult_cancer_agege70), (0, 14, 0.0)])

    def onset_prob(self, alive):
        p = self.pars
        prob = p.r_site_confined_none * self.age_bands(
            alive, [(30, 49, p.rr_site_confined_age3049), (50, 69, p.rr_site_confined_age5069), (0, 14, 0.0), (70, 120, p.rr_site_confined_agege70)])
        hiv = self.other('hiv')
        if hiv is not None:
            prob *= np.where(hiv.hv_inf[alive] & (hiv.hv_art[alive] != hiv.hv_art.code('on_VL_suppressed')), p.rr_site_confined_hiv, 1.0)
        return prob

    def symptom_probs(self, alive):
        p = self.pars
        r = p.r_early_other_adult_ca_symptom_site_confined_other_adult_ca
        return {SYMPTOM: r * self.by_stage(alive, [0, 1, p.rr_early_other_adult_ca_symptom_local_ln_other_adult_ca, p.rr_early_other_adult_ca_symptom_metastatic_other_adult_ca])}

    def register_dx_tests(self, dx):
        dx.register_dx_test(diagnostic_device_for_other_adult_cancer_given_other_adult_ca_symptom=DxTest(
            property='oac_status', sensitivity=self.pars.sensitivity_of_diagnostic_device_for_other_adult_cancer_with_other_adult_ca_site_confined,
            target_categories=self.STAGES[1:]))

    def extra_summary(self):
        n = self.sim.people.uid.len_used
        alive = self.sim.people.alive.raw[:n]
        age = self.sim.demography.age_years.raw[:n]
        new = self.between('oac_date_diagnosis', self.days_ago(**self.LOG['since']))
        stage = self.everyone('oac_status')
        diagnosed = alive & ~np.isnan(self.everyone('oac_date_diagnosis'))
        return {'n age 15+': int((alive & (age >= 15)).sum()),
                'n_newly_diagnosed_site_confined': 0, # TLO bug (kept to match TLO): compares with 'site_confined1', so is always 0; fix: (new & (stage == 1)).sum()
                'n_newly_diagnosed_local_ln': int((new & (stage == 2)).sum()), 'n_newly_diagnosed_metastatic': int((new & (stage == 3)).sum()),
                'n_diagnosed_age_15_29': int((diagnosed & (age >= 15) & (age < 30)).sum()), 'n_diagnosed_age_30_49': int((diagnosed & (age >= 30) & (age < 50)).sum()),
                'n_diagnosed_age_50p': int((diagnosed & (age >= 50)).sum()),
                'n_sy_early_other_adult_ca_symptom': int((alive & (self.sim.symptommanager.state(SYMPTOM).raw[:n] >= 1)).sum()),
                'n_diagnosed': int(diagnosed.sum())}

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.oac_status[alive], self.oac_status.code(['site_confined', 'local_ln', 'metastatic'])))}


class HSI_OtherAdultCancer_Investigation_Following_early_other_adult_ca_symptom(Investigation):
    TREATMENT_ID = 'OtherAdultCancer_Investigation'
    SYMPTOM = SYMPTOM
    DX_TEST = 'diagnostic_device_for_other_adult_cancer_given_other_adult_ca_symptom'
    CONSUMABLES = ('screening_biopsy_core', 'screening_biopsy_endoscopy_cystoscopy_optional')
    USED_EQUIPMENT = {'Ultrasound scanning machine', 'Ordinary Microscope', 'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine',
                      'Sample Rack', 'Safety Goggles'}


class HSI_OtherAdultCancer_StartTreatment(StartTreatment):
    TREATMENT_ID = 'OtherAdultCancer_Treatment'
    BEDDAYS = 'treatment_bed_days'
    FIRST_CHECK = ('months', 'post_treatment_check_months')
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'Analyser, Hormones', 'X-ray machine', 'Ultrasound scanning machine',
                      'Sample Rack', 'Ordinary Microscope', 'Safety Goggles'}
    LAST_STAGE_WARNING = 'Cancer is metastatic- aborting HSI_OtherAdultCancer_StartTreatment,scheduling HSI_OtherAdultCancer_PalliativeCare'


class HSI_OtherAdultCancer_PostTreatmentCheck(PostTreatmentCheck):
    TREATMENT_ID = 'OtherAdultCancer_Treatment'
    NEXT_CHECK = ('months', 'follow_up_appt_months')
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine', 'Ultrasound scanning machine', 'Sample Rack',
                      'Ordinary Microscope', 'Safety Goggles'}


class HSI_OtherAdultCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'OtherAdultCancer_PalliativeCare'
    BEDDAYS = 'palliative_care_bed_days'
    INTERVAL = 'palliative_care_interval_months'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine',
                      'Ultrasound scanning machine', 'Sample Rack', 'Safety Goggles'}
