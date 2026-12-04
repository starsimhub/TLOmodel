"""
Oesophageal cancer (as TLO's `tlo.methods.oesophagealcancer`): low- and high-grade dysplasia, then stages 1-4, with
dysphagia leading to an endoscopy, treatment, and palliative care in stage 4.
"""
import numpy as np
from tlo import logging

from tlo.methods.cancers import Cancer, Investigation, PalliativeCare, PostTreatmentCheck, StartTreatment
from tlo.core import Cause, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom

__all__ = ['OesophagealCancer']

logger = logging.getLogger('tlo.methods.oesophagealcancer')
logger.setLevel(logging.INFO)


class OesophagealCancer(Cancer):
    """ Oesophageal dysplasia and cancer, polled every 3 months """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'OesophagealCancer': Cause('Cancer (Oesophagus)', 'Esophageal cancer')}
    CAUSES_OF_DISABILITY = {'OesophagealCancer': Cause('Cancer (Oesophagus)', 'Esophageal cancer')}
    PREFIX = 'oc'
    STAGES = ['none', 'low_grade_dysplasia', 'high_grade_dysplasia', 'stage1', 'stage2', 'stage3', 'stage4']
    RESOURCE = 'ResourceFile_Oesophageal_Cancer'
    TREATMENT_STAGE = 'stage_at_which_treatment_applied'
    HAS_DATE_DEATH = False
    PROGRESSION = dict(high_grade_dysplasia=('r_high_grade_dysplasia_low_grade_dysp', 'rr_high_grade_dysp_undergone_curative_treatment'),
                       stage1=('r_stage1_high_grade_dysp', 'rr_stage1_undergone_curative_treatment'),
                       stage2=('r_stage2_stage1', 'rr_stage2_undergone_curative_treatment'),
                       stage3=('r_stage3_stage2', 'rr_stage3_undergone_curative_treatment'),
                       stage4=('r_stage4_stage3', 'rr_stage4_undergone_curative_treatment'))
    INIT = dict(stages='init_prop_oes_cancer_stage', symptoms=dict(dysphagia='init_prop_dysphagia_oes_cancer_by_stage'),
                diagnosed=('dysphagia', 'init_prop_with_dysphagia_diagnosed_oes_cancer_by_stage'),
                treated='init_prop_treatment_status_oes_cancer', treated_stage=None)
    DALY_STAGES = ['stage1', 'stage2', 'stage3'] # Not dysplasia
    POLL = dict(every='main_polling_event_frequency_months', start=0)
    LOG = dict(every=dict(months=3), since=dict(months=3), groups=['total', 'undiagnosed', 'diagnosed', 'treatment', 'palliative'])
    DEATH = 'r_death_oesoph_cancer'
    CAUSE = 'OesophagealCancer'
    LOGGER = logger
    INITIAL_PALLIATIVE = (1, 1)

    def __init__(self, name='oesophagealcancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        self.SYMPTOMS = [Symptom('dysphagia', odds_ratio_health_seeking_in_adults=self.pars.odds_ratio_health_seeking_in_adults_dysphagia)]
        self.investigations = [HSI_OesophagealCancer_Investigation_Following_Dysphagia(self)]
        self.start_treatment = HSI_OesophagealCancer_StartTreatment(self)
        self.post_treatment_check = HSI_OesophagealCancer_PostTreatmentCheck(self)
        self.palliative_care = HSI_OesophagealCancer_PalliativeCare(self)
        return

    def age_factor(self, uids, power):
        """ (age - 20) ** power from age 20, else 0 """
        age = self.sim.demography.age_years[uids].astype(float) - self.pars.reference_age_onset
        return np.where(age >= 0, np.abs(age) ** power, 0.0)

    def init_prob(self, alive):
        p = self.pars
        ls = self.sim.lifestyle
        prob = sum(p.init_prop_oes_cancer_stage) * np.where(ls.li_ex_alc[alive], p.rp_oes_cancer_ex_alc, 1) * np.where(ls.li_tob[alive], p.rp_oes_cancer_tobacco, 1)
        # TLO bug (kept to match TLO): rp_oes_cancer_female is never used; fix: * np.where(female, p.rp_oes_cancer_female, 1)
        age = self.sim.demography.age_years[alive]
        return prob * np.where(age > p.reference_age_onset, self.age_factor(alive, p.rp_oes_cancer_per_year_older), 0.0)

    def onset_prob(self, alive):
        p = self.pars
        ls = self.sim.lifestyle
        female = self.sim.demography.sex[alive] == self.sim.demography.sex.code('F')
        return (p.r_low_grade_dysplasia_none * self.age_factor(alive, p.rr_low_grade_dysplasia_none_per_year_older)
                * np.where(female, p.rr_low_grade_dysplasia_none_female, 1) * np.where(ls.li_tob[alive], p.rr_low_grade_dysplasia_none_tobacco, 1)
                * np.where(ls.li_ex_alc[alive], p.rr_low_grade_dysplasia_none_ex_alc, 1))

    def symptom_probs(self, alive):
        p = self.pars
        r = p.r_dysphagia_stage1
        # TLO bug (kept to match TLO): high-grade dysplasia is spelt 'high_grade_dysplaisa', so it never gives dysphagia; fix: rr_dysphagia_high_grade_dysp * r
        return dict(dysphagia=self.by_stage(alive, [0.0, p.rr_dysphagia_low_grade_dysp * r, 0.0, r, p.rr_dysphagia_stage2 * r,
                                                    p.rr_dysphagia_stage3 * r, p.rr_dysphagia_stage4 * r]))

    def register_dx_tests(self, dx):
        dx.register_dx_test(endoscopy_for_oes_cancer_given_dysphagia=DxTest(
            property='oc_status', sensitivity=self.pars.sensitivity_of_endoscopy_for_oes_cancer_with_dysphagia, target_categories=self.STAGES[1:]))

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.oc_status[alive], self.oc_status.code(['low_grade_dysplasia', 'high_grade_dysplasia', 'stage1', 'stage2', 'stage3', 'stage4'])))}


class HSI_OesophagealCancer_Investigation_Following_Dysphagia(Investigation):
    TREATMENT_ID = 'OesophagealCancer_Investigation'
    SYMPTOM = 'dysphagia'
    DX_TEST = 'endoscopy_for_oes_cancer_given_dysphagia'
    CONSUMABLES = ('screening_endoscopy_core', 'screening_biopsy_endoscopy_cystoscopy_optional')
    USED_EQUIPMENT = {'Endoscope', 'Ordinary Microscope', 'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine',
                      'Ultrasound scanning machine', 'Sample Rack', 'Safety Goggles'}


class HSI_OesophagealCancer_StartTreatment(StartTreatment):
    TREATMENT_ID = 'OesophagealCancer_Treatment'
    BEDDAYS = 'treatment_bed_days'
    CHEMOTHERAPY = True
    FIRST_CHECK = ('years', 'post_treatment_check_months_initial') # TLO bug (kept to match TLO): months used as years, so the first check is 12 years on; fix: 'months'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'Analyser, Hormones', 'X-ray machine', 'Ultrasound scanning machine',
                      'Endoscope', 'Sample Rack', 'Ordinary Microscope', 'Safety Goggles'}
    LAST_STAGE_WARNING = 'Cancer is in stage 4 - aborting HSI_OesophagaelCancer_StartTreatment,scheduling HSI_OesophagaelCancer_PalliativeCare'


class HSI_OesophagealCancer_PostTreatmentCheck(PostTreatmentCheck):
    TREATMENT_ID = 'OesophagealCancer_Treatment'
    NEXT_CHECK = ('years', 'post_treatment_check_months_recurring') # TLO bug (kept to match TLO): months used as years; fix: 'months'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine', 'Ultrasound scanning machine', 'Endoscope',
                      'Sample Rack', 'Safety Goggles'}


class HSI_OesophagealCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'OesophagealCancer_PalliativeCare'
    BEDDAYS = 'palliative_care_bed_days'
    INTERVAL = 'palliative_care_interval_months'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Analyser, Haematology', 'Analyser, Chemistry', 'X-ray machine',
                      'Ultrasound scanning machine', 'Sample Rack', 'Safety Goggles'}
