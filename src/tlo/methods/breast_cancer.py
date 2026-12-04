"""
Breast cancer (as TLO's `tlo.methods.breast_cancer`): stages 1-4 in women, with a discernible lump leading to a
biopsy, treatment, and palliative care in stage 4.
"""
import numpy as np
import starsim as ss
from tlo import logging

from tlo.methods.cancers import Cancer, Investigation, PalliativeCare, PostTreatmentCheck, StartTreatment
from tlo.core import Cause, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom

__all__ = ['BreastCancer']

logger = logging.getLogger('tlo.methods.breast_cancer')
logger.setLevel(logging.INFO)


class BreastCancer(Cancer):
    """ Breast cancer, polled every month; someone moves on at most one stage a poll """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'BreastCancer': Cause('Cancer (Breast)', 'Breast cancer')}
    CAUSES_OF_DISABILITY = {'BreastCancer': Cause('Cancer (Breast)', 'Breast cancer')}
    PREFIX = 'brc'
    STAGES = ['none', 'stage1', 'stage2', 'stage3', 'stage4']
    RESOURCE = 'ResourceFile_Breast_Cancer'
    NEW_STAGE_FLAG = 'brc_new_stage_this_month'
    PROGRESSION = dict(stage2=('r_stage2_stage1', 'rr_stage2_undergone_curative_treatment'),
                       stage3=('r_stage3_stage2', 'rr_stage3_undergone_curative_treatment'),
                       stage4=('r_stage4_stage3', 'rr_stage4_undergone_curative_treatment'))
    INIT = dict(stages='init_prop_breast_cancer_stage', symptoms=dict(breast_lump_discernible='init_prop_breast_lump_discernible_breast_cancer_by_stage'),
                diagnosed=('breast_lump_discernible', 'init_prop_with_breast_lump_discernible_diagnosed_breast_cancer_by_stage'),
                treated='init_prop_treatment_status_breast_cancer', treated_stage=None)
    DALY_STAGES = ['stage1', 'stage2', 'stage3']
    POLL = dict(every='main_polling_event_frequency_months', start='initial_polling_start_months')
    LOG = dict(every=dict(days=30), since=dict(days=29), groups=['total', 'undiagnosed', 'diagnosed', 'treatment', 'palliative'],
               description='summary statistics for breast cancer')
    DEATH = 'r_death_breast_cancer'
    DEATH_LABEL = 'breast_cancer'
    CAUSE = 'BreastCancer'
    LOGGER = logger
    MIN_AGE = 'age_threshold_symptom_investigation'

    def __init__(self, name='breastcancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        self.define_states(ss.BoolArr('brc_breast_lump_discernible_investigated'), ss.BoolArr('brc_new_stage_this_month'))
        self.SYMPTOMS = [Symptom('breast_lump_discernible', odds_ratio_health_seeking_in_adults=self.pars.health_seeking_odds_ratio_adults)]
        self.investigations = [HSI_BreastCancer_Investigation_Following_breast_lump_discernible(self)]
        self.start_treatment = HSI_BreastCancer_StartTreatment(self)
        self.post_treatment_check = HSI_BreastCancer_PostTreatmentCheck(self)
        self.palliative_care = HSI_BreastCancer_PalliativeCare(self)
        return

    def init_prob(self, alive):
        p = self.pars
        return sum(p.init_prop_breast_cancer_stage) * self.is_female(alive) * self.age_bands(
            alive, [(30, 49, p.rp_breast_cancer_age3049), (0, 14, p.rp_breast_cancer_age0014), (50, 120, p.rp_breast_cancer_agege50)])

    def onset_prob(self, alive):
        p = self.pars
        return p.r_stage1_none * self.is_female(alive) * self.age_bands(alive, [(0, 14, 0.0), (30, 49, p.rr_stage1_none_age3049), (50, 120, p.rr_stage1_none_agege50)])

    def symptom_probs(self, alive):
        p = self.pars
        return dict(breast_lump_discernible=p.r_breast_lump_discernible_stage1 * self.by_stage(
            alive, [0, 1, p.rr_breast_lump_discernible_stage2, p.rr_breast_lump_discernible_stage3, p.rr_breast_lump_discernible_stage4]))

    def register_dx_tests(self, dx):
        dx.register_dx_test(biopsy_for_breast_cancer_given_breast_lump_discernible=DxTest(
            property='brc_status', sensitivity=self.pars.sensitivity_of_biopsy_for_stage1_breast_cancer, target_categories=self.STAGES[1:]))

    def extra_summary(self):
        d = self.sim.demography
        n = self.sim.people.uid.len_used
        alive = self.sim.people.alive.raw[:n]
        age = d.age_years.raw[:n]
        new = self.between('brc_date_diagnosis', self.days_ago(**self.LOG['since']))
        stage = self.everyone('brc_status')
        diagnosed = alive & ~np.isnan(self.everyone('brc_date_diagnosis'))
        out = {'n women age 15+': int((alive & (age >= 15) & (d.sex.raw[:n] == d.sex.code('F'))).sum())}
        out.update({f'n_newly_diagnosed_stage{i}': int((new & (stage == i)).sum()) for i in range(1, 5)})
        out.update(n_diagnosed_age_15_29=int((diagnosed & (age >= 15) & (age < 30)).sum()), n_diagnosed_age_30_49=int((diagnosed & (age >= 30) & (age < 50)).sum()),
                   n_diagnosed_age_50p=int((diagnosed & (age >= 50)).sum()), n_diagnosed=int(diagnosed.sum()))
        return out

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.brc_status[alive], self.brc_status.code(['stage1', 'stage2', 'stage3', 'stage4'])))}


class HSI_BreastCancer_Investigation_Following_breast_lump_discernible(Investigation):
    TREATMENT_ID = 'BreastCancer_Investigation'
    FACILITY_LEVEL = '3' # Biopsy only available at level 3 and above
    FOOTPRINTS = [{'Over5OPD': 1, 'Mammography': 1}]
    SYMPTOM = 'breast_lump_discernible'
    DX_TEST = 'biopsy_for_breast_cancer_given_breast_lump_discernible'
    CONSUMABLES = ('screening_biopsy_core', 'screening_biopsy_endoscopy_cystoscopy_optional')
    USED_EQUIPMENT = {'Ultrasound scanning machine', 'Ordinary Microscope', "Cusco's/ bivalved Speculum", 'Biological Microscopes', 'Examination couch',
                      'Lamp, Anglepoise', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Anatomical marker L-R', 'Analyser, Hormones',
                      'Apron protective x-ray lead', 'Safety Goggles', 'Magnetic resonance imaging (MRI)', 'Manual Rotary Microtome', 'Sample Rack', 'Shaker'}

    def before_test(self, uids):
        self.module.brc_breast_lump_discernible_investigated[uids] = True


class HSI_BreastCancer_StartTreatment(StartTreatment):
    TREATMENT_ID = 'BreastCancer_Treatment'
    BEDDAYS = 5
    CHEMOTHERAPY = True
    FIRST_CHECK = ('months', 'post_intial_treatment_followup_months')
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Pulse oximeter', 'Blood pressure machine', 'Laparotomy Set', 'Examination couch',
                      'Light, operating, mobile', 'Trolley, emergency', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Automatic Cell washer',
                      'Backsplit cotton gown', 'Coagulation machine', 'Sterilizing unit, steam, medium, 240 litre', 'Magnetic Stirrer',
                      'Micropipettes 10 - 100ul', 'Flow Cytometer', 'Bone Densitometry', 'Automatic staining machine'}
    LAST_STAGE_WARNING = 'Cancer is in stage 4 - aborting HSI_breastCancer_StartTreatment,scheduling HSI_BreastCancer_PalliativeCare'


class HSI_BreastCancer_PostTreatmentCheck(PostTreatmentCheck):
    TREATMENT_ID = 'BreastCancer_Treatment'
    NEXT_CHECK = ('months', 'post_treatment_check_interval_months')
    USED_EQUIPMENT = {'Ultrasound scanning machine', 'Examination couch', 'Lamp, Anglepoise', 'Ordinary Microscope', 'Blood pressure machine',
                      'Pulse oximeter', 'Computed Tomography', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Analyser, Hormones',
                      'Coagulation machine', 'Bone Densitometry', 'Backsplit cotton gown', 'Safety Goggles', 'Sample Rack'}


class HSI_BreastCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'BreastCancer_PalliativeCare'
    BEDDAYS = 15
    INTERVAL = 'palliative_treatment_interval_months'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Bed, adult', 'Mattress for hospital bed', 'Blood pressure machine', 'Pulse oximeter',
                      'Trolley, emergency', 'Examination couch', 'Stethoscope', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay',
                      'Backsplit cotton gown', 'Coagulation machine', 'Automatic Cell washer', 'Sterilizing unit, steam, 39 ltr', 'Safety Goggles', 'Sample Rack'}
