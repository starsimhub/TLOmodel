"""
Prostate cancer (as TLO's `tlo.methods.prostate_cancer`): stages prostate_confined, local_ln and metastatic in men,
with urinary symptoms or pelvic pain leading to a PSA test, then a biopsy, treatment, and palliative care when
metastatic.
"""
import numpy as np
import starsim as ss
from tlo import logging

from tlo.methods.cancers import Cancer, CancerHSI, PalliativeCare, PostTreatmentCheck, StartTreatment
from tlo.core import Cause, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom

__all__ = ['ProstateCancer']

logger = logging.getLogger('tlo.methods.prostate_cancer')
logger.setLevel(logging.INFO)


class ProstateCancer(Cancer):
    """ Prostate cancer, polled every month """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'ProstateCancer': Cause('Cancer (Prostate)', 'Prostate cancer')}
    CAUSES_OF_DISABILITY = {'ProstateCancer': Cause('Cancer (Prostate)', 'Prostate cancer')}
    PREFIX = 'pc'
    STAGES = ['none', 'prostate_confined', 'local_ln', 'metastatic']
    RESOURCE = 'ResourceFile_Prostate_Cancer'
    PROGRESSION = dict(local_ln=('r_local_ln_prostate_ca_prostate_confined', 'rr_local_ln_prostate_ca_undergone_curative_treatment'),
                       metastatic=('r_metastatic_prostate_ca_local_ln', 'rr_metastatic_prostate_ca_undergone_curative_treatment'))
    INIT = dict(stages='init_prop_prostate_ca_stage',
                symptoms=dict(pelvic_pain='init_prop_pelvic_pain_symptoms_by_stage', urinary='init_prop_urinary_symptoms_by_stage'),
                treated='init_prop_treatment_status_prostate_ca', treated_stage=None)
    DALY_STAGES = ['prostate_confined', 'local_ln']
    POLL = dict(every=1, start='months_between_polling_events')
    LOG = dict(every=dict(days=30), since=dict(days=29), groups=['total', 'undiagnosed', 'diagnosed', 'treatment', 'palliative'])
    DEATH = 'r_death_metastatic_prostate_cancer'
    DEATH_LABEL = 'prostate_cancer'
    CAUSE = 'ProstateCancer'
    LOGGER = logger
    MIN_AGE = 5
    INITIAL_PALLIATIVE = ('months_between_palliative_care', 'weeks_palliative_care_schedule_window')

    def __init__(self, name='prostatecancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        p = self.pars
        self.define_states(ss.FloatArr('pc_date_psa_test', label='Day of a PSA test for symptoms'), ss.FloatArr('pc_date_biopsy', label='Day of a biopsy after a positive PSA test'))
        self.SYMPTOMS = [Symptom('urinary', odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_urinary, no_healthcareseeking_in_children=bool(p.no_health_seeking_urinary_children)),
                         Symptom('pelvic_pain', odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_pelvic_pain, no_healthcareseeking_in_children=bool(p.no_health_seeking_pelvic_pain_children))]
        self.investigations = [HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms(self), HSI_ProstateCancer_Investigation_Following_Pelvic_Pain(self)]
        self.psa_positive = HSI_ProstateCancer_Investigation_Following_psa_positive(self)
        self.start_treatment = HSI_ProstateCancer_StartTreatment(self)
        self.post_treatment_check = HSI_ProstateCancer_PostTreatmentCheck(self)
        self.palliative_care = HSI_ProstateCancer_PalliativeCare(self)
        return

    def age_effect(self, uids, mid, high):
        p = self.pars
        return self.age_bands(uids, [(p.mid_age_threshold_prostate_cancer, p.high_age_threshold_prostate_cancer - 1, mid),
                                     (p.high_age_threshold_prostate_cancer, p.max_age_prostate_cancer, high), (0, p.min_age_prostate_cancer - 1, 0.0)])

    def init_prob(self, alive):
        p = self.pars
        return sum(p.init_prop_prostate_ca_stage) * ~self.is_female(alive) * self.age_effect(alive, p.rp_prostate_cancer_age5069, p.rp_prostate_cancer_agege70)

    def init_diagnosis(self, alive, symptoms):
        """ Everyone with a symptom at the start has been diagnosed, with a PSA test and a biopsy """
        who = alive[symptoms['urinary'] | symptoms['pelvic_pain']]
        for x in ['diagnosis', 'psa_test', 'biopsy']:
            self[f'pc_date_{x}'][who] = 0
        return

    def init_treatment_probs(self):
        t = self.pars.init_prop_treatment_status_prostate_ca
        return [0.0, t[0], t[1], 0.0]

    def onset_prob(self, alive):
        p = self.pars
        return p.r_prostate_confined_prostate_ca_none * ~self.is_female(alive) * self.age_effect(
            alive, p.rr_prostate_confined_prostate_ca_age5069, p.rr_prostate_confined_prostate_ca_agege70)

    def symptom_probs(self, alive):
        p = self.pars
        r, rr = p.r_urinary_symptoms_prostate_ca, p.rr_urinary_symptoms_local_ln_or_metastatic_prostate_cancer
        rp = p.r_pelvic_pain_symptoms_local_ln_prostate_ca
        return dict(urinary=self.by_stage(alive, [0, r, rr * r, rr * r]),
                    pelvic_pain=self.by_stage(alive, [0, 0, rp, p.rr_pelvic_pain_metastatic_prostate_cancer * rp]))

    def register_dx_tests(self, dx):
        p = self.pars
        dx.register_dx_test(psa_for_prostate_cancer=DxTest(property='pc_status', sensitivity=p.sensitivity_of_psa_test_for_prostate_ca, target_categories=self.STAGES[1:]),
                            biopsy_for_prostate_cancer=DxTest(property='pc_status', sensitivity=p.sensitivity_of_biopsy_for_prostate_ca, target_categories=self.STAGES[1:]))

    def extra_summary(self):
        d = self.sim.demography
        n = self.sim.people.uid.len_used
        alive = self.sim.people.alive.raw[:n]
        new = self.between('pc_date_diagnosis', self.days_ago(**self.LOG['since']))
        stage = self.everyone('pc_status')
        out = {'n_men age 35+': int((alive & (d.age_years.raw[:n] >= 35) & (d.sex.raw[:n] == d.sex.code('M'))).sum()),
               'n_newly_diagnosed_prostate_confined1': int((new & (stage == 1)).sum()),
               'n_newly_diagnosed_local_ln': int((new & (stage == 2)).sum()), 'n_newly_diagnosed_metastatic': int((new & (stage == 3)).sum()),
               'n_diagnosed': int((alive & ~np.isnan(self.everyone('pc_date_diagnosis'))).sum())}
        return out

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.pc_status[alive], self.pc_status.code(['prostate_confined', 'local_ln', 'metastatic'])))}


class HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms(CancerHSI):
    """ A PSA test for those not yet diagnosed; if positive (and its consumables are there), a biopsy """
    TREATMENT_ID = 'ProstateCancer_Investigation'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}]
    SYMPTOM = 'urinary'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyser, Hormones', 'Sample Rack', 'Safety Goggles'}

    def apply(self, uids, info):
        m = self.module
        new = np.isnan(m.pc_date_diagnosis[uids])
        todo = uids[new]
        m.pc_date_psa_test[todo] = m.day
        positive = self.run_dx_test('psa_for_prostate_cancer', todo)
        cons = self.get_consumables(todo, m.item_codes['screening_psa_test_optional'])
        todo = todo[positive & cons]
        self.add_equipment(todo, self.USED_EQUIPMENT)
        self.hs.schedule(m.psa_positive, todo, topen=m.day)
        return ~new


class HSI_ProstateCancer_Investigation_Following_Pelvic_Pain(HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms):
    SYMPTOM = 'pelvic_pain'


class HSI_ProstateCancer_Investigation_Following_psa_positive(CancerHSI):
    """ A biopsy, if its consumables are there, and for those found to have cancer, a diagnosis, then treatment or palliative care """
    TREATMENT_ID = 'ProstateCancer_Investigation'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}]
    USED_EQUIPMENT = {'Ultrasound scanning machine', 'Ordinary Microscope', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Analyser, Hormones',
                      'Intravenous Pyelography set', 'Intravenous Pyrography set', 'Apron protective x-ray lead', 'Safety Goggles',
                      'Manual Rotary Microtome', 'Sample Rack', 'Shaker', 'Magnetic resonance imaging (MRI)'}

    def apply(self, uids, info):
        m = self.module
        new = np.isnan(m.pc_date_diagnosis[uids])
        todo = uids[new]
        m.pc_date_biopsy[todo] = m.day
        todo = todo[self.get_consumables(todo, m.item_codes['screening_biopsy_core'], optional_item_codes=m.item_codes['screening_biopsy_endoscopy_cystoscopy_optional'])]
        self.add_equipment(todo, self.USED_EQUIPMENT)
        m.diagnose(todo[self.run_dx_test('biopsy_for_prostate_cancer', todo)])
        return ~new


class HSI_ProstateCancer_StartTreatment(StartTreatment):
    TREATMENT_ID = 'ProstateCancer_Treatment'
    BEDDAYS = 'treatment_beddays'
    FIRST_CHECK = ('months', 'months_to_post_treatment_check')
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Analyser, Hormones', 'Automatic Cell washer', 'Backsplit cotton gown',
                      'Coagulation machine', 'Sterilizing unit, steam, medium, 240 litre', 'Magnetic Stirrer', 'Micropipettes 10 - 100ul', 'Flow Cytometer',
                      'Urethrogram set', 'Intravenous Pyelography set', 'Automatic staining machine'}
    LAST_STAGE_WARNING = 'Cancer is metastatic- aborting HSI_ProstateCancer_StartTreatment,scheduling HSI_ProstateCancer_PalliativeCare'


class HSI_ProstateCancer_PostTreatmentCheck(PostTreatmentCheck):
    TREATMENT_ID = 'ProstateCancer_Treatment'
    NEXT_CHECK = ('years', 'months_between_followup_appointments') # TLO bug (kept to match TLO): months used as years; fix: 'months'
    USED_EQUIPMENT = {'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Analyser, Hormones', 'Coagulation machine', 'Backsplit cotton gown',
                      'Safety Goggles', 'Sample Rack', 'Ultrasound scanning machine'}


class HSI_ProstateCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'ProstateCancer_PalliativeCare'
    BEDDAYS = 'palliative_care_beddays'
    INTERVAL = 'months_between_palliative_care'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand', 'Analyser, Haematology', 'Analyzer, Clinical immunoassay', 'Analyser, Hormones', 'Backsplit cotton gown',
                      'Coagulation machine', 'Automatic Cell washer', 'Sterilizing unit, steam, 39 ltr', 'Safety Goggles', 'Sample Rack'}
