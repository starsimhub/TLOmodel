"""
Bladder Cancer Disease Module

Limitations to note:
* Needs to represent the DxTest 'cystoscopy_blood_urine_bladder_cancer' requires use of a cystoscope
* Footprints of HSI -- pending input from expert on resources required.
"""
from tlo import Module, Parameter, Property, Types, logging
from tlo.events import IndividualScopeEventMixin
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata, cancer_common
from tlo.methods.causes import Cause
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin

# NB. The events defined in this module log (via `cancer_common`) to this logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class BladderCancer(cancer_common.CancerModuleMixin, Module, GenericFirstAppointmentsMixin):
    """Bladder Cancer Disease Module (the logic common to the cancer modules is in `cancer_common`)"""

    # Names retained for attributes now held in common containers
    linear_models_for_progession_of_bc_status = cancer_common.alias('progression_lms')
    lm_onset_blood_urine = cancer_common.alias('onset_lms', 'blood_urine')
    lm_onset_pelvic_pain = cancer_common.alias('onset_lms', 'pelvic_pain')
    item_codes_bladder_can = cancer_common.alias('item_codes')

    INIT_DEPENDENCIES = {'Demography', 'Lifestyle', 'HealthSystem', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Schisto'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'BladderCancer': Cause(gbd_causes='Bladder cancer', label='Cancer (Bladder)'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'BladderCancer': Cause(gbd_causes='Bladder cancer', label='Cancer (Bladder)'),
    }

    PARAMETERS = {
        "init_prop_bladder_cancer_stage": Parameter(
            Types.LIST,
            "initial proportions in bladder cancer categories for person aged 15-19 and no tobacco and no schisto_h"
        ),
        "init_prop_blood_urine_bladder_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of those with bladder cancer categories that have the symptom blood urine"
        ),
        "init_prop_pelvic_pain_bladder_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of those with bladder cancer categories that have pelvic pain"
        ),
        "init_prop_with_blood_urine_diagnosed_bladder_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of people that have symptom of blood urine that have been diagnosed"
        ),
        "init_prop_with_pelvic_pain_diagnosed_bladder_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of people that have symptom of pelvic pain that have been diagnosed"
        ),
        "init_prop_treatment_status_bladder_cancer": Parameter(
            Types.LIST, "initial proportions of people with bladder cancer that had initiated treatment"
        ),
        "init_prob_palliative_care": Parameter(
            Types.REAL, "initial probability of being under palliative care if in metastatic"
        ),
        "r_tis_t1_bladder_cancer_none": Parameter(
            Types.REAL,
            "probability per 3 months of incident tis_t1 bladder cancer, amongst people with no bladder cancer"
            "(for person aged 15-19 and no tobacco and no schisto_h)",
        ),
        "rr_tis_t1_bladder_cancer_none_age3049": Parameter(
            Types.REAL, "rate ratio for tis_t1 bladder cancer for age 30-49"
        ),
        "rr_tis_t1_bladder_cancer_none_age5069": Parameter(
            Types.REAL, "rate ratio for tis_t1 bladder cancer for age 50-69"
        ),
        "rr_tis_t1_bladder_cancer_none_agege70": Parameter(
            Types.REAL, "rate ratio for tis_t1 bladder cancer for age 70+"
        ),
        "rr_tis_t1_bladder_cancer_none_tobacco": Parameter(
            Types.REAL, "rate ratio for tis_t1 bladder cancer for tobacco smokers"
        ),
        "rr_tis_t1_bladder_cancer_none_schisto_h": Parameter(
            Types.REAL, "rate ratio for tis_t1 bladder cancer for schisto_h"
        ),
        "r_t2p_bladder_cancer_tis_t1": Parameter(
            Types.REAL,
            "probability per 3 months of t2+ bladder cancer, amongst people with tis_t1 bladder cancer",
        ),
        "rr_t2p_bladder_cancer_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for t2+ bladder cancer for people with tis_t1 bladder cancer "
            "if had curative treatment at tis_t1 bladder cancer stage",
        ),
        "r_metastatic_t2p_bladder_cancer": Parameter(
            Types.REAL, "probability per 3 months of metastatic bladder cancer amongst people with t2+ bladder cancer"
        ),
        "rr_metastatic_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for metastatic bladder cancer for people with t2+ bladder cancer "
            "if had curative treatment at t2+ bladder cancer stage",
        ),
        "rate_palliative_care_metastatic": Parameter(
            Types.REAL, "prob palliative care this 3 month period if metastatic bladder cancer"
        ),
        "r_death_bladder_cancer": Parameter(
            Types.REAL,
            "probability per 3 months of death from bladder cancer amongst people with metastatic bladder cancer",
        ),
        "r_blood_urine_tis_t1_bladder_cancer": Parameter(
            Types.REAL, "probability per 3 months of blood_urine in a person with tis_t1 bladder cancer"
        ),
        "rr_blood_urine_t2p_bladder_cancer": Parameter(
            Types.REAL, "rate ratio for blood_urine if have t2p bladder cancer"
        ),
        "rr_blood_urine_metastatic_bladder_cancer": Parameter(
            Types.REAL, "rate ratio for blood_urine if have metastatic bladder cancer"
        ),
        "r_pelvic_pain_tis_t1_bladder_cancer": Parameter(
            Types.REAL, "probability per 3 months of pelvic_pain in a person with tis_t1 bladder cancer"
        ),
        "rr_pelvic_pain_t2p_bladder_cancer": Parameter(
            Types.REAL, "rate ratio for pelvic_pain if have t2p bladder cancer"
        ),
        "rr_pelvic_pain_metastatic_bladder_cancer": Parameter(
            Types.REAL, "rate ratio for pelvic_pain if have metastatic bladder cancer"
        ),
        "rp_bladder_cancer_age3049": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 30-49"
        ),
        "rp_bladder_cancer_age5069": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 50-69"
        ),
        "rp_bladder_cancer_agege70": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 70+"
        ),
        "rp_bladder_cancer_tobacco": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer if tobacco"
        ),
        "rp_bladder_cancer_schisto_h": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer if schisto_h"
        ),
        "sensitivity_of_cystoscopy_for_bladder_cancer_blood_urine": Parameter(
            Types.REAL, "sensitivity of cystoscopy_for diagnosis of bladder cancer given blood urine"
        ),
        "sensitivity_of_cystoscopy_for_bladder_cancer_pelvic_pain": Parameter(
            Types.REAL, "sensitivity of cystoscopy_for diagnosis of bladder cancer given pelvic pain"
        ),
        "odds_ratio_health_seeking_blood_urine": Parameter(
            Types.REAL, "odds ratio for health seeking behavior in adults with blood urine symptom"
        ),
        "odds_ratio_health_seeking_pelvic_pain": Parameter(
            Types.REAL, "odds ratio for health seeking behavior in adults with pelvic pain symptom"
        ),
        "initial_polling_start_months_palliative_care": Parameter(
            Types.INT, "time in months for scheduling initial palliative care appointments"
        ),
        "initial_polling_start_delay_weeks_palliative_care": Parameter(
            Types.INT, "time after initial_polling_start_months_palliative_care in which pal. care "
                       " can begin"
        ),
        "post_treatment_check_interval_months": Parameter(
            Types.INT, "interval in months for first post-treatment check"
        ),
        "post_treatment_followup_interval_months": Parameter(
            Types.INT, "interval in months for subsequent post-treatment follow-up appointments"
        ),
        "palliative_care_repeat_interval_months": Parameter(
            Types.INT, "interval in months for repeating palliative care appointments"
        ),
        "main_polling_frequency_months": Parameter(
            Types.INT, "frequency in months for main polling event"
        ),
        "delay_initial_main_polling_event_days": Parameter(
            Types.INT, "delay in months for initial main polling event"
        ),
        "beddays_treatment": Parameter(
            Types.INT, "number of bed days required for bladder cancer treatment"
        ),
        "beddays_palliative_care": Parameter(
            Types.INT, "number of bed days required for palliative care"
        ),
        "min_age_investigation": Parameter(
            Types.INT, "minimum age in years for bladder cancer investigation"
        )
    }

    PROPERTIES = {
        "bc_status": Property(
            Types.CATEGORICAL,
            "Current status of the health condition, bladder cancer",
            categories=["none", "tis_t1", "t2p", "metastatic"],
        ),
        "bc_date_diagnosis": Property(
            Types.DATE,
            "the date of diagnosis of the bladder cancer (pd.NaT if never diagnosed)"
        ),
        "bc_date_treatment": Property(
            Types.DATE,
            "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"
        ),
        "bc_stage_at_which_treatment_given": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment is given (because the treatment only has an effect during the stage"
            "at which it is given ",
            categories=["none", "tis_t1", "t2p", "metastatic"],
        ),
        "bc_date_palliative_care": Property(
            Types.DATE,
            "date of first receiving palliative care (pd.NaT is never had palliative care)"
        ),
        "bc_date_death": Property(
            Types.DATE,
            "date bc death"
        )
    }

    # ----- Configuration of the common logic (see `cancer_common.CancerModuleMixin`) -----
    PREFIX = 'bc'
    RESOURCE_FILE = "ResourceFile_Bladder_Cancer"
    SYMPTOMS = (
        ('blood_urine', 'odds_ratio_health_seeking_blood_urine', True),
        ('pelvic_pain', 'odds_ratio_health_seeking_pelvic_pain', True),
    )
    INIT_STAGE_PARAM = 'init_prop_bladder_cancer_stage'
    INIT_SYMPTOM_PARAMS = (
        ('blood_urine', 'init_prop_blood_urine_bladder_cancer_by_stage'),
        ('pelvic_pain', 'init_prop_pelvic_pain_bladder_cancer_by_stage'),
    )
    # NB. Only those with the symptom blood_urine are diagnosed at initialisation
    INIT_DIAGNOSIS = ('blood_urine', 'init_prop_with_blood_urine_diagnosed_bladder_cancer_by_stage')
    INIT_TREATMENT_PARAM = 'init_prop_treatment_status_bladder_cancer'
    # NB. The stage at which treatment is begun at initialisation is assumed to be t2p (not the current stage)
    INIT_STAGE_TREATED = 't2p'
    INITIAL_POLLING_DELAY_MONTHS = 'delay_initial_main_polling_event_days'
    POLLING_FREQUENCY_MONTHS = 'main_polling_frequency_months'
    DEATH_PARAM = 'r_death_bladder_cancer'
    # Diagnostic tests representing the use of a cystoscope to diagnose bladder cancer, conditional on the test being
    # done only to persons with the symptom 'blood_urine' or 'pelvic_pain'.
    DX_TESTS = {
        'cystoscopy_for_bladder_cancer_given_blood_urine': 'sensitivity_of_cystoscopy_for_bladder_cancer_blood_urine',
        'cystoscopy_for_bladder_cancer_given_pelvic_pain': 'sensitivity_of_cystoscopy_for_bladder_cancer_pelvic_pain',
    }
    # todo: may need to consider reducing daly weight for early (tis_t1) as physical symptoms are unlikely
    DALY_WT_KEYS = ('tis_t1_t2p', 'tis_t1_t2p_treated', 'metastatic', 'metastatic_palliative_care')
    PALLIATIVE_CARE_DALY_WT_SAME_AS = 'tis_t1_t2p'
    DALY_STAGES = ('tis_t1', 't2p')
    INIT_PALLIATIVE_CARE_TIMING = ('initial_polling_start_months_palliative_care',
                                   'initial_polling_start_delay_weeks_palliative_care')
    MIN_AGE_INVESTIGATION = 'min_age_investigation'

    def _lm_init_any_stage(self, intercept):
        p = self.parameters
        predictors = [
            Predictor('li_tob').when(True, p['rp_bladder_cancer_tobacco']),
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(30,49)', p['rp_bladder_cancer_age3049'])
            .when('.between(50,69)', p['rp_bladder_cancer_age5069'])
            .when('.between(70,120)', p['rp_bladder_cancer_agege70'])
            .when('.between(0,14)', 0.0)
        ]
        conditional_predictors = [
            Predictor('ss_sh_infection_status').when('Heavy-infection', p['rp_bladder_cancer_schisto_h']),
        ] if "Schisto" in self.sim.modules else []
        return LinearModel(LinearModelType.MULTIPLICATIVE, intercept, *(predictors + conditional_predictors))

    def _build_progression_lms(self):
        p = self.parameters
        predictors = [
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(30,49)', p['rp_bladder_cancer_age3049'])
            .when('.between(50,69)', p['rp_bladder_cancer_age5069'])
            .when('.between(70,120)', p['rp_bladder_cancer_agege70'])
            .when('.between(0,14)', 0.0),
            Predictor('li_tob').when(True, p['rr_tis_t1_bladder_cancer_none_tobacco']),
            # todo:
            # Predictor('tmp_').when(True, p['rr_tis_t1_bladder_cancer_none_ex_alc']),
            Predictor('bc_status').when('none', 1.0).otherwise(0.0),
        ]
        conditional_predictors = [
            Predictor('ss_sh_infection_status').when('Heavy-infection', p['rp_bladder_cancer_schisto_h']),
        ] if "Schisto" in self.sim.modules else []
        return {
            'tis_t1': LinearModel(LinearModelType.MULTIPLICATIVE, p['r_tis_t1_bladder_cancer_none'],
                                  *(predictors + conditional_predictors)),
            't2p': self._progression_lm(p['r_t2p_bladder_cancer_tis_t1'],
                                        p['rr_t2p_bladder_cancer_undergone_curative_treatment'], 'tis_t1'),
            'metastatic': self._progression_lm(p['r_metastatic_t2p_bladder_cancer'],
                                               p['rr_metastatic_undergone_curative_treatment'], 't2p'),
        }

    def _build_onset_lms(self):
        # Linear Models for the onset of blood_urine and of pelvic_pain, in each 3 month period
        p = self.parameters
        return {
            symptom: LinearModel(
                LinearModelType.MULTIPLICATIVE,
                p[f'r_{symptom}_tis_t1_bladder_cancer'],
                cancer_common.stage_predictor('bc_status', [
                    ('tis_t1', 1.0),
                    ('t2p', p[f'rr_{symptom}_t2p_bladder_cancer']),
                    ('metastatic', p[f'rr_{symptom}_metastatic_bladder_cancer']),
                    ('none', 0.0),
                ])
            )
            for symptom in ('blood_urine', 'pelvic_pain')
        }


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class BladderCancerMainPollingEvent(cancer_common.CancerMainPollingEvent):
    """
    Regular event that updates all bladder cancer properties for population:
    * Acquisition and progression of bladder Cancer
    * Symptom Development according to stage of bladder Cancer
    * Deaths from bladder Cancer for those in metastatic
    """


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class HSI_BladderCancer_Investigation_Following_Blood_Urine(
    cancer_common.InvestigationMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with the symptom
    blood_urine.
    This event begins the investigation that may result in diagnosis of Bladder Cancer and the scheduling of
    treatment or palliative care.
    It is for people with the symptom blood_urine.
    """
    TREATMENT_ID = "BladderCancer_Investigation"
    SYMPTOM = 'blood_urine'
    # Use a cystoscope to diagnose whether the person has bladder Cancer:
    DX_TEST = 'cystoscopy_for_bladder_cancer_given_blood_urine'
    CONSUMABLES_CORE = 'screening_cystoscopy_core'
    EQUIPMENT = {
        'Cystoscope',
        'Ordinary Microscope',
        'Ultrasound scanning machine',
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Sample Rack',
        'Safety Goggles'
    }


class HSI_BladderCancer_Investigation_Following_pelvic_pain(HSI_BladderCancer_Investigation_Following_Blood_Urine):
    """As HSI_BladderCancer_Investigation_Following_Blood_Urine, but for people with the symptom pelvic_pain."""
    SYMPTOM = 'pelvic_pain'
    DX_TEST = 'cystoscopy_for_bladder_cancer_given_pelvic_pain'


class HSI_BladderCancer_StartTreatment(cancer_common.StartTreatmentMixin, HSI_Event, IndividualScopeEventMixin):
    """
    Scheduled by HSI_bladderCancer_Investigation_Following_blood_urine or pelvic pain following a
    diagnosis of bladder Cancer using cystoscopy. It initiates the treatment of bladder Cancer.
    It is only for persons with a cancer that is not in metastatic and who have been diagnosed.
    """
    TREATMENT_ID = "BladderCancer_Treatment"
    BEDDAYS = 'beddays_treatment'
    LAST_STAGE_WARNING = ("Cancer is metastatic - aborting HSI_BladderCancer_StartTreatment,"
                          "scheduling HSI_BladderCancer_PalliativeCare")
    # Additional cancer treatment equipment for bladder cancer surgery
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'Analyser, Hormones',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Cystoscope',
        'Sample Rack',
        'Ordinary Microscope',
        'Safety Goggles'
    }
    # NB. The parameter (named as months) is used as a number of years
    POST_TREATMENT_CHECK_DELAY = ('years', 'post_treatment_check_interval_months')


class HSI_BladderCancer_PostTreatmentCheck(
    cancer_common.PostTreatmentCheckMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    Scheduled by HSI_BladderCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for Bladder Cancer.
    If the person has developed cancer to metastatic, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """
    TREATMENT_ID = "BladderCancer_Treatment"
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Cystoscope',
        'Sample Rack',
        'Safety Goggles'
    }
    # NB. The parameter (named as months) is used as a number of years
    NEXT_CHECK_DELAY = ('years', 'post_treatment_followup_interval_months')


class HSI_BladderCancer_PalliativeCare(cancer_common.PalliativeCareMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_bladderCancer_Investigation_Following_blood_urine following a diagnosis of bladder Cancer at metastatic.
    * HSI_bladderCancer_PostTreatmentCheck following progression to metastatic during treatment.
    * Itself for the continuance of care.
    It is only for persons with a cancer in metastatic.
    """
    TREATMENT_ID = "BladderCancer_PalliativeCare"
    BEDDAYS = 'beddays_palliative_care'
    EQUIPMENT = {
        'Infusion pump',
        'Drip stand',
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Sample Rack',
        'Safety Goggles'
    }
    REPEAT_INTERVAL_MONTHS = 'palliative_care_repeat_interval_months'


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class BladderCancerLoggingEvent(cancer_common.CancerLoggingEvent):
    """The only logging event for this module (repeats every 1 month)"""
    REPEAT = ('months', 1)
    LOG_PALLIATIVE_BY_STAGE = False
    DEATHS_KEY = 'death_bladder_cancer_since_last_log'


# Connect the module to its event classes (used by the common logic)
BladderCancer.MainPollingEvent = BladderCancerMainPollingEvent
BladderCancer.LoggingEvent = BladderCancerLoggingEvent
BladderCancer.HSI_StartTreatment = HSI_BladderCancer_StartTreatment
BladderCancer.HSI_PostTreatmentCheck = HSI_BladderCancer_PostTreatmentCheck
BladderCancer.HSI_PalliativeCare = HSI_BladderCancer_PalliativeCare
BladderCancer.INVESTIGATIONS = {
    'blood_urine': HSI_BladderCancer_Investigation_Following_Blood_Urine,
    'pelvic_pain': HSI_BladderCancer_Investigation_Following_pelvic_pain,
}
