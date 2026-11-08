"""
Breast Cancer Disease Module

Limitations to note:
* Footprints of HSI -- pending input from expert on resources required.
"""
import pandas as pd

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


class BreastCancer(cancer_common.CancerModuleMixin, Module, GenericFirstAppointmentsMixin):
    """Breast Cancer Disease Module (the logic common to the cancer modules is in `cancer_common`)"""

    # Names retained for attributes now held in common containers
    linear_models_for_progession_of_brc_status = cancer_common.alias('progression_lms')
    lm_onset_breast_lump_discernible = cancer_common.alias('onset_lms', 'breast_lump_discernible')
    item_codes_breast_can = cancer_common.alias('item_codes')

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'BreastCancer': Cause(gbd_causes='Breast cancer', label='Cancer (Breast)'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'BreastCancer': Cause(gbd_causes='Breast cancer', label='Cancer (Breast)'),
    }

    PARAMETERS = {
        "init_prop_breast_cancer_stage": Parameter(
            Types.LIST,
            "initial proportions in cancer categories for woman aged 15-29"
        ),
        "init_prop_breast_lump_discernible_breast_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of those with cancer categories that have the symptom breast_lump"
                        "_discernible"
        ),
        "init_prop_with_breast_lump_discernible_diagnosed_breast_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of people that have breast_lump_discernible that have been diagnosed"
        ),
        "init_prop_treatment_status_breast_cancer": Parameter(
            Types.LIST, "initial proportions of people with breast cancer previously treated"
        ),
        "init_prob_palliative_care": Parameter(
            Types.REAL, "initial probability of being under palliative care if in stage 4"
        ),
        "r_stage1_none": Parameter(
            Types.REAL,
            "probabilty per 3 months of incident stage 1 breast, amongst people with no "
            "breast cancer",
        ),
        "rr_stage1_none_age3049": Parameter(
            Types.REAL, "rate ratio for stage1 breast cancer for age 30-49"
        ),
        "rr_stage1_none_agege50": Parameter(
            Types.REAL, "rate ratio for stage1 breast cancer for age 50+"
        ),
        "r_stage2_stage1": Parameter(
            Types.REAL, "probabilty per 3 months of stage 2 breast cancer amongst people with stage 1"
        ),
        "rr_stage2_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 2 breast cancer for people with stage 1 "
            "breast cancer if had curative treatment at stage 1",
        ),
        "r_stage3_stage2": Parameter(
            Types.REAL, "probabilty per 3 months of stage 3 breast cancer amongst people with stage 2"
        ),
        "rr_stage3_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 3 breast cancer for people with stage 2 "
            "breast cancer if had curative treatment at stage 2",
        ),
        "r_stage4_stage3": Parameter(
            Types.REAL, "probabilty per 3 months of stage 4 breast cancer amongst people with stage 3"
        ),
        "rr_stage4_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 4 breast cancer for people with stage 3 "
            "breast cancer if had curative treatment at stage 3",
        ),
        "r_death_breast_cancer": Parameter(
            Types.REAL,
            "probabilty per 3 months of death from breast cancer amongst people with stage 4 breast cancer",
        ),
        "r_breast_lump_discernible_stage1": Parameter(
            Types.REAL, "rate ratio for breast_lump_discernible if have stage 1 breast cancer"
        ),
        "rr_breast_lump_discernible_stage2": Parameter(
            Types.REAL, "rate ratio for breast_lump_discernible if have stage 2 breast cancer"
        ),
        "rr_breast_lump_discernible_stage3": Parameter(
            Types.REAL, "rate ratio for breast_lump_discernible if have stage 3 breast cancer"
        ),
        "rr_breast_lump_discernible_stage4": Parameter(
            Types.REAL, "rate ratio for breast_lump_discernible if have stage 4 breast cancer"
        ),
        "rp_breast_cancer_age3049": Parameter(
            Types.REAL, "relative prevalence at baseline of breast cancer if age3049"
        ),
        "rp_breast_cancer_agege50": Parameter(
            Types.REAL, "relative prevalence at baseline of breast cancer if agege50"
        ),
        "sensitivity_of_biopsy_for_stage1_breast_cancer": Parameter(
            Types.REAL, "sensitivity of biopsy_for diagnosis of stage 1 breast cancer"
        ),
        "sensitivity_of_biopsy_for_stage2_breast_cancer": Parameter(
            Types.REAL, "sensitivity of biopsy_for diagnosis of stage 2 breast cancer"
        ),
        "sensitivity_of_biopsy_for_stage3_breast_cancer": Parameter(
            Types.REAL, "sensitivity of biopsy_for diagnosis of stage 3 breast cancer"
        ),
        "sensitivity_of_biopsy_for_stage4_breast_cancer": Parameter(
            Types.REAL, "sensitivity of biopsy_for diagnosis of stage 4 breast cancer"
        ),
        "health_seeking_odds_ratio_adults": Parameter(
            Types.REAL, "odds ratio for health seeking behavior in adults"
        ),
        "age_threshold_symptom_investigation": Parameter(
            Types.INT, "age threshold for investigating symptoms"
        ),
        "post_intial_treatment_followup_months": Parameter(
            Types.REAL, "months until first post-treatment follow-up"
        ),
        "post_treatment_check_interval_months": Parameter(
            Types.REAL, "interval in months between post-treatment checks"
        ),
        "rp_breast_cancer_age0014": Parameter(
            Types.REAL, "relative prevalence at baseline of breast cancer if 0-14 age group"
        ),
        "initial_polling_start_months": Parameter(
            Types.INT, "months before initial polling event at initialization"
        ),
        "palliative_treatment_interval_months": Parameter(
            Types.INT, "interval between palliative treatment"
        ),
        "main_polling_event_frequency_months": Parameter(
            Types.INT, "frequency between main polling events"
        ),
        "initial_polling_start_months_palliative_care": Parameter(
            Types.INT, "months before palliative care for at initialization"
        ),
        "initial_polling_start_delay_weeks_palliative_care": Parameter(
            Types.INT, "delay in weeks after initial_polling_start_months_palliative_care for "
                       "palliative care at initialization"
        ),
    }

    PROPERTIES = {
        "brc_status": Property(
            Types.CATEGORICAL,
            "Current status of the health condition, breast cancer",
            categories=["none", "stage1", "stage2", "stage3", "stage4"],
        ),

        "brc_date_diagnosis": Property(
            Types.DATE,
            "the date of diagnosis of the breast_cancer (pd.NaT if never diagnosed)"
        ),

        "brc_date_treatment": Property(
            Types.DATE,
            "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"
        ),
        "brc_breast_lump_discernible_investigated": Property(
            Types.BOOL,
            "whether a breast_lump_discernible has been investigated, and cancer missed"
        ),
        "brc_stage_at_which_treatment_given": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment is given (because the treatment only has an effect during the stage"
            "at which it is given).",
            categories=["none", "stage1", "stage2", "stage3", "stage4"],
        ),
        "brc_date_palliative_care": Property(
            Types.DATE,
            "date of first receiving palliative care (pd.NaT is never had palliative care)"
        ),
        "brc_date_death": Property(
            Types.DATE,
            "date of brc death"
        ),
        "brc_new_stage_this_month": Property(
            Types.BOOL,
            "new_stage_this month"
        )
    }

    # ----- Configuration of the common logic (see `cancer_common.CancerModuleMixin`) -----
    PREFIX = 'brc'
    RESOURCE_FILE = "ResourceFile_Breast_Cancer"
    SYMPTOMS = (('breast_lump_discernible', 'health_seeking_odds_ratio_adults', None),)
    INIT_STAGE_PARAM = 'init_prop_breast_cancer_stage'
    # todo: note dysphagia was mis-spelled here in oesophageal cancer module in master so may not be working
    INIT_SYMPTOM_PARAMS = (
        ('breast_lump_discernible', 'init_prop_breast_lump_discernible_breast_cancer_by_stage'),
    )
    INIT_DIAGNOSIS = ('breast_lump_discernible',
                      'init_prop_with_breast_lump_discernible_diagnosed_breast_cancer_by_stage')
    INIT_TREATMENT_PARAM = 'init_prop_treatment_status_breast_cancer'
    INITIAL_POLLING_DELAY_MONTHS = 'initial_polling_start_months'
    POLLING_FREQUENCY_MONTHS = 'main_polling_event_frequency_months'
    DEATH_PARAM = 'r_death_breast_cancer'
    NEW_STAGE_FLAG_PROPERTY = 'brc_new_stage_this_month'
    # Diagnostic test representing the use of a biopsy, conditional on the test being done only to persons with the
    # Symptom, 'breast_lump_discernible'.
    # todo: depends on underlying stage not symptoms
    DX_TESTS = {
        'biopsy_for_breast_cancer_given_breast_lump_discernible': 'sensitivity_of_biopsy_for_stage1_breast_cancer'
    }
    DALY_WT_KEYS = ('stage_1_3', 'stage_1_3_treated', 'stage4', 'stage4_palliative_care')
    PALLIATIVE_CARE_DALY_WT_SAME_AS = 'stage_1_3'
    DALY_STAGES = ('stage1', 'stage2', 'stage3')
    INIT_PALLIATIVE_CARE_TIMING = ('initial_polling_start_months_palliative_care',
                                   'initial_polling_start_delay_weeks_palliative_care')
    MIN_AGE_INVESTIGATION = 'age_threshold_symptom_investigation'

    def _lm_init_any_stage(self, intercept):
        p = self.parameters
        return LinearModel(
            LinearModelType.MULTIPLICATIVE,
            intercept,
            Predictor('sex').when('F', 1.0).otherwise(0.0),
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(30,49)', p['rp_breast_cancer_age3049'])
            .when('.between(0,14)', p['rp_breast_cancer_age0014'])
            .when('.between(50,120)', p['rp_breast_cancer_agege50']),
        )

    def _build_progression_lms(self):
        p = self.parameters
        lm = {
            'stage1': LinearModel(
                LinearModelType.MULTIPLICATIVE,
                p['r_stage1_none'],
                Predictor('sex').when('M', 0.0),
                Predictor('brc_status').when('none', 1.0).otherwise(0.0),
                Predictor('age_years', conditions_are_mutually_exclusive=True)
                .when('.between(0,14)', 0.0)
                .when('.between(30,49)', p['rr_stage1_none_age3049'])
                .when('.between(50,120)', p['rr_stage1_none_agege50'])
            )
        }
        # Progression to the next stage is not possible for those that changed stage already in this polling period
        for from_stage, stage in (('stage1', 'stage2'), ('stage2', 'stage3'), ('stage3', 'stage4')):
            lm[stage] = self._progression_lm(
                p[f'r_{stage}_{from_stage}'], p[f'rr_{stage}_undergone_curative_treatment'], from_stage,
                Predictor('brc_new_stage_this_month').when(True, 0.0).otherwise(1.0)
            )
        return lm

    def _build_onset_lms(self):
        # Linear Model for the onset of breast_lump_discernible, in each 3 month period
        p = self.parameters
        stage1 = p['r_breast_lump_discernible_stage1']
        return {
            'breast_lump_discernible': LinearModel.multiplicative(
                cancer_common.stage_predictor('brc_status', [
                    ('stage1', stage1),
                    ('stage2', p['rr_breast_lump_discernible_stage2'] * stage1),
                    ('stage3', p['rr_breast_lump_discernible_stage3'] * stage1),
                    ('stage4', p['rr_breast_lump_discernible_stage4'] * stage1),
                    ('none', 0.0),
                ])
            )
        }


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class BreastCancerMainPollingEvent(cancer_common.CancerMainPollingEvent):
    """
    Regular event that updates all breast cancer properties for population:
    * Acquisition and progression of breast Cancer
    * Symptom Development according to stage of breast Cancer
    * Deaths from breast Cancer for those in stage4
    """


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class HSI_BreastCancer_Investigation_Following_breast_lump_discernible(
    cancer_common.InvestigationMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with the symptom
    breast_lump_discernible.
    This event begins the investigation that may result in diagnosis of breast Cancer and the scheduling of
    treatment or palliative care.
    It is for people with the symptom breast_lump_discernible.
    """
    TREATMENT_ID = "BreastCancer_Investigation"
    APPT_FOOTPRINT = {"Over5OPD": 1, "Mammography": 1}
    ACCEPTED_FACILITY_LEVEL = '3'  # Biopsy only available at level 3 and above.
    SYMPTOM = 'breast_lump_discernible'
    # Use a biopsy to diagnose whether the person has breast Cancer
    DX_TEST = 'biopsy_for_breast_cancer_given_breast_lump_discernible'
    CONSUMABLES_CORE = 'screening_biopsy_core'
    INVESTIGATED_FLAG_PROPERTY = 'brc_breast_lump_discernible_investigated'
    # Equipment for breast cancer biopsy and diagnosis
    EQUIPMENT = {
        'Ultrasound scanning machine',
        'Ordinary Microscope',
        'Cusco\'s/ bivalved Speculum',
        'Biological Microscopes',
        'Examination couch',
        'Lamp, Anglepoise',
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Anatomical marker L-R',
        'Analyser, Hormones',
        'Apron protective x-ray lead',
        'Safety Goggles',
        'Magnetic resonance imaging (MRI)',
        'Manual Rotary Microtome',
        'Sample Rack',
        'Shaker'
    }


class HSI_BreastCancer_StartTreatment(cancer_common.StartTreatmentMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_BreastCancer_Investigation_Following_breast_lump_discernible following a diagnosis of
    breast Cancer. It initiates the treatment of breast Cancer.
    It is only for persons with a cancer that is not in stage4 and who have been diagnosed.
    """
    TREATMENT_ID = "BreastCancer_Treatment"
    BEDDAYS = 5
    LAST_STAGE_WARNING = ("Cancer is in stage 4 - aborting HSI_breastCancer_StartTreatment,"
                          "scheduling HSI_BreastCancer_PalliativeCare")
    # Additional breast cancer treatment equipment
    EQUIPMENT = {
        'Infusion pump',
        'Drip stand',
        'Pulse oximeter',
        'Blood pressure machine',
        'Laparotomy Set',
        'Examination couch',
        'Light, operating, mobile',
        'Trolley, emergency',
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Automatic Cell washer',
        'Backsplit cotton gown',
        'Coagulation machine',
        'Sterilizing unit, steam, medium, 240 litre',
        'Magnetic Stirrer',
        'Micropipettes 10 - 100ul',
        'Flow Cytometer',
        'Bone Densitometry',
        'Automatic staining machine'
    }
    USES_CHEMOTHERAPY = True
    POST_TREATMENT_CHECK_DELAY = ('months', 'post_intial_treatment_followup_months')


class HSI_BreastCancer_PostTreatmentCheck(cancer_common.PostTreatmentCheckMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_BreastCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for breast Cancer.
    If the person has developed cancer to stage4, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """
    TREATMENT_ID = "BreastCancer_Treatment"
    # Equipment for breast cancer follow-up monitoring
    EQUIPMENT = {
        'Ultrasound scanning machine',
        'Examination couch',
        'Lamp, Anglepoise',
        'Ordinary Microscope',
        'Blood pressure machine',
        'Pulse oximeter',
        'Computed Tomography',
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Analyser, Hormones',
        'Coagulation machine',
        'Bone Densitometry',
        'Backsplit cotton gown',
        'Safety Goggles',
        'Sample Rack'
    }
    # NOTE: interval of check-ups could be subject to reivew.
    NEXT_CHECK_DELAY = ('months', 'post_treatment_check_interval_months')


class HSI_BreastCancer_PalliativeCare(cancer_common.PalliativeCareMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_BreastCancer_Investigation_Following_breast_lump_discernible following a diagnosis of breast Cancer at stage4.
    * HSI_BreastCancer_PostTreatmentCheck following progression to stage4 during treatment.
    * Itself for the continuance of care.
    It is only for persons with a cancer in stage4.
    """
    TREATMENT_ID = "BreastCancer_PalliativeCare"
    BEDDAYS = 15
    # Equipment for palliative care
    EQUIPMENT = {
        'Infusion pump',
        'Drip stand',
        'Bed, adult',
        'Mattress for hospital bed',
        'Blood pressure machine',
        'Pulse oximeter',
        'Trolley, emergency',
        'Examination couch',
        'Stethoscope',
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Backsplit cotton gown',
        'Coagulation machine',
        'Automatic Cell washer',
        'Sterilizing unit, steam, 39 ltr',
        'Safety Goggles',
        'Sample Rack'
    }
    REPEAT_INTERVAL_MONTHS = 'palliative_treatment_interval_months'


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class BreastCancerLoggingEvent(cancer_common.CancerLoggingEvent):
    """The only logging event for this module (repeats every 30 days)"""
    REPEAT = ('days', 30)
    SINCE_LAST_LOG_OFFSET = {'days': 29}
    DEATHS_KEY = 'death_breast_cancer_since_last_log'
    DESCRIPTION = 'summary statistics for breast cancer'

    def additional_stats(self, df, date_lastlog, date_now):
        stages = ('stage1', 'stage2', 'stage3', 'stage4')
        newly_diagnosed = self.newly_diagnosed_by_stage(df, 'brc_status', 'brc_date_diagnosis', date_lastlog,
                                                        date_now, stages)
        return {
            'n women age 15+': (df.is_alive & (df.age_years >= 15) & (df.sex == 'F')).sum(),
            **{f'n_newly_diagnosed_{stage}': n for stage, n in zip(stages, newly_diagnosed)},
            **self.diagnosed_by_age_group(df, 'brc_date_diagnosis'),
            'n_diagnosed': (df.is_alive & ~pd.isnull(df.brc_date_diagnosis)).sum(),
        }


# Connect the module to its event classes (used by the common logic)
BreastCancer.MainPollingEvent = BreastCancerMainPollingEvent
BreastCancer.LoggingEvent = BreastCancerLoggingEvent
BreastCancer.HSI_StartTreatment = HSI_BreastCancer_StartTreatment
BreastCancer.HSI_PostTreatmentCheck = HSI_BreastCancer_PostTreatmentCheck
BreastCancer.HSI_PalliativeCare = HSI_BreastCancer_PalliativeCare
BreastCancer.INVESTIGATIONS = {
    'breast_lump_discernible': HSI_BreastCancer_Investigation_Following_breast_lump_discernible,
}
