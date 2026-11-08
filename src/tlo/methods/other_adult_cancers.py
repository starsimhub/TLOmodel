"""
Other_adult Cancer Disease Module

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


class OtherAdultCancer(cancer_common.CancerModuleMixin, Module, GenericFirstAppointmentsMixin):
    """Other Adult Cancers Disease Module (the logic common to the cancer modules is in `cancer_common`)"""

    # Names retained for attributes now held in common containers
    linear_models_for_progession_of_oac_status = cancer_common.alias('progression_lms')
    lm_onset_early_other_adult_ca_symptom = cancer_common.alias('onset_lms', 'early_other_adult_ca_symptom')
    item_codes_other_can = cancer_common.alias('item_codes')

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    gbd_causes_of_cancer_represented_in_this_module = [
        'Other malignant neoplasms',
        'Nasopharynx cancer',
        'Other pharynx cancer',
        'Gallbladder and biliary tract cancer',
        'Pancreatic cancer',
        'Malignant skin melanoma',
        'Non-melanoma skin cancer',
        'Ovarian cancer',
        'Testicular cancer',
        'Kidney cancer',
        # 'Brain and central nervous system cancer',
        'Thyroid cancer',
        'Mesothelioma',
        'Hodgkin lymphoma',
        'Non-Hodgkin lymphoma',
        'Multiple myeloma',
        'Leukemia',
        'Other neoplasms',
        'Uterine cancer',
        'Colon and rectum cancer',
        'Lip and oral cavity cancer',
        'Stomach cancer',
        'Liver cancer']

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'OtherAdultCancer': Cause(gbd_causes=gbd_causes_of_cancer_represented_in_this_module, label='Cancer (Other)')
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'OtherAdultCancer': Cause(gbd_causes=gbd_causes_of_cancer_represented_in_this_module, label='Cancer (Other)')
    }

    PARAMETERS = {
        "init_prop_early_other_adult_ca_symptom_other_adult_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of those with other adult cancer categories that have other "
                        "adult_ca_symptom"
        ),
        "in_prop_other_adult_cancer_stage": Parameter(
            Types.LIST,
            "initial proportions in other adult cancer stages for person aged 15-29"
        ),
        "init_prop_with_early_other_adult_ca_symptom_diagnosed_by_stage": Parameter(
            Types.LIST, "initial proportions of people that have symptom of other_adult_ca_symptom that "
                        "have been diagnosed"
        ),
        "init_prop_treatment_status_other_adult_cancer": Parameter(
            Types.LIST, "initial proportions of people with other_adult cancer previously given treatment"
        ),
        "init_prob_palliative_care": Parameter(
            Types.REAL, "initial probability of being under palliative care if in metastatic"
        ),
        "r_site_confined_none": Parameter(
            Types.REAL,
            "probabilty per 3 months of incident site_confined other_adult cancer amongst people age 15-29 with no "
            "other adult cancer",
        ),
        "rr_site_confined_age3049": Parameter(
            Types.REAL, "rate ratio for site-confined other_adult cancer for age 30-49"
        ),
        "rr_site_confined_age5069": Parameter(
            Types.REAL, "rate ratio for site-confined other_adult cancer for age 50-69"
        ),
        "rr_site_confined_agege70": Parameter(
            Types.REAL, "rate ratio for site-confined other_adult cancer for age ge 70"
        ),
        "rr_site_confined_hiv": Parameter(
            Types.REAL, "rate ratio for site-confined other_adult_cancer if infected with HIV"
        ),
        "r_local_ln_site_confined_other_adult_ca": Parameter(
            Types.REAL,
            "probabilty per 3 months of local ln other_adult cancer amongst people with site confined",
        ),
        "rr_local_ln_other_adult_ca_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for local_ln for people with site_confined "
            "if had curative treatment at site_confined stage",
        ),
        "r_metastatic_local_ln": Parameter(
            Types.REAL, "probabilty per 3 months of metastatic other_adult cancer amongst people with local_ln"
        ),
        "rr_metastatic_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for metastatic Other_adult cancer for people with local_ln"
            "Other_adult cancer if had curative treatment at local_ln",
        ),
        "r_death_other_adult_cancer": Parameter(
            Types.REAL,
            "probabilty per 3 months of death from other adult cancer mongst people with metastatic other_adult cancer",
        ),
        "r_early_other_adult_ca_symptom_site_confined_other_adult_ca": Parameter(
            Types.REAL,
            "probability per 3 months of other_adult_ca_symptom in a person with site confined other_adult cancer"
        ),
        "rr_early_other_adult_ca_symptom_local_ln_other_adult_ca": Parameter(
            Types.REAL, "rate ratio for other_adult_ca_symptom if have high grade other_adult cancer"
        ),
        "rr_early_other_adult_ca_symptom_metastatic_other_adult_ca": Parameter(
            Types.REAL, "rate ratio for other_adult_ca_symptom if have metastatic other_adult cancer"
        ),
        "rp_other_adult_cancer_age3049": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 30-49"
        ),
        "rp_other_adult_cancer_age5069": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 50-69"
        ),
        "rp_other_adult_cancer_agege70": Parameter(
            Types.REAL, "relative prevalence at baseline of bladder cancer/cancer age 70+"
        ),
        "sensitivity_of_diagnostic_device_for_other_adult_cancer_with_other_adult_ca_site_confined": Parameter(
            Types.REAL, "sensitivity of diagnostic_device_for diagnosis of other_adult cancer for those with "
                        "other_adult_ca_site-confined"
        ),
        "sensitivity_of_diagnostic_device_for_other_adult_cancer_with_other_adult_ca_local_ln": Parameter(
            Types.REAL, "sensitivity of diagnostic_device_for diagnosis of other_adult cancer for those with "
                        "other_adult_local_ln"
        ),
        "sensitivity_of_diagnostic_device_for_other_adult_cancer_with_other_adult_ca_metastatic": Parameter(
            Types.REAL, "sensitivity of diagnostic_device_for diagnosis of other_adult cancer for those with "
                        "other_adult_ca metastatic"
        ),
        "odds_ratio_health_seeking_in_adults_early_other_adult_ca_symptom": Parameter(
            Types.REAL, "odds ratio for health seeking in adults with early other adult cancer symptom"
        ),
        "post_treatment_check_months": Parameter(
            Types.REAL, "months to first post-treatment check appointment"
        ),
        "follow_up_appt_months": Parameter(
            Types.REAL, "months between follow-up appointments after treatment"
        ),
        "palliative_care_interval_months": Parameter(
            Types.REAL, "months between palliative care appointments"
        ),
        "treatment_bed_days": Parameter(
            Types.REAL, "number of bed days required for cancer treatment"
        ),
        "palliative_care_bed_days": Parameter(
            Types.REAL, "number of bed days required for palliative care"
        ),
        "min_age_adult_cancer": Parameter(
            Types.REAL, "minimum age for adult cancer"
        ),
        "initial_polling_start_months": Parameter(
            Types.INT, "initial polling months delay"
        ),
        "initial_polling_start_months_palliative_care": Parameter(
            Types.REAL, "initial polling months delay for pal care"
        ),
        "initial_polling_start_delay_weeks_palliative_care": Parameter(
            Types.REAL, "week delay after initial_polling_start_months_palliative_care for initial pal care"
        ),
        "main_polling_event_frequency_months": Parameter(
            Types.REAL, "frequency of main polling event"
        ),
    }

    PROPERTIES = {
        "oac_status": Property(
            Types.CATEGORICAL,
            "Current status of the health condition, other_adult cancer",
            categories=["none", "site_confined", "local_ln", "metastatic"],
        ),

        "oac_date_diagnosis": Property(
            Types.DATE,
            "the date of diagnosis of the other_adult_cancer (pd.NaT if never diagnosed)"
        ),

        "oac_date_treatment": Property(
            Types.DATE,
            "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"
        ),

        "oac_stage_at_which_treatment_given": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment is given (because the treatment only has an effect during the stage"
            "at which it is given.",
            categories=["none", "site_confined", "local_ln", "metastatic"],
        ),
        "oac_date_palliative_care": Property(
            Types.DATE,
            "date of first receiving palliative care (pd.NaT is never had palliative care)"
        ),
        "oac_date_death": Property(
            Types.DATE,
            "date of oac death"
        )
    }

    # ----- Configuration of the common logic (see `cancer_common.CancerModuleMixin`) -----
    PREFIX = 'oac'
    RESOURCE_FILE = "ResourceFile_Other_Adult_Cancers"
    SYMPTOMS = (
        ('early_other_adult_ca_symptom', 'odds_ratio_health_seeking_in_adults_early_other_adult_ca_symptom', True),
    )
    INIT_STAGE_PARAM = 'in_prop_other_adult_cancer_stage'
    INIT_SYMPTOM_PARAMS = (
        ('early_other_adult_ca_symptom', 'init_prop_early_other_adult_ca_symptom_other_adult_cancer_by_stage'),
    )
    INIT_DIAGNOSIS = ('early_other_adult_ca_symptom', 'init_prop_with_early_other_adult_ca_symptom_diagnosed_by_stage')
    INIT_TREATMENT_PARAM = 'init_prop_treatment_status_other_adult_cancer'
    # NB. The stage at which treatment is begun at initialisation is assumed to be site_confined
    INIT_STAGE_TREATED = 'site_confined'
    INITIAL_POLLING_DELAY_MONTHS = 'initial_polling_start_months'
    POLLING_FREQUENCY_MONTHS = 'main_polling_event_frequency_months'
    DEATH_PARAM = 'r_death_other_adult_cancer'
    # Diagnostic test representing the use of a diagnostic_device, conditional on the test being done only to persons
    # with the Symptom, 'early_other_adult_ca_symptom'.
    # todo: note dependent on underlying status not symptoms + add for other stages
    DX_TESTS = {
        'diagnostic_device_for_other_adult_cancer_given_other_adult_ca_symptom':
            'sensitivity_of_diagnostic_device_for_other_adult_cancer_with_other_adult_ca_site_confined',
    }
    #  todo: maybe the daly weight for those untreated is too high for early cancer
    DALY_WT_KEYS = ('site_confined_local_ln', 'site_confined_local_ln_treated', 'metastatic',
                    'metastatic_palliative_care')
    PALLIATIVE_CARE_DALY_WT_SAME_AS = 'site_confined_local_ln_treated'
    DALY_STAGES = ('site_confined', 'local_ln')
    INIT_PALLIATIVE_CARE_TIMING = ('initial_polling_start_months_palliative_care',
                                   'initial_polling_start_delay_weeks_palliative_care')
    MIN_AGE_INVESTIGATION = 'min_age_adult_cancer'

    def _lm_init_any_stage(self, intercept):
        p = self.parameters
        return LinearModel(
            LinearModelType.MULTIPLICATIVE,
            intercept,
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(30,49)', p['rp_other_adult_cancer_age3049'])
            .when('.between(50,69)', p['rp_other_adult_cancer_age5069'])
            .when('.between(70,120)', p['rp_other_adult_cancer_agege70'])
            .when('.between(0,14)', 0.0)
        )

    def _build_progression_lms(self):
        p = self.parameters
        predictors = [
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(30,49)', p['rr_site_confined_age3049'])
            .when('.between(50,69)', p['rr_site_confined_age5069'])
            .when('.between(0,14)', 0.0)
            .when('.between(70,120)', p['rr_site_confined_agege70']),
            Predictor('oac_status').when('none', 1.0).otherwise(0.0)
        ]
        conditional_predictors = [
            Predictor().when(
                'hv_inf & '
                '(hv_art != "on_VL_suppressed")',
                p["rr_site_confined_hiv"]),
        ] if "Hiv" in self.sim.modules else []
        return {
            'site_confined': LinearModel(LinearModelType.MULTIPLICATIVE, p['r_site_confined_none'],
                                         *(predictors + conditional_predictors)),
            'local_ln': self._progression_lm(p['r_local_ln_site_confined_other_adult_ca'],
                                             p['rr_local_ln_other_adult_ca_undergone_curative_treatment'],
                                             'site_confined'),
            'metastatic': self._progression_lm(p['r_metastatic_local_ln'],
                                               p['rr_metastatic_undergone_curative_treatment'], 'local_ln'),
        }

    def _build_onset_lms(self):
        # Linear Model for the onset of other_adult_ca_symptom, in each 3 month period
        p = self.parameters
        r_site_confined = p['r_early_other_adult_ca_symptom_site_confined_other_adult_ca']
        return {
            'early_other_adult_ca_symptom': LinearModel.multiplicative(
                cancer_common.stage_predictor('oac_status', [
                    ('site_confined', r_site_confined),
                    ('local_ln', p['rr_early_other_adult_ca_symptom_local_ln_other_adult_ca'] * r_site_confined),
                    ('metastatic', p['rr_early_other_adult_ca_symptom_metastatic_other_adult_ca'] * r_site_confined),
                    ('none', 0.0),
                ])
            )
        }


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class OtherAdultCancerMainPollingEvent(cancer_common.CancerMainPollingEvent):
    """
    Regular event that updates all Other_adult cancer properties for population:
    * Acquisition and progression of Other_adult Cancer
    * Symptom Development according to stage of Other_adult Cancer
    * Deaths from Other_adult Cancer for those in metastatic
    """
    # todo: people can move through more than one stage per month (this event runs every month)
    # todo: I am guessing this is somehow a consequence of this way of looping through the stages
    # todo: I imagine this issue is the same for bladder cancer and oesophageal cancer


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class HSI_OtherAdultCancer_Investigation_Following_early_other_adult_ca_symptom(
    cancer_common.InvestigationMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with the symptom
    other_adult_ca_symptom.
    This event begins the investigation that may result in diagnosis of Other_adult Cancer and the scheduling of
    treatment or palliative care.
    It is for people with the symptom other_adult_ca_symptom.
    """
    TREATMENT_ID = "OtherAdultCancer_Investigation"
    SYMPTOM = 'early_other_adult_ca_symptom'
    # Use a diagnostic_device to diagnose whether the person has other adult cancer:
    DX_TEST = 'diagnostic_device_for_other_adult_cancer_given_other_adult_ca_symptom'
    CONSUMABLES_CORE = 'screening_biopsy_core'
    # Equipment for general cancer investigation
    EQUIPMENT = {
        'Ultrasound scanning machine',
        'Ordinary Microscope',
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Sample Rack',
        'Safety Goggles'
    }


class HSI_OtherAdultCancer_StartTreatment(cancer_common.StartTreatmentMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_OtherAdultCancer_Investigation_Following_other_adult_ca_symptom following a diagnosis
    of Other_adult Cancer. It initiates the treatment of Other_adult Cancer.
    It is only for persons with a cancer that is not in metastatic and who have been diagnosed.
    """
    TREATMENT_ID = "OtherAdultCancer_Treatment"
    BEDDAYS = 'treatment_bed_days'
    LAST_STAGE_WARNING = ("Cancer is metastatic- aborting HSI_OtherAdultCancer_StartTreatment,"
                          "scheduling HSI_OtherAdultCancer_PalliativeCare")
    # Additional cancer treatment equipment for general adult cancers
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'Analyser, Hormones',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Sample Rack',
        'Ordinary Microscope',
        'Safety Goggles'
    }
    # NOTE: interval of check-ups could be subject to reivew.
    POST_TREATMENT_CHECK_DELAY = ('months', 'post_treatment_check_months')

    def did_not_run(self):
        pass


class HSI_OtherAdultCancer_PostTreatmentCheck(
    cancer_common.PostTreatmentCheckMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_OtherAdultCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for Other_adult Cancer.
    If the person has developed cancer to metastatic, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """
    TREATMENT_ID = "OtherAdultCancer_Treatment"
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Sample Rack',
        'Ordinary Microscope',
        'Safety Goggles'
    }
    # NOTE: interval of check-ups could be subject to reivew.
    NEXT_CHECK_DELAY = ('months', 'follow_up_appt_months')

    def did_not_run(self):
        pass


class HSI_OtherAdultCancer_PalliativeCare(cancer_common.PalliativeCareMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_OtherAdultCancer_Investigation_Following_other_adult_ca_symptom following a diagnosis of Other_adult Cancer
      at metastatic.
    * HSI_OtherAdultCancer_PostTreatmentCheck following progression to metastatic during treatment.
    * Itself for the continuance of care.
    It is only for persons with a cancer in metastatic.
    """
    TREATMENT_ID = "OtherAdultCancer_PalliativeCare"
    BEDDAYS = 'palliative_care_bed_days'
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
    REPEAT_INTERVAL_MONTHS = 'palliative_care_interval_months'

    def did_not_run(self):
        pass


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class OtherAdultCancerLoggingEvent(cancer_common.CancerLoggingEvent):
    """The only logging event for this module (repeats every 30 days)"""
    REPEAT = ('days', 30)
    SINCE_LAST_LOG_OFFSET = {'days': 29}
    DEATHS_KEY = 'death_other_adult_cancer_since_last_log'
    DESCRIPTION = 'The summary information for the other adult cancer modules'

    def additional_stats(self, df, date_lastlog, date_now):
        # NB. 'site_confined1' is not a stage, so the count for 'n_newly_diagnosed_site_confined' is always zero
        n_newly_diagnosed = self.newly_diagnosed_by_stage(df, 'oac_status', 'oac_date_diagnosis', date_lastlog,
                                                          date_now, ('site_confined1', 'local_ln', 'metastatic'))
        return {
            'n age 15+': (df.is_alive & (df.age_years >= 15)).sum(),
            'n_newly_diagnosed_site_confined': n_newly_diagnosed[0],
            'n_newly_diagnosed_local_ln': n_newly_diagnosed[1],
            'n_newly_diagnosed_metastatic': n_newly_diagnosed[2],
            **self.diagnosed_by_age_group(df, 'oac_date_diagnosis'),
            'n_sy_early_other_adult_ca_symptom': (df.is_alive & (df.sy_early_other_adult_ca_symptom >= 1)).sum(),
            'n_diagnosed': (df.is_alive & ~pd.isnull(df.oac_date_diagnosis)).sum(),
        }


# Connect the module to its event classes (used by the common logic)
OtherAdultCancer.MainPollingEvent = OtherAdultCancerMainPollingEvent
OtherAdultCancer.LoggingEvent = OtherAdultCancerLoggingEvent
OtherAdultCancer.HSI_StartTreatment = HSI_OtherAdultCancer_StartTreatment
OtherAdultCancer.HSI_PostTreatmentCheck = HSI_OtherAdultCancer_PostTreatmentCheck
OtherAdultCancer.HSI_PalliativeCare = HSI_OtherAdultCancer_PalliativeCare
OtherAdultCancer.INVESTIGATIONS = {
    'early_other_adult_ca_symptom': HSI_OtherAdultCancer_Investigation_Following_early_other_adult_ca_symptom,
}
