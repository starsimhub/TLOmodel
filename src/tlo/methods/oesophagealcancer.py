"""
Oesophageal Cancer Disease Module

Limitations to note:
* Needs to represent the the DxTest 'endoscopy_dysphagia_oes_cancer' requires use of an endoscope
* Perhaps need to add (i) wood burning fire / indoor pollution (ii) white maize flour in diet (both risk factors)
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


class OesophagealCancer(cancer_common.CancerModuleMixin, Module, GenericFirstAppointmentsMixin):
    """Oesophageal Cancer Disease Module (the logic common to the cancer modules is in `cancer_common`)"""

    # Names retained for attributes now held in common containers
    linear_models_for_progession_of_oc_status = cancer_common.alias('progression_lms')
    lm_onset_dysphagia = cancer_common.alias('onset_lms', 'dysphagia')
    item_codes_oesophageal_can = cancer_common.alias('item_codes')

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}

    # Declare Metadata
    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS,
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'OesophagealCancer': Cause(gbd_causes='Esophageal cancer', label='Cancer (Oesophagus)'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'OesophagealCancer': Cause(gbd_causes='Esophageal cancer', label='Cancer (Oesophagus)'),
    }

    PARAMETERS = {
        "init_prop_oes_cancer_stage": Parameter(
            Types.LIST,
            "initial proportions in dysplasia/cancer categories for man aged 20 with no excess alcohol and no tobacco"
        ),
        "init_prop_dysphagia_oes_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of those with dysplasia/cancer categories that have the symptom dysphagia"
        ),
        "init_prop_with_dysphagia_diagnosed_oes_cancer_by_stage": Parameter(
            Types.LIST, "initial proportions of people that have symptom of dysphagia that have been diagnosed"
        ),
        "init_prop_treatment_status_oes_cancer": Parameter(
            Types.LIST, "initial proportions of people with oesophageal dysplasia/cancer that had initiated treatment"
        ),
        "init_prob_palliative_care": Parameter(
            Types.REAL, "initial probability of being under palliative care if in stage 4"
        ),
        "r_low_grade_dysplasia_none": Parameter(
            Types.REAL,
            "probabilty per 3 months of incident low grade oesophageal dysplasia, amongst people with no "
            "oesophageal dysplasia (men, age20, no excess alcohol, no tobacco)",
        ),
        "rr_low_grade_dysplasia_none_female": Parameter(
            Types.REAL, "rate ratio for low grade oesophageal dysplasia for females"
        ),
        "rr_low_grade_dysplasia_none_per_year_older": Parameter(
            Types.REAL, "rate ratio for low grade oesophageal dysplasia per year older from age 20"
        ),
        "rr_low_grade_dysplasia_none_tobacco": Parameter(
            Types.REAL, "rate ratio for low grade oesophageal dysplasia for tobacco smokers"
        ),
        "rr_low_grade_dysplasia_none_ex_alc": Parameter(
            Types.REAL, "rate ratio for low grade oesophageal dysplasia for no excess alcohol"
        ),
        "r_high_grade_dysplasia_low_grade_dysp": Parameter(
            Types.REAL,
            "probabilty per 3 months of high grade oesophageal dysplasia, amongst people with low grade dysplasia",
        ),
        "rr_high_grade_dysp_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for high grade dysplasia for people with low grade dysplasia "
            "if had curative treatment at low grade dysplasia stage",
        ),
        "r_stage1_high_grade_dysp": Parameter(
            Types.REAL, "probabilty per 3 months of stage 1 oesophageal cancer amongst people with high grade dysplasia"
        ),
        "rr_stage1_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 1 oesophageal cancer for people with high grade "
            "dysplasia if had curative treatment at high grade dysplasia stage",
        ),
        "r_stage2_stage1": Parameter(
            Types.REAL, "probabilty per 3 months of stage 2 oesophageal cancer amongst people with stage 1"
        ),
        "rr_stage2_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 2 oesophageal cancer for people with stage 1 "
            "oesophageal cancer if had curative treatment at stage 1",
        ),
        "r_stage3_stage2": Parameter(
            Types.REAL, "probabilty per 3 months of stage 3 oesophageal cancer amongst people with stage 2"
        ),
        "rr_stage3_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 3 oesophageal cancer for people with stage 2 "
            "oesophageal cancer if had curative treatment at stage 2",
        ),
        "r_stage4_stage3": Parameter(
            Types.REAL, "probabilty per 3 months of stage 4 oesophageal cancer amongst people with stage 3"
        ),
        "rr_stage4_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for stage 4 oesophageal cancer for people with stage 3 "
            "oesophageal cancer if had curative treatment at stage 3",
        ),
        "rate_palliative_care_stage4": Parameter(
            Types.REAL, "prob palliative care this 3 month period if stage4"
        ),
        "r_death_oesoph_cancer": Parameter(
            Types.REAL,
            "probabilty per 3 months of death from oesophageal cancer mongst people with stage 4 oesophageal cancer",
        ),
        "rr_dysphagia_low_grade_dysp": Parameter(
            Types.REAL, "probability per 3 months of dysphagia in a person with low grade oesophageal dysplasia"
        ),
        "rr_dysphagia_high_grade_dysp": Parameter(
            Types.REAL, "rate ratio for dysphagia if have high grade oesophageal dysplasia"
        ),
        "r_dysphagia_stage1": Parameter(
            Types.REAL, "rate ratio for dysphagia if have stage 1 oesophageal cancer"
        ),
        "rr_dysphagia_stage2": Parameter(
            Types.REAL, "rate ratio for dysphagia if have stage 2 oesophageal cancer"
        ),
        "rr_dysphagia_stage3": Parameter(
            Types.REAL, "rate ratio for dysphagia if have stage 3 oesophageal cancer"
        ),
        "rr_dysphagia_stage4": Parameter(
            Types.REAL, "rate ratio for dysphagia if have stage 4 oesophageal cancer"
        ),
        "rp_oes_cancer_female": Parameter(
            Types.REAL, "relative prevalence at baseline of oesophageal dysplasia/cancer if female"
        ),
        "rp_oes_cancer_per_year_older": Parameter(
            Types.REAL, "relative prevalence at baseline of oesophageal dysplasia/cancer per year older than 20"
        ),
        "rp_oes_cancer_tobacco": Parameter(
            Types.REAL, "relative prevalence at baseline of oesophageal dysplasia/cancer if tobacco"
        ),
        "rp_oes_cancer_ex_alc": Parameter(
            Types.REAL, "relative prevalence at baseline of oesophageal dysplasia/cancer"
        ),
        "sensitivity_of_endoscopy_for_oes_cancer_with_dysphagia": Parameter(
            Types.REAL, "sensitivity of endoscopy_for diagnosis of oesophageal cancer for those with dysphagia"
        ),
        "odds_ratio_health_seeking_in_adults_dysphagia": Parameter(
            Types.REAL, "odds ratio for health seeking in adults with dysphagia symptom"
        ),
        "main_polling_event_frequency_months": Parameter(
            Types.INT, "frequency in months for main polling event"
        ),
        "post_treatment_check_months_initial": Parameter(
            Types.INT, "months between post-treatment check appointments scheduled after first treatment"
        ),
        "post_treatment_check_months_recurring": Parameter(
            Types.INT, "months between follow-up appointments recurring"
        ),
        "palliative_care_interval_months": Parameter(
            Types.INT, "months between palliative care appointments"
        ),
        "treatment_bed_days": Parameter(
            Types.INT, "number of bed days required for treatment"
        ),
        "palliative_care_bed_days": Parameter(
            Types.INT, "number of bed days required for palliative care"
        ),
        "min_age_investigation": Parameter(
            Types.INT, "minimum age for dysphagia investigation"
        ),
        "reference_age_onset": Parameter(
            Types.INT, "reference age for cancer onset calculations"
        ),
    }

    PROPERTIES = {
        "oc_status": Property(
            Types.CATEGORICAL,
            "Current status of the health condition, oesophageal dysplasia",
            categories=["none", "low_grade_dysplasia", "high_grade_dysplasia", "stage1", "stage2", "stage3", "stage4"],
        ),

        "oc_date_diagnosis": Property(
            Types.DATE,
            "the date of diagnsosis of the oes_cancer (pd.NaT if never diagnosed)"
        ),

        "oc_date_treatment": Property(
            Types.DATE,
            "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"
        ),

        "oc_stage_at_which_treatment_applied": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment is applied (because the treatment only has an effect during the stage"
            "at which it is applied.",
            categories=["none", "low_grade_dysplasia", "high_grade_dysplasia", "stage1", "stage2", "stage3", "stage4"],
        ),

        "oc_date_palliative_care": Property(
            Types.DATE,
            "date of first receiving palliative care (pd.NaT is never had palliative care)"
        ),
    }

    # ----- Configuration of the common logic (see `cancer_common.CancerModuleMixin`) -----
    PREFIX = 'oc'
    STAGE_TREATED_PROPERTY_SUFFIX = 'stage_at_which_treatment_applied'
    RESOURCE_FILE = "ResourceFile_Oesophageal_Cancer"
    SYMPTOMS = (('dysphagia', 'odds_ratio_health_seeking_in_adults_dysphagia', None),)
    INIT_STAGE_PARAM = 'init_prop_oes_cancer_stage'
    INIT_SYMPTOM_PARAMS = (('dysphagia', 'init_prop_dysphagia_oes_cancer_by_stage'),)
    INIT_DIAGNOSIS = ('dysphagia', 'init_prop_with_dysphagia_diagnosed_oes_cancer_by_stage')
    INIT_TREATMENT_PARAM = 'init_prop_treatment_status_oes_cancer'
    INITIAL_POLLING_DELAY_MONTHS = 0
    POLLING_FREQUENCY_MONTHS = 'main_polling_event_frequency_months'
    DEATH_PARAM = 'r_death_oesoph_cancer'
    # Diagnostic test representing the use of an endoscope, conditional on the test being done only to persons with
    # the Symptom, 'dysphagia'.
    DX_TESTS = {'endoscopy_for_oes_cancer_given_dysphagia': 'sensitivity_of_endoscopy_for_oes_cancer_with_dysphagia'}
    # NB. Those with dysplasia (low or high grade) are not assigned a disability weight
    DALY_WT_KEYS = ('stage_1_3', 'stage_1_3_treated', 'stage4', 'stage4_palliative_care')
    PALLIATIVE_CARE_DALY_WT_SAME_AS = 'stage_1_3'
    DALY_STAGES = ('stage1', 'stage2', 'stage3')
    INIT_PALLIATIVE_CARE_TIMING = (1, 1)
    MIN_AGE_INVESTIGATION = 'min_age_investigation'

    def _lm_init_any_stage(self, intercept):
        p = self.parameters
        return LinearModel(
            LinearModelType.MULTIPLICATIVE,
            intercept,
            Predictor('li_ex_alc').when(True, p['rp_oes_cancer_ex_alc']),
            Predictor('li_tob').when(True, p['rp_oes_cancer_tobacco']),
            Predictor('age_years').apply(lambda x: ((x - p['reference_age_onset']) ** p['rp_oes_cancer_per_year_older'])
            if x > p['reference_age_onset'] else 0.0)
        )

    def _build_progression_lms(self):
        p = self.parameters
        lm = {
            'low_grade_dysplasia': LinearModel(
                LinearModelType.MULTIPLICATIVE,
                p['r_low_grade_dysplasia_none'],
                Predictor('age_years').apply(
                    lambda x: 0 if x < p['reference_age_onset']
                    else (x - p['reference_age_onset']) ** p['rr_low_grade_dysplasia_none_per_year_older']
                ),
                Predictor('sex').when('F', p['rr_low_grade_dysplasia_none_female']),
                Predictor('li_tob').when(True, p['rr_low_grade_dysplasia_none_tobacco']),
                Predictor('li_ex_alc').when(True, p['rr_low_grade_dysplasia_none_ex_alc']),
                Predictor('oc_status').when('none', 1.0)
                .otherwise(0.0)
            ),
            'high_grade_dysplasia': self._progression_lm(p['r_high_grade_dysplasia_low_grade_dysp'],
                                                         p['rr_high_grade_dysp_undergone_curative_treatment'],
                                                         'low_grade_dysplasia'),
            'stage1': self._progression_lm(p['r_stage1_high_grade_dysp'], p['rr_stage1_undergone_curative_treatment'],
                                           'high_grade_dysplasia'),
        }
        for from_stage, stage in (('stage1', 'stage2'), ('stage2', 'stage3'), ('stage3', 'stage4')):
            lm[stage] = self._progression_lm(p[f'r_{stage}_{from_stage}'],
                                             p[f'rr_{stage}_undergone_curative_treatment'], from_stage)
        return lm

    def _build_onset_lms(self):
        # Linear Model for the onset of dysphagia, in each 3 month period
        p = self.parameters
        r_stage1 = p['r_dysphagia_stage1']
        return {
            'dysphagia': LinearModel.multiplicative(
                cancer_common.stage_predictor('oc_status', [
                    ('low_grade_dysplasia', p['rr_dysphagia_low_grade_dysp'] * r_stage1),
                    # NB. This category is mis-spelled (so those with high grade dysplasia do not develop dysphagia)
                    ('high_grade_dysplasia', p['rr_dysphagia_high_grade_dysp'] * r_stage1),
                    ('stage1', r_stage1),
                    ('stage2', p['rr_dysphagia_stage2'] * r_stage1),
                    ('stage3', p['rr_dysphagia_stage3'] * r_stage1),
                    ('stage4', p['rr_dysphagia_stage4'] * r_stage1),
                    ('none', 0.0),
                ])
            )
        }


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class OesCancerMainPollingEvent(cancer_common.CancerMainPollingEvent):
    """
    Regular event that updates all Oesophageal cancer properties for population:
    * Acquisition and progression of Oesophageal Cancer
    * Symptom Development according to stage of Oesophageal Cancer
    * Deaths from Oesophageal Cancer for those in stage4
    """


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class HSI_OesophagealCancer_Investigation_Following_Dysphagia(
    cancer_common.InvestigationMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with the symptom
    dysphagia.
    This event begins the investigation that may result in diagnosis of Oesophageal Cancer and the scheduling of
    treatment or palliative care.
    It is for people with the symptom dysphagia.
    """
    TREATMENT_ID = "OesophagealCancer_Investigation"
    SYMPTOM = 'dysphagia'
    # Use an endoscope to diagnose whether the person has Oesophageal Cancer:
    DX_TEST = 'endoscopy_for_oes_cancer_given_dysphagia'
    CONSUMABLES_CORE = 'screening_endoscopy_core'
    # Equipment for oesophageal cancer investigation
    EQUIPMENT = {
        'Endoscope',
        'Ordinary Microscope',
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Sample Rack',
        'Safety Goggles'
    }


class HSI_OesophagealCancer_StartTreatment(cancer_common.StartTreatmentMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_OesophagealCancer_Investigation_Following_Dysphagia following a diagnosis of
    Oesophageal Cancer. It initiates the treatment of Oesophageal Cancer.
    It is only for persons with a cancer that is not in stage4 and who have been diagnosed.
    """
    TREATMENT_ID = "OesophagealCancer_Treatment"
    BEDDAYS = 'treatment_bed_days'
    LAST_STAGE_WARNING = ("Cancer is in stage 4 - aborting HSI_OesophagaelCancer_StartTreatment,"
                          "scheduling HSI_OesophagaelCancer_PalliativeCare")
    # Additional cancer treatment equipment for oesophageal surgery
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'Analyser, Hormones',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Endoscope',
        'Sample Rack',
        'Ordinary Microscope',
        'Safety Goggles'
    }
    USES_CHEMOTHERAPY = True
    # NB. The parameter (named as months) is used as a number of years
    POST_TREATMENT_CHECK_DELAY = ('years', 'post_treatment_check_months_initial')


class HSI_OesophagealCancer_PostTreatmentCheck(
    cancer_common.PostTreatmentCheckMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_OesophagealCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for Oesophageal Cancer.
    If the person has developed cancer to stage4, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """
    TREATMENT_ID = "OesophagealCancer_Treatment"
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyser, Chemistry',
        'X-ray machine',
        'Ultrasound scanning machine',
        'Endoscope',
        'Sample Rack',
        'Safety Goggles'
    }
    # NB. The parameter (named as months) is used as a number of years
    NEXT_CHECK_DELAY = ('years', 'post_treatment_check_months_recurring')


class HSI_OesophagealCancer_PalliativeCare(cancer_common.PalliativeCareMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_OesophagealCancer_Investigation_Following_Dysphagia following a diagnosis of Oesophageal Cancer at stage4.
    * HSI_OesophagealCancer_PostTreatmentCheck following progression to stage4 during treatment.
    * Itself for the continuance of care.
    It is only for persons with a cancer in stage4.
    """
    TREATMENT_ID = "OesophagealCancer_PalliativeCare"
    BEDDAYS = 'palliative_care_bed_days'
    # Equipment for oesophageal cancer palliative care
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


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class OesCancerLoggingEvent(cancer_common.CancerLoggingEvent):
    """The only logging event for this module (repeats every 3 months)"""
    REPEAT = ('months', 3)


# Connect the module to its event classes (used by the common logic)
OesophagealCancer.MainPollingEvent = OesCancerMainPollingEvent
OesophagealCancer.LoggingEvent = OesCancerLoggingEvent
OesophagealCancer.HSI_StartTreatment = HSI_OesophagealCancer_StartTreatment
OesophagealCancer.HSI_PostTreatmentCheck = HSI_OesophagealCancer_PostTreatmentCheck
OesophagealCancer.HSI_PalliativeCare = HSI_OesophagealCancer_PalliativeCare
OesophagealCancer.INVESTIGATIONS = {'dysphagia': HSI_OesophagealCancer_Investigation_Following_Dysphagia}
