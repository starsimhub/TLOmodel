"""
Prostate Cancer Disease Module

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


class ProstateCancer(cancer_common.CancerModuleMixin, Module, GenericFirstAppointmentsMixin):
    """Prostate Cancer Disease Module (the logic common to the cancer modules is in `cancer_common`)"""

    def __init__(self, name=None):
        super().__init__(name)
        self.lm_prostate_ca_onset_urinary_symptoms = None

    # Names retained for attributes now held in common containers
    linear_models_for_progression_of_pc_status = cancer_common.alias('progression_lms')
    lm_onset_urinary_symptoms = cancer_common.alias('onset_lms', 'urinary')
    lm_onset_pelvic_pain = cancer_common.alias('onset_lms', 'pelvic_pain')
    item_codes_prostate_can = cancer_common.alias('item_codes')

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
        'ProstateCancer': Cause(gbd_causes='Prostate cancer', label='Cancer (Prostate)'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'ProstateCancer': Cause(gbd_causes='Prostate cancer', label='Cancer (Prostate)'),
    }

    PARAMETERS = {
        "init_prop_prostate_ca_stage": Parameter(
            Types.LIST,
            "initial proportions in prostate cancer stages for men aged 35-49"
        ),
        "init_prop_urinary_symptoms_by_stage": Parameter(
            Types.LIST, "initial proportions of those in prostate ca stages that have urinary symptoms"
        ),
        "init_prop_pelvic_pain_symptoms_by_stage": Parameter(
            Types.LIST, "initial proportions of those in prostate ca stages that have pelvic pain symptoms"
        ),
        "init_prop_with_urinary_symptoms_diagnosed_prostate_ca_by_stage": Parameter(
            Types.LIST, "initial proportions of people with prostate ca and urinary symptoms that have been diagnosed"
        ),
        "init_prop_with_pelvic_pain_symptoms_diagnosed_prostate_ca_by_stage": Parameter(
            Types.LIST,
            "initial proportions of people with prostate ca and pelvic pain symptoms that have been diagnosed"
        ),
        "init_prop_treatment_status_prostate_ca": Parameter(
            Types.LIST, "initial proportions of people with prostate ca that had received treatment"
        ),
        "init_prob_palliative_care": Parameter(
            Types.REAL, "initial probability of being under palliative care if at metastatic stage"
        ),
        "r_prostate_confined_prostate_ca_none": Parameter(
            Types.REAL,
            "probabilty per 3 months of incident (prostate confined) prostate cancer amongst people with no "
            "prostate ca (men, age35-49)",
        ),
        "rr_prostate_confined_prostate_ca_age5069": Parameter(
            Types.REAL, "rate ratio for incident (prostate confined) prostate cancer amongst men aged 50-69"
        ),
        "rr_prostate_confined_prostate_ca_agege70": Parameter(
            Types.REAL, "rate ratio for incident (prostate confined) prostate cancer amongst men aged ge 70"
        ),
        "r_local_ln_prostate_ca_prostate_confined": Parameter(
            Types.REAL,
            "probabilty per 3 months of local lymph node involved prostate ca amongst people with prostate confined "
            "prostate ca"
        ),
        "rr_local_ln_prostate_ca_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for local lymph node involved prostate ca for people with prostate confined prostate ca"
            "due to undergoing curative treatment"
        ),
        "r_metastatic_prostate_ca_local_ln": Parameter(
            Types.REAL, "probabilty per 3 months of metastatic prostate cancer amongst people with local lymph node"
                        "involved prostate ca"
        ),
        "rr_metastatic_prostate_ca_undergone_curative_treatment": Parameter(
            Types.REAL,
            "rate ratio for metastatic prostate cancer stage 1 for people with lymph node involved prostate ca due to"
            "undergoing curative treatment"
        ),
        "rate_palliative_care_metastatic_prostate_ca": Parameter(
            Types.REAL, "prob palliative care this 3 month period if metastatic prostate ca"
        ),
        "r_death_metastatic_prostate_cancer": Parameter(
            Types.REAL,
            "probabilty per 3 months of death from prostate cancer mongst people with metastatic prostate cancer",
        ),
        "r_urinary_symptoms_prostate_ca": Parameter(
            Types.REAL, "rate of urinary symptoms if have prostate confined prostate ca"
        ),
        "rr_urinary_symptoms_local_ln_or_metastatic_prostate_cancer": Parameter(
            Types.REAL,
            "rate ratio of urinary symptoms in a person with local lymph node or metastatuc prostate cancer "
            "compared with prostate confined prostate ca"
        ),
        "r_pelvic_pain_symptoms_local_ln_prostate_ca": Parameter(
            Types.REAL, "rate of pelvic pain or numbness symptoms if have local lymph node involved prostate cancer"
        ),
        "rr_pelvic_pain_metastatic_prostate_cancer": Parameter(
            Types.REAL,
            "rate ratio of pelvic pain or numbness in a person with metastatic prostate cancer compared with "
            "lymph node involved prostate cancer"
        ),
        "rp_prostate_cancer_age5069": Parameter(
            Types.REAL, "stage-specific relative prevalence at baseline of prostate cancer for age 50-69"
        ),
        "rp_prostate_cancer_agege70": Parameter(
            Types.REAL, "stage-specific relative prevalence at baseline of prostate cancer for age 70+"
        ),
        "sensitivity_of_psa_test_for_prostate_ca": Parameter(
            Types.REAL, "sensitivity of psa test for prostate cancer"
        ),
        "sensitivity_of_biopsy_for_prostate_ca": Parameter(
            Types.REAL, "sensitivity of biopsy for prostate cancer"
        ),
        "odds_ratio_health_seeking_urinary": Parameter(
            Types.REAL, "odds ratio for health seeking in adults with urinary symptoms"
        ),
        "odds_ratio_health_seeking_pelvic_pain": Parameter(
            Types.REAL, "odds ratio for health seeking in adults with pelvic pain symptoms"
        ),
        "no_health_seeking_urinary_children": Parameter(
            Types.BOOL, "whether children seek healthcare for urinary symptoms"
        ),
        "no_health_seeking_pelvic_pain_children": Parameter(
            Types.BOOL, "whether children seek healthcare for pelvic pain symptoms"
        ),
        "min_age_prostate_cancer": Parameter(
            Types.INT, "minimum age for prostate cancer risk"
        ),
        "mid_age_threshold_prostate_cancer": Parameter(
            Types.INT, "middle age threshold for prostate cancer (lower bound of middle age group)"
        ),
        "high_age_threshold_prostate_cancer": Parameter(
            Types.INT, "high age threshold for prostate cancer (lower bound of high age group)"
        ),
        "max_age_prostate_cancer": Parameter(
            Types.INT, "maximum age for prostate cancer modeling"
        ),
        "months_between_polling_events": Parameter(
            Types.INT, "months between main polling events"
        ),
        "months_to_post_treatment_check": Parameter(
            Types.INT, "months from treatment to first post-treatment check"
        ),
        "months_between_followup_appointments": Parameter(
            Types.INT, "months between follow-up appointments after treatment"
        ),
        "months_between_palliative_care": Parameter(
            Types.INT, "months between palliative care appointments"
        ),
        "weeks_palliative_care_schedule_window": Parameter(
            Types.INT, "weeks for palliative care appointment window"
        ),
        "treatment_beddays": Parameter(
            Types.INT, "number of general bed days required for treatment"
        ),
        "palliative_care_beddays": Parameter(
            Types.INT, "number of general bed days required for palliative care"
        ),
    }

    PROPERTIES = {
        "pc_status": Property(
            Types.CATEGORICAL,
            "Current status of the health condition, prostate cancer",
            categories=["none", "prostate_confined", "local_ln", "metastatic"],
        ),
        "pc_date_psa_test": Property(
            Types.DATE,
            "the date of psa test in response to symptoms"
        ),
        "pc_date_biopsy": Property(
            Types.DATE,
            "the date of biopsy in response to symptoms and positive psa test"
        ),
        "pc_date_diagnosis": Property(
            Types.DATE,
            "the date of diagnosis of the prostate cancer (pd.NaT if never diagnosed)"
        ),

        "pc_date_treatment": Property(
            Types.DATE,
            "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"
        ),

        "pc_stage_at_which_treatment_given": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment is given (because the treatment only has an effect during the stage"
            "at which it is given.",
            categories=["none", "prostate_confined", "local_ln", "metastatic"],
        ),

        "pc_date_palliative_care": Property(
            Types.DATE,
            "date of first receiving palliative care (pd.NaT is never had palliative care)"
        ),
        "pc_date_death": Property(
            Types.DATE,
            "date pc death"
        )
    }

    # ----- Configuration of the common logic (see `cancer_common.CancerModuleMixin`) -----
    PREFIX = 'pc'
    RESOURCE_FILE = "ResourceFile_Prostate_Cancer"
    SYMPTOMS = (
        ('urinary', 'odds_ratio_health_seeking_urinary', 'no_health_seeking_urinary_children'),
        ('pelvic_pain', 'odds_ratio_health_seeking_pelvic_pain', 'no_health_seeking_pelvic_pain_children'),
    )
    INIT_STAGE_PARAM = 'init_prop_prostate_ca_stage'
    INIT_SYMPTOM_PARAMS = (
        ('pelvic_pain', 'init_prop_pelvic_pain_symptoms_by_stage'),
        ('urinary', 'init_prop_urinary_symptoms_by_stage'),
    )
    INITIAL_POLLING_DELAY_MONTHS = 'months_between_polling_events'
    # scheduled to run every 1 months: do not change as this is hard-wired into the values of all the parameters.
    POLLING_FREQUENCY_MONTHS = 1
    DEATH_PARAM = 'r_death_metastatic_prostate_cancer'
    # Diagnostic tests representing the use of psa test and of biopsy to diagnose prostate cancer
    # todo: consider that sensitivity depends on underlying stage
    DX_TESTS = {
        'psa_for_prostate_cancer': 'sensitivity_of_psa_test_for_prostate_ca',
        'biopsy_for_prostate_cancer': 'sensitivity_of_biopsy_for_prostate_ca',
    }
    DALY_WT_KEYS = ('prostate_confined_or_local_ln_untreated', 'prostate_confined_or_local_ln_treated',
                    'metastatic', 'metastatic_palliative_care')
    PALLIATIVE_CARE_DALY_WT_SAME_AS = 'prostate_confined_or_local_ln_untreated'
    DALY_STAGES = ('prostate_confined', 'local_ln')
    INIT_PALLIATIVE_CARE_TIMING = ('months_between_palliative_care', 'weeks_palliative_care_schedule_window')
    INIT_PALLIATIVE_CARE_ONLY_LAST_STAGE = True
    MIN_AGE_INVESTIGATION = 5

    def _age_predictor(self, rr_age5069, rr_agege70):
        p = self.parameters
        return Predictor('age_years', conditions_are_mutually_exclusive=True) \
            .when(f'.between({p["mid_age_threshold_prostate_cancer"]},{p["high_age_threshold_prostate_cancer"]-1})',
                  rr_age5069) \
            .when(f'.between({p["high_age_threshold_prostate_cancer"]},{p["max_age_prostate_cancer"]})', rr_agege70) \
            .when(f'.between(0,{p["min_age_prostate_cancer"]-1})', 0.0)

    def _lm_init_any_stage(self, intercept):
        p = self.parameters
        return LinearModel(
            LinearModelType.MULTIPLICATIVE,
            intercept,
            Predictor('sex').when('M', 1.0).otherwise(0.0),
            self._age_predictor(p['rp_prostate_cancer_age5069'], p['rp_prostate_cancer_agege70'])
        )

    def _initialise_diagnosis(self, df, has_symptom_at_init):
        # for those with symptoms set to initially diagnosed (and to have had a psa test and biopsy)
        # For those that have been diagnosed, set data of diagnosis to today's date
        for col in ("pc_date_diagnosis", "pc_date_psa_test", "pc_date_biopsy"):
            for symptom in ('urinary', 'pelvic_pain'):
                df.loc[has_symptom_at_init[symptom], col] = self.sim.date

    def _init_prop_treatment_by_stage(self):
        # NB. No one in the metastatic stage has initiated treatment
        prop = self.parameters['init_prop_treatment_status_prostate_ca']
        return [prop[0], prop[1], 0.0]

    def _build_progression_lms(self):
        p = self.parameters
        return {
            'prostate_confined': LinearModel(
                LinearModelType.MULTIPLICATIVE,
                p['r_prostate_confined_prostate_ca_none'],
                Predictor('sex').when('F', 0),
                Predictor('pc_status').when('prostate_confined', 0),
                Predictor('pc_status').when('local_ln', 0),
                Predictor('pc_status').when('metastatic', 0),
                self._age_predictor(p['rr_prostate_confined_prostate_ca_age5069'],
                                    p['rr_prostate_confined_prostate_ca_agege70'])
            ),
            'local_ln': self._progression_lm(p['r_local_ln_prostate_ca_prostate_confined'],
                                             p['rr_local_ln_prostate_ca_undergone_curative_treatment'],
                                             'prostate_confined'),
            'metastatic': self._progression_lm(p['r_metastatic_prostate_ca_local_ln'],
                                               p['rr_metastatic_prostate_ca_undergone_curative_treatment'], 'local_ln'),
        }

    def _build_onset_lms(self):
        # Linear Models for the onset of urinary symptoms and of pelvic pain symptoms in each 3 month period
        p = self.parameters
        r_urinary = p['r_urinary_symptoms_prostate_ca']
        r_pelvic_pain = p['r_pelvic_pain_symptoms_local_ln_prostate_ca']
        return {
            'urinary': LinearModel.multiplicative(
                cancer_common.stage_predictor('pc_status', [
                    ('prostate_confined', r_urinary),
                    ('local_ln', p['rr_urinary_symptoms_local_ln_or_metastatic_prostate_cancer'] * r_urinary),
                    ('metastatic', p['rr_urinary_symptoms_local_ln_or_metastatic_prostate_cancer'] * r_urinary),
                    ('none', 0.0),
                ])
            ),
            'pelvic_pain': LinearModel.multiplicative(
                Predictor('pc_status', conditions_are_mutually_exclusive=True)
                .when('local_ln', r_pelvic_pain)
                .when('metastatic', p['rr_pelvic_pain_metastatic_prostate_cancer'] * r_pelvic_pain)
                .otherwise(0.0)
            ),
        }


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class ProstateCancerMainPollingEvent(cancer_common.CancerMainPollingEvent):
    """
    Regular event that updates all prostate cancer properties for population:
    * Acquisition and progression of prostate cancer
    * Symptom Development according to stage of prostate cancer
    * Deaths from prostate cancer for those in metastatic
    """
    # todo: people can move through more than one stage per month (this event runs every month)
    # todo: I am guessing this is somehow a consequence of this way of looping through the stages
    # todo: I imagine this issue is the same for bladder cancer and oesophageal cancer


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms(
    cancer_common.CancerHSIMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with the symptom
    urinary symptoms.
    This event begins the investigation that may result in diagnosis of prostate cancer and the scheduling of
    treatment or palliative care.
    It is for men with the symptom urinary.
    """
    TREATMENT_ID = "ProstateCancer_Investigation"
    ACCEPTED_FACILITY_LEVEL = '1b'
    SYMPTOM = 'urinary'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]

        # Ignore this event if the person is no longer alive:
        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # Check that this event has been called for someone with the symptom
        assert self.SYMPTOM in self.sim.modules['SymptomManager'].has_what(person_id=person_id)

        # If the person is already diagnosed, then take no action:
        if not pd.isnull(df.at[person_id, "pc_date_diagnosis"]):
            return hs.get_blank_appt_footprint()

        df.at[person_id, 'pc_date_psa_test'] = self.sim.date

        # todo: stratify by pc_status
        # Use a psa test to assess whether the person has prostate cancer:
        dx_result = hs.dx_manager.run_dx_test(
            dx_tests_to_run='psa_for_prostate_cancer',
            hsi_event=self
        )

        # Check consumable availability
        cons_avail = self.get_consumables(item_codes=self.module.item_codes_prostate_can['screening_psa_test_optional'])

        if dx_result and cons_avail:
            # Equipment for PSA testing and initial prostate cancer assessment
            self.add_equipment({
                'Analyser, Haematology',
                'Analyser, Hormones',
                'Sample Rack',
                'Safety Goggles'
            })

            # send for biopsy
            self._schedule(HSI_ProstateCancer_Investigation_Following_psa_positive)


class HSI_ProstateCancer_Investigation_Following_Pelvic_Pain(
    HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms
):
    """As HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms, but for men with the symptom pelvic_pain."""
    SYMPTOM = 'pelvic_pain'


class HSI_ProstateCancer_Investigation_Following_psa_positive(
    cancer_common.CancerHSIMixin, HSI_Event, IndividualScopeEventMixin
):
    """Biopsy following a positive psa test, which may result in diagnosis of prostate cancer and the scheduling of
    treatment or palliative care."""
    TREATMENT_ID = "ProstateCancer_Investigation"
    ACCEPTED_FACILITY_LEVEL = '1b'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]

        # Ignore this event if the person is no longer alive:
        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # If the person is already diagnosed, then take no action:
        if not pd.isnull(df.at[person_id, "pc_date_diagnosis"]):
            return hs.get_blank_appt_footprint()

        df.at[person_id, 'pc_date_biopsy'] = self.sim.date

        # todo: stratify by pc_status

        cons_available = self.get_consumables(item_codes=self.module.item_codes_prostate_can['screening_biopsy_core'],
                                              optional_item_codes=self.module.item_codes_prostate_can[
                                                  'screening_biopsy_endoscopy_cystoscopy_optional'])

        if cons_available:
            # Equipment for prostate cancer biopsy and investigation
            self.add_equipment({
                'Ultrasound scanning machine',
                'Ordinary Microscope',
                'Analyser, Haematology',
                'Analyzer, Clinical immunoassay',
                'Analyser, Hormones',
                'Intravenous Pyelography set',
                'Intravenous Pyrography set',
                'Apron protective x-ray lead',
                'Safety Goggles',
                'Manual Rotary Microtome',
                'Sample Rack',
                'Shaker',
                'Magnetic resonance imaging (MRI)'
            })

            # Use a biopsy  to assess whether the person has prostate cancer:
            dx_result = hs.dx_manager.run_dx_test(
                dx_tests_to_run='biopsy_for_prostate_cancer',
                hsi_event=self
            )

            if dx_result:
                # record date of diagnosis and start treatment (or palliative care if metastatic):
                self._record_diagnosis_and_refer(person_id)


class HSI_ProstateCancer_StartTreatment(cancer_common.StartTreatmentMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_ProstateOesophagealCancer_Investigation_Following_Urinary_Symptoms.
    It initiates the treatment of prostate cancer.
    It is only for persons with a cancer that is not in metastatic and who have been diagnosed.
    """
    TREATMENT_ID = "ProstateCancer_Treatment"
    BEDDAYS = 'treatment_beddays'
    # we don't treat if cancer is metastatic
    LAST_STAGE_WARNING = ("Cancer is metastatic- aborting HSI_ProstateCancer_StartTreatment,"
                          "scheduling HSI_ProstateCancer_PalliativeCare")
    # Additional prostate cancer treatment-specific equipment - facility level dependent
    # Since this HSI runs at level 3 (tertiary hospitals), equipment availability is high
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Analyser, Hormones',
        'Automatic Cell washer',
        'Backsplit cotton gown',
        'Coagulation machine',
        'Sterilizing unit, steam, medium, 240 litre',
        'Magnetic Stirrer',
        'Micropipettes 10 - 100ul',
        'Flow Cytometer',
        'Urethrogram set',
        'Intravenous Pyelography set',
        'Automatic staining machine'
    }
    POST_TREATMENT_CHECK_DELAY = ('months', 'months_to_post_treatment_check')


class HSI_ProstateCancer_PostTreatmentCheck(
    cancer_common.PostTreatmentCheckMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is scheduled by HSI_ProstateCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for prostate cancer.
    If the person has developed cancer to metastatic, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """
    TREATMENT_ID = "ProstateCancer_Treatment"
    # Equipment for prostate cancer post-treatment monitoring - facility level dependent
    # Since this HSI runs at level 3 (tertiary hospitals), equipment availability is high
    EQUIPMENT = {
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Analyser, Hormones',
        'Coagulation machine',
        'Backsplit cotton gown',
        'Safety Goggles',
        'Sample Rack',
        'Ultrasound scanning machine'
    }
    # NB. The parameter (named as months) is used as a number of years
    NEXT_CHECK_DELAY = ('years', 'months_between_followup_appointments')


class HSI_ProstateCancer_PalliativeCare(cancer_common.PalliativeCareMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms following a diagnosis of metastatic Prostate Cancer .
    * HSI_ProstateCancer_PostTreatmentCheck following progression to metastatic cancer during treatment.
    * Itself for the continuance of care.
    It is only for persons with metastatic cancer.
    """
    TREATMENT_ID = "ProstateCancer_PalliativeCare"
    BEDDAYS = 'palliative_care_beddays'
    EQUIPMENT = {
        'Infusion pump',
        'Drip stand',
        'Analyser, Haematology',
        'Analyzer, Clinical immunoassay',
        'Analyser, Hormones',
        'Backsplit cotton gown',
        'Coagulation machine',
        'Automatic Cell washer',
        'Sterilizing unit, steam, 39 ltr',
        'Safety Goggles',
        'Sample Rack'
    }
    REPEAT_INTERVAL_MONTHS = 'months_between_palliative_care'


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class ProstateCancerLoggingEvent(cancer_common.CancerLoggingEvent):
    """The only logging event for this module (repeats every 30 days)"""
    REPEAT = ('days', 30)
    SINCE_LAST_LOG_OFFSET = {'days': 29}
    DEATHS_KEY = 'death_prostate_cancer_since_last_log'

    def additional_stats(self, df, date_lastlog, date_now):
        n_newly_diagnosed = self.newly_diagnosed_by_stage(df, 'pc_status', 'pc_date_diagnosis', date_lastlog, date_now,
                                                          ('prostate_confined', 'local_ln', 'metastatic'))
        return {
            'n_men age 35+': (df.is_alive & (df.age_years >= 35) & (df.sex == 'M')).sum(),
            'n_newly_diagnosed_prostate_confined1': n_newly_diagnosed[0],
            'n_newly_diagnosed_local_ln': n_newly_diagnosed[1],
            'n_newly_diagnosed_metastatic': n_newly_diagnosed[2],
            'n_diagnosed': (df.is_alive & ~pd.isnull(df.pc_date_diagnosis)).sum(),
        }


# Connect the module to its event classes (used by the common logic)
ProstateCancer.MainPollingEvent = ProstateCancerMainPollingEvent
ProstateCancer.LoggingEvent = ProstateCancerLoggingEvent
ProstateCancer.HSI_StartTreatment = HSI_ProstateCancer_StartTreatment
ProstateCancer.HSI_PostTreatmentCheck = HSI_ProstateCancer_PostTreatmentCheck
ProstateCancer.HSI_PalliativeCare = HSI_ProstateCancer_PalliativeCare
ProstateCancer.INVESTIGATIONS = {
    'urinary': HSI_ProstateCancer_Investigation_Following_Urinary_Symptoms,
    'pelvic_pain': HSI_ProstateCancer_Investigation_Following_Pelvic_Pain,
}
