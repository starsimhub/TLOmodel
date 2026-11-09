"""
The joint Cardio-Metabolic Disorders model determines onset, outcome and treatment of:
* Diabetes
* Hypertension
* Chronic Kidney Disease
* Chronic Ischemic Heart Disease
* Stroke
* Heart Attack

And:
* Chronic Lower Back Pain
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import pandas as pd

from tlo import DAYS_IN_YEAR, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata
from tlo.methods import demography as de
from tlo.methods.causes import Cause
from tlo.methods.dxmanager import DxTest
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import random_date, read_csv_files, get_person_properties

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

# ---------------------------------------------------------------------------------------------------------
#   MODULE DEFINITIONS
# ---------------------------------------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _per_item(names, key, typ, desc, cls=Parameter):
    """Build a dict of `cls` (Parameter or Property) objects, keyed `key.format(n)` with description
    `desc.format(n)`, for each `n` in `names`."""
    return {key.format(n): cls(typ, desc.format(n)) for n in names}


_LM_DESC = 'all the parameters that specify the linear models for '
_HSI_DESC = 'all the parameters that specify diagnostic tests and treatments for {}'

# Monthly doses of medications as follows. Diabetes - 1000mg metformin daily (1000*30.5),
# hypertension - 25mg hydrochlorothiazide daily (25*30.5), CKD 1 dialysis bag (estimate) when starting medication
# (2 dialysis sessions per week, i.e. 8 in a month, at refill), lower back pain - 2400mg aspirin daily (2400*30.5),
# CIHD - 75mg aspirin daily (75*30.5)
# todo adjust the dosages for diabetes second and third dosage
_MONTHLY_DOSE = {'diabetes': 30_500, 'hypertension': 610, 'chronic_kidney_disease': 12,
                 'chronic_lower_back_pain': 73_200, 'chronic_ischemic_hd': 2288, 'ever_stroke': 2288,
                 'ever_heart_attack': 2288}


class CardioMetabolicDisorders(Module, GenericFirstAppointmentsMixin):
    """
    CardioMetabolicDisorders module covers a subset of cardio-metabolic conditions and events. Conditions are binary
    and individuals experience a risk of acquiring or losing a condition based on annual probability and
    demographic/lifestyle risk factors.
    """
    # Save a master list of the conditions and of the events that are covered in this module
    conditions = ['diabetes', 'hypertension', 'chronic_kidney_disease', 'chronic_lower_back_pain',
                  'chronic_ischemic_hd']
    events = ['ever_stroke', 'ever_heart_attack']

    INIT_DEPENDENCIES = {'Demography', 'Lifestyle', 'HealthSystem', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}

    ADDITIONAL_DEPENDENCIES = {'Depression'}

    # Declare Metadata
    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'diabetes': Cause(gbd_causes='Diabetes mellitus', label='Diabetes'),
        'chronic_ischemic_hd': Cause(
            gbd_causes={'Ischemic heart disease', 'Hypertensive heart disease'}, label='Heart Disease'),
        'ever_heart_attack': Cause(
            gbd_causes={'Ischemic heart disease', 'Hypertensive heart disease'}, label='Heart Disease'),
        'ever_stroke': Cause(gbd_causes='Stroke', label='Stroke'),
        'chronic_kidney_disease': Cause(gbd_causes='Chronic kidney disease', label='Kidney Disease')
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'diabetes': Cause(gbd_causes='Diabetes mellitus', label='Diabetes'),
        'chronic_ischemic_hd': Cause(
            gbd_causes={'Ischemic heart disease', 'Hypertensive heart disease'}, label='Heart Disease'),
        'heart_attack': Cause(
            gbd_causes={'Ischemic heart disease', 'Hypertensive heart disease'}, label='Heart Disease'),
        'stroke': Cause(gbd_causes='Stroke', label='Stroke'),
        'chronic_kidney_disease': Cause(gbd_causes='Chronic kidney disease', label='Kidney Disease'),
        'lower_back_pain': Cause(gbd_causes={'Low back pain'}, label='Lower Back Pain')
    }

    # Params for conditions and events (dicts read in via excel documents in resources/cmd), then scalar params
    PARAMETERS = {
        **_per_item(conditions, '{}_onset', Types.DICT, _LM_DESC + 'onset of {}'),
        **_per_item(conditions, '{}_removal', Types.DICT, _LM_DESC + 'removal of {}'),
        **_per_item(conditions, '{}_hsi', Types.DICT, _HSI_DESC),
        **_per_item(events, '{}_onset', Types.DICT, _LM_DESC + 'onset of {}'),
        **_per_item(conditions, '{}_death', Types.DICT, _LM_DESC + 'death from {}'),
        **_per_item(events, '{}_death', Types.DICT, _LM_DESC + 'death from {}'),
        **_per_item(events, '{}_hsi', Types.DICT, _HSI_DESC),
        **_per_item(conditions, '{}_initial_prev', Types.DICT, 'initial prevalence of condition'),
        'prob_care_provided_given_seek_emergency_care': Parameter(
            Types.REAL, "The probability that correct care is fully provided to persons that have sought emergency care"
                        " for a Cardio-metabolic disorder."),
        'prob_ckd_patient_gets_dialysis': Parameter(
            Types.REAL, "The probability that patient with ckd has disease progression ultimately needing dialysis"),
        'interval_between_polls': Parameter(Types.INT, 'months between the main polling event'),
        'emergency_care_symptom_max_days': Parameter(
            Types.INT, 'max days of symptoms for person to seek emergency care in days'),
        'community_testing_schedule_buffer_days': Parameter(
            Types.INT, 'buffer days for community testing schedule to ensure testing occurs before next polling event'),
        'community_testing_deadline_buffer_days': Parameter(
            Types.INT, 'buffer days for community testing deadline to ensure testing '
                       'occurs before next polling event'),
        'symptom_onset_buffer_days': Parameter(
            Types.INT, 'buffer days for symptom onset to ensure it occurs before next polling event'),
        'event_buffer_days': Parameter(
            Types.INT, 'buffer days for event to ensure it occurs before next polling event'),
        'death_outcome_delay_days': Parameter(Types.INT, 'delay days for death outcome'),
        'weight_loss_min_wait_months': Parameter(Types.INT, 'minimum time for individual to loose weight in months'),
        'weight_loss_max_wait_months': Parameter(Types.INT, 'maximum time for individual to loose weight in months'),
        'medication_refill_interval_months': Parameter(Types.INT, 'interval for medication refill in months'),
        'medication_refill_deadline_window_days': Parameter(
            Types.INT, 'buffer window to complete medication refill in days'),
        'retry_appointment_start_delay_days': Parameter(
            Types.INT, 'days to wait before starting retry appointment window'),
        'retry_appointment_deadline_days': Parameter(Types.INT, 'maximum days allowed for retry appointment'),
        'min_age_for_assessment_years': Parameter(Types.INT, 'minimum age for assessment of CMD in years'),
        'bmi_threshold_for_risk_score': Parameter(Types.INT, 'BMI threshold for risk score calculation'),
        'min_risk_factors_for_scheduled_weight_loss': Parameter(
            Types.INT, 'minimum number of risk factors for individual to be recommended weight loss'),
        'bmi_threshold_weight_loss_advice': Parameter(Types.INT, 'BMI threshold for weight loss advice'),
        'tests_per_year': Parameter(
            Types.INT, 'tests to be undergone per year for conditions that require investigation'),
        'pr_bmi_reduction': Parameter(
            Types.REAL, 'probability of an individual having a reduction in BMI following weight loss treatment')
    }

    PROPERTIES = {
        **_per_item(conditions, 'nc_{}', Types.BOOL, 'Whether or not someone has {}', Property),
        **_per_item(events, 'nc_{}', Types.BOOL, 'Whether or not someone has had a {}', Property),
        **_per_item(conditions, 'nc_{}_ever_diagnosed', Types.BOOL,
                    'Whether or not someone has ever been diagnosed with {}', Property),
        **_per_item(conditions, 'nc_{}_date_diagnosis', Types.DATE, 'When someone has been diagnosed with {}',
                    Property),
        **_per_item(conditions, 'nc_{}_date_last_test', Types.DATE, 'When someone has last been tested for {}',
                    Property),
        **_per_item(conditions, 'nc_{}_on_medication', Types.BOOL, 'Whether or not someone is on medication for {}',
                    Property),
        **_per_item(conditions, 'nc_{}_medication_prevents_death', Types.BOOL,
                    'Whether or not medication (if provided) will prevent death from {}', Property),
        **_per_item(events, 'nc_{}_date_last_event', Types.DATE, 'Date of last {}', Property),
        **_per_item(events, 'nc_{}_ever_diagnosed', Types.BOOL,
                    'Whether or not someone has ever been diagnosed with {}', Property),
        **_per_item(events, 'nc_{}_date_diagnosis', Types.DATE, 'When someone has last been diagnosed with {}',
                    Property),
        **_per_item(events, 'nc_{}_on_medication', Types.BOOL,
                    'Whether or not someone has ever been diagnosed with {}', Property),
        **_per_item(events, 'nc_{}_medication_prevents_death', Types.BOOL,
                    'Whether or not medication will prevent death from {}', Property),
        **_per_item(events, 'nc_{}_scheduled_date_death', Types.DATE, 'Scheduled date of death from {}', Property),
        'nc_ever_weight_loss_treatment': Property(Types.BOOL,
                                                  'whether or not the person has ever had weight loss treatment'),
        'nc_weight_loss_worked': Property(Types.BOOL, 'whether or not weight loss treatment worked'),
        'nc_risk_score': Property(Types.INT, 'score to represent number of risk conditions the person has'),
        'nc_ckd_total_dialysis_sessions': Property(Types.INT,
                                                   'total number of dialysis sessions the person has ever had'),
    }

    # Default values (by suffix to `nc_<condition>`/`nc_<event>`) of the properties of conditions and events
    _condition_defaults = {'_ever_diagnosed': False, '_date_diagnosis': pd.NaT, '_date_last_test': pd.NaT,
                           '_on_medication': False, '_medication_prevents_death': False}
    _event_defaults = {'': False, '_date_last_event': pd.NaT, '_ever_diagnosed': False, '_date_diagnosis': pd.NaT,
                       '_on_medication': False, '_scheduled_date_death': pd.NaT, '_medication_prevents_death': False}

    def __init__(self, name=None, do_log_df: bool = False, do_condition_combos: bool = False):

        super().__init__(name)

        self.conditions = CardioMetabolicDisorders.conditions
        self.events = CardioMetabolicDisorders.events

        # Create list that includes the nc_ prefix for conditions in this module
        self.condition_list = ['nc_' + cond for cond in CardioMetabolicDisorders.conditions]

        # Store the symptoms that this module will use (for conditions only):
        self.symptoms = {f"{s}_symptoms" for s in self.conditions if s != "hypertension"}

        # Dict to hold the probability of onset of different types of symptom given a condition
        self.prob_symptoms = dict()
        # Retrieve age range categories from Demography module
        self.age_cats = None
        # Dict to hold the DALY weights
        self.daly_wts = dict()

        # Store bools for whether or not to log the df or log combinations of co-morbidities
        self.do_log_df = do_log_df
        self.do_condition_combos = do_condition_combos

        # Dict to hold trackers for counting events
        self.trackers = None

        # Dicts of linear models (for conditions, and for occurrence of events)
        self.lms_onset = dict()
        self.lms_removal = dict()
        self.lms_death = dict()
        self.lms_symptoms = dict()
        self.lms_testing = dict()
        self.lms_event_onset = dict()
        self.lms_event_death = dict()
        self.lms_event_symptoms = dict()

        # Dictionary to hold date onset
        self.diabetes_onset_dates = {}

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Read parameter values from files for condition onset, removal, deaths, and initial prevalence.

        Folders
            ResourceFile_cmd_condition_onset = parameters for onset of conditions
            ResourceFile_cmd_condition_removal  = parameters for removal of conditions
            ResourceFile_cmd_condition_death  = parameters for death rate from conditions
            ResourceFile_cmd_condition_prevalence  = initial and target prevalence for conditions
            ResourceFile_cmd_condition_symptoms  = symptoms for conditions
            ResourceFile_cmd_condition_hsi  = HSI parameters for conditions
            ResourceFile_cmd_condition_testing  = community testing parameters for conditions (currently only
            hypertension)
            ResourceFile_cmd_events  = parameters for occurrence of events
            ResourceFile_cmd_events_death  = parameters for death rate from events
            ResourceFile_cmd_events_symptoms  = symptoms for events
            ResourceFile_cmd_events_hsi  = HSI parameters for events

        """
        cmd_path = resourcefilepath / "cmd"
        files = {name: read_csv_files(cmd_path / f"ResourceFile_cmd_{name}", files=None) for name in [
            'condition_onset', 'condition_removal', 'condition_death', 'condition_prevalence', 'condition_symptoms',
            'condition_hsi', 'condition_testing', 'events', 'events_death', 'events_symptoms', 'events_hsi']}

        self.load_parameters_from_dataframe(pd.read_csv(cmd_path / "parameter_values.csv"))

        def get_values(params, value):
            """replaces nans in the 'value' key with specified value"""
            params['value'] = params['value'].replace(np.nan, value)
            params['value'] = params['value'].astype(float)
            return params.set_index('parameter_name')['value']

        p = self.parameters

        for condition in self.conditions:
            for suffix, file, nan_value in [('onset', 'onset', 1), ('removal', 'removal', 1), ('death', 'death', 1),
                                            ('initial_prev', 'prevalence', 0), ('symptoms', 'symptoms', 1),
                                            ('hsi', 'hsi', 1)]:
                p[f'{condition}_{suffix}'] = get_values(files[f'condition_{file}'][condition], nan_value)

        p['hypertension_testing'] = get_values(files['condition_testing']['hypertension'], 1)

        for event in self.events:
            for suffix, file in [('onset', 'events'), ('death', 'events_death'), ('symptoms', 'events_symptoms'),
                                 ('hsi', 'events_hsi')]:
                p[f'{event}_{suffix}'] = get_values(files[file][event], 1)

        # Check that every value has been read-in successfully
        for param_name in self.PARAMETERS:
            assert self.parameters[param_name] is not None, f'Parameter "{param_name}" has not been set.'

        # -------------------------------------------- SYMPTOMS -------------------------------------------------------
        # Retrieve symptom probabilities
        for name in self.conditions + self.events:
            self.prob_symptoms[name] = p[f'{name}_symptoms'] if not p[f'{name}_symptoms'].empty else {}

        # Register symptoms for conditions and give non-generic symptom 'average' healthcare seeking, except for
        # chronic lower back pain, which has no healthcare seeking in adults
        for symptom_name in self.symptoms:
            if symptom_name == "chronic_lower_back_pain_symptoms":
                symptom = Symptom(name=symptom_name, no_healthcareseeking_in_adults=True)
            else:
                symptom = Symptom(name=symptom_name, odds_ratio_health_seeking_in_adults=1.0)
            self.sim.modules['SymptomManager'].register_symptom(symptom)
        # Register symptoms from events and make them emergencies
        for event in self.events:
            self.sim.modules['SymptomManager'].register_symptom(
                Symptom.emergency(name=f'{event}_damage', which='adults'))

    def initialise_population(self, population):
        """
        Set property values for the initial population.
        """
        self.age_cats = self.sim.modules['Demography'].AGE_RANGE_CATEGORIES
        df = population.props

        men = df.is_alive & (df.sex == 'M')
        women = df.is_alive & (df.sex == 'F')

        def sample_eligible(_filter, _p, values):
            """uses filter to get eligible population and samples individuals using p; for those selected, sets the
            columns in `values` to the corresponding value"""
            eligible = df.index[_filter]
            selected = self.rng.choice([True, False], size=len(eligible), p=[_p, 1 - _p])
            if sum(selected):
                for col, val in values.items():
                    df.loc[eligible[selected], col] = val

        for condition in self.conditions:
            c = f'nc_{condition}'
            p = self.parameters[f'{condition}_initial_prev']
            # Men & women without condition
            men_wo_cond = men & ~df[c]
            women_wo_cond = women & ~df[c]
            for _age_range in self.age_cats:
                # Select all eligible individuals (men & women w/o condition and in age range)
                sample_eligible(men_wo_cond & (df.age_range == _age_range), p[f'm_{_age_range}'], {c: True})
                sample_eligible(women_wo_cond & (df.age_range == _age_range), p[f'f_{_age_range}'], {c: True})

            # Initialise diabetes onset dates for those with prevalent diabetes
            if condition == 'diabetes':
                for person_id in df.index[df.is_alive & df.nc_diabetes]:
                    if person_id not in self.diabetes_onset_dates:
                        self.diabetes_onset_dates[person_id] = self.sim.date

            # ----- Set variables to false / NaT for everyone
            for suffix, value in self._condition_defaults.items():
                df.loc[df.is_alive, c + suffix] = value

            # ----- Sample among eligible population who have condition to set initial proportion diagnosed & on
            # medication
            sample_eligible(df[c], self.parameters[f'{condition}_hsi']['pr_diagnosed'],
                            {f'{c}_ever_diagnosed': True, f'{c}_date_diagnosis': self.sim.date,
                             f'{c}_date_last_test': self.sim.date, f'{c}_on_medication': True})

            # For those on medication, sample to set initial proportion for whom medication prevents death
            sample_eligible(df[f'{c}_on_medication'], self.parameters[f'{condition}_hsi']['pr_treatment_works'],
                            {f'{c}_medication_prevents_death': True})

            # ----- Impose the symptom on random sample of those with each condition to have:
            for symptom in self.prob_symptoms[condition].keys():
                lm_init_symptoms = LinearModel(
                    LinearModelType.MULTIPLICATIVE,
                    self.prob_symptoms[condition].get(f'{symptom}'),
                    Predictor(c, conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
                    .when(True, 1.0).when(False, 0.0))
                has_symptom_at_init = lm_init_symptoms.predict(df.loc[df.is_alive], self.rng)
                self.sim.modules['SymptomManager'].change_symptom(
                    person_id=has_symptom_at_init.index[has_symptom_at_init].tolist(),
                    symptom_string=f'{symptom}',
                    add_or_remove='+',
                    disease_module=self)

        # ----- Set ever_diagnosed, date of diagnosis, and on_medication to false / NaT for everyone
        for event in self.events:
            for suffix, value in self._event_defaults.items():
                df.loc[df.is_alive, f'nc_{event}{suffix}'] = value

        # ----- Generate the initial "risk score" for the population based on exercise, diet, tobacco, alcohol, BMI
        self.update_risk_score()

        # ----- Set all other parameters to False / NaT
        df.loc[df.is_alive, 'nc_ever_weight_loss_treatment'] = False
        df.loc[df.is_alive, 'nc_weight_loss_worked'] = False
        df.loc[df.is_alive, 'nc_ckd_total_dialysis_sessions'] = 0

    def initialise_simulation(self, sim):
        """Schedule:
        * Main Polling Event
        * Main Logging Event
        * Build the LinearModels for the onset/removal of each condition:
        """
        interval = self.parameters['interval_between_polls']
        sim.schedule_event(CardioMetabolicDisorders_MainPollingEvent(self, interval), sim.date)
        sim.schedule_event(CardioMetabolicDisorders_LoggingEvent(self), sim.date)

        # Get DALY weights
        if 'HealthBurden' in self.sim.modules.keys():
            for name, code in [('diabetes_uncomplicated', 971), ('diabetes_complicated', 970),
                               ('chronic_kidney_disease_moderate', 978), ('chronic_ischemic_hd', 697),
                               ('chronic_lower_back_pain', 1180), ('stroke', 701),
                               ('heart_attack_acute_days_1_2', 689), ('heart_attack_acute_days_3_28', 693)]:
                self.daly_wts[f'daly_{name}'] = self.sim.modules['HealthBurden'].get_daly_weight(sequlae_code=code)
            # Days 1-2 of heart attack have a more severe weight than days 3028; the average of these is what is used
            # for the DALY weight for any heart attack event
            self.daly_wts['daly_heart_attack_avg'] = (
                (2 / 28) * self.daly_wts['daly_heart_attack_acute_days_1_2']
                + (26 / 28) * self.daly_wts['daly_heart_attack_acute_days_3_28']
            )

        self.trackers = {
            'onset_condition': Tracker(conditions=self.conditions, age_groups=self.age_cats),
            'incident_event': Tracker(conditions=self.events, age_groups=self.age_cats),
            'prevalent_event': Tracker(conditions=self.events, age_groups=self.age_cats),
        }

        # Build the LinearModel for onset/removal/deaths for each condition
        # Baseline probability of condition onset, removal, and death are annual; in LinearModel, rates are adjusted to
        # be consistent with the polling interval
        for condition in self.conditions:
            for lm_type, lms in [('onset', self.lms_onset), ('removal', self.lms_removal), ('death', self.lms_death)]:
                lms[condition] = self.build_linear_model(condition, interval, lm_type=lm_type)
            self.lms_symptoms[condition] = self.build_linear_model_symptoms(condition, interval)

        # Hypertension is the only condition for which we assume some community-based testing occurs; build LM based on
        # age / sex
        self.lms_testing['hypertension'] = self.build_linear_model('hypertension', interval, lm_type='testing')

        for event in self.events:
            self.lms_event_onset[event] = self.build_linear_model(event, interval, lm_type='onset')
            self.lms_event_death[event] = self.build_linear_model(event, interval, lm_type='death')
            self.lms_event_symptoms[event] = self.build_linear_model_symptoms(event, interval)

        # ------------------------------------------ DEFINE THE TESTS -------------------------------------------------
        # Create the diagnostic representing the assessment for whether a person is diagnosed with each condition and
        # event (blood pressure measurement for hypertension). NB. Sensitivity/specificity is assumed to be 100%
        for name in ['diabetes', 'hypertension', 'chronic_lower_back_pain', 'chronic_kidney_disease',
                     'chronic_ischemic_hd', 'ever_stroke', 'ever_heart_attack']:
            kwargs = {'item_codes': self.parameters[f'{name}_hsi']['test_item_code'].astype(int)} \
                if name in ('diabetes', 'chronic_kidney_disease') else {}
            self.sim.modules['HealthSystem'].dx_manager.register_dx_test(
                **{f'assess_{name}': DxTest(property=f'nc_{name}', **kwargs)})

    def build_linear_model(self, condition, interval_between_polls, lm_type):
        """
        Build a linear model for the risk of onset, removal, or death from a condition, occurrence or death from an
        event, and community-based testing for hypertension.
        :param condition: the condition or event to build the linear model for
        :param interval_between_polls: the duration (in months) between the polls
        :param lm_type: whether or not the lm is for onset, removal, death, or event in order to select the correct
        parameter set below
        :return: a linear model
        """

        # Load parameters for correct condition/event
        p = self.parameters[f'{condition}_{lm_type}']

        # For events, probability of death does not need to be standardised to poll interval since event is a discrete
        # occurrence
        if condition.startswith('ever_') and lm_type == 'death':
            baseline_annual_probability = p['baseline_annual_probability']
        else:
            baseline_annual_probability = 1 - math.exp(-interval_between_polls / 12 * p['baseline_annual_probability'])
        # LinearModel expects native python types - if it's numpy type, convert it
        baseline_annual_probability = float(baseline_annual_probability)

        def categorical(col, conditions_and_keys):
            pred = Predictor(col, conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            for _condition, key in conditions_and_keys:
                pred.when(_condition, p[key])
            return pred

        def booleans(*cols_and_keys):
            return [Predictor(col).when(True, p[key]) for col, key in cols_and_keys]

        def numbered(col, prefix, n):
            return categorical(col, [(str(i), f'{prefix}_{i}') for i in range(1, n + 1)])

        predictors = [
            Predictor('sex').when('M', p['rr_male']),
            categorical('age_years', [(f'.between({a}, {a + 4})', f'rr_{a}_{a + 4}') for a in range(0, 100, 5)]
                        + [('>= 100', 'rr_100')]),
            *booleans(('li_urban', 'rr_urban')),
            numbered('li_wealth', 'rr_wealth', 5),
            numbered('li_bmi', 'rr_bmi', 5),
            *booleans(('li_low_ex', 'rr_low_exercise'), ('li_high_salt', 'rr_high_salt'),
                      ('li_high_sugar', 'rr_high_sugar'), ('li_tob', 'rr_tobacco'), ('li_ex_alc', 'rr_alcohol')),
            numbered('li_mar_stat', 'rr_marital_status', 3),
            *booleans(('li_in_ed', 'rr_in_education')),
            numbered('li_ed_lev', 'rr_current_education_level', 3),
            *booleans(('li_unimproved_sanitation', 'rr_unimproved_sanitation'),
                      ('li_no_access_handwashing', 'rr_no_access_handwashing'),
                      ('li_no_clean_drinking_water', 'rr_no_clean_drinking_water'),
                      ('li_wood_burn_stove', 'rr_wood_burning_stove'),
                      ('nc_diabetes', 'rr_diabetes'),
                      ('nc_hypertension', 'rr_hypertension'),
                      ('de_depr', 'rr_depression'),
                      ('nc_chronic_kidney_disease', 'rr_chronic_kidney_disease'),
                      ('nc_chronic_lower_back_pain', 'rr_chronic_lower_back_pain'),
                      ('nc_chronic_ischemic_hd', 'rr_chronic_ischemic_heart_disease'),
                      ('nc_ever_stroke', 'rr_ever_stroke'),
                      ('nc_ever_heart_attack', 'rr_ever_heart_attack'),
                      ('nc_diabetes_on_medication', 'rr_diabetes_on_medication'),
                      ('nc_hypertension_on_medication', 'rr_hypertension_on_medication'),
                      ('nc_chronic_lower_back_pain_on_medication', 'rr_chronic_lower_back_pain_on_medication'),
                      ('nc_chronic_kidney_disease_on_medication', 'rr_chronic_kidney_disease_on_medication'),
                      ('nc_chronic_ischemic_hd_on_medication', 'rr_chronic_ischemic_heart_disease_on_medication'),
                      ('nc_ever_stroke_on_medication', 'rr_stroke_on_medication'),
                      ('nc_ever_heart_attack_on_medication', 'rr_heart_attack_on_medication')),
        ]

        if "Hiv" in self.sim.modules:
            predictors.append(Predictor().when('hv_inf & (hv_art != "on_VL_suppressed")', p['rr_hiv']))

        return LinearModel(LinearModelType.MULTIPLICATIVE, baseline_annual_probability, *predictors)

    def build_linear_model_symptoms(self, condition, interval_between_polls):
        """
        Build a linear model for the risk of symptoms from a condition.
        :param condition: the condition to build the linear model for
        :param interval_between_polls: the duration (in months) between the polls
        :return: a dict of linear models (keyed by symptom)
        """
        p = self.prob_symptoms[condition]
        return {
            f'{symptom}': LinearModel(LinearModelType.MULTIPLICATIVE,
                                      1 - math.exp(-interval_between_polls / 12 * p.get(f'{symptom}')),
                                      Predictor(f'nc_{condition}').when(True, 1.0).otherwise(0.0))
            for symptom in p.keys()
        }

    def on_birth(self, mother_id, child_id):
        """Initialise our properties for a newborn individual.
        :param mother_id: the mother for this child
        :param child_id: the new child
        """
        df = self.sim.population.props
        for condition in self.conditions:
            df.at[child_id, f'nc_{condition}'] = False
            for suffix, value in self._condition_defaults.items():
                df.at[child_id, f'nc_{condition}{suffix}'] = value
        for event in self.events:
            for suffix, value in self._event_defaults.items():
                df.at[child_id, f'nc_{event}{suffix}'] = value
        df.at[child_id, 'nc_risk_score'] = 0
        df.at[child_id, 'nc_ckd_total_dialysis_sessions'] = 0

    def update_risk_score(self):
        """
        Generates or updates the risk score for individuals at initialisation of population or at each polling event
        """
        df = self.sim.population.props
        p = self.parameters
        df.loc[df.is_alive, 'nc_risk_score'] = (df[[
            'li_low_ex', 'li_high_salt', 'li_high_sugar', 'li_tob', 'li_ex_alc']] > 0).sum(1)
        df.loc[df['li_bmi'] >= p['bmi_threshold_for_risk_score'], ['nc_risk_score']] += 1

    def report_daly_values(self):
        """Report disability weight (average values for the last month) to the HealthBurden module"""

        def left_censor(obs, window_open):
            return obs.apply(lambda x: max(x, window_open) if pd.notnull(x) else pd.NaT)

        df = self.sim.population.props
        who_has = self.sim.modules['SymptomManager'].who_has

        dw = pd.DataFrame(data=0.0, index=df.index[df.is_alive], columns=self.CAUSES_OF_DISABILITY.keys())

        # Diabetes: give everyone who is diagnosed or on medication uncomplicated diabetes daly weight
        dw['diabetes'].loc[df['nc_diabetes_ever_diagnosed'] | df['nc_diabetes_on_medication']] = self.daly_wts[
            'daly_diabetes_uncomplicated']
        # Diabetes: overwrite those with symptoms to have complicated diabetes daly weight
        # Chronic Lower Back Pain / Chronic Kidney Disease: give those who have symptoms moderate weight
        # Chronic Ischemic Heart Disease: give everyone with CIHD symptoms moderate CIHD daly weight
        for cause, condition, weight in [('diabetes', 'diabetes', 'diabetes_complicated'),
                                         ('lower_back_pain', 'chronic_lower_back_pain', 'chronic_lower_back_pain'),
                                         ('chronic_kidney_disease', 'chronic_kidney_disease',
                                          'chronic_kidney_disease_moderate'),
                                         ('chronic_ischemic_hd', 'chronic_ischemic_hd', 'chronic_ischemic_hd')]:
            dw[cause].loc[who_has(f'{condition}_symptoms')] = self.daly_wts[f'daly_{weight}']

        # Stroke: give everyone moderate long-term consequences daly weight
        dw['stroke'].loc[df.nc_ever_stroke] = self.daly_wts['daly_stroke']

        # Heart Attack: first calculate proportion of month spent following heart attack, then attach weighted daly
        # Calculate fraction of the last month that was spent after having a heart attack
        days_in_last_month = (self.sim.date - (self.sim.date - DateOffset(months=1))).days
        start_heart_attack = left_censor(
            df.loc[df.is_alive, 'nc_ever_heart_attack_date_last_event'], self.sim.date - DateOffset(months=1)
        )
        dur_heart_attack_in_days = (self.sim.date - start_heart_attack).dt.days.clip(
            lower=0, upper=days_in_last_month).fillna(0.0)
        fraction_of_month_heart_attack = dur_heart_attack_in_days / days_in_last_month
        dw['heart_attack'] = fraction_of_month_heart_attack * self.daly_wts['daly_heart_attack_avg']

        return dw

    def report_summary_stats(self):
        """Report age- and sex-specific prevalence of diseases to the HealthBurden module"""
        df = self.sim.population.props
        return {f'number with {c}': get_counts_by_sex_and_age_group(df, f'nc_{c}') for c in self.conditions}

    def on_hsi_alert(self, person_id, treatment_id):
        """
        This is called whenever there is an HSI event commissioned by one of the other disease modules.
        """
        pass

    def do_at_generic_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs
    ) -> None:
        # This is called by the HSI generic first appts module whenever a
        # person attends an appointment and determines if the person will
        # be tested for one or more conditions.
        # A maximum of one instance of `HSI_CardioMetabolicDisorders_Investigations`
        # is created for the person, during which multiple conditions can
        # be investigated.
        p = self.parameters
        if individual_properties["age_years"] <= p['min_age_for_assessment_years']:
            return

        # The list of conditions that will be investigated in follow-up HSI
        conditions_to_investigate = []
        # Marker for whether the person has any symptoms of interest
        has_any_cmd_symptom = False

        # Determine if there are any conditions that should be investigated:
        for condition in self.conditions:
            if individual_properties[f"nc_{condition}_ever_diagnosed"]:
                continue
            has_symptom = f"{condition}_symptoms" in symptoms
            date_of_last_test = individual_properties[f"nc_{condition}_date_last_test"]
            next_test_due = (
                pd.isnull(date_of_last_test)
                or (self.sim.date - date_of_last_test).days > (DAYS_IN_YEAR / p['tests_per_year'])
            )
            # If the person is not already diagnosed, and either has the symptom or is due a routine check,
            # ... add this condition to be investigated in the appointment.
            if has_symptom or (
                next_test_due
                and (self.rng.random_sample() < p[f"{condition}_hsi"].get("pr_assessed_other_symptoms"))
            ):
                conditions_to_investigate.append(condition)
            has_any_cmd_symptom |= has_symptom

        # Schedule follow-up HSI *if* there are any conditions to investigate:
        if conditions_to_investigate:
            event = HSI_CardioMetabolicDisorders_Investigations(
                module=self,
                person_id=person_id,
                conditions_to_investigate=conditions_to_investigate,
                has_any_cmd_symptom=has_any_cmd_symptom,
            )
            schedule_hsi_event(event, topen=self.sim.date, priority=0)

    def do_at_generic_first_appt_emergency(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        # This is called by the HSI generic first appts module whenever a person attends
        # an emergency appointment and determines if they will receive emergency care
        # based on the duration of time since symptoms have appeared. A maximum of one
        # instance of `HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment`
        # is created for the person, during which multiple events can be investigated.
        # If the person has symptoms of damage from within the last 3 days, schedule them for emergency care
        ev_to_investigate = [
            ev for ev in self.events
            if f"{ev}_damage" in symptoms and (
                (self.sim.date - individual_properties[f"nc_{ev}_date_last_event"]).days
                <= self.parameters['emergency_care_symptom_max_days']
            )
        ]
        if ev_to_investigate:
            event = HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment(
                module=self,
                person_id=person_id,
                events_to_investigate=ev_to_investigate,
            )
            schedule_hsi_event(event, topen=self.sim.date, priority=1)


class Tracker:
    """Helper class for keeping a count with respect to some conditions and some age-groups"""

    def __init__(self, conditions: list, age_groups: list):
        self._conditions = conditions
        self._age_groups = age_groups
        self._tracker = self._make_new_tracker()

    def _make_new_tracker(self):
        return {c: {a: 0.0 for a in self._age_groups} for c in self._conditions}

    def reset(self):
        self._tracker = self._make_new_tracker()

    def add(self, condition: str, _to_add: dict):
        for _a in _to_add:
            if _a in self._tracker[condition]:
                self._tracker[condition][_a] += _to_add[_a]

    def report(self):
        return self._tracker


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
#
#   The regular event that actually changes individuals' condition or event status, occurring every 3 months
#   and synchronously for all persons.
#   Individual level events (HSI, death or cardio-metabolic events) may occur at other times.
# ---------------------------------------------------------------------------------------------------------


class CardioMetabolicDisorders_MainPollingEvent(RegularEvent, PopulationScopeEventMixin):
    """The Main Polling Event.
    * Establishes onset of each condition
    * Establishes removal of each condition
    * Schedules events that arise, according the condition.
    """

    def __init__(self, module, interval_between_polls):
        """The Main Polling Event of the CardioMetabolicDisorders Module

        :param module: the module that created this event
        """
        super().__init__(module, frequency=DateOffset(months=interval_between_polls))
        assert isinstance(module, CardioMetabolicDisorders)

    def apply(self, population):
        """Apply this event to the population.

        :param population: the current population
        """
        df = population.props
        m = self.module
        p = m.parameters
        rng = m.rng
        next_poll = self.sim.date + self.frequency

        def predict(lm, eligible_population):
            return lm.predict(df.loc[eligible_population], rng, squeeze_single_row_output=False)

        def date_before_next_poll(buffer_days):
            return random_date(self.sim.date, next_poll - pd.DateOffset(days=buffer_days), rng)

        # -------------------------------- COMMUNITY SCREENING FOR HYPERTENSION ---------------------------------------
        # A subset of individuals aged >= 50 will receive a blood pressure measurement without directly presenting to
        # the healthcare system
        will_test = predict(m.lms_testing['hypertension'], df.is_alive & ~df['nc_hypertension_ever_diagnosed'])

        # Schedule persons for community testing before next polling event
        for person_id in will_test[will_test].index:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=HSI_CardioMetabolicDisorders_CommunityTestingForHypertension(person_id=person_id, module=m),
                priority=1,
                topen=date_before_next_poll(p['community_testing_schedule_buffer_days']),
                tclose=next_poll - pd.DateOffset(days=p['community_testing_deadline_buffer_days'])
            )

        # ------------------------------ DETERMINE ONSET / REMOVAL OF CONDITIONS  -------------------------------------
        for condition in m.conditions:
            c = f'nc_{condition}'

            # Onset:
            acquires_condition = predict(m.lms_onset[condition], df.is_alive & ~df[c])
            idx_acquires_condition = acquires_condition[acquires_condition].index
            df.loc[idx_acquires_condition, c] = True

            # Store onset dates only for diabetes
            if condition == 'diabetes':
                for person_id in idx_acquires_condition:
                    if person_id not in m.diabetes_onset_dates:
                        m.diabetes_onset_dates[person_id] = self.sim.date

            # Add incident cases to the tracker
            m.trackers['onset_condition'].add(
                condition, df.loc[idx_acquires_condition].groupby('age_range').size().to_dict()
            )

            # Schedule symptom onset for both those with new onset of condition and those who already have condition,
            # among those who do not have the symptom already
            has_symptoms = len(m.lms_symptoms[condition]) > 0
            if has_symptoms:
                symptom_onset = predict(m.lms_symptoms[condition][f'{condition}_symptoms'], df.is_alive & df[c] & ~(
                    df.index.isin(self.sim.modules['SymptomManager'].who_has(f'{condition}_symptoms'))))
                idx_symptom_onset = symptom_onset[symptom_onset].index
                if idx_symptom_onset.any():
                    # Schedule symptom onset some time before next polling event
                    for symptom in m.prob_symptoms[condition].keys():
                        self.sim.modules['SymptomManager'].change_symptom(
                            person_id=idx_symptom_onset.tolist(),
                            symptom_string=f'{symptom}',
                            add_or_remove='+',
                            date_of_onset=date_before_next_poll(p['symptom_onset_buffer_days']),
                            disease_module=m)

            # Removal:
            eligible_population = df.is_alive & df[c]
            if has_symptoms:
                eligible_population &= ~symptom_onset
            loses_condition = predict(m.lms_removal[condition], eligible_population)
            idx_loses_condition = loses_condition[loses_condition].index
            df.loc[idx_loses_condition, c] = False
            df.loc[idx_loses_condition, f'{c}_on_medication'] = False
            if condition != 'hypertension':
                # Remove all symptoms of condition instantly
                self.sim.modules['SymptomManager'].change_symptom(
                    person_id=idx_loses_condition.tolist(),
                    symptom_string=f'{condition}_symptoms',
                    add_or_remove='-',
                    disease_module=m)

            # --------------------------- DEATH FROM CARDIO-METABOLIC CONDITION ---------------------------------------
            # There is a risk of death for those who have a cardio-metabolic condition.
            # Death is assumed to happen on a random day in the time before the next polling event.
            selected_to_die = predict(m.lms_death[condition], df.is_alive & df[c])
            for person_id in selected_to_die[selected_to_die].index:
                self.sim.schedule_event(CardioMetabolicDisordersDeathEvent(m, person_id, condition),
                                        date_before_next_poll(1))

        # ---------------------------------- DETERMINE OCCURRENCE OF EVENTS  ------------------------------------------
        for event in m.events:
            has_event = m.lms_event_onset[event].predict(df.loc[df.is_alive], rng)
            if has_event.any():  # catch in case no one has an event
                for person_id in has_event[has_event].index:
                    self.sim.schedule_event(CardioMetabolicDisordersEvent(m, person_id, event),
                                            date_before_next_poll(p['event_buffer_days']))

                    # Add cases to either incident or prevalent list of cases
                    tracker = 'prevalent_event' if df.at[person_id, f'nc_{event}'] else 'incident_event'
                    m.trackers[tracker].add(event, {df.at[person_id, 'age_range']: 1})


class CardioMetabolicDisordersEvent(Event, IndividualScopeEventMixin):
    """
    This is an Cardio Metabolic Disorders event (indicating an emergency occurrence of stroke or heart attack).
    It has been scheduled to occur by the CardioMetabolicDisorders_MainPollingEvent.
    :param event: the event occurring
    """

    def __init__(self, module, person_id, event):
        super().__init__(module, person_id=person_id)
        self.event = event

    def apply(self, person_id):
        df = self.sim.population.props
        p = self.module.parameters

        if not df.at[person_id, 'is_alive']:
            return

        df.at[person_id, f'nc_{self.event}'] = True
        df.at[person_id, f'nc_{self.event}_date_last_event'] = self.sim.date

        # Add the outward symptom to the SymptomManager. This will result in emergency care being sought for any
        # event that takes place
        self.sim.modules['SymptomManager'].change_symptom(
            person_id=person_id,
            disease_module=self.module,
            add_or_remove='+',
            symptom_string=f'{self.event}_damage'
        )

        # ------------------------------------ DETERMINE OUTCOME OF THIS EVENT ----------------------------------------
        death_lm = self.module.lms_event_death[self.event]
        prob_death = death_lm.predict(df[death_lm.columns_used(df)].loc[[person_id]])
        # Schedule a future death event for 7 days' time
        date_of_outcome = self.sim.date + DateOffset(days=p['death_outcome_delay_days'])
        if self.module.rng.random_sample() < prob_death[person_id]:
            df.at[person_id, f'nc_{self.event}_scheduled_date_death'] = date_of_outcome
            self.sim.schedule_event(CardioMetabolicDisordersDeathEvent(self.module, person_id,
                                                                       originating_cause=self.event), date_of_outcome)


class CardioMetabolicDisordersDeathEvent(Event, IndividualScopeEventMixin):
    """
    Performs the Death operation on an individual and logs it.
    :param originating_cause: the originating cause of the death, which can be a condition or an event
    """

    def __init__(self, module, person_id, originating_cause):
        super().__init__(module, person_id=person_id)
        self.originating_cause = originating_cause

    def apply(self, person_id):
        df = self.sim.population.props
        person = df.loc[person_id]
        cause = self.originating_cause

        # Check still alive and still have condition (has not resolved); there is no death if being treated with
        # regular medication for condition that will prevent death
        if person.is_alive and person[f'nc_{cause}'] and not (
            person[f'nc_{cause}_on_medication'] and df.at[person_id, f'nc_{cause}_medication_prevents_death']
        ):
            self.check_if_event_and_do_death(person_id)

    def check_if_event_and_do_death(self, person_id):
        """
        Helper function to perform do_death if person dies of a condition or event. If person dies of an event, this
        will only perform do_death if the scheduled date of death matches the current date (to allow for the possibility
        that treatment will intercede in an prevent death from the event).
        Conditions have no scheduled date of death, so proceed with death.
        """
        person = self.sim.population.props.loc[person_id]
        cause = f'{self.originating_cause}'
        if cause not in self.module.events or self.sim.date == person[f'nc_{cause}_scheduled_date_death']:
            self.sim.modules['Demography'].do_death(individual_id=person_id, cause=cause,
                                                    originating_module=self.module)


class CardioMetabolicDisordersWeightLossEvent(Event, IndividualScopeEventMixin):
    """
    Gives an individual a probability of losing weight (via a reduction in li_bmi) and records the change in
    population.props
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        df = self.sim.population.props
        if not get_person_properties(df, person_id, ['is_alive']).is_alive:
            return
        if self.module.rng.random_sample() < self.module.parameters['pr_bmi_reduction']:
            # for bmi equal to 1, we decrease it to np.nan to avoid a new category error
            if not df.at[person_id, 'li_bmi'] > 1:
                df.at[person_id, 'li_bmi'] = np.nan
            else:
                df.at[person_id, 'li_bmi'] -= 1
            df.at[person_id, 'nc_weight_loss_worked'] = True


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
#
#   Put the logging events here. There should be a regular logger outputting current states of the
#   population. There may also be a loggig event that is driven by particular events.
# ---------------------------------------------------------------------------------------------------------

class CardioMetabolicDisorders_LoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """Produce a summary of the numbers of people with respect to the action of this module.
        """

        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))
        self.date_last_run = self.sim.date
        self.AGE_RANGE_LOOKUP = self.sim.modules['Demography'].AGE_RANGE_LOOKUP
        assert isinstance(module, CardioMetabolicDisorders)

    def apply(self, population):
        m = self.module
        demog_module = self.sim.modules['Demography']

        # Log counts in the trackers
        for key, tracker, kind in [('incidence_count_by_condition', 'onset_condition', 'events'),
                                   ('incidence_count_by_incident_event', 'incident_event', 'incident events'),
                                   ('incidence_count_by_prevalent_event', 'prevalent_event', 'prevalent events')]:
            logger.info(key=key,
                        data=m.trackers[tracker].report(),
                        description=f"count of {kind} occurring between each successive poll of logging event every "
                                    f"{self.repeat} months")

        # Reset trackers
        for _tracker in m.trackers:
            m.trackers[_tracker].reset()

        def age_cats(ages_in_years):
            return pd.Series(pd.Categorical(ages_in_years.map(demog_module.AGE_RANGE_LOOKUP),
                                            categories=demog_module.AGE_RANGE_CATEGORIES, ordered=True))

        # Function to prepare a groupby for logging
        def proportion_of_something_in_a_groupby_ready_for_logging(_df, something, groupbylist):
            dfx = _df.groupby(groupbylist).apply(lambda dft: pd.Series(
                {'something': dft[something].sum(), 'not_something': (~dft[something]).sum()}))
            pr = dfx['something'] / dfx.sum(axis=1)

            # create into a dict with keys as strings
            pr = pr.reset_index()
            pr['flat_index'] = ''
            for _i in range(len(pr)):
                pr.at[_i, 'flat_index'] = '__'.join([f"{_col}={pr.at[_i, _col]}" for _col in groupbylist])
            pr = pr.set_index('flat_index', drop=True)
            pr = pr.drop(columns=groupbylist)
            return pr[0].to_dict()

        # Output the person-years lived by single year of age in the past year
        df = population.props
        delta = pd.DateOffset(years=1)
        for name in m.conditions + m.events:
            # mask is a Series restricting dataframe to individuals who do not have the condition, which is passed to
            # demography module to calculate person-years lived without the condition
            mask = (df.is_alive & ~df[f'nc_{name}'])
            py = de.Demography.calc_py_lived_in_last_year(demog_module, delta, mask)
            py['age_range'] = age_cats(py.index)
            py = py.groupby('age_range').sum()
            logger.info(key=f'person_years_{name}', data=py.to_dict())

        # Prevalence of conditions and events broken down by sex and age, and among adults aged 20 or older
        adults = df.is_alive & (df.age_years >= 20)
        for name in m.conditions + m.events:
            is_condition = name in m.conditions
            logger.info(
                key=f'{name}_prevalence_by_age_and_sex',
                description='current fraction of the population classified as having condition, by sex and age',
                data={'data': proportion_of_something_in_a_groupby_ready_for_logging(df, f'nc_{name}',
                                                                                     ['sex', 'age_range'])}
            )
            n_with = len(df[df[f'nc_{name}'] & adults])
            logger.info(
                key=f'{name}_prevalence',
                description='current fraction of the adult population classified as having '
                            + ('condition' if is_condition else 'event'),
                data={'prevalence': n_with / len(df[adults])}
            )
            if not is_condition:
                continue
            for what, desc in [('diagnosis', 'diagnosed for the condition'),
                               ('medication', 'being on medication for the condition')]:
                col = f'nc_{name}_ever_diagnosed' if what == 'diagnosis' else f'nc_{name}_on_medication'
                logger.info(
                    key=f'{name}_{what}_prevalence',
                    description=f'current fraction of the adult population {desc}',
                    data={f'{name}_{what}_prevalence': len(df[df[col] & adults]) / n_with if n_with > 0
                          else float("nan")}
                )

        # If param do_condition_combos = True, produce counters for number of co-morbidities by age and the combinations
        # of different conditions in the population
        if m.do_condition_combos:
            df.loc[df.is_alive, 'nc_n_conditions'] = df[m.condition_list].loc[df.is_alive].sum(axis=1)
            n_comorbidities_all = pd.DataFrame(index=m.age_cats, columns=list(range(0, len(m.condition_list) + 1)))
            df = df[['age_range', 'nc_n_conditions']]

            for num in range(0, len(m.condition_list) + 1):
                col = df.loc[df['nc_n_conditions'] == num].groupby(['age_range']).apply(lambda x: pd.Series(
                    {'count': x['nc_n_conditions'].count()}))
                n_comorbidities_all.loc[:, num] = col['count']

            # Safely calculate proportions by handling division by zero
            prop_comorbidities_all = n_comorbidities_all.div(n_comorbidities_all.sum(axis=1).replace(0, np.nan),
                                                             axis=0).fillna(0)

            logger.info(key='mm_prevalence_by_age_all',
                        description='annual summary of multi-morbidities by age for all',
                        data=prop_comorbidities_all.to_dict())

            # output combinations of different conditions
            df = population.props
            n_combos = pd.DataFrame(index=df['age_range'].value_counts().sort_index().index)

            for cond_a, cond_b in combinations(m.condition_list, 2):
                df.loc[df.is_alive, 'nc_condition_combos'] = np.where(
                    df.loc[df.is_alive, cond_a] & df.loc[df.is_alive, cond_b], True, False)
                col = df.loc[df.is_alive].groupby(['age_range'])['nc_condition_combos'].count()
                n_combos.loc[:, f'{cond_a}_{cond_b}'] = col.values

            # output proportions of different combinations of conditions
            prop_combos = n_combos.div(df.groupby(['age_range'])['age_range'].count(), axis=0)
            prop_combos.index = prop_combos.index.astype(str)

            logger.info(key='prop_combos',
                        description='proportion of combinations of morbidities',
                        data=prop_combos.to_dict())

        # If param do_log_df = True, output entire dataframe for use in a logistic regression
        if m.do_log_df:
            df = population.props
            columns_of_interest = ['is_alive', 'sex', 'age_range', 'li_urban', 'li_wealth', 'li_bmi', 'li_low_ex',
                                   'li_high_salt', 'li_high_sugar', 'li_ex_alc', 'li_tob', 'nc_diabetes',
                                   'nc_hypertension']
            logger.info(key='df_snapshot', data=df[columns_of_interest],
                        message='dataframe of CMD variables for logistic regression')

        # Update the risk score for everyone
        m.update_risk_score()


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

def _schedule_start_weight_loss_and_medication(hsi, person_id, condition):
    """Schedule HSI_CardioMetabolicDisorders_StartWeightLossAndMedication for the person and condition."""
    hsi.sim.modules['HealthSystem'].schedule_hsi_event(
        hsi_event=HSI_CardioMetabolicDisorders_StartWeightLossAndMedication(
            module=hsi.module, person_id=person_id, condition=condition),
        priority=0,
        topen=hsi.sim.date,
        tclose=None
    )


def _test_for_condition(hsi, person_id, condition):
    """Run a test to diagnose whether the person has the condition. If they do, record the diagnosis and schedule
    the start of weight loss treatment and medication. Returns the result of the test."""
    df = hsi.sim.population.props
    dx_result = hsi.sim.modules['HealthSystem'].dx_manager.run_dx_test(
        dx_tests_to_run=f'assess_{condition}', hsi_event=hsi)
    df.at[person_id, f'nc_{condition}_date_last_test'] = hsi.sim.date
    if dx_result:
        # Record date of diagnosis:
        df.at[person_id, f'nc_{condition}_date_diagnosis'] = hsi.sim.date
        df.at[person_id, f'nc_{condition}_ever_diagnosed'] = True
        _schedule_start_weight_loss_and_medication(hsi, person_id, condition)
    return dx_result


def _schedule_weight_loss_event(module, person_id):
    """Schedule a post-weight loss event for individual to potentially lose weight in the next 6-12 months."""
    p, date = module.parameters, module.sim.date
    module.sim.schedule_event(CardioMetabolicDisordersWeightLossEvent(module, person_id),
                              random_date(date + pd.DateOffset(months=p['weight_loss_min_wait_months']),
                                          date + pd.DateOffset(months=p['weight_loss_max_wait_months']), module.rng))


def _medication_available(hsi, dose):
    """Check availability of medication for the condition of the HSI."""
    return hsi.get_consumables(
        item_codes={hsi.module.parameters[f'{hsi.condition}_hsi'].get('medication_item_code').astype(int): dose})


def _maybe_seek_further_appt(hsi):
    """If person 'decides to' seek another appointment, schedule a new HSI appointment for tomorrow.
    NB. With a probability of 1.0, this will keep occurring, and the person will never give up coming back to
    pick up medication."""
    m = hsi.sim.modules['CardioMetabolicDisorders']
    p = hsi.module.parameters
    if m.rng.random_sample() < m.parameters[f'{hsi.condition}_hsi'].get(
            'pr_seeking_further_appt_if_drug_not_available'):
        hsi.sim.modules['HealthSystem'].schedule_hsi_event(
            hsi_event=hsi,
            topen=hsi.sim.date + pd.DateOffset(days=p['retry_appointment_start_delay_days']),
            tclose=hsi.sim.date + pd.DateOffset(days=p['retry_appointment_deadline_days']),
            priority=1
        )


class HSI_CardioMetabolicDisorders_CommunityTestingForHypertension(HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_GenericFirstApptAtFacilityLevel1 following presentation for care with any symptoms.
    This event results in a blood pressure measurement being taken that may result in diagnosis and the scheduling of
    treatment for a condition.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

        self.TREATMENT_ID = "CardioMetabolicDisorders_Prevention_CommunityTestingForHypertension"
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'

    def apply(self, person_id, squeeze_factor):
        # Ignore this event if the person is no longer alive:
        if not get_person_properties(self.sim.population.props, person_id, ['is_alive']).is_alive:
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        # Run a test to diagnose whether the person has condition (and if so, start treatment):
        self.add_equipment({'Blood pressure machine'})
        _test_for_condition(self, person_id, 'hypertension')


class HSI_CardioMetabolicDisorders_Investigations(HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled following presentation for care and a determination having been made about which
    conditions should be investigated for this person (either due to presentation with symptoms or a routine check).
    NB. If a treatment is needed, this does lead to multiple HSI to be scheduled for the person (relevant to each
    condition).
    :param conditions_to_investigate: list of the condition to investigate.
    :param has_any_cmd_symptom: bool to indicate whether the person has any symptoms that prompted the investigation
    """

    def __init__(self, module, person_id, conditions_to_investigate: List, has_any_cmd_symptom: bool = False):
        super().__init__(module, person_id=person_id)

        self.TREATMENT_ID = "CardioMetabolicDisorders_Investigation"
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})
        self.ACCEPTED_FACILITY_LEVEL = '1b'
        self.conditions_to_investigate = conditions_to_investigate
        self.has_any_cmd_symptom = has_any_cmd_symptom

    def do_for_each_condition(self, _c) -> bool:
        """What to do for each condition that will be investigated. Returns `bool` signalling whether a follow-up HSI
        has been scheduled."""
        # Do nothing if the condition is already diagnosed
        if self.sim.population.props.at[self.target, f'nc_{_c}_ever_diagnosed']:
            return

        if _c == 'chronic_ischemic_heart_disease':
            self.add_equipment({'Electrocardiogram', 'Stethoscope'})

        # Run a test to diagnose whether the person has condition (and if so, start treatment):
        return _test_for_condition(self, self.target, f'{_c}')

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        p = self.module.parameters

        # Ignore this event if the person is no longer alive:
        if not df.at[person_id, 'is_alive']:
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()

        # Do test and trigger treatment (if necessary) for each condition:
        if set(self.conditions_to_investigate).intersection(
            ['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd']
        ):
            self.add_equipment({'Analyser, Haematology', 'Analyser, Combined Chemistry and Electrolytes'})

        hsi_scheduled = [self.do_for_each_condition(_c) for _c in self.conditions_to_investigate]

        # If no follow-up treatment scheduled but the person has at least 2 risk factors, start weight loss treatment
        if (
            (not any(hsi_scheduled))
            and (df.at[person_id, 'nc_risk_score'] >= p['min_risk_factors_for_scheduled_weight_loss'])
            and (not df.at[person_id, 'nc_ever_weight_loss_treatment'])
        ):
            df.at[person_id, 'nc_ever_weight_loss_treatment'] = True
            _schedule_weight_loss_event(self.module, person_id)

        # If the person did have any symptoms, and the main condition to investigate was not `hypertension`,
        # also run a test for hypertension (according to some probability),
        if (
            self.has_any_cmd_symptom
            and ('hypertension' not in self.conditions_to_investigate)
            and (self.module.rng.rand() < p['hypertension_hsi']['pr_assessed_other_symptoms'])
        ):
            # Run a test to diagnose whether the person has condition (and if so, start weight loss treatment (except
            # for CKD) and medication):
            self.add_equipment({'Blood pressure machine'})
            _test_for_condition(self, person_id, 'hypertension')


class HSI_CardioMetabolicDisorders_StartWeightLossAndMedication(HSI_Event, IndividualScopeEventMixin):
    """
    This is a Health System Interaction Event in which a person receives a recommendation of weight loss.
    This results in an individual having a probability of reducing their BMI by one category in the next 6-12 months.
    :param condition: the condition to start medication for
    """

    def __init__(self, module, person_id, condition):
        super().__init__(module, person_id=person_id)

        self.TREATMENT_ID = 'CardioMetabolicDisorders_Prevention_WeightLoss'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.condition = condition
        self.ACCEPTED_FACILITY_LEVEL = '3' if condition == 'chronic_kidney_disease' else '1b'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        person = df.loc[person_id]
        m = self.sim.modules['CardioMetabolicDisorders']
        p = self.module.parameters
        hs = self.sim.modules['HealthSystem']

        # Don't advise those with CKD to lose weight, but do so for all other conditions if BMI is higher than normal
        if self.condition != 'chronic_kidney_disease' and (
            df.at[person_id, 'li_bmi'] > p['bmi_threshold_weight_loss_advice']
        ):
            self.add_equipment({'Weighing scale'})
            df.at[person_id, 'nc_ever_weight_loss_treatment'] = True
            _schedule_weight_loss_event(m, person_id)

        # If person is already on medication, do not do anything
        if person[f'nc_{self.condition}_on_medication']:
            return hs.get_blank_appt_footprint()
        assert person[f'nc_{self.condition}_ever_diagnosed'], "The person is not diagnosed and so should not be " \
                                                              "receiving an HSI."

        if _medication_available(self, _MONTHLY_DOSE[self.condition]):
            # If medication is available, flag as being on medication
            df.at[person_id, f'nc_{self.condition}_on_medication'] = True
            # Determine if the medication will work to prevent death
            df.at[person_id, f'nc_{self.condition}_medication_prevents_death'] = \
                self.module.rng.rand() < p[f'{self.condition}_hsi'].pr_treatment_works
            # Schedule their next HSI for a refill of medication in one month
            refill_date = self.sim.date + DateOffset(months=p['medication_refill_interval_months'])
            hs.schedule_hsi_event(
                hsi_event=HSI_CardioMetabolicDisorders_Refill_Medication(person_id=person_id, module=self.module,
                                                                         condition=self.condition),
                priority=1,
                topen=refill_date,
                tclose=refill_date + DateOffset(days=p['medication_refill_deadline_window_days'])
            )
            # Schedule dialysis refill for those with chronic_kidney_disease and start
            # scheduling immediately, if possible
            if self.condition == "chronic_kidney_disease" and (
                self.module.rng.random_sample() < p["prob_ckd_patient_gets_dialysis"]
            ):
                hs.schedule_hsi_event(
                    hsi_event=HSI_CardioMetabolicDisorders_Dialysis_Refill(module=self.module, person_id=person_id),
                    priority=1,
                    topen=self.sim.date,
                    tclose=self.sim.date + pd.DateOffset(days=1)
                )
        else:
            _maybe_seek_further_appt(self)


class HSI_CardioMetabolicDisorders_Refill_Medication(HSI_Event, IndividualScopeEventMixin):
    """
    This is a Health System Interaction Event in which a person seeks a refill prescription of medication.
    The next refill of medication is also scheduled.
    If the person is flagged as not being on medication, then the event does nothing and returns a blank footprint.
    If it does not run, then person ceases to be on medication and no further refill HSI are scheduled.
    :param condition: the condition to refill medication for
    """

    def __init__(self, module, person_id, condition):
        super().__init__(module, person_id=person_id)

        self.TREATMENT_ID = 'CardioMetabolicDisorders_Treatment'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.condition = condition
        self.ACCEPTED_FACILITY_LEVEL = '3' if condition == 'chronic_kidney_disease' else '1b'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        person = df.loc[person_id]

        assert person[f'nc_{self.condition}_ever_diagnosed'], "The person is not diagnosed and so should not be " \
                                                              "receiving an HSI."

        # Check that the person still has the condition
        if not person[f'nc_{self.condition}']:
            # This person no longer has the condition so will not have this HSI and will drop off of medication
            # Return the blank_appt_footprint() so that this HSI does not occupy any time resources
            df.at[person_id, f'nc_{self.condition}_on_medication'] = False
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()
        # Check that the person is on medication
        if not person[f'nc_{self.condition}_on_medication']:
            # This person is not on medication so will not have this HSI
            # Return the blank_appt_footprint() so that this HSI does not occupy any time resources
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()

        # Check availability of medication for condition (for CKD, 2 dialysis sessions per week, i.e. 8 in a month)
        if _medication_available(self, 8 if self.condition == 'chronic_kidney_disease'
                                 else _MONTHLY_DOSE[self.condition]):
            # Schedule their next HSI for a refill of medication, one month from now
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=self,
                priority=1,
                topen=self.sim.date + DateOffset(months=1),
                tclose=self.sim.date + DateOffset(months=1) + DateOffset(days=7)
            )
        else:
            # If medication was not available, the person ceases to be taking medication
            df.at[person_id, f'nc_{self.condition}_on_medication'] = False
            _maybe_seek_further_appt(self)

    def did_not_run(self):
        # If this HSI event did not run, then the persons ceases to be taking medication
        self.sim.population.props.at[self.target, f'nc_{self.condition}_on_medication'] = False


class HSI_CardioMetabolicDisorders_Dialysis_Refill(HSI_Event, IndividualScopeEventMixin):
    """This is a Health System Interaction Event in which a person receives a dialysis session 2 times a week
    adding up to 8 times a month."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

        self.TREATMENT_ID = 'CardioMetabolicDisorders_Treatment_Haemodialysis'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.ACCEPTED_FACILITY_LEVEL = '3'

    def _schedule_next_session(self):
        """Schedule this HSI to happen again in 3 days time."""
        next_session_date = self.sim.date + pd.DateOffset(days=3)
        self.sim.modules['HealthSystem'].schedule_hsi_event(
            self, topen=next_session_date, tclose=next_session_date + pd.DateOffset(days=1), priority=1)

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        if not df.at[person_id, 'is_alive'] or not df.at[person_id, 'nc_chronic_kidney_disease']:
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()

        # Increment total number of dialysis sessions the person has ever had in their lifetime
        df.at[person_id, 'nc_ckd_total_dialysis_sessions'] += 1

        self.add_equipment({'Chair', 'Dialysis Machine', 'Dialyser (Artificial Kidney)',
                            'Bloodlines', 'Dialysate solution', 'Dialysis water treatment system'})
        self._schedule_next_session()

    def never_ran(self) -> None:
        """What to do if the event is never run by the HealthSystem: reschedule"""
        self._schedule_next_session()


class HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment(HSI_Event, IndividualScopeEventMixin):
    """
    This is a Health System Interaction Event.
    It is the event when a person is investigated for certain condition following and emergency presentation. Treatment
    may be scheduled from this event, and this may take the form of multiple streams of HSI event if more than one
    condition is to be treated.
    :param events_to_investigate: list of the events for which emergency care is sought
    """

    def __init__(self, module, person_id, events_to_investigate: List):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CardioMetabolicDisorders)

        self.TREATMENT_ID = 'CardioMetabolicDisorders_Treatment'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'AccidentsandEmerg': 1})
        self.ACCEPTED_FACILITY_LEVEL = '2'
        self.events_to_investigate = events_to_investigate

    def do_for_each_event_to_be_investigated(self, _ev):
        """Do what is required to be done for each event that is being investigated."""
        person_id = self.target
        df = self.sim.population.props
        p = self.module.parameters

        # Run a test to diagnose whether the person has condition:
        if _ev == 'ever_stroke':
            self.add_equipment({'Computed Tomography (CT machine)', 'CT scanner accessories', 'Analyser, Blood Gas',
                                'Knee continuous passive motion machine', 'Knee continuous range of motion machine',
                                'Dual ergometer', 'Patellar reflex hammer',
                                *self.healthcare_system.equipment.from_pkg_names('Emergency')})
        if _ev == 'ever_heart_attack':
            self.add_equipment({'Electrocardiogram', 'Analyser, Blood Gas',
                                *self.healthcare_system.equipment.from_pkg_names('Emergency')})

        if not self.sim.modules['HealthSystem'].dx_manager.run_dx_test(dx_tests_to_run=f'assess_{_ev}',
                                                                       hsi_event=self):
            return
        # Record date of diagnosis
        df.at[person_id, f'nc_{_ev}_date_diagnosis'] = self.sim.date
        df.at[person_id, f'nc_{_ev}_ever_diagnosed'] = True
        if not p['prob_care_provided_given_seek_emergency_care'] > self.module.rng.random_sample():
            return

        # If care is provided....
        if self.get_consumables(
            item_codes={p[f'{_ev}_hsi'].get('emergency_medication_item_code').astype(int):
                        20 if _ev == 'ever_stroke' else 40}
        ):
            logger.debug(key='debug', data='Treatment will be provided.')
            df.at[person_id, f'nc_{_ev}_on_medication'] = True
            df.at[person_id, f'nc_{_ev}_medication_prevents_death'] = \
                self.module.rng.rand() < p[f'{_ev}_hsi'].pr_treatment_works
            if df.at[person_id, f'nc_{_ev}_medication_prevents_death']:
                # Cancel the scheduled death data
                df.at[person_id, f'nc_{_ev}_scheduled_date_death'] = pd.NaT
                # Remove all symptoms of event instantly
                self.sim.modules['SymptomManager'].change_symptom(
                    person_id=person_id,
                    symptom_string=f'{_ev}_damage',
                    add_or_remove='-',
                    disease_module=self.module)
                # Start the person on regular medication
                _schedule_start_weight_loss_and_medication(self, person_id, _ev)
        else:
            # Consumables not available
            logger.debug(key='debug', data='Treatment will not be provided due to no available consumables')

    def apply(self, person_id, squeeze_factor):
        for msg in [f'We are now ready to treat this person {person_id}.', f'The squeeze-factor is {squeeze_factor}.']:
            logger.debug(key='debug',
                         data=f'This is HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment: {msg}')
        self.add_equipment(self.healthcare_system.equipment.from_pkg_names('ICU'))

        for _ev in self.events_to_investigate:
            self.do_for_each_event_to_be_investigated(_ev)

        # Also run a test for hypertension according to some probability, since both events are related to
        # hypertension (and if so, start weight loss treatment medication for hypertension):
        if self.module.rng.rand() < self.module.parameters['hypertension_hsi']['pr_assessed_other_symptoms']:
            _test_for_condition(self, person_id, 'hypertension')

    def did_not_run(self):
        logger.debug(key='debug', data='HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment: did not run')
