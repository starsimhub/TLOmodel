"""Childhood wasting module"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from tlo import Date, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata
from tlo.methods.causes import Cause
from tlo.methods.healthsystem import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import read_csv_files

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# conditions on 'age_exact_years' for the age groups <0.5, 0.5-1, 1-2, 2-3, 3-4, 4-5 years used in the linear models
_AGE_CONDITIONS = ['<0.5'] + [f'.between({lo},{hi}, inclusive="left")' for lo, hi in
                              [(0.5, 1), (1, 2), (2, 3), (3, 4), (4, 5)]]
# age groups (in months) used for logging the prevalence
_AGE_GROUPS_MO = [(0, 5), (6, 11), (12, 23), (24, 35), (36, 47), (48, 59)]
# age groups (in whole years) used for the trackers
_AGE_GRP_KEYS = ['0y', '1y', '2y', '3y', '4y', '5+y']
# wasting severities (moderate, severe) and corresponding WHZ categories
_WASTED = (('mod', '-3<=WHZ<-2'), ('sev', 'WHZ<-3'))
# default values of properties for those alive at initiation and newborns
_DEFAULT_PROPERTIES = {'un_ever_wasted': False, 'un_WHZ_category': 'WHZ>=-2', 'un_clinical_acute_malnutrition': 'well',
                       'un_am_nutritional_oedema': False, 'un_am_MUAC_category': '>=125mm',
                       'un_am_treatment_type': 'not_applicable'}


def _set_props(df, person_id, **props):
    """Sets the given property values (in the given order) for the person."""
    for col, val in props.items():
        df.at[person_id, col] = val


def _age_predictor(values, exhaustive):
    """Predictor on 'age_exact_years' with the values for the age groups of `_AGE_CONDITIONS` (and 0 for 5+ years if
    `exhaustive`)."""
    predictor = Predictor('age_exact_years', conditions_are_mutually_exclusive=True,
                          conditions_are_exhaustive=exhaustive)
    for condition, value in zip(_AGE_CONDITIONS, values):
        predictor.when(condition, value)
    return predictor.when('>=5', 0) if exhaustive else predictor


# ---------------------------------------------------------------------------
#   MODULE DEFINITIONS
# ---------------------------------------------------------------------------
class Wasting(Module, GenericFirstAppointmentsMixin):
    """
    This module simulates natural history, detection, and treatment of acute malnutrition in children under 5 years old.
    """

    INIT_DEPENDENCIES = {'Demography', 'SymptomManager', 'NewbornOutcomes', 'HealthBurden'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'Severe Acute Malnutrition': Cause(gbd_causes='Protein-energy malnutrition', label='Childhood Undernutrition')
    }

    # Declare Causes of Death and Disability
    CAUSES_OF_DISABILITY = {
        'Severe Acute Malnutrition': Cause(gbd_causes='Protein-energy malnutrition', label='Childhood Undernutrition')
    }

    PARAMETERS = {
        # initial prevalence of wasting by age group
        'prev_init_any_by_agegp': Parameter(
            Types.LIST, 'initial any wasting (WHZ < -2) prevalence in 2010 by age groups'),
        'prev_init_sev_by_agegp': Parameter(
            Types.LIST, 'initial severe wasting (WHZ < -3) prevalence in 2010 by age groups'),
        'max_age_child_wasting': Parameter(Types.INT, 'Max age child treated for wasting'),
        # incidence
        'wasting_incidence_polling_freq_months': Parameter(Types.INT, 'Wasting incidence polling frequency in months'),
        'min_days_to_relapse':  Parameter(
            Types.REAL, 'minimum days to relapse: the incidence of another wasting episode in the previous '
                        'month cannot occur if recovery happened fewer than this number of days before the start of '
                        'that month'),
        'base_overall_inc_rate_wasting': Parameter(
            Types.REAL, 'base overall monthly moderate wasting incidence rate '
                        '(probability per child aged <0.5 years per month)'),
        'rr_inc_rate_wasting_by_agegp': Parameter(
            Types.LIST, 'relative risk of monthly moderate wasting incidence rate by age group '
                        '(reference age group: <0.5 years)'),
        'rr_wasting_AGA_and_preterm': Parameter(
            Types.REAL, 'relative risk of moderate wasting incidence if born adequate for gestational age and preterm'),
        'rr_wasting_SGA_and_term': Parameter(
            Types.REAL, 'relative risk of moderate wasting incidence if born small for gestational age and term'),
        'rr_wasting_SGA_and_preterm': Parameter(
            Types.REAL, 'relative risk of moderate wasting incidence if born small for gestational age and preterm'),
        'rr_wasting_wealth_level': Parameter(
            Types.REAL, 'relative risk of moderate wasting incidence per 1 unit decrease in wealth level'),
        # progression
        'min_days_duration_of_wasting': Parameter(
            Types.REAL, 'minimum limit for moderate and severe wasting duration episode (days)'),
        'duration_of_untreated_mod_wasting': Parameter(Types.REAL, 'duration of untreated moderate wasting (days)'),
        'duration_of_untreated_sev_wasting': Parameter(Types.REAL, 'duration of untreated severe wasting (days)'),
        'progression_severe_wasting_monthly_by_agegp': Parameter(
            Types.LIST, 'monthly progression rate to severe wasting by age group'),
        'prob_complications_in_SAM': Parameter(Types.REAL, 'probability of medical complications in a SAM episode'),
        'duration_sam_to_death': Parameter(
            Types.REAL, 'duration of SAM till death if supposed to die due to untreated SAM (days)'),
        'base_death_rate_untreated_SAM': Parameter(
            Types.REAL, 'base death rate due to untreated SAM (reference age group <0.5 months old)'),
        'rr_death_rate_by_agegp': Parameter(
            Types.LIST, 'list with relative risks of death due to untreated SAM by age group, reference '
                        'group <0.5 months old'),
        # MUAC distributions
        'proportion_WHZ<-3_with_MUAC<115mm': Parameter(
            Types.REAL, 'proportion of individuals with severe wasting who have MUAC < 115 mm'),
        'proportion_-3<=WHZ<-2_with_MUAC<115mm': Parameter(
            Types.REAL, 'proportion of individuals with moderate wasting who have MUAC < 115 mm'),
        'proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm': Parameter(
            Types.REAL, 'proportion of individuals with moderate wasting who have 115 mm ≤ MUAC < 125 mm'),
        'proportion_mam_with_MUAC_[115-125)mm_and_normal_whz': Parameter(
            Types.REAL, 'proportion of individuals with MAM who have 115 mm ≤ MUAC < 125 mm and normal/mild WHZ'),
        'proportion_mam_with_MUAC_[115-125)mm_and_-3<=WHZ<-2': Parameter(
            Types.REAL, 'proportion of individuals with MAM who have both 115 mm ≤ MUAC < 125 mm and moderate'
                        ' wasting'),
        'proportion_mam_with_-3<=WHZ<-2_and_normal_MUAC': Parameter(
            Types.REAL, 'proportion of individuals with MAM who have moderate wasting and normal MUAC'),
        'MUAC_distribution_WHZ<-3': Parameter(
            Types.LIST, 'mean and standard deviation of a normal distribution of MUAC measurements for WHZ < -3'),
        'MUAC_distribution_-3<=WHZ<-2': Parameter(
            Types.LIST, 'mean and standard deviation of a normal distribution of MUAC measurements for -3 <= WHZ < -2'),
        'MUAC_distribution_WHZ>=-2': Parameter(
            Types.LIST, 'mean and standard deviation of a normal distribution of MUAC measurements for WHZ >= -2'),
        # nutritional oedema
        'prevalence_nutritional_oedema': Parameter(Types.REAL, 'prevalence of nutritional oedema'),
        'proportion_WHZ<-2_with_oedema': Parameter(
            Types.REAL, 'proportion of individuals with wasting (moderate or severe) who have oedema'),
        'proportion_oedema_with_WHZ<-2': Parameter(
            Types.REAL, 'proportion of individuals with oedema who are wasted (moderately or severely)'),
        'proportion_normal_whz': Parameter(
            Types.REAL, 'proportion of children under 5 with no wasting (WHZ >= -2)'),
        # detection
        'odds_ratio_health_seeking_wasting_children': Parameter(
            Types.REAL, 'Odds seeking care for wasting in children'),
        'growth_monitoring_first': Parameter(
            Types.INT, 'recommended age (in days) for first growth monitoring visit'),
        'growth_monitoring_frequency_days_agecat': Parameter(
            Types.LIST, 'growth monitoring frequency (days) for age categories '),
        'growth_monitoring_attendance_prob_agecat': Parameter(
            Types.LIST, 'probability to attend the growth monitoring for age categories'),
        # recovery due to treatment
        'recovery_rate_with_soy_RUSF': Parameter(
            Types.REAL, 'probability of recovery from MAM following treatment with soy RUSF'),
        'recovery_rate_with_CSB++': Parameter(
            Types.REAL, 'probability of recovery from MAM following treatment with CSB++'),
        'recovery_rate_with_standard_RUTF': Parameter(
            Types.REAL, 'probability of recovery from uncomplicated SAM following treatment with standard'
                        'RUTF'),
        'recovery_rate_with_inpatient_care': Parameter(
            Types.REAL, 'probability of recovery from complicated SAM following treatment via inpatient care'),
        'tx_length_weeks_SuppFeedingMAM': Parameter(
            Types.REAL, 'number of weeks the patient receives treatment in the Supplementary Feeding '
                        'Programme (SFP) for MAM, including the final supply provided at discharge'),
        'tx_length_weeks_OutpatientSAM': Parameter(
            Types.REAL, 'number of weeks the patient receives treatment in the Outpatient Therapeutic '
                        'Programme (OTP) for uncomplicated SAM, including the final supply provided at discharge'),
        'tx_length_weeks_InpatientSAM': Parameter(
            Types.REAL, 'number of weeks the patient receives treatment in the Inpatient Therapeutic Care '
                        '(ITC) for complicated SAM---modelled to include the Rehabilitation Phase, ie to cover OTP as '
                        'well'),
        # treatment impacts
        'prob_death_after_SAMcare': Parameter(
            Types.REAL, 'probability of dying from SAM after receiving care if not fully recovered'),
    }

    PROPERTIES = {
        # Properties related to wasting
        'un_ever_wasted': Property(Types.BOOL, 'ever had an episode of wasting (WHZ < -2)'),
        'un_WHZ_category': Property(Types.CATEGORICAL, 'weight-for-height Z-score category',
                                    categories=['WHZ<-3', '-3<=WHZ<-2', 'WHZ>=-2']),
        'un_last_wasting_date_of_onset': Property(Types.DATE, 'date of onset of last episode of wasting'),

        # Properties related to clinical acute malnutrition
        # clinical acute malnutrition states based on WHZ and/or MUAC and/or nutritional oedema:
        # - severe acute malnutrition (SAM): severe wasting (WHZ < -3) and/or MUAC < 115 mm and/or nutritional oedema
        # - moderate acute malnutrition (MAM): moderate wasting (-3 <= WHZ < -2) and/or 115 mm <= MUAC < 125 mm
        # - well-nourished (well): no wasting (WHZ >= -2) and MUAC >= 125 mm
        'un_clinical_acute_malnutrition': Property(
            Types.CATEGORICAL, 'clinical acute malnutrition state based on WHZ and/or MUAC and/or nutritional oedema',
            categories=['SAM', 'MAM', 'well']),
        'un_am_nutritional_oedema': Property(Types.BOOL, 'nutritional oedema present in acute malnutrition episode'),
        'un_am_MUAC_category': Property(Types.CATEGORICAL, 'MUAC measurement categories, based on WHO cut-offs',
                                        categories=['<115mm', '[115-125)mm', '>=125mm']),
        'un_sam_with_complications': Property(Types.BOOL, 'medical complications in SAM episode'),
        'un_sam_death_date': Property(Types.DATE, 'if alive, scheduled death date from SAM if not recovers '
                                                  'with treatment; if not alive, date of death due to SAM'),
        'un_am_recovery_date': Property(Types.DATE, 'recovery date from last acute malnutrition episode'),
        # Properties related to treatment
        'un_am_tx_start_date': Property(Types.DATE, 'treatment start date, if currently on treatment'),
        'un_am_treatment_type': Property(Types.CATEGORICAL, 'treatment type for acute malnutrition the person'
                                         ' is currently on; set to not_applicable if well hence no treatment required',
                                         categories=['standard_RUTF', 'soy_RUSF', 'CSB++', 'inpatient_care'] + [
                                             'none', 'not_applicable']),
        'un_am_discharge_date': Property(Types.DATE, 'planned discharge date from current treatment '
                                                     'when recovery will happen if not yet recovered'),
        # Dates on which the events should occur
        'un_recov_to_mam_date': Property(Types.DATE, 'date on which recovery from severe to moderate acute '
                                                     'malnutrition (SAM to MAM) should occur'),
        'un_full_recov_date': Property(Types.DATE, 'date on which the full recovery for the person should occur'),
        'un_progression_date': Property(Types.DATE, 'date on which the progression from moderate to severe '
                                                    'wasting for the person should occur'),
        # Properties to avoid double acute malnutrition assessment
        'un_last_nonemergency_appt_date': Property(Types.DATE, 'last date of generic non-emergency first appointment'),
        'un_last_growth_monitoring_appt_date': Property(Types.DATE, 'last date of growth-monitoring appointment'),
    }

    def __init__(self, name=None):
        super().__init__(name=name)
        self.daly_wts = dict()  # dict to hold the DALY weights
        self.wasting_models = None
        # wasting states
        self.wasting_states = self.PROPERTIES["un_WHZ_category"].categories
        # wasting symptom
        self.wasting_symptom = 'weight_loss'

        # dict to hold counters for the number of episodes by wasting-type and age-group
        self.wasting_incident_case_tracker_blank = {
            _agrp: {state: list() for state in self.wasting_states} for _agrp in _AGE_GRP_KEYS}
        self.wasting_incident_case_tracker = copy.deepcopy(self.wasting_incident_case_tracker_blank)

        # dict to hold the lengths of wasting episodes by recovery option and age-group
        self.recovery_options = ['mod_MAM_nat_full_recov',
                                 'mod_SAM_nat_recov_to_MAM',
                                 'sev_SAM_nat_recov_to_MAM',
                                 'mod_MAM_tx_full_recov',
                                 'mod_SAM_tx_full_recov', 'mod_SAM_tx_recov_to_MAM',
                                 'sev_SAM_tx_full_recov', 'sev_SAM_tx_recov_to_MAM',
                                 'mod_not_yet_recovered',
                                 'sev_not_yet_recovered']
        self.wasting_length_tracker_blank = {
            _agrp: {opt: list() for opt in self.recovery_options} for _agrp in _AGE_GRP_KEYS}
        self.wasting_length_tracker = copy.deepcopy(self.wasting_length_tracker_blank)

        # define age groups
        self.age_grps = {0: '0y', 1: '1y', 2: '2y', 3: '3y', 4: '4y'}
        self.age_gps_range_mo = [f'{low_bound_mos}_{high_bound_mos}mo' for low_bound_mos, high_bound_mos in
                                 _AGE_GROUPS_MO]  # in months

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """
        * 1) Reads the ResourceFile
        * 2) Declares the DALY weights
        * 3) Registers the Symptom
        """
        # 1) Read parameters from the resource file
        self.load_parameters_from_dataframe(
            read_csv_files(resourcefilepath / 'ResourceFile_Wasting', files='parameter_values')
        )

        # 2) Get the DALY weights
        get_daly_weight = self.sim.modules['HealthBurden'].get_daly_weight
        for daly_wt_name, sequlae_code in [('mod_wasting_with_oedema', 461), ('sev_wasting_w/o_oedema', 462),
                                           ('sev_wasting_with_oedema', 463)]:
            self.daly_wts[daly_wt_name] = get_daly_weight(sequlae_code=sequlae_code)

        # 3) Register wasting symptom (weight loss) in Symptoms Manager with high odds of seeking care
        self.sim.modules["SymptomManager"].register_symptom(
            Symptom(
                name=self.wasting_symptom,
                odds_ratio_health_seeking_in_children=self.parameters['odds_ratio_health_seeking_wasting_children'],
            )
        )

    def initialise_population(self, population):
        """
        Sets the property values for the initial population. This method is called by the simulation when creating
        the initial population, and is responsible for assigning initial values, for every individual,
        of those properties 'owned' by this module, i.e. those declared in the PROPERTIES dictionary above.

        :param population:
        """
        df = population.props
        p = self.parameters
        rng = self.rng

        # As monthly incidence was calibrated, but progression from moderate to severe wasting occurs in simulations in
        # duration_of_untreated_mod_wasting days, we need to:
        # adjust monthly severe wasting incidence to the duration of untreated moderate wasting
        nmb_of_days_in_avg_month = 30.4375
        p['progression_severe_wasting_by_agegp'] = [
            s / nmb_of_days_in_avg_month * p['duration_of_untreated_mod_wasting']
            for s in p['progression_severe_wasting_monthly_by_agegp']
        ]
        logger.debug(
            key="progression_severe_wasting_by_agegp",
            data="A progression_severe_wasting_monthly_by_agegp adjusted to the duration of untreated moderate wasting:"
                 f" {p['progression_severe_wasting_by_agegp']}"
        )

        # Set initial properties (the date properties remain NaT)
        for col, val in _DEFAULT_PROPERTIES.items():
            df.loc[df.is_alive, col] = val

        # initialise wasting linear models.
        self.wasting_models = WastingModels(self)

        # Assign wasting categories in children under 5 at initiation
        under5s = df.loc[df.is_alive & (df.age_exact_years < 5)]
        # apply prevalence of wasting
        init_wasting_bool = self.wasting_models.init_wasting_prevalence_lm.predict(
            under5s, rng=rng, squeeze_single_row_output=False
        )
        wasted = under5s.loc[init_wasting_bool]
        # categorise into moderate (-3 <= WHZ < -2) or severe (WHZ < -3) wasting
        init_sev_wasting_bool = self.wasting_models.init_severe_wasting_among_wasted_lm.predict(
            wasted, rng=rng, squeeze_single_row_output=False
        )
        df.loc[init_sev_wasting_bool.index, 'un_WHZ_category'] = np.where(
            init_sev_wasting_bool, 'WHZ<-3', '-3<=WHZ<-2'
        )
        wasted_index = wasted.index
        wasted_severity = df.loc[wasted_index, 'un_WHZ_category']
        assert wasted_severity.isin(['WHZ<-3', '-3<=WHZ<-2']).all(), \
            f"Not all wasted individuals have 'un_WHZ_category' set as 'WHZ<-3' or '-3<=WHZ<-2'. " \
            f"Invalid indices: {wasted_severity[~wasted_severity.isin(['WHZ<-3', '-3<=WHZ<-2'])].index.tolist()}"

        # set date of wasting onset: a random day within the duration of untreated moderate wasting for moderate
        # wasting; a random day after the moderate wasting period, within the duration of untreated severe wasting,
        # for severe wasting
        mod_length = self.length_of_untreated_wasting('-3<=WHZ<-2')
        sev_length = self.length_of_untreated_wasting('WHZ<-3')

        def get_onset_day(whz_category: str):
            min_days_onset, max_days_onset = \
                (0, mod_length) if whz_category == '-3<=WHZ<-2' else (mod_length, mod_length + sev_length)
            return self.sim.date - DateOffset(days=rng.randint(min_days_onset, max_days_onset - 1))

        df.loc[wasted_index, 'un_last_wasting_date_of_onset'] = [get_onset_day(whz) for whz in wasted_severity]
        df.loc[wasted_index, 'un_ever_wasted'] = True

        # ----------------------------------------------------------------------------------------------------- #
        # # # #    Give MUAC category, presence of oedema, and determine acute malnutrition state         # # # #
        # # # #    and, in SAM cases, determine presence of complications and eventually schedule death   # # # #
        self.clinical_signs_acute_malnutrition(under5s.index)

    def initialise_simulation(self, sim):
        """
        Prepares for simulation. Schedules:
        * the first annual logging event,
        * the first monthly incidence polling event,
        * the first growth monitoring for all children under 5.

        :param sim:
        """
        sim.schedule_event(Wasting_LoggingEvent(self), sim.date)
        sim.schedule_event(Wasting_IncidencePoll(self), sim.date +
                           DateOffset(months=self.parameters['wasting_incidence_polling_freq_months']))
        # Schedule growth monitoring for all children under 5
        self.schedule_growth_monitoring_on_initiation()

        # Retrieve the consumables codes and amounts of the consumables used
        self.cons_codes = self.get_consumables_for_each_treatment()

    def on_birth(self, mother_id, child_id):
        """
        Initialises properties for a newborn individual.

        :param mother_id: the mother's id of this child
        :param child_id: the id of the newborn child
        """
        _set_props(self.sim.population.props, child_id, **_DEFAULT_PROPERTIES)

        # initiate growth monitoring
        self.sim.modules['HealthSystem'].schedule_hsi_event(
            hsi_event=HSI_Wasting_GrowthMonitoring(module=self, person_id=child_id),
            priority=2, topen=self.sim.date + pd.DateOffset(days=self.parameters['growth_monitoring_first'])
        )

    def value_by_age_category(self, param_name, age):
        """Returns the element of the list parameter `param_name` that applies for `age` (categories: under 1 year,
        1 to 2 years, and 2 years and older)."""
        return self.parameters[param_name][0 if age < 1 else (1 if age < 2 else 2)]

    def schedule_growth_monitoring_on_initiation(self):
        """
        Schedules HSI_Wasting_GrowthMonitoring for all under-5 children at simulation initiation for a random day within
        the age-dependent frequency.
        """
        df = self.sim.population.props
        p = self.parameters

        # schedule monitoring within age-dependent frequency
        for person_id in df.index[df.is_alive & (df.age_exact_years < 5)]:
            age = df.at[person_id, "age_exact_years"]
            next_event_days = self.rng.randint(
                0, max(0, (self.value_by_age_category("growth_monitoring_frequency_days_agecat", age) - 2))
            )
            if (age + (next_event_days / 365.25)) < p['max_age_child_wasting']:
                self.sim.modules["HealthSystem"].schedule_hsi_event(
                    hsi_event=HSI_Wasting_GrowthMonitoring(module=self, person_id=person_id),
                    priority=2,
                    topen=self.sim.date + pd.DateOffset(days=next_event_days),
                )

    def muac_cutoff_by_WHZ(self, idx, whz) -> None:
        """
        Determines the MUAC (Mid-Upper Arm Circumference) category for each individual specified in `idx`, based on a
        shared WHZ (Weight-for-Height Z-score) category `whz`.
        The MUAC categories are: '<115mm', '[115–125)mm', and '>=125mm'.

        Assigns the MUAC categories determined to the 'un_am_MUAC_category' property for each corresponding individual
        in the population DataFrame.

        :param idx: Indices of individuals in the population DataFrame to assess for MUAC category.
        :param whz: WHZ category shared by the individuals ('WHZ<-3', '-3<=WHZ<-2', 'WHZ>=-2').
        """
        p = self.parameters

        if whz == 'WHZ<-3':
            # for severe wasting assumed no MUAC >= 125mm
            probs = [p['proportion_WHZ<-3_with_MUAC<115mm'], 1 - p['proportion_WHZ<-3_with_MUAC<115mm']]
        elif whz == '-3<=WHZ<-2':
            probs = [p['proportion_-3<=WHZ<-2_with_MUAC<115mm'], p['proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm'],
                     1 - p['proportion_-3<=WHZ<-2_with_MUAC<115mm'] - p['proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm']]
        elif whz == 'WHZ>=-2':
            muac_distribution_in_well_group = norm(loc=p['MUAC_distribution_WHZ>=-2'][0],
                                                   scale=p['MUAC_distribution_WHZ>=-2'][1])
            # get probabilities of MUAC
            prob_over_115mm = muac_distribution_in_well_group.sf(11.5)
            prob_over_125mm = muac_distribution_in_well_group.sf(12.5)
            probs = [1 - prob_over_115mm, prob_over_115mm - prob_over_125mm, prob_over_125mm]
        else:
            return
        categories = ['<115mm', '[115-125)mm', '>=125mm'][:len(probs)]

        if len(idx) == 0:
            # (a random draw is used even if no one is assessed, as by `DataFrame.apply` used previously)
            try:
                self.rng.choice(categories, p=probs)
            except Exception:
                pass
            return
        self.sim.population.props.loc[idx, 'un_am_MUAC_category'] = \
            [self.rng.choice(categories, p=probs) for _ in idx]

    def nutritional_oedema_present(self, idx):
        """
        Determines the presence of nutritional oedema for each individual specified in `idx`, based on their respective
        WHZ (Weight-for-Height Z-score) category.

        Assigns the result (True/False) to the `un_am_nutritional_oedema` property for each corresponding individual in
        the population DataFrame.

        :param idx: Indices of individuals in the population DataFrame to assess for nutritional oedema presence.
        """
        if len(idx) == 0:
            return
        df = self.sim.population.props
        p = self.parameters
        rng = self.rng

        # Knowing the prevalence of nutritional oedema in under 5 population,
        # apply the probability of oedema in WHZ < -2
        children_with_wasting = idx.intersection(df.index[df.un_WHZ_category != 'WHZ>=-2'])
        children_without_wasting = idx.intersection(df.index[df.un_WHZ_category == 'WHZ>=-2'])

        # oedema among wasted children
        df.loc[children_with_wasting, 'un_am_nutritional_oedema'] = \
            rng.random_sample(size=len(children_with_wasting)) < p['proportion_WHZ<-2_with_oedema']

        # oedema among non-wasted children
        if len(children_without_wasting) == 0:
            return
        # proportion_normalWHZ_with_oedema: P(oedema|WHZ>=-2) =
        # P(oedema & WHZ>=-2) / P(WHZ>=-2) = P(oedema) * [1 - P(WHZ<-2|oedema)] / P(WHZ>=-2)
        proportion_normal_whz_with_oedema = \
            p['prevalence_nutritional_oedema'] * (1 - p['proportion_oedema_with_WHZ<-2']) / p['proportion_normal_whz']
        df.loc[children_without_wasting, 'un_am_nutritional_oedema'] = \
            rng.random_sample(size=len(children_without_wasting)) < proportion_normal_whz_with_oedema

    def clinical_acute_malnutrition_state(self, person_id, pop_dataframe):
        """
        Determines
        * the clinical acute malnutrition status ('well', 'MAM', 'SAM') for the individual specified by
        `person_id`, based on their anthropometric indices (WHZ and MUAC category) and presence of nutritional oedema.
        * whether the individual has medical complications requiring inpatient care, applicable to SAM cases only.

        Assigns for the corresponding individual in the population DataFrame:
        -------
        * 'un_clinical_acute_malnutrition': the determined clinical acute malnutrition status ('well', 'MAM', 'SAM')
        * 'un_sam_with_complications': the determined value of presence of medical complications (True/False)

        For well cases
        * 'un_am_treatment_type': remains 'not_applicable'

        For non-well cases, i.e. those who developed 'MAM' or 'SAM'
        * 'un_am_treatment_type': 'none', i.e. they start with no treatment
        * 'un_am_recovery_date' property is reset to NaT

        For the SAM cases
        * wasting symptom is applied
        * it is determined whether SAM leads to death, and if it does, the Death event is scheduled and the date of
        death is assigned to the 'un_sam_death_date' property

        For non-SAM cases
        * the wasting symptom is cleared

        :param person_id: individual's id
        :param pop_dataframe: population DataFrame
        """
        df = pop_dataframe
        rng = self.rng

        whz = df.at[person_id, 'un_WHZ_category']
        muac = df.at[person_id, 'un_am_MUAC_category']
        oedema_presence = df.at[person_id, 'un_am_nutritional_oedema']

        if (whz == 'WHZ>=-2') and (muac == '>=125mm') and (not oedema_presence):
            df.at[person_id, 'un_clinical_acute_malnutrition'] = 'well'
        else:
            # start without treatment, reset recovery date
            _set_props(df, person_id, un_am_treatment_type='none', un_am_recovery_date=pd.NaT)

            # severe acute malnutrition (SAM): MUAC < 115 mm and/or WHZ < -3 and/or nutritional oedema
            if (muac == '<115mm') or (whz == 'WHZ<-3') or oedema_presence:
                df.at[person_id, 'un_clinical_acute_malnutrition'] = 'SAM'
                # apply symptoms to the SAM case
                self.wasting_clinical_symptoms(person_id=person_id)
            # otherwise moderate acute malnutrition (MAM)
            else:
                df.at[person_id, 'un_clinical_acute_malnutrition'] = 'MAM'

        if df.at[person_id, 'un_clinical_acute_malnutrition'] == 'SAM':
            # Determine if SAM episode has complications
            df.at[person_id, 'un_sam_with_complications'] = \
                bool(rng.random_sample() < self.parameters['prob_complications_in_SAM'])
            # Determine whether the SAM leads to death
            death_due_to_sam_lm = self.wasting_models.death_due_to_sam_lm
            if death_due_to_sam_lm.predict(df[death_due_to_sam_lm.columns_used(df)].loc[[person_id]], rng=rng):
                outcome_date = self.date_of_death_for_untreated_sam()
                self.sim.schedule_event(
                    event=Wasting_SevereAcuteMalnutritionDeath_Event(module=self, person_id=person_id),
                    date=outcome_date
                )
                _set_props(df, person_id, un_sam_death_date=outcome_date, un_progression_date=pd.NaT)

        else:
            df.at[person_id, 'un_sam_with_complications'] = False
            # clear all wasting symptoms
            self.sim.modules["SymptomManager"].clear_symptoms(person_id=person_id, disease_module=self)

        assert not ((df.at[person_id, 'un_clinical_acute_malnutrition'] == 'MAM')
                    and (df.at[person_id, 'un_sam_with_complications'])), f'{person_id=} has MAM with complications.'

    def get_consumables_for_each_treatment(self):
        """
        Get the item_code and amount administrated for all consumables for each treatment.
        """
        get_item_code = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        rutf = get_item_code("Therapeutic spread, sachet 92g/CAR-150")
        return {
            'SFP': {get_item_code("Corn Soya Blend (or Supercereal - CSB++)"): 3000 * 3},
            'OTP': {rutf: 20 * 7},
            'OTP_opt': {get_item_code("SAM medicines"): 1},
            'ITC': {get_item_code("F-75 therapeutic milk, 102.5 g"): 102.5 * 24, rutf: 3 * 4},
            'ITC_opt': {rutf: 20 * 7, get_item_code("SAM medicines"): 1},
        }

    def length_of_untreated_wasting(self, whz_category):
        """
        Helper function to determine the duration of the wasting episode in days.

        :param whz_category: 'WHZ<-3', or '-3<=WHZ<-2'
        :return: duration (number of days) of wasting episode, until recovery to no wasting, progression to severe
            wasting, from moderate wasting; or recovery to moderate wasting or death due to SAM in cases of severe
            wasting
        """
        p = self.parameters
        duration = {'-3<=WHZ<-2': 'duration_of_untreated_mod_wasting',
                    'WHZ<-3': 'duration_of_untreated_sev_wasting'}.get(whz_category)
        return None if duration is None else int(max(p['min_days_duration_of_wasting'], p[duration]))

    def date_of_death_for_untreated_sam(self):
        """
        Helper function to determine date of death, assuming it occurs earlier than the progression/recovery from any
        wasting, moderate or severe.

        :return: date of death
        """
        p = self.parameters
        duration_sam_to_death = int(min(p['duration_of_untreated_mod_wasting'] - 1,
                                        p['duration_of_untreated_sev_wasting'] - 1,
                                        p['duration_sam_to_death']))
        return self.sim.date + DateOffset(days=duration_sam_to_death)

    def clinical_signs_acute_malnutrition(self, idx):
        """
        When WHZ changed, update other anthropometric indices and clinical signs (MUAC, oedema) that determine the
        clinical state of acute malnutrition. If SAM, update medical complications. If not SAM, clear symptoms.
        This will include both wasted and non-wasted children with other signs of acute malnutrition.

        :param idx: index of children or person_id less than 5 years old
        """
        df = self.sim.population.props

        # if idx only person_id, transform into an Index object
        if not isinstance(idx, pd.Index):
            idx = pd.Index([idx])

        # give MUAC measurement category for all WHZ, including normal WHZ -----
        for whz in ['WHZ<-3', '-3<=WHZ<-2', 'WHZ>=-2']:
            index_6_59mo_by_whz = idx.intersection(df.index[df.age_exact_years.between(0.5, 5, inclusive='left')
                                                            & (df.un_WHZ_category == whz)])
            self.muac_cutoff_by_WHZ(idx=index_6_59mo_by_whz, whz=whz)

        # determine the presence of nutritional oedema (oedematous malnutrition)
        self.nutritional_oedema_present(idx=idx)

        # determine the clinical acute malnutrition state -----
        for person_id in idx:
            self.clinical_acute_malnutrition_state(person_id=person_id, pop_dataframe=df)

    def report_daly_values(self):
        """
        This must send back a pd.Series or pd.DataFrame that reports on the average daly-weights that have been
        experienced by persons in the previous month. Only rows for alive-persons must be returned. The names of the
        series of columns is taken to be the label of the cause of this disability. It will be recorded by the
        healthburden module as <ModuleName>_<Cause>.

        :return: current daly values for everyone alive
        """
        df = self.sim.population.props
        severe = df.is_alive & (df.un_WHZ_category == 'WHZ<-3')

        total_daly_values = pd.Series(data=0.0, index=df.index[df.is_alive])
        total_daly_values.loc[severe & df.un_am_nutritional_oedema] = self.daly_wts['sev_wasting_with_oedema']
        total_daly_values.loc[severe & (~df.un_am_nutritional_oedema)] = self.daly_wts['sev_wasting_w/o_oedema']
        total_daly_values.loc[df.is_alive & (df.un_WHZ_category == '-3<=WHZ<-2') &
                              df.un_am_nutritional_oedema] = self.daly_wts['mod_wasting_with_oedema']
        return total_daly_values

    def report_summary_stats(self):
        """
        Reports prevalence of wasting categories for all alive children under 5.
        Returns prevalence proportions for moderate and severe wasting.
        """
        df = self.sim.population.props
        # Select (alive) children under 5
        alive_under5 = df.loc[df.is_alive & (df.age_exact_years < self.parameters['max_age_child_wasting'])]

        if len(alive_under5) == 0:
            return {'number_moderate': 0.0, 'number_severe': 0.0}

        # Get counts by sex and age group for each wasting category
        return {'number_under_5_with_wasting_by_category': {
            f'{sev}_wasted': get_counts_by_sex_and_age_group(alive_under5, 'un_WHZ_category', targets=whz)
            for sev, whz in _WASTED}}

    def wasting_clinical_symptoms(self, person_id) -> None:
        """
        Assigns clinical symptoms to the new acute malnutrition case

        :param person_id:
        """
        if self.sim.population.props.at[person_id, 'un_clinical_acute_malnutrition'] != 'SAM':
            return

        # apply wasting symptoms to the new SAM case
        self.sim.modules["SymptomManager"].change_symptom(
            person_id=person_id,
            symptom_string=self.wasting_symptom,
            add_or_remove="+",
            disease_module=self
        )

    def treatment_hsi_for(self, clinical_am, complications):
        """Returns the HSI class of the treatment appropriate for the diagnosed clinical acute malnutrition state and
        presence of complications (None if well): SFP for MAM, OTP for uncomplicated SAM, ITC for complicated SAM."""
        if clinical_am == 'MAM':
            return HSI_Wasting_SupplementaryFeedingProgramme_MAM
        if clinical_am == 'SAM':
            return HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM if complications else \
                HSI_Wasting_OutpatientTherapeuticProgramme_SAM
        return None

    def do_at_generic_first_appt(
        self,
        person_id: int,
        symptoms: List[str],
        individual_properties: IndividualProperties,
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        """
        Handles a generic first appointment for a child under 5 years old.

        If the child is not currently being treated for wasting and has not already attended a generic first appointment
        or growth monitoring on the same day:
        * Performs an acute malnutrition assessment. If acute malnutrition is detected, schedules HSI for the
        appropriate treatment enrolment.
        * Updates the 'un_last_nonemergency_appt_date' property for the individual in the population DataFrame.

        :param person_id: ID of the individual attending the appointment
        :param symptoms: list of symptoms present for the individual
        :param individual_properties: properties of the individual relevant to the appointment
        :param schedule_hsi_event: scheduler for health system interaction events
        :param kwargs: additional keyword arguments
        """
        # if person not under 5, or currently treated, or acute malnutrition already assessed,
        # it will not be assessed (again)
        if (individual_properties['age_years'] >= self.parameters['max_age_child_wasting']) or \
            (individual_properties['un_last_wasting_date_of_onset'] < individual_properties['un_am_tx_start_date'] <
             self.sim.date) or \
            (self.sim.date == individual_properties['un_last_nonemergency_appt_date']) or \
            (self.sim.date == individual_properties['un_last_growth_monitoring_appt_date']):
            if self.sim.date == individual_properties['un_last_nonemergency_appt_date']:
                logger.debug(
                    key="multiple non-emergency appts on same day",
                    data=f"A non-emergency appointment is scheduled again on the same date for {person_id=}. "
                         "Acute malnutrition assessment cancelled as it has already been performed."
                )
            return

        # track the date of the last non-emergency appt
        self.sim.population.props.at[person_id, 'un_last_nonemergency_appt_date'] = self.sim.date

        # schedule HSI for the treatment appropriate for the clinical state (no treatment if well)
        treatment_hsi = self.treatment_hsi_for(individual_properties['un_clinical_acute_malnutrition'],
                                               individual_properties['un_sam_with_complications'])
        if treatment_hsi is not None:
            schedule_hsi_event(hsi_event=treatment_hsi(module=self, person_id=person_id), priority=0,
                               topen=self.sim.date)

    def do_when_am_treatment(self, person_id, treatment) -> None:
        """
        Cancels any scheduled natural outcome for the individual; outcome is now determined solely by the treatment.
        Processes the specified treatment, determines the outcome, and if appropriate, schedules an outcome event and/or
        an enrolment for a follow-up treatment.

        Updates individual's properties in the population DataFrame:
        * `un_am_tx_start_date`
        * `un_am_discharge_date`
        * `un_sam_death_date` (if applicable)

        :param person_id: ID of the individual receiving treatment
        :param treatment: type of treatment being applied ('CSB++', 'standard_RUTF', etc.)
        """
        df = self.sim.population.props
        p = self.parameters
        rng = self.rng

        # Cancel any scheduled natural outcome (natural recovery, progression, or death) with treatment, the outcome
        # will be determined by treatment; reset treatment discharge date; set the date when the treatment is provided
        _set_props(df, person_id, un_recov_to_mam_date=pd.NaT, un_full_recov_date=pd.NaT, un_progression_date=pd.NaT,
                   un_sam_death_date=pd.NaT, un_am_discharge_date=pd.NaT, un_am_tx_start_date=self.sim.date)

        tx_length = {'SFP': 'tx_length_weeks_SuppFeedingMAM', 'OTP': 'tx_length_weeks_OutpatientSAM',
                     'ITC': 'tx_length_weeks_InpatientSAM'}.get(treatment)
        if tx_length is None:
            return
        outcome_date = self.sim.date + DateOffset(weeks=p[tx_length])

        def send_for_sfp():
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=HSI_Wasting_SupplementaryFeedingProgramme_MAM(module=self, person_id=person_id),
                priority=0, topen=outcome_date)

        if treatment == 'SFP':
            # follow-up SFP in a recovered person leads to discharge through "full recovery", otherwise, it is decided
            # probabilistically whether the person fully recovers or remains MAM
            full_recovery = (df.at[person_id, 'un_clinical_acute_malnutrition'] == 'well') or \
                self.wasting_models.acute_malnutrition_recovery_mam_lm.predict(df.loc[[person_id]], rng)
        else:
            full_recovery = self.wasting_models.acute_malnutrition_recovery_sam_lm.predict(df.loc[[person_id]], rng)

        if full_recovery:
            # set discharge date and schedule full recovery for that day
            df.at[person_id, 'un_am_discharge_date'] = outcome_date
            self.sim.schedule_event(event=Wasting_FullRecovery_Event(module=self, person_id=person_id),
                                    date=outcome_date)
            df.at[person_id, "un_full_recov_date"] = outcome_date
            if treatment != 'SFP':
                # send for follow-up treatment for MAM
                send_for_sfp()
        elif treatment == 'SFP':
            # remained MAM, send for another SFP
            send_for_sfp()
        elif rng.choice(['recovery_to_mam', 'death'],
                        p=[1 - p['prob_death_after_SAMcare'], p['prob_death_after_SAMcare']]) == 'death':
            self.sim.schedule_event(
                event=Wasting_SevereAcuteMalnutritionDeath_Event(module=self, person_id=person_id), date=outcome_date
            )
            df.at[person_id, 'un_sam_death_date'] = outcome_date
        else:  # schedule recovery to MAM and send for follow-up SFP
            df.at[person_id, 'un_am_discharge_date'] = outcome_date
            self.sim.schedule_event(event=Wasting_RecoveryToMAM_Event(module=self, person_id=person_id),
                                    date=outcome_date)
            df.at[person_id, "un_recov_to_mam_date"] = outcome_date
            send_for_sfp()

    def track_wasting_length(self, person_id, recov_how, recov_opt):
        """Checks the length of the person's wasting episode at recovery against the minimal expected length (which
        depends on whether recovering naturally or due to treatment), and adds it to the length tracker."""
        df = self.sim.population.props
        p = self.parameters
        whz = df.at[person_id, 'un_WHZ_category']
        if recov_how == 'tx':
            if df.at[person_id, 'un_clinical_acute_malnutrition'] == 'MAM':
                min_length = p['tx_length_weeks_SuppFeedingMAM'] * 7
            elif df.at[person_id, 'un_sam_with_complications']:
                min_length = p['tx_length_weeks_InpatientSAM'] * 7
            else:
                min_length = p['tx_length_weeks_OutpatientSAM'] * 7
        elif whz == '-3<=WHZ<-2':
            min_length = p['duration_of_untreated_mod_wasting']
        else:
            min_length = p['duration_of_untreated_mod_wasting'] + p['duration_of_untreated_sev_wasting'] - 1
        wasted_days = (self.sim.date - df.at[person_id, 'un_last_wasting_date_of_onset']).days
        assert wasted_days >= min_length - 1, \
            f" The {person_id=} is {wasted_days=} < minimal expected length= {min_length - 1} days when {recov_opt=}."
        self.wasting_length_tracker[self.age_grps.get(df.at[person_id, 'age_years'], '5+y')][recov_opt].append(
            wasted_days)


class Wasting_IncidencePoll(RegularEvent, PopulationScopeEventMixin):
    """
    Regular event that determines new cases of wasting (WHZ < -2) to the under-5 population, and schedules
    individual incident cases to represent onset. It determines those who will progress to severe wasting
    (WHZ < -3) and schedules the event to update on properties. These are events occurring without the input
    of interventions, these events reflect the natural history only.
    """
    AGE_GROUPS = {0: '0y', 1: '1y', 2: '2y', 3: '3y', 4: '4y'}

    def __init__(self, module):
        """schedule to run every month
        :param module: the module that created this event
        """
        super().__init__(module, frequency=DateOffset(months=module.parameters['wasting_incidence_polling_freq_months']))
        assert isinstance(module, Wasting)

    def apply(self, population):
        """Apply this event to the population.
        :param population: the current population
        """
        df = population.props
        p = self.module.parameters
        rng = self.module.rng

        # # # INCIDENCE OF MODERATE WASTING # # # # # # # # # # # # # # # # # # # # #
        # Determine who developed wasting among those who are alive, under 5, currently do not have acute
        # malnutrition, are not being treated, and did not recover later than min_days_to_relapse before the start
        # of the previous month (incidence can occur on any day within the previous month)
        days_in_month = (self.sim.date - pd.DateOffset(days=1)).days_in_month
        not_am_or_treated_or_recently_recovered =\
            df.loc[df.is_alive & (df.age_exact_years < p['max_age_child_wasting']) &
                   (df.un_clinical_acute_malnutrition == 'well') &
                   (df.un_am_tx_start_date.isna()) &
                   (df.un_am_recovery_date.isna() |
                    (df.un_am_recovery_date < self.sim.date - pd.DateOffset(days=(p['min_days_to_relapse'] +
                                                                                  days_in_month))))]

        incidence_of_wasting_bool = \
            self.module.wasting_models.wasting_incidence_lm.predict(not_am_or_treated_or_recently_recovered, rng=rng)
        mod_wasting_new_cases_idx = not_am_or_treated_or_recently_recovered.loc[incidence_of_wasting_bool].index
        # update the properties for new cases of wasted children
        df.loc[mod_wasting_new_cases_idx, 'un_ever_wasted'] = True
        df.loc[mod_wasting_new_cases_idx, 'un_last_wasting_date_of_onset'] = (
            self.sim.date - pd.to_timedelta(rng.randint(1, days_in_month, size=len(mod_wasting_new_cases_idx)),
                                            unit='D')
        )
        # initiate moderate wasting
        df.loc[mod_wasting_new_cases_idx, 'un_WHZ_category'] = '-3<=WHZ<-2'
        # Add these incident cases to the tracker
        for person_id in mod_wasting_new_cases_idx:
            age_group = Wasting_IncidencePoll.AGE_GROUPS.get(df.at[person_id, 'age_years'], '5+y')
            self.module.wasting_incident_case_tracker[age_group]['-3<=WHZ<-2'].append(self.sim.date)
        # Update properties related to clinical acute malnutrition
        # (MUAC, oedema, clinical state of acute malnutrition and if SAM complications and death;
        # clear symptoms if not SAM)
        self.module.clinical_signs_acute_malnutrition(mod_wasting_new_cases_idx)
        duration_of_untreated_mod_wasting = DateOffset(days=self.module.length_of_untreated_wasting('-3<=WHZ<-2'))

        # # # PROGRESSION TO SEVERE WASTING # # # # # # # # # # # # # # # # # #
        # Determine those that will progress to severe wasting (WHZ < -3) and schedule progression event ---------
        progression_severe_wasting_bool = self.module.wasting_models.severe_wasting_progression_lm.predict(
            df.loc[mod_wasting_new_cases_idx], rng=rng, squeeze_single_row_output=False
        )

        for person_id in mod_wasting_new_cases_idx[progression_severe_wasting_bool]:
            # schedule severe wasting WHZ < -3 onset after duration of untreated moderate wasting
            outcome_date = df.at[person_id, 'un_last_wasting_date_of_onset'] + duration_of_untreated_mod_wasting
            self.sim.schedule_event(
                event=Wasting_ProgressionToSevere_Event(module=self.module, person_id=person_id), date=outcome_date
            )
            df.at[person_id, "un_progression_date"] = outcome_date

        # # # MODERATE WASTING NATURAL RECOVERY # # # # # # # # # # # # # #
        # Schedule recovery for those not progressing to severe wasting: full recovery if MAM, recovery to MAM if SAM,
        # after duration of moderate wasting
        for person_id in mod_wasting_new_cases_idx[~progression_severe_wasting_bool]:
            outcome_date = df.at[person_id, 'un_last_wasting_date_of_onset'] + duration_of_untreated_mod_wasting
            if df.at[person_id, 'un_clinical_acute_malnutrition'] == 'MAM':
                event, date_property = Wasting_FullRecovery_Event, "un_full_recov_date"
            else:
                event, date_property = Wasting_RecoveryToMAM_Event, "un_recov_to_mam_date"
            self.sim.schedule_event(event=event(module=self.module, person_id=person_id), date=outcome_date)
            df.at[person_id, date_property] = outcome_date


class Wasting_ProgressionToSevere_Event(Event, IndividualScopeEventMixin):
    """
    This Event is for the onset of severe wasting (WHZ < -3).
     * Refreshes all the properties so that they pertain to this current episode of wasting
     * Imposes wasting symptom
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Wasting)

    def apply(self, person_id):
        df = self.sim.population.props  # shortcut to the dataframe

        # if the person is already dead, or not under 5, or not moderately wasted, or is currently treated,
        # or progression should not occur today; the progression will NOT happen
        if (
            (not df.at[person_id, 'is_alive']) or
            (df.at[person_id, 'age_exact_years'] >= self.module.parameters['max_age_child_wasting']) or
            (df.at[person_id, 'un_WHZ_category'] != '-3<=WHZ<-2') or
            (df.at[person_id, 'un_last_wasting_date_of_onset'] < df.at[person_id, 'un_am_tx_start_date'] <
                self.sim.date) or
            (df.at[person_id, "un_progression_date"] != self.sim.date)
        ):
            return

        # # # INCIDENCE OF SEVERE WASTING # # # # # # # # # # # # # # # # # # # # #
        # Reset the progression date and continue with progression to severe if not treated/recovered
        _set_props(df, person_id, un_progression_date=pd.NaT, un_WHZ_category='WHZ<-3')
        # - MUAC, oedema, clinical state of acute malnutrition, complications, death
        self.module.clinical_signs_acute_malnutrition(person_id)

        # Add this severe wasting incident case to the tracker
        age_group = Wasting_IncidencePoll.AGE_GROUPS.get(df.at[person_id, 'age_years'], '5+y')
        self.module.wasting_incident_case_tracker[age_group]['WHZ<-3'].append(self.sim.date)

        if pd.isnull(df.at[person_id, 'un_sam_death_date']):
            # # # SEVERE WASTING NATURAL RECOVERY # # # # # # # # # # # # # # # #
            # Schedule recovery tom MAM from SAM for those not dying due to SAM
            outcome_date = self.sim.date + DateOffset(days=self.module.length_of_untreated_wasting('WHZ<-3'))
            self.sim.schedule_event(event=Wasting_RecoveryToMAM_Event(
                module=self.module, person_id=person_id), date=outcome_date)
            df.at[person_id, "un_recov_to_mam_date"] = outcome_date
        # else: death due to SAM scheduled earlier, i.e. natural progression


class Wasting_SevereAcuteMalnutritionDeath_Event(Event, IndividualScopeEventMixin):
    """
    This event applies the death function
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Wasting)

    def apply(self, person_id):
        df = self.sim.population.props  # shortcut to the dataframe

        # The event should not run if the person already died
        if not df.at[person_id, 'is_alive']:
            return

        # Check if this person should still die from SAM and that it should happen now not in the future (death does
        # not occur if the person has already recovered and has not become wasted again, or a discharge date is set
        # (indicating recovery due to treatment), or the death event was canceled or rescheduled due to treatment)
        if (
            pd.isnull(df.at[person_id, 'un_am_recovery_date']) and
            not (df.at[person_id, 'un_am_discharge_date'] > df.at[person_id, 'un_am_tx_start_date']) and
            not pd.isnull(df.at[person_id, 'un_sam_death_date']) and
            df.at[person_id, 'un_sam_death_date'] <= self.sim.date
        ):
            # death is assumed only due to SAM
            assert df.at[person_id, 'un_clinical_acute_malnutrition'] == 'SAM',\
                f"{person_id=} dying due to SAM while \n{df.at[person_id, 'un_clinical_acute_malnutrition']=}"
            # Cause the death to happen immediately
            df.at[person_id, 'un_sam_death_date'] = self.sim.date
            self.sim.modules['Demography'].do_death(
                individual_id=person_id,
                cause='Severe Acute Malnutrition',
                originating_module=self.module)


class Wasting_FullRecovery_Event(Event, IndividualScopeEventMixin):
    """
    This event updates the clinical signs of acute malnutrition for those cases that fully recovered, i.e. person
    recovers to well with all properties being set and SAM symptoms removed.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Wasting)

    def apply(self, person_id):
        df = self.sim.population.props  # shortcut to the dataframe
        recov_how = 'nat' if pd.isnull(df.at[person_id, 'un_am_tx_start_date']) else 'tx'

        # if the person is already dead, or full recovery should not occur today; the recovery will NOT happen
        if (not df.at[person_id, 'is_alive']) or (df.at[person_id, "un_full_recov_date"] != self.sim.date):
            return

        # if not well (i.e. occurs as result of OTP/ITC, not a follow-up SFP), track the length of wasting
        whz = df.at[person_id, 'un_WHZ_category']
        if whz != 'WHZ>=-2':
            self.module.track_wasting_length(
                person_id, recov_how, f"{'mod' if whz == '-3<=WHZ<-2' else 'sev'}_"
                                      f"{df.at[person_id, 'un_clinical_acute_malnutrition']}_{recov_how}_full_recov")

        # normal WHZ, well-nourished, no oedema, normal MUAC
        _set_props(df, person_id, un_am_recovery_date=self.sim.date, un_WHZ_category='WHZ>=-2',
                   un_clinical_acute_malnutrition='well', un_am_nutritional_oedema=False,
                   un_am_MUAC_category='>=125mm', un_sam_with_complications=False, un_full_recov_date=pd.NaT,
                   un_sam_death_date=pd.NaT, un_am_tx_start_date=pd.NaT, un_am_treatment_type='not_applicable')

        # this will clear all wasting symptoms
        self.sim.modules["SymptomManager"].clear_symptoms(person_id=person_id, disease_module=self.module)


class Wasting_RecoveryToMAM_Event(Event, IndividualScopeEventMixin):
    """
    This event updates the clinical signs of acute malnutrition and removes SAM symptoms for those cases that improved
    from SAM to MAM.
    """
    # WHZ category and MUAC category by the classification of MAM by anthropometric indices
    MAM_CLASSIFICATIONS = {'mam_by_muac_only': ('WHZ>=-2', '[115-125)mm'),
                           'mam_by_muac_and_whz': ('-3<=WHZ<-2', '[115-125)mm'),
                           'mam_by_whz_only': ('-3<=WHZ<-2', '>=125mm')}

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Wasting)

    def apply(self, person_id):
        df = self.sim.population.props  # shortcut to the dataframe
        rng = self.module.rng
        p = self.module.parameters
        recov_how = 'nat' if pd.isnull(df.at[person_id, 'un_am_tx_start_date']) else 'tx'

        # if the person is already dead, or recovered, or recovery to MAM should not occur today;
        # the recovery will NOT happen
        if (
            (not df.at[person_id, "is_alive"]) or
            (df.at[person_id, "un_clinical_acute_malnutrition"] != "SAM") or
            (df.at[person_id, "un_recov_to_mam_date"] != self.sim.date)
        ):
            return

        # For cases with normal WHZ and other acute malnutrition signs:
        # oedema, or low MUAC - do not change the WHZ
        whz = df.at[person_id, 'un_WHZ_category']
        if whz == 'WHZ>=-2':
            # MAM by MUAC only
            df.at[person_id, 'un_am_MUAC_category'] = '[115-125)mm'
            # TODO: I think this changes the proportions below as some of the cases will be issued here

        else:
            # using the probability of mam classification by anthropometric indices
            mam_classification = rng.choice(['mam_by_muac_only', 'mam_by_muac_and_whz', 'mam_by_whz_only'],
                                            p=[p['proportion_mam_with_MUAC_[115-125)mm_and_normal_whz'],
                                               p['proportion_mam_with_MUAC_[115-125)mm_and_-3<=WHZ<-2'],
                                               p['proportion_mam_with_-3<=WHZ<-2_and_normal_MUAC']])
            if mam_classification == 'mam_by_muac_only':
                self.module.track_wasting_length(
                    person_id, recov_how, f"{'mod' if whz == '-3<=WHZ<-2' else 'sev'}_SAM_{recov_how}_recov_to_MAM")
            new_whz, new_muac = self.MAM_CLASSIFICATIONS[mam_classification]
            _set_props(df, person_id, un_WHZ_category=new_whz, un_am_MUAC_category=new_muac)

        # Update all other properties equally; death is cancelled if was scheduled; start without treatment, treatment
        # will be applied with HSI if care sought
        _set_props(df, person_id, un_clinical_acute_malnutrition='MAM', un_am_nutritional_oedema=False,
                   un_sam_with_complications=False, un_recov_to_mam_date=pd.NaT, un_sam_death_date=pd.NaT,
                   un_am_tx_start_date=pd.NaT, un_am_treatment_type='none')

        # this will clear all wasting symptoms (applicable for SAM, not MAM)
        self.sim.modules["SymptomManager"].clear_symptoms(person_id=person_id, disease_module=self.module)

        outcome_date = self.sim.date + DateOffset(days=self.module.length_of_untreated_wasting('-3<=WHZ<-2'))
        progression_severe_wasting_bool = self.module.wasting_models.severe_wasting_progression_lm.predict(
            df.loc[[person_id]], rng=rng
        )

        # natural history (if not treated)
        if df.at[person_id, 'un_WHZ_category'] == '-3<=WHZ<-2' and progression_severe_wasting_bool:
            self.sim.schedule_event(Wasting_ProgressionToSevere_Event(self.module, person_id), outcome_date)
            df.at[person_id, "un_progression_date"] = outcome_date
        else:
            self.sim.schedule_event(Wasting_FullRecovery_Event(self.module, person_id), outcome_date)
            df.at[person_id, "un_full_recov_date"] = outcome_date


class HSI_Wasting_GrowthMonitoring(HSI_Event, IndividualScopeEventMixin):
    """ Attendance is determined for the HSI. If the child attends, measurements with available equipment are performed
    for that child. Based on these measurements, the child can be diagnosed as well/MAM/(un)complicated SAM and
    eventually scheduled for the appropriate treatment. If the child (attending or not) is still under 5 at the time of
    the next growth monitoring, the next event is scheduled with age-dependent frequency.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Wasting)

        self.TREATMENT_ID = "Undernutrition_GrowthMonitoring"
        self.ACCEPTED_FACILITY_LEVEL = '1a'

        person_age = self.sim.population.props.at[self.target, 'age_exact_years']
        self.attendance = self.module.rng.random_sample() < \
            self.module.value_by_age_category("growth_monitoring_attendance_prob_agecat", person_age)
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Under5OPD': 1})

    def apply(self, person_id, squeeze_factor):
        logger.debug(key='debug', data='This is HSI_Wasting_GrowthMonitoring')

        df = self.sim.population.props
        p = self.module.parameters

        # TODO: Will they be monitored during the treatment? Can we assume, that after the treatment they will be
        #  always properly checked (all measurements and oedema checked), or should be the assumed "treatment outcome"
        #  be also based on equipment availability and probability of checking oedema? Maybe they should be sent for
        #  after treatment monitoring, where the assumed "treatment outcome" will be determined and follow-up treatment
        #  based on that? - The easiest way (currently coded) is assuming that after treatment all measurements are
        #  done, hence correctly diagnosed. The growth monitoring is scheduled for them as usual, ie, for instance, for
        #  a child 2-5 old, if they were sent for treatment via growth monitoring, they will be on tx for adequate nmb
        #  of weeks, but next monitoring will be done in ~5 months after the treatment. - Or we could schedule for the
        #  treated children a monitoring sooner after the treatment.
        # if person already dead or not under 5, the growth monitoring is no performed
        if (not df.at[person_id, 'is_alive']) or (df.at[person_id, 'age_exact_years'] >= p['max_age_child_wasting']):
            return self.make_appt_footprint({})

        # TODO: as stated above, for now we schedule next monitoring for all children, even those sent for treatment
        # (in future maybe 0-1 to be dealt with within epi module); no more growth monitoring scheduled if the age will
        # be above 5 at the time
        person_monitoring_frequency = self.module.value_by_age_category('growth_monitoring_frequency_days_agecat',
                                                                        df.at[person_id, 'age_exact_years'])
        if (df.at[person_id, 'age_exact_years'] + (person_monitoring_frequency / 365.25)) < p['max_age_child_wasting']:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=HSI_Wasting_GrowthMonitoring(module=self.module, person_id=person_id),
                topen=self.sim.date + pd.DateOffset(days=person_monitoring_frequency),
                tclose=None,
                priority=2
            )

        # the person may not attend the appt
        if not self.attendance:
            return self.make_appt_footprint({})

        # if person currently treated, or acute malnutrition already assessed,
        # acute malnutrition will not be assessed (again)
        # TODO: later could be scheduled for monitoring within the tx to use the resources
        if (df.at[person_id, 'un_last_wasting_date_of_onset'] < df.at[person_id, 'un_am_tx_start_date'] <
                self.sim.date) or \
            (self.sim.date == df.at[person_id, 'un_last_nonemergency_appt_date']):
            return

        # Acute malnutrition assessment: track the date of the last growth-monitoring appt, add required equipment
        df.at[person_id, 'un_last_growth_monitoring_appt_date'] = self.sim.date
        self.add_equipment({"Height Pole (Stadiometer)", "Weighing scale", "MUAC tape", "Development milestone charts"})

        # DIAGNOSIS
        # in future this is the place where misdiagnosing due to equipment unavailability will be happening (but should
        # be happening also in the generic first appt), however current asserts are made for the case when all equip is
        # available, hence they will need to be adjusted, see issue #1612
        # oedema is assumed to be quite obvious if present
        # in addition, based on performed measurements (depending on what equipment is available)
        # for now, perfect diagnosing is assumed; no treatment if diagnosed as well
        treatment_hsi = self.module.treatment_hsi_for(df.at[person_id, 'un_clinical_acute_malnutrition'],
                                                      df.at[person_id, 'un_sam_with_complications'])
        if treatment_hsi is not None:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=treatment_hsi(module=self.module, person_id=person_id), priority=0, topen=self.sim.date
            )

    def did_not_run(self):
        logger.debug(key="HSI_Wasting_GrowthMonitoring", data="HSI_Wasting_GrowthMonitoring: did not run")


class HSI_Wasting_Treatment_Base(HSI_Event, IndividualScopeEventMixin):
    """
    Base class for the treatments of acute malnutrition (not to be instantiated itself). The subclasses define the
    `TX_DETAILS`: (TREATMENT_ID, appointment type, facility level, treatment (key for the consumables), treatment type
    recorded), `TX_EQUIPMENT`, and `TX_BEDDAYS`.
    """
    TX_DETAILS = None
    TX_EQUIPMENT = {"Height Pole (Stadiometer)", "Weighing scale", "MUAC tape", "Development milestone charts"}
    TX_BEDDAYS = None

    def __init__(self, module, person_id):
        if type(self) is HSI_Wasting_Treatment_Base:
            raise NotImplementedError
        super().__init__(module, person_id=person_id)

        # Define the necessary information for an HSI
        self.TREATMENT_ID, appt_type, facility_level, self.treatment, self.treatment_type = self.TX_DETAILS
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({appt_type: 1})
        self.ACCEPTED_FACILITY_LEVEL = facility_level
        if self.TX_BEDDAYS is not None:
            self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint(self.TX_BEDDAYS)

    def apply(self, person_id, squeeze_factor):
        assert isinstance(self.module, Wasting)

        df = self.sim.population.props

        # no treatment if already dead
        if not df.at[person_id, 'is_alive']:
            return

        # Check and log availability of consumables
        cons_codes = self.module.cons_codes
        if self.get_consumables(item_codes=cons_codes[self.treatment],
                                optional_item_codes=cons_codes.get(f'{self.treatment}_opt')):
            if self.treatment == 'SFP':
                logger.debug(key='debug', data='consumables are available')
            # Admission for the treatment: perform measurements (height/length), weight, MUAC and log equipment
            # required for the treatment
            self.add_equipment(self.TX_EQUIPMENT)
            # Record that the treatment is provided:
            df.at[person_id, 'un_am_treatment_type'] = self.treatment_type
            # Perform the treatment: cancel natural recovery/progression,
            # then determine and schedule the outcome following treatment
            self.module.do_when_am_treatment(person_id, treatment=self.treatment)
        else:
            logger.debug(key='debug',
                         data=f"Consumable(s) not available, hence {self.TREATMENT_ID} cannot be provided.")

    def did_not_run(self):
        logger.debug(key='debug', data=f'{self.TREATMENT_ID}: did not run')


class HSI_Wasting_SupplementaryFeedingProgramme_MAM(HSI_Wasting_Treatment_Base):
    """
    This is the supplementary feeding programme for MAM without complications
    """
    TX_DETAILS = ('Undernutrition_Feeding_Supplementary', 'Under5OPD', '1a', 'SFP', 'CSB++')
    TX_EQUIPMENT = {"Height Pole (Stadiometer)", "Weighing scale", "MUAC tape",
                    "Development milestone charts", "Measuring Cup", "Mixing Bowls"}


class HSI_Wasting_OutpatientTherapeuticProgramme_SAM(HSI_Wasting_Treatment_Base):
    """
    This is the outpatient management of SAM without any medical complications
    """
    TX_DETAILS = ('Undernutrition_Feeding_Outpatient', 'U5Malnutr', '1a', 'OTP', 'standard_RUTF')


class HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM(HSI_Wasting_Treatment_Base):
    """
    This is the inpatient management of SAM with medical complications
    """
    TX_DETAILS = ('Undernutrition_Feeding_Inpatient', 'U5Malnutr', '2', 'ITC', 'inpatient_care')
    TX_BEDDAYS = {'general_bed': 7}


class WastingModels:
    """ houses all wasting linear models """

    def __init__(self, module):
        self.module = module
        self.rng = module.rng
        self.params = module.parameters
        params = self.params

        # Linear model for the probability of initial wasting (age-dependent only)
        self.init_wasting_prevalence_lm = LinearModel.multiplicative(
            _age_predictor(params['prev_init_any_by_agegp'], exhaustive=True))

        self.init_severe_wasting_among_wasted_lm = LinearModel.multiplicative(_age_predictor(
            [params['prev_init_sev_by_agegp'][i] / params['prev_init_any_by_agegp'][i] for i in range(6)],
            exhaustive=True))

        # Get wasting incidence linear model
        self.wasting_incidence_lm = self.get_wasting_incidence()

        # Linear model for the probability of progression to severe wasting (age-dependent only)
        # (natural history only, no interventions)
        self.severe_wasting_progression_lm = LinearModel.multiplicative(
            _age_predictor(params['progression_severe_wasting_by_agegp'], exhaustive=True))

        # Linear model for the probability of death due to untreated SAM
        self.death_due_to_sam_lm = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            params['base_death_rate_untreated_SAM'],
            _age_predictor(params['rr_death_rate_by_agegp'], exhaustive=False),
            Predictor().when('un_clinical_acute_malnutrition != "SAM"', 0),
        )

        # Linear model to predict the probability of individual's recovery from moderate acute malnutrition w\ tx
        self.acute_malnutrition_recovery_mam_lm = LinearModel.multiplicative(
            Predictor('un_am_treatment_type', conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            .when('soy_RUSF', params['recovery_rate_with_soy_RUSF'])
            .when('CSB++', params['recovery_rate_with_CSB++'])
        )

        # Linear model to predict the probability of individual's recovery from severe acute malnutrition w\ tx
        self.acute_malnutrition_recovery_sam_lm = LinearModel.multiplicative(
            Predictor('un_am_treatment_type', conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            .when('standard_RUTF', params['recovery_rate_with_standard_RUTF'])
            .when('inpatient_care', params['recovery_rate_with_inpatient_care'])
        )

    def get_wasting_incidence(self) -> LinearModel:
        """
        :return: the scaled multiplicative linear model of wasting incidence rate
        """
        df = self.module.sim.population.props

        def unscaled_wasting_incidence_lm(intercept: Union[float, int] = 1.0) -> LinearModel:
            # linear model to predict the incidence of wasting
            return LinearModel(
                LinearModelType.MULTIPLICATIVE,
                intercept,  # base_overall_inc_rate_wasting
                _age_predictor(self.params['rr_inc_rate_wasting_by_agegp'], exhaustive=False),
                Predictor().when('(nb_size_for_gestational_age == "small_for_gestational_age") '
                                 '& (nb_late_preterm == False) & (nb_early_preterm == False)',
                                 self.params['rr_wasting_SGA_and_term']),
                Predictor().when('(nb_size_for_gestational_age == "small_for_gestational_age") '
                                 '& ((nb_late_preterm == True) | (nb_early_preterm == True))',
                                 self.params['rr_wasting_SGA_and_preterm']),
                Predictor().when('(nb_size_for_gestational_age == "average_for_gestational_age") '
                                 '& ((nb_late_preterm == True) | (nb_early_preterm == True))',
                                 self.params['rr_wasting_AGA_and_preterm']),
                Predictor('li_wealth').apply(
                    lambda x: 1 if x == 1 else (x - 1) ** (self.params['rr_wasting_wealth_level'])),
            )

        # target: base inc rate (i.e. inc rate of reference group 1-5mo old)
        target_mean = self.params['base_overall_inc_rate_wasting']
        unscaled_lm = unscaled_wasting_incidence_lm(intercept=target_mean)
        not_am_or_treated_ref_agegp = df.loc[df.is_alive & (df.un_clinical_acute_malnutrition == 'well') &
                                             (df.un_am_tx_start_date.isna()) & (df.age_exact_years < 0.5)]
        actual_mean = unscaled_lm.predict(not_am_or_treated_ref_agegp).mean()
        scaled_intercept = target_mean * (target_mean / actual_mean) if \
            (target_mean != 0 and actual_mean != 0 and ~np.isnan(actual_mean)) else target_mean
        return unscaled_wasting_incidence_lm(intercept=scaled_intercept)


class Wasting_LoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """
    This Event logs the number of incident cases that have occurred since the previous logging event, the average length
    of wasting cases at recovery point since the previous logging, the prevalence proportions at the time of logging,
    and population sizes at the time of logging. At initiation only prevalence proportions and population sizes are
    logged.

    Analysis scripts expect that the frequency of this logging event is once per year. Logs are expected to happen on
    the first day of each year.
    """

    def __init__(self, module):
        # This event to occur every year
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))
        assert isinstance(module, Wasting)

        self.date_last_run = self.sim.date

    def apply(self, population):
        df = self.sim.population.props
        p = self.module.parameters
        m = self.module

        under5s = df.loc[df.is_alive & (df.age_exact_years < 5)]
        above5s = df.loc[df.is_alive & (df.age_exact_years >= 5)]

        if self.sim.date > Date(year=2010, month=1, day=1):

            # ----- INCIDENCE LOG ----------------
            # Convert the list of timestamps into a number of timestamps
            # and check that all the dates have occurred since self.date_last_run
            inc_df = pd.DataFrame(index=m.wasting_incident_case_tracker.keys(), columns=m.wasting_states)
            for age_grp, tracker_by_state in m.wasting_incident_case_tracker.items():
                for state in m.wasting_states:
                    inc_df.loc[age_grp, state] = len(tracker_by_state[state])
                    assert all(date >= self.date_last_run for date in tracker_by_state[state]), \
                        f"Some incident cases trying to be logged on {self.sim.date=} from the day of last log "\
                        f"{self.date_last_run=} or before."

            logger.info(key='wasting_incidence_count', data=inc_df.to_dict(),
                        description="Moderate wasting incidence cases are logged for the previous month, while severe "
                                    "wasting incidence cases are logged for the current month.")

            # Reset the incidence tracker and the date_last_run
            m.wasting_incident_case_tracker = copy.deepcopy(m.wasting_incident_case_tracker_blank)
            self.date_last_run = self.sim.date

            # ----- LENGTH LOG ----------------
            # Convert the list of lengths to an avg length
            # and check that all the lengths are at least the minimal expected lengths
            min_length_sam_tx = (min(p['tx_length_weeks_OutpatientSAM'], p['tx_length_weeks_InpatientSAM']) * 7) - 1
            min_lengths = {
                'mod_MAM_nat_full_recov': p['duration_of_untreated_mod_wasting'] - 1,
                'mod_SAM_nat_recov_to_MAM': p['duration_of_untreated_mod_wasting'] - 1,
                'sev_SAM_nat_recov_to_MAM':
                    p['duration_of_untreated_mod_wasting'] + p['duration_of_untreated_sev_wasting'] - 2,
                'mod_MAM_tx_full_recov': (p['tx_length_weeks_SuppFeedingMAM'] * 7) - 1,
                'mod_SAM_tx_full_recov': min_length_sam_tx, 'mod_SAM_tx_recov_to_MAM': min_length_sam_tx,
                'sev_SAM_tx_full_recov': min_length_sam_tx, 'sev_SAM_tx_recov_to_MAM': min_length_sam_tx,
            }
            length_df = pd.DataFrame(index=m.wasting_length_tracker.keys(), columns=m.recovery_options)
            for age_grp, tracker_by_opt in m.wasting_length_tracker.items():
                for recov_opt in m.recovery_options:
                    lengths = tracker_by_opt[recov_opt]
                    length_df.loc[age_grp, recov_opt] = (sum(lengths) / len(lengths)) if lengths else 0
                    assert not np.isnan(length_df.loc[age_grp, recov_opt]),\
                        f'There is an empty length for {age_grp=}, {recov_opt=}.'
                    if recov_opt in min_lengths:
                        assert all(length >= min_lengths[recov_opt] for length in lengths), \
                            f'{lengths=} contains length(s) < {min_lengths[recov_opt]=} days; {age_grp=}, {recov_opt=}'

            # Reset the length tracker
            m.wasting_length_tracker = copy.deepcopy(m.wasting_length_tracker_blank)

            # average lengths of the episodes of those currently wasted (not yet recovered)
            for age_ys in range(6):
                age_grp = m.age_grps.get(age_ys, '5+y')
                agegrp_df = under5s[under5s.age_years.between(age_ys, age_ys + 1, inclusive='left')] if age_ys < 5 \
                    else above5s
                for sev, whz in _WASTED:
                    wasting_length = (self.sim.date - agegrp_df.loc[agegrp_df.un_WHZ_category == whz,
                                                                    'un_last_wasting_date_of_onset']).dt.days
                    if len(wasting_length) > 0:
                        assert not np.isnan(wasting_length).any(), \
                            f"There is at least one NaN length.\n{wasting_length=} for {age_grp=}"
                        assert all(length > 0 for length in wasting_length), \
                            f"There is at least one zero length.\n{wasting_length=} for {age_grp=}"
                        length_df.loc[age_grp, f'{sev}_not_yet_recovered'] = \
                            sum(wasting_length) / len(wasting_length)
                    else:
                        length_df.loc[age_grp, f'{sev}_not_yet_recovered'] = 0
                    assert not np.isnan(length_df.loc[age_grp, f'{sev}_not_yet_recovered']), \
                        f"The avg {length_df.loc[age_grp, f'{sev}_not_yet_recovered']=} for {age_grp=} is empty."

            logger.info(key='wasting_length_avg', data=length_df.to_dict())

        # ----- PREVALENCE LOG ----------------
        # Wasting totals (prevalence & pop size at logging time)
        # declare a dictionary that will hold proportions of wasting prevalence per each age group
        wasting_prev_dict: Dict[str, Any] = dict()
        # declare a dictionary that will hold pop sizes
        pop_sizes_dict: Dict[str, Any] = dict()

        # loop through different age groups and get proportions of wasting prevalence per each age group
        for low_bound_mos, high_bound_mos in _AGE_GROUPS_MO:  # in months
            in_agegrp = under5s.age_exact_years.between(low_bound_mos / 12.0, (1 + high_bound_mos) / 12.0,
                                                        inclusive='left')
            total_per_agegrp_nmb = in_agegrp.sum()
            # add total pop size of the age group to the dataframe
            pop_sizes_dict[f'total__{low_bound_mos}_{high_bound_mos}mo'] = total_per_agegrp_nmb
            # add moderate and severe wasting prevalence and pop sizes (zero if no one in the age group)
            for sev, whz in _WASTED:
                if total_per_agegrp_nmb > 0:
                    wasted_agegrp_nmb = (in_agegrp & (under5s.un_WHZ_category == whz)).sum()
                    wasting_prev_dict[f'{sev}__{low_bound_mos}_{high_bound_mos}mo'] = \
                        wasted_agegrp_nmb / total_per_agegrp_nmb
                else:
                    wasted_agegrp_nmb = 0
                    wasting_prev_dict[f'{sev}__{low_bound_mos}_{high_bound_mos}mo'] = 0
                pop_sizes_dict[f'{sev}__{low_bound_mos}_{high_bound_mos}mo'] = wasted_agegrp_nmb

        # log prevalence & pop size for children above 5y, and all moderately/severely wasted children under 5 years
        assert (len(under5s) + len(above5s)) == len(df.loc[df.is_alive]), \
            ("The numbers of persons under and above 5 don't sum to all alive person, when logging on"
             f"{self.sim.date=}.")
        for group_df, prev_key, group_name in [(above5s, '{}__5y+', '5y+'), (under5s, 'total_{}_under5_prop', 'under5')]:
            for sev, whz in _WASTED:
                wasted_nmb = (group_df.un_WHZ_category == whz).sum()
                wasting_prev_dict[prev_key.format(sev)] = wasted_nmb / len(group_df)
                pop_sizes_dict[f'{sev}__{group_name}'] = wasted_nmb
            pop_sizes_dict[f'total__{group_name}'] = len(group_df)

        # log wasting prevalence
        logger.info(key='wasting_prevalence_props', data=wasting_prev_dict)

        # log pop sizes
        logger.info(key='pop sizes', data=pop_sizes_dict)
