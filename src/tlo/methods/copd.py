from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import pandas as pd

from tlo import Module, Parameter, Property, Types, logging
from tlo.analysis.utils import (
    flatten_multi_index_series_into_dict_for_logging,
    get_counts_by_sex_and_age_group,
)
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata
from tlo.methods.causes import Cause
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import random_date, read_csv_files

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import ConsumablesChecker, HSIEventScheduler
    from tlo.population import IndividualProperties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

ch_lungfunction_cats = list(range(7))

gbd_causes_of_copd_represented_in_this_module = {
    'Chronic obstructive pulmonary disease',
}


class Copd(Module, GenericFirstAppointmentsMixin):
    """The module responsible for determining Chronic Obstructive Pulmonary Diseases (COPD) status and outcomes.
     and initialises parameters and properties associated with COPD plus functions and events related to COPD."""

    INIT_DEPENDENCIES = {'SymptomManager', 'Lifestyle', 'HealthSystem'}
    ADDITIONAL_DEPENDENCIES = set()

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    CAUSES_OF_DEATH = {
        # Chronic Obstructive Pulmonary Diseases
        f'COPD_cat{lung_f_category}': Cause(gbd_causes=sorted(gbd_causes_of_copd_represented_in_this_module),
                                            label='COPD') for lung_f_category in ch_lungfunction_cats
    }

    CAUSES_OF_DISABILITY = {
        # Chronic Obstructive Pulmonary Diseases
        'COPD': Cause(gbd_causes=sorted(gbd_causes_of_copd_represented_in_this_module), label='COPD')
    }

    PARAMETERS = {
        'prob_mod_exacerb': Parameter(
            Types.LIST, 'probability of moderate exacerbation given lung function, for each lung function category. '),
        'prob_sev_exacerb': Parameter(
            Types.LIST, 'probability of severe exacerbation given lung function, for each lung function category.'),
        'prob_progress_to_next_cat': Parameter(
            Types.REAL,
            'probability of changing from a lower lung function category to a higher lung function category'),
        **{f'prob_will_die_sev_exacerbation_{age}': Parameter(
            Types.REAL, f'probability that a person {desc} will die of severe exacerbation ') for age, desc in (
            ('ge80', 'equal to or greater than 80 years'), ('7079', 'between 70 to 79 years'),
            ('6069', 'between 60 to 99 years'), ('5059', 'between 50 to 59 years'), ('4049', 'between 40 to 49 years'),
            ('3039', 'between 30 to 39 years'), ('lt30', 'less than 30 years'))},
        'eff_oxygen': Parameter(Types.REAL, 'the effect of oxygen on individuals with severe exacerbation '),
        'rel_risk_progress_per_higher_cat': Parameter(
            Types.REAL,
            'relative risk of progression to the next higher level of lung function for each higher level '),
        'rel_risk_tob': Parameter(Types.REAL, 'relative effect of tobacco on the rate of lung function progression'),
        'rel_risk_wood_burn_stove': Parameter(
            Types.REAL, 'relative risk of wood burn stove on the rate of lung function progression'),
        **{f'prob_{tob}_lung_func_{age}': Parameter(
            Types.LIST, f'probability of lung function categories in individuals aged {ages} {desc}')
           for tob, desc in (('not_tob', 'and do not smoke tobacco'), ('tob', 'who smoke tobacco'))
           for age, ages in (('15_39', '15-39'), ('40_59', '40-59'), ('gr59', '60+'))},

        # Age-related parameters
        'min_age_first_appt': Parameter(Types.INT, 'Minimum age for non-emergency COPD appointments'),
        'min_age_lung_function_assessment': Parameter(
            Types.INT, 'Minimum age for lung function assessment and progression'),
        'age_group_1_max': Parameter(Types.INT, 'Maximum age for age group 1 (young adults)'),
        'age_group_2_max': Parameter(Types.INT, 'Maximum age for age group 2 (middle-aged adults)'),
        'age_group_3_min': Parameter(Types.INT, 'Minimum age for age group 3 (older adults)'),

        # Time-related parameters
        'main_polling_frequency_months': Parameter(Types.INT, 'Frequency of COPD polling events in months'),
        'exacerbation_symptom_duration_days': Parameter(
            Types.INT, 'Duration of breathlessness symptoms during exacerbation in days'),
        'death_delay_days': Parameter(Types.INT, 'Days between severe exacerbation and potential death'),

        # Healthcare system parameters
        'beddays_severe_exacerbation': Parameter(
            Types.INT, 'Number of general bed days required for severe exacerbation'),
    }

    PROPERTIES = {
        'ch_lungfunction': Property(
            Types.CATEGORICAL, 'Lung function of the person.'
                               '0 for those under 15; on a 7-point scale for others, from 0 (Perfect) to 6 (End-Stage'
                               ' COPD).', categories=ch_lungfunction_cats, ordered=True,
        ),
        'ch_will_die_this_episode': Property(
            Types.BOOL, 'Whether this person will die during a current severe exacerbation'),
        'ch_has_inhaler': Property(Types.BOOL, 'Whether the person is currently using an inhaler'),
    }

    def __init__(self, name=None):
        super().__init__(name)
        self.models = None  # Will hold pointer to helper class containing models
        self.item_codes = None  # Will hold dict containing the item_codes for consumables needed in the HSI Events.

    def read_parameters(self, resourcefilepath: Optional[Path]=None):
        """ Read all parameters and define symptoms (if any)"""
        self.load_parameters_from_dataframe(read_csv_files(resourcefilepath / "ResourceFile_COPD",
                                                           files="parameter_values"))
        self.define_symptoms()

    def pre_initialise_population(self):
        """Things to do before processing the population:
         * Generate the models
         """
        self.models = CopdModels(self.parameters, self.rng)

    def initialise_population(self, population):
        """ Set initial values of properties values for all individuals"""
        df = population.props
        df.loc[df.is_alive, 'ch_lungfunction'] = self.models.init_lung_function(df.loc[df.is_alive])
        df.loc[df.is_alive, 'ch_will_die_this_episode'] = False
        df.loc[df.is_alive, 'ch_has_inhaler'] = False

    def initialise_simulation(self, sim):
        """ Get ready for simulation start:
         * Schedule the main polling event
         * Look-up item codes for consumables
        """
        sim.schedule_event(CopdPollEvent(self), sim.date)
        self.lookup_item_codes()

    def on_birth(self, mother_id, child_id):
        """ Initialise COPD properties for a newborn individual."""
        props = {
            'ch_lungfunction': self.models.at_birth_lungfunction(child_id),
            'ch_will_die_this_episode': False,
            'ch_has_inhaler': False
        }
        self.sim.population.props.loc[child_id, props.keys()] = props.values()

    def report_daly_values(self):
        """Return disability weight for alive persons, based on the current status of ch_lungfunction."""
        df = self.sim.population.props
        return df.loc[df.is_alive, 'ch_lungfunction'].map(self.models.disability_weight_given_lungfunction)

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of COPD for all individuals
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, 'ch_lungfunction', (4, 5, 6))
        return {'number_with_poor_ch_lungfunction': number_by_age_group_sex}

    def define_symptoms(self):
        """Define and register Symptoms"""
        self.sim.modules['SymptomManager'].register_symptom(
            Symptom('breathless_moderate'),
            Symptom.emergency('breathless_severe'),
        )

    def lookup_item_codes(self):
        """Look-up the item-codes for the consumables needed in the HSI Events for this module."""
        ic = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        self.item_codes = {
            'bronchodilater_inhaler': ic('Salbutamol Inhaler 100mcg/dose - 200 doses '),
            'oxygen': ic('Oxygen, 1000 liters, primarily with oxygen cylinders'),
            'aminophylline': ic('Aminophylline 100mg, tablets'),
            'amoxycillin': ic('Amoxycillin 250mg_1000_CMST'),
            'prednisolone': ic('Prednisolone 5mg_100_CMST'),
        }

    def do_logging(self):
        """Log current states."""
        df = self.sim.population.props
        counts = df.loc[df.is_alive].groupby(by=['sex', 'age_range', 'li_tob', 'ch_lungfunction']).size()
        logger.info(
            key='copd_prevalence',
            description='Proportion of alive persons in each COPD category currently (by age and sex)',
            data=flatten_multi_index_series_into_dict_for_logging(counts)
        )

    def _common_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        consumables_checker: ConsumablesChecker,
        facility_level: str,
    ):
        """What to do when a person presents at the generic first appt HSI
        with a symptom of `breathless_severe` or `breathless_moderate`.
        * Give the inhaler (if the person does not already have one)
        * Schedule the HSI for Treatment of the moderate and/or severe exacerbation.
        """
        if ('breathless_moderate' in symptoms) or ('breathless_severe' in symptoms):
            # Schedule an HSI event to give inhaler if patient does not already have one
            if not individual_properties["ch_has_inhaler"]:
                schedule_hsi_event(
                    HSI_Copd_InhalerDispensation(module=self, person_id=person_id, facility_level=facility_level),
                    topen=self.sim.date, priority=0)

            # Schedule treatment for moderate (to handle equipment) and severe cases
            for symptom, hsi_class in (('breathless_moderate', HSI_Copd_TreatmentOnModerateExacerbation),
                                       ('breathless_severe', HSI_Copd_TreatmentOnSevereExacerbation)):
                if symptom in symptoms:
                    schedule_hsi_event(hsi_class(module=self, person_id=person_id), topen=self.sim.date, priority=0)

    def do_at_generic_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        consumables_checker: ConsumablesChecker,
        facility_level: str,
        **kwargs,
    ) -> None:
        # Non-emergency appointments are only forwarded if the patient is over the minimum age threshold
        if individual_properties["age_years"] > self.parameters["min_age_first_appt"]:
            self._common_first_appt(person_id, individual_properties, symptoms, schedule_hsi_event,
                                    consumables_checker, facility_level)

    def do_at_generic_first_appt_emergency(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        consumables_checker: ConsumablesChecker,
        facility_level: str,
        **kwargs,
    ) -> None:
        self._common_first_appt(person_id, individual_properties, symptoms, schedule_hsi_event,
                                consumables_checker, facility_level)


class CopdModels:
    """Helper class containing the models needed for the Copd module."""

    def __init__(self, params, rng):
        self.params = params
        self.rng = rng

        def lungfunction_predictor(values):
            """Predictor for `ch_lungfunction` taking the given values for successive categories."""
            predictor = Predictor('ch_lungfunction')
            for cat, value in enumerate(values):
                predictor.when(cat, value)
            return predictor

        def age_predictor():
            """Predictor for `age_years` taking the probability of death given severe exacerbation for each age."""
            predictor = Predictor('age_years')
            for condition, age in (('>=80', 'ge80'), ('.between(70, 79)', '7079'), ('.between(60, 69)', '6069'),
                                   ('.between(50, 59)', '5059'), ('.between(40, 49)', '4049'),
                                   ('.between(30, 39)', '3039'), ('<30', 'lt30')):
                predictor.when(condition, self.params[f'prob_will_die_sev_exacerbation_{age}'])
            return predictor

        # The chance (in a 3-month period) of progressing to the next (greater) category of ch_lungfunction
        self.__Prob_Progress_LungFunction__ = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            self.params['prob_progress_to_next_cat'],
            lungfunction_predictor([self.params['rel_risk_progress_per_higher_cat'] ** i for i in range(6)]),
            Predictor('li_tob').when(True, self.params['rel_risk_tob']),
            Predictor('li_wood_burn_stove').when(True, self.params['rel_risk_wood_burn_stove'])
        )
        # The probability (in a 3-month period) of having a Moderate / Severe Exacerbation
        self.__Prob_ModerateExacerbation__ = LinearModel.multiplicative(
            lungfunction_predictor(self.params['prob_mod_exacerb'][:7]))
        self.__Prob_SevereExacerbation__ = LinearModel.multiplicative(
            lungfunction_predictor(self.params['prob_sev_exacerb'][:7]))

        self.__Prob_Will_Die_SevereExacerbation__ = LinearModel.multiplicative(age_predictor())
        self.__Prob_OxygenEffect_On_Mortality__ = LinearModel(
            LinearModelType.MULTIPLICATIVE, self.params['eff_oxygen'], age_predictor())

    def init_lung_function(self, df: pd.DataFrame) -> pd.Series:
        """Returns the values for ch_lungfunction for an initial population described in `df`
        """
        p = self.params
        age_groups = (
            ('15_39', df.age_years.between(p['min_age_lung_function_assessment'], p['age_group_1_max'])),
            ('40_59', df.age_years.between(p['age_group_1_max'] + 1, p['age_group_2_max'])),
            ('gr59', df.age_years >= p['age_group_3_min']),
        )

        # For those under the minimum assessment age, assign the category that would be given at birth
        cats = {idx: self.at_birth_lungfunction(idx)
                for idx in df.index[df.age_years < p['min_age_lung_function_assessment']]}

        # lung function categories for non-smokers and then smokers, in each age group
        for tob, is_tob in (('not_tob', ~df.li_tob), ('tob', df.li_tob)):
            for age, in_age_group in age_groups:
                idx = df.index[in_age_group & is_tob]
                cats.update(zip(idx, self.rng.choice(ch_lungfunction_cats, p=p[f'prob_{tob}_lung_func_{age}'],
                                                     size=len(idx))))

        return pd.Series(index=df.index, data=cats)

    def at_birth_lungfunction(self, person_id: int) -> int:
        """ Returns value for ch_lungfunction for the person at birth."""
        return 0

    def prob_livesaved_given_treatment(self, df: pd.DataFrame, oxygen: bool, aminophylline: bool):
        """ Returns the probability that a treatment prevents death during an exacerbation, according to the treatment
        provided (we're considering oxygen only as there is no evidence of a mortality benefits on aminophylline) """
        return self.__Prob_OxygenEffect_On_Mortality__.predict(df, self.rng) if oxygen else False

    @property
    def disability_weight_given_lungfunction(self) -> Dict:
        """ Returns `dict` with the mapping between a lung_function and a disability weight """
        return {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.02, 5: 0.2, 6: 0.4}

    def _who_will(self, model: LinearModel, df: pd.DataFrame) -> List:
        """Returns the indices (corresponding to the person_id) for whom the outcome of `model` occurs."""
        will = model.predict(df, self.rng, squeeze_single_row_output=False)
        return will[will].index.to_list()

    def will_progres_to_next_cat_of_lungfunction(self, df: pd.DataFrame) -> List:
        """Returns the indices (corresponding to the person_id) that will progress to the next category up of
         `ch_lungfunction`, based on the probability of progression in a 3-month period."""
        return self._who_will(self.__Prob_Progress_LungFunction__, df)

    def will_get_moderate_exacerbation(self, df: pd.DataFrame) -> List:
        """Returns the indices (corresponding to the person_id) that will have a Moderate Exacerbation, based on the
        probability of having a Severe Exacerbation in a 3-month period"""
        return self._who_will(self.__Prob_ModerateExacerbation__, df)

    def will_get_severe_exacerbation(self, df: pd.DataFrame) -> List:
        """Returns the indices (corresponding to the person_id) that will have a Severe Exacerbation, based on the
        probability of having a Severe Exacerbation in a 3-month period"""
        return self._who_will(self.__Prob_SevereExacerbation__, df)

    def will_die_given_severe_exacerbation(self, df: pd.DataFrame) -> bool:
        """Return bool indicating if a person will die due to a severe exacerbation.
        :param df: pandas dataframe """
        return self.__Prob_Will_Die_SevereExacerbation__.predict(df, self.rng)

    def eligible_to_progress_to_next_lung_function(self, df: pd.DataFrame) -> pd.Series:
        """ Returns a pd.Series with the same index as `df` and with value `True` where individuals are
        eligible to progress to the next level of ch_lungfunction (i.e., alive, aged above minimum assessment age,
        and not in the highest category already).
        :param df: an individual population dataframe """
        p = self.params
        return (
            df.is_alive & (df.age_years >= p['min_age_lung_function_assessment']) &
            (df['ch_lungfunction'] != ch_lungfunction_cats[-1])
        )


class CopdPollEvent(RegularEvent, PopulationScopeEventMixin):
    """An event that controls the COPD infection process and logs current states. It repeats every 3 months."""

    def __init__(self, module):
        super().__init__(module, frequency=pd.DateOffset(months=module.parameters['main_polling_frequency_months']))

    def apply(self, population):
        """
         * Progress persons to higher categories of ch_lungfunction
         * Schedules Exacerbation (Moderate / Severe) events.
         * Log current states.
        """
        df = population.props
        models = self.module.models

        # call a function to make individuals progress to a next higher lung function
        self.progress_to_next_lung_function(df)

        # Schedule Moderate and then Severe Exacerbations (persons can have a moderate and severe exacerbation in the
        # same 3-month period)
        for severe, will_get_exacerbation in ((False, models.will_get_moderate_exacerbation),
                                              (True, models.will_get_severe_exacerbation)):
            for idx in will_get_exacerbation(df.loc[df.is_alive]):
                self.sim.schedule_event(CopdExacerbationEvent(self.module, idx, severe=severe),
                                        self.gen_random_date_in_next_three_months())

        # Logging
        self.module.do_logging()

    def gen_random_date_in_next_three_months(self):
        """Returns a datetime for a day that is chosen randomly to be within the next polling period."""
        return random_date(self.sim.date, self.sim.date + pd.DateOffset(
            months=self.module.parameters['main_polling_frequency_months']), self.module.rng)

    @staticmethod
    def increment_category(ser: pd.Series) -> pd.Series:
        """Returns a pd.Series with same index as `ser` but with the categories shifted to next higher one."""
        new_codes = ser.cat.codes + 1
        ser.values[:] = new_codes
        return ser

    def progress_to_next_lung_function(self, df):
        """ make individuals progress to a next higher lung function """
        idx_will_progress_to_next_category = self.module.models.will_progres_to_next_cat_of_lungfunction(
            df.loc[self.module.models.eligible_to_progress_to_next_lung_function(df)])
        df.loc[idx_will_progress_to_next_category, 'ch_lungfunction'] = self.increment_category(
            df.loc[idx_will_progress_to_next_category, 'ch_lungfunction'])


class CopdExacerbationEvent(Event, IndividualScopeEventMixin):
    """An Exacerbation, which may be 'Severe' (severe=True) or 'Moderate' (severe=False).
     * A Moderate Exacerbation will not cause death but may cause non-emergency healthcare seeking;
     * A Severe Exacerbation may cause death and may cause emergency healthcare seeking.
    """

    def __init__(self, module, person_id, severe: bool = False):
        super().__init__(module, person_id=person_id)
        self.severe = severe

    def apply(self, person_id):
        df = self.sim.population.props
        if not df.at[person_id, 'is_alive']:
            return

        # Onset symptom (that will auto-resolve after the specified duration)
        self.sim.modules['SymptomManager'].change_symptom(
            person_id=person_id,
            symptom_string='breathless_severe' if self.severe else 'breathless_moderate',
            add_or_remove='+',
            disease_module=self.module,
            duration_in_days=self.module.parameters['exacerbation_symptom_duration_days'],
        )

        # Work out if the person will die of this severe exacerbation (if not treated). If they die, they die the next
        # day.
        if self.severe and self.module.models.will_die_given_severe_exacerbation(df.iloc[[person_id]]):
            df.at[person_id, "ch_will_die_this_episode"] = True
            self.sim.schedule_event(CopdDeath(self.module, person_id), self.sim.date +
                                    pd.DateOffset(days=self.module.parameters['death_delay_days']))


class CopdDeath(Event, IndividualScopeEventMixin):
    """This event will cause the person to die to 'COPD' if the person's property `ch_will_die_this_episode` is True.
    It is scheduled when a Severe Exacerbation is lethal, but can be cancelled if a subsequent treatment is successful.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        person = self.sim.population.props.loc[
            person_id, ['is_alive', 'age_years', 'ch_will_die_this_episode', 'ch_lungfunction']
        ]
        # Check if an individual should still die and, if so, cause the death
        if person.is_alive and person.ch_will_die_this_episode:
            self.sim.modules['Demography'].do_death(
                individual_id=person_id,
                cause=f'COPD_cat{person.ch_lungfunction}',
                originating_module=self.module,
            )


class HSI_Copd_InhalerDispensation(HSI_Event, IndividualScopeEventMixin):
    """HSI event for dispensing inhalers to indivduals without one
    first checking if inhlaer is available."""

    def __init__(self, module, person_id, facility_level: str = "0"):
        super().__init__(module, person_id=person_id)
        # There is only treatment ID for COPD;
        self.TREATMENT_ID = "Copd_Treatment"
        self.ACCEPTED_FACILITY_LEVEL = facility_level
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        if not df.at[person_id, 'is_alive']:
            return self.make_appt_footprint({})
        needs_inhaler = not df.at[person_id, "ch_has_inhaler"]
        if self.get_consumables({self.module.item_codes["bronchodilater_inhaler"]: 1}) and needs_inhaler:
            df.at[person_id, "ch_has_inhaler"] = True


class HSI_Copd_TreatmentOnModerateExacerbation(HSI_Event, IndividualScopeEventMixin):
    """HSI event for issuing treatment to individuals with moderate COPD exacerbation.
    This represents community-based care for non-severe breathlessness."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        self.TREATMENT_ID = "Copd_Treatment"
        self.ACCEPTED_FACILITY_LEVEL = "1a"
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})

    def apply(self, person_id, squeeze_factor):
        """Treatment for moderate COPD exacerbation - community-based care: give bronchodilator treatment if
        available."""
        self.add_equipment({'Incentive spirometers', 'Analyser, Blood Gas'})
        self.get_consumables({self.module.item_codes['bronchodilater_inhaler']: 1})


class HSI_Copd_TreatmentOnSevereExacerbation(HSI_Event, IndividualScopeEventMixin):
    """ HSI event for issuing treatment to all individuals with severe exacerbation. We first check the availability of
    oxygen at the default facility(1a). If no oxygen is found we refer individuals to the next higher level facility
    until either we find oxygen or we are at the highest facility level. Here facility levels are ["1a", "1b", "2"]"""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

        self.facility_levels_index = 0  # an index to facility levels
        self.all_facility_levels = ["1a", "1b", "2"]  # available facility levels

        self.TREATMENT_ID = "Copd_Treatment"
        self.ACCEPTED_FACILITY_LEVEL = self.all_facility_levels[self.facility_levels_index]
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})
        self.BEDDAYS_FOOTPRINT = (
            self.make_beddays_footprint({'general_bed': module.parameters['beddays_severe_exacerbation']}))

    def apply(self, person_id, squeeze_factor):
        """What to do when someone presents for care with an exacerbation.
         * Provide treatment: whatever is available at this facility at this time (no referral).
        """
        df = self.sim.population.props
        # Assume average 8L O2 for 2 days inpatient care
        if not self.get_consumables({self.module.item_codes['oxygen']: 23_040}):
            # refer to the next higher facility if the current facility has no oxygen
            self.facility_levels_index += 1
            if self.facility_levels_index >= len(self.all_facility_levels):
                return
            self.ACCEPTED_FACILITY_LEVEL = self.all_facility_levels[self.facility_levels_index]
            self.sim.modules['HealthSystem'].schedule_hsi_event(self, topen=self.sim.date, priority=0)

        else:
            # Give oxygen and AminoPhylline, if possible, ... and cancel death if the treatment is successful.
            # Aminophylline dose = 100mg 8hrly, assuming 600mg in 48 hours
            prob_treatment_success = self.module.models.prob_livesaved_given_treatment(
                df=df.iloc[[person_id]],
                oxygen=self.get_consumables({self.module.item_codes['oxygen']: 23_040}),
                aminophylline=self.get_consumables({self.module.item_codes['aminophylline']: 600})
            )

            # Equipment for severe COPD exacerbations
            self.add_equipment({
                'Oxygen cylinder, with regulator', 'Nasal Prongs', 'Drip stand', 'Infusion pump',
                'Incentive spirometers', 'Analyser, Blood Gas', 'Ambu bag, adult with mask', 'Postural Drainage Couch',
                'Resuscitator'
            })

            if prob_treatment_success:
                df.at[person_id, 'ch_will_die_this_episode'] = False
