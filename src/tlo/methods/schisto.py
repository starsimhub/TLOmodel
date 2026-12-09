from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from tlo import Date, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import flatten_multi_index_series_into_dict_for_logging, get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.methods import Metadata
from tlo.methods.causes import Cause
from tlo.methods.dxmanager import DxTest
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import read_csv_files

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# The general (not species-specific) parameters read from the 'parameter_values' sheet of the resource file
_GENERAL_PARAMETERS_IN_WORKBOOK = """
    delay_till_hsi_a_repeated delay_till_hsi_b_repeated rr_WASH calibration_scenario
    urine_filtration_sensitivity_lowWB urine_filtration_sensitivity_moderateWB urine_filtration_sensitivity_heavyWB
    urine_filtration_specificity_lowWB urine_filtration_specificity_moderateWB urine_filtration_specificity_heavyWB
    kato_katz_sensitivity_moderateWB kato_katz_specificity_moderateWB kato_katz_sensitivity_heavyWB
    kato_katz_specificity_heavyWB scaleup_WASH scaleup_WASH_start_year mda_coverage mda_target_group
    mda_frequency_months scaling_factor_baseline_risk baseline_risk background_gamma background_rel
    daly_weight_mild_schistosomiasis daly_weight_moderate_s_mansoni daly_weight_heavy_s_mansoni
    daly_weight_moderate_s_haematobium daly_weight_heavy_s_haematobium odds_ratio_health_seeking_schisto_heavy
    prob_referral_for_schisto_testing minimum_days_between_treatment_and_retesting kato_katz_sensitivity_lowWB kato_katz_specificity_lowWB
    urine_filtration_sensitivity_noneWB urine_filtration_specificity_noneWB single_district_calibration_number
    single_district_calibration_name single_district_calibration_region mda_schedule_month mda_schedule_day
    minimum_baseline_prevalence prevalence_lower_bound prevalence_upper_bound infant_min_age infant_max_age
    psac_min_age psac_max_age sac_min_age sac_max_age adults_min_age adults_max_age mda_execute single_district
    main_polling_frequency worm_maturation_period_months worm_death_check_frequency_years
    mda_appointment_window_months wash_scaleup_frequency_years recent_sanitation_window_years avg_weight_psac_kg
    avg_weight_sac_kg avg_weight_adult_kg
""".split()

# The species-specific parameters read from the 'parameter_values' sheet of the resource file
_SPECIES_PARAMETERS_IN_WORKBOOK = """
    R0 beta_PSAC beta_SAC beta_Adults worm_lifespan worms_fecundity heavy_intensity_threshold low_intensity_threshold
    heavy_intensity_threshold_PSAC PZQ_efficacy baseline_prevalence
""".split()

_INFECTED_STATUSES = ['Low-infection', 'Moderate-infection', 'Heavy-infection']
_SYMPTOMS = ['schisto_low', 'ss_sm_moderate', 'ss_sm_heavy', 'ss_sh_moderate', 'ss_sh_heavy']


class Schisto(Module, GenericFirstAppointmentsMixin):
    """Schistosomiasis module.
    Two species of worm that cause Schistosomiasis are modelled independently. Worms are acquired by persons via the
     environment. There is a delay between the acquisition of worms and the maturation to 'adults' worms; and a long
     period before the adult worms die. The number of worms in a person (whether a heavy-intensity infection or not)
     determines the symptoms they experience. These symptoms are associated with disability weights. There is no risk
     of death. Treatment can be provided to persons who present following the onset of symptoms. Mass Drug
     Administrations also give treatment to the general population, which clears any worm burden they have.

    N.B. Formal fitting has only been undertaken for: ('Blantyre', 'Chiradzulu', 'Mulanje', 'Nsanje', 'Nkhotakota',
    'Phalombe')."""

    INIT_DEPENDENCIES = {'Demography', 'SymptomManager'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthSystem', 'HealthBurden'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    CAUSES_OF_DEATH = {}

    CAUSES_OF_DISABILITY = {
        'Schistosomiasis': Cause(gbd_causes='Schistosomiasis', label='Schistosomiasis'),
    }

    module_prefix = 'ss'

    PROPERTIES = {
        'ss_diagnostic_pathway_pending': Property(Types.BOOL, 'Schisto testing or treatment is pending'),
        'ss_date_last_pzq_treatment': Property(Types.DATE, 'Date of last actual praziquantel treatment including MDA'),
        'ss_MDA_treatment_counter': Property(Types.INT,
                                                           'Counter for number of MDA treatments received '
                                                           'in logging interval')
    }

    PARAMETERS = {
        'minimum_days_between_treatment_and_retesting': Parameter(
            Types.INT, 'Minimum days after actual praziquantel treatment including MDA before testing again'),
        # these values do not vary between species
        'delay_till_hsi_a_repeated': Parameter(
            Types.REAL, 'Time till seeking healthcare again after not being sent to schisto test: start'),
        'delay_till_hsi_b_repeated': Parameter(
            Types.REAL, 'Time till seeking healthcare again after not being sent to schisto test: end'),
        'rr_WASH': Parameter(
            Types.REAL, 'proportional reduction in population susceptible to schistosoma infection with improved WASH'),
        'calibration_scenario': Parameter(Types.REAL, 'Scenario used to reset parameters to run calibration sims'),
        **{f'urine_filtration_{measure.lower()}_{level}WB': Parameter(
            Types.REAL, f'{measure} of UF in detecting {level} WB' if level != 'none' else
            {'Sensitivity': 'Sensitivity of urine filtration test for non-infected cases',
             'Specificity': 'Specificity of urine filtration test'}[measure])
           for measure in ('Sensitivity', 'Specificity') for level in ('none', 'low', 'moderate', 'heavy')},
        'kato_katz_sensitivity_lowWB': Parameter(Types.REAL, 'Sensitivity of Kato-Katz test for non-infected cases'),
        'kato_katz_sensitivity_moderateWB': Parameter(Types.REAL, 'Sensitivity of KK in detecting moderate WB'),
        'kato_katz_sensitivity_heavyWB': Parameter(Types.REAL, 'Sensitivity of KK in detecting heavy WB'),
        'kato_katz_specificity_lowWB': Parameter(Types.REAL, 'Sensitivity of Kato-Katz test for non-infected cases'),
        'kato_katz_specificity_moderateWB': Parameter(Types.REAL, 'Specificity of KK in detecting moderate WB'),
        'kato_katz_specificity_heavyWB': Parameter(Types.REAL, 'Specificity of KK in detecting moderate WB'),
        'scaleup_WASH': Parameter(Types.STRING,
                                  'Whether to scale-up WASH during simulation, pause fixes values at 2024 '
                                  'levels with no further improvement, continue allows historical trends to continue, '
                                  'scaleup switches everyone to having access to WASH'),
        'scaleup_WASH_start_year': Parameter(Types.INT, 'Start date to scale-up WASH, years after sim start date'),
        'mda_coverage': Parameter(Types.REAL, 'Coverage of future MDA activities, consistent across all'
                                              'target groups'),
        'mda_target_group': Parameter(Types.STRING,
                                      'Target group for future MDA activities, one of [PSAC_SAC, SAC, ALL]'),
        'mda_frequency_months': Parameter(Types.REAL, 'Number of months between MDA activities'),
        'scaling_factor_baseline_risk': Parameter(Types.REAL,
                                                  'scaling factor controls how the background risk of '
                                                  'infection is adjusted based on the deviation of current prevalence '
                                                  'from baseline prevalence'),
        'baseline_risk': Parameter(Types.REAL,
                                   'number of worms applied as a baseline risk across districts to prevent '
                                   'fadeout, number is scaled by scaling_factor_baseline_risk'),
        'background_gamma': Parameter(Types.REAL,
                                      'controls how fast the cushion shrinks as national prevalence falls; '
                                      'larger values (e.g. 2.5–3.0) make it disappear sooner'),
        'background_rel': Parameter(Types.REAL,
                                    'a small proportional cushion (1% at baseline) applied to the human '
                                    'reservoir; keeps early declines smooth without creating an artificial floor'),
        'daly_weight_mild_schistosomiasis': Parameter(
            Types.REAL, 'daly weight assigned to mild schistosomiasis, both species'),
        **{f'daly_weight_{level}_s_{species}': Parameter(Types.REAL, f'daly weight assigned to {level} S. {species}')
           for species in ('mansoni', 'haematobium') for level in ('moderate', 'heavy')},
        'MDA_coverage_historical': Parameter(
            Types.DATA_FRAME, 'Probability of getting PZQ in the MDA for PSAC, SAC and Adults in historic rounds'),
        'odds_ratio_health_seeking_schisto_heavy': Parameter(
            Types.REAL, 'Care-seeking odds ratio for heavy Schisto symptoms in children and adults'),
        'prob_referral_for_schisto_testing': Parameter(
            Types.REAL, 'Probability of testing referral per generic appointment with heavy Schisto symptoms'),
        'single_district_calibration_number': Parameter(
            Types.INT, 'District number for single district calibration runs'),
        'single_district_calibration_name': Parameter(
            Types.STRING, 'District name for single district calibration runs'),
        'single_district_calibration_region': Parameter(
            Types.STRING, 'District region for single district calibration runs'),
        'mda_schedule_month': Parameter(Types.INT, 'Month for scheduling MDA events'),
        'mda_schedule_day': Parameter(Types.INT, 'Day for scheduling MDA events'),
        'minimum_baseline_prevalence': Parameter(
            Types.REAL, 'Minimum baseline prevalence to prevent division by zero'),
        'prevalence_lower_bound': Parameter(Types.REAL, 'Lower bound for prevalence clamping'),
        'prevalence_upper_bound': Parameter(Types.REAL, 'Upper bound for prevalence clamping'),
        **{f'{group.lower()}_{m}_age': Parameter(Types.INT, f'{m.capitalize()}imum age for {group} group')
           for group in ('Infant', 'PSAC', 'SAC', 'Adults') for m in ('min', 'max')},
        'mda_execute': Parameter(Types.BOOL, 'Whether to execute MDA events'),
        'single_district': Parameter(Types.BOOL, 'Whether to run simulation for a single district only'),
        'main_polling_frequency': Parameter(Types.INT, 'Polling freq main schisto event in months'),
        'worm_maturation_period_months': Parameter(
            Types.INT, 'Time in months for juvenile worms to mature into adult worms'),
        'worm_death_check_frequency_years': Parameter(Types.INT, 'Frequency in years to check for worm deaths'),
        'mda_appointment_window_months': Parameter(
            Types.INT, 'Time window in months for MDA appointment scheduling'),
        'wash_scaleup_frequency_years': Parameter(Types.INT, 'Frequency in years to check and apply WASH scale-up'),
        'recent_sanitation_window_years': Parameter(
            Types.INT, 'Time window in years to consider sanitation acquisition as recent'),
        'avg_weight_psac_kg': Parameter(Types.REAL, 'Average weight in kg for PSAC age group for drug dosing'),
        'avg_weight_sac_kg': Parameter(Types.REAL, 'Average weight in kg for SAC age group for drug dosing'),
        'avg_weight_adult_kg': Parameter(Types.REAL, 'Average weight in kg for adults for drug dosing'),
    }

    def __init__(self, name=None):
        super().__init__(name)

        # Create pointer that will be to dict of disability weights
        self.disability_weights = None

        # Create pointer that will be to the item_code for praziquantel
        self.item_codes_for_consumables_required = dict()

        # Create the instances of `SchistoSpecies` that will represent the two species being considered
        self.species = {_name: SchistoSpecies(self, name=_name) for _name in ('mansoni', 'haematobium')}

        # Add properties and parameters declared by each species:
        for _spec in self.species.values():
            self.PROPERTIES.update(_spec.get_properties())
            self.PARAMETERS.update(_spec.get_parameters())

        # Property names for infection_status of all species
        self.cols_of_infection_status = [_spec.infection_status_property for _spec in self.species.values()]

        self.districts = None

        # create future mda strategy
        self.prognosed_mda = None

        # Age-group mapper will be created in read_parameters after parameters are loaded
        self.age_group_mapper = None

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Read parameters and register symptoms."""

        # Define districts that this module will operate in:
        self.districts = self.sim.modules['Demography'].districts  # <- all districts

        # Load parameters
        workbook = read_csv_files(Path(resourcefilepath) / 'ResourceFile_Schisto', files=None)
        self.parameters = self._load_parameters_from_workbook(workbook)

        # Create age-group mapper now that parameters are loaded
        s = pd.Series(index=range(1 + int(self.parameters['adults_max_age'])), data='object')
        for name, (low_limit, heavy_limit) in self._get_age_groups().items():
            if name != 'All':
                s.loc[(s.index >= low_limit) & (s.index <= heavy_limit)] = name
        self.age_group_mapper = s.to_dict()

        # check WASH scaleup specified correctly
        assert self.parameters['scaleup_WASH'] in ['pause', 'continue', 'scaleup']

        # load species-specific parameters
        for _spec in self.species.values():
            self.parameters.update(_spec.load_parameters_from_workbook(workbook))

        assert 0.0 <= self.parameters['prob_referral_for_schisto_testing'] <= 1.0
        assert self.parameters['odds_ratio_health_seeking_schisto_heavy'] >= 0.0
        assert self.parameters['minimum_days_between_treatment_and_retesting'] >= 0

        # Register symptoms
        self._register_symptoms()

        # create container for logging person-days infected
        index = pd.MultiIndex.from_product(
            [
                ['mansoni', 'haematobium'],  # species
                ['Infant', 'PSAC', 'SAC', 'Adults'],  # age_group
                _INFECTED_STATUSES,  # infection_level
                self.districts  # district
            ],
            names=['species', 'age_group', 'infection_level', 'district']
        )
        self.log_person_days = pd.DataFrame(0, index=index, columns=['person_days']).sort_index()

    def pre_initialise_population(self):
        """Do things before generating the population (but after read_parameters and any parameter updating)."""

        # Save species-specific parameter in each `SchistoSpecies` helper, copying from this module (we have to do
        # this step because the module may have updated the parameters).
        for _spec in self.species.values():
            _spec.update_parameters_from_schisto_module()

    def initialise_population(self, population):
        """Set the property values for the initial population."""

        df = population.props
        p = self.parameters
        df.loc[df.is_alive, 'ss_MDA_treatment_counter'] = 0
        df.loc[df.is_alive, 'ss_diagnostic_pathway_pending'] = False
        df.loc[df.is_alive, 'ss_date_last_pzq_treatment'] = pd.NaT

        # reset all to one district if doing calibration or test runs
        # choose district based on parameter (in Malawi, default Zomba district 19) as it has ~10% prev of both species
        if p['single_district']:
            for col, value in (('district_num_of_residence', int(p['single_district_calibration_number'])),
                               ('district_of_residence', p['single_district_calibration_name']),
                               ('region_of_residence', p['single_district_calibration_region'])):
                df[col] = pd.Categorical([value] * len(df), categories=df[col].cat.categories)

        for _spec in self.species.values():
            _spec.initialise_population(population)

    def initialise_simulation(self, sim):
        """Get ready for simulation start."""
        p = self.parameters
        # Look-up DALY weights
        if 'HealthBurden' in self.sim.modules:
            self.disability_weights = self._get_disability_weight()

        # Look-up item codes for Praziquantel
        self.item_code_for_praziquantel = self._get_item_code_for_praziquantel(MDA=False)
        self.item_code_for_praziquantel_MDA = self._get_item_code_for_praziquantel(MDA=True)

        # define the Dx tests and consumables required
        self._get_consumables_for_dx()

        # schedule regular events
        sim.schedule_event(SchistoMatureJuvenileWormsEvent(self),
                           sim.date + pd.DateOffset(months=p['worm_maturation_period_months']))
        sim.schedule_event(SchistoWormDeathEvent(self),
                           sim.date + pd.DateOffset(years=p['worm_death_check_frequency_years']))

        # Initialise the simulation for each species
        for _spec in self.species.values():
            _spec.initialise_simulation(sim)

        # Schedule the logging event, annual, by district, age-group
        sim.schedule_event(SchistoLoggingEvent(self), sim.date + pd.DateOffset(years=1))
        sim.schedule_event(SchistoPersonDaysLoggingEvent(self), sim.date)

        # NB. Availability of PZQ for MDA is not over-ridden: the MDA consumable is optional in the HSI so it will
        # always run.

        # Schedule MDA events
        if p['mda_execute']:
            # update future mda strategy from default values
            self.prognosed_mda = self._create_mda_strategy()
            self._schedule_mda_events()

        # schedule WASH scale-up
        sim.schedule_event(SchistoWashScaleUp(self),
                           sim.date + pd.DateOffset(years=p['wash_scaleup_frequency_years']))

    def on_birth(self, mother_id, child_id):
        """Initialise our properties for a newborn individual.
        All children are born without an infection, even if the mother is infected.

        :param mother_id: the ID for the mother for this child
        :param child_id: the new child
        """
        df = self.sim.population.props
        df.at[child_id, 'ss_diagnostic_pathway_pending'] = False
        df.at[child_id, 'ss_date_last_pzq_treatment'] = pd.NaT
        df.at[child_id, 'ss_MDA_treatment_counter'] = 0

        # WASH in action, update property li_unimproved_sanitation=False for all new births
        if (self.parameters['scaleup_WASH'] == 'scaleup') and (
                self.sim.date >= Date(int(self.parameters['scaleup_WASH_start_year']), 1, 1)):
            for col in ('li_unimproved_sanitation', 'li_no_clean_drinking_water', 'li_no_access_handwashing'):
                df.at[child_id, col] = False

        for _spec in self.species.values():
            # this assigns infection_status, aggregate_worm_burden, harbouring_rate, susceptibility
            # if li_unimproved_sanitation=False, child susceptibility determined on current prop susceptible in district
            _spec.on_birth(mother_id, child_id)

    def report_daly_values(self):
        """Report the daly values, as the sum of the disability weight associated with each symptom caused by this
        module."""

        # Get the total weights for all those that have symptoms caused by this module.
        symptoms_being_caused = self.sim.modules['SymptomManager'].caused_by(self)

        def get_total_disability_weight(list_of_symptoms: list) -> float:
            """Returns the maximum disability weight from the list of schisto symptoms
            this avoids having unreasonably heavy DW if co-infected with heavy mansoni+haem infections """
            if not list_of_symptoms:
                return 0.0
            return max((self.disability_weights.get(symptom, 0.0) for symptom in list_of_symptoms), default=0.0)

        disability_weights_for_each_person_with_symptoms = pd.Series(symptoms_being_caused).apply(
            get_total_disability_weight)

        # Return pd.Series that includes entries for all alive persons (filling 0.0 where they do not have any symptoms)
        df = self.sim.population.props
        return pd.Series(index=df.index[df.is_alive], data=0.0).add(
            disability_weights_for_each_person_with_symptoms, fill_value=0.0)

    def report_summary_stats(self):
        """Returns disease numbers by sex, age, species, and infection status."""
        return {
            f'number_with_any_infection_with_{spec_name}': get_counts_by_sex_and_age_group(
                self.sim.population.props,
                property=spec_obj.infection_status_property,
                targets=('Low-infection', 'High-infection')
            )
            for spec_name, spec_obj in self.species.items()
        }


    def do_effect_of_treatment(self, person_id: Union[int, Sequence[int]], mda=False) -> None:
        """Do the effects of a treatment administered to a person or persons. This can be called for a person who is
        infected and receiving treatment following a diagnosis, or for a person who is receiving treatment as part of a
         Mass Drug Administration. The burden and effects of any species are alleviated by a successful treatment."""

        p = self.parameters
        df = self.sim.population.props

        # Ensure person_id is treated as an iterable (e.g., list) even if it's a single integer
        if isinstance(person_id, int):
            person_id = [person_id]

        # Record actual drug provision, whether through routine care or MDA.
        df.loc[person_id, 'ss_date_last_pzq_treatment'] = self.sim.date

        # Record the treatment
        if mda:
            df.loc[person_id, 'ss_MDA_treatment_counter'] += 1

        # Update properties after PZQ treatment
        for spec_prefix in [_spec.prefix for _spec in self.species.values()]:
            pzq_efficacy = p[f'{spec_prefix}_PZQ_efficacy']
            worm_burden_col = f'{self.module_prefix}_{spec_prefix}_aggregate_worm_burden'

            # reduce the worm burden
            df.loc[person_id, worm_burden_col] = (
                (df.loc[person_id, worm_burden_col] * (1 - pzq_efficacy)).clip(lower=0).round().astype(int))

            self.update_infection_symptoms(df, worm_burden_col, f'{self.module_prefix}_{spec_prefix}')

    def _load_parameters_from_workbook(self, workbook) -> dict:
        """Load parameters from ResourceFile (loaded by pd.read_excel as `workbook`) that are general (i.e., not
        specific to a particular species)."""

        # HSI and treatment params:
        param_list = workbook['parameter_values'].set_index("parameter_name")['value']

        def cast_param(v: str):
            """Try to cast a string value to the appropriate native type (int, float or bool).
            Return: the original value is not a string or if casting fails."""
            if not isinstance(v, str):
                return v
            s_lower = v.strip().lower()
            if s_lower in ("true", "false"):  # intended to be a bool
                return s_lower == "true"
            if s_lower.lstrip("+-").isdigit():  # intended to be an int (handles + / -)
                return int(s_lower)
            try:  # intended to be a float
                return float(s_lower)
            except ValueError:
                return v  # return original value if casting to float fails

        # parameters are all converted to strings if any strings are present
        parameters = {_param_name: cast_param(param_list[_param_name])
                      for _param_name in _GENERAL_PARAMETERS_IN_WORKBOOK}

        # MDA coverage - historic (this is updated now with the EPSEN data), with the upper limit clipped
        historical_mda = workbook['ESPEN_MDA'].set_index(['District', 'Year'])[
            ['EpiCov_PSAC', 'EpiCov_SAC', 'EpiCov_Adults']]
        historical_mda.columns = historical_mda.columns.str.replace('EpiCov_', '')
        parameters['MDA_coverage_historical'] = historical_mda.astype(float).clip(upper=0.99)

        return parameters

    def _get_age_groups(self) -> dict:
        """Create age groups dictionary from parameters."""
        p = self.parameters
        return {
            **{name: (int(p[f'{name.lower()}_min_age']), int(p[f'{name.lower()}_max_age']))
               for name in ('Infant', 'PSAC', 'SAC', 'Adults')},
            'All': (int(p['infant_min_age']), int(p['adults_max_age']))
        }

    def _create_mda_strategy(self) -> pd.DataFrame:
        """ this uses the parameters set in the module to create a pd.DataFrame that contains the MDA strategy for
        future MDA activities. This will take effect the year after the last entry in
        parameters['MDA_coverage_historical']"""

        params = self.parameters
        coverage = params['mda_coverage']
        target = params['mda_target_group']

        # Create a new DataFrame with districts and schedule, with columns initialised to zero
        prognosed_mda = pd.DataFrame(index=pd.MultiIndex.from_product(
            [self.districts, [params['mda_frequency_months']]], names=['District', 'Frequency_months']))
        prognosed_mda[['PSAC', 'SAC', 'Adults']] = 0

        # Define the updates based on the target
        updates = {
            'PSAC_SAC': {'PSAC': coverage, 'SAC': coverage, 'Adults': 0},
            'SAC': {'SAC': coverage, 'PSAC': 0, 'Adults': 0},
            'ALL': {'PSAC': coverage, 'SAC': coverage, 'Adults': coverage},
        }

        # Get the appropriate update based on the target
        if target in updates:
            prognosed_mda.update(pd.DataFrame([updates[target]], index=prognosed_mda.index))

        return prognosed_mda

    def _register_symptoms(self) -> None:
        """Register the symptoms with the `SymptomManager`. Light and moderate infections are assumed not to cause
        significant disability and so do not prompt healthcare seeking; heavy ones use their own odds ratio."""

        # Declare symptoms that this module will cause and which are not included in the generic symptoms:
        p = self.parameters
        sm = self.sim.modules['SymptomManager']
        sm.register_symptom(
            Symptom(name='schisto_low',
                    no_healthcareseeking_in_children=True,
                    no_healthcareseeking_in_adults=True)
        )
        for name in _SYMPTOMS[1:]:
            if name.endswith('_heavy'):
                odds_ratio = p['odds_ratio_health_seeking_schisto_heavy']
                sm.register_symptom(Symptom(name=name, odds_ratio_health_seeking_in_children=odds_ratio,
                                            odds_ratio_health_seeking_in_adults=odds_ratio))
            else:
                sm.register_symptom(Symptom(name=name, no_healthcareseeking_in_children=True,
                                            no_healthcareseeking_in_adults=True))

    def _get_disability_weight(self) -> dict:
        """Return dict containing the disability weight (value) of each symptom (key)."""
        p = self.parameters
        return {
            "schisto_low": p['daly_weight_mild_schistosomiasis'],
            "ss_sm_moderate": p['daly_weight_moderate_s_mansoni'],
            "ss_sm_heavy": p['daly_weight_heavy_s_mansoni'],
            "ss_sh_moderate": p['daly_weight_moderate_s_haematobium'],
            "ss_sh_heavy": p['daly_weight_heavy_s_haematobium'],
        }

    def _get_item_code_for_praziquantel(self, MDA=False) -> int:
        """Look-up the item code for Praziquantel (the same item is currently used for MDA and for treatment)"""
        # todo donated PZQ not currently in consumables availability sheet: for MDA, this would be
        #  get_item_code_from_item_name("Praziquantel, 600 mg (donated)")
        return self.sim.modules['HealthSystem'].get_item_code_from_item_name("Praziquantel 600mg_1000_CMST")

    def calculate_praziquantel_dosage(self, person_id):
        age = self.sim.population.props.at[person_id, "age_years"]

        # Dosing based on age group
        # 40mg per kg, as single dose (MSTG)
        # in children <4 years, 20mg/kg
        p = self.parameters
        if age <= p['psac_max_age']:
            dose = 20 * p['avg_weight_psac_kg']
        elif age >= p['sac_min_age'] and age <= p['sac_max_age']:
            dose = 40 * p['avg_weight_sac_kg']
        else:  # adults
            dose = 40 * p['avg_weight_adult_kg']

        return int(dose)

    def _get_consumables_for_dx(self):
        p = self.parameters
        hs = self.sim.modules["HealthSystem"]
        item_codes = self.item_codes_for_consumables_required

        # diagnostic test consumables
        for key, item_name in (
            ('malachite_stain', "Malachite green oxalate"),
            ('iodine_stain', "Iodine strong 10% solution_500ml_CMST"),
            ('microscope_slide', "Microscope slides-frosted end(Tropical packaging)_50_CMST"),
            ('filter_paper', "Paper filter Whatman no.1 size 10cm_100_CMST"),
        ):
            item_codes[key] = hs.get_item_code_from_item_name(item_name)

        # KATO-KATZ TEST (for S. mansoni) and URINE FILTRATION (for S. haematobium)
        for test, species, param_prefix, first_optional_item, levels in (
            ('KK', 'sm', 'kato_katz', 'malachite_stain', (
                ('lowWB', 'lowWB', ["Non-infected", "Low-infection"]),
                ('moderateWB', 'moderateWB', ["Moderate-infection"]),
                ('heavyWB', 'heavyWB', ["Heavy-infection"]))),
            ('UF', 'sh', 'urine_filtration', 'filter_paper', (
                ('noWB', 'noneWB', ["Non-infected"]),
                ('lowWB', 'lowWB', ["Low-infection"]),
                ('moderateWB', 'moderateWB', ["Moderate-infection"]),
                ('heavyWB', 'heavyWB', ["Heavy-infection"]))),
        ):
            for test_suffix, param_suffix, target_categories in levels:
                hs.dx_manager.register_dx_test(**{f'{test}_schisto_test_{test_suffix}': DxTest(
                    property=f'ss_{species}_infection_status',
                    target_categories=target_categories,
                    sensitivity=p[f'{param_prefix}_sensitivity_{param_suffix}'],
                    specificity=p[f'{param_prefix}_specificity_{param_suffix}'],
                    item_codes={item_codes['microscope_slide']: 2},
                    optional_item_codes=[item_codes[first_optional_item], item_codes['iodine_stain']]
                )})

    def _schedule_mda_events(self) -> None:
        """Schedule MDA events, historical and prognosed."""
        p = self.parameters

        def schedule(district, cov, months_between_repeats, year):
            assert district in self.sim.modules['Demography'].districts, f'District {district} is not recognised.'
            self.sim.schedule_event(
                SchistoMDAEvent(self, district=district, coverage=cov.to_dict(),
                                months_between_repeats=months_between_repeats),
                Date(year=year, month=int(p['mda_schedule_month']), day=int(p['mda_schedule_day']))
            )

        # Schedule the  MDA that have occurred, in each district and in each year:
        for (district, year), cov in p['MDA_coverage_historical'].iterrows():
            schedule(district, cov, None, year)

        # Schedule the first occurrence of a future MDA in each district. It will occur after the last historical MDA.
        # The event that will schedule further instances of itself.
        year_first_simulated_mda = p['MDA_coverage_historical'].reset_index().Year.max() + 1

        for (district, frequency_in_months), cov in self.prognosed_mda.iterrows():
            schedule(district, cov, frequency_in_months if frequency_in_months > 0 else None, year_first_simulated_mda)

    def get_infection_status(self, age, aggregate_worm_burden, species_prefix):
        """Find the correct infection intensity status given the age and aggregate worm burden """

        params = self.species['mansoni' if species_prefix == 'ss_sm' else 'haematobium'].params
        p = self.parameters

        status = pd.Series("Non-infected", index=age.index, dtype="object")

        heavy_group = ((age <= p["psac_max_age"]) & (aggregate_worm_burden >=
            params["heavy_intensity_threshold_PSAC"])) | (aggregate_worm_burden >= params["heavy_intensity_threshold"])
        moderate_group = ~heavy_group & (aggregate_worm_burden >= params["low_intensity_threshold"])
        low_group = (aggregate_worm_burden < params["low_intensity_threshold"]) & (aggregate_worm_burden > 0)

        # assign status
        status[heavy_group] = "Heavy-infection"
        status[moderate_group] = "Moderate-infection"
        status[low_group] = "Low-infection"

        # same index as the original DataFrame
        return pd.Series(status)

    def update_infection_symptoms(self, df: pd.DataFrame, species_column_aggregate: str, species_prefix: str) -> None:

        correct_status = self.get_infection_status(df['age_years'], df[species_column_aggregate], species_prefix)
        original_status = df[f"{species_prefix}_infection_status"]
        is_alive = df['is_alive']
        symptom_manager = self.sim.modules['SymptomManager']

        # Clear symptoms for newly non-infected
        newly_non_infected = (correct_status == 'Non-infected') & (original_status != 'Non-infected') & is_alive
        if newly_non_infected.any():
            symptom_manager.change_symptom(person_id=df.index[newly_non_infected], symptom_string=_SYMPTOMS,
                                           add_or_remove='-', disease_module=self)

        # Filter those with changed infection status and alive, excluding non-infected
        changed_mask = (correct_status != original_status) & (correct_status != 'Non-infected') & is_alive

        if changed_mask.any():
            changed_idx = df.index[changed_mask]

            # Map infection status to symptom string
            symptom_map = {
                'Low-infection': "schisto_low",
                'Moderate-infection': f"{species_prefix}_moderate",
                'Heavy-infection': f"{species_prefix}_heavy"
            }

            # Batch remove old symptoms (for those previously infected) and then batch add new symptoms (for those
            # newly infected / reinfected); symptoms are processed in the order in which they first occur.
            for statuses, add_or_remove in ((original_status[changed_idx], '-'), (correct_status[changed_idx], '+')):
                symptoms = statuses.astype(object).map(symptom_map).to_numpy()
                for symptom in pd.unique(symptoms[pd.notnull(symptoms)]):
                    symptom_manager.change_symptom(person_id=changed_idx[symptoms == symptom].tolist(),
                                                   symptom_string=symptom, add_or_remove=add_or_remove,
                                                   disease_module=self)

        # Update infection status column
        # this can sometimes return an object due to mixed types, eg string and None
        df[f"{species_prefix}_infection_status"] = pd.Categorical(correct_status,
                                                              dtype=df[f"{species_prefix}_infection_status"].dtype)

    def is_within_post_treatment_retesting_interval(self, person_id: int) -> bool:
        """Whether recent praziquantel provision rules out another diagnostic test."""
        last_treatment = self.sim.population.props.at[person_id, 'ss_date_last_pzq_treatment']
        return (pd.notna(last_treatment) and self.sim.date < last_treatment + pd.Timedelta(
            days=self.parameters['minimum_days_between_treatment_and_retesting']))

    def do_at_generic_first_appt(
        self,
        person_id: int,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        # Do when person presents to the GenericFirstAppt.
        # If the person has certain set of symptoms, refer to HSI for testing.
        # don't include low /moderate infection as symptoms likely very mild
        set_of_symptoms_indicative_of_schisto = {'ss_sm_heavy', 'ss_sh_heavy'}

        if (set_of_symptoms_indicative_of_schisto.intersection(symptoms)
                and not self.sim.population.props.at[person_id, 'ss_diagnostic_pathway_pending']
                and not self.is_within_post_treatment_retesting_interval(person_id)
                and self.rng.random_sample() < self.parameters['prob_referral_for_schisto_testing']):
            event = HSI_Schisto_TestingFollowingSymptoms(module=self, person_id=person_id)
            # Set before scheduling: immediate rejection can invoke never_ran().
            self.sim.population.props.at[person_id, 'ss_diagnostic_pathway_pending'] = True
            schedule_hsi_event(event, priority=0, topen=self.sim.date)

    def select_test(self, person_id):
        """ choose the most likely test administered given the prevalent symptoms
        of this person"""
        persons_symptoms = self.sim.modules["SymptomManager"].has_what(person_id)
        return 'urine_filtration_test' if {'ss_sh_moderate', 'ss_sh_heavy'} & set(persons_symptoms) else 'kato-katz'

    def reduce_susceptibility(self, df, species_column):
        """
        Updates individual susceptibility to Schistosoma species following changes in WASH-related attributes,
        either through enhanced lifestyle interventions or WASH scale-up in the schisto module.

        Individuals newly gaining access to WASH experience a 40% reduction in susceptibility,
        such that 40% of them are no longer considered susceptible to schistosomiasis.
        """
        p = self.parameters

        # Find the individuals currently susceptible to species, who had no sanitation before, and recently acquired
        # sanitation
        recent_sanitation = df['li_date_acquire_improved_sanitation'] >= (
            self.sim.date - pd.DateOffset(years=p['recent_sanitation_window_years']))
        susceptible_no_sanitation = df.index[(df[species_column] == 1) & df['li_unimproved_sanitation'] &
                                             recent_sanitation]

        # Calculate the number to be reduced
        n_to_reduce = int(p['rr_WASH'] * len(susceptible_no_sanitation))

        if n_to_reduce > 0:
            selected_change_susceptibility = self.rng.choice(susceptible_no_sanitation, size=n_to_reduce,
                                                             replace=False)
            df.loc[selected_change_susceptibility, species_column] = 0


class SchistoSpecies:
    """Helper Class to hold the information specific to a particular species (either S. mansoni or S. haematobium)."""

    def __init__(self, schisto_module, name):
        self.schisto_module = schisto_module
        assert name in ('mansoni', 'haematobium')
        self.name = name.lower()

        # Store prefix for this species
        self.prefix = 's' + self.name[0]

        # Store parameters specific to this species (for ease of access)
        self.params = dict()

    def get_parameters(self):
        """The species-specific parameters for this species."""
        params = {
            'R0': Parameter(Types.REAL, 'R0 of species'),
            'beta_PSAC': Parameter(Types.REAL, 'Contact/exposure rate of PSAC'),
            'beta_SAC': Parameter(Types.REAL, 'Contact/exposure rate of SAC'),
            'beta_Adults': Parameter(Types.REAL, 'Contact/exposure rate of Adults'),
            'worms_fecundity': Parameter(Types.REAL, 'Fecundity parameter, driving density-dependent reproduction'),
            'worm_lifespan': Parameter(Types.REAL, 'Lifespan of the worm in human host given in years'),
            'heavy_intensity_threshold': Parameter(Types.REAL,
                                                   'Threshold of worm burden indicating heavy intensity infection'),
            'low_intensity_threshold': Parameter(Types.REAL,
                                                 'Threshold of worm burden indicating low intensity infection'),
            'heavy_intensity_threshold_PSAC': Parameter(Types.REAL,
                                                        'Worm burden threshold for heavy intensity infection in PSAC'),
            'PZQ_efficacy': Parameter(Types.REAL, 'Efficacy of praziquantel in reducing worm burden'),
            'baseline_prevalence': Parameter(Types.REAL, 'Baseline prevalence of species across all districts in 2010'),
            'mean_worm_burden2010': Parameter(Types.DATA_FRAME,
                                              'Mean worm burden per infected person per district in 2010'),
            'prevalence_2010': Parameter(Types.DATA_FRAME, 'Prevalence per district in 2010'),
            'prop_susceptible': Parameter(Types.DATA_FRAME,
                                          'Proportion of population in each district susceptible to schisto infection'),
            'gamma_alpha': Parameter(Types.DATA_FRAME, 'Parameter alpha for Gamma distribution for harbouring rates'),
        }
        return {self._prefix_species_parameter(k): v for k, v in params.items()}

    def get_properties(self):
        """The species-specific properties for this species."""
        properties = {
            'infection_status': Property(
                Types.CATEGORICAL, 'Current status of schistosomiasis infection for this species',
                categories=['Non-infected'] + _INFECTED_STATUSES),
            'aggregate_worm_burden': Property(Types.INT, 'Number of mature worms of this species in the individual'),
            'juvenile_worm_burden': Property(Types.INT, 'Number of juvenile worms of this species in the individual'),
            'juvenile_worm_infection_date': Property(Types.DATE, 'Date at which infection with juvenile worms occurred'),
            'susceptibility': Property(Types.INT, 'Binary value 0,1 denoting whether person is susceptible or not'),
            'harbouring_rate': Property(
                Types.REAL, 'Rate of harbouring new worms of this species (Poisson), drawn from gamma distribution'),
        }
        return {self.prefix_species_property(k): v for k, v in properties.items()}

    def prefix_species_property(self, generic_property_name: str) -> str:
        """Add the prefix to a `generic_property_name` to get the name of the species-specific property for this
        species."""
        return f"{self.schisto_module.module_prefix}_{self.prefix}_{generic_property_name}"

    def _prefix_species_parameter(self, generic_parameter_name: str) -> str:
        """Add the prefix to a `generic_parameter_name` to get the name of the species-specific parameter for this
        species."""
        return f"{self.prefix}_{generic_parameter_name}"

    @property
    def infection_status_property(self):
        """Return the property that identifies the infection_status of the person with respect to this species."""
        return self.prefix_species_property('infection_status')

    def load_parameters_from_workbook(self, workbook) -> dict:
        """Load parameters from ResourceFile (loaded by pd.read_excel as `workbook`) that are specific to this
        species."""

        # Natural history params
        param_list = workbook['parameter_values'].set_index("parameter_name")['value']
        parameters = {_param_name: float(param_list[f'{_param_name}_{self.name}'])
                      for _param_name in _SPECIES_PARAMETERS_IN_WORKBOOK}

        # Baseline reservoir size and other district-related params (R0, proportion susceptible)
        schisto_initial_reservoir = workbook[f'LatestData_{self.name}'].set_index("District")
        for param, column in (('mean_worm_burden2010', 'mean_worm_burden2022'),
                              ('prevalence_2010', 'mean_prevalence2010'),
                              ('gamma_alpha', 'gamma_alpha'),
                              ('prop_susceptible', 'prop_susceptible')):
            parameters[param] = schisto_initial_reservoir[column]

        return {self._prefix_species_parameter(k): v for k, v in parameters.items()}

    def initialise_population(self, population):
        """Set species-specific property values for the initial population."""

        df = population.props
        prop = self.prefix_species_property

        # assign aggregate_worm_burden (zero for everyone initially)
        df.loc[df.is_alive, prop('aggregate_worm_burden')] = 0
        df.loc[df.is_alive, prop('juvenile_worm_burden')] = 0
        df.loc[df.is_alive, prop('juvenile_worm_infection_date')] = pd.NaT
        df.loc[df.is_alive, prop('infection_status')] = 'Non-infected'

        # assign a harbouring rate
        self._assign_initial_properties(population)

        # assign initial worm burden
        self._assign_initial_worm_burden(population)

        # update infection status and symptoms
        self.schisto_module.update_infection_symptoms(df, prop('aggregate_worm_burden'), f'ss_{self.prefix}')

    def initialise_simulation(self, sim):
        """Schedule the WormBurdenEvent for this species. (A recurring instance of this event will be scheduled for
        each species independently.)"""
        sim.schedule_event(
            SchistoInfectionWormBurdenEvent(module=self.schisto_module, species=self),
            sim.date + DateOffset(months=self.schisto_module.parameters['main_polling_frequency'])
        )

    def on_birth(self, mother_id, child_id):
        """Initialise the species-specific properties for a newborn individual.
        :param mother_id: the ID for the mother for this child
        :param child_id: the new child"""

        df = self.schisto_module.sim.population.props
        prop = self.prefix_species_property
        params = self.params
        rng = self.schisto_module.rng

        # Assign the default for a newly born child
        df.at[child_id, prop('infection_status')] = 'Non-infected'
        df.at[child_id, prop('aggregate_worm_burden')] = 0
        df.at[child_id, prop('juvenile_worm_burden')] = 0
        df.at[child_id, prop('juvenile_worm_infection_date')] = pd.NaT

        # Generate the harbouring rate depending on a district of residence.
        district = df.at[child_id, 'district_of_residence']
        df.at[child_id, prop('harbouring_rate')] = rng.gamma(params['gamma_alpha'][district], size=1)

        # Determine if individual should be susceptible to each species: the base susceptibility depends on the
        # child's district, and is reduced if the child has access to improved sanitation
        susceptibility_probability = params['prop_susceptible'][district]
        if not df.at[child_id, 'li_unimproved_sanitation']:
            susceptibility_probability = susceptibility_probability * self.schisto_module.parameters['rr_WASH']

        # Draw from Bernoulli to determine susceptibility
        df.at[child_id, prop('susceptibility')] = 1 if rng.random_sample() < susceptibility_probability else 0

    def update_parameters_from_schisto_module(self) -> None:
        """Update the internally-held parameters from the `Schisto` module that are specific to this species."""
        self.params = {
            k[len(self.prefix) + 1:] if k.startswith(f"{self.prefix}_") else k: v
            for k, v in self.schisto_module.parameters.items() if k.startswith(self.prefix)
        }

    def _assign_initial_properties(self, population) -> None:
        """Assign a harbouring rate and susceptibility to every individual in the initial population
        (based on their district of residence)."""
        df = population.props
        prop = self.prefix_species_property
        params = self.params
        rng = self.schisto_module.rng

        for district in self.schisto_module.districts:
            district_mask = df['district_of_residence'] == district

            # HARBOURING RATE
            df.loc[district_mask, prop('harbouring_rate')] = rng.gamma(params['gamma_alpha'][district],
                                                                       size=district_mask.sum())

            # SUSCEPTIBILITY
            # the total number needed to fill the proportion susceptible in district
            n_susceptible = int(np.ceil(params['prop_susceptible'][district] * district_mask.sum()))

            # Assign susceptibility=1 to people selected from those with li_unimproved_sanitation=True
            no_sanitation = df.index[district_mask & df['li_unimproved_sanitation']]
            n_no_sanitation = min(n_susceptible, len(no_sanitation))
            df.loc[rng.choice(no_sanitation, size=n_no_sanitation, replace=False), prop('susceptibility')] = 1

            # Select additional people from those with li_unimproved_sanitation=False if needed
            n_susceptible_remaining = n_susceptible - n_no_sanitation
            if n_susceptible_remaining > 0:
                with_sanitation = df.index[district_mask & ~df['li_unimproved_sanitation']]
                susceptible_additional_idx = rng.choice(with_sanitation, size=n_susceptible_remaining, replace=False)
                df.loc[susceptible_additional_idx, prop('susceptibility')] = 1

    def _assign_initial_worm_burden(self, population) -> None:
        """Assign initial distribution of worms to each person (based on district and age-group)."""
        df = population.props
        prop = self.prefix_species_property
        params = self.params  # these are species-specific
        rng = self.schisto_module.rng
        age_groups = self.schisto_module._get_age_groups()

        for district in self.schisto_module.districts:
            in_district = df['district_of_residence'] == district
            in_the_district = df.index[in_district]

            # get reservoir in district
            reservoir = int(len(in_the_district) * params['mean_worm_burden2010'][district])

            # Determine a 'contact rate' for each person
            contact_and_susceptibility = df.loc[in_the_district, prop('susceptibility')]
            for age_group in ['PSAC', 'SAC', 'Adults']:
                age_range = age_groups[age_group]
                in_the_district_and_age_group = df.index[in_district &
                                                         (df['age_years'].between(age_range[0], age_range[1]))]
                contact_and_susceptibility.loc[in_the_district_and_age_group] *= params[f"beta_{age_group}"]

            if len(in_the_district):
                harbouring_rates = df.loc[in_the_district, prop('harbouring_rate')].values
                rates = np.multiply(harbouring_rates, contact_and_susceptibility)

                # Distribute a worm burden among persons, according to their 'contact rate'
                if (reservoir > 0) and (rates.sum() > 0):
                    chosen = rng.choice(in_the_district, reservoir, p=rates / rates.sum())
                    unique, counts = np.unique(chosen, return_counts=True)
                    df[prop('aggregate_worm_burden')].update(pd.Series(dict(zip(unique, counts))))

    def log_infection_status(self) -> None:
        """Log the number of persons in each infection status for this species,
        by age-group, infection level and district."""

        df = self.schisto_module.sim.population.props
        age_grp = df.loc[df.is_alive, 'age_years'].map(self.schisto_module.age_group_mapper)

        data = df.query('is_alive').groupby(
            by=[df[self.infection_status_property], df['district_of_residence'], age_grp], observed=False).size()
        data.index.rename('infection_status', level=0, inplace=True)

        logger.info(
            key=f'infection_status_{self.name}',
            data=flatten_multi_index_series_into_dict_for_logging(data),
            description='Counts of infection status with this species by age-group and district.'
        )

    def log_mean_worm_burden(self) -> None:
        """Log the mean worm burden across the population for this species, by age-group and district."""

        df = self.schisto_module.sim.population.props
        col = self.prefix_species_property('aggregate_worm_burden')

        data = (
            df[['age_years', 'district_of_residence', col]].loc[df.is_alive]
            .assign(age_group=df.loc[df.is_alive, 'age_years'].map(self.schisto_module.age_group_mapper))
            .groupby(['district_of_residence', 'age_group'], observed=False)[col]
            .mean()
        )
        overall_mean = df.loc[df.is_alive].groupby('district_of_residence')[col].mean()

        for key, _data in (('by_age', data), ('by_district', overall_mean)):
            logger.info(
                key=f'mean_worm_burden_{key}_{self.name}',
                data=flatten_multi_index_series_into_dict_for_logging(_data),
                description='Mean worm burden of this species by age-group and district.'
            )


class SchistoInfectionWormBurdenEvent(RegularEvent, PopulationScopeEventMixin):
    """A recurring event that causes infection of people with this species.
     * Determines who becomes infected using worm burden and reservoir of infectious material.
    """

    def __init__(self, module: Module, species: SchistoSpecies):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(months=p['main_polling_frequency']))
        self.species = species

    def apply(self, population):
        df = population.props
        params = self.species.params
        p = self.module.parameters
        rng = self.module.rng
        # prop calls the property starting with the prefix species property, i.e. ss_sm or ss_sh
        prop = self.species.prefix_species_property

        # --------------------- get exposure rates for each age-group ---------------------

        # betas (exposure rates) are fixed for each age-group
        # exposure rates determine contribution to transmission and acquisition risk
        betas = [params['beta_PSAC'], params['beta_SAC'], params['beta_Adults']]
        # R0 is district-specific and fixed
        R0 = params['R0']

        where = df.is_alive
        age_group = pd.cut(df.loc[where, 'age_years'],
                           [0, p['psac_max_age'], p['sac_max_age'], p['adults_max_age']],
                           labels=['PSAC', 'SAC', 'Adults'],
                           include_lowest=True)
        age_group = age_group.astype('category')  # Convert to a categorical type for memory efficiency
        age_group.name = 'age_group'

        beta_by_age_group = pd.Series(betas, index=['PSAC', 'SAC', 'Adults'])
        beta_by_age_group.index.name = 'age_group'

        # --------------------- get the size of reservoir per district ---------------------
        # returns the mean worm burden and the total worm burden by age and district
        mean_count_burden_district_age_group = \
            df[[prop('aggregate_worm_burden'), 'district_of_residence']].loc[where].groupby(
                [df.loc[where, 'district_of_residence'], age_group], observed=False
            )[prop('aggregate_worm_burden')].agg(['mean', 'size'])

        # get population size by district
        district_count = df[where].groupby('district_of_residence').size()

        # mean worm burden by age multiplied by exposure rates of each age-gp
        beta_contribution_to_reservoir = mean_count_burden_district_age_group['mean'] * beta_by_age_group
        # weighted mean of the worm burden, considering the size of each age-gp in district
        to_get_weighted_mean = mean_count_burden_district_age_group['size'] / district_count

        # weighted mean worm burden * exposure rates -> age-specific contribution to reservoir
        age_worm_burden = beta_contribution_to_reservoir * to_get_weighted_mean
        # sum all contributions to district reservoir of infection
        reservoir = age_worm_burden.groupby(['district_of_residence'], observed=False).sum()

        # --------------------- reservoir-stage background (prevalence-based, fading) ---------------------
        prevalence_now = (df.loc[where, prop('aggregate_worm_burden')] > 0).mean()  # prevalence (Bool True/# entries)

        # Clamp to safe bounds
        baseline_prevalence = max(params['baseline_prevalence'],
                                  p['minimum_baseline_prevalence'])  # fixed reference prevalence
        prevalence_now = min(max(prevalence_now, p['prevalence_lower_bound']), p['prevalence_upper_bound'])

        # Scale in [0,1]: 1 at baseline; → 0 as national prevalence → 0
        scale = min(1.0, (prevalence_now / baseline_prevalence) ** p['background_gamma'])

        # Apply proportional background; disappears as scale→0 (no hard floor)
        reservoir *= (1.0 + p['background_rel'] * scale)

        # --------------------- harbouring new worms ---------------------

        # the harbouring rates are randomly assigned to each individual
        # using a gamma distribution to reflect clustering of worms in high-risk people
        # this is not age-specific
        contact_rates = age_group.map(beta_by_age_group).astype(float)
        # multiply by susceptibility
        contact_rates = contact_rates * df.loc[where, prop('susceptibility')]

        harbouring_rates = df.loc[where, prop('harbouring_rate')]
        rates = harbouring_rates * contact_rates
        worms_total = reservoir * R0

        draw_worms = pd.Series(
            rng.poisson(
                (
                    df.loc[where, 'district_of_residence']
                    .map(worms_total)
                    .astype(float)  # Ensure compatibility for multiplication
                    * rates
                ).fillna(0.0)
            ),
            index=df.index[where]
        )

        # density dependent establishment of new worms
        # establishment of new worms dependent on number of worms currently in host * worm fecundity
        # limits numbers of worms harboured by each individual
        established = rng.random_sample(size=sum(where)) < np.exp(
            df.loc[where, prop('aggregate_worm_burden')] * -params['worms_fecundity'])
        to_establish = draw_worms[(draw_worms > 0) & established].to_dict()

        df.loc[to_establish.keys(), prop('juvenile_worm_burden')] = pd.Series(to_establish)
        df.loc[to_establish.keys(), prop('juvenile_worm_infection_date')] = self.sim.date


class SchistoMatureJuvenileWormsEvent(RegularEvent, PopulationScopeEventMixin):
    """A recurring event that:
     * Matures the juvenile worms into adult worms
     """
    def __init__(self, module):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(months=p['worm_maturation_period_months']))

    def apply(self, population):
        """For each species: moves the juveniles worms into the aggregate_worm_burden property, indicating that they
        are now mature and will contribute to the disability threshold, then clears the column containing juvenile
        worm numbers ready for next infection event."""
        df = population.props
        p = self.module.parameters

        for spec in self.module.species.values():
            prop = spec.prefix_species_property
            # all new juvenile infections will have same infection date
            if (df[prop('juvenile_worm_infection_date')] <= self.sim.date -
                    pd.DateOffset(months=p['worm_maturation_period_months'])).any():
                df[prop('aggregate_worm_burden')] += df[prop('juvenile_worm_burden')]

                # Set 'juvenile' column to zeros and clear the infection date
                df[prop('juvenile_worm_burden')] = 0
                df[prop('juvenile_worm_infection_date')] = pd.NaT

                self.module.update_infection_symptoms(df, prop('aggregate_worm_burden'), f'ss_{spec.prefix}')


class SchistoWormDeathEvent(RegularEvent, PopulationScopeEventMixin):
    """A recurring event that:
     * Kills any adult worms according to species-specific lifespan
     """

    def __init__(self, module):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(years=p['worm_death_check_frequency_years']))

    def apply(self, population):
        """For each species: kills a proportion of adult worms and updates symptoms based on new infection intensity
        (clearing symptoms only if person is now non-infected)."""
        df = population.props

        for spec in self.module.species.values():
            col = spec.prefix_species_property('aggregate_worm_burden')
            decay_fraction = 1 - 1 / spec.params['worm_lifespan']
            df[col] = (df[col] * decay_fraction).clip(lower=0).round().astype(int)
            self.module.update_infection_symptoms(df, col, f'ss_{spec.prefix}')


class SchistoMDAEvent(Event, PopulationScopeEventMixin):
    """Mass-Drug administration scheduled for the population. This event schedules the occurrence of the
    individual-level HSIs for the administration of drugs to each individual.
    :param district: The district in which the MDA occurs.
    :param coverage: A dictionary of the form {<age_group>: <coverage>}, where <age_group> is one of ('PSAC', 'SAC',
     'Adults').
    :params months_between_repeat: The number of months between repeated occurrences of this event. (None for no
     repeats)."""

    def __init__(self, module: Module, district: str, coverage: dict, months_between_repeats: Optional[int]):
        super().__init__(module)
        assert isinstance(module, Schisto)

        self.district = district
        self.coverage = coverage
        self.months_between_repeats = months_between_repeats

    def apply(self, population):
        """ Represents the occurence of an MDA, in a particular year and district, which achieves a particular coverage
         (by age-group).
         * Schedules the MDA HSI for each person that is reached in the MDA.
         * Schedules the recurrence of this event, if the MDA is to be repeated in the future."""

        # Determine who receives the MDA
        age_included = [key for key, value in self.coverage.items() if value != 0]
        idx_to_receive_mda = []
        for age_group, cov in self.coverage.items():
            idx_to_receive_mda.extend(
                self._select_recipients(district=self.district, age_group=age_group, coverage=cov))

        # Schedule the MDA HSI. This HSI will do the work for all the `person_id`s in `idx_to_receive_mda`, but
        # the HSI's argument `person_id` is attached only to the one of these people. This is to avoid the inefficiency
        # of multiple individual HSI being created that do the same thing and occur on the same day and in the same
        # facility. The limitation is that if this person dies then no one gets the HSI.
        # This is discussed in https://github.com/UCL/TLOmodel/issues/531
        if idx_to_receive_mda:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=HSI_Schisto_MDA(
                    self.module,
                    person_id=idx_to_receive_mda[0],
                    beneficiaries_ids=idx_to_receive_mda,
                    age_group_included=age_included,
                ),
                topen=self.sim.date,
                tclose=self.sim.date + pd.DateOffset(months=self.module.parameters['mda_appointment_window_months']),
                priority=2
                # A long time-window of operation and a low priority is used for this MDA Appointment, to represent
                # that the MDA would not take a priority over other appointments.
            )

        # Schedule the recurrence of this event, if the MDA is to be repeated in the future.
        if self.months_between_repeats is not None:
            self.sim.schedule_event(self, self.sim.date + pd.DateOffset(months=self.months_between_repeats))

    def _select_recipients(self, district, age_group, coverage) -> list:
        """Determine persons to receive MDA, based on a specified target age-group and coverage."""

        assert 0.0 <= coverage <= 1.0, f'Value of coverage {coverage} is out of bounds.'
        assert age_group in ('PSAC', 'SAC', 'Adults')

        df = self.sim.population.props
        age_range = self.module._get_age_groups()[age_group]  # returns a tuple (a,b) a <= age_group <= b

        eligible = df.index[
            df['is_alive']
            & (df['district_of_residence'] == district)
            & df['age_years'].between(age_range[0], age_range[1])
        ]

        return eligible[self.module.rng.random_sample(len(eligible)) < coverage].to_list()


class SchistoWashScaleUp(RegularEvent, PopulationScopeEventMixin):
    """
    This has two functions:
    *1 update the susceptibility of individuals if their WASH properties have changed
    *2 change WASH properties if scale-up WASH scenario is implemented

    When WASH is implemented, two processes will occur:
    *1 scale the proportion of the population susceptible to schisto infection
    assuming that WASH reduces individual risk of infection by 0.6
    *2 increase the proportion of the population who have access to
    sanitation and clean drinking water

    Event is initially scheduled by initialise_simulation on specified date
    """

    def __init__(self, module):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(years=p['wash_scaleup_frequency_years']))

    def apply(self, population):
        df = population.props
        p = self.module.parameters

        if (p['scaleup_WASH'] == 'scaleup') & (self.sim.date.year == p['scaleup_WASH_start_year']):
            # scale-up properties related to WASH: set the properties to False for everyone
            for col in ('li_unimproved_sanitation', 'li_no_clean_drinking_water', 'li_no_access_handwashing'):
                df[col] = False
            for col in ('li_date_acquire_improved_sanitation', 'li_date_acquire_access_handwashing',
                        'li_date_acquire_clean_drinking_water'):
                df[col] = self.sim.date

        # wash improvements being paused
        if (p['scaleup_WASH'] == 'pause') & (self.sim.date.year >= p['scaleup_WASH_start_year']):
            for param in ('r_improved_sanitation', 'r_clean_drinking_water', 'r_access_handwashing'):
                self.sim.modules['Lifestyle'].parameters[param] = 0

        # access to WASH constantly changing through lifestyle module
        # need to reduce proportion susceptible by 60% for both species (mansoni, then haematobium)
        for spec in self.module.species.values():
            self.module.reduce_susceptibility(df, species_column=spec.prefix_species_property('susceptibility'))


class HSI_Schisto_TestingFollowingSymptoms(HSI_Event, IndividualScopeEventMixin):
    """This is a Health System Interaction Event for a person with symptoms who has been referred from the FirstAppt
    for testing at the clinic."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Schisto)

        self.TREATMENT_ID = 'Schisto_Test'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'LabParasit': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'
        self._num_occurrences = 0

    def apply(self, person_id, squeeze_factor):
        self._num_occurrences += 1

        df = self.sim.population.props
        params = self.module.parameters
        df.at[person_id, 'ss_diagnostic_pathway_pending'] = False
        # MDA or another treatment may have occurred while this test was queued.
        if self.module.is_within_post_treatment_retesting_interval(person_id):
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()

        # select and perform the appropriate diagnostic test: the test used depends on the worm burden
        test = self.module.select_test(person_id)
        if test == 'urine_filtration_test':
            dx_test = {
                'Non-infected': "UF_schisto_test_noWB",
                'Low-infection': "UF_schisto_test_lowWB",
                'Moderate-infection': "UF_schisto_test_moderateWB",
            }.get(df.at[person_id, 'ss_sh_infection_status'], "UF_schisto_test_heavyWB")

        # otherwise perform Kato-Katz
        elif test == 'kato-katz':
            dx_test = {
                'Non-infected': "KK_schisto_test_lowWB",
                'Low-infection': "KK_schisto_test_lowWB",
                'Moderate-infection': "KK_schisto_test_moderateWB",
            }.get(df.at[person_id, 'ss_sm_infection_status'], "KK_schisto_test_heavyWB")

        else:
            dx_test = None
            logger.warning(key="message", data="Schisto test type requested unidentified")

        test_result = None if dx_test is None else self.sim.modules["HealthSystem"].dx_manager.run_dx_test(
            dx_tests_to_run=dx_test, hsi_event=self)

        # add equipment
        if test_result is not None:
            self.add_equipment({'Ordinary Microscope'})

            if test_result:
                df.at[person_id, 'ss_diagnostic_pathway_pending'] = True
                self.module.sim.modules['HealthSystem'].schedule_hsi_event(
                    HSI_Schisto_TreatmentFollowingDiagnosis(module=self.module, person_id=person_id),
                    topen=self.sim.date,
                    tclose=None,
                    priority=0
                )

        # if test not available, second testing appt is scheduled
        else:
            # The person will not test now. If this is the "first attempt", re-schedule this HSI to occur after a delay,
            if self._num_occurrences <= 1:
                df.at[person_id, 'ss_diagnostic_pathway_pending'] = True
                next_occurence = self.sim.date + pd.DateOffset(days=int(
                    self.module.rng.uniform(params['delay_till_hsi_a_repeated'], params['delay_till_hsi_b_repeated'])
                ))
                self.module.sim.modules['HealthSystem'].schedule_hsi_event(
                    self, topen=next_occurence, tclose=None, priority=0)
            # set blank lab appt footprint as test did not happen
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

    def never_ran(self):
        self.sim.population.props.at[self.target, 'ss_diagnostic_pathway_pending'] = False


class HSI_Schisto_TreatmentFollowingDiagnosis(HSI_Event, IndividualScopeEventMixin):
    """This is a Health System Interaction Event for a person being provided with PZQ treatment after having been
    diagnosed."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Schisto)

        under_5 = self.sim.population.props.at[person_id, 'age_years'] <= 5
        self.TREATMENT_ID = 'Schisto_Treatment'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Under5OPD' if under_5 else 'Over5OPD': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'

    def apply(self, person_id, squeeze_factor):
        """Do the treatment for this person."""
        self.sim.population.props.at[person_id, 'ss_diagnostic_pathway_pending'] = False
        # Do not dispense again if MDA treated this person while treatment was queued.
        if self.module.is_within_post_treatment_retesting_interval(person_id):
            return self.sim.modules['HealthSystem'].get_blank_appt_footprint()
        dosage = self.module.calculate_praziquantel_dosage(person_id)

        if self.get_consumables(item_codes={self.module.item_code_for_praziquantel: dosage}):
            self.module.do_effect_of_treatment(person_id=person_id, mda=False)

    def never_ran(self):
        self.sim.population.props.at[self.target, 'ss_diagnostic_pathway_pending'] = False


class HSI_Schisto_MDA(HSI_Event, IndividualScopeEventMixin):
    """This is a Health System Interaction Event for providing one or more persons with PZQ as part of a Mass Drug
    Administration (MDA). Note that the `person_id` declared as the `target` of this `HSI_Event` is only one of the
    beneficiaries. This is in, effect, a "batch job" of individual HSI being handled within one HSI, for the sake of
    computational efficiency.

    This is repeated for each district every time MDA is scheduled, allowing variable coverage by district each year
    """

    def __init__(self, module, person_id, beneficiaries_ids: Optional[Sequence] = None,
                 age_group_included: Optional[Sequence] = None):

        super().__init__(module, person_id=person_id)
        assert isinstance(module, Schisto)
        self.beneficiaries_ids = beneficiaries_ids
        self.age_group_included = age_group_included

        self.TREATMENT_ID = 'Schisto_MDA'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({
            'ConWithDCSA': len(beneficiaries_ids) * 0.5 if beneficiaries_ids else 0.5})
        self.ACCEPTED_FACILITY_LEVEL = '0'

    def apply(self, person_id, squeeze_factor):
        """Provide the treatment to the beneficiaries of this HSI."""

        # Find which of the beneficiaries are still alive
        beneficiaries_still_alive = list(set(self.beneficiaries_ids).intersection(
            self.sim.population.props.index[self.sim.population.props.is_alive]
        ))

        # Calculate total dosage required for all beneficiaries still alive: if MDA includes adults, use average dose
        # for adults for all beneficiaries; otherwise (SAC/PSAC), use average dose for SAC for all beneficiaries.
        # (using total_dosage = sum(self.module.calculate_praziquantel_dosage(pid) for pid in beneficiaries_still_alive)
        # is very slow)
        avg_weight = self.module.parameters['avg_weight_adult_kg' if 'Adults' in self.age_group_included
                                            else 'avg_weight_sac_kg']
        total_dosage = 40 * avg_weight * len(beneficiaries_still_alive)

        # Let the key consumable be "optional" in order that provision of the treatment is NOT conditional on the drugs
        # being available.This is because we expect that special planning would be undertaken in order to ensure the
        # availability of the drugs on the day(s) when the MDA is planned.
        if self.get_consumables(optional_item_codes={self.module.item_code_for_praziquantel_MDA: total_dosage}):
            self.module.do_effect_of_treatment(person_id=beneficiaries_still_alive, mda=True)

        # Return the update appointment that reflects the actual number of beneficiaries.
        return self.make_appt_footprint({'ConWithDCSA': len(beneficiaries_still_alive) * 0.5})


class SchistoPersonDaysLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """This is a regular event (every day) that logs the person-days infected """
        super().__init__(module, frequency=DateOffset(days=1))
        assert isinstance(module, Schisto)

    def apply(self, population):
        """
        Log the numbers of people infected with any species of schisto and heavy-burden infections
        sum these in SchistoLoggingEvent each year to get person-years infected
        """

        df = self.sim.population.props
        age_groups = df['age_years'].map(self.module.age_group_mapper)

        # For each species, count the persons alive by infection status, age-group and district, and add these
        # counts to the log_person_days DataFrame
        for species, prefix in (('haematobium', 'sh'), ('mansoni', 'sm')):
            status = df[f"ss_{prefix}_infection_status"]
            mask = df.is_alive & status.isin(_INFECTED_STATUSES)
            counts = pd.Series(
                1, index=pd.MultiIndex.from_arrays([
                    np.full(mask.sum(), species), age_groups[mask], status[mask].astype(str),
                    df.loc[mask, 'district_of_residence'].astype(str)
                ])
            ).groupby(level=[0, 1, 2, 3]).sum()
            log = self.module.log_person_days
            log['person_days'] += counts.reindex(log.index, fill_value=0).to_numpy()


class SchistoLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """This is a regular event (every year) that causes the logging for each species."""
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))
        assert isinstance(module, Schisto)

    def apply(self, population):
        """
        Call `log_infection_status` (and, optionally, 'log_mean_worm_burden') for each species, and log MDA episodes,
        person-days of infection, numbers infected and WASH properties.
        """
        for _spec in self.module.species.values():
            _spec.log_infection_status()

        # PZQ MDA episodes (this is logging MDA only)
        df = population.props

        logger.info(
            key='schisto_mda_episodes',
            data={'mda_episodes': df['ss_MDA_treatment_counter'].sum()},
            description='Counts of mda occurring in timeperiod'
        )

        mda_by_district = df.groupby('district_of_residence', observed=False).agg({'ss_MDA_treatment_counter': 'sum'})
        logger.info(
            key='schisto_mda_episodes_by_district',
            data={'mda_episodes_district': mda_by_district.to_dict()},
            description='Counts of mda occurring in timeperiod by district'
        )

        # reset the counter
        df['ss_MDA_treatment_counter'] = 0

        # PERSON-DAYS OF INFECTION
        # log person-days of infection by low, moderate and heavy for all, SAC and PSAC separately
        logger.info(
            key='Schisto_person_days_infected',
            data=flatten_multi_index_series_into_dict_for_logging(self.module.log_person_days['person_days']),
            description='Counts of person-days infected by species'
        )
        # Reset the daily counts for the next month
        self.module.log_person_days.loc[:, 'person_days'] = 0

        # NUMBERS INFECTED (any infection, heavy-intensity infections, and all alive), by district and age-group
        age_grp = df['age_years'].map(self.module.age_group_mapper)
        alive_mask = df['is_alive']

        def count_by_district_and_age_group(mask):
            counts = df[mask].groupby(by=['district_of_residence', age_grp], observed=False).size()
            counts.index.rename(['district_of_residence', 'age_group'], inplace=True)
            return counts

        infected = count_by_district_and_age_group(alive_mask & (
            (df['ss_sm_infection_status'] != 'Non-infected') | (df['ss_sh_infection_status'] != 'Non-infected')))
        heavy_infected = count_by_district_and_age_group(alive_mask & (
            (df['ss_sm_infection_status'] == 'Heavy-infection') | (df['ss_sh_infection_status'] == 'Heavy-infection')))
        alive = count_by_district_and_age_group(alive_mask)

        for key, description, data_key, data in (
            ('number_infected_any_species', 'Counts of infection status by age-group and district.',
             'number_infected', infected),
            ('number_heavy_infected_any_species', 'Counts of heavy infection status by age-group and district.',
             'number_heavy_infected', heavy_infected),
            ('number_in_subgroup', 'Counts of infection status with this species by age-group and district.',
             'number_alive', alive),
        ):
            logger.info(key=key, description=description,
                        data={data_key: flatten_multi_index_series_into_dict_for_logging(data)})

        # WASH properties: proportion of persons alive with each property, overall and by district
        wash_properties = ('unimproved_sanitation', 'no_access_handwashing', 'no_clean_drinking_water')
        logger.info(
            key='Schisto_wash_properties',
            data={name: sum(df[f'li_{name}'] & df.is_alive) / sum(df.is_alive) if sum(df.is_alive) else 0
                  for name in wash_properties},
            description='Proportion of population with each wash-related property'
        )

        def calculate_wash_proportion(group, property_column):
            """Calculate the proportion of any property for people who are alive"""
            total_alive = group['is_alive'].sum()
            return (group[property_column] * group['is_alive']).sum() / total_alive if total_alive > 0 else 0

        logger.info(
            key='Schisto_wash_properties_by_district',
            data={f'{name}_district': df.groupby('district_of_residence').apply(
                calculate_wash_proportion, property_column=f'li_{name}').to_dict() for name in wash_properties},
            description='Proportion of population with each wash-related property by district'
        )
