"""
Shared structure for the staged cancer disease modules (bladder, breast, oesophageal, other adult and prostate cancer).

Each of these modules represents a cancer with an ordered set of stages (stored in a categorical property
``<prefix>_status`` with first category ``'none'``), and follows the same pattern:

* At initialisation, a proportion of the population is assigned to each stage, given symptoms, diagnosed, treated and
  put on palliative care (if in the last stage).
* A regular polling event moves persons through the stages (with a reduced rate of progression for those that
  received treatment in their current stage), causes symptom onset, and causes deaths for those in the last stage.
* Persons presenting with symptoms are investigated; those diagnosed start treatment (or palliative care if in the
  last stage). Treated persons have regular post-treatment checks and start palliative care if they progress to the
  last stage.
* Disability weights are reported according to stage and treatment status, and summary statistics are logged.

The classes here hold the common logic, configured by class attributes on the concrete classes defined in each
disease module. They are mixins (not subclasses of ``Module`` or ``HSI_Event``) so that the tools that discover
``Module`` and ``HSI_Event`` subclasses in ``tlo.methods`` only find the concrete classes in each disease module. Each
concrete module class must also be given references to its event and HSI classes (see ``CancerModuleMixin``).

NB. Everything here is written so that the sequence of random draws, the scheduling of events and the logged output
are the same as when each module implemented this logic separately.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Union

import pandas as pd

from tlo import DateOffset, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods.cancer_consumables import get_consumable_item_codes_cancers
from tlo.methods.demography import InstantaneousDeath
from tlo.methods.dxmanager import DxTest
from tlo.methods.symptommanager import Symptom
from tlo.util import read_csv_files

if TYPE_CHECKING:
    from pathlib import Path

    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

# Default values given to the properties of the cancer modules, by type of property
_DEFAULT_VALUE_BY_TYPE = {Types.CATEGORICAL: 'none', Types.DATE: pd.NaT, Types.BOOL: False}


def alias(attribute: str, key: Optional[str] = None) -> property:
    """Returns a property that gives access to `self.<attribute>` (or `self.<attribute>[key]`) under another name. This
    is used to retain the (module-specific) names of attributes that are now held in common containers."""
    if key is None:
        return property(lambda self: getattr(self, attribute), lambda self, value: setattr(self, attribute, value))
    return property(lambda self: getattr(self, attribute).get(key),
                    lambda self, value: getattr(self, attribute).__setitem__(key, value))


def stage_predictor(property_name: str, conditions: List[tuple]) -> Predictor:
    """Returns a Predictor on the (categorical) `property_name` with one mutually-exclusive and (all together)
    exhaustive condition for each (category, value) pair in `conditions`, in the order given."""
    predictor = Predictor(property_name, conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
    for category, value in conditions:
        predictor.when(category, value)
    return predictor


class CancerModuleMixin:
    """Mixin providing the common logic of the staged cancer modules. It must precede ``Module`` in the bases of the
    concrete module class, e.g. ``class BladderCancer(CancerModuleMixin, Module, GenericFirstAppointmentsMixin)``.

    The concrete class must define ``PARAMETERS``, ``PROPERTIES`` (including ``<PREFIX>_status`` and the date
    properties), ``CAUSES_OF_DEATH`` and the configuration attributes below; it must also define the methods
    ``_lm_init_any_stage``, ``_build_progression_lms`` and ``_build_onset_lms``, and set the event/HSI class attributes
    (``MainPollingEvent``, ``LoggingEvent``, ``HSI_StartTreatment``, ``HSI_PostTreatmentCheck``,
    ``HSI_PalliativeCare``) and ``INVESTIGATIONS`` (a dict of {symptom: HSI class}, in the order they are checked).

    A configuration value that is given as a string is the name of a parameter; otherwise it is the value itself.
    """

    # Prefix of the names of the properties of the module (e.g. 'bc' for 'bc_status')
    PREFIX: str
    # Name of the property storing the stage at which the treatment was given
    STAGE_TREATED_PROPERTY_SUFFIX = 'stage_at_which_treatment_given'
    # Folder of the resource file (in the resources folder)
    RESOURCE_FILE: str
    # Symptoms to register: tuples (symptom name, parameter for odds ratio of health-seeking in adults,
    #  `no_healthcareseeking_in_children` (bool or name of parameter, or None to leave as the default))
    SYMPTOMS: tuple = ()
    # Parameter giving initial proportions in each (non-'none') stage
    INIT_STAGE_PARAM: str
    # Symptoms imposed at initialisation: tuples (symptom name, parameter giving proportion by stage), in this order
    INIT_SYMPTOM_PARAMS: tuple = ()
    # Diagnosis at initialisation: (symptom which a person must have to be diagnosed, parameter giving the proportion
    # by stage)
    INIT_DIAGNOSIS: tuple
    # Parameter giving the proportion by stage of those diagnosed that have initiated treatment
    INIT_TREATMENT_PARAM: str
    # The stage at which treatment is recorded as having been given at initialisation (None: the current stage)
    INIT_STAGE_TREATED: Optional[str] = None
    # Delay (in months) before the first main polling event
    INITIAL_POLLING_DELAY_MONTHS: Union[str, int] = 0
    # Frequency (in months) of the main polling event
    POLLING_FREQUENCY_MONTHS: Union[str, int]
    # Parameter giving the probability per polling period of death for those in the last stage
    DEATH_PARAM: str
    # Name of a boolean property to be set to True for those that change stage in a polling event (or None)
    NEW_STAGE_FLAG_PROPERTY: Optional[str] = None
    # Diagnostic tests: {name: parameter for sensitivity}, each detecting any stage other than 'none'
    DX_TESTS: Dict[str, str] = {}
    # Keys of `daly_wts` for: stages before the last when untreated; same when treated (and in the stage of treatment);
    # the last stage; the last stage with palliative care
    DALY_WT_KEYS: tuple
    # Which of the first two of `DALY_WT_KEYS` is used for those in the last stage with palliative care
    PALLIATIVE_CARE_DALY_WT_SAME_AS: str
    # Stages (before the last) for which the untreated/treated daly weights are applied
    DALY_STAGES: tuple
    # Timing of the palliative care appointments of those on palliative care at initiation: (delay in months to the
    # opening of the appointment, further window in weeks before it closes)
    INIT_PALLIATIVE_CARE_TIMING: tuple
    # Whether the palliative care appointments at initiation are only scheduled for those in the last stage
    INIT_PALLIATIVE_CARE_ONLY_LAST_STAGE = False
    # Minimum age (exclusive) for investigation of symptoms at a generic first appointment
    MIN_AGE_INVESTIGATION: Union[str, int]

    def __init__(self, name=None):
        super().__init__(name)
        self.progression_lms = dict()  # {stage: LinearModel for progression into that stage}, in order of stages
        self.onset_lms = dict()  # {symptom: LinearModel for onset of that symptom}
        self.daly_wts = dict()
        self.item_codes = dict()

    # ----- Helpers -----
    def _value(self, value_or_param):
        """Returns the value of the parameter if given a name of a parameter; otherwise, returns the value given."""
        return self.parameters[value_or_param] if isinstance(value_or_param, str) else value_or_param

    def _col(self, suffix: str) -> str:
        return f'{self.PREFIX}_{suffix}'

    @property
    def col_status(self) -> str:
        return self._col('status')

    @property
    def col_stage_treated(self) -> str:
        return self._col(self.STAGE_TREATED_PROPERTY_SUFFIX)

    @property
    def col_date_diagnosis(self) -> str:
        return self._col('date_diagnosis')

    @property
    def col_date_treatment(self) -> str:
        return self._col('date_treatment')

    @property
    def col_date_palliative_care(self) -> str:
        return self._col('date_palliative_care')

    @property
    def col_date_death(self) -> Optional[str]:
        """The property storing the date of death (None if the module does not have one)."""
        col = self._col('date_death')
        return col if col in self.PROPERTIES else None

    @property
    def stages(self) -> List[str]:
        """The stages of the cancer (i.e. the categories of the status property other than 'none'), in order."""
        return [c for c in self.PROPERTIES[self.col_status].categories if c != 'none']

    @property
    def last_stage(self) -> str:
        return self.stages[-1]

    @property
    def cause(self) -> str:
        return next(iter(self.CAUSES_OF_DEATH))

    def _lm_by_stage(self, values) -> LinearModel:
        """Returns a LinearModel giving a probability of zero for those with no cancer and the i-th element of `values`
        for those in the i-th stage."""
        return LinearModel.multiplicative(
            stage_predictor(self.col_status, [("none", 0.0)] + [(s, values[i]) for i, s in enumerate(self.stages)])
        )

    def _progression_lm(self, rate, rr_treated, from_stage, *other_predictors) -> LinearModel:
        """Returns a LinearModel for progression from `from_stage` (into the next stage), at the given `rate`, which
        is multiplied by `rr_treated` for those that had treatment during this stage."""
        return LinearModel(
            LinearModelType.MULTIPLICATIVE,
            rate,
            Predictor('had_treatment_during_this_stage', external=True).when(True, rr_treated),
            Predictor(self.col_status).when(from_stage, 1.0).otherwise(0.0),
            *other_predictors
        )

    def _property_defaults(self) -> dict:
        return {name: _DEFAULT_VALUE_BY_TYPE[prop.type_] for name, prop in self.PROPERTIES.items()}

    # ----- Methods defined by the concrete class -----
    def _lm_init_any_stage(self, intercept: float) -> LinearModel:
        """Returns the LinearModel for having any stage of cancer at initiation, with the given intercept."""
        raise NotImplementedError

    def _build_progression_lms(self) -> Dict[str, LinearModel]:
        """Returns dict {stage: LinearModel for progression into that stage}, for each stage in order."""
        raise NotImplementedError

    def _build_onset_lms(self) -> Dict[str, LinearModel]:
        """Returns dict {symptom: LinearModel for the onset of that symptom}, in the order to be evaluated."""
        raise NotImplementedError

    # ----- Module methods -----
    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Setup parameters used by the module and register the symptoms"""
        p = self.parameters
        # Update parameters from the resourcefile
        self.load_parameters_from_dataframe(read_csv_files(resourcefilepath / self.RESOURCE_FILE,
                                                           files="parameter_values"))

        # Register the Symptoms that this module will use
        for name, odds_ratio_param, no_healthcareseeking_in_children in self.SYMPTOMS:
            kwargs = {} if no_healthcareseeking_in_children is None else \
                {'no_healthcareseeking_in_children': self._value(no_healthcareseeking_in_children)}
            self.sim.modules['SymptomManager'].register_symptom(
                Symptom(name=name, odds_ratio_health_seeking_in_adults=p[odds_ratio_param], **kwargs)
            )

    def initialise_population(self, population):
        """Set property values for the initial population."""
        df = population.props  # a shortcut to the data-frame
        p = self.parameters
        status = self.col_status

        # defaults
        for name, value in self._property_defaults().items():
            df.loc[df.is_alive, name] = value

        # -------------------- status -----------
        # Determine who has cancer at ANY cancer stage:
        # check parameters are sensible: probability of having any cancer stage cannot exceed 1.0
        init_prop_by_stage = p[self.INIT_STAGE_PARAM]
        assert sum(init_prop_by_stage) <= 1.0

        status_any_stage = self._lm_init_any_stage(sum(init_prop_by_stage)).predict(df.loc[df.is_alive], self.rng)

        # Determine the stage of the cancer for those who do have a cancer:
        if status_any_stage.sum():
            sum_probs = sum(init_prop_by_stage)
            if sum_probs > 0:
                prob_by_stage_of_cancer_if_cancer = [i / sum_probs for i in init_prop_by_stage]
                assert (sum(prob_by_stage_of_cancer_if_cancer) - 1.0) < 1e-10
                df.loc[status_any_stage, status] = self.rng.choice(
                    [val for val in df[status].cat.categories if val != 'none'],
                    size=status_any_stage.sum(),
                    p=prob_by_stage_of_cancer_if_cancer
                )

        # -------------------- SYMPTOMS -----------
        # Impose each symptom on a random sample of those in each cancer stage:
        has_symptom_at_init = dict()
        for symptom, param in self.INIT_SYMPTOM_PARAMS:
            has_symptom = self._lm_by_stage(p[param]).predict(df.loc[df.is_alive], self.rng)
            self.sim.modules['SymptomManager'].change_symptom(
                person_id=has_symptom.index[has_symptom].tolist(),
                symptom_string=symptom,
                add_or_remove='+',
                disease_module=self
            )
            has_symptom_at_init[symptom] = has_symptom

        # -------------------- date_diagnosis -----------
        self._initialise_diagnosis(df, has_symptom_at_init)

        # -------------------- date_treatment -----------
        treatment_initiated = self._lm_by_stage(self._init_prop_treatment_by_stage()).predict(
            df.loc[df.is_alive], self.rng)

        # prevent treatment having been initiated for anyone who is not yet diagnosed
        treatment_initiated.loc[pd.isnull(df[self.col_date_diagnosis])] = False

        # record the stage at which treatment is begun (by default, the stage the person is in now)
        df.loc[treatment_initiated, self.col_stage_treated] = (
            df.loc[treatment_initiated, status] if self.INIT_STAGE_TREATED is None else self.INIT_STAGE_TREATED
        )

        # set date at which treatment began: same as diagnosis (NB. no HSI is established for this)
        df.loc[treatment_initiated, self.col_date_treatment] = df.loc[treatment_initiated, self.col_date_diagnosis]

        # -------------------- date_palliative_care -----------
        in_last_stage_diagnosed = df.index[
            df.is_alive & (df[status] == self.last_stage) & ~pd.isnull(df[self.col_date_diagnosis])
        ]

        select_for_care = self.rng.random_sample(size=len(in_last_stage_diagnosed)) < p['init_prob_palliative_care']
        select_for_care = in_last_stage_diagnosed[select_for_care]

        # set date of palliative care being initiated: same as diagnosis (NB. future HSI will be scheduled for this)
        df.loc[select_for_care, self.col_date_palliative_care] = df.loc[select_for_care, self.col_date_diagnosis]

    def _initialise_diagnosis(self, df: pd.DataFrame, has_symptom_at_init: Dict[str, pd.Series]) -> None:
        """Set the date of diagnosis for the initial population: a proportion of those with the symptom (by stage)."""
        symptom, param = self.INIT_DIAGNOSIS
        ever_diagnosed = self._lm_by_stage(self.parameters[param]).predict(df.loc[df.is_alive], self.rng)

        # ensure that persons who have not ever had the symptom are not diagnosed:
        ever_diagnosed.loc[~has_symptom_at_init[symptom]] = False

        # For those that have been diagnosed, set date of diagnosis to today's date
        df.loc[ever_diagnosed, self.col_date_diagnosis] = self.sim.date

    def _init_prop_treatment_by_stage(self) -> list:
        """The proportion by stage of those diagnosed that have initiated treatment at initialisation."""
        return self.parameters[self.INIT_TREATMENT_PARAM]

    def initialise_simulation(self, sim):
        """
        * Schedule the main polling event
        * Schedule the main logging event
        * Define the LinearModels
        * Define the Diagnostic used
        * Define the Disability-weights
        * Schedule the palliative care appointments for those that are on palliative care at initiation
        """
        df = sim.population.props

        # Store the required consumables for the simulation run
        self.item_codes = get_consumable_item_codes_cancers(self)

        # ----- SCHEDULE LOGGING EVENTS -----
        # Schedule logging event to happen immediately
        sim.schedule_event(self.LoggingEvent(self), sim.date + DateOffset(months=0))

        # ----- SCHEDULE MAIN POLLING EVENTS -----
        sim.schedule_event(self.MainPollingEvent(self),
                           sim.date + DateOffset(months=self._value(self.INITIAL_POLLING_DELAY_MONTHS)))

        # ----- LINEAR MODELS -----
        # Define LinearModels for the progression of cancer, in each polling period
        # NB. The effect being produced is that treatment only has the effect for during the stage at which the
        # treatment was received.
        self.progression_lms.update(self._build_progression_lms())

        # Check that the dict labels are correct as these are used to set the value of status
        assert set(self.progression_lms).union({'none'}) == set(df[self.col_status].cat.categories)

        # Linear Models for the onset of symptoms, in each polling period
        self.onset_lms.update(self._build_onset_lms())

        # ----- DX TESTS -----
        for name, sensitivity_param in self.DX_TESTS.items():
            self.sim.modules['HealthSystem'].dx_manager.register_dx_test(**{
                name: DxTest(
                    property=self.col_status,
                    sensitivity=self.parameters[sensitivity_param],
                    target_categories=self.stages
                )
            })

        # ----- DISABILITY-WEIGHT -----
        if "HealthBurden" in self.sim.modules:
            health_burden = self.sim.modules["HealthBurden"]
            untreated, treated, last_stage, last_stage_palliative_care = self.DALY_WT_KEYS

            # For those with cancer (any stage prior to the last) and never treated
            self.daly_wts[untreated] = health_burden.get_daly_weight(
                sequlae_code=550
                # "Diagnosis and primary therapy phase of cancer":
                #  "Cancer, diagnosis and primary therapy ","has pain, nausea, fatigue, weight loss and high anxiety."
            )

            # For those with cancer (any stage prior to the last) and has been treated
            self.daly_wts[treated] = health_burden.get_daly_weight(
                sequlae_code=547
                # "Controlled phase of cancer,Generic uncomplicated disease":
                # "worry and daily medication,has a chronic disease that requires medication every day and causes some
                #   worry but minimal interference with daily activities".
            )

            # For those in the last stage: no palliative care
            self.daly_wts[last_stage] = health_burden.get_daly_weight(
                sequlae_code=549
                # "Metastatic phase of cancer:
                # "Cancer, metastatic","has severe pain, extreme fatigue, weight loss and high anxiety."
            )

            # For those in the last stage: with palliative care
            # By assumption, we say that that the weight for those in the last stage with palliative care is the same
            # as that for those with earlier stage cancers (this may be over-optimistic)
            self.daly_wts[last_stage_palliative_care] = self.daly_wts[self.PALLIATIVE_CARE_DALY_WT_SAME_AS]

        # ----- HSI FOR PALLIATIVE CARE -----
        on_palliative_care_at_initiation = df.is_alive & ~pd.isnull(df[self.col_date_palliative_care])
        if self.INIT_PALLIATIVE_CARE_ONLY_LAST_STAGE:
            on_palliative_care_at_initiation &= (df[self.col_status] == self.last_stage)
        delay_months, window_weeks = (self._value(v) for v in self.INIT_PALLIATIVE_CARE_TIMING)
        for person_id in df.index[on_palliative_care_at_initiation]:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                hsi_event=self.HSI_PalliativeCare(module=self, person_id=person_id),
                priority=0,
                topen=self.sim.date + DateOffset(months=delay_months),
                tclose=self.sim.date + DateOffset(months=delay_months) + DateOffset(weeks=window_weeks)
            )

    def on_birth(self, mother_id, child_id):
        """Initialise properties for a newborn individual.
        :param mother_id: the mother for this child
        :param child_id: the new child
        """
        df = self.sim.population.props
        for name, value in self._property_defaults().items():
            df.at[child_id, name] = value

    def on_hsi_alert(self, person_id, treatment_id):
        pass

    def report_daly_values(self):
        # This must send back a dataframe that reports on the HealthStates for all individuals over the past month
        df = self.sim.population.props  # shortcut to population properties dataframe for alive persons
        status = df[self.col_status]
        untreated, treated, last_stage, last_stage_palliative_care = self.DALY_WT_KEYS

        disability_series_for_alive_persons = pd.Series(index=df.index[df.is_alive], data=0.0)

        # Assign daly_wt to those with cancer stages before the last and have either never been treated or are no
        # longer in the stage in which they were treated
        in_early_stage = status.isin(self.DALY_STAGES)
        disability_series_for_alive_persons.loc[in_early_stage] = self.daly_wts[untreated]

        # Assign daly_wt to those with cancer stages before the last and who have been treated and who are still in
        # the stage in which they were treated.
        disability_series_for_alive_persons.loc[
            ~pd.isnull(df[self.col_date_treatment]) & in_early_stage & (status == df[self.col_stage_treated])
        ] = self.daly_wts[treated]

        # Assign daly_wt to those in the last stage (who have not had palliative care)
        in_last_stage = status == self.last_stage
        had_palliative_care = ~pd.isnull(df[self.col_date_palliative_care])
        disability_series_for_alive_persons.loc[in_last_stage & ~had_palliative_care] = self.daly_wts[last_stage]

        # Assign daly_wt to those in the last stage, who have had palliative care
        disability_series_for_alive_persons.loc[in_last_stage & had_palliative_care] = \
            self.daly_wts[last_stage_palliative_care]

        return disability_series_for_alive_persons

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of the cancer (any stage) for all individuals
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, self.col_status, tuple(self.stages))
        return {'number_at_any_stage': number_by_age_group_sex}

    def do_at_generic_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        # Only investigate if the patient is above the minimum age for investigation, and begin investigation for
        # each symptom present that is indicative of the cancer.
        if individual_properties["age_years"] > self._value(self.MIN_AGE_INVESTIGATION):
            for symptom, hsi_event_class in self.INVESTIGATIONS.items():
                if symptom in symptoms:
                    schedule_hsi_event(hsi_event_class(person_id=person_id, module=self), topen=self.sim.date,
                                       priority=0)


# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class CancerMainPollingEvent(RegularEvent, PopulationScopeEventMixin):
    """
    Regular event that updates all cancer properties for population:
    * Acquisition and progression of the cancer
    * Symptom Development according to stage of the cancer
    * Deaths from the cancer for those in the last stage
    """

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=module._value(module.POLLING_FREQUENCY_MONTHS)))
        # NB. The frequency is hard-wired into the values of all the parameters

    def apply(self, population):
        df = population.props  # shortcut to dataframe
        m = self.module
        rng = m.rng
        status = m.col_status

        # -------------------- ACQUISITION AND PROGRESSION OF CANCER (status) -----------------------------------
        if m.NEW_STAGE_FLAG_PROPERTY is not None:
            df[m.NEW_STAGE_FLAG_PROPERTY] = False

        # determine if the person had a treatment during this stage of cancer (nb. treatment only has an effect on
        # reducing progression risk during the stage at which is received.
        had_treatment_during_this_stage = (
            df.is_alive & ~pd.isnull(df[m.col_date_treatment]) & (df[status] == df[m.col_stage_treated])
        )

        # NB: people can move through more than one stage per polling period in rare cases
        # (this is due to the looping through the stages)
        for stage, lm in m.progression_lms.items():
            gets_new_stage = lm.predict(df[lm.columns_used(df)].loc[df.is_alive], rng,
                                        had_treatment_during_this_stage=had_treatment_during_this_stage)
            idx_gets_new_stage = gets_new_stage[gets_new_stage].index
            df.loc[idx_gets_new_stage, status] = stage
            if m.NEW_STAGE_FLAG_PROPERTY is not None:
                df.loc[idx_gets_new_stage, m.NEW_STAGE_FLAG_PROPERTY] = True

        # -------------------- UPDATING OF SYMPTOMS OVER TIME --------------------------------
        # Each time this event is called individuals may develop the symptoms.
        # Once a symptom is developed it never resolves naturally. It may trigger health-care-seeking behaviour.
        for symptom, lm in m.onset_lms.items():
            onset = lm.predict(df[lm.columns_used(df)].loc[df.is_alive], rng)
            self.sim.modules['SymptomManager'].change_symptom(
                person_id=onset[onset].index.tolist(),
                symptom_string=symptom,
                add_or_remove='+',
                disease_module=m
            )

        # -------------------- DEATH FROM CANCER ---------------------------------------
        # There is a risk of death for those in the last stage only. Death is assumed to go instantly.
        last_stage_idx = df.index[df.is_alive & (df[status] == m.last_stage)]
        selected_to_die = last_stage_idx[rng.random_sample(size=len(last_stage_idx)) < m.parameters[m.DEATH_PARAM]]

        for person_id in selected_to_die:
            self.sim.schedule_event(InstantaneousDeath(m, person_id, m.cause), self.sim.date)
        if m.col_date_death is not None:
            df.loc[selected_to_die, m.col_date_death] = self.sim.date


# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class CancerHSIMixin:
    """Mixin for the HSI events of the cancer modules, setting the instance attributes from class attributes. It must
    precede ``HSI_Event`` in the bases of the concrete class."""

    TREATMENT_ID: str
    ACCEPTED_FACILITY_LEVEL: str
    APPT_FOOTPRINT: dict = {"Over5OPD": 1}
    # Number of general bed-days (or name of a parameter giving it); None for no bed-days
    BEDDAYS: Union[str, int, None] = None

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        cls = type(self)
        self.TREATMENT_ID = cls.TREATMENT_ID
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint(cls.APPT_FOOTPRINT)
        self.ACCEPTED_FACILITY_LEVEL = cls.ACCEPTED_FACILITY_LEVEL
        if cls.BEDDAYS is not None:
            self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint({'general_bed': int(module._value(cls.BEDDAYS))})

    @property
    def logger(self):
        """The logger of the disease module in which the concrete class is defined."""
        return logging.getLogger(type(self).__module__)

    def _schedule(self, hsi_event_class, topen=None) -> None:
        """Schedule an HSI event of the given class for this person (by default, to open today)."""
        self.sim.modules['HealthSystem'].schedule_hsi_event(
            hsi_event=hsi_event_class(module=self.module, person_id=self.target),
            priority=0,
            topen=self.sim.date if topen is None else topen,
            tclose=None
        )

    def _record_diagnosis_and_refer(self, person_id) -> None:
        """Record the diagnosis of the person today and start treatment, or palliative care if in the last stage (it is
        assumed that the classification as being in the last stage is made accurately)."""
        df = self.sim.population.props
        m = self.module
        df.at[person_id, m.col_date_diagnosis] = self.sim.date
        if df.at[person_id, m.col_status] != m.last_stage:
            self._schedule(m.HSI_StartTreatment)
        else:
            self._schedule(m.HSI_PalliativeCare)


class InvestigationMixin(CancerHSIMixin):
    """Investigation following presentation with a symptom, using a diagnostic test which (if positive) results in
    diagnosis and the scheduling of treatment or palliative care."""

    ACCEPTED_FACILITY_LEVEL = '1b'
    # The symptom that the person must have
    SYMPTOM: str
    # The name of the diagnostic test
    DX_TEST: str
    # The key (in `item_codes`) of the core consumables for the investigation
    CONSUMABLES_CORE: str
    # The equipment used in the investigation
    EQUIPMENT: set = set()
    # A boolean property to be set to True when the investigation is done (or None)
    INVESTIGATED_FLAG_PROPERTY: Optional[str] = None

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        m = self.module

        # Ignore this event if the person is no longer alive:
        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # Check that this event has been called for someone with the symptom
        assert self.SYMPTOM in self.sim.modules['SymptomManager'].has_what(person_id=person_id)

        # If the person is already diagnosed, then take no action:
        if not pd.isnull(df.at[person_id, m.col_date_diagnosis]):
            return hs.get_blank_appt_footprint()

        if self.INVESTIGATED_FLAG_PROPERTY is not None:
            df.at[person_id, self.INVESTIGATED_FLAG_PROPERTY] = True

        # Check consumables are available
        cons_avail = self.get_consumables(
            item_codes=m.item_codes[self.CONSUMABLES_CORE],
            optional_item_codes=m.item_codes['screening_biopsy_endoscopy_cystoscopy_optional'])

        if cons_avail:
            # If consumables are available, add the used equipment and run the dx_test
            self.add_equipment(self.EQUIPMENT)

            dx_result = hs.dx_manager.run_dx_test(dx_tests_to_run=self.DX_TEST, hsi_event=self)

            if dx_result:
                self._record_diagnosis_and_refer(person_id)


class StartTreatmentMixin(CancerHSIMixin):
    """Initiates the treatment of the cancer, for persons who have been diagnosed and are not in the last stage (if
    they are, palliative care is scheduled instead)."""

    APPT_FOOTPRINT = {"MajorSurg": 1}
    ACCEPTED_FACILITY_LEVEL = '3'
    # Warning logged if the person is found to be in the last stage
    LAST_STAGE_WARNING: str
    # Additional equipment used (beyond the 'Major Surgery' package)
    EQUIPMENT: set = set()
    # Whether the use of adjuvant chemotherapy is also logged
    USES_CHEMOTHERAPY = False
    # Delay until the post-treatment check: (unit of DateOffset, parameter)
    POST_TREATMENT_CHECK_DELAY: tuple

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        m = self.module

        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # If the status is already in the last stage, start palliative care (instead of treatment)
        if df.at[person_id, m.col_status] == m.last_stage:
            self.logger.warning(key="warning", data=self.LAST_STAGE_WARNING)
            self._schedule(m.HSI_PalliativeCare)
            return self.make_appt_footprint({})

        # Check that the person has cancer, has been diagnosed and is not on treatment
        assert not df.at[person_id, m.col_status] == 'none'
        assert not pd.isnull(df.at[person_id, m.col_date_diagnosis])
        assert pd.isnull(df.at[person_id, m.col_date_treatment])

        # Check that consumables are available
        cons_available = self.get_consumables(item_codes=m.item_codes['treatment_surgery_core'],
                                              optional_item_codes=m.item_codes['treatment_surgery_optional'])

        if cons_available:
            # If consumables are available and the treatment will go ahead - add the used equipment
            self.add_equipment(self.healthcare_system.equipment.from_pkg_names('Major Surgery'))
            self.add_equipment(self.EQUIPMENT)

            if self.USES_CHEMOTHERAPY:
                # Log the use of adjuvant chemotherapy
                self.get_consumables(item_codes=m.item_codes['treatment_chemotherapy'],
                                     optional_item_codes=m.item_codes['iv_drug_cons'])

            # Record date and stage of starting treatment
            df.at[person_id, m.col_date_treatment] = self.sim.date
            df.at[person_id, m.col_stage_treated] = df.at[person_id, m.col_status]

            # Schedule a post-treatment check:
            unit, param = self.POST_TREATMENT_CHECK_DELAY
            self._schedule(m.HSI_PostTreatmentCheck, topen=self.sim.date + DateOffset(**{unit: m.parameters[param]}))


class PostTreatmentCheckMixin(CancerHSIMixin):
    """Check for those who have undergone treatment. If the person has progressed to the last stage, palliative care
    is initiated; otherwise a further check is scheduled."""

    ACCEPTED_FACILITY_LEVEL = '3'
    # Equipment used
    EQUIPMENT: set = set()
    # Delay until the next post-treatment check: (unit of DateOffset, parameter)
    NEXT_CHECK_DELAY: tuple

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        m = self.module

        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # Check that the person has cancer and is on treatment
        assert not df.at[person_id, m.col_status] == 'none'
        assert not pd.isnull(df.at[person_id, m.col_date_diagnosis])
        assert not pd.isnull(df.at[person_id, m.col_date_treatment])

        # Equipment for post-treatment monitoring and follow-up
        self.add_equipment(self.EQUIPMENT)

        if df.at[person_id, m.col_status] == m.last_stage:
            # If has progressed to the last stage, then start Palliative Care immediately:
            self._schedule(m.HSI_PalliativeCare)
        else:
            # Schedule another post-treatment check
            unit, param = self.NEXT_CHECK_DELAY
            self._schedule(type(self), topen=self.sim.date + DateOffset(**{unit: m.parameters[param]}))


class PalliativeCareMixin(CancerHSIMixin):
    """Palliative care. It does not affect the patients progress but does affect the disability weight and takes
    resources from the healthsystem. It is only for persons in the last stage, and it schedules itself for the
    continuance of care."""

    APPT_FOOTPRINT = {}
    ACCEPTED_FACILITY_LEVEL = '2'
    # Equipment used
    EQUIPMENT: set = set()
    # Interval (in months) between appointments (or name of the parameter giving it)
    REPEAT_INTERVAL_MONTHS: Union[str, int]

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        m = self.module

        if not df.at[person_id, 'is_alive']:
            return hs.get_blank_appt_footprint()

        # Check that the person is in the last stage
        assert df.at[person_id, m.col_status] == m.last_stage

        # Check consumables are available
        cons_available = self.get_consumables(item_codes=m.item_codes['palliation'])

        if cons_available:
            # If consumables are available and the treatment will go ahead - add the used equipment
            self.add_equipment(self.EQUIPMENT)

            # Record the start of palliative care if this is first appointment
            if pd.isnull(df.at[person_id, m.col_date_palliative_care]):
                df.at[person_id, m.col_date_palliative_care] = self.sim.date

            # Schedule another instance of the event
            self._schedule(type(self),
                           topen=self.sim.date + DateOffset(months=m._value(self.REPEAT_INTERVAL_MONTHS)))


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class CancerLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """Logging event for the cancer modules, logging summary statistics under the key 'summary_stats' (on the logger
    of the disease module in which the concrete class is defined)."""

    # Interval between logging: (unit of DateOffset, number)
    REPEAT: tuple = ('months', 1)
    # Offset from the date now for the start of the period counted as 'since last log' (None: the same as REPEAT)
    SINCE_LAST_LOG_OFFSET: Optional[dict] = None
    # Whether to include the counts of those on palliative care by stage
    LOG_PALLIATIVE_BY_STAGE = True
    # Key for the number of deaths since the last log (None for not logging this)
    DEATHS_KEY: Optional[str] = None
    # Description for the log
    DESCRIPTION: Optional[str] = None

    def __init__(self, module):
        unit, self.repeat = self.REPEAT
        super().__init__(module, frequency=DateOffset(**{unit: self.repeat}))

    def apply(self, population):
        """Compute statistics regarding the current status of persons and output to the logger"""
        df = population.props
        m = self.module
        status = m.col_status
        alive = df.loc[df.is_alive]

        # CURRENT STATUS COUNTS
        # Create dictionary for each subset, adding prefix to key name, and adding to make a flat dict for logging.
        out = {}

        def add_counts(prefix, mask=None):
            counts = (alive[status] if mask is None else alive.loc[mask, status]).value_counts()
            out.update({f'{prefix}_{k}': v for k, v in counts.items()})

        # Current counts, total
        add_counts('total')
        # Current counts, undiagnosed
        add_counts('undiagnosed', pd.isnull(alive[m.col_date_diagnosis]))
        # Current counts, diagnosed
        add_counts('diagnosed', ~pd.isnull(alive[m.col_date_diagnosis]))
        # Current counts, on treatment (excl. palliative care)
        add_counts('treatment', ~pd.isnull(alive[m.col_date_treatment]) & pd.isnull(alive[m.col_date_palliative_care]))
        if self.LOG_PALLIATIVE_BY_STAGE:
            # Current counts, on palliative care
            add_counts('palliative', ~pd.isnull(alive[m.col_date_palliative_care]))

        # Counts of those that have been diagnosed, started treatment or started palliative care since last logging
        # event:
        date_now = self.sim.date
        unit, _ = self.REPEAT
        date_lastlog = self.sim.date - pd.DateOffset(**(self.SINCE_LAST_LOG_OFFSET or {unit: self.repeat}))

        out.update({
            'diagnosed_since_last_log': df[m.col_date_diagnosis].between(date_lastlog, date_now).sum(),
            'treated_since_last_log': df[m.col_date_treatment].between(date_lastlog, date_now).sum(),
            'palliative_since_last_log': df[m.col_date_palliative_care].between(date_lastlog, date_now).sum(),
        })
        if self.DEATHS_KEY is not None:
            out[self.DEATHS_KEY] = df[m.col_date_death].between(date_lastlog, date_now).sum()
        out.update(self.additional_stats(df, date_lastlog, date_now))

        logging.getLogger(type(self).__module__).info(key='summary_stats', data=out, description=self.DESCRIPTION)

    def additional_stats(self, df: pd.DataFrame, date_lastlog, date_now) -> dict:
        """Returns dict of additional statistics to be logged (to be overridden by the concrete class)."""
        return {}

    @staticmethod
    def newly_diagnosed_by_stage(df, status, date_diagnosis, date_lastlog, date_now, stages) -> list:
        """Returns the numbers newly diagnosed (since the last log) in each of `stages`."""
        # todo: the .between function I think includes the two dates so events on these dates counted twice
        # todo:_ I think we need to replace with date_lastlog <= x < date_now
        newly_diagnosed = df[date_diagnosis].between(date_lastlog, date_now)
        return [(newly_diagnosed & (df[status] == stage)).sum() for stage in stages]

    @staticmethod
    def diagnosed_by_age_group(df, date_diagnosis) -> dict:
        """Returns the numbers alive and diagnosed in the age-groups 15-29, 30-49 and 50+."""
        diagnosed = df.is_alive & ~pd.isnull(df[date_diagnosis])
        return {
            'n_diagnosed_age_15_29': (diagnosed & (df.age_years >= 15) & (df.age_years < 30)).sum(),
            'n_diagnosed_age_30_49': (diagnosed & (df.age_years >= 30) & (df.age_years < 50)).sum(),
            'n_diagnosed_age_50p': (diagnosed & (df.age_years >= 50)).sum(),
        }
