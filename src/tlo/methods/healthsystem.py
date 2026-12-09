import datetime
import heapq as hp
import itertools
import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import repeat
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Union

import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

from tlo import Date, DateOffset, Module, Parameter, Population, Property, Types, logging
from tlo.analysis.utils import (  # get_filtered_treatment_ids,
    flatten_multi_index_series_into_dict_for_logging,
)
from tlo.events import Event, PopulationScopeEventMixin, Priority, RegularEvent
from tlo.methods import Metadata
from tlo.methods.bed_days import BedDays
from tlo.methods.consumables import (
    Consumables,
    get_item_code_from_item_name,
    get_item_codes_from_package_name,
)
from tlo.methods.dxmanager import DxManager
from tlo.methods.equipment import Equipment
from tlo.methods.hsi_event import (
    LABEL_FOR_MERGED_FACILITY_LEVELS_1B_AND_2,
    FacilityInfo,
    HSI_Event,
    HSIEventDetails,
    HSIEventQueueItem,
    HSIEventWrapper,
)
from tlo.util import read_csv_files

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

logger_summary = logging.getLogger(f"{__name__}.summary")
logger_summary.setLevel(logging.INFO)

# Declare the assumption for the availability of consumables at the merged levels '1b' and '2'. This can be a
#  list of facility_levels over which an average is taken (within a district): e.g. ['1b', '2'].
AVAILABILITY_OF_CONSUMABLES_AT_MERGED_LEVELS_1B_AND_2 = ["1b"]  # <-- Implies that availability at merged level '1b & 2'
#                                                                     is equal to availability at level '1b'. This is
#                                                                     reasonable because the '1b' are more numerous than
#                                                                     those of '2' and have more overall capacity, so
#                                                                     probably account for the majority of the
#                                                                     interactions.
# Note that, as of PR #1743, this should not be changed, as the availability of consumables at level 1b is now
# encoded to reflect a (weighted) average of the availability of levels '1b' and '2'.

def pool_capabilities_at_levels_1b_and_2(df_original: pd.DataFrame) -> pd.DataFrame:
    """Return a modified version of the imported capabilities DataFrame to reflect that the capabilities of level 1b
    are pooled with those of level 2, and all labelled as level 2."""
    merged = LABEL_FOR_MERGED_FACILITY_LEVELS_1B_AND_2
    keys = ["Facility_Level", "District", "Region", "Officer_Category"]
    tots = ["Total_Mins_Per_Day", "Staff_Count"]

    # Find total minutes and staff count after the re-allocation of capabilities from '1b' to '2'
    tots_after_reallocation = (
        df_original.assign(Facility_Level=lambda df: df.Facility_Level.replace({"1b": merged, "2": merged}))
        .groupby(by=keys, dropna=False)[tots].sum().reset_index()
    )

    # Construct a new version of the dataframe that uses the new totals
    df_updated = df_original.drop(columns=tots).merge(tots_after_reallocation, on=keys, how="left").assign(
        Total_Mins_Per_Day=lambda df: df.Total_Mins_Per_Day.fillna(0.0),
        Staff_Count=lambda df: df.Staff_Count.fillna(0.0),
    )

    ## Drop the index because the updated dataframe does not have an index and that breaks the assertion
    df_original = df_original.reset_index(drop=True)
    # Check that the *total* number of minutes per officer in each district/region is the same as before the change
    assert_series_equal(*(
        _df.groupby(by=keys[1:], dropna=False)["Total_Mins_Per_Day"].sum() for _df in (df_updated, df_original)
    ))

    # Check size/shape of the updated dataframe is as expected
    assert df_updated.shape == df_original.shape
    assert (df_updated.dtypes == df_original.dtypes).all()

    for _level in ["0", "1a", "3", "4"]:
        assert df_original.loc[df_original.Facility_Level == _level].equals(
            df_updated.loc[df_updated.Facility_Level == _level]
        )

    assert np.isclose(
        df_updated.loc[df_updated.Facility_Level == merged, "Total_Mins_Per_Day"].sum(),
        df_updated.loc[df_updated.Facility_Level.isin(["1b", "2"]), "Total_Mins_Per_Day"].sum(),
    )
    return df_updated


class AppointmentSubunit(NamedTuple):
    """Component of an appointment relating to a specific officer type."""

    officer_type: str
    time_taken: float


def _accepts_argument(function: callable, argument: str) -> bool:
    """Helper to test if callable object accepts an argument with a given name (with much less overhead than using
    `inspect.signature`). `co_varnames` also includes internal variable names, hence only the first `co_argcount`
    items (the arguments) are checked."""
    return argument in function.__code__.co_varnames[: function.__code__.co_argcount]


class HealthSystem(Module):
    """
    This is the Health System Module.
    The execution of all health systems interactions are controlled through this module.
    """

    INIT_DEPENDENCIES = {"Demography"}

    PARAMETERS = {
        # Organization of the HealthSystem
        "Master_Facilities_List": Parameter(Types.DATA_FRAME, "Listing of all health facilities."),
        # Definitions of the officers and appointment types
        "Officer_Types_Table": Parameter(Types.DATA_FRAME, 'The names of the types of health workers ("officers")'),
        "Appt_Types_Table": Parameter(Types.DATA_FRAME, "The names of the type of appointments with the health system"),
        "Appt_Offered_By_Facility_Level": Parameter(
            Types.DATA_FRAME, "Table indicating whether or not each appointment is offered at each facility level."),
        "Appt_Time_Table": Parameter(
            Types.DATA_FRAME, "The time taken for each appointment, according to officer and facility type."),
        # Capabilities of the HealthSystem (under alternative assumptions)
        "Daily_Capabilities_actual": Parameter(
            Types.DATA_FRAME, "The capabilities (minutes of time available of each type of officer in each "
            "facility) based on the _estimated current_ number and distribution of staff estimated."),
        "Daily_Capabilities_funded": Parameter(
            Types.DATA_FRAME, "The capabilities (minutes of time available of each type of officer in each "
            "facility) based on the _potential_ number and distribution of staff estimated (i.e. those positions "
            "that can be funded)."),
        "Daily_Capabilities_funded_plus": Parameter(
            Types.DATA_FRAME, "The capabilities (minutes of time available of each type of officer in each "
            "facility) based on the _potential_ number and distribution of staff estimated, with adjustments to "
            "permit each appointment type that should be run at facility level to do so in every district."),
        # (N.B. Not `Types.CATEGORICAL`, as over-writing through `Scenario` requires values of the same type.)
        "use_funded_or_actual_staffing": Parameter(
            Types.STRING, "If `actual`, then use the numbers and distribution of staff estimated to be available "
            "currently; If `funded`, then use the numbers and distribution of staff that are potentially available. "
            "If `funded_plus`, then use a dataset in which the allocation of staff to facilities is tweaked so as "
            "to allow each appointment type to run at each facility_level in each district for which it is defined. "
            "N.B. This parameter is over-ridden if an argument is provided to the module initialiser."),
        # Consumables
        "item_and_package_code_lookups": Parameter(
            Types.DATA_FRAME, "Data imported from the OneHealth Tool on consumable items, packages and costs."),
        "consumables_item_designations": Parameter(
            Types.DATA_FRAME, "Look-up table for the designations of consumables (whether diagnostic, medicine, or "
            "other"),
        "data_source_for_cons_availability_estimates": Parameter(
            Types.STRING, "Source of data on consumable availability. Options are: `original` or `updated`.The "
            "original source was used in the calibration and presented in the overview paper. The updated source "
            "introduced in PR #1743 and better reflects the average availability of consumables in the merged 1b/2 "
            "facility level."),
        "availability_estimates": Parameter(
            Types.DICT, "Estimated availability of consumables in the LMIS dataset. Dict contains all the databases "
            "that might be selected using `data_source_for_cons_availability_estimates`"),
        "cons_availability": Parameter(
            Types.STRING, "Availability of consumables. If 'default' then use the availability specified in the "
            "ResourceFile; if 'none', then let no consumable be  ever be available; if 'all', then all consumables "
            "are always available. When using 'all' or 'none', requests for consumables are not logged. NB. This "
            "parameter is over-riddenif an argument is provided to the module initialiser.Note that other options "
            "are also available: see the `Consumables` class."),
        "cons_override_treatment_ids": Parameter(
            Types.LIST, "Consumable availability within any treatment ids listed in this parameter will be set at "
            "to a given probabilty stored in override_treatment_ids_avail. By default this list is empty"),
        "cons_override_treatment_ids_prob_avail": Parameter(
            Types.REAL, "Probability that consumables for treatment ids listed in cons_override_treatment_ids will "
            "be available"),
        # Infrastructure and Equipment
        "BedCapacity": Parameter(Types.DATA_FRAME, "Data on the number of beds available of each type by facility_id"),
        "beds_availability": Parameter(
            Types.STRING, "Availability of beds. If 'default' then use the availability specified in the "
            "ResourceFile; if 'none', then let no beds be  ever be available; if 'all', then all beds are always "
            "available. NB. This parameter is over-ridden if an argument is provided to the module initialiser."),
        "EquipmentCatalogue": Parameter(Types.DATA_FRAME, "Data on equipment items and packages."),
        "equipment_availability_estimates": Parameter(
            Types.DATA_FRAME, "Data on the availability of equipment items and packages."),
        "equip_availability": Parameter(
            Types.STRING, "What to assume about the availability of equipment. If 'default' then use the "
            "availability specified in the ResourceFile; if 'none', then let no equipment ever be available; if "
            "'all', then all equipment is always available. NB. This parameter is over-ridden if an argument is "
            "provided to the module initialiser."),
        "equip_availability_postSwitch": Parameter(
            Types.STRING, "What to assume about the availability of equipment after the switch (see "
            "`year_equip_availability_switch`). The options for this are the same as `equip_availability`."),
        "year_equip_availability_switch": Parameter(
            Types.INT, "Year in which the assumption for `equip_availability` changes (The change happens on 1st "
            "January of that year.)"),
        # Service Availability
        "Service_Availability": Parameter(
            Types.LIST, "List of services to be available. NB. This parameter is over-ridden if an argument is "
            "provided to the module initialiser."),
        "policy_name": Parameter(Types.STRING, "Name of priority policy adopted"),
        "year_mode_switch": Parameter(Types.INT, "Year in which mode switch is enforced"),
        "scale_to_effective_capabilities": Parameter(
            Types.BOOL, "In year in which mode switch takes place, will rescale available capabilities to match "
            "thosethat were effectively used (on average) in the past year if this is set to True. This way,we can "
            "approximate overtime and rushing of appts even in mode 2."),
        "year_cons_availability_switch": Parameter(
            Types.INT, "Year in which consumable availability switch is enforced. The change happenson 1st January "
            "of that year.)"),
        "year_use_funded_or_actual_staffing_switch": Parameter(
            Types.INT, "Year in which switch for `use_funded_or_actual_staffing` is enforced. (The change happenson "
            "1st January of that year.)"),
        "priority_rank": Parameter(
            Types.DICT, "Data on the priority ranking of each of the Treatment_IDs to be adopted by  the queueing "
            "system under different policies, where the lower the number the higher the priority, and on which "
            "categories of individuals classify for fast-tracking  for specific treatments"),
        "HR_scaling_by_level_and_officer_type_table": Parameter(
            Types.DICT, "Factors by which capabilities of medical officer types at different levels will bescaled "
            "at the start of the year specified by `year_HR_scaling_by_level_and_officer_type`. Thisserves to "
            "simulate a number of effects (e.g. absenteeism, boosting capabilities of specific medical cadres, "
            "etc). This is the imported from an Excel workbook: keys are the worksheet names and values are the "
            "worksheets in the format of pd.DataFrames. Additional scenarios can be added by adding worksheets to "
            "this workbook: the value of `HR_scaling_by_level_and_officer_type_mode` indicates which sheet is used."),
        "year_HR_scaling_by_level_and_officer_type": Parameter(
            Types.INT, "Year in which one-off constant HR scaling will take place. (The change happenson 1st "
            "January of that year.)"),
        "HR_scaling_by_level_and_officer_type_mode": Parameter(
            Types.STRING, "Mode of HR scaling considered at the start of the simulation. This corresponds to the "
            "nameof the worksheet in `ResourceFile_HR_scaling_by_level_and_officer_type.xlsx` that should be used. "
            "Options are: `default` (capabilities are scaled by a constaint factor of 1); `data` (factors informed "
            "by survey data); and, `custom` (user can freely set these factors as parameters in the analysis)."),
        "HR_scaling_by_district_table": Parameter(
            Types.DICT, "Factors by which daily capabilities in different districts will bescaled at the start of "
            "the year specified by year_HR_scaling_by_district to simulate(e.g., through catastrophic event "
            "disrupting delivery of services in particular district(s)).This is the import of an Excel workbook: "
            "keys are the worksheet names and values are the worksheets in the format of pd.DataFrames. Additional "
            "scenarios can be added by adding worksheets to this workbook: the value of "
            "`HR_scaling_by_district_mode` indicates whichsheet is used."),
        "year_HR_scaling_by_district": Parameter(
            Types.INT, "Year in which scaling of daily capabilities by district will take place. (The change "
            "happenson 1st January of that year.)"),
        "HR_scaling_by_district_mode": Parameter(
            Types.STRING, "Mode of scaling of daily capabilities by district. This corresponds to the name of the "
            "worksheet in the file `ResourceFile_HR_scaling_by_district.xlsx`."),
        "yearly_HR_scaling": Parameter(
            Types.DICT, "Factors by which HR capabilities are scaled. Each sheet specifies a 'mode' for dynamic HR "
            "scaling. The mode to use is determined by the parameter `yearly_HR_scaling_mode`. Each sheet must have "
            "the same format, including the same column headers. On each sheet, the first row (for `2010`, when the "
            "simulation starts) specifies the initial configuration: `dynamic_HR_scaling_factor` (float) is the "
            "factor by which all human resoucres capabilities and multiplied; `scale_HR_by_popsize` (bool) "
            "specifies whether the capabilities should (also) grow by the factor by which the population has grown "
            "in the last year. Each subsequent row specifies a year where there should be a CHANGE in the "
            "configuration. If there are no further rows, then there is no change. But, for example, an additional "
            "row of the form ```2015, 1.05, TRUE``` would mean that on 1st January of 2015, 2016, 2017, ....(and "
            "the rest of the simulation), the capabilities would increase by the product of 1.05 and by the ratio "
            "of the population size to that in the year previous."),
        "yearly_HR_scaling_mode": Parameter(
            Types.STRING, "Specifies which of the policies in yearly_HR_scaling should be adopted. This corresponds "
            "toa worksheet of the file `ResourceFile_dynamic_HR_scaling.xlsx`."),
        "tclose_overwrite": Parameter(
            Types.INT, "Decide whether to overwrite tclose variables assigned by disease modules"),
        "tclose_days_offset_overwrite": Parameter(
            Types.INT, "Offset in days from topen at which tclose will be set by the healthsystem for all HSIsif "
            "tclose_overwrite is set to True."),
        # Mode Appt Constraints
        "mode_appt_constraints": Parameter(
            Types.INT, "Integer code in `{1, 2}` determining mode of constraints with regards to officer numbers "
            "and time - 1: elastic constraints, all HSI events run, provided officers required to deliver the HSI "
            "have capabilities > 02: hard constraints, only HSI events for which capabilities are available run. "
            "N.B. This parameteris over-ridden if an argument is provided to the module initialiser."),
        "mode_appt_constraints_postSwitch": Parameter(
            Types.INT, "Mode considered after a mode switch in year_mode_switch."),
        "cons_availability_postSwitch": Parameter(
            Types.STRING, "Consumables availability after switch in `year_cons_availability_switch`. Acceptable "
            "valuesare the same as those for Parameter `cons_availability`."),
        "use_funded_or_actual_staffing_postSwitch": Parameter(
            Types.STRING, "Staffing availability after switch in `year_use_funded_or_actual_staffing_switch`. "
            "Acceptable values are the same as those for Parameter `use_funded_or_actual_staffing`."),
        "clinic_configuration_name": Parameter(Types.STRING, "Name of configuration of clinics to use."),
    }

    PROPERTIES = {
        "hs_is_inpatient": Property(
            Types.BOOL, "Whether or not the person is currently an in-patient at any medical facility"
        ),
    }

    def __init__(
        self,
        name: Optional[str] = None,
        service_availability: Optional[List[str]] = None,
        mode_appt_constraints: Optional[int] = None,
        cons_availability: Optional[str] = None,
        beds_availability: Optional[str] = None,
        equip_availability: Optional[str] = None,
        randomise_queue: bool = True,
        ignore_priority: bool = False,
        policy_name: Optional[str] = None,
        capabilities_coefficient: Optional[float] = None,
        use_funded_or_actual_staffing: Optional[str] = None,
        disable: bool = False,
        disable_and_reject_all: bool = False,
        hsi_event_count_log_period: Optional[str] = "month",
    ):
        """
        :param name: Name to use for module, defaults to module class name if ``None``.
        :param service_availability: A list of treatment IDs to allow.
        :param mode_appt_constraints: Integer code in ``{1, 2}`` determining mode of
            constraints with regards to officer numbers and time - 1: elastic constraints, all HSI
            events run provided officers required have nonzero capabilities,
            2: hard constraints, only HSI events for which capabilities are available run.
        :param cons_availability: If 'default' then use the availability specified in the ResourceFile; if 'none', then
        let no consumable be ever be available; if 'all', then all consumables are always available. When using 'all'
        or 'none', requests for consumables are not logged.
        :param beds_availability: If 'default' then use the availability specified in the ResourceFile; if 'none', then
        let no beds be ever be available; if 'all', then all beds are always available.
        :param equip_availability: If 'default' then use the availability specified in the ResourceFile; if 'none', then
        let no equipment ever be available; if 'all', then all equipment is always available.
        :param randomise_queue ensure that the queue is not model-dependent, i.e. properly randomised for equal topen
            and priority
        :param ignore_priority: If ``True`` do not use the priority information in HSI
            event to schedule
        :param policy_name: Name of priority policy adopted
        :param capabilities_coefficient: Multiplier for the capabilities of health
            officers, if ``None`` set to ratio of initial population to estimated 2010
            population.
        :param use_funded_or_actual_staffing: If `actual`, then use the numbers and distribution of staff estimated to
            be available currently; If `funded`, then use the numbers and distribution of staff that are potentially
            available. If 'funded_plus`, then use a dataset in which the allocation of staff to facilities is tweaked
            so as to allow each appointment type to run at each facility_level in each district for which it is defined.
        :param disable: If ``True``, disables the health system (no constraints and no
            logging) and every HSI event runs.
        :param disable_and_reject_all: If ``True``, disable health system and no HSI
            events run
        :param hsi_event_count_log_period: Period over which to accumulate counts of HSI
            events that have run before logging and reseting counters. Should be on of
            strings ``'day'``, ``'month'``, ``'year'``. ``'simulation'`` to log at the
            end of each day, end of each calendar month, end of each calendar year or
            the end of the simulation respectively, or ``None`` to not track the HSI
            event details and frequencies.
        """

        super().__init__(name)

        assert isinstance(disable, bool)
        assert isinstance(disable_and_reject_all, bool)
        assert not (disable and disable_and_reject_all), "Cannot have both disable and disable_and_reject_all selected"
        assert not (ignore_priority and policy_name is not None), (
            "Cannot adopt a priority policy if the priority will be then ignored"
        )

        self.disable = disable
        self.disable_and_reject_all = disable_and_reject_all

        self.mode_appt_constraints = None  # Will be the final determination of the `mode_appt_constraints'
        assert mode_appt_constraints in (None, 1, 2)
        self.arg_mode_appt_constraints = mode_appt_constraints

        self.rng_for_hsi_queue = None  # Will be a dedicated RNG for the purpose of randomising the queue
        self.rng_for_dx = None  # Will be a dedicated RNG for the purpose of determining Dx Test results
        self.randomise_queue = randomise_queue
        self.ignore_priority = ignore_priority
        self.lowest_priority_considered = 2  # This default value will be overwritten if assumed policy is not None

        # Check that the name of policy being evaluated is included
        self.priority_policy = None
        assert policy_name in (None, "", "Default", "Test", "Test Mode 1", "Random", "Naive", "RMNCH",
                               "VerticalProgrammes", "ClinicallyVulnerable", "EHP_III", "LCOA_EHP")
        self.arg_policy_name = policy_name

        self.tclose_overwrite = None
        self.tclose_days_offset_overwrite = None

        # Fast tracking channels relevant for policy given the modules included, and service_availability (defaults
        # are provided so that they exist even before simulation is run)
        self.list_fasttrack = []
        self.arg_service_availability = service_availability
        self.service_availability = ["*"]

        # Check that the capabilities coefficient is correct
        if capabilities_coefficient is not None:
            assert capabilities_coefficient >= 0
            assert isinstance(capabilities_coefficient, float)
        self.capabilities_coefficient = capabilities_coefficient

        # Save argument for assumptions to use for 'use_funded_or_actual_staffing` (and private store of value used)
        self.arg_use_funded_or_actual_staffing = use_funded_or_actual_staffing
        self._use_funded_or_actual_staffing = None

        # Define (empty) list of registered disease modules (filled in at `initialise_simulation`)
        self.recognised_modules_names = []

        # Define the container for calls for health system interaction events
        self.HSI_EVENT_QUEUE = []
        self.hsi_event_queue_counter = 0  # Counter to help with the sorting in the heapq

        # Store the arguments provided for cons/beds/equip_availability
        for _arg in (cons_availability, beds_availability, equip_availability):
            assert _arg in (None, "default", "all", "none")
        self.arg_cons_availability = cons_availability
        self.arg_beds_availability = beds_availability
        self.arg_equip_availability = equip_availability

        # Create the Diagnostic Test Manager, and pointers to the instances of BedDays, Consumables and the
        # HealthSystemScheduler event; and the `HealthSystemSummaryCounter` helper class.
        self.dx_manager = DxManager(self)
        self.bed_days = None
        self.consumables = None
        self.healthsystemscheduler = None
        self._summary_counter = HealthSystemSummaryCounter()

        # Create counter for the running total of footprint of all the HSIs being run today
        self.running_total_footprint = defaultdict(Counter)

        self._hsi_event_count_log_period = hsi_event_count_log_period
        if hsi_event_count_log_period in {"day", "month", "year", "simulation"}:
            # Counters for binning HSI events that ran / never ran (by unique integer keys) over simulation period
            # specified by hsi_event_count_log_period and cumulative counts over previous log periods; and
            # dictionaries mapping from HSI event details to unique integer keys.
            self._hsi_event_counts_log_period = Counter()
            self._hsi_event_counts_cumulative = Counter()
            self._hsi_event_details = dict()
            self._never_ran_hsi_event_counts_log_period = Counter()
            self._never_ran_hsi_event_counts_cumulative = Counter()
            self._never_ran_hsi_event_details = dict()

        elif hsi_event_count_log_period is not None:
            raise ValueError(
                "hsi_event_count_log_period argument should be one of 'day', 'month' 'year', 'simulation' or None."
            )

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        path_to_resourcefiles_for_healthsystem = resourcefilepath / "healthsystem"
        p = self.parameters

        def read(*path_parts, **kwargs):
            return pd.read_csv(path_to_resourcefiles_for_healthsystem.joinpath(*path_parts), **kwargs)

        def read_sheets(*path_parts, **kwargs):  # (all sheets read in)
            return read_csv_files(path_to_resourcefiles_for_healthsystem.joinpath(*path_parts), files=None, **kwargs)

        # Read parameters for overall performance of the HealthSystem
        self.load_parameters_from_dataframe(read("ResourceFile_HealthSystem_parameters.csv"))

        # Load basic information about the organization of the HealthSystem
        p["Master_Facilities_List"] = read("organisation", "ResourceFile_Master_Facilities_List.csv")

        # Data on the clinics configurations and mappings to be used.
        clinics_file = f"{p['clinic_configuration_name']}.csv"
        self._clinic_configuration = read("human_resources", "clinics", "ResourceFile_ClinicConfigurations",
                                          clinics_file)
        self._clinic_mapping = read("human_resources", "clinics", "ResourceFile_ClinicMappings", clinics_file)
        self._clinic_names = self._clinic_configuration.columns.difference(["Facility_ID", "Officer_Type_Code"])
        # Ensure that a valid clinic configuration has been specified
        self.validate_clinic_configuration(self._clinic_configuration)

        # Load ResourceFiles that define appointment and officer types
        for _param, _file in (
            ("Officer_Types_Table", "ResourceFile_Officer_Types_Table.csv"),
            ("Appt_Types_Table", "ResourceFile_Appt_Types_Table.csv"),
            ("Appt_Offered_By_Facility_Level", "ResourceFile_ApptType_By_FacLevel.csv"),
            ("Appt_Time_Table", "ResourceFile_Appt_Time_Table.csv"),
        ):
            p[_param] = read("human_resources", "definitions", _file)

        # Load 'Daily_Capabilities' (for both actual and funded)
        for _i in ["actual", "funded", "funded_plus"]:
            p[f"Daily_Capabilities_{_i}"] = read("human_resources", _i, "ResourceFile_Daily_Capabilities.csv")

        # Read in ResourceFile_Consumables
        p["item_and_package_code_lookups"] = read("consumables", "ResourceFile_Consumables_Items_and_Packages.csv")
        p["consumables_item_designations"] = read(
            "consumables", "ResourceFile_Consumables_Item_Designations.csv",
            dtype={"Item_Code": int, "is_diagnostic": bool, "is_medicine": bool, "is_other": bool},
        ).set_index("Item_Code")
        p["availability_estimates"] = {
            "original": read("consumables", "ResourceFile_Consumables_availability_small_original.csv"),
            "updated": read("consumables", "ResourceFile_Consumables_availability_small.csv"),
        }

        # Data on the number of beds available of each type by facility_id, and on equipment
        p["BedCapacity"] = read("infrastructure_and_equipment", "ResourceFile_Bed_Capacity.csv")
        p["EquipmentCatalogue"] = read("infrastructure_and_equipment", "ResourceFile_EquipmentCatalogue.csv")
        p["equipment_availability_estimates"] = read(
            "infrastructure_and_equipment", "ResourceFile_Equipment_Availability_Estimates.csv")

        # Data on the priority of each Treatment_ID that should be adopted in the queueing system according to different
        # priority policies. Load all policies at this stage, and decide later which one to adopt.
        p["priority_rank"] = read_sheets("priority_policies", "ResourceFile_PriorityRanking_ALLPOLICIES")

        # Scaling of capabilities: for each, ensure the mode to be considered is included in the tables loaded
        scaling = ("human_resources", "scaling_capabilities")
        p["HR_scaling_by_level_and_officer_type_table"] = read_sheets(
            *scaling, "ResourceFile_HR_scaling_by_level_and_officer_type")
        assert p["HR_scaling_by_level_and_officer_type_mode"] in p["HR_scaling_by_level_and_officer_type_table"], (
            f"Value of `HR_scaling_by_level_and_officer_type_mode` not recognised: "
            f"{p['HR_scaling_by_level_and_officer_type_mode']}"
        )

        p["HR_scaling_by_district_table"] = read_sheets(*scaling, "ResourceFile_HR_scaling_by_district")
        assert p["HR_scaling_by_district_mode"] in p["HR_scaling_by_district_table"], (
            f"Value of `HR_scaling_by_district_mode` not recognised: {p['HR_scaling_by_district_mode']}"
        )

        p["yearly_HR_scaling"] = read_sheets(
            *scaling, "ResourceFile_dynamic_HR_scaling",
            dtype={"year": int, "dynamic_HR_scaling_factor": float, "scale_HR_by_popsize": bool},
        )
        assert p["yearly_HR_scaling_mode"] in p["yearly_HR_scaling"], (
            f"Value of `yearly_HR_scaling` not recognised: {p['yearly_HR_scaling_mode']}"
        )
        # Ensure that a value for the year at the start of the simulation is provided.
        assert all(2010 in sheet["year"].values for sheet in p["yearly_HR_scaling"].values())

    def validate_clinic_configuration(self, clinic_capabilities_df: pd.DataFrame):
        """Validate the contents of the clinics capabilities dataframe.
        :param clinic_capabilities_df: DataFrame read from ResourceFile_Clinics.csv
        Checks that the fractions sum to 1 for each row; raises ValueError otherwise
        Checks that the mapping does not contain any clinics for which there is no column in the configuration file;
        raises ValueError otherwise.
        """

        ## This is the default configuration, which is empty. No further checks needed.
        if clinic_capabilities_df.shape[0] == 0:
            return

        ## Check that the fractions add to 1 for each row.
        id_cols = ["Facility_ID", "Officer_Type_Code"]
        data = clinic_capabilities_df.drop(columns=id_cols)
        row_sums = data.sum(axis=1)
        mask = ~np.isclose(row_sums, 1.0, rtol=1e-5, atol=1e-8)
        if mask.any():
            raise ValueError(
                f"Row(s) {clinic_capabilities_df[mask][id_cols].values} in the clinics file do not sum to 1.0."
                "Please ensure that the fractions for clinic types sum to 1.0."
            )

        ## Check that mapping does not contain any clinics for which there is no column in the configuration file
        all_valid = self._clinic_mapping["Clinic"].isin(self._clinic_names).all()
        if not all_valid:
            raise ValueError(
                "The clinic mapping file contains at least one clinic name that is not present in the "
                "clinic configuration file. Please ensure that all clinic names in the mapping file "
                "are also present in the configuration file."
            )

    def pre_initialise_population(self):
        """Generate the accessory classes used by the HealthSystem and pass to them the data that has been read."""

        p = self.parameters
        # Create dedicated RNGs for separate functions done by the HealthSystem module
        self.rng_for_hsi_queue, self.rng_for_dx, rng_for_consumables, rng_for_equipment = (
            np.random.RandomState(self.rng.randint(2**31 - 1)) for _ in range(4)
        )

        # Determine mode_appt_constraints (if using mode 1, HSI event priorities are ignored - all events will have the
        # same priority) and service_availability
        self.mode_appt_constraints = self.get_mode_appt_constraints()
        if self.mode_appt_constraints == 1:
            self.ignore_priority = True
        self.service_availability = self.get_service_availability()

        # Process health system organisation files (Facilities, Appointment Types, Time Taken etc.)
        self.process_healthsystem_organisation_files()

        # Set value for `use_funded_or_actual_staffing` and process Human Resources Files
        self.use_funded_or_actual_staffing = self._arg_or_param(
            self.arg_use_funded_or_actual_staffing, "use_funded_or_actual_staffing")

        # Initialise the BedDays class
        self.bed_days = BedDays(hs_module=self, availability=self.get_beds_availability())
        self.bed_days.pre_initialise_population()

        # Initialise the Consumables class (with availability data adjusted for merged levels)
        self.consumables = Consumables(
            availability_data=self.update_consumables_availability_to_represent_merging_of_levels_1b_and_2(
                p["availability_estimates"][p["data_source_for_cons_availability_estimates"]]),
            item_code_designations=p["consumables_item_designations"],
            rng=rng_for_consumables,
            availability=self.get_cons_availability(),
            treatment_ids_overridden=p["cons_override_treatment_ids"],
            treatment_ids_overridden_avail=p["cons_override_treatment_ids_prob_avail"],
        )
        del p["availability_estimates"]  # We don't need to hold onto this large dataframe

        # Determine equip_availability
        self.equipment = Equipment(
            catalogue=p["EquipmentCatalogue"],
            data_availability=p["equipment_availability_estimates"],
            rng=rng_for_equipment,
            master_facilities_list=p["Master_Facilities_List"],
            availability=self.get_equip_availability(),
        )
        # Cache the content of the in-patients equipment package, as this is used a lot
        self.in_patient_equipment_package: set[int] = self.equipment.from_pkg_names("In-patient")

        self.tclose_overwrite = p["tclose_overwrite"]
        self.tclose_days_offset_overwrite = p["tclose_days_offset_overwrite"]

        # Ensure name of policy we want to consider before/after switch is among the policies loaded
        assert p["policy_name"] in p["priority_rank"]

        # Set up framework for considering a priority policy
        self.setup_priority_policy()

    def initialise_population(self, population):
        self.bed_days.initialise_population(population.props)

    def initialise_simulation(self, sim):
        # If capabilities coefficient was not explicitly specified, use initial population scaling factor
        if self.capabilities_coefficient is None:
            self.capabilities_coefficient = self.sim.modules["Demography"].initial_model_to_data_popsize_ratio

        # Set the tracker in preparation for the simulation
        self.bed_days.initialise_beddays_tracker(
            model_to_data_popsize_ratio=self.sim.modules["Demography"].initial_model_to_data_popsize_ratio
        )

        # Set the consumables modules in preparation for the simulation
        self.consumables.on_start_of_day(sim.date)

        # Capture list of disease modules:
        self.recognised_modules_names = [
            m.name for m in self.sim.modules.values() if Metadata.USES_HEALTHSYSTEM in m.METADATA
        ]

        # Check that set of districts of residence in population are subset of districts from
        # `self._facilities_for_each_district`, which is derived from self.parameters['Master_Facilities_List']
        df = self.sim.population.props
        districts_of_residence = set(df.loc[df.is_alive, "district_of_residence"].cat.categories)
        assert all(
            districts_of_residence.issubset(per_level_facilities.keys())
            for per_level_facilities in self._facilities_for_each_district.values()
        ), (
            "At least one district_of_residence value in population not present in "
            "self._facilities_for_each_district resource file"
        )

        # Launch the healthsystem scheduler (a regular event occurring each day) [if not disabled]
        if not (self.disable or self.disable_and_reject_all):
            self.healthsystemscheduler = HealthSystemScheduler(self)
            sim.schedule_event(self.healthsystemscheduler, sim.date)

        # Check that future value for the consumables availability switch will be allowable
        p = self.parameters
        if p["cons_availability_postSwitch"] not in self.consumables._options_for_availability:
            raise ValueError(
                f"Value for `cons_availability_postSwitch` is not within defined options: "
                f"{p['cons_availability_postSwitch']}"
            )

        # Schedule (on 1st January of the year specified in the parameters): a mode_appt_constraints change; switches
        # in consumables availability, equipment availability and HRH availability; and one-off rescalings of
        # _daily_capabilities broken down by officer type and level, and by district.
        for _event, _year in (
            (HealthSystemChangeMode(self), p["year_mode_switch"]),
            (HealthSystemChangeParameters(self, parameters_to_change=["cons_availability"]),
             p["year_cons_availability_switch"]),
            (HealthSystemChangeParameters(self, parameters_to_change=["equip_availability"]),
             p["year_equip_availability_switch"]),
            (HealthSystemChangeParameters(self, parameters_to_change=["use_funded_or_actual_staffing"]),
             p["year_use_funded_or_actual_staffing_switch"]),
            (ConstantRescalingHRCapabilities(self), p["year_HR_scaling_by_level_and_officer_type"]),
            (RescaleHRCapabilities_ByDistrict(self), p["year_HR_scaling_by_district"]),
        ):
            sim.schedule_event(_event, Date(_year, 1, 1))

        # Schedule recurring event which will rescale daily capabilities (at yearly intervals).
        # The first event scheduled for the start of the simulation is only used to update self.last_year_pop_size,
        # whilst the actual scaling will only take effect from 2011 onwards.
        sim.schedule_event(DynamicRescalingHRCapabilities(self), Date(sim.date))

        # Schedule the logger to occur at the start of every year
        sim.schedule_event(HealthSystemLogger(self), Date(sim.date.year, 1, 1))

    def on_birth(self, mother_id, child_id):
        self.bed_days.on_birth(self.sim.population.props, mother_id, child_id)

    def on_simulation_end(self):
        """Put out to the log the information from the tracker of the last day of the simulation"""
        self.bed_days.on_simulation_end()
        self.consumables.on_simulation_end()
        self.equipment.on_simulation_end()

        self._write_all_hsi_event_counts_to_log_and_reset("simulation")
        if self._hsi_event_count_log_period is not None:
            for prefix, description in (("", ""), ("never_ran_", " never ran")):
                logger_summary.info(
                    key=f"{prefix}hsi_event_details",
                    description=f"Map from integer keys to{description} hsi event detail dictionaries",
                    data={f"{prefix}hsi_event_key_to_event_details": {
                        k: d._asdict() for d, k in getattr(self, f"_{prefix}hsi_event_details").items()}},
                )

    def setup_priority_policy(self):
        # Determine name of policy to be considered **at the start of the simulation**, and, if adopting a policy,
        # initialise here all other relevant variables. (Use of blank instead of None is not ideal, however couldn't
        # seem to recover actual None from parameter file.)
        self.priority_policy = self.get_priority_policy_initial()
        self.load_priority_policy(self.priority_policy)

        # Initialise the fast-tracking routes. The attributes that can be looked up to determine whether a person might
        # be eligible for fast-tracking, and the corresponding channels, depend on the modules included in the
        # simulation: store the allowed pairs to avoid rechecking every time an HSI_Event is scheduled.
        modules = self.sim.modules
        self.list_fasttrack.append(("age_exact_years", "FT_if_5orUnder"))
        if "Contraception" in modules or "SimplifiedBirths" in modules:
            self.list_fasttrack.append(("is_pregnant", "FT_if_pregnant"))
        if "Hiv" in modules:
            self.list_fasttrack.append(("hv_diagnosed", "FT_if_Hivdiagnosed"))
        if "Tb" in modules:
            self.list_fasttrack.append(("tb_diagnosed", "FT_if_tbdiagnosed"))

    def process_healthsystem_organisation_files(self):
        """Create the data-structures needed from the information read into the parameters: `self._facility_levels`,
        `self._appointment_types`, `self._appt_times`, `self._appt_type_by_facLevel`, `self._facility_by_facility_id`
        and `self._facilities_for_each_district`."""
        p = self.parameters
        mfl = p["Master_Facilities_List"]

        # * Define Facility Levels and Appointment Types
        self._facility_levels = set(mfl["Facility_Level"]) - {"5"}
        assert self._facility_levels == {"0", "1a", "1b", "2", "3", "4"}  # todo soft code this?
        self._appointment_types = set(p["Appt_Types_Table"]["Appt_Type_Code"])

        # * Define the Officers Needed For Each Appointment
        # (Store data as dict of dicts, with outer-dict indexed by string facility level and inner-dict indexed by
        # string type code with values corresponding to list of (named) tuples of appointment officer type codes and
        # time taken.)
        appt_time_data = p["Appt_Time_Table"]
        self._appt_times = {_facility_level: defaultdict(list) for _facility_level in self._facility_levels}
        for row in appt_time_data.itertuples():
            self._appt_times[row.Facility_Level][row.Appt_Type_Code].append(
                AppointmentSubunit(officer_type=row.Officer_Category, time_taken=row.Time_Taken_Mins)
            )
        assert sum(
            len(appt_info_list) for level in self._facility_levels for appt_info_list in self._appt_times[level].values()
        ) == len(appt_time_data)

        # * Define Which Appointments Are Possible At Each Facility Level
        appt_type_per_level_data = p["Appt_Offered_By_Facility_Level"]
        self._appt_type_by_facLevel = {
            _level: set(appt_type_per_level_data["Appt_Type_Code"][appt_type_per_level_data[f"Facility_Level_{_level}"]])
            for _level in self._facility_levels
        }

        # Also store data as dict of dicts, with outer-dict indexed by string facility level and inner-dict indexed by
        # district name with values corresponding to (named) tuples of facility ID and name
        # Get look-up of the districts (by name) in each region (by name)
        districts_in_region = self.sim.modules["Demography"].parameters["districts_in_region"]
        all_districts = set(self.sim.modules["Demography"].parameters["district_num_to_district_name"].values())

        facilities_per_level_and_district = {_facility_level: {} for _facility_level in self._facility_levels}
        facilities_by_facility_id = dict()
        for fac in mfl.itertuples():
            _facility_info = FacilityInfo(id=fac.Facility_ID, name=fac.Facility_Name, level=fac.Facility_Level,
                                          region=fac.Region)
            facilities_by_facility_id[fac.Facility_ID] = _facility_info
            if pd.notnull(fac.District):
                # A facility that is specific to a district
                districts = [fac.District]
            elif pd.notnull(fac.Region):
                # A facility that is specific to region (and not a district)
                districts = districts_in_region[fac.Region]
            elif fac.Facility_Level != "5":
                # A facility that is National (not specific to a region or a district) (ignoring level 5 (headquarters))
                districts = all_districts
            else:
                continue
            for _district in districts:
                facilities_per_level_and_district[fac.Facility_Level][_district] = _facility_info

        # Check that there is facility of every level for every district:
        assert all(
            all_districts == facilities_per_level_and_district[_facility_level].keys()
            for _facility_level in self._facility_levels
        ), "There is not one of each facility type available to each district."

        self._facility_by_facility_id = facilities_by_facility_id
        self._facilities_for_each_district = facilities_per_level_and_district

    def setup_daily_capabilities(self, use_funded_or_actual_staffing):
        """Set up `self._daily_capabilities` and `self._officers_with_availability`.
        This is called when the value for `use_funded_or_actual_staffing` is set - at the beginning of the simulation
        and when the assumption when the underlying assumption for `use_funded_or_actual_staffing` is updated"""
        # * Store 'DailyCapabilities' in correct format and using the specified underlying assumptions
        # We first split daily capabilities into clinics; then pool capabilities at levels 1b and 2
        # and then calculate _daily_capabilities_per_staff
        capabilities = self.parameters[f"Daily_Capabilities_{use_funded_or_actual_staffing}"]
        capabilities = capabilities.set_index(
            "FacilityID_" + capabilities["Facility_ID"].astype("Int64").astype(str)
            + "_Officer_" + capabilities["Officer_Category"]
        )

        ## format_clinic_capabilities fills out the supplied clinic/officer values with missing combinations
        self._clinic_configuration = self.format_clinic_capabilities()
        self._daily_capabilities = {}
        self._daily_capabilities_per_staff = {}
        self._officers_with_availability = {}
        for clinic in self._clinic_names:
            multiplier = self._clinic_configuration[clinic]
            updated_capabilities = capabilities.copy()
            for _col in ("Total_Mins_Per_Day", "Staff_Count"):
                updated_capabilities[_col] = updated_capabilities[_col] * multiplier
            self._daily_capabilities[clinic], self._daily_capabilities_per_staff[clinic] = (
                self.format_daily_capabilities(updated_capabilities, use_funded_or_actual_staffing)
            )
            # Also, store the set of officers with non-zero daily availability (used for checking that scheduled HSI
            # events do not make appointment requiring officers that are never available.)
            self._officers_with_availability[clinic] = {k for k, v in self._daily_capabilities[clinic].items() if v > 0}

    def get_clinic_eligibility(self, treatment_id: str) -> str:
        """
        Determine the clinic mapped to the HSI Event treatment ID. If no clinic is mapped, then a default value of
        'GenericClinic' is returned. Note that we assume that a treatment ID is mapped to at most one clinic, returning
        the first match.
        """
        # The mapping from treatment ID to clinic is built once for (each assignment of) `self._clinic_mapping`
        if getattr(self, '_clinic_lookup_source', None) is not self._clinic_mapping:
            first_matches = self._clinic_mapping.drop_duplicates(subset="Treatment", keep="first")
            self._clinic_lookup = dict(zip(first_matches["Treatment"], first_matches["Clinic"]))
            self._clinic_lookup_source = self._clinic_mapping
        return self._clinic_lookup.get(treatment_id, "GenericClinic")

    def _get_all_facility_officer_permutations(self, facility_ids, officer_type_codes) -> pd.DataFrame:
        """Return a dataframe with a row for every permutation of facility_id and officer_type_code, merged with the
        information about each facility from the Master Facilities List."""
        pairs = [(f, o) for f in facility_ids for o in officer_type_codes]
        return pd.DataFrame(
            data={"Facility_ID": [f for f, _ in pairs], "Officer_Type_Code": [o for _, o in pairs]}
        ).merge(self.parameters["Master_Facilities_List"], on="Facility_ID", how="left")

    @staticmethod
    def _get_facility_officer_index(df: pd.DataFrame) -> pd.Series:
        """Return the standard index (based on Facility_ID and Officer Type) for a dataframe."""
        return "FacilityID_" + df["Facility_ID"].astype(str) + "_Officer_" + df["Officer_Type_Code"]

    def format_daily_capabilities(
        self, capabilities, use_funded_or_actual_staffing: str
    ) -> tuple[pd.Series, pd.Series]:
        """
        This will updates the dataframe for the self.parameters['Daily_Capabilities'] so as to:
        1. include every permutation of officer_type_code and facility_id, with zeros against permutations where no
        capacity is available.
        2. Give the dataframe an index that is useful for merging on (based on Facility_ID and Officer Type)
        (This is so that its easier to track where demands are being placed where there is no capacity)
        3. Compute daily capabilities per staff. This will be used to compute staff count in a way that is independent
        of assumed efficiency.
        """
        capabilities = pool_capabilities_at_levels_1b_and_2(capabilities)
        capabilities = capabilities.rename(columns={"Officer_Category": "Officer_Type_Code"})  # neaten

        # Create new column where capabilities per staff are computed
        capabilities["Mins_Per_Day_Per_Staff"] = capabilities["Total_Mins_Per_Day"] / capabilities["Staff_Count"]

        # Create dataframe containing background information about facility and officer types
        facility_ids = self.parameters["Master_Facilities_List"]["Facility_ID"].values
        officer_type_codes = set(self.parameters["Officer_Types_Table"]["Officer_Category"].values)
        # todo - <-- avoid use of the file or define differently?
        base = self._get_all_facility_officer_permutations(facility_ids, officer_type_codes)

        # Merge in the capabilities (minutes available) and capabilities per staff for each officer type (inferring zero
        # minutes where there is no entry in the imported capabilities table)
        capabilities_ex, capabilities_per_staff_ex = (
            base.merge(
                capabilities[["Facility_ID", "Officer_Type_Code", _col]], on=["Facility_ID", "Officer_Type_Code"],
                how="left",
            ).fillna(0)
            for _col in ("Total_Mins_Per_Day", "Mins_Per_Day_Per_Staff")
        )

        # Give the standard index, and rename 'Total_Minutes_Per_Day'
        index = self._get_facility_officer_index(capabilities_ex)
        capabilities_ex = capabilities_ex.set_index(index).rename(columns={"Total_Mins_Per_Day": "Total_Minutes_Per_Day"})
        capabilities_per_staff_ex = capabilities_per_staff_ex.set_index(index)

        # Checks
        assert abs(capabilities_ex["Total_Minutes_Per_Day"].sum() - capabilities["Total_Mins_Per_Day"].sum()) < 1e-7
        assert len(capabilities_ex) == len(facility_ids) * len(officer_type_codes)
        assert len(capabilities_per_staff_ex) == len(facility_ids) * len(officer_type_codes)

        # return the `Total_Minutes_Per_Day' and `Mins_Per_Day_Per_Staff` for each type of officer at each facility
        return (capabilities_ex["Total_Minutes_Per_Day"].to_dict(),
                capabilities_per_staff_ex["Mins_Per_Day_Per_Staff"].to_dict())

    def format_clinic_capabilities(self) -> pd.DataFrame:
        """
        The breakdown of capabilities across clinics and a catch-all GenericClinic is read in from the
        resource file in ResourceFile_ClinicConfigurations. This function will fill out the capabilities dataframe
        so that for facility, officer type combinations that are not present in the file,
        the proportion of GenericClinic is set to 1, and capabilities for all other clinics are set to 0.
        """
        # Create dataframe containing background information about facility and officer types
        facility_ids = set(self._facility_by_facility_id.keys())
        officer_type_codes = set(self.parameters["Officer_Types_Table"]["Officer_Category"].values)
        capabilities_ex = self._get_all_facility_officer_permutations(facility_ids, officer_type_codes).merge(
            self._clinic_configuration, on=["Facility_ID", "Officer_Type_Code"], how="left"
        )
        ## GenericClinic set to 1 for missing facility/office_code combinations; all other columns are set to 0
        capabilities_ex["GenericClinic"] = capabilities_ex["GenericClinic"].fillna(1)
        other_cols = capabilities_ex.columns.difference(["Facility_ID", "Officer_Type_Code", "GenericClinic"])
        capabilities_ex[other_cols] = capabilities_ex[other_cols].fillna(0)

        # Give the standard index:
        capabilities_ex = capabilities_ex.set_index(self._get_facility_officer_index(capabilities_ex))

        # Checks
        assert len(capabilities_ex) == len(facility_ids) * len(officer_type_codes)
        return capabilities_ex

    def _rescale_capabilities_to_capture_effective_capability(self):
        # Notice that capabilities will only be expanded through this process (i.e. won't reduce available capabilities
        # if these were under-used in the last year). We assume that increased daily capabilities is a result of each
        # staff performing more daily patient facing time per day than contracted (or equivalently performing appts
        # more efficiently), so the capabilities per staff are scaled likewise.
        for clinic, clinic_cl in self._daily_capabilities.items():
            for facID_and_officer in clinic_cl.keys():
                rescaling_factor = self._summary_counter.frac_time_used_by_facID_and_officer(
                    facID_and_officer=facID_and_officer, clinic=clinic
                )
                if rescaling_factor > 1 and rescaling_factor != float("inf"):
                    clinic_cl[facID_and_officer] *= rescaling_factor
                    self._daily_capabilities_per_staff[clinic][facID_and_officer] *= rescaling_factor

    def update_consumables_availability_to_represent_merging_of_levels_1b_and_2(self, df_original):
        """To represent that facility levels '1b' and '2' are merged together under the label '2', we replace the
        availability of consumables at level 2 with new values."""
        merged = LABEL_FOR_MERGED_FACILITY_LEVELS_1B_AND_2
        sort_cols = ["Facility_ID", "month", "item_code"]
        mfl = self.parameters["Master_Facilities_List"]
        mfl_cols = mfl[["Facility_ID", "District", "Facility_Level"]]

        # merge in facility level
        dfx = df_original.merge(mfl_cols, left_on="Facility_ID", right_on="Facility_ID", how="left")
        availability_columns = list(filter(lambda x: x.startswith("available_prop"), dfx.columns))

        # compute the updated availability at the merged level '1b' and '2', and assign facility_id
        availability_at_1b_and_2 = (
            dfx.drop(dfx.index[~dfx["Facility_Level"].isin(AVAILABILITY_OF_CONSUMABLES_AT_MERGED_LEVELS_1B_AND_2)])
            .groupby(by=["District", "month", "item_code"])[availability_columns]
            .mean()
            .reset_index()
            .assign(Facility_Level=merged)
        ).merge(mfl_cols, left_on=["District", "Facility_Level"], right_on=["District", "Facility_Level"], how="left")

        # assign these availabilities to the corresponding level 2 facilities (dropping the original values)
        df_updated = (
            pd.concat([dfx.drop(dfx.index[dfx["Facility_Level"] == merged]), availability_at_1b_and_2[dfx.columns]])
            .drop(columns=["Facility_Level", "District"])
            .sort_values(sort_cols)
            .reset_index(drop=True)
        )

        # check size/shape/dtypes preserved
        assert df_updated.shape == df_original.shape
        assert (df_updated.columns == df_original.columns).all()
        assert (df_updated.dtypes == df_original.dtypes).all()

        # check values the same for everything apart from the facility level 'LABEL_FOR_MERGED_FACILITY_LEVELS_1B_AND_2'
        facilities_with_any_differences = set(df_updated.loc[
            ~(df_original.sort_values(sort_cols).reset_index(drop=True) == df_updated).all(axis=1), "Facility_ID"
        ])
        assert facilities_with_any_differences.issubset(set(mfl.loc[mfl['Facility_Level'] == merged, 'Facility_ID']))
        return df_updated

    def _arg_or_param(self, arg, param_name: str):
        """Returns the value of the argument provided to the initialiser if it was specified (provided for backward
        compatibility/debugging), and otherwise the value of the named parameter."""
        return self.parameters[param_name] if arg is None else arg

    @staticmethod
    def _log_availability(what: str, value) -> None:
        logger.info(key="message", data=f"Running Health System With the Following {what} Availability: {value}")

    def get_service_availability(self) -> List[str]:
        """Returns service availability. (Should be equal to what is specified by the parameter, but overwrite with what
        was provided in argument if an argument was specified -- provided for backward compatibility/debugging.)"""
        service_availability = self._arg_or_param(self.arg_service_availability, "Service_Availability")
        assert isinstance(service_availability, list)
        self._log_availability("Service", self.service_availability)
        return service_availability

    def get_cons_availability(self) -> str:
        """Returns consumables availability. (Should be equal to what is specified by the parameter, but overwrite with
        what was provided in argument if an argument was specified -- provided for backward compatibility/debugging.)"""
        _cons_availability = self._arg_or_param(self.arg_cons_availability, "cons_availability")
        self._log_availability("Consumables", _cons_availability)
        return _cons_availability

    def get_beds_availability(self) -> str:
        """Returns beds availability. (Should be equal to what is specified by the parameter, but overwrite with
        what was provided in argument if an argument was specified -- provided for backward compatibility/debugging.)
        For logical consistency, when the HealthSystem is disabled, beds_availability is 'all', irrespective of
        what arguments/parameters are provided."""
        _beds_availability = "all" if self.disable else self._arg_or_param(self.arg_beds_availability,
                                                                            "beds_availability")
        self._log_availability("Beds", _beds_availability)
        return _beds_availability

    def get_equip_availability(self) -> str:
        """Returns equipment availability. (Should be equal to what is specified by the parameter, but can be
        overwritten with what was provided in argument if an argument was specified -- provided for backward
        compatibility/debugging.)"""
        _equip_availability = self._arg_or_param(self.arg_equip_availability, "equip_availability")
        self._log_availability("Equipment", _equip_availability)
        return _equip_availability

    def schedule_to_call_never_ran_on_date(self, hsi_event: "HSI_Event", tdate: datetime.datetime):
        """Function to schedule never_ran being called on a given date"""
        self.sim.schedule_event(HSIEventWrapper(hsi_event=hsi_event, run_hsi=False), tdate)

    def get_mode_appt_constraints(self) -> int:
        """Returns `mode_appt_constraints`. (Should be equal to what is specified by the parameter, but overwrite with
        what was provided in argument if an argument was specified -- provided for backward compatibility/debugging.)"""
        return self._arg_or_param(self.arg_mode_appt_constraints, "mode_appt_constraints")

    @property
    def use_funded_or_actual_staffing(self) -> str:
        """Returns value for `use_funded_or_actual_staffing`."""
        return self._use_funded_or_actual_staffing

    @use_funded_or_actual_staffing.setter
    def use_funded_or_actual_staffing(self, use_funded_or_actual_staffing) -> str:
        """Set value for `use_funded_or_actual_staffing` and update the daily_capabilities accordingly."""
        assert use_funded_or_actual_staffing in ["actual", "funded", "funded_plus"]
        self._use_funded_or_actual_staffing = use_funded_or_actual_staffing
        self.setup_daily_capabilities(self._use_funded_or_actual_staffing)

    def get_priority_policy_initial(self) -> str:
        """Returns `priority_policy`. (Should be equal to what is specified by the parameter, but
        overwrite with what was provided in argument if an argument was specified -- provided for backward
        compatibility/debugging.)"""
        return self._arg_or_param(self.arg_policy_name, "policy_name")

    def load_priority_policy(self, policy):
        if policy != "":
            # Select the chosen policy from dictionary of all possible policies
            Policy_df = self.parameters["priority_rank"][policy]

            # If a policy is adopted, following variable *must* always be taken from policy.
            self.lowest_priority_considered = Policy_df.loc[
                Policy_df["Treatment"] == "lowest_priority_considered", "Priority"
            ].iloc[0]

            # Convert policy dataframe into dictionary to speed-up look-up process (standardizing dtypes to ensure any
            # integers represented as floats are converted to integer dtypes)
            self.priority_rank_dict = Policy_df.set_index("Treatment", drop=True).convert_dtypes().to_dict(
                orient="index")
            del self.priority_rank_dict["lowest_priority_considered"]

    def schedule_hsi_event(
        self,
        hsi_event: "HSI_Event",
        priority: int,
        topen: datetime.datetime,
        tclose: Optional[datetime.datetime] = None,
        do_hsi_event_checks: bool = True,
    ):
        """
        Schedule a health system interaction (HSI) event.

        :param hsi_event: The HSI event to be scheduled.
        :param priority: The priority for the HSI event: 0 (highest), 1 or 2 (lowest)
        :param topen: The earliest date at which the HSI event should run.
        :param tclose: The latest date at which the HSI event should run. Set to one week after ``topen`` if ``None``.
        :param do_hsi_event_checks: Whether to perform sanity checks on the passed ``hsi_event`` argument to check that
         it constitutes a valid HSI event. This is intended for allowing disabling of these checks when scheduling
         multiple HSI events of the same ``HSI_Event`` subclass together, in which case typically performing these
         checks for each individual HSI event of the shared type will be redundant.
        """
        # Clinical time-constraints are embedded in tclose for some modules: do not overwrite their tclose. Otherwise,
        # overwrite tclose if requested (`tclose_overwrite` should be a boolean, not int! Still struggling to get a
        # boolean variable from resource file). If there is no specified tclose time then set this to a week after topen.
        if self.tclose_overwrite == 1 and hsi_event.module.name not in (
            "CareOfWomenDuringPregnancy", "Labour", "PostnatalSupervisor", "NewbornOutcomes"
        ):
            tclose = topen + pd.to_timedelta(self.tclose_days_offset_overwrite, unit="D")
        elif tclose is None:
            tclose = topen + DateOffset(days=7)

        # Check topen is not in the past, and that topen is strictly before tclose
        assert topen >= self.sim.date
        assert topen < tclose

        # If ignoring the priority in scheduling, then over-write the provided priority information with 0; otherwise
        # if a policy is adopted, look-up priority ranking of this treatment_ID in the policy.
        if self.ignore_priority:
            priority = 0
        elif self.priority_policy != "":
            priority = self.enforce_priority_policy(hsi_event=hsi_event)
        assert priority >= 0

        # If priority of HSI_Event lower than the lowest one considered, ignore event in scheduling under mode 2. If the
        # healthsystem is disable_and_reject_all, the HSI will never run. In both cases, schedule for the `never_ran`
        # method on `tclose`.
        if ((self.mode_appt_constraints == 2) and (priority > self.lowest_priority_considered)) or (
            self.disable_and_reject_all
        ):
            self.schedule_to_call_never_ran_on_date(hsi_event=hsi_event, tdate=tclose)
            return

        # If healthsystem is disabled (meaning that HSI can still run), schedule for the `run` method on `topen`.
        if self.disable:
            self.sim.schedule_event(HSIEventWrapper(hsi_event=hsi_event, run_hsi=True), topen)
            return

        # Check that this is a legitimate health system interaction (HSI) event.
        # These checks are only performed when the flag `do_hsi_event_checks` is set to ``True`` to allow disabling
        # when the checks are redundant for example when scheduling multiple HSI events of same `HSI_Event` subclass.
        if do_hsi_event_checks:
            self.check_hsi_event_is_valid(hsi_event)

        # Check that this request is allowable under current policy (i.e. included in service_availability).
        if not self.is_treatment_id_allowed(hsi_event.TREATMENT_ID, self.service_availability):
            # HSI is not allowable under the services_available parameter: run the HSI's 'never_ran' method on tclose.
            self.sim.schedule_event(HSIEventWrapper(hsi_event=hsi_event, run_hsi=False), tclose)
        else:
            # The HSI is allowed and will be added to the HSI_EVENT_QUEUE.
            # Let the HSI gather information about itself (facility_id and appt-footprint time requirements):
            hsi_event.initialise()
            clinic_eligibility = self.get_clinic_eligibility(hsi_event.TREATMENT_ID)

            # Check we recognise requested officers
            for officer in hsi_event.expected_time_requests:
                if officer not in self._daily_capabilities[clinic_eligibility]:
                    logger.warning(
                        key="message",
                        data=f"Unknown officer '{officer}' requested by "
                             f"{hsi_event.__class__.__name__} at time of scheduling."
                    )

            self._add_hsi_event_queue_item_to_hsi_event_queue(
                clinic_eligibility=clinic_eligibility, priority=priority, topen=topen, tclose=tclose,
                hsi_event=hsi_event,
            )

    def _add_hsi_event_queue_item_to_hsi_event_queue(
        self, clinic_eligibility, priority, topen, tclose, hsi_event
    ) -> None:
        """Add an event to the HSI_EVENT_QUEUE."""
        # Create HSIEventQueue Item, including a counter for the number of HSI_Events, to assist with sorting in the
        # queue (NB. the sorting is done ascending and by the order of the items in the tuple).
        self.hsi_event_queue_counter += 1
        rand_queue = (
            self.rng_for_hsi_queue.randint(0, 1000000) if self.randomise_queue else self.hsi_event_queue_counter
        )
        hp.heappush(
            self.HSI_EVENT_QUEUE,
            HSIEventQueueItem(
                priority, topen, rand_queue, self.hsi_event_queue_counter, clinic_eligibility, tclose, hsi_event
            ),
        )

    # This is where the priority policy is enacted
    def enforce_priority_policy(self, hsi_event) -> int:
        """Return priority for HSI_Event based on policy under consideration"""
        priority_ranking = self.priority_rank_dict

        if hsi_event.TREATMENT_ID not in priority_ranking:
            # If treatment is not ranked in the policy, issue a warning and assign the lowest priority by default
            warnings.warn(UserWarning(f"Couldn't find priority ranking for TREATMENT_ID {hsi_event.TREATMENT_ID}"))
            return self.lowest_priority_considered

        # Check whether fast-tracking routes are available for this treatment. If person qualifies for one don't check
        # remaining. Warning: here assuming that the first fast-tracking eligibility encountered will determine the
        # priority to be used. If different fast-tracking channels have different priorities for the same treatment,
        # this will be a problem! First item in Lists is age-related, therefore need to invoke different logic.
        df = self.sim.population.props
        treatment_ranking = priority_ranking[hsi_event.TREATMENT_ID]
        for attribute, fasttrack_code in self.list_fasttrack:
            if treatment_ranking[fasttrack_code] > -1:
                if attribute == "age_exact_years":
                    if df.at[hsi_event.target, attribute] <= 5:
                        return treatment_ranking[fasttrack_code]
                elif df.at[hsi_event.target, attribute]:
                    return treatment_ranking[fasttrack_code]

        return treatment_ranking["Priority"]

    def check_hsi_event_is_valid(self, hsi_event):
        """Check the integrity of an HSI_Event."""
        assert isinstance(hsi_event, HSI_Event)
        assert hsi_event.TREATMENT_ID != ""  # Check that non-empty treatment ID specified
        assert not isinstance(hsi_event.target, Population)  # Check that target is not the entire population

        # This is an individual-scoped HSI event. It must have a correctly formatted EXPECTED_APPT_FOOTPRINT, an
        # acceptable ACCEPTED_FACILITY_LEVEL and a correctly formatted BEDDAYS_FOOTPRINT.
        assert self.appt_footprint_is_valid(hsi_event.EXPECTED_APPT_FOOTPRINT), (
            f"the incorrectly formatted appt_footprint is {hsi_event.EXPECTED_APPT_FOOTPRINT}"
        )
        assert hsi_event.ACCEPTED_FACILITY_LEVEL in self._facility_levels, (
            f"In the HSI with TREATMENT_ID={hsi_event.TREATMENT_ID}, the ACCEPTED_FACILITY_LEVEL (="
            f"{hsi_event.ACCEPTED_FACILITY_LEVEL}) is not recognised."
        )
        self.bed_days.check_beddays_footprint_format(hsi_event.BEDDAYS_FOOTPRINT)

        # Check that the event does not request an appointment at a facility level which is not possible
        assert self._appt_type_by_facLevel[hsi_event.ACCEPTED_FACILITY_LEVEL].issuperset(
            hsi_event.EXPECTED_APPT_FOOTPRINT.keys()
        ), (
            f"An appointment type has been requested at a facility level for "
            f"which it is not possible: TREATMENT_ID={hsi_event.TREATMENT_ID}"
        )

    @staticmethod
    def is_treatment_id_allowed(treatment_id: str, service_availability: list) -> bool:
        """Determine if a treatment_id (specified as a string) can be run (i.e., is within the allowable set of
        treatments, given by `self.service_availability`. The rules are as follows:
         * An empty list means nothing is allowed
         * A list that contains only an asteriks ['*'] means run anything
         * If the list is not empty, then a treatment_id with a first part "FirstAttendance_" is also allowed
         * An entry in the list of the form "A_B_C" means a treatment_id that matches exactly is allowed
         * An entry in the list of the form "A_B_*" means that a treatment_id that begins "A_B_" or "A_B" is allowed
        """
        if not service_availability:
            return False
        if (
            service_availability == ["*"]
            or treatment_id in service_availability
            or treatment_id.startswith("FirstAttendance_")
        ):
            return True

        # Check if treatment_id matches any services specified with wildcard * patterns
        for _s in service_availability:
            if "*" in _s:
                assert _s[-1] == "*", f"Component of service_availability has an asteriks not at the end: {_s}"
                # Split the matching pattern at '_' (knowing that the last component is '*') and the treatment_id into
                # as many components; then check if all the components (that are not asteriks) are the same:
                _s_split = _s.split("_")
                _treatment_id_split = treatment_id.split("_", len(_s_split) - 1)
                if all([(a == b) or (b == "*") for a, b in itertools.zip_longest(_treatment_id_split, _s_split)]):
                    return True
            elif treatment_id == _s:
                # If not "*", comparison is ordinary match between strings
                return True
        return False

    def schedule_batch_of_individual_hsi_events(
        self, hsi_event_class, person_ids, priority, topen, tclose=None, **event_kwargs
    ):
        """Schedule a batch of individual-scoped HSI events of the same type.

        Only performs sanity checks on the HSI event for the first scheduled event
        thus removing the overhead of multiple redundant checks.

        :param hsi_event_class: The ``HSI_Event`` subclass of the events to schedule.
        :param person_ids: A sequence of person ID index values to use as the targets
            of the HSI events being scheduled.
        :param priority: The priority for the HSI events: 0 (highest), 1 or 2 (lowest).
            Either a single value for all events or an iterable of per-target values.
        :param topen: The earliest date at which the HSI events should run. Either a
            single value for all events or an iterable of per-target values.
        :param tclose: The latest date at which the HSI events should run. Set to one
           week after ``topen`` if ``None``. Either a single value for all events or an
           iterable of per-target values.
        :param event_kwargs: Any additional keyword arguments to pass to the
            ``hsi_event_class`` initialiser in addition to ``person_id``.
        """
        # If any of {priority, topen, tclose} are iterable assume correspond to per-target values for corresponding
        # arguments of schedule_hsi_event otherwise use same value for all calls
        priorities = priority if isinstance(priority, Iterable) else repeat(priority)
        topens = topen if isinstance(topen, Iterable) else repeat(topen)
        tcloses = tclose if isinstance(tclose, Iterable) else repeat(tclose)
        for i, (person_id, priority, topen, tclose) in enumerate(zip(person_ids, priorities, topens, tcloses)):
            self.schedule_hsi_event(
                hsi_event=hsi_event_class(person_id=person_id, **event_kwargs),
                priority=priority,
                topen=topen,
                tclose=tclose,
                do_hsi_event_checks=(i == 0),  # Only perform checks for first event
            )

    def appt_footprint_is_valid(self, appt_footprint):
        """Checks that an appointment footprint is in the correct format (a dict with all keys known appointment types
        and all values non-negative). Returns True if valid and False otherwise."""
        return isinstance(appt_footprint, dict) and all(
            k in self._appointment_types and v >= 0 for k, v in appt_footprint.items()
        )

    @property
    def capabilities_today(self) -> dict:
        """
        Returns the capabilities of the health system today: a nested dict giving minutes available in each clinic for
        each officer type in each facility.

        Functions can go in here in the future that could expand the time available, simulating increasing efficiency
        (the concept of a productivity ratio raised by Martin Chalkley). For now this method only multiplies the
        estimated minutes available by the `capabilities_coefficient` scale factor.
        """
        return {
            clinic_name: {fid: cl * self.capabilities_coefficient for fid, cl in clinic_cl.items()}
            for clinic_name, clinic_cl in self._daily_capabilities.items()
        }

    def get_blank_appt_footprint(self):
        """Helper function so that disease modules can easily create their appt_footprints: returns an empty Counter."""
        return Counter()

    def get_facility_info(self, hsi_event) -> FacilityInfo:
        """Helper function to find the facility at which an HSI event will take place based on their district of
        residence and the level of the facility of the HSI."""
        the_district = self.sim.population.props.at[hsi_event.target, "district_of_residence"]
        return self._facilities_for_each_district[hsi_event.ACCEPTED_FACILITY_LEVEL][the_district]

    def get_appt_footprint_as_time_request(self, facility_info: FacilityInfo, appt_footprint: dict):
        """
        This will take an APPT_FOOTPRINT and return the required appointments in terms of the
        time required of each Officer Type in each Facility ID.
        The index will identify the Facility ID and the Officer Type in the same format
        as is used in Daily_Capabilities.
        :params facility_info: The FacilityInfo describing the facility at which the appointment occurs
        :param appt_footprint: The actual appt footprint (optional) if different to that in the HSI event.
        :return: A Counter that gives the times required for each officer-type in each facility_ID, where this time
         is non-zero.
        """
        # Accumulate appointment times for specified footprint using times from appointment times table.
        appt_footprint_times = Counter()
        for appt_type in appt_footprint:
            try:
                appt_info_list = self._appt_times[facility_info.level][appt_type]
            except KeyError as e:
                raise KeyError(
                    f"The time needed for an appointment is not defined for the specified facility level: "
                    f"appt_type={appt_type}, "
                    f"facility_level={facility_info.level}."
                ) from e

            for appt_info in appt_info_list:
                appt_footprint_times[f"FacilityID_{facility_info.id}_Officer_{appt_info.officer_type}"] += (
                    appt_info.time_taken
                )

        return appt_footprint_times

    def record_hsi_event(
        self, hsi_event, actual_appt_footprint=None, did_run=True, priority=None, clinic=None
    ):
        """
        Record the processing of an HSI event, including the actual appointment footprint.
        :param hsi_event: The HSI_Event (containing the initial expectations of footprints)
        :param actual_appt_footprint: The actual Appointment Footprint (if individual event)
        """
        self.write_to_hsi_log(
            event_details=hsi_event.as_namedtuple(actual_appt_footprint),
            person_id=hsi_event.target,
            facility_id=hsi_event.facility_info.id,
            did_run=did_run,
            priority=priority,
            clinic=clinic,
        )

    def write_to_hsi_log(
        self,
        event_details: HSIEventDetails,
        person_id: int,
        facility_id: Optional[int],
        did_run: bool,
        priority: int,
        clinic: str,
    ):
        """Write the log `HSI_Event` (a simple line-list for every HSI event) and add to the summary counter."""
        hsi_record = {
            "Event_Name": event_details.event_name,
            "TREATMENT_ID": event_details.treatment_id,
            "Number_By_Appt_Type_Code": dict(event_details.appt_footprint),
            "Person_ID": person_id,
            "Squeeze_Factor": 0.0,
            "priority": priority,
            "did_run": did_run,
            "Facility_Level": event_details.facility_level if event_details.facility_level is not None else -99,
            "Facility_ID": facility_id if facility_id is not None else -99,
            "Equipment": sorted(event_details.equipment),
            "Clinic": clinic if clinic is not None else "None",
        }

        logger.debug(key="HSI_Event", data=hsi_record, description="record of each HSI event")
        if did_run:
            if self._hsi_event_count_log_period is not None:
                # Do logging for HSI Event using counts of each 'unique type' of HSI event (as defined by
                # `HSIEventDetails`).
                event_details_key = self._hsi_event_details.setdefault(event_details, len(self._hsi_event_details))
                self._hsi_event_counts_log_period[event_details_key] += 1
            # Do logging for 'summary logger'
            self._summary_counter.record_hsi_event(
                treatment_id=event_details.treatment_id,
                hsi_event_name=event_details.event_name,
                appt_footprint=event_details.appt_footprint,
                level=event_details.facility_level,
            )

    def call_and_record_never_ran_hsi_event(self, hsi_event, priority=None, clinic=None):
        """
        Record the fact that an HSI event was never ran (if the person is alive), after invoking its `never_ran`
        function. If this is a fully-defined HSI_Event, it will also record the person and facility.
        :param hsi_event: The HSI_Event (containing the initial expectations of footprints)
        """
        if not self.sim.population.props.at[hsi_event.target, 'is_alive']:
            return
        hsi_event.never_ran()
        fully_defined = hsi_event.facility_info is not None
        self.write_to_never_ran_hsi_log(
            event_details=hsi_event.as_namedtuple(),
            person_id=hsi_event.target if fully_defined else -1,
            facility_id=hsi_event.facility_info.id if fully_defined else -1,
            priority=priority,
            clinic=clinic,
        )

    def write_to_never_ran_hsi_log(
        self, event_details: HSIEventDetails, person_id: int, facility_id: Optional[int], priority: int, clinic: str
    ):
        """Write the log `HSI_Event` and add to the summary counter."""
        logger.debug(
            key="Never_ran_HSI_Event",
            data={
                "Event_Name": event_details.event_name,
                "TREATMENT_ID": event_details.treatment_id,
                "Number_By_Appt_Type_Code": dict(event_details.appt_footprint),
                "Person_ID": person_id,
                "priority": priority,
                "Facility_Level": event_details.facility_level if event_details.facility_level is not None else "-99",
                "Facility_ID": facility_id if facility_id is not None else -99,
                "Clinic": clinic,
            },
            description="record of each HSI event that never ran",
        )
        if self._hsi_event_count_log_period is not None:
            event_details_key = self._never_ran_hsi_event_details.setdefault(
                event_details, len(self._never_ran_hsi_event_details)
            )
            self._never_ran_hsi_event_counts_log_period[event_details_key] += 1
        self._summary_counter.record_never_ran_hsi_event(
            treatment_id=event_details.treatment_id,
            hsi_event_name=event_details.event_name,
            appt_footprint=event_details.appt_footprint,
            level=event_details.facility_level,
        )

    def log_current_capabilities_and_usage(self, clinic_name):
        """
        This will log the percentage of the current capabilities that is used at each Facility Type, according the
        `runnning_total_footprint`. This runs every day.
        """
        current_capabilities = self.capabilities_today[clinic_name]
        cols = ["Total_Minutes_Per_Day", "Minutes_Used"]

        def frac_time_used(df):
            return (df["Minutes_Used"] / df["Total_Minutes_Per_Day"]).replace([np.inf, -np.inf, np.nan], 0.0)

        # Combine the current_capabilities and total_footprint per-officer totals
        comparison = pd.DataFrame(index=current_capabilities.keys())
        comparison["Total_Minutes_Per_Day"] = current_capabilities.values()
        comparison["Minutes_Used"] = pd.Series(self.running_total_footprint[clinic_name], dtype="float64")
        comparison["Minutes_Used"] = comparison["Minutes_Used"].fillna(0.0)
        assert len(comparison) == len(current_capabilities)

        # Compute Fraction of Time Used Overall
        total_available = comparison["Total_Minutes_Per_Day"].sum()
        fraction_time_used_overall = comparison["Minutes_Used"].sum() / total_available if total_available > 0 else 0.0

        # Compute Fraction of Time Used In Each Facility, and by each facID and officer
        facility_id = [_f.split("_")[1] for _f in comparison.index]
        summary_by_fac_id = comparison.groupby(by=facility_id)[cols].sum()
        summary_by_fac_id["Fraction_Time_Used"] = frac_time_used(summary_by_fac_id)
        fraction_time_used_by_facID_and_officer = frac_time_used(comparison)

        # Compute Fraction of Time For Each Officer and level
        officer = [_f.rsplit("Officer_")[1] for _f in comparison.index]
        level = [self._facility_by_facility_id[int(_fac_id)].level.replace("1b", "2") for _fac_id in facility_id]
        summary_by_officer = comparison.groupby(by=[officer, level])[cols].sum()
        summary_by_officer["Fraction_Time_Used"] = frac_time_used(summary_by_officer)
        summary_by_officer.index.names = ["Officer_Type", "Facility_Level"]

        logger.info(
            key="Capacity",
            data={
                "Clinic": clinic_name,
                "Frac_Time_Used_Overall": fraction_time_used_overall,
                "Frac_Time_Used_By_Facility_ID": summary_by_fac_id["Fraction_Time_Used"].to_dict(),
                "Frac_Time_Used_By_OfficerType": flatten_multi_index_series_into_dict_for_logging(
                    summary_by_officer["Fraction_Time_Used"]
                ),
            },
            description="daily summary of utilisation and capacity of health system resources",
        )

        self._summary_counter.record_hs_status(
            fraction_time_used_across_all_facilities_in_this_clinic=fraction_time_used_overall,
            fraction_time_used_by_facID_and_officer_in_this_clinic=fraction_time_used_by_facID_and_officer.to_dict(),
            clinic=clinic_name
        )

    def remove_beddays_footprint(self, person_id):
        # removing bed_days from a particular individual if any
        self.bed_days.remove_beddays_footprint(person_id=person_id)

    def find_events_for_person(self, person_id: int):
        """Find the events in the HSI_EVENT_QUEUE for a particular person.
        :param person_id: the person_id of interest
        :returns list of tuples (date_of_event, event) for that person_id in the HSI_EVENT_QUEUE.

        NB. This is for debugging and testing only - not for use in real simulations as it is slow
        """
        return [
            (ev_tuple.topen, ev_tuple.hsi_event)
            for ev_tuple in self.HSI_EVENT_QUEUE
            if isinstance(ev_tuple.hsi_event.target, (int, np.integer)) and ev_tuple.hsi_event.target == person_id
        ]

    def reset_queue(self):
        """Set the HSI event queue to be empty"""
        self.HSI_EVENT_QUEUE = []
        self.hsi_event_queue_counter = 0

    def get_item_codes_from_package_name(self, package: str) -> dict:
        """Helper function to provide the item codes and quantities in a dict of the form {<item_code>:<quantity>} for
        a given package name."""
        return get_item_codes_from_package_name(self.parameters["item_and_package_code_lookups"], package)

    def get_item_code_from_item_name(self, item: str) -> int:
        """Helper function to provide the item_code (an int) when provided with the name of the item"""
        return get_item_code_from_item_name(self.parameters["item_and_package_code_lookups"], item)

    def override_availability_of_consumables(self, item_codes) -> None:
        """Over-ride the availability (for all months and all facilities) of certain consumables item_codes.
        Note that these changes will *not* persist following a change of the overall modulator of consumables
        availability, `Consumables.availability`.
        :param item_codes: Dictionary of the form {<item_code>: probability_that_item_is_available}
        """
        self.consumables.override_availability(item_codes)

    def override_cons_availability_for_treatment_ids(
        self, treatment_ids: list = None, prob_available: float = None
    ) -> None:
        """
        This function can be called by any module to update the treatment ids for which consumable availability should
        be overridden (in the lists 'owned' by the consumables class) and to provide a probability of availability.

        :param treatment_ids: The treatment ids which should have availability overridden (list)
        :param prob_available: The probability of availability in those treatment_ids (float)
        """
        self.consumables.treatment_ids_overridden = treatment_ids if treatment_ids is not None else []
        if (treatment_ids is not None) and (len(treatment_ids) > 0):
            assert prob_available is not None, "If treatment_ids is provided, prob_available must be provided"
        self.consumables.treatment_ids_overridden_avail = prob_available if prob_available is not None else 0.0

    def _write_counts_to_log_and_reset(self, prefix: str, description: str) -> None:
        """Log the counts of HSI events (that have run, or that never ran, according to `prefix`) in this log period,
        and add these to the cumulative counts."""
        counts_log_period = getattr(self, f"_{prefix}hsi_event_counts_log_period")
        logger_summary.info(
            key=f"{prefix}hsi_event_counts",
            description=(
                f"Counts of the HSI events that {description} in this "
                f"{self._hsi_event_count_log_period} with keys corresponding to integer"
                f" keys recorded in dictionary in hsi_event_details log entry."
            ),
            data={f"{prefix}hsi_event_key_to_counts": dict(counts_log_period)},
        )
        counts_cumulative = getattr(self, f"_{prefix}hsi_event_counts_cumulative")
        counts_cumulative += counts_log_period
        counts_log_period.clear()

    def _write_hsi_event_counts_to_log_and_reset(self):
        self._write_counts_to_log_and_reset("", "have run")

    def _write_never_ran_hsi_event_counts_to_log_and_reset(self):
        self._write_counts_to_log_and_reset("never_ran_", "never ran")

    def _write_all_hsi_event_counts_to_log_and_reset(self, log_period: str) -> None:
        """Write the counts of HSI events that have run and that never ran, if `log_period` is the period over which
        these are accumulated."""
        if self._hsi_event_count_log_period == log_period:
            self._write_hsi_event_counts_to_log_and_reset()
            self._write_never_ran_hsi_event_counts_to_log_and_reset()

    def on_end_of_day(self) -> None:
        """Do jobs to be done at the end of the day (after all HSI run)"""
        self.bed_days.on_end_of_day()
        self._write_all_hsi_event_counts_to_log_and_reset("day")

    def on_end_of_month(self) -> None:
        """Do jobs to be done at the end of the month (after all HSI run)"""
        self._write_all_hsi_event_counts_to_log_and_reset("month")

    def on_end_of_year(self) -> None:
        """Write to log the current states of the summary counters and reset them."""
        # If we are at the end of the year preceeding the mode switch, and if wanted to rescale capabilities to capture
        # effective availability as was recorded, on average, in the past year, do so here.
        if (self.sim.date.year == self.parameters["year_mode_switch"] - 1) and self.parameters[
            "scale_to_effective_capabilities"
        ]:
            self._rescale_capabilities_to_capture_effective_capability()
        self._summary_counter.write_to_log_and_reset_counters()
        self.consumables.on_end_of_year()
        self.bed_days.on_end_of_year()
        self._write_all_hsi_event_counts_to_log_and_reset("year")

        # Record equipment usage for the year, for each facility
        self._record_general_equipment_usage_for_year()

    def do_all_required_officers_have_nonzero_capabilities(self, expected_time_requests, clinic)-> bool:
        """Check if all officers required by the appt footprint are available to perform the HSI"""
        clinic_capabilities = self.capabilities_today[clinic]
        for officer in expected_time_requests:
            if clinic_capabilities.get(officer, 0.0) == 0.0:
                return False
        return True

    def _call_did_not_run_and_hold_over(
        self, item: HSIEventQueueItem, hold_over: List[HSIEventQueueItem], log_never_ran: bool = False
    ) -> None:
        """Call `did_not_run` for the HSI event of a queue item that cannot run: if this returns no response or a True
        signal, add the item to the hold-over queue (otherwise -- the disease module returns False -- the event is not
        rescheduled and will not run). Then log that the event did not run. With `log_never_ran` (mode 2), an event
        that will not be rescheduled is instead logged as never ran."""
        event = item.hsi_event
        if event.did_not_run() is not False:
            hp.heappush(hold_over, item)
        elif log_never_ran:
            fully_defined = event.facility_info is not None
            self.write_to_never_ran_hsi_log(
                event_details=event.as_namedtuple(),
                person_id=event.target if fully_defined else -1,
                facility_id=event.facility_info.id if fully_defined else -1,
                priority=item.priority,
                clinic=item.clinic_eligibility,
            )
            return
        self.record_hsi_event(
            hsi_event=event,
            actual_appt_footprint=event.EXPECTED_APPT_FOOTPRINT,
            did_run=False,
            priority=item.priority,
            clinic=item.clinic_eligibility,
        )

    def _issue_bed_days_to_hsi_event(self, event) -> None:
        """Compute the bed days that are allocated to this HSI and provide this information to the HSI; then check that
        a facility has been assigned to this HSI."""
        if sum(event.BEDDAYS_FOOTPRINT.values()):
            event._received_info_about_bed_days = self.bed_days.issue_bed_days_according_to_availability(
                facility_id=self.bed_days.get_facility_id_for_beds(persons_id=event.target),
                footprint=event.BEDDAYS_FOOTPRINT,
            )
        assert event.facility_info is not None, (
            f"Cannot run HSI {event.TREATMENT_ID} without facility_info being defined."
        )

    def run_individual_level_events_in_mode_1(
        self, _list_of_individual_hsi_event_tuples: List[HSIEventQueueItem]
    ) -> List:
        """Run a list of individual level events. Returns: list of events that did not run (maybe an empty list)."""
        _to_be_held_over = list()
        assert self.mode_appt_constraints == 1

        for item in _list_of_individual_hsi_event_tuples:
            clinic = item.clinic_eligibility
            event = item.hsi_event
            # store appt_footprint before running
            _appt_footprint_before_running = event.EXPECTED_APPT_FOOTPRINT

            # In this mode, all HSI Events run provided all required officers have non-zero capabilities
            if event.expected_time_requests and not self.do_all_required_officers_have_nonzero_capabilities(
                event.expected_time_requests, clinic=clinic
            ):
                self._call_did_not_run_and_hold_over(item, _to_be_held_over)
                continue

            self._issue_bed_days_to_hsi_event(event)

            # Run the HSI event (allowing it to return an updated appt_footprint, which is checked for its formatting;
            # if no actual footprint is returned, take the expected initial declaration as the actual)
            actual_appt_footprint = event.run(squeeze_factor=0.0)
            if actual_appt_footprint is not None:
                assert self.appt_footprint_is_valid(actual_appt_footprint)
            else:
                actual_appt_footprint = _appt_footprint_before_running

            # Update load factors, and write to the log
            self.running_total_footprint[clinic].update(self.get_appt_footprint_as_time_request(
                facility_info=event.facility_info, appt_footprint=actual_appt_footprint
            ))
            self.record_hsi_event(
                hsi_event=event,
                actual_appt_footprint=actual_appt_footprint,
                did_run=True,
                priority=item.priority,
                clinic=clinic
            )

        return _to_be_held_over

    def _record_general_equipment_usage_for_year(self):
        """This event is called at the end of each year and records the general equipment usage for the year, for each
        facility_id."""
        general_equipment_by_facility_level = {
            "1a": self.equipment.from_pkg_names("General_FacilityLevel_1a_and_1b"),
            "1b": self.equipment.from_pkg_names("General_FacilityLevel_1a_and_1b"),
            "2": self.equipment.from_pkg_names("General_FacilityLevel_2"),
        }
        for fac in self._facility_by_facility_id.values():
            self.equipment.record_use_of_equipment(
                facility_id=fac.id, item_codes=general_equipment_by_facility_level.get(fac.level, set())
            )

    def _get_total_counts(self, prefix: str) -> Counter:
        """Total counts of details of HSI events (that have run, or that never ran, according to `prefix`) so far in
        simulation. If in middle of log period the counts for the log period will not be empty and so overall total
        counts is sums of cumulative counts and counts for the log period."""
        if self._hsi_event_count_log_period is None:
            return Counter()
        total_counts = (
            getattr(self, f"_{prefix}hsi_event_counts_cumulative") + getattr(self, f"_{prefix}hsi_event_counts_log_period")
        )
        return Counter({
            event_details: total_counts[event_details_key]
            for event_details, event_details_key in getattr(self, f"_{prefix}hsi_event_details").items()
        })

    @property
    def hsi_event_counts(self) -> Counter:
        """Counts of details of HSI events which have run so far in simulation.

        Returns a ``Counter`` instance with keys ``HSIEventDetail`` named tuples
        corresponding to details of HSI events that have run over simulation so far.
        """
        return self._get_total_counts("")

    @property
    def never_ran_hsi_event_counts(self) -> Counter:
        """Counts of details of HSI events which never ran so far in simulation.

        Returns a ``Counter`` instance with keys ``HSIEventDetail`` named tuples
        corresponding to details of HSI events that have never ran over simulation so far.
        """
        return self._get_total_counts("never_ran_")


class HealthSystemScheduler(RegularEvent, PopulationScopeEventMixin):
    """
    This is the HealthSystemScheduler. It is an event that occurs every day and must be the LAST event of the day.
    It inspects the calls on the healthsystem and commissions event to occur that are consistent with the
    healthsystem's capabilities for the following day, given assumptions about how this decision is made.

    N.B. Events scheduled for the same day will occur that day, but after those which were scheduled on an earlier date.

        The overall Prioritization algorithm is:
        * Look at events in order (the order is set by the heapq: see `schedule_hsi_event`)
        * Ignore if the current data is before topen
        * Remove and do nothing if tclose has expired
        * Run any  population-level HSI events
        * For an individual-level HSI event, check if there are sufficient health system capabilities to run the event

    If the event is to be run, then the following events occur:
        * The HSI event itself is run.
        * The occurrence of the event is logged
        * The resources used are 'occupied' (if individual level HSI event)
        * Other disease modules are alerted of the occurrence of the HSI event (if individual level HSI event)

    Here is where we can have multiple types of assumption regarding how these capabilities are modelled.
    """

    def __init__(self, module: HealthSystem):
        super().__init__(module, frequency=DateOffset(days=1), priority=Priority.END_OF_DAY)

    @staticmethod
    def _is_last_day_of_the_year(date):
        return (date.month == 12) and (date.day == 31)

    @staticmethod
    def _is_last_day_of_the_month(date):
        return date.month != (date + pd.DateOffset(days=1)).month

    def _get_events_due_today(self) -> List:
        """Interrogate the HSI_EVENT queue to remove and return the events due today"""
        due_today = list()
        is_alive = self.sim.population.props.is_alive

        # Traverse the queue and split events into the two lists (due-individual, not_due)
        while len(self.module.HSI_EVENT_QUEUE) > 0:
            event = hp.heappop(self.module.HSI_EVENT_QUEUE)

            if self.sim.date > event.tclose:
                # The event has expired (after tclose) having never been run. Call the 'never_ran' function
                self.module.call_and_record_never_ran_hsi_event(hsi_event=event.hsi_event, priority=event.priority)

            elif not is_alive[event.hsi_event.target]:
                # if the person who is the target is no longer alive, do nothing more, i.e. remove from queue
                continue

            elif self.sim.date < event.topen:
                # The event is not yet due (before topen). In mode 1, all events have the same priority and are,
                # therefore, sorted by date. Put this event back and exit.
                hp.heappush(self.module.HSI_EVENT_QUEUE, event)
                break

            else:
                # The event is now due to run today and the person is confirmed to be still alive: add it to the list
                # of events due today. NB. These list is ordered by priority and then due date
                due_today.append(event)

        return due_today

    def process_events_mode_1(self, hold_over: List[HSIEventQueueItem]) -> None:
        # Get the events that are due today (until there are none)
        while list_of_individual_hsi_event_tuples_due_today := self._get_events_due_today():
            # For each individual level event, check whether the equipment it has already declared is available. If it
            # is not, then call the HSI's never_run function, and do not take it forward for running; if it is then
            # add it to the list of events to run.
            events_with_essential_equipment = list()
            for item in list_of_individual_hsi_event_tuples_due_today:
                if not item.hsi_event.is_all_declared_equipment_available:
                    self.module.call_and_record_never_ran_hsi_event(hsi_event=item.hsi_event, priority=item.priority)
                else:
                    events_with_essential_equipment.append(item)

            # Try to run the list of individual-level events that have their essential equipment
            hold_over.extend(self.module.run_individual_level_events_in_mode_1(events_with_essential_equipment))

    def process_events_mode_2(self, hold_over: List[HSIEventQueueItem]) -> None:
        capabilities_monitor = {
            clinic: Counter(clinic_cl) for clinic, clinic_cl in self.module.capabilities_today.items()
        }

        ## For each clinic, pull out the facility and officer type with non-zero capabilities.
        set_capabilities_still_available = defaultdict(set)
        for clinic_name, clinic_val in capabilities_monitor.items():
            for facility_officer_id, facility_officer_id_capabilities in clinic_val.items():
                if facility_officer_id_capabilities > 0:
                    set_capabilities_still_available[clinic_name].add(facility_officer_id)

        # Here use different approach for appt_mode_constraints = 2: rather than collecting events
        # due today all at once, run event immediately at time of querying. This ensures that no
        # artificial "midday effects" are introduced when evaluating priority policies.

        # To avoid repeated dataframe accesses in subsequent loop, assemble set of alive
        # person IDs as one-off operation, exploiting the improved efficiency of
        # boolean-indexing of a Series compared to row-by-row access. From benchmarks
        # converting Series to list before converting to set is ~2x more performant than
        # direct conversion to set, while checking membership of set is ~10x quicker
        # than checking membership of Pandas Index object and ~25x quicker than checking
        # membership of list
        alive_persons = set(self.sim.population.props.index[self.sim.population.props.is_alive].to_list())

        list_of_events_not_due_today = list()

        # Traverse the queue and run events due today until have capabilities still available.
        # (If none of the officers in the country are still available for today, there is no point in going through
        # the queue any longer. This will make things slower for tests/small simulations, but should be of significant
        # help in the case of large simulations in mode_appt_constraints = 2 where number of people in the queue for
        # today >> resources available for that day. This would be faster done by facility.)
        while len(self.module.HSI_EVENT_QUEUE) > 0 and len(set_capabilities_still_available) > 0:
            # Read the tuple and remove from heapq
            next_event_tuple = hp.heappop(self.module.HSI_EVENT_QUEUE)
            event = next_event_tuple.hsi_event
            # Check the clinic for event's treatment-id
            event_clinic = next_event_tuple.clinic_eligibility
            capabilities_still_available = set_capabilities_still_available[event_clinic]

            if self.sim.date > next_event_tuple.tclose:
                # The event has expired (after tclose) having never been run. Call the 'never_ran' function
                self.module.call_and_record_never_ran_hsi_event(hsi_event=event, priority=next_event_tuple.priority)

            elif event.target not in alive_persons:
                # if the person who is the target is no longer alive, do nothing more, i.e. remove from heapq
                pass

            elif self.sim.date < next_event_tuple.topen:
                # The event is not yet due (before topen)
                hp.heappush(list_of_events_not_due_today, next_event_tuple)

                if next_event_tuple.priority == self.module.lowest_priority_considered:
                    # If the next event is not due and has the lowest allowed priority, then stop looking
                    # through the heapq as all other events will also not be due.
                    break

            elif not capabilities_still_available.issuperset(event.expected_time_requests):
                # The event is now due to run today and the person is confirmed to be still alive, but some of the
                # officers required have run out: do not run.
                self.module._call_did_not_run_and_hold_over(next_event_tuple, hold_over, log_never_ran=True)

            else:
                # Officers still available: run event immediately. Note: in current logic, a little overtime is
                # allowed to run last event of the day. This seems more realistic than medical staff leaving earlier
                # than planned if seeing another patient would take them into overtime.

                # Retrieve officers&facility required for HSI
                original_call = event.expected_time_requests

                # Notes-to-self: Shouldn't this be done after checking the footprint?
                self.module._issue_bed_days_to_hsi_event(event)

                # Check if equipment declared is available. If not, call `never_ran` and do not run the
                # event. (`continue` returns flow to beginning of the `while` loop)
                if not event.is_all_declared_equipment_available:
                    self.module.call_and_record_never_ran_hsi_event(
                        hsi_event=event,
                        priority=next_event_tuple.priority,
                        clinic=next_event_tuple.clinic_eligibility,
                    )
                    continue

                # Expected appt footprint before running event
                _appt_footprint_before_running = event.EXPECTED_APPT_FOOTPRINT
                # Run event & get actual footprint
                actual_appt_footprint = event.run(squeeze_factor=0.0)

                # Check if the HSI event returned updated_appt_footprint, and if so adjust original_call
                if actual_appt_footprint is not None:
                    # check its formatting, and update call that will be used to compute capabilities used
                    assert self.module.appt_footprint_is_valid(actual_appt_footprint)
                    updated_call = self.module.get_appt_footprint_as_time_request(
                        facility_info=event.facility_info, appt_footprint=actual_appt_footprint
                    )
                else:
                    actual_appt_footprint = _appt_footprint_before_running
                    updated_call = original_call

                # Subtract this from capabilities used so-far today
                capabilities_monitor[event_clinic].subtract(updated_call)

                # If any of the officers have run out of time by performing this hsi,
                # remove them from list of available officers.
                for officer in updated_call:
                    if capabilities_monitor[event_clinic][officer] <= 0:
                        if officer in capabilities_still_available:
                            capabilities_still_available.remove(officer)
                        else:
                            logger.warning(
                                key="message",
                                data=(
                                    f"{event.TREATMENT_ID} actual_footprint requires different"
                                    f"officers than expected_footprint."
                                ),
                            )

                # Update today's footprint based on actual call
                self.module.running_total_footprint[event_clinic].update(updated_call)

                # Write to the log
                self.module.record_hsi_event(
                    hsi_event=event,
                    actual_appt_footprint=actual_appt_footprint,
                    did_run=True,
                    priority=next_event_tuple.priority,
                    clinic=event_clinic,
                )

        # In previous iteration, we stopped querying the queue once capabilities
        # were exhausted, so here we traverse the queue again to ensure that if any events expired were
        # left unchecked they are properly removed from the queue, and did_not_run() is invoked for all
        # postponed events. (This should still be more efficient than querying the queue as done in
        # mode_appt_constraints = 1 while ensuring mid-day effects are avoided.)
        # We also schedule a call_never_run for any HSI below the lowest_priority_considered,
        # in case any of them where left in the queue due to a transition from mode 1 to mode 2
        while len(self.module.HSI_EVENT_QUEUE) > 0:
            # Read the tuple and remove from heapq
            next_event_tuple = hp.heappop(self.module.HSI_EVENT_QUEUE)
            event = next_event_tuple.hsi_event

            # If the priority of the event is lower than lowest_priority_considered, schedule a call_never_ran
            # on tclose regardless of whether appt is due today or any other time. (Although in mode 2 HSIs with
            # priority > lowest_priority_considered are never added to the queue, some such HSIs may still be present
            # in the queue if mode 2 was preceded by a period in mode 1).
            if next_event_tuple.priority > self.module.lowest_priority_considered:
                self.module.schedule_to_call_never_ran_on_date(hsi_event=event, tdate=next_event_tuple.tclose)

            elif self.sim.date > next_event_tuple.tclose:
                # The event has expired (after tclose) having never been run. Call the 'never_ran' function
                self.module.call_and_record_never_ran_hsi_event(
                    hsi_event=event, priority=next_event_tuple.priority, clinic=next_event_tuple.clinic_eligibility
                )

            elif event.target not in alive_persons:
                # if the person who is the target is no longer alive, do nothing more, i.e. remove from heapq
                pass

            elif self.sim.date < next_event_tuple.topen:
                # The event is not yet due (before topen). Do not stop querying the queue here if we have
                # reached the lowest_priority_considered, as we want to make sure HSIs with lower priority
                # (which may have been scheduled during a prior mode 1 period) are flushed from the queue.
                hp.heappush(list_of_events_not_due_today, next_event_tuple)

            else:
                # In previous iteration, have already run all the events for today that could run
                # given capabilities available, so put back any remaining events due today to the
                # hold_over queue as it would not be possible to run them today.
                self.module._call_did_not_run_and_hold_over(next_event_tuple, hold_over, log_never_ran=True)

        # add events from the list_of_events_not_due_today back into the queue
        while len(list_of_events_not_due_today) > 0:
            hp.heappush(self.module.HSI_EVENT_QUEUE, hp.heappop(list_of_events_not_due_today))

    def apply(self, population):
        # Refresh information ready for new day:
        self.module.bed_days.on_start_of_day()
        self.module.consumables.on_start_of_day(self.sim.date)

        # Compute footprint that arise from in-patient bed-days, and write to the log that these in-patient
        # appointments were needed
        inpatient_appts = self.module.bed_days.get_inpatient_appts()
        inpatient_footprints = Counter()
        for _fac_id, _footprint in inpatient_appts.items():
            inpatient_footprints.update(
                self.module.get_appt_footprint_as_time_request(
                    facility_info=self.module._facility_by_facility_id[_fac_id], appt_footprint=_footprint
                )
            )
        for _fac_id, _inpatient_appts in inpatient_appts.items():
            self.module.write_to_hsi_log(
                event_details=HSIEventDetails(
                    event_name="Inpatient_Care",
                    module_name="HealthSystem",
                    treatment_id="Inpatient_Care",
                    facility_level=self.module._facility_by_facility_id[_fac_id].level,
                    appt_footprint=tuple(sorted(_inpatient_appts.items())),
                    beddays_footprint=(),
                    equipment=tuple(),  # Equipment is normally a set, but this has to be hashable.
                ),
                person_id=-1,
                facility_id=_fac_id,
                priority=-1,
                clinic=str(None),
                did_run=True,
            )

        # Restart the total footprint of all calls - and across all clinics - today.
        # Important: Here we assign all inpatient bed-days to the GenericClinic
        self.module.running_total_footprint = defaultdict(Counter)
        self.module.running_total_footprint["GenericClinic"] = inpatient_footprints
        

        # Create hold-over list. This will hold events that cannot occur today before they are added back to the queue.
        hold_over = list()

        if self.module.mode_appt_constraints == 1:
            # Run all events due today, repeating the check for due events until none are due
            # (this allows for HSI that are added to the queue in the course of other HSI
            # for this today to be run this day).
            self.process_events_mode_1(hold_over)

        elif self.module.mode_appt_constraints == 2:
            self.process_events_mode_2(hold_over)

        # -- End-of-day activities --
        # Add back to the HSI_EVENT_QUEUE heapq all those events which are still eligible to run but which did not run
        while len(hold_over) > 0:
            hp.heappush(self.module.HSI_EVENT_QUEUE, hp.heappop(hold_over))

        # Log total usage of the facilities
        for clinic in self.module._clinic_names:
            ## In general there should not be any discrepancy between self.module._clinic_names and keys of
            ## self.module.capabilities_today. But this can happen e.g. during testing because
            ## self.module.capabilities_today only get structured during setup of daily capabilities.
            if clinic in self.module.capabilities_today:
                self.module.log_current_capabilities_and_usage(clinic)

        # Trigger jobs to be done at the end of the day (after all HSI run), the end of month (if last day of the
        # month) and the end of year (if last day of the year)
        self.module.on_end_of_day()
        if self._is_last_day_of_the_month(self.sim.date):
            self.module.on_end_of_month()
        if self._is_last_day_of_the_year(self.sim.date):
            self.module.on_end_of_year()


# ---------------------------------------------------------------------------
#   Logging
# ---------------------------------------------------------------------------


class HealthSystemSummaryCounter:
    """Helper class to keep running counts of HSI and the state of the HealthSystem and logging summaries."""

    def __init__(self):
        self._reset_internal_stores()

    def _reset_internal_stores(self) -> None:
        """Create empty versions of the data structures used to store a running records."""
        levels = ("0", "1a", "1b", "2", "3", "4")

        # Running records of the `TREATMENT_ID`s and of the Appointments (also split by facility_level) of `HSI_Event`s
        # that have run; as above, for `HSI_Event`s that have a non-blank appointment footprint; and, as above, for
        # `HSI_Event`s that never ran (to monitor shortcoming of Health System).
        self._treatment_ids = defaultdict(int)
        self._appts = defaultdict(int)
        self._appts_by_level = {_level: defaultdict(int) for _level in levels}
        self._no_blank_appt_treatment_ids = defaultdict(int)
        self._no_blank_appt_appts = defaultdict(int)
        self._no_blank_appt_by_level = {_level: defaultdict(int) for _level in levels}
        self._never_ran_treatment_ids = defaultdict(int)
        self._never_ran_appts = defaultdict(int)
        self._never_ran_appts_by_level = {_level: defaultdict(int) for _level in levels}

        self._frac_time_used_overall = defaultdict(list)  # Running record of the usage of the healthcare system
        self._sum_of_daily_frac_time_used_by_facID_and_officer = defaultdict(Counter)

    def record_hsi_event(
        self, treatment_id: str, hsi_event_name: str, appt_footprint: Counter, level: str
    ) -> None:
        """Add information about an `HSI_Event` to the running summaries (counting the treatment_id and each type of
        appointment, also separately for non-blank appointment footprints)."""
        self._treatment_ids[treatment_id] += 1
        if len(appt_footprint):
            self._no_blank_appt_treatment_ids[treatment_id] += 1
        for appt_type, number in appt_footprint:
            self._appts[appt_type] += number
            self._appts_by_level[level][appt_type] += number
            self._no_blank_appt_appts[appt_type] += number
            self._no_blank_appt_by_level[level][appt_type] += number

    def record_never_ran_hsi_event(
        self, treatment_id: str, hsi_event_name: str, appt_footprint: Counter, level: str
    ) -> None:
        """Add information about a never-ran `HSI_Event` to the running summaries."""
        self._never_ran_treatment_ids[treatment_id] += 1
        for appt_type, number in appt_footprint:
            self._never_ran_appts[appt_type] += number
            self._never_ran_appts_by_level[level][appt_type] += number

    def record_hs_status(
        self,
        fraction_time_used_across_all_facilities_in_this_clinic: float,
        fraction_time_used_by_facID_and_officer_in_this_clinic: Dict[str, float],
        clinic: str
    ) -> None:
        """Record a current status metric of the HealthSystem (the fraction of all healthcare worker time that is
        used)."""
        self._frac_time_used_overall[clinic].append(fraction_time_used_across_all_facilities_in_this_clinic)
        for facID_and_officer, fraction_time in fraction_time_used_by_facID_and_officer_in_this_clinic.items():
            self._sum_of_daily_frac_time_used_by_facID_and_officer[clinic][facID_and_officer] += fraction_time

    def write_to_log_and_reset_counters(self):
        """Log summary statistics reset the data structures. This usually occurs at the end of the year."""
        logger_summary.info(
            key="HSI_Event",
            description="Counts of the HSI_Events that have occurred in this calendar year by TREATMENT_ID, "
            "and counts of the 'Appt_Type's that have occurred in this calendar year."
            "Squeeze factors are always assumed to be 0.",
            data={
                "TREATMENT_ID": self._treatment_ids,
                "Number_By_Appt_Type_Code": self._appts,
                "Number_By_Appt_Type_Code_And_Level": self._appts_by_level,
                "squeeze_factor": {t_id: 0.0 for t_id, v in self._treatment_ids.items()},
            },
        )
        logger_summary.info(
            key="HSI_Event_non_blank_appt_footprint",
            description="Same as for key 'HSI_Event' but limited to HSI_Event that have non-blank footprints",
            data={
                "TREATMENT_ID": self._no_blank_appt_treatment_ids,
                "Number_By_Appt_Type_Code": self._no_blank_appt_appts,
                "Number_By_Appt_Type_Code_And_Level": self._no_blank_appt_by_level,
            },
        )
        logger_summary.info(
            key="Never_ran_HSI_Event",
            description="Counts of the HSI_Events that never ran in this calendar year by TREATMENT_ID, "
            "and the respective 'Appt_Type's that have not occurred in this calendar year.",
            data={
                "TREATMENT_ID": self._never_ran_treatment_ids,
                "Number_By_Appt_Type_Code": self._never_ran_appts,
                "Number_By_Appt_Type_Code_And_Level": self._never_ran_appts_by_level,
            },
        )
        logger_summary.info(
            key="Capacity",
            description="The fraction of all the healthcare worker time that is used each day, averaged over this "
            "calendar year.",
            data={
                "average_Frac_Time_Used_Overall": {
                    clinic: np.mean(values) for clinic, values in self._frac_time_used_overall.items()
                },
                # <-- leaving space here for additional summary measures that may be needed in the future.
            },
        )

        # Log mean of 'fraction time used by facID and officer' from daily entries from the previous year for each
        # clinic
        for clinic in self._frac_time_used_overall.keys():
            logger_summary.info(
                key="Capacity_By_FacID_and_Officer",
                description="The fraction of healthcare worker time that is used each day, averaged over this "
                "calendar year, for each officer type at each facility.",
                data=flatten_multi_index_series_into_dict_for_logging(self.frac_time_used_by_facID_and_officer(clinic)),
            )

        self._reset_internal_stores()

    def frac_time_used_by_facID_and_officer(
        self,
        clinic: str,
        facID_and_officer: Optional[str] = None,
    ) -> Union[float, pd.Series]:
        """Average fraction of time used by facID and officer since last reset (using the number of daily entries in
        `self._frac_time_used_overall` as proxy for number of days in past year). If `facID_and_officer` is not provided
        (left to default to `None`) then a pd.Series with a multi-index is returned giving the result for all of
        them."""
        if facID_and_officer is not None:
            return (
                self._sum_of_daily_frac_time_used_by_facID_and_officer[clinic][facID_and_officer]
                / len(self._frac_time_used_overall[clinic])
            )
        mean_frac_time_used = {
            _facID_and_officer: v / len(self._frac_time_used_overall[clinic])
            for _facID_and_officer, v in self._sum_of_daily_frac_time_used_by_facID_and_officer[clinic].items()
        }
        return pd.Series(
            index=pd.MultiIndex.from_tuples([(clinic, key) for key in mean_frac_time_used.keys()],
                                            names=["clinic", "facID_and_officer"]),
            data=mean_frac_time_used.values(),
        ).sort_index()


class HealthSystemChangeParameters(Event, PopulationScopeEventMixin):
    """Event that causes certain internal parameters of the HealthSystem to be changed; specifically:
        * `cons_availability`
        * `equip_availability`
        * `use_funded_or_actual_staffing`
    Note that no checking is done here on the suitability of values of each parameter."""

    def __init__(self, module: HealthSystem, parameters_to_change: List):
        super().__init__(module)
        assert isinstance(module, HealthSystem)

        self.supported_parameters = ["cons_availability", "equip_availability", "use_funded_or_actual_staffing"]
        if not all(param in self.supported_parameters for param in parameters_to_change):
            raise ValueError(
                f"parameters_to_change can only contain the following values: {self.supported_parameters}. "
                f"Received: {parameters_to_change}"
            )

        self.parameters_to_change = parameters_to_change

    def apply(self, population):
        p = self.module.parameters
        if "cons_availability" in self.parameters_to_change:
            self.module.consumables.availability = p["cons_availability_postSwitch"]
        if "equip_availability" in self.parameters_to_change:
            self.module.equipment.availability = p["equip_availability_postSwitch"]
        if "use_funded_or_actual_staffing" in self.parameters_to_change:
            self.module.use_funded_or_actual_staffing = p["use_funded_or_actual_staffing_postSwitch"]


class DynamicRescalingHRCapabilities(RegularEvent, PopulationScopeEventMixin):
    """This event exists to scale the daily capabilities assumed at fixed time intervals"""

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(years=1))
        # Store population size at initiation (when this class is created, at the start of the simulation)
        self.last_year_pop_size = self.current_pop_size

        # Store the sequence of updates as a dict of the form
        #   {<year_of_change>: {`dynamic_HR_scaling_factor`: float, `scale_HR_by_popsize`: bool}}
        self.scaling_values = (
            self.module.parameters["yearly_HR_scaling"][self.module.parameters["yearly_HR_scaling_mode"]]
            .set_index("year")
            .to_dict("index")
        )

    @property
    def current_pop_size(self) -> float:
        """Returns current population size"""
        return self.sim.population.props.is_alive.sum()

    def _get_most_recent_year_specified_for_a_change_in_configuration(self) -> int:
        """Get the most recent year (in the past), for which there is an entry in `parameters['yearly_HR_scaling']`."""
        years = np.array(list(self.scaling_values.keys()))
        return years[years <= self.sim.date.year].max()

    def apply(self, population):
        """Do the scaling on the capabilities based on instruction that is in force at this time (the latest entry in
        the `parameters['yearly_HR_scaling']`): by the specified factor and, if requested, also for the population
        growth that has occurred since the last year."""
        this_year_pop_size = self.current_pop_size
        config = self.scaling_values.get(self._get_most_recent_year_specified_for_a_change_in_configuration())
        for clinic_cl in self.module._daily_capabilities.values():
            for cl in clinic_cl:
                clinic_cl[cl] *= config["dynamic_HR_scaling_factor"]
                if config["scale_HR_by_popsize"]:
                    clinic_cl[cl] *= this_year_pop_size / self.last_year_pop_size

        # Save current population size as that for 'last year'.
        self.last_year_pop_size = this_year_pop_size


def _facility_id_and_officer_type_from_key(key: str):
    """Extract the facility ID and officer type from a key of the form "FacilityID_<id>_Officer_<officer_type>"."""
    matches = re.match(r"FacilityID_(\w+)_Officer_(\w+)", key)
    return int(matches.group(1)), matches.group(2)


class ConstantRescalingHRCapabilities(Event, PopulationScopeEventMixin):
    """This event exists to scale the daily capabilities, with a factor for each Officer Type at each Facility_Level."""

    def __init__(self, module):
        super().__init__(module)

    def apply(self, population):
        # Get the set of scaling_factors that are specified by the 'HR_scaling_by_level_and_officer_type_mode'
        # assumption
        p = self.module.parameters
        factors = p["HR_scaling_by_level_and_officer_type_table"][
            p["HR_scaling_by_level_and_officer_type_mode"]].set_index("Officer_Category")
        for clinic_cl in self.module._daily_capabilities.values():
            for officer in clinic_cl.keys():
                facility_id, officer_type = _facility_id_and_officer_type_from_key(officer)
                level = self.module._facility_by_facility_id[facility_id].level
                clinic_cl[officer] *= factors.at[officer_type, f"L{level}_factor"]


class RescaleHRCapabilities_ByDistrict(Event, PopulationScopeEventMixin):
    """This event exists to scale the daily capabilities, with a factor for each district."""

    def __init__(self, module):
        super().__init__(module)

    def apply(self, population):
        # Get the set of scaling_factors that are specified by 'HR_scaling_by_district_mode'
        p = self.module.parameters
        factor_by_district = (
            p["HR_scaling_by_district_table"][p["HR_scaling_by_district_mode"]].set_index("District").to_dict()
        )
        for clinic_cl in self.module._daily_capabilities.values():
            for officer in clinic_cl.keys():
                facility_id, _ = _facility_id_and_officer_type_from_key(officer)
                district = self.module._facility_by_facility_id[facility_id].district
                if district in factor_by_district:
                    clinic_cl[officer] *= factor_by_district[district]


class HealthSystemChangeMode(RegularEvent, PopulationScopeEventMixin):
    """This event exists to change the priority policy adopted by the
    HealthSystem at a given year."""

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(years=100))

    def apply(self, population):
        health_system: HealthSystem = self.module
        preswitch_mode = health_system.mode_appt_constraints

        # Change mode_appt_constraints
        health_system.mode_appt_constraints = health_system.parameters["mode_appt_constraints_postSwitch"]

        # If we've changed from mode 1 to mode 2, switch ignore_priority back to False and update the priority for
        # every HSI event in the queue
        if preswitch_mode == 1 and health_system.mode_appt_constraints == 2:
            health_system.ignore_priority = False

            updated_events: List[HSIEventQueueItem] = []
            while health_system.HSI_EVENT_QUEUE:
                event = hp.heappop(health_system.HSI_EVENT_QUEUE)
                clinic_eligibility = health_system.get_clinic_eligibility(event.hsi_event.TREATMENT_ID)
                enforced_priority = health_system.enforce_priority_policy(event.hsi_event)

                # If the priority is different, wrap it up with the new priority - everything else is the same
                if event.priority != enforced_priority:
                    event = event._replace(priority=enforced_priority, clinic_eligibility=clinic_eligibility)
                updated_events.append(event)

            # Add all the events back in the event queue (in reverse order)
            for event in reversed(updated_events):
                hp.heappush(health_system.HSI_EVENT_QUEUE, event)

        logger.info(
            key="message",
            data=f"Switched mode at sim date: {self.sim.date}Now using mode: {self.module.mode_appt_constraints}",
        )


class HealthSystemLogger(RegularEvent, PopulationScopeEventMixin):
    """This event runs at the start of each year and does any logging jobs for the HealthSystem module."""

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(years=1))

    def apply(self, population):
        """Things to do at the start of the year"""
        self.log_number_of_staff()

    def log_number_of_staff(self):
        """Write to the summary log with the counts of staff (by cadre/facility/level) taking into account:
        * Any scaling of capabilities that has taken place, year-by-year, or cadre-by-cadre
        * Any re-scaling that has taken place at the transition into Mode 2.
        """
        hs = self.module  # HealthSystem module

        # Compute staff counts from available capabilities (hs.capabilities_today) and daily capabilities per staff,
        # both of which would have been rescaled to current efficiency levels if scale_to_effective_capabilities=True
        # This returns the number of staff counts normalised by the self.capabilities_coefficient parameter
        current_staff_count = {}
        for clinic in sorted(hs._daily_capabilities):
            current_staff_count[clinic] = {}
            for fid in sorted(hs._daily_capabilities[clinic]):
                denom = hs._daily_capabilities_per_staff[clinic][fid]
                current_staff_count[clinic][fid] = 0 if denom == 0 else hs._daily_capabilities[clinic][fid] / denom

        logger_summary.info(
            key="number_of_hcw_staff",
            description="The number of hcw_staff this year",
            data=current_staff_count,
        )
