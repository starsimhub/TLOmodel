"""
Test whether the system runs under multiple configurations of the healthsystem.

This test file is focussed on the overall function of the module and its behaviour in Mode 1.

(TLO's tests read the detailed log of each HSI, which the port does not write; these read the counts of HSIs that
ran, `hs.counts`, the summary logs, or record which people each HSI ran for.)
"""
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.hsi_events import get_details_of_defined_hsi_events
from tlo.analysis.utils import get_filtered_treatment_ids, parse_log_file
from tlo.core import resources
from tlo.methods import (
    chronicsyndrome,
    demography,
    enhanced_lifestyle,
    healthseekingbehaviour,
    healthsystem,
    mockitis,
    simplified_births,
    symptommanager,
)
from tlo.methods.fullmodel import fullmodel
from tlo.methods.healthsystem import HSI, HealthSystem

resourcefilepath = resources

start_date = Date(2010, 1, 1)
end_date = Date(2012, 1, 1)
popsize = 200

quiet = dict(suppress_stdout=True)


class DummyModule(Module):
    pass


class RecordingHSI(HSI):
    """ An HSI that records the people it ran for, the `info` of each, and the day """
    TREATMENT_ID = 'Dummy'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{}]

    def __init__(self, module):
        super().__init__(module)
        self.ran = []

    def apply(self, uids, info):
        self.ran.extend(zip(uids.tolist(), np.asarray(info).tolist(), [self.module.day] * len(uids)))


def treatment_ids_that_ran(sim) -> Set[str]:
    return {t for c in sim.healthsystem.counts.values() for t, n in c.items() if n > 0}


def resources_with_files(tmpdir, files: dict) -> Path:
    """ A copy of the resource files (as links), with some files replaced: {path relative to the resources: text} """
    root = Path(tmpdir) / 'resources_copy'
    replaced = {Path(p) for p in files}
    parents = {q for p in replaced for q in p.parents}

    def mirror(src: Path, rel: Path):
        (root / rel).mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            r = rel / f.name
            if r in replaced:
                continue
            if r in parents:
                mirror(f, r)
            else:
                (root / r).symlink_to(f)

    mirror(resources, Path('.'))
    for p, text in files.items():
        (root / p).write_text(text)
    return root


def generic_clinic(hs, caps=None):
    """ The staff time of the GenericClinic (TLO's `capabilities_today['GenericClinic']`), by facility and officer """
    caps = hs.capabilities_today() if caps is None else caps
    return np.split(caps, len(hs.clinics))[hs.clinics.index('GenericClinic')].ravel()


def test_using_parameter_or_argument_to_set_service_availability(seed):
    """
    Check that can set service_availability through argument or through parameter.
    Should be equal to what is specified by the parameter, but overwrite with what was provided in argument if an
    argument was specified -- provided for backward compatibility.)
    """
    # No specification with argument --> everything is available
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(demography.Demography(), healthsystem.HealthSystem())
    sim.make_initial_population(n=100)
    sim.simulate(end_date=start_date + pd.DateOffset(days=0))
    assert sim.modules["HealthSystem"].service_availability == ["*"]

    # Editing parameters --> that is reflected in what is used
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    service_availability_params = ["HSI_that_begin_with_A*", "HSI_that_begin_with_B*"]
    sim.register(demography.Demography(), healthsystem.HealthSystem())
    sim.modules["HealthSystem"].parameters["Service_Availability"] = service_availability_params
    sim.make_initial_population(n=100)
    sim.simulate(end_date=start_date + pd.DateOffset(days=0))
    assert sim.modules["HealthSystem"].service_availability == service_availability_params

    # Editing parameters, but with an argument provided to module --> argument over-writes parameter edits
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    service_availability_arg = ["HSI_that_begin_with_C*"]
    sim.register(demography.Demography(), healthsystem.HealthSystem(service_availability=service_availability_arg))
    sim.modules["HealthSystem"].parameters["Service_Availability"] = service_availability_params
    sim.make_initial_population(n=100)
    sim.simulate(end_date=start_date + pd.DateOffset(days=0))
    assert sim.modules["HealthSystem"].service_availability == service_availability_arg


@pytest.mark.slow
def test_run_with_healthsystem_no_disease_modules_defined(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(service_availability=["*"], capabilities_coefficient=1.0, mode_appt_constraints=2),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        simplified_births.SimplifiedBirths(),
    )
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    assert len(sim.people.alive.uids) > 0


def test_all_treatment_ids_defined_in_priority_policies(seed, tmpdir):
    """Check that all treatment_IDs included in the fullmodel have been assigned a priority
    in each of the priority policies that could be considered."""
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(*fullmodel())
    sim.make_initial_population(n=100)
    hs = sim.modules["HealthSystem"]

    clean_set_of_filtered_treatment_ids = set([i.replace("_*", "") for i in get_filtered_treatment_ids()])
    # Manually add treatment_IDs which are not found by get_filtered_treatment_ids
    clean_set_of_filtered_treatment_ids.add("Alri_Pneumonia_Treatment_Inpatient")
    clean_set_of_filtered_treatment_ids.add("Alri_Pneumonia_Treatment_Inpatient_Followup")
    clean_set_of_filtered_treatment_ids.add("DeliveryCare_Comprehensive")

    policy_names = sorted(p.stem for p in hs.policies.glob('*.csv'))
    assert len(policy_names) > 0
    for policy_name in policy_names:
        hs.load_priority_policy(policy_name)
        policy = list(hs.priority_rank.index)
        assert not pd.Series(policy).duplicated().any()  # Check that no duplicates are included in priority input file
        assert set(policy) == clean_set_of_filtered_treatment_ids, policy_name  # Check that all treatment_ids defined
        #                                                                         are allowed for in policy


@pytest.mark.slow
def test_run_no_interventions_allowed(tmpdir, seed):
    # There should be no events run or scheduled
    sim = Simulation(start_date=start_date, seed=seed, log_config={
        "filename": "log", "directory": tmpdir, "suppress_stdout": True,
        "custom_levels": {"*": logging.INFO, "tlo.methods.healthsystem": logging.DEBUG}})
    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(service_availability=[], capabilities_coefficient=1.0, mode_appt_constraints=2),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        mockitis.Mockitis(),
        chronicsyndrome.ChronicSyndrome(),
        simplified_births.SimplifiedBirths(),
    )
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    output = parse_log_file(sim.log_filepath)

    # Do the checks for the healthsystem
    assert (output["tlo.methods.healthsystem"]["Capacity"]["Frac_Time_Used_Overall"] == 0.0).all()
    assert len(sim.healthsystem.queue.flush().uids) == 0
    assert not treatment_ids_that_ran(sim)

    # Do the checks for the symptom manager: some symptoms should be registered
    sm = sim.symptommanager
    alive = sim.people.alive.uids
    assert any((sm.state(s)[alive] != 0).any() for s in sm.symptoms)

    # Check that no one was cured of mockitis:
    assert not (sim.mockitis.mi_status[alive] == sim.mockitis.mi_status.code('P')).any()  # No cures


@pytest.mark.slow
def test_run_in_with_hs_disabled(tmpdir, seed):
    # All events should run but no logging from healthsystem
    sim = Simulation(start_date=start_date, seed=seed, log_config={
        "filename": "log", "directory": tmpdir, "suppress_stdout": True,
        "custom_levels": {"tlo.methods.healthsystem": logging.DEBUG}})
    sim.register(
        demography.Demography(),
        simplified_births.SimplifiedBirths(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(service_availability=["*"], capabilities_coefficient=1.0, mode_appt_constraints=2,
                                  disable=True),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        mockitis.Mockitis(),
        chronicsyndrome.ChronicSyndrome(),
    )
    sim.make_initial_population(n=2000)
    sim.simulate(end_date=end_date)

    output = parse_log_file(sim.log_filepath, level=logging.DEBUG)

    # Do the checks
    hs_log = output.get("tlo.methods.healthsystem", {})
    assert "HSI_Event" not in hs_log  # HealthSystem no logging
    assert "Consumables" not in hs_log  # HealthSystem no logging
    assert "Capacity" not in hs_log  # HealthSystem no logging
    mi = sim.mockitis
    n = sim.people.uid.len_used
    assert not np.isnan(mi.mi_date_cure.raw[:n]).all()  # At least some cures occurred (through HS)
    assert (mi.mi_status.raw[:n] == mi.mi_status.code('P')).any()  # At least some mockitis cure have occurred


def one_person_per_district(sim):
    """ Put person i in district i, for each district; returns their uids, by district number """
    uids = sim.people.alive.uids[:len(sim.demography.districts)]
    assert len(uids) == len(sim.demography.districts)
    sim.demography.district_of_residence[uids] = np.arange(len(uids))
    return uids


def which_appts_run(seed, **hs_kwargs) -> pd.DataFrame:
    """ For each appointment type, at each level at which it is offered, for a person in each district, whether an HSI
    with that appointment runs on the day it is scheduled (one day's run, with every HSI scheduled at once) """
    offered = pd.read_csv(resourcefilepath / 'healthsystem' / 'human_resources' / 'definitions' /
                          'ResourceFile_ApptType_By_FacLevel.csv').set_index('Appt_Type_Code')
    appts = list(offered.index)

    class DummyHSIEvent(RecordingHSI):
        TREATMENT_ID = "DummyHSIEvent"
        FOOTPRINTS = [{appt: 1} for appt in appts]

    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(demography.Demography(), healthsystem.HealthSystem(capabilities_coefficient=1.0, **hs_kwargs),
                 DummyModule())
    sim.make_initial_population(n=40)
    sim.initialise(end_date=start_date + pd.DateOffset(days=1))
    hs = sim.healthsystem
    uids = one_person_per_district(sim)
    hsi = DummyHSIEvent(sim.modules['DummyModule'])

    combos = []
    for col in offered.columns:
        level = col.split("_")[-1]
        for appt in offered.index[offered[col]]:
            first = len(combos)
            combos.extend(dict(level=level, appt_type=appt, district=d) for d in sim.demography.districts)
            hs.schedule(hsi, uids, topen=0, tclose=1, priority=1, level=level, footprint=appts.index(appt),
                        info=np.arange(first, len(combos)))

    sim.run_simulation_to(to_date=sim.end_date)
    results = pd.DataFrame(combos)
    results['hsi_did_run'] = False
    results.loc[[info for _, info, _ in hsi.ran], 'hsi_did_run'] = True
    return results


@pytest.mark.slow
def test_all_appt_types_can_run(seed):
    """Check that if an appointment type is declared as one that can run at a facility-type of level `x` that it can
    run at the level for persons in any district."""
    results = which_appts_run(seed, mode_appt_constraints=1, use_funded_or_actual_staffing="funded_plus")
    assert len(results) > 0
    error_msg = [f"The HSI did not run: level={r.level}, appt_type={r.appt_type}, district={r.district}"
                 for r in results.loc[~results.hsi_did_run].itertuples()]
    assert 0 == len(error_msg), error_msg


def test_HealthSystemChangeParameters(seed, tmpdir):
    """Check that the switches of the parameters of the HealthSystem (TLO's event `HealthSystemChangeParameters`) can
    change the internal parameters of the HealthSystem, and that this is effectual in the case of consumables. (The
    switches happen on the 1st January of a year, so the simulation starts on 29th December.)"""
    test_parameters = {
        "cons_availability": "all",
        "cons_availability_postSwitch": "none",
        "equip_availability": "all",
        "equip_availability_postSwitch": "default",
        "use_funded_or_actual_staffing": "funded_plus",
        "use_funded_or_actual_staffing_postSwitch": "actual",
    }
    initial_parameters = {k: test_parameters[k] for k in
                          ["cons_availability", "equip_availability", "use_funded_or_actual_staffing"]}
    new_parameters = {k: test_parameters[f"{k}_postSwitch"] for k in initial_parameters}
    start = Date(2010, 12, 29)

    class HSI_Dummy(RecordingHSI):
        TREATMENT_ID = "Dummy"
        FOOTPRINTS = [{"Over5OPD": 1, "Under5OPD": 1}]
        BEDDAYS_FOOTPRINT = {"general_bed": 2}

        def apply(self, uids, info):
            m = self.module
            hs = self.hs
            m.params_by_day[m.day] = {
                "cons_availability": hs.cons_availability,
                "equip_availability": hs.equipment.availability,
                "use_funded_or_actual_staffing": next(k for k, v in hs.all_capabilities.items()
                                                      if v is hs.capabilities),
            }
            m.consumables_by_day[m.day] = self.get_consumables(uids, item_codes=list(range(100)),
                                                               return_individual_results=True)
            hs.schedule(self, uids, topen=m.day + 1)

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            self.params_by_day, self.consumables_by_day = {}, {}
            self.sim.healthsystem.schedule(HSI_Dummy(self), [0], topen=0)

    sim = Simulation(start_date=start, seed=seed, log_config=quiet)
    sim.register(demography.Demography(), healthsystem.HealthSystem(**initial_parameters), Module_(),
                 sort_modules=False, check_all_dependencies=False)
    # In order to ensure that parameter switch relies on values stored in module parameters, rather than instance
    # variables, overwrite 'postSwitch' parameters here
    for k, v in test_parameters.items():
        if k not in initial_parameters:
            sim.modules["HealthSystem"].parameters[k] = v
    for k in ["year_cons_availability_switch", "year_equip_availability_switch",
              "year_use_funded_or_actual_staffing_switch"]:
        sim.modules["HealthSystem"].parameters[k] = 2011
    sim.make_initial_population(n=100)
    sim.simulate(end_date=start + pd.DateOffset(days=7))

    m = sim.modules["Module_"]
    assert m.params_by_day[0] == initial_parameters
    assert m.params_by_day[4] == new_parameters
    assert all(v.all() for v in m.consumables_by_day[0].values())  # All consumables available at start
    assert not any(v.any() for v in m.consumables_by_day[4].values())  # No consumables available after the change


def test_is_treatment_id_allowed():
    """Check the pattern matching in `is_treatment_id_allowed` works as expected."""
    hs = HealthSystem()

    # An empty list means nothing is allowed
    assert not hs.is_treatment_id_allowed("Hiv", [])

    # A list that contains only an asteriks ['*'] means run anything
    assert hs.is_treatment_id_allowed("Hiv", ["*"])

    # If the list is not empty, then a treatment_id with a first part "FirstAttendance_" is also allowed
    assert hs.is_treatment_id_allowed("FirstAttendance_Em", ["A_B_C_D_E"])
    assert not hs.is_treatment_id_allowed("FirstAttendance_Em", [])

    # An entry in the list of the form "A_B_C" means a treatment_id that matches exactly is allowed
    assert hs.is_treatment_id_allowed("A", ["A", "B_C_D", "E_F_G_H"])
    assert hs.is_treatment_id_allowed("B_C_D", ["A", "B_C_D", "E_F_G_H"])

    assert not hs.is_treatment_id_allowed("A_", ["A", "B_C_D", "E_F_G_H"])
    assert not hs.is_treatment_id_allowed("E_F_G", ["E", "E_F", "E_F_G_H"])

    # An entry in the list of the form "A_B_*" means that a treatment_id that begins "A_B_" or "A_B" is allowed
    assert hs.is_treatment_id_allowed("Hiv_X", ["Hiv_*"])
    assert hs.is_treatment_id_allowed("Hiv_Y", ["Hiv_*"])
    assert hs.is_treatment_id_allowed("Hiv_A_B_C", ["Hiv_A_B_*"])
    assert hs.is_treatment_id_allowed("Hiv_A_B", ["Hiv_A_B_*"])
    assert hs.is_treatment_id_allowed("Hiv_A_B_C_D", ["Hiv_A_B_C_*"])
    assert hs.is_treatment_id_allowed("Hiv_A_B_C", ["Hiv_A_B_C_*"])
    assert hs.is_treatment_id_allowed("Hiv_X_1_2_3_4", ["Hiv_X_*"])
    assert hs.is_treatment_id_allowed("Hiv_X_1_2_3_4", ["Hiv_*"])

    assert not hs.is_treatment_id_allowed("Hiv_X", ["Hiv_A_*"])
    assert not hs.is_treatment_id_allowed("Hiv_Y", ["Y_*"])
    assert not hs.is_treatment_id_allowed("Hiv_A_B_C", ["Hiv_X_B_C_*"])
    assert not hs.is_treatment_id_allowed("Hiv_A_B_C", ["Hiv1_A_B_C_*"])
    assert not hs.is_treatment_id_allowed("Hiv_X_1_2_3_4", ["Hiv_Y_*"])
    assert not hs.is_treatment_id_allowed("A", ["A_B_C_*"])

    # (An asteriks that is not preceded by an "_" has no effect is allowing treatment_ids).
    assert not hs.is_treatment_id_allowed("Hiv_A_B", ["Hiv*"])
    assert not hs.is_treatment_id_allowed("Hiv", ["Hiv*"])

    # (And no confusion about stubs that are similar...)
    assert hs.is_treatment_id_allowed("Epi", ["Epi_*"])
    assert not hs.is_treatment_id_allowed("Epilepsy", ["Epi_*"])
    assert not hs.is_treatment_id_allowed("Epi", ["Epilepsy_*"])
    assert hs.is_treatment_id_allowed("Epilepsy", ["Epilepsy_*"])
    assert hs.is_treatment_id_allowed("Epi", ["Epi", "Epilepsy_*"])
    assert hs.is_treatment_id_allowed("Epilepsy", ["Epi", "Epilepsy_*"])


def all_defined_treatment_ids():
    """ The TREATMENT_IDs of the HSIs defined, with those set per instance that `get_details_of_defined_hsi_events()`
    misses (see test_all_treatment_ids_defined_in_priority_policies) """
    return sorted(set([i.treatment_id for i in get_details_of_defined_hsi_events()])
                  | {"Alri_Pneumonia_Treatment_Outpatient", "PostnatalCare_Comprehensive"})


def run_fullmodel(seed, tmpdir=None, n=500, days=7, service_availability=None, **hs_kwargs):
    """ A short run of the full model, with the HSIs that run counted each day """
    log_config = {"filename": "tmpfile", "directory": tmpdir, "suppress_stdout": True} if tmpdir else quiet
    sim = Simulation(start_date=start_date, seed=seed, log_config=log_config)
    sim.register(*fullmodel(module_kwargs={"HealthSystem": dict(hsi_event_count_log_period="day", **hs_kwargs)}))
    if service_availability is not None:
        sim.modules["HealthSystem"].parameters["Service_Availability"] = service_availability  # Change parameter
    sim.modules["HealthSystem"].parameters["cons_availability"] = "default"
    sim.make_initial_population(n=n)
    sim.simulate(end_date=start_date + pd.DateOffset(days=days))
    return sim


@pytest.mark.slow
def test_manipulation_of_service_availability(seed, tmpdir):
    """Check that the parameter `service_availability` can be used to allow/disallow certain `TREATMENT_ID`s.
    N.B. This is setting service_availability through a change in parameter, as would be done by BatchRunner."""
    generic_first_appts = {
        "FirstAttendance_NonEmergency",
        "FirstAttendance_Emergency",
        "FirstAttendance_SpuriousEmergencyCare",
    }

    def get_set_of_treatment_ids_that_run(service_availability) -> Set[str]:
        return treatment_ids_that_ran(run_fullmodel(seed, service_availability=service_availability))

    # Run model with everything available by default using "*"
    everything = get_set_of_treatment_ids_that_run(service_availability=["*"])
    assert len(everything) > 0

    # Run model with everything specified individually
    all_treatment_ids = all_defined_treatment_ids()
    assert everything == get_set_of_treatment_ids_that_run(service_availability=all_treatment_ids)

    # Run model with nothing available
    assert set() == get_set_of_treatment_ids_that_run(service_availability=[])

    # Only allow 'Hiv_Test' (Not `Hiv_Treatment`)
    assert {"Hiv_Test"} == get_set_of_treatment_ids_that_run(service_availability=["Hiv_Test_*"]) - generic_first_appts

    # Allow all `Hiv` things (but nothing else)
    hiv_hsi_events = {
        "Hiv_Test",
        "Hiv_Treatment",
        "Hiv_Prevention_Circumcision",
        "Hiv_Prevention_Infant",
        "Hiv_Prevention_Prep",
        "Hiv_PalliativeCare",
    }
    returned_treatment_ids = get_set_of_treatment_ids_that_run(service_availability=["Hiv_*"])
    assert returned_treatment_ids.intersection(hiv_hsi_events), \
        "None of the expected treatment IDs are found in the returned set"

    # Allow all except `Hiv_Test`
    run_everything_except_hiv_test = get_set_of_treatment_ids_that_run(
        service_availability=list(everything - {"Hiv_Test"}))
    assert "Hiv_Test" not in run_everything_except_hiv_test
    assert len(run_everything_except_hiv_test.union(everything))

    # Allow all except `Hiv_Treatment`
    run_everything_except_hiv_treatment = get_set_of_treatment_ids_that_run(
        service_availability=list(everything - {"Hiv_Treatment"}))
    assert "Hiv_Treatment" not in run_everything_except_hiv_treatment
    assert len(run_everything_except_hiv_treatment.union(everything))

    # Allow all except `HIV*`
    run_everything_except_hiv_anything = get_set_of_treatment_ids_that_run(
        service_availability=[x for x in everything if not x.startswith("Hiv")])
    assert "Hiv_Treatment" not in run_everything_except_hiv_anything
    assert "Hiv_Test" not in run_everything_except_hiv_anything
    assert len(run_everything_except_hiv_anything.union(everything))


def test_hsi_run_on_same_day_if_scheduled_for_same_day(seed, tmpdir):
    """An HSI which is scheduled for the current day should run on the current day. This should be the case
    whether the HSI is scheduled when the simulation starts, by a regular event, or by an HSI. Test this in
    mode 1 and 2."""

    class DummyHSI_To_Run_On_Same_Day(RecordingHSI):
        """HSI that will demonstrate it has been run (`info` says where it was scheduled from)."""
        TREATMENT_ID = "DummyHSI_To_Run_On_Same_Day"

    class DummyHSI_To_Run_On_First_Day_Of_Simulation(RecordingHSI):
        """HSI that schedules another HSI for the same day"""
        TREATMENT_ID = "DummyHSI_To_Run_On_First_Day_Of_Simulation"

        def apply(self, uids, info):
            super().apply(uids, info)
            self.hs.schedule(self.module.same_day, uids, topen=self.module.day, info=2)

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            self.same_day = DummyHSI_To_Run_On_Same_Day(self)
            self.first_day = DummyHSI_To_Run_On_First_Day_Of_Simulation(self)
            hs = self.sim.healthsystem
            hs.schedule(self.same_day, [0], topen=0, info=0)  # Schedule the HSI to run on the same day
            hs.schedule(self.first_day, [0], topen=0)  # Schedule an HSI that will schedule a further HSI
            self.regular(self.event, years=1000)  # An event that will schedule an HSI to run on the same day

        def event(self):
            self.sim.healthsystem.schedule(self.same_day, [0], topen=self.day, info=1)

    for mode in (1, 2):
        sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
        sim.register(
            demography.Demography(),
            healthsystem.HealthSystem(mode_appt_constraints=mode, capabilities_coefficient=10000.0, disable=False,
                                      cons_availability="all"),
            Module_(),
            check_all_dependencies=False,
        )
        sim.make_initial_population(n=100)
        sim.simulate(end_date=sim.start_date + pd.DateOffset(days=5))

        # Check that all HSIs ran on the same day, the first day of the simulation.
        m = sim.modules["Module_"]
        ran = m.same_day.ran + m.first_day.ran
        assert 4 == len(ran)  # 4 HSI should have occurred
        assert sorted(info for _, info, _ in m.same_day.ran) == [0, 1, 2]
        assert all(day == 0 for _, _, day in ran)


def test_hsi_event_queue_expansion_and_querying(seed, tmpdir):
    """The correct number of HSIs scheduled for today should be found in the queue. (The order in which they run, by
    priority, opening day and a random number, is checked by `test_mode_appt_constraints2_on_healthsystem` in
    test_healthsystem_hrh.py.)"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(
        demography.Demography(),
        healthsystem.HealthSystem(randomise_queue=True, disable=False, cons_availability="all"),
        DummyModule(),
        check_all_dependencies=False,
    )
    sim.make_initial_population(n=100)
    sim.initialise(end_date=start_date + pd.DateOffset(days=40))
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=5))
    hs = sim.healthsystem
    hsi = RecordingHSI(sim.modules["DummyModule"])
    rng = np.random.default_rng(seed % 2**32)
    today = hs.day + 1  # The next day to run

    Ntoday = 10
    Nlater = 90
    for _ in range(Nlater):
        hs.schedule(hsi, [0], topen=today + rng.integers(1, 30), priority=rng.integers(0, 3))
    for _ in range(Ntoday):
        hs.schedule(hsi, [0], topen=today, priority=rng.integers(0, 3))

    # Check that the correct number of HSIs are due today
    q = hs.queue.flush()
    assert (q.topen <= today).sum() == Ntoday
    assert len(q.uids) == Ntoday + Nlater

    # And that those are the ones that run today
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(today) + 1))
    assert len(hsi.ran) == Ntoday


def check_appts_that_do_not_run(results):
    """ The appointments that do not run in mode 1 are those that need staff who are not there (TLO's file) """
    mfl = pd.read_csv(resourcefilepath / "healthsystem/organisation/ResourceFile_Master_Facilities_List.csv")
    appts_not_run = pd.read_csv(
        resourcefilepath
        / "healthsystem/human_resources/definitions/ResourceFile_Appts_That_Require_HCW_Who_Are_Not_Present.csv"
    )
    appts_not_run = (
        appts_not_run.drop(columns="Officer_Category")
        .drop_duplicates()
        .rename(columns={"HR_Scenario": "use_funded_or_actual_staffing", "Facility_Level": "level",
                         "Appt_Type_Code": "appt_type", "Fail_District_Or_CenHos": "district"})
    )
    appts_not_run = appts_not_run[["use_funded_or_actual_staffing", "level", "appt_type", "district"]]

    # With the merging of levels '1b' and '2' (and labelling them '2'), the only HSI expected not to be able to run at
    # levels '1b' and '2' are those that cannot happen at EITHER level '1b' OR '2'.
    _levels_at_which_appts_dont_run = appts_not_run.groupby(
        by=["use_funded_or_actual_staffing", "appt_type", "district"]
    )["level"].sum()
    _levels_at_which_appts_dont_run = _levels_at_which_appts_dont_run.drop(
        _levels_at_which_appts_dont_run.index[_levels_at_which_appts_dont_run.isin(["1b", "2"])]
    )
    appts_not_run = _levels_at_which_appts_dont_run.reset_index().dropna()
    appts_not_run["level"] = appts_not_run["level"].replace({"21b": "2"})
    appts_not_run_level2 = appts_not_run.loc[appts_not_run.level == "2"].copy()
    appts_not_run_level2["level"] = "1b"
    appts_not_run = pd.concat([appts_not_run, appts_not_run_level2])
    appts_not_run = appts_not_run[["use_funded_or_actual_staffing", "level", "appt_type", "district"]]

    districts_per_region = (
        mfl[["District", "Region"]].drop_duplicates().dropna(axis="index", how="any").set_index("District", drop=True)
    )
    districts_per_region["CenHos"] = "Referral Hospital_" + districts_per_region["Region"]
    districts_per_cenhos = districts_per_region["CenHos"].T.to_dict()
    results_alt = results.copy()
    results_alt.loc[results_alt["level"] == "4", "district"] = "Zomba Mental Hospital"
    results_alt.loc[results_alt["level"] == "3", "district"] = results_alt.loc[
        results_alt["level"] == "3", "district"].replace(districts_per_cenhos)
    results_alt = results_alt.loc[(results_alt["mode_appt_constraints"] == 1) & (~results_alt["hsi_did_run"])].drop(
        columns=["mode_appt_constraints", "hsi_did_run"])

    def collapse_into_set_of_strings(df: pd.DataFrame) -> Set:
        return {"|".join(row) for _, row in df[appts_not_run.columns].astype(str).iterrows()}

    assert collapse_into_set_of_strings(results_alt) == collapse_into_set_of_strings(appts_not_run)


@pytest.mark.slow
def test_which_hsi_can_run(seed):
    """This test confirms whether HSI with each Appointment Type can run at each facility, under the different modes
    of the HealthSystem and the different assumptions for the HR resources. (TLO also checked the squeeze factors,
    which are always zero.)"""
    results = []
    for mode_appt_constraints in (1, 2):
        for use_funded_or_actual_staffing in ("actual", "funded", "funded_plus"):
            r = which_appts_run(seed, mode_appt_constraints=mode_appt_constraints,
                                use_funded_or_actual_staffing=use_funded_or_actual_staffing)
            results.append(r.assign(mode_appt_constraints=mode_appt_constraints,
                                    use_funded_or_actual_staffing=use_funded_or_actual_staffing))
    results = pd.concat(results, ignore_index=True)

    def did_run(mode, staffing):
        return results.loc[(results["mode_appt_constraints"] == mode)
                           & (results["use_funded_or_actual_staffing"] == staffing), "hsi_did_run"]

    # mode 1 - funded_plus -> every hsi runs
    assert did_run(1, "funded_plus").all()

    # mode 1 - actual, funded -> some don't run (the ones we expect, i.e., where the HCW is not there)
    assert not did_run(1, "actual").all(), "Mode 1: Some HSI under actual hr scenario did not run"
    assert not did_run(1, "funded").all(), "Mode 1: Some HSI under funded hr scenario did not run"
    check_appts_that_do_not_run(results)

    # mode 2 - an HSI that cannot run in mode 1 (the staff are not there) cannot run in mode 2 either. (Here all the
    # HSIs compete for the staff's time on one day, so some that could run alone do not: TLO ran one at a time.)
    for staffing in ("actual", "funded", "funded_plus"):
        assert did_run(2, staffing).any()
        assert not (did_run(2, staffing).values & ~did_run(1, staffing).values).any()


@pytest.mark.slow
def test_determinism_of_hsi_that_run_and_consumables_availabilities(seed, tmpdir):
    """Check that two runs of model with the same seed gives the same sequence of HSI that run and the same
    availability of consumables."""

    def get_hsi_log_and_consumables_state():
        sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
        sim.register(*fullmodel(module_kwargs={"HealthSystem": dict(hsi_event_count_log_period="day")}))
        sim.modules["HealthSystem"].parameters["Service_Availability"] = ["*"]
        sim.modules["HealthSystem"].parameters["cons_availability"] = "default"
        sim.make_initial_population(n=1_000)
        sim.initialise(end_date=start_date + pd.DateOffset(days=7))

        # The availability of consumables on the first day
        hs = sim.healthsystem
        alive = sim.people.alive.uids
        consumables_state_at_init = {code: hs.item_available(alive, code, '1a').tolist() for code in [0, 1, 2, 4]}

        sim.run_simulation_to(to_date=sim.end_date)
        return {
            "consumables_state_at_init": consumables_state_at_init,
            "hsi_event": {y: dict(c) for y, c in hs.counts.items()},
            "details": dict(hs.details),
        }

    first_run = get_hsi_log_and_consumables_state()
    assert sum(first_run["hsi_event"][2010].values()) > 0

    # Check that all runs (with the same seed to simulation) are identical to the first run
    for _ in range(2):
        next_run = get_hsi_log_and_consumables_state()
        assert next_run == first_run


@pytest.mark.slow
def test_service_availability_can_be_set_using_list_of_treatment_ids_and_asterisk(seed, tmpdir):
    """Check the two identical runs of model can be produced when the service_availability is set using ['*'] and when
    using the list of TREATMENT_IDs that are defined. Repeated for with and without randomisation of the HSI Event
    queue."""

    def get_hsi_log(service_availability, randomise_hsi_queue):
        sim = run_fullmodel(seed, service_availability=service_availability, randomise_queue=randomise_hsi_queue)
        return {y: dict(c) for y, c in sim.healthsystem.counts.items()}, dict(sim.healthsystem.details)

    all_treatment_ids = all_defined_treatment_ids()
    for _randomise_hsi_queue in (False, True):
        run_with_asterisk = get_hsi_log(service_availability=["*"], randomise_hsi_queue=_randomise_hsi_queue)
        run_with_list = get_hsi_log(service_availability=all_treatment_ids, randomise_hsi_queue=_randomise_hsi_queue)
        assert sum(run_with_asterisk[0][2010].values()) > 0
        assert run_with_asterisk == run_with_list


def test_HR_scaling_by_level_and_officer_type_assumption(seed, tmpdir):
    """Check that we can use the parameter `HR_scaling_by_level_and_officer_type_mode` to manipulate the minutes of
    time available for healthcare workers."""

    def get_capabilities_today(HR_scaling_by_level_and_officer_type_mode: str) -> np.ndarray:
        sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
        sim.register(demography.Demography(), healthsystem.HealthSystem())
        sim.modules["HealthSystem"].parameters["HR_scaling_by_level_and_officer_type_mode"] = \
            HR_scaling_by_level_and_officer_type_mode
        sim.modules["HealthSystem"].parameters["year_HR_scaling_by_level_and_officer_type"] = 2010
        sim.make_initial_population(n=100)
        sim.simulate(end_date=start_date + pd.DateOffset(days=1))
        return generic_clinic(sim.healthsystem)

    caps = {mode: get_capabilities_today(mode) for mode in ("default", "data", "custom")}

    # Check that the custom assumption (multiplying all capabilities by 0.5) gives expected result
    assert np.allclose(caps["custom"], caps["default"] * 0.5)

    # Check that the "data" assumptions leads to changes in the capabilities (of any direction)
    assert not np.allclose(caps["data"], caps["default"])


def get_initial_capabilities(seed) -> np.ndarray:
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(demography.Demography(), healthsystem.HealthSystem())
    sim.make_initial_population(n=100)
    sim.initialise(end_date=start_date)
    return generic_clinic(sim.healthsystem)


def run_with_yearly_HR_scaling(seed, yearly_HR_scaling: pd.DataFrame, end) -> tuple:
    """ The capabilities at the end of a run with a table of yearly HR scaling (TLO's parameter `yearly_HR_scaling`),
    and the growth of the population """
    sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
    sim.register(demography.Demography(), healthsystem.HealthSystem(), simplified_births.SimplifiedBirths())
    sim.modules["HealthSystem"].hr_scaling = yearly_HR_scaling.set_index("year")
    popsize = 100
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end)
    return generic_clinic(sim.healthsystem), len(sim.people.alive.uids) / popsize


def test_dynamic_HR_scaling(seed, tmpdir):
    """Check that we can scale the minutes of time available for healthcare workers on a yearly basis based on either
    a fixed scaling factor or population grown, or both."""

    def get_capabilities_after_two_updates(dynamic_HR_scaling_factor: float, scale_HR_by_pop_size: bool) -> tuple:
        # Updates occur on 1st Jan, starting in 2010, so simulation should stop on 2nd Jan 2011
        table = pd.DataFrame({"year": [2010], "dynamic_HR_scaling_factor": [dynamic_HR_scaling_factor],
                              "scale_HR_by_popsize": [scale_HR_by_pop_size]})
        return run_with_yearly_HR_scaling(seed, table, end=Date(2011, 1, 2))

    dynamic_HR_scaling_factor = 1.05

    # Get initial capabilities and remove all officers with no minutes available
    initial_caps = get_initial_capabilities(seed)
    nonzero = initial_caps != 0
    initial_caps = initial_caps[nonzero]

    # Check that dynamic expansion over two years leads to expansion = dynamic_HR_scaling_factor^2
    caps, final_popsize_increase = get_capabilities_after_two_updates(dynamic_HR_scaling_factor, False)
    assert np.allclose(caps[nonzero] / initial_caps, dynamic_HR_scaling_factor * dynamic_HR_scaling_factor)

    # Check that expansion over two years with scaling prop to pop expansion works as expected
    caps, final_popsize_increase = get_capabilities_after_two_updates(1.0, True)
    assert final_popsize_increase != 1.0
    assert np.allclose(caps[nonzero] / initial_caps, final_popsize_increase)

    # Check that expansion over two years with both fixed scaling and pop expansion scaling works as expected
    caps, final_popsize_increase = get_capabilities_after_two_updates(dynamic_HR_scaling_factor, True)
    assert np.allclose(caps[nonzero] / initial_caps,
                       final_popsize_increase * dynamic_HR_scaling_factor * dynamic_HR_scaling_factor)


def test_dynamic_HR_scaling_multiple_changes(seed, tmpdir):
    """Check that we can scale the minutes of time available for healthcare workers with a sequence of factors that
    apply in different years."""
    dynamic_HR_scaling_factor = {
        2010: 1.0,
        2011: 2.0,
        # (2012 and 2013) are skipped: implies that the value for 2011 should apply in these years
        2014: 0.2,
        2015: 1.0,
        # (2016, ..., 2020 are skipped: implies that the value for 2015 should apply in the years)
    }
    expected_overall_scaling = 2.0 * 2.0 * 2.0 * 0.2

    initial_caps = get_initial_capabilities(seed)
    nonzero = initial_caps != 0

    table = pd.DataFrame({"year": list(dynamic_HR_scaling_factor.keys()),
                          "dynamic_HR_scaling_factor": list(dynamic_HR_scaling_factor.values()),
                          "scale_HR_by_popsize": False})
    caps, _ = run_with_yearly_HR_scaling(seed, table, end=start_date + pd.DateOffset(years=10, days=1))
    assert np.allclose(caps[nonzero] / initial_caps[nonzero], expected_overall_scaling)


@pytest.mark.slow
def test_scaling_up_HRH_using_yearly_scaling_and_scaling_by_level_together(seed):
    """We want the behaviour of HRH 'yearly scaling' and 'scaling_by_level' to operate together, so that, for instance,
    the total capabilities is greater when scaling up by level _and_ by yearly-scaling than by using either
    independently."""

    def get_capabilities(yearly_scaling: bool, scaling_by_level: bool, rescaling: bool) -> float:
        sim = Simulation(start_date=start_date, seed=seed, log_config=quiet)
        sim.register(demography.Demography(), healthsystem.HealthSystem(), simplified_births.SimplifiedBirths())
        params = sim.modules["HealthSystem"].parameters

        # In Mode 1, from the beginning.
        params["mode_appt_constraints"] = 1

        if yearly_scaling:
            params["yearly_HR_scaling_mode"] = "GDP_growth_fHE_case5"
            # This is above-GDP growth after 2018 (baseline year for HRH)

        if scaling_by_level:
            params["year_HR_scaling_by_level_and_officer_type"] = 2018  # <--  same time as yearly-scaling
            params["HR_scaling_by_level_and_officer_type_mode"] = "x2_fac0&1"

        if rescaling:
            # Switch to Mode 2, with the rescaling, at the same time as the other changes occur
            params["mode_appt_constraints_postSwitch"] = 2
            params["scale_to_effective_capabilities"] = True
            params["year_mode_switch"] = 2018

        sim.make_initial_population(n=100)
        sim.simulate(end_date=start_date + pd.DateOffset(years=10, days=1))  # run simulation until at least past 2018
        return generic_clinic(sim.healthsystem).sum()

    # - When running without any rescaling
    caps_only_scaling_by_level = get_capabilities(yearly_scaling=False, scaling_by_level=True, rescaling=False)
    caps_only_scaling_by_year = get_capabilities(yearly_scaling=True, scaling_by_level=False, rescaling=False)
    caps_scaling_by_both = get_capabilities(yearly_scaling=True, scaling_by_level=True, rescaling=False)
    assert caps_scaling_by_both > caps_only_scaling_by_level
    assert caps_scaling_by_both > caps_only_scaling_by_year

    # - When there is also rescaling as we go from Mode 2 into Mode 1
    caps_only_scaling_by_level_with_rescaling = get_capabilities(yearly_scaling=False, scaling_by_level=True,
                                                                 rescaling=True)
    caps_only_scaling_by_year_with_rescaling = get_capabilities(yearly_scaling=True, scaling_by_level=False,
                                                                rescaling=True)
    caps_scaling_by_both_with_rescaling = get_capabilities(yearly_scaling=True, scaling_by_level=True, rescaling=True)
    assert caps_scaling_by_both_with_rescaling > caps_only_scaling_by_level_with_rescaling
    assert caps_scaling_by_both_with_rescaling > caps_only_scaling_by_year_with_rescaling


def test_clinics_rescaling_factor(seed, tmpdir):
    """Test that rescaling factor for clinics is computed correctly."""
    nevents_generic_clinic = 10
    nevents_clinic1 = 90

    # Any level-0 facility: that of the first district, where everyone will live
    mfl = pd.read_csv(resources / 'healthsystem' / 'organisation' / 'ResourceFile_Master_Facilities_List.csv')
    first_district = pd.read_csv(resources / 'demography' / 'ResourceFile_Population_2010.csv').sort_values(
        'District_Num').District.iloc[0]
    fac_id = int(mfl.loc[(mfl.District == first_district) & (mfl.Facility_Level == '0'), 'Facility_ID'].iloc[0])

    # (TLO gave Clinic1 none of the DCSA time and then set the time of each clinic; here each has half, so that the
    # rescaling of each can be seen in its minutes, and today's time is then set)
    clinics = 'healthsystem/human_resources/clinics'
    path = resources_with_files(tmpdir, {
        f'{clinics}/ResourceFile_ClinicConfigurations/Default.csv':
            f'Facility_ID,Officer_Type_Code,Clinic1,GenericClinic\n{fac_id},DCSA,0.5,0.5\n',
        f'{clinics}/ResourceFile_ClinicMappings/Default.csv': 'Treatment,Clinic\nDummyHSIEvent,Clinic1\n',
    })

    class DummyHSIEvent(RecordingHSI):
        FACILITY_LEVEL = '0'
        FOOTPRINTS = [{'ConWithDCSA': 1}]

    class DummyHSIEventGenericClinic(DummyHSIEvent):
        TREATMENT_ID = "DummyHSIEventGenericClinic"

    class DummyHSIEventClinic1(DummyHSIEvent):
        TREATMENT_ID = "DummyHSIEvent"

    sim = Simulation(start_date=start_date, seed=0, log_config=quiet)
    sim.register(
        demography.Demography(),
        healthsystem.HealthSystem(path=path, capabilities_coefficient=1.0, mode_appt_constraints=1,
                                  ignore_priority=False, randomise_queue=True, policy_name="",
                                  use_funded_or_actual_staffing="funded_plus"),
        DummyModule(),
    )
    sim.make_initial_population(n=100)
    sim.initialise(end_date=start_date + pd.DateOffset(days=1))
    hs = sim.healthsystem
    alive = sim.people.alive.uids
    sim.demography.district_of_residence[alive] = 0

    # Schedule appointments: 10 in the GenericClinic and 90 in Clinic1
    module = sim.modules["DummyModule"]
    hs.schedule(DummyHSIEventGenericClinic(module), alive[:nevents_generic_clinic], topen=0, tclose=1, priority=1)
    hs.schedule(DummyHSIEventClinic1(module), alive[nevents_generic_clinic:nevents_generic_clinic + nevents_clinic1],
                topen=0, tclose=1, priority=1)

    # Now adjust capabilities available: GenericClinic has exactly the capability needed to run all the appointments;
    # Clinic1 has less capability than needed to run all the appointments (half). This will ensure rescaling factor for
    # GenericClinic is 1 (it cannot be less than 1) and that for Clinic1 > 1
    need = hs.footprint_minutes({'ConWithDCSA': 1}, '0')
    dcsa = hs.officers.index('DCSA')
    assert need[dcsa] > 0
    row_generic = hs.rows([fac_id], 'DummyHSIEventGenericClinic')[0]
    row_clinic1 = hs.rows([fac_id], 'DummyHSIEvent')[0]
    caps = hs.capabilities_today().copy()
    caps[row_generic, dcsa] = need[dcsa] * nevents_generic_clinic
    caps[row_clinic1, dcsa] = need[dcsa] * (nevents_clinic1 / 2)
    hs.capabilities_today = lambda: caps

    # Run the health system for a day
    sim.run_simulation_to(to_date=sim.end_date)
    assert hs.counts[2010]["DummyHSIEventGenericClinic"] == nevents_generic_clinic
    assert hs.counts[2010]["DummyHSIEvent"] == nevents_clinic1

    # Record capabilities before rescaling, rescale, and after
    genericclinic_capabilities_before = hs.minutes[row_generic, dcsa]
    clinic1_capabilities_before = hs.minutes[row_clinic1, dcsa]
    assert clinic1_capabilities_before > 0
    hs.rescale_to_effective_capabilities()
    genericclinic_capabilities_after = hs.minutes[row_generic, dcsa]
    clinic1_capabilities_after = hs.minutes[row_clinic1, dcsa]

    # Expect no change in GenericClinic capabilities and Clinic1 capabilities to be rescaled by 2
    assert np.isclose(genericclinic_capabilities_before, genericclinic_capabilities_after), \
        "Expected no change in GenericClinic capabilities after rescaling"
    assert np.isclose(clinic1_capabilities_before * 2, clinic1_capabilities_after), \
        "Expected Clinic1 capabilities to be rescaled by factor of 2"
