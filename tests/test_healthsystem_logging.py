"""
Test whether the system runs under multiple configurations of the healthsystem.

This test file is focussed on the logging of the module.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.methods import demography, healthsystem
from tlo.methods.healthsystem import HSI

start_date = Date(2010, 1, 1)
end_date = Date(2012, 1, 1)
popsize = 200


def make_hsi(treatment_id, level, footprint, beddays=None, apply=None):
    """ An HSI type with these settings, whose apply() does nothing or calls `apply(hsi, uids, info)` """
    class HSI_Dummy(HSI):
        TREATMENT_ID = treatment_id
        FACILITY_LEVEL = level
        FOOTPRINTS = [footprint]
        BEDDAYS_FOOTPRINT = beddays or {}

        def apply(self, uids, info):
            if apply is not None:
                apply(self, uids, info)
    return HSI_Dummy


class DummyModule(Module):
    """ A module that schedules HSIs for person 0 when the simulation starts: (HSI type, days to topen, days to tclose) """
    def __init__(self, schedule=(), name=None):
        super().__init__(name)
        self.to_schedule = schedule
        self.rng = ss.random(name='dummy')

    def init_post(self):
        super().init_post()
        for hsi_type, topen, tclose in self.to_schedule:
            self.sim.healthsystem.schedule(hsi_type(self), [0], topen=topen, tclose=tclose)


def make_sim(tmpdir, hs, schedule, seed, n=1000, debug=True):
    levels = {"tlo.methods.healthsystem": logging.DEBUG, "tlo.methods.healthsystem.summary": logging.INFO} if debug else None
    sim = Simulation(start_date=start_date, seed=seed, log_config={
        "filename": "tmpfile", "directory": tmpdir, "custom_levels": levels, "suppress_stdout": True})
    sim.register(demography.Demography(), hs, DummyModule(schedule), sort_modules=False, check_all_dependencies=False)
    sim.make_initial_population(n=n)
    return sim


def request_and_repeat(hsi, uids, info):
    """ Request a consumable (either 0 or 1), then schedule another occurrence of itself in three days """
    item = 0 if hsi.module.rng.rvs(uids)[0] < 0.5 else 1
    hsi.get_consumables(uids, item_codes=item)
    hsi.hs.schedule(hsi, uids, topen=hsi.module.day + 3)


def run_two_loggers(seed, tmpdir):
    hsi = make_hsi("Dummy", "1a", {"Over5OPD": 1, "Under5OPD": 1}, beddays={"general_bed": 2}, apply=request_and_repeat)
    sim = make_sim(tmpdir, healthsystem.HealthSystem(mode_appt_constraints=1, capabilities_coefficient=1e-10),
                   [(hsi, 0, None)], seed)
    sim.initialise(end_date=start_date + pd.DateOffset(years=2))
    # Consumables 0 and 1 each available with probability 0.5 (TLO replaced the consumables with dummy data)
    sim.healthsystem.override_availability_of_consumables({0: 0.5, 1: 0.5})
    sim.run_simulation_to(to_date=sim.end_date)
    return sim, parse_log_file(sim.log_filepath, level=logging.DEBUG)


@pytest.mark.slow
def test_two_loggers_in_healthsystem(seed, tmpdir):
    """Check that two different loggers used by the HealthSystem for more/less detailed logged information are
    consistent with one another. (The detailed log of each HSI is checked in `test_detailed_log_of_hsi_events`.)"""
    sim, log = run_two_loggers(seed, tmpdir)
    hs = sim.healthsystem

    # Standard log:
    detailed_capacity = log["tlo.methods.healthsystem"]["Capacity"]
    detailed_consumables = log["tlo.methods.healthsystem"]["Consumables"]
    assert {
        "date",
        "Clinic",
        "Frac_Time_Used_Overall",
        "Frac_Time_Used_By_Facility_ID",
        "Frac_Time_Used_By_OfficerType",
    } == set(detailed_capacity.columns)
    assert {"date", "TREATMENT_ID", "Item_Available", "Item_NotAvailable", "Item_Used"} == set(
        detailed_consumables.columns
    )

    bed_types = hs.beds.types
    detailed_beddays = {bed_type: log["tlo.methods.healthsystem"][f"bed_tracker_{bed_type}"] for bed_type in bed_types}

    # Summary log:
    summary_hsi_event = log["tlo.methods.healthsystem.summary"]["HSI_Event"]
    summary_capacity = log["tlo.methods.healthsystem.summary"]["Capacity"]
    summary_consumables = log["tlo.methods.healthsystem.summary"]["Consumables"]
    summary_beddays = log["tlo.methods.healthsystem.summary"]["BedDays"]

    # The HSI ran every three days (counts of TREATMENT_ID, total over the entire period of the log), and person 0 was
    # an in-patient on the days between
    summary_treatment_id_counts = summary_hsi_event["TREATMENT_ID"].apply(pd.Series).sum().to_dict()
    assert summary_treatment_id_counts["Dummy"] == len(range(0, 730, 3))
    assert set(summary_treatment_id_counts) == {"Dummy", "Inpatient_Care"}

    #  - Average fraction of HCW time used (year by year)
    summary_capacity_indexed = summary_capacity.set_index(pd.to_datetime(summary_capacity.date).dt.year)
    for clinic in hs.clinics:
        summary_clinic_capacity = summary_capacity_indexed["average_Frac_Time_Used_Overall"].apply(
            lambda x: x.get(clinic, None)
        )
        detailed_clinic_capacity = detailed_capacity[detailed_capacity["Clinic"] == clinic]
        assert (
            summary_clinic_capacity.round(4).to_dict()
            == detailed_clinic_capacity.set_index(pd.to_datetime(detailed_clinic_capacity.date).dt.year)[
                "Frac_Time_Used_Overall"
            ]
            .groupby(level=0)
            .mean()
            .round(4)
            .to_dict()
        )

    #  - Consumables (total over entire period of log that are available / not available / used)
    for col in ["Item_Available", "Item_NotAvailable", "Item_Used"]:
        assert (
            summary_consumables[col].apply(pd.Series).sum().to_dict()
            == detailed_consumables[col]
            .apply(lambda x: {f"{k}": v for k, v in eval(x).items()})
            .apply(pd.Series)
            .sum()
            .to_dict()
        )
    # Both items were requested, and each was sometimes available and sometimes not
    assert set(summary_consumables["Item_Available"].apply(pd.Series).sum().index) == {"0", "1"}
    assert set(summary_consumables["Item_NotAvailable"].apply(pd.Series).sum().index) == {"0", "1"}

    #  - Bed-Days (bed-type by bed-type and year by year)
    for t, _bed_type in enumerate(bed_types):
        tracker = (
            detailed_beddays[_bed_type]
            .assign(year=pd.to_datetime(detailed_beddays[_bed_type].date).dt.year)
            .set_index("year")
            .drop(columns=["date"])
            .T
        )
        tracker.index = tracker.index.astype(int)
        capacity = pd.Series(hs.beds.capacity[t], index=hs.beds.capacity_data.index)
        detail_beddays_used = tracker.sub(capacity, axis=0).mul(-1).sum().groupby(level=0).sum().to_dict()

        summary_beddays_used = (
            summary_beddays.assign(year=pd.to_datetime(summary_beddays.date).dt.year)
            .set_index("year")[_bed_type]
            .to_dict()
        )
        assert detail_beddays_used == summary_beddays_used
    assert summary_beddays["general_bed"].sum() > 0

    # Check the count of appointment type (total) matches the count split by level
    counts_of_appts_by_level = (
        pd.concat(
            {
                idx: pd.DataFrame.from_dict(mydict)
                for idx, mydict in summary_hsi_event["Number_By_Appt_Type_Code_And_Level"].items()
            }
        )
        .unstack()
        .fillna(0.0)
        .astype(int)
    )
    assert (
        summary_hsi_event["Number_By_Appt_Type_Code"].apply(pd.Series).sum().to_dict()
        == counts_of_appts_by_level.T.groupby(level=1).sum().sum(axis=1).to_dict()
    )


def test_detailed_log_of_hsi_events(seed, tmpdir):
    """The part of TLO's `test_two_loggers_in_healthsystem` on the detailed log of each HSI: its columns, and its
    counts of TREATMENT_ID and appointments match those of the summary log."""
    sim, log = run_two_loggers(seed, tmpdir)
    detailed_hsi_event = log["tlo.methods.healthsystem"]["HSI_Event"]
    summary_hsi_event = log["tlo.methods.healthsystem.summary"]["HSI_Event"]
    assert {
        "date", "Clinic", "TREATMENT_ID", "did_run", "Squeeze_Factor", "priority", "Number_By_Appt_Type_Code",
        "Person_ID", "Facility_Level", "Facility_ID", "Event_Name", "Equipment",
    } == set(detailed_hsi_event.columns)
    assert (summary_hsi_event["TREATMENT_ID"].apply(pd.Series).sum().to_dict()
            == detailed_hsi_event.groupby("TREATMENT_ID").size().to_dict())
    assert (
        summary_hsi_event["Number_By_Appt_Type_Code"].apply(pd.Series).sum().to_dict()
        == detailed_hsi_event["Number_By_Appt_Type_Code"].apply(pd.Series).sum().to_dict()
    )


@pytest.mark.slow
def test_summary_logger_for_never_ran_hsi_event(seed, tmpdir):
    """Check that under a mode_appt_constraints = 2 with zero resources, HSIs with a tclose
    soon after topen will be correctly recorded in the summary logger, and that this can
    be parsed correctly when a different set of HSI are never ran."""
    year = (start_date + pd.DateOffset(years=1) - start_date).days
    schedule = [
        (make_hsi("Dummy1", "1a", {"Over5OPD": 1}), 0, 2),  # In 2010: Dummy1 only
        (make_hsi("Dummy2", "1a", {"Over5OPD": 1}), year, year + 2),  # In 2011: Dummy2 & Dummy3
        (make_hsi("Dummy3", "1b", {"Over5OPD": 1}), year, year + 2),
    ]
    sim = make_sim(tmpdir, healthsystem.HealthSystem(mode_appt_constraints=2, capabilities_coefficient=0.0),
                   schedule, seed)
    sim.simulate(end_date=start_date + pd.DateOffset(years=2))
    log = parse_log_file(sim.log_filepath, level=logging.DEBUG)

    summary_hsi_event = log["tlo.methods.healthsystem.summary"]["Never_ran_HSI_Event"]
    assert summary_hsi_event.loc[summary_hsi_event["date"] == Date(2010, 12, 31), "TREATMENT_ID"][0] == {"Dummy1": 1}
    assert summary_hsi_event.loc[summary_hsi_event["date"] == Date(2011, 12, 31), "TREATMENT_ID"][1] == {
        "Dummy2": 1,
        "Dummy3": 1,
    }


def test_summary_logger_for_hsi_event_squeeze_factors(seed, tmpdir):
    """Check that the summary logger can be parsed correctly when a different set of HSI occur in different years."""
    year = (start_date + pd.DateOffset(years=1) - start_date).days
    schedule = [
        (make_hsi("Dummy1", "1a", {"Over5OPD": 1}), 0, None),
        (make_hsi("Dummy2", "1a", {"Over5OPD": 1}), year, None),
        (make_hsi("Dummy3", "1a", {"Over5OPD": 1}), year, None),
    ]
    sim = make_sim(tmpdir, healthsystem.HealthSystem(mode_appt_constraints=1, capabilities_coefficient=1e-10),
                   schedule, seed)
    sim.simulate(end_date=start_date + pd.DateOffset(years=2))
    log = parse_log_file(sim.log_filepath, level=logging.DEBUG)

    detailed_hsi_event = log["tlo.methods.healthsystem"]["HSI_Event"]
    summary_hsi_event = log["tlo.methods.healthsystem.summary"]["HSI_Event"]
    assert (
        summary_hsi_event.set_index(summary_hsi_event["date"].dt.year)["squeeze_factor"]
        .apply(pd.Series)
        .unstack()
        .dropna()
        .to_dict()
        == detailed_hsi_event.assign(
            treatment_id_hsi_name=lambda df: df["TREATMENT_ID"],
            year=lambda df: df.date.dt.year,
        )
        .groupby(by=["treatment_id_hsi_name", "year"])["Squeeze_Factor"]
        .mean()
        .to_dict()
    )


@pytest.mark.slow
def test_summary_logger_generated_in_year_long_simulation(seed, tmpdir):
    """Check that the summary logger is created when the simulation lasts exactly one year."""
    hsi = make_hsi("Dummy", "1a", {"Over5OPD": 1, "Under5OPD": 1}, beddays={"general_bed": 2}, apply=request_and_repeat)
    sim = make_sim(tmpdir, healthsystem.HealthSystem(), [(hsi, 0, None)], seed)
    sim.simulate(end_date=start_date + pd.DateOffset(years=1))
    log = parse_log_file(sim.log_filepath)
    assert ("tlo.methods.healthsystem.summary" in log) and len(log["tlo.methods.healthsystem.summary"])


def test_logging_of_only_hsi_events_with_non_blank_footprints(tmpdir):
    """Run the simulation with an HSI that may have a blank_footprint and examine the healthsystem.summary logger.
    * If the footprint is blank, the HSI event should be recorded in the usual loggers but not the 'no_blank' logger
    * If the footprint is non-blank, the HSI event should be recorded in the usual and the 'no_blank' loggers.
    """

    def run_simulation_and_return_healthsystem_summary_log(tmpdir: Path, blank_footprint: bool) -> dict:
        hsi = make_hsi("Dummy", "0", {} if blank_footprint else {"ConWithDCSA": 1})
        sim = make_sim(tmpdir, healthsystem.HealthSystem(mode_appt_constraints=1), [(hsi, 0, None)], seed=0, n=100,
                       debug=False)
        sim.simulate(end_date=sim.start_date + pd.DateOffset(years=1))
        return parse_log_file(sim.log_filepath)["tlo.methods.healthsystem.summary"]

    # When the footprint is blank:
    log = run_simulation_and_return_healthsystem_summary_log(tmpdir, blank_footprint=True)
    assert log["HSI_Event"]["TREATMENT_ID"].iloc[0] == {"Dummy": 1}  # recorded in usual logger
    assert log["HSI_Event_non_blank_appt_footprint"]["TREATMENT_ID"].iloc[0] == {}  # not recorded in 'non-blank' logger

    # When the footprint is non-blank:
    log = run_simulation_and_return_healthsystem_summary_log(tmpdir, blank_footprint=False)
    assert not log["HSI_Event"].empty
    assert "TREATMENT_ID" in log["HSI_Event"].columns
    assert "TREATMENT_ID" in log["HSI_Event_non_blank_appt_footprint"].columns
    assert (
        log["HSI_Event"]["TREATMENT_ID"].iloc[0]
        == log["HSI_Event_non_blank_appt_footprint"]["TREATMENT_ID"].iloc[0]
        == {"Dummy": 1}
    )
