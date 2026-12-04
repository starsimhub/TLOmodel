"""This file contains all the tests to do with Equipment."""
from ast import literal_eval
from typing import Dict

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation
from tlo.analysis.utils import parse_log_file
from tlo.methods import demography, healthsystem
from tlo.methods.equipment import Equipment
from tlo.methods.healthsystem import HSI


def toy_equipment(availability):
    """ An Equipment object made from toy data """
    catalogue = pd.DataFrame(
        # PkgWith0+1 stands alone or as multiple pkgs for one item; PkgWith1 is only as multiple pkgs
        # for one item; PkgWith3 only stands alone
        [
            {"Item_Description": "ItemZero", "Item_Code": 0, "Pkg_Name": 'PkgWith0+1'},
            {"Item_Description": "ItemOne", "Item_Code": 1, "Pkg_Name": 'PkgWith0+1, PkgWith1'},
            {"Item_Description": "ItemTwo", "Item_Code": 2, "Pkg_Name": float('nan')},
            {"Item_Description": "ItemThree", "Item_Code": 3, "Pkg_Name": 'PkgWith3'},
        ]
    )
    data_availability = pd.DataFrame(
        # item 0 is not available anywhere; item 1 is available everywhere; item 2 is available only at facility_id=1;
        # item 3 is available only at facility_id=0
        [
            {"Item_Code": 0, "Facility_ID": 0, "Pr_Available": 0.0},
            {"Item_Code": 0, "Facility_ID": 1, "Pr_Available": 0.0},
            {"Item_Code": 1, "Facility_ID": 0, "Pr_Available": 1.0},
            {"Item_Code": 1, "Facility_ID": 1, "Pr_Available": 1.0},
            {"Item_Code": 2, "Facility_ID": 0, "Pr_Available": 0.0},
            {"Item_Code": 2, "Facility_ID": 1, "Pr_Available": 1.0},
            {"Item_Code": 3, "Facility_ID": 0, "Pr_Available": 1.0},
            {"Item_Code": 3, "Facility_ID": 1, "Pr_Available": 0.0},
        ]
    )
    mfl = pd.DataFrame(
        [
            {'District': 'D0', 'Facility_Level': '1a', 'Region': 'R0', 'Facility_ID': 0, 'Facility_Name': 'Fac0'},
            {'District': 'D0', 'Facility_Level': '1b', 'Region': 'R0', 'Facility_ID': 1, 'Facility_Name': 'Fac1'},
        ]
    )
    return Equipment(catalogue, data_availability, mfl, availability=availability)


def is_all_items_available(eq, item_codes, facility_id):
    """ TLO's `Equipment.is_all_items_available()`, with the toy data's probabilities of 0 and 1 """
    return bool(eq.probability_all_available([facility_id], set(item_codes))[0] == 1.0)


def test_core_functionality_of_equipment_class():
    """Test that the core functionality of the equipment class works on toy data."""
    eq_default = toy_equipment('default')

    # Checks on parsing equipment items
    assert {1} == eq_default.parse(1)
    assert {1, 2} == eq_default.parse([1, 2])
    assert {1} == eq_default.parse('ItemOne')
    assert {1, 2} == eq_default.parse(['ItemOne', 'ItemTwo'])
    assert {0, 1, 2} == eq_default.parse([0, 'ItemOne', 2])
    assert {1, 2, 3} == eq_default.parse({1, 'ItemTwo', 'ItemThree'})
    assert set() == eq_default.parse(list())
    assert set() == eq_default.parse(tuple())
    assert set() == eq_default.parse(set())
    # Unrecognised items are ignored
    assert {0, 1} == eq_default.parse([0, 'ItemOne', 10001, 'ItemThatIsNotDefined'])

    # Lookup the item_codes that belong in a particular package.
    assert {0, 1} == eq_default.from_pkg_names('PkgWith0+1')
    assert {1} == eq_default.from_pkg_names('PkgWith1')
    assert {3} == eq_default.from_pkg_names('PkgWith3')
    assert {0, 1, 3} == eq_default.from_pkg_names({'PkgWith0+1', 'PkgWith3'})
    assert {1, 3} == eq_default.from_pkg_names({'PkgWith1', 'PkgWith3'})

    # Testing checking on available of items
    assert is_all_items_available(eq_default, {1, 2}, facility_id=1)
    assert not is_all_items_available(eq_default, {0, 2}, facility_id=0)
    assert not is_all_items_available(eq_default, {1, 2}, facility_id=0)
    assert is_all_items_available(eq_default, set(), facility_id=0)

    # -- when using `none` availability behaviour: everything should not be available!
    eq_none = toy_equipment('none')
    assert not is_all_items_available(eq_none, {1, 2}, facility_id=1)
    assert not is_all_items_available(eq_none, {0, 2}, facility_id=0)
    assert not is_all_items_available(eq_none, {1, 2}, facility_id=0)
    assert is_all_items_available(eq_none, set(), facility_id=0)

    # -- when using `all` availability behaviour: everything should be available!
    eq_all = toy_equipment('all')
    assert is_all_items_available(eq_all, {1, 2}, facility_id=1)
    assert is_all_items_available(eq_all, {0, 2}, facility_id=0)
    assert is_all_items_available(eq_all, {1, 2}, facility_id=0)
    assert is_all_items_available(eq_all, set(), facility_id=0)

    # Check recording use of equipment (the port keeps the set of items ever used at each facility, which is all
    # that is logged, rather than TLO's counts)
    eq_default.record([0], {1})
    eq_default.record([0], {0, 1})
    eq_default.record([1], {0, 1})
    assert {0: {0, 1}, 1: {0, 1}} == dict(eq_default.used)


def test_core_functionality_of_equipment_class_warnings_and_errors():
    """TLO's checks on bad inputs: warnings for unrecognised items, errors for unrecognised packages and facilities."""
    eq_default = toy_equipment('default')
    with pytest.raises(ValueError):
        eq_default.from_pkg_names('')
    with pytest.raises(AssertionError):
        eq_default.probability_all_available([1001], {1})
    with pytest.warns():
        eq_default.parse(10001)
    with pytest.warns():
        eq_default.parse('ItemThatIsNotDefined')


equipment_item_code_that_is_available = [0, 1, ]
equipment_item_code_that_is_not_available = [2, 3,]


def run_simulation_and_return_log(seed, tmpdir, equipment_in_init, equipment_in_apply) -> Dict:
    """Returns the parsed logs from `tlo.methods.healthsystem.summary` from a simulation in which a single HSI has been
    run with the specified equipment usage. The availability of equipment has been manipulated so that the item_codes
    given in `equipment_item_code_that_is_available` and `equipment_item_code_that_is_not_available` are as expected."""

    class DummyHSIEvent(HSI):
        TREATMENT_ID = "DummyHSIEvent"
        FACILITY_LEVEL = "2"
        FOOTPRINTS = [{}]
        EQUIPMENT = equipment_in_init  # Declared before it runs, so essential

        def apply(self, uids, info):
            if equipment_in_apply is not None:
                self.add_equipment(uids, equipment_in_apply)

    class DummyModule(Module):
        def __init__(self, name=None):
            super().__init__(name)
            self.hsi = DummyHSIEvent(self)

        def init_post(self):
            super().init_post()
            # Schedule the HSI to occur on the first day of the simulation
            self.sim.healthsystem.schedule(self.hsi, [0], topen=0)

    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config={"filename": "log", "directory": tmpdir, "suppress_stdout": True})
    sim.register(demography.Demography(), healthsystem.HealthSystem(), DummyModule())
    sim.make_initial_population(n=100)
    sim.initialise(end_date=sim.start_date + pd.DateOffset(months=1))

    # Manipulate availability of equipment
    prob = sim.healthsystem.equipment.prob
    codes = prob.index.get_level_values('Item_Code')
    prob[codes.isin(equipment_item_code_that_is_available)] = 1.0
    prob[codes.isin(equipment_item_code_that_is_not_available)] = 0.0

    sim.run_simulation_to(to_date=sim.end_date)
    return parse_log_file(sim.log_filepath)["tlo.methods.healthsystem.summary"]


def test_equipment_use_is_logged(seed, tmpdir):
    """Check that after an HSI is run, the logs reflect the use of the equipment. This is repeated for:
        * An HSI that declares use of equipment during its `apply` method (but no essential equipment);
        * An HSI that declare use of essential equipment but nothing in its `apply` method`;
        * An HSI that declare use of essential equipment and equipment during its `apply` method;
        * An HSI that declares not use of any equipment.
     """
    the_item_code = equipment_item_code_that_is_available[0]
    another_item_code = equipment_item_code_that_is_available[1]

    def all_equipment_ever_used(log: Dict) -> set:
        s = set()
        for i in log["EquipmentEverUsed_ByFacilityID"]['EquipmentEverUsed']:
            s.update(literal_eval(i))
        return s

    assert set() == all_equipment_ever_used(
        run_simulation_and_return_log(seed, tmpdir, equipment_in_init=set(), equipment_in_apply=set()))
    assert {the_item_code} == all_equipment_ever_used(
        run_simulation_and_return_log(seed, tmpdir, equipment_in_init=set(), equipment_in_apply=the_item_code))
    assert {the_item_code} == all_equipment_ever_used(
        run_simulation_and_return_log(seed, tmpdir, equipment_in_init={the_item_code}, equipment_in_apply=set()))
    assert {the_item_code, another_item_code} == all_equipment_ever_used(
        run_simulation_and_return_log(seed, tmpdir, equipment_in_init={the_item_code}, equipment_in_apply=another_item_code))


def test_hsi_does_not_run_if_equipment_declared_in_init_is_not_available(seed, tmpdir):
    """Check that an HSI which declares an item of equipment before it runs does run if that item is available and
    does not run if that item is not available."""

    def did_the_hsi_run(log: Dict) -> bool:
        it_did_run = len(log['hsi_event_counts'].iloc[0]['hsi_event_key_to_counts']) > 0
        it_did_not_run = len(log['never_ran_hsi_event_counts'].iloc[0]['never_ran_hsi_event_key_to_counts']) > 0
        assert it_did_run != it_did_not_run
        return it_did_run

    assert did_the_hsi_run(run_simulation_and_return_log(
        seed, tmpdir, equipment_in_init=set(equipment_item_code_that_is_available), equipment_in_apply=set()))
    assert not did_the_hsi_run(run_simulation_and_return_log(
        seed, tmpdir, equipment_in_init=set(equipment_item_code_that_is_not_available), equipment_in_apply=set()))


def test_change_equipment_availability(seed):
    """Test that we can change the probability of the availability of equipment midway through the simulation."""
    # Set-up simulation that starts with `all` availability and then changes to `none` after one year. In the
    # simulation a DummyModule schedules a DummyHSI that runs every month and checks a piece of equipment.

    class DummyHSIEvent(HSI):
        TREATMENT_ID = "DummyHSIEvent"
        FACILITY_LEVEL = '1a'
        FOOTPRINTS = [{}]

        def __init__(self, module):
            super().__init__(module)
            self.store_of_equipment_checks = dict()

        def apply(self, uids, info):
            hs = self.hs
            self.store_of_equipment_checks[self.sim.date] = hs.equipment.probability_all_available(
                hs.facility_ids(uids, self.level), {0})[0]
            # Schedule recurrence of this HSI in one month's time
            hs.schedule(self, uids, topen=self.module.days_from_now(months=1))

    class DummyModule(Module):
        def __init__(self, name=None):
            super().__init__(name)
            self.the_hsi_event = DummyHSIEvent(self)

        def init_post(self):
            super().init_post()
            self.sim.healthsystem.schedule(self.the_hsi_event, [0], topen=0)

    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(), healthsystem.HealthSystem(), DummyModule())
    sim.modules['HealthSystem'].parameters['equip_availability'] = 'all'
    sim.modules['HealthSystem'].parameters['equip_availability_postSwitch'] = 'none'
    sim.modules['HealthSystem'].parameters['year_equip_availability_switch'] = 2011

    sim.make_initial_population(n=100)
    sim.simulate(end_date=sim.start_date + pd.DateOffset(years=2))

    log = pd.Series(sim.modules['DummyModule'].the_hsi_event.store_of_equipment_checks)
    assert len(log) > 20
    assert (1.0 == log[log.index < Date(2011, 1, 1)]).all()
    assert (0.0 == log[log.index >= Date(2011, 1, 1)]).all()


def test_logging_of_equipment_from_multiple_hsi(seed, tmpdir):
    """Test that we correctly capture in the log the equipment declared by different HSIs that run at different
    levels."""

    item_code_needed_at_each_level = {
        '0': set({0}), '1a': set({10}), '2': set({30}), '3': set({44}), '4': set()
    }

    def make_hsi(level, item_codes):
        class DummyHSIEvent(HSI):
            TREATMENT_ID = f"DummyHSIEvent_Level:{level}"
            FACILITY_LEVEL = level
            FOOTPRINTS = [{}]
            EQUIPMENT = item_codes

            def apply(self, uids, info):
                pass
        return DummyHSIEvent

    class DummyModule(Module):
        def init_post(self):
            super().init_post()
            for level, item_code in item_code_needed_at_each_level.items():
                self.sim.healthsystem.schedule(make_hsi(level, item_code)(self), [0], topen=0)

    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config={"filename": "log", "directory": tmpdir, "suppress_stdout": True})
    # All equipment available, so that every HSI runs whatever the district of person 0 (the random numbers differ from TLO's)
    sim.register(demography.Demography(), healthsystem.HealthSystem(equip_availability='all'), DummyModule())
    sim.make_initial_population(n=100)
    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=1))

    df = parse_log_file(sim.log_filepath)["tlo.methods.healthsystem.summary"]['EquipmentEverUsed_ByFacilityID']
    df = df.drop(index=df.index[~df['Facility_Level'].isin(item_code_needed_at_each_level.keys())])
    df['EquipmentEverUsed'] = df['EquipmentEverUsed'].apply(literal_eval)

    assert (
        item_code_needed_at_each_level
        == df.groupby("Facility_Level")["EquipmentEverUsed"].sum().apply(set).to_dict()
    )
