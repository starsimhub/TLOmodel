"""Test file for the bed-days class (in the port, `BedDays` is held by the HealthSystem as `hs.beds`: its tracker of
free beds is an array `free[bed type, facility, day]`, and each person's beds are those of their district's level-3
facility)"""
from ast import literal_eval
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.core import resources
from tlo.methods import demography, healthsystem
from tlo.methods.bed_days import BedDays
from tlo.methods.healthsystem import HSI

resourcefilepath = resources

bed_types = list(pd.read_csv(
    resourcefilepath / "healthsystem" / "infrastructure_and_equipment" / "ResourceFile_Bed_Capacity.csv").set_index(
    'Facility_ID').columns)

start_date = Date(2010, 1, 1)
end_date = Date(2012, 1, 1)
popsize = 200

level3_facility_ids = [128, 129, 130]  # <-- the referral hospitals of each region, which provide the beds


def resources_with_bed_capacity(tmpdir, capacity: pd.DataFrame) -> Path:
    """ A copy of the resource files (as links) for the HealthSystem, with this table of bed capacity (TLO's tests
    changed the parameter `BedCapacity`; here the bed types are known when the HealthSystem is made) """
    root = Path(tmpdir) / 'resources_with_bed_capacity'
    hs_dir = root / 'healthsystem'
    eq_dir = hs_dir / 'infrastructure_and_equipment'
    eq_dir.mkdir(parents=True)
    for f in (resources / 'healthsystem').iterdir():
        if f.name != eq_dir.name:
            (hs_dir / f.name).symlink_to(f)
    for f in (resources / 'healthsystem' / eq_dir.name).iterdir():
        if f.name != 'ResourceFile_Bed_Capacity.csv':
            (eq_dir / f.name).symlink_to(f)
    capacity.to_csv(eq_dir / 'ResourceFile_Bed_Capacity.csv', index=False)
    return root


def make_sim(seed, *modules, n=100, days=0, log_config=None, init=True, **hs_kwargs):
    sim = Simulation(start_date=start_date, seed=seed, log_config=log_config or dict(suppress_stdout=True))
    sim.register(demography.Demography(), healthsystem.HealthSystem(**hs_kwargs), *modules, sort_modules=False,
                 check_all_dependencies=False)
    sim.make_initial_population(n=n)
    if init:
        sim.initialise(end_date=start_date + pd.DateOffset(days=days))
    return sim


def make_hsi(level='2', footprint=None, beddays=None):
    class HSI_Dummy(HSI):
        TREATMENT_ID = 'Dummy'
        FACILITY_LEVEL = level
        FOOTPRINTS = [footprint if footprint is not None else {'Over5OPD': 1}]
        BEDDAYS_FOOTPRINT = beddays or {}

        def __init__(self, module):
            super().__init__(module)
            self.beds_received = {}  # By person: the bed-days provided to the HSI

        def apply(self, uids, info):
            for uid, beds in zip(uids, self.beds):
                self.beds_received[int(uid)] = dict(zip(self.hs.beds.types, beds.tolist()))
    return HSI_Dummy


class DummyModule(Module):
    """ Schedules HSIs when the simulation starts: (HSI, person, day it opens); and dies people on days """
    def __init__(self, schedule=(), deaths=(), name=None):
        super().__init__(name)
        self.to_schedule = schedule
        self.deaths = deaths
        self.in_patient_status = {}

    def init_post(self):
        super().init_post()
        for hsi, person, day in self.to_schedule:
            self.sim.healthsystem.schedule(hsi, [person], topen=day)

    def step(self):
        # Record the in-patient status at the start of the day (before the health system runs), as of the end of the
        # previous day (as TLO's QueryInPatientStatus event, which runs before the HealthSystemScheduler)
        hs = self.sim.healthsystem
        self.in_patient_status[self.day] = hs.hs_is_inpatient.raw[:3].copy()
        for person, day in self.deaths:
            if day == self.day:
                self.sim.demography.do_death([person], 'Other')


def bed_facility(sim, person_id):
    """ The index (in the tracker) of the facility providing a person's beds """
    return sim.healthsystem.beds.facility(ss.uids([person_id]))[0]


def test_bed_days_resourcefile_defines_non_bed_space():
    """Check that "non_bed_space" is defined as the lowest type of bed. """
    assert 'non_bed_space' == bed_types[-1]


def test_beddays_in_isolation(tmpdir, seed):
    """Test the functionalities of BedDays class in the absence of HSIs"""
    cap_bedtype1 = 5
    cap_bedtype2 = 100
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={
        'Facility_ID': level3_facility_ids, 'bedtype1': cap_bedtype1, 'bedtype2': cap_bedtype2}))

    days_sim = 21
    sim = make_sim(seed, days=days_sim, path=path)
    hs = sim.modules['HealthSystem']

    # reset bed days tracker to the start of the simulation (with no scaling of the capacity)
    hs.beds.init(sim, 1.0)

    # 1) impose a footprint
    person_id = 0
    dur_bedtype1 = 2
    hs.beds.impose(ss.uids([person_id]), np.array([[dur_bedtype1, 0]]))
    tracker = hs.beds.free[0, bed_facility(sim, person_id), 0:days_sim]

    # check if impose footprint works as expected
    assert ([cap_bedtype1 - 1] * dur_bedtype1 + [cap_bedtype1] * (days_sim - dur_bedtype1) == tracker).all()
    assert hs.hs_is_inpatient[ss.uids([person_id])][0]

    # 2) cause someone to die and relieve their footprint from the bed-days tracker
    hs.beds.release(ss.uids([person_id])[0])
    tracker = hs.beds.free[0, bed_facility(sim, person_id), 0:days_sim]
    assert ([cap_bedtype1] * days_sim == tracker).all()

    # 3) check that removing bed-days from a person without bed-days does nothing
    hs.beds.release(ss.uids([2])[0])
    assert (hs.beds.free[:, :, :days_sim] == hs.beds.capacity[:, :, None]).all()


def test_beddays_allocation_resolution():
    """Check that combining footprints for a person returns the expected output"""
    beds = BedDays(None, pd.DataFrame(data={'Facility_ID': level3_facility_ids, 'bedtype1': 10, 'bedtype2': 10,
                                            'bedtype3': 10}))

    def combine(existing, incoming):
        out = beds.combine(beds.footprint_array(existing), beds.footprint_array(incoming))
        return dict(zip(beds.types, out.tolist()))

    # SIMPLE 2-bed days case (https://github.com/UCL/TLOmodel/issues/1399)
    # Person p has: bedtyp1 for 2 days, bedtype2 for 0 days.
    # Person p then assigned: bedtype1 for 1 days, bedtype2 for 6 days.
    # EXPECT: p's footprints are combined into bedtype1 for 2 days, bedtype2 for 5 days.
    assert combine({"bedtype1": 2, "bedtype2": 0, "bedtype3": 0}, {"bedtype1": 1, "bedtype2": 6, "bedtype3": 0}) == \
        {"bedtype1": 2, "bedtype2": 5, "bedtype3": 0}

    # TEST case involve 3 different bed-types.
    # Person p has: bedtype1 for 2 days, then bedtype3 for 4 days.
    # p is assigned: bedtype1 for 1 day, bedtype2 for 3 days, and bedtype3 for 1 day.
    # EXPECT: p spends 2 days in each bedtype
    assert combine({"bedtype1": 2, "bedtype2": 0, "bedtype3": 4}, {"bedtype1": 1, "bedtype2": 3, "bedtype3": 1}) == \
        {"bedtype1": 2, "bedtype2": 2, "bedtype3": 2}


def test_bed_days_basics(tmpdir, seed):
    """Check all the basic functionality about bed-days footprints and capacity management by the health-system"""
    req_for_beds = {k: i for i, k in enumerate(bed_types, start=10) if k != 'non_bed_space'}
    person_id = 0
    hsi_nobd = make_hsi(level='1a')
    hsi_bd = make_hsi(level='2', beddays=req_for_beds)

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            self.hsi_nobd, self.hsi_bd = hsi_nobd(self), hsi_bd(self)
            self.sim.healthsystem.schedule(self.hsi_nobd, [person_id], topen=0, tclose=1)
            self.sim.healthsystem.schedule(self.hsi_bd, [person_id], topen=0, tclose=1)

    sim = make_sim(seed, Module_(), days=100, log_config={
        'filename': 'bed_days', 'directory': tmpdir, 'suppress_stdout': True,
        'custom_levels': {'tlo.methods.healthsystem': logging.INFO}})
    hs = sim.modules['HealthSystem']
    sim.run_simulation_to(to_date=sim.end_date)

    # 0) Check that structure of the log is as expected
    log = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem']
    assert set([f"bed_tracker_{bed}" for bed in hs.beds.types]).issubset(set(log.keys()))
    for bed_type in [f"bed_tracker_{bed}" for bed in hs.beds.types]:
        dates_in_log = pd.to_datetime(log[bed_type]['date'])
        date_range = pd.date_range(sim.start_date, sim.end_date - pd.DateOffset(days=1), freq='D')
        assert set(date_range) == set(dates_in_log)
        # Check columns (for each facility_ID) are as expected:
        assert ([str(x) for x in hs.beds.capacity_data.index.values] == log[bed_type].columns.drop(['date']).values).all()

    # 1-3) The footprints of the HSIs, as arrays by bed type
    assert (hs.beds.footprint_array(hsi_nobd.BEDDAYS_FOOTPRINT) == 0).all()
    assert hs.beds.footprint_array(hsi_bd.BEDDAYS_FOOTPRINT).tolist() == [req_for_beds.get(t, 0) for t in bed_types]

    # 5) Check that the HSIs ran, with the bed-days provided passed to the HSI (all of them, as there is a bed of each
    # type for the only in-patient)
    hsi = sim.modules['Module_'].hsi_bd
    assert sim.modules['Module_'].hsi_nobd.beds_received[person_id] == {k: 0 for k in bed_types}
    footprint = hsi.beds_received[person_id]
    assert footprint == {**req_for_beds, 'non_bed_space': 0}

    # 6) Check that footprint was recorded in the tracker and that the person was an in-patient
    assert sim.modules['Module_'].in_patient_status[1][0]  # (as of the end of the first day)
    fac = bed_facility(sim, person_id)
    diff = pd.DataFrame({t: hs.beds.capacity[i, fac] - hs.beds.free[i, fac, :100] for i, t in enumerate(bed_types)})

    first_day = diff[diff.sum(axis=1) > 0].index.min()
    last_day = diff[diff.sum(axis=1) > 0].index.max()

    assert diff.sum().sum() == sum(footprint.values())
    assert (diff.sum(axis=1) <= 1).all()
    assert first_day == 0
    assert last_day == sum(footprint.values()) - 1
    assert (1 == diff.loc[(diff.index >= first_day) & (diff.index <= last_day)].sum(axis=1)).all()
    for bed_type in footprint:
        assert diff[bed_type].sum() == footprint[bed_type]

    # check that beds timed to be used in the order specified (descending order of intensiveness):
    for i, bed_type in enumerate(hs.beds.types):
        d = diff[diff.columns[i]]
        this_bed_type_starts_on = d.loc[d > 0].index.min()
        if i > 0:
            d_last_bed_type = diff[diff.columns[i - 1]]
            last_bed_type_ends_on = d_last_bed_type.loc[d_last_bed_type > 0].index.max()
            if not (pd.isnull(last_bed_type_ends_on) or pd.isnull(this_bed_type_starts_on)):
                assert this_bed_type_starts_on > last_bed_type_ends_on


def test_bed_days_property_is_inpatient(tmpdir, seed):
    """Check that the is_inpatient property is controlled correctly and kept in sync with the bed-tracker"""
    _bed_type = bed_types[0]
    hsi = make_hsi(level='2', beddays={_bed_type: 5})
    day = lambda d: (d - start_date).days

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            h = hsi(self)
            hs = self.sim.healthsystem
            hs.schedule(h, [0], topen=day(Date(2010, 1, 3)))  # person 0 attends care on 3rd January
            hs.schedule(h, [1], topen=day(Date(2010, 1, 6)))  # person 1 on 6th January
            hs.schedule(h, [2], topen=day(Date(2010, 1, 13)))  # person 2 on 13th Jan, and again on 15th Jan
            hs.schedule(h, [2], topen=day(Date(2010, 1, 15)))  # [overlapping in-patient durations]

    sim = make_sim(seed, Module_(), days=100, beds_availability='all', log_config={
        'filename': 'temp', 'directory': tmpdir, 'suppress_stdout': True,
        'custom_levels': {'tlo.methods.healthsystem': logging.INFO}})
    sim.run_simulation_to(to_date=sim.end_date)

    log = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem']
    tracker = log[f'bed_tracker_{_bed_type}'].set_index('date')
    tracker.index = pd.to_datetime(tracker.index)

    # The in-patient status as of the end of each day (reported the next day)
    status = sim.modules['Module_'].in_patient_status
    ips = pd.DataFrame({start_date + pd.DateOffset(days=d - 1): v for d, v in status.items() if d > 0}).T.astype(bool)

    false_ser = pd.Series(index=pd.date_range(sim.start_date, sim.end_date - pd.DateOffset(days=2), freq='D'),
                          data=False)

    person0 = false_ser.copy()
    person0.loc[pd.date_range(Date(2010, 1, 3), Date(2010, 1, 7))] = True
    assert ips[0].equals(person0)

    person1 = false_ser.copy()
    person1.loc[pd.date_range(Date(2010, 1, 6), Date(2010, 1, 10))] = True
    assert ips[1].equals(person1)

    person2 = false_ser.copy()
    person2.loc[pd.date_range(Date(2010, 1, 13), Date(2010, 1, 19))] = True
    assert ips[2].equals(person2)

    # check that in-patient status is consistent with recorded usage of beds
    tot_time_as_in_patient = ips.sum(axis=1)
    beds_occupied = tracker.sum(axis=1).iloc[0] - tracker.sum(axis=1)
    both = pd.concat([tot_time_as_in_patient, beds_occupied], axis=1).dropna()
    assert (both[0] == both[1]).all()
    assert both[0].sum() > 0


@pytest.mark.xfail(reason="Someone who dies in an event is alive until the end of the day, so their beds are freed after that day's bed tracker is logged (TLO: freed at once, from the day of death)", strict=True)
def test_bed_days_released_on_death(tmpdir, seed):
    """Check that bed-days scheduled to be occupied are released upon the death of the person"""
    _bed_type = 'general_bed'
    days_simulation_duration = 20
    hsi = make_hsi(level='2', beddays={_bed_type: 10})
    day = lambda d: (d - start_date).days

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            h = hsi(self)
            # persons 0 and 1 attend care on 3rd January for 10 days
            self.sim.healthsystem.schedule(h, [0, 1], topen=day(Date(2010, 1, 3)))
            # person 0 dies on 6th January (an event that TLO queued when the simulation started)
            self.regular(lambda: self.sim.demography.do_death([0], 'Other'), years=1000, start=Date(2010, 1, 6))

    sim = make_sim(seed, Module_(), days=days_simulation_duration, beds_availability='all', log_config={
        'filename': 'temp', 'directory': tmpdir, 'suppress_stdout': True,
        'custom_levels': {'tlo.methods.healthsystem': logging.INFO}})
    sim.run_simulation_to(to_date=sim.end_date)

    assert not sim.people.alive[ss.uids([0])][0]  # person 0 has died
    assert sim.people.alive[ss.uids([1])][0]  # person 1 is alive

    log = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem']
    tracker = log[f'bed_tracker_{_bed_type}'].set_index('date')
    tracker.index = pd.to_datetime(tracker.index)
    beds_occupied = tracker.sum(axis=1).iloc[0] - tracker.sum(axis=1)

    expected_beds_occupied = pd.Series(
        index=pd.date_range(sim.start_date, sim.end_date - pd.DateOffset(days=1), freq='D'), data=0
    ).add(
        # two persons occupy beds from 3rd Jan for 10 days
        pd.Series(index=pd.date_range(Date(2010, 1, 3), Date(2010, 1, 12)), data=2), fill_value=0
    ).add(
        # death of one person, releases bed from 6th January - 12th January:
        pd.Series(index=pd.date_range(Date(2010, 1, 6), Date(2010, 1, 12)), data=-1), fill_value=0
    )
    assert beds_occupied.astype(int).equals(expected_beds_occupied.astype(int))


def test_bed_days_basics_with_healthsystem_disabled(tmpdir, seed):
    """Check basic functionality of bed-days class when the health-system has been disabled"""
    _bed_type = bed_types[0]
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={'Facility_ID': level3_facility_ids, _bed_type: 0}))
    hsi = make_hsi(level='2', beddays={_bed_type: 10})

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            self.hsi = hsi(self)
            self.sim.healthsystem.schedule(self.hsi, [0], topen=2)  # person 0 attends care on 3rd January
            self.regular(lambda: self.sim.demography.do_death([0], 'Other'), years=1000, start=Date(2010, 1, 6))

    sim = make_sim(seed, Module_(), days=100, disable=True, path=path)
    sim.run_simulation_to(to_date=sim.end_date)

    # The HSI ran, with all the bed-days it asked for (although there are no beds)
    assert sim.modules['Module_'].hsi.beds_received[0] == {_bed_type: 10}
    assert not sim.people.alive[ss.uids([0])][0]  # person 0 has died


def test_the_use_of_beds_from_multiple_facilities(tmpdir, seed):
    """Test the functionalities of BedDays class when multiple facilities are defined"""
    # capacity designated for two regions: Northern (129) and Central (130)
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={
        'Facility_ID': [129, 130], 'bedtype1': 50, 'bedtype2': 100}))

    days_sim = 21
    sim = make_sim(seed, days=days_sim, path=path)
    hs = sim.modules['HealthSystem']

    person_info = [
        ("Chitipa", 129),    # <-- in the Northern region, so use facility_id 129 (for which capacity is defined)
        ("Kasungu", 130),    # <-- in the Central region, so use facility_id 130 (for which capacity is defined)
        ("Machinga", 128)    # <-- in the Southern region, so use facility_id 128 (for which no capacity is defined)
    ]
    dem = sim.demography
    for _person_id, (district, _) in enumerate(person_info):
        dem.district_of_residence[ss.uids([_person_id])] = dem.districts.index(district)

    # reset bed days tracker to the start of the simulation
    hs.beds.init(sim, 1.0)

    bedtype1_dur = 4
    footprint = np.array([[bedtype1_dur, 0]])
    bedtype1_capacity = [50, 50]

    for _person_id in [0, 1]:
        hs.beds.impose(ss.uids([_person_id]), footprint)
        _fac_id = person_info[_person_id][1]
        tracker = hs.beds.free[0, hs.beds.facility_index[_fac_id], 0:days_sim]
        assert (
            [bedtype1_capacity[_person_id] - 1] * bedtype1_dur
            + [bedtype1_capacity[_person_id]] * (days_sim - bedtype1_dur)
            == tracker
        ).all()

    # -- Check that there is an error if there is demand for beddays in a region for which no capacity is defined
    with pytest.raises(KeyError):
        hs.beds.impose(ss.uids([2]), footprint)


def test_bed_days_allocation_to_HSI(tmpdir, seed):
    """Checks the functionality of `issue()` (TLO's `issue_bed_days_according_to_availability`) in providing the best
    possible footprint to the HSI, given the requested footprint and the current state of the trackers"""
    # Only one bed of the each of the required type at each facility.
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={
        'Facility_ID': level3_facility_ids, 'bed_A': 1, 'bed_B': 1}))

    def check_footprint_against_expectation(footprint_requested, fn_edit_bed_tracker, expected_footprint_sent_to_hsi):
        sim = make_sim(seed, n=1, path=path)
        beds = sim.healthsystem.beds
        beds.init(sim, 1.0)
        fn_edit_bed_tracker(beds.free[:, bed_facility(sim, 0), :])
        provided = beds.issue(ss.uids([0]), beds.footprint_array(footprint_requested))[0]
        assert expected_footprint_sent_to_hsi == dict(zip(beds.types, provided.tolist()))

    A, B = 0, 1  # Bed types, in the tracker of the facility: [bed type, day]

    def make_no_changes(_bed_tracker):
        pass

    def make_bed_b_available_on_first_day_only(_bed_tracker):
        _bed_tracker[B, 1:] = 0

    def make_bed_b_not_available_on_first_day(_bed_tracker):
        _bed_tracker[B, 0] = 0

    def make_bed_a_available_on_first_day_only(_bed_tracker):
        _bed_tracker[A, 1:] = 0

    def make_bed_a_not_available_on_first_day(_bed_tracker):
        _bed_tracker[A, 0] = 0

    def make_bed_a_available_only_on_first_day_and_bed_b_available_on_first_and_second_day_only(_bed_tracker):
        make_bed_a_available_on_first_day_only(_bed_tracker)
        _bed_tracker[B, 2:] = 0

    def make_bed_a_and_b_available_on_first_day_only(_bed_tracker):
        make_bed_a_available_on_first_day_only(_bed_tracker)
        make_bed_b_available_on_first_day_only(_bed_tracker)

    # A: When only requesting a bed of the lowest tier:
    check_footprint_against_expectation({'bed_A': 0, 'bed_B': 3}, make_no_changes, {'bed_A': 0, 'bed_B': 3})
    check_footprint_against_expectation({'bed_A': 0, 'bed_B': 3}, make_bed_b_available_on_first_day_only,
                                        {'bed_A': 0, 'bed_B': 1})
    check_footprint_against_expectation({'bed_A': 0, 'bed_B': 3}, make_bed_b_not_available_on_first_day,
                                        {'bed_A': 0, 'bed_B': 0})

    # B: When requesting a bed of the highest tier only:
    check_footprint_against_expectation({'bed_A': 3, 'bed_B': 0}, make_no_changes, {'bed_A': 3, 'bed_B': 0})
    check_footprint_against_expectation({'bed_A': 3, 'bed_B': 0}, make_bed_a_available_on_first_day_only,
                                        {'bed_A': 1, 'bed_B': 2})
    check_footprint_against_expectation({'bed_A': 3, 'bed_B': 0}, make_bed_a_not_available_on_first_day,
                                        {'bed_A': 0, 'bed_B': 3})

    # C: When requesting a bed of the highest and lowest tier:
    check_footprint_against_expectation({'bed_A': 3, 'bed_B': 3}, make_bed_a_available_on_first_day_only,
                                        {'bed_A': 1, 'bed_B': 5})
    check_footprint_against_expectation(
        {'bed_A': 3, 'bed_B': 3},
        make_bed_a_available_only_on_first_day_and_bed_b_available_on_first_and_second_day_only,
        {'bed_A': 1, 'bed_B': 1})
    check_footprint_against_expectation({'bed_A': 3, 'bed_B': 3}, make_bed_a_and_b_available_on_first_day_only,
                                        {'bed_A': 1, 'bed_B': 0})


def test_bed_days_allocation_information_is_provided_to_HSI(tmpdir, seed):
    """Checks the HSI is "informed" of the bed days footprint provided to it"""
    district_of_residence = 'Zomba'   # Where person_id=0 is resident: Zomba district is in in the Southern region
    facility_id = 128  # Facility that will provide the beds (Referral Hospital_Southern)
    footprint_requested = {'bed_A': 3, 'bed_B': 3}
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={
        'Facility_ID': [facility_id], 'bed_A': 1, 'bed_B': 1}))

    sim = make_sim(seed, DummyModule(), n=1, days=1, path=path)
    hs = sim.healthsystem
    dem = sim.demography
    dem.district_of_residence[ss.uids([0])] = dem.districts.index(district_of_residence)

    # Edit the bed tracker so that the bed of the higher tier is not available after the 1st day, but the lower tier is
    hs.beds.free[0, hs.beds.facility_index[facility_id], 1] = 0

    # Make the HSI and schedule it to occur on the first day of the simulation.
    hsi_event = make_hsi(level='2', beddays=footprint_requested)(sim.modules['DummyModule'])
    hs.schedule(hsi_event, [0], topen=0)
    sim.run_simulation_to(to_date=sim.end_date)

    assert {'bed_A': 1, 'bed_B': 5} == hsi_event.beds_received[0]


def test_in_patient_admission_included_in_appt_footprint_if_any_bed_days():
    """Check that the in-patient admission appointment types are added to the footprint of an HSI with bed-days
    (TLO's `add_first_day_inpatient_appts_to_footprint`; here `HealthSystem.full_footprint`)"""
    from tlo.methods.bed_days import (
        IN_PATIENT_ADMISSION,
        IN_PATIENT_DAY_FIRST_DAY,
        IN_PATIENT_DAY_SUBSEQUENT_DAYS,
    )

    footprint = {'Under5OPD': 1}
    footprint_with_correct_inpatient_admission_and_inpatient_day = {
        **footprint, **IN_PATIENT_DAY_FIRST_DAY, **IN_PATIENT_ADMISSION
    }

    class HSI_Footprints(HSI):
        FOOTPRINTS = [
            footprint_with_correct_inpatient_admission_and_inpatient_day,
            footprint,
            {**footprint, **IN_PATIENT_ADMISSION},
            {**footprint, **IN_PATIENT_DAY_SUBSEQUENT_DAYS},
            {'Under5OPD': 1, 'IPAdmission': 99, 'InpatientDays': 99},
            {},
        ]

    hsi = HSI_Footprints(None)

    def add_first_day_inpatient_appts_to_footprint(i):
        return healthsystem.HealthSystem.full_footprint(None, hsi, i, True)

    # If in-patient admission appointment is present already, no change is made:
    assert footprint_with_correct_inpatient_admission_and_inpatient_day == add_first_day_inpatient_appts_to_footprint(0)

    # If in-patient admission or in-patient appointment is not present or is incomplete, is it added:
    for i in [1, 2, 3]:
        assert footprint_with_correct_inpatient_admission_and_inpatient_day == \
            add_first_day_inpatient_appts_to_footprint(i)

    # If the in-patient admission is wrong, then it is corrected:
    assert footprint_with_correct_inpatient_admission_and_inpatient_day == add_first_day_inpatient_appts_to_footprint(4)

    # If the footprint is blank, then the bed-days appointments are added:
    assert {**IN_PATIENT_DAY_FIRST_DAY, **IN_PATIENT_ADMISSION} == add_first_day_inpatient_appts_to_footprint(5)

    # Without bed-days, the footprint is unchanged
    assert footprint == healthsystem.HealthSystem.full_footprint(None, hsi, 1, False)


def test_in_patient_appt_included_and_logged(tmpdir, seed):
    """Check that in-patient appointments (admission and in-patients) are used correctly for in-patients. (TLO read
    the detailed log of each HSI, which the port does not write: here, the counts of HSIs logged each day.)"""
    from tlo.methods.bed_days import IN_PATIENT_ADMISSION, IN_PATIENT_DAY_SUBSEQUENT_DAYS

    _bed_type = bed_types[0]
    date_of_admission = Date(2010, 1, 3)
    dur_stay_in_days = 5
    date_of_discharge = date_of_admission + pd.DateOffset(days=dur_stay_in_days - 1)
    footprint = {'Over5OPD': 1}
    num_persons = 3
    hsi = make_hsi(level='2', footprint=footprint, beddays={_bed_type: dur_stay_in_days})

    class Module_(DummyModule):
        def init_post(self):
            Module.init_post(self)
            self.sim.healthsystem.schedule(hsi(self), list(range(num_persons)),
                                           topen=(date_of_admission - start_date).days)

    sim = make_sim(seed, Module_(), days=100, hsi_event_count_log_period='day', log_config={
        'filename': 'temp', 'directory': tmpdir, 'suppress_stdout': True,
        'custom_levels': {"tlo.methods.healthsystem": logging.DEBUG}})
    sim.run_simulation_to(to_date=sim.end_date)

    # The appointments of the HSIs run each day
    summary = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem.summary']
    details = summary['hsi_event_details']['hsi_event_key_to_event_details'].iloc[0]
    appts_by_date = {}
    for date, counts in zip(summary['hsi_event_counts'].date, summary['hsi_event_counts'].hsi_event_key_to_counts):
        total = Counter()
        for key, n in counts.items():
            for appt, k in dict(map(tuple, details[str(key)]['appt_footprint'])).items():
                total[appt] += k * n
        appts_by_date[pd.Timestamp(date)] = dict(total)
    appts_freq_by_date = pd.DataFrame(appts_by_date).T.fillna(0).astype(int)
    appts_freq_by_date = appts_freq_by_date.loc[appts_freq_by_date.sum(axis=1) > 0]

    expectation = pd.concat(
        [
            pd.DataFrame(index=[date_of_admission],
                         data={k: num_persons * v for k, v in IN_PATIENT_ADMISSION.items()}),
            pd.DataFrame(index=pd.date_range(date_of_admission + pd.DateOffset(days=1), date_of_discharge),
                         data={k: num_persons * v for k, v in IN_PATIENT_DAY_SUBSEQUENT_DAYS.items()}),
            pd.DataFrame(index=[date_of_admission],
                         data={k: num_persons * v for k, v in footprint.items()}),
        ], axis=1).fillna(0).astype(int)

    pd.testing.assert_frame_equal(appts_freq_by_date[expectation.columns], expectation,
                                  check_dtype=False, check_names=False, check_freq=False, check_index_type=False)


def test_beddays_availability_switch(tmpdir, seed):
    """
    Test that calling bed_days.switch_beddays_availability correctly updates the
    bed capacities and adjusts the existing trackers to reflect the new capacities.
    """
    facility_id_with_patient = 128
    facility_id_without_patient = 129
    bedtype1_init_capacity = 5
    bedtype2_init_capacity = 10
    path = resources_with_bed_capacity(tmpdir, pd.DataFrame(data={
        "Facility_ID": [facility_id_with_patient, facility_id_without_patient],
        "bedtype1": bedtype1_init_capacity, "bedtype2": bedtype2_init_capacity}))

    sim = make_sim(seed, days=10, path=path)
    dem = sim.demography
    dem.district_of_residence[ss.uids([0])] = dem.districts.index('Zomba')  # <-- patient 0 is admitted at 128
    beds = sim.healthsystem.beds
    beds.init(sim, 1.0)
    beds.impose(ss.uids([0]), np.array([[3, 0]]))

    # Have the bed_days availability switch to "none" on the 2nd simulation day
    beds.switch_beddays_availability("none", effective_on_and_from=1)

    assert not beds.capacity.any(), "At least one bed capacity was not set to 0"
    fw, fwo = beds.facility_index[facility_id_with_patient], beds.facility_index[facility_id_without_patient]
    bedtype1, bedtype2 = beds.free[0], beds.free[1]
    assert bedtype1[fw, 0] == bedtype1_init_capacity - 1 and bedtype1[fwo, 0] == bedtype1_init_capacity
    assert (bedtype1[fw, 1:3] == -1).all() and (bedtype1[fwo, 1:3] == 0).all()
    assert (bedtype1[:, 3:] == 0).all()
    assert (bedtype2[:, 1:] == 0).all()
    assert (bedtype2[:, 0] == bedtype2_init_capacity).all()
