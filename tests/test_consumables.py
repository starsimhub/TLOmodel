"""
Tests of consumables. In the port, consumables are part of the HealthSystem (there is no separate Consumables class):
an HSI requests them for many people at once with `get_consumables(uids, ...)`, and the availability of each item at
each facility is drawn once a day.
"""
import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation
from tlo.analysis.utils import parse_log_file
from tlo.core import resources
from tlo.methods import demography, healthsystem
from tlo.methods.consumables import check_format_of_consumables_file
from tlo.methods.healthsystem import HSI

resourcefilepath = resources

mfl = pd.read_csv(resourcefilepath / "healthsystem" / "organisation" / "ResourceFile_Master_Facilities_List.csv")
fac_ids = set(mfl.loc[mfl.Facility_Level != '5'].Facility_ID)

person_0 = ss.uids([0])


class DummyModule(Module):
    pass


class HSI_Dummy(HSI):
    TREATMENT_ID = 'Dummy'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        pass


def get_sim(tmpdir=None, n=100, end_date=Date(2010, 1, 1), seed=0, **hs_kwargs):
    """ An initialised simulation with the HealthSystem and a DummyModule, and an HSI of the DummyModule """
    log_config = {'filename': 'tmp', 'directory': tmpdir, 'suppress_stdout': True} if tmpdir is not None else \
        {'suppress_stdout': True}
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=log_config)
    sim.register(demography.Demography(), healthsystem.HealthSystem(**hs_kwargs), DummyModule(),
                 sort_modules=False, check_all_dependencies=False)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=end_date)
    return sim, HSI_Dummy(sim.modules['DummyModule'])


def set_day(sim, ti):
    """ Move the simulation to another day (so that the availability of consumables is drawn again) """
    sim.t.ti = ti
    for m in sim.modules:
        m.t.ti = ti
    sim.healthsystem._cons_day = None


def request(hsi, item_codes, uids=person_0, **kwargs):
    """ The result of a request for one person, as TLO's (a bool, or a dict of bools by item) """
    out = hsi.get_consumables(uids, item_codes, **kwargs)
    if isinstance(out, dict):
        return {k: bool(v[0]) for k, v in out.items()}
    return bool(out[0])


def test_using_recognised_item_codes(seed):
    """Test the functionality of consumables with recognised item_codes."""
    sim, hsi = get_sim(seed=seed)
    sim.healthsystem.override_availability_of_consumables({0: 0.0, 1: 1.0})

    rtn = request(hsi, {0: 1, 1: 1}, return_individual_results=True)
    assert {0: False, 1: True} == rtn
    assert len(sim.healthsystem.not_recognised) == 0  # No item_codes recorded as not recognised.


def test_unrecognised_item_code_is_recorded(seed, tmpdir):
    """Check that when using an item_code that is not recognised, a working result is returned but the fact that
    an unrecognised item_code was requested is logged."""
    sim, hsi = get_sim(tmpdir=tmpdir, seed=seed)
    unrecognised = 4
    assert unrecognised not in sim.healthsystem.item_codes

    rtn = hsi.get_consumables(person_0, {unrecognised: 1}, return_individual_results=True)
    assert rtn[unrecognised].dtype == bool
    assert len(sim.healthsystem.not_recognised) > 0  # Some item_codes recorded as not recognised.

    # Check that it is logged at the end of the simulation
    sim.run_simulation_to(to_date=sim.end_date)
    log = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem']['item_codes_not_recognised']
    assert log['Dummy'].iloc[0] == [unrecognised]


def test_unrecognised_item_code_gives_warning(seed):
    """TLO's part of `test_unrecognised_item_code_is_recorded`: a warning is issued at the end of the simulation."""
    sim, hsi = get_sim(seed=seed)
    hsi.get_consumables(person_0, {4: 1})
    with pytest.warns(UserWarning) as recorded_warnings:
        sim.run_simulation_to(to_date=sim.end_date)
    assert len([_r for _r in recorded_warnings if str(_r.message).startswith('Item_Code')]) > 0


def test_consumables_availability_options(seed):
    """Check that the options for `availability` work as expected for recognised and unrecognised item_codes."""
    sim, hsi = get_sim(seed=seed)
    sim.healthsystem.override_availability_of_consumables({0: 0.0, 1: 1.0})
    all_items_request = [0, 1, 98, 99]

    options_and_expected_results = {
        "all": {_i: True for _i in all_items_request},
        "none": {_i: False for _i in all_items_request},
    }
    for _cons_availability_option, _expected_result in options_and_expected_results.items():
        sim.healthsystem.set_cons_availability(_cons_availability_option)
        assert _expected_result == request(hsi, {_i: 1 for _i in all_items_request}, to_log=False,
                                           return_individual_results=True)


def test_override_cons_availability(seed):
    """Check that the availability of a consumable can be over-ridden (with the default availability)."""
    sim, hsi = get_sim(seed=seed, end_date=Date(2010, 2, 1))
    hs = sim.healthsystem
    hs.override_availability_of_consumables({
        0: 0.0,  # Not available
        1: 1.0,  # Available
        2: 0.0,  # Not available -- but will be over-ridden
        3: 1.0   # Available -- but will be over-ridden
    })

    def request_item(item_code):
        return request(hsi, [item_code] if isinstance(item_code, int) else item_code, to_log=False)

    for day in range(30):
        set_day(sim, day)
        assert False is request_item(0)
        assert True is request_item(1)
        assert False is request_item(2)
        assert True is request_item(3)

    hs.override_availability_of_consumables({2: 1.0, 3: 0.0})

    for day in range(30):
        set_day(sim, day)
        assert False is request_item(0)
        assert True is request_item(1)
        assert True is request_item(2)
        assert False is request_item(3)


def test_override_cons_availability_with_all_or_none(seed):
    """The part of TLO's `test_override_cons_availability` with the availability 'all' and 'none'."""
    sim, hsi = get_sim(seed=seed)
    hs = sim.healthsystem
    hs.override_availability_of_consumables({0: 0.0, 1: 1.0, 2: 0.0, 3: 1.0})

    def request_item(item_code):
        return request(hsi, [item_code] if isinstance(item_code, int) else item_code, to_log=False)

    hs.set_cons_availability('all')
    assert True is request_item([0, 1, 2, 3])
    hs.override_availability_of_consumables({2: 1.0, 3: 0.0})
    assert True is request_item([0, 1, 2])
    assert False is request_item(3)

    hs.set_cons_availability('none')
    assert False is request_item([0, 1, 2, 3])
    hs.override_availability_of_consumables({2: 1.0, 3: 0.0})
    assert False is request_item([0, 1, 3])
    assert True is request_item(2)


@pytest.mark.slow
def test_consumables_available_at_right_frequency(seed):
    """Check that the availability of consumables following a request is as expected."""
    p_known_items = dict(zip(range(4), [0.0, 0.2, 0.8, 1.0]))
    requested_items = {**{_i: 1 for _i in p_known_items}, **{4: 1}}  # request for item_code=4 is not recognised.

    sim, hsi = get_sim(n=2000, seed=seed, end_date=Date(2011, 1, 1))
    hs = sim.healthsystem
    hs.override_availability_of_consumables(p_known_items)

    # One person in each district, each served by a different facility of level 1a: each is a trial each day
    alive = sim.people.alive.uids
    district = sim.demography.district_of_residence[alive]
    _, first = np.unique(district, return_index=True)
    uids = alive[np.sort(first)]
    assert len(uids) == len(sim.demography.districts)

    counter = {_i: 0 for _i in requested_items}
    n_days = 10_000 // len(uids) + 1
    for day in range(n_days):
        set_day(sim, day)
        rtn = hsi.get_consumables(uids, requested_items, return_individual_results=True)
        for _i in requested_items:
            counter[_i] += rtn[_i].sum()
    n_trials = n_days * len(uids)

    assert 0 == counter[0]
    assert n_trials == counter[3]

    def is_obs_frequency_consistent_with_expected_probability(n_obs, n_trials, p):
        """Returns True if the 99% binomial confidence interval on the estimate of frequency from `n_obs` successes out
         of `n_trials` includes the value `p`."""
        return np.isclose(p, n_obs / n_trials, atol=2.58 * (p * (1.0 - p) / n_trials) ** 0.5)

    for _i, _p in p_known_items.items():
        assert is_obs_frequency_consistent_with_expected_probability(n_obs=counter[_i], n_trials=n_trials, p=_p)

    # Check that the availability of the unknown item is the average of the known items at each facility (here, all
    # the items in the data, not only those four)
    facs = np.searchsorted(hs.cons_fac_ids, hs.facility_ids(uids, '1a'))
    average_availability_of_known_items = hs.cons_prob[0][facs].mean()
    assert is_obs_frequency_consistent_with_expected_probability(n_obs=counter[4], n_trials=n_trials,
                                                                 p=average_availability_of_known_items)


@pytest.mark.parametrize("p_known_items, expected_items_used", [
    # Test 1
    ({0: 0.0, 1: 1.0, 2: 1.0, 3: 1.0}, {}),
    # Test 2
    ({0: 1.0, 1: 1.0, 2: 0.0, 3: 1.0}, {0: 5, 1: 10, 3: 2})
])
def test_items_used_includes_only_available_items(seed, p_known_items, expected_items_used):
    """
    Test that 'items_used' includes only items that are available.
    Items should only be logged if the essential items are ALL available
    If essential items are available, then optional items can be logged as items_used if available
    Test 1: should not have any items_used as essential item 0 is not available
    Test 2: should have essential items logged as items_used, but optional item 2 is not available
    """
    sim, hsi = get_sim(seed=seed)
    sim.healthsystem.override_availability_of_consumables(p_known_items)

    hsi.get_consumables(person_0, item_codes={0: 5, 1: 10}, optional_item_codes={2: 7, 3: 2})

    items_used = dict(sim.healthsystem.cons_summary['Used'])
    assert items_used == expected_items_used, f"Expected items_used to be {expected_items_used}, but got {items_used}"


def test_use_get_consumables_by_hsi_method_get_consumables():
    """Test that the helper function 'get_consumables' of the HSI works as expected with different forms of input for
    item_codes."""
    item_code_is_available = [0, 1]
    item_code_not_available = [2, 3]
    sim, hsi_event = get_sim()
    hs = sim.healthsystem
    hs.override_availability_of_consumables({**{_i: 1.0 for _i in item_code_is_available},
                                             **{_i: 0.0 for _i in item_code_not_available}})

    def get_consumables(**kwargs):
        return request(hsi_event, kwargs.pop('item_codes', None), **kwargs)

    # -- input as `int`
    assert True is get_consumables(item_codes=item_code_is_available[0])
    assert False is get_consumables(item_codes=item_code_not_available[0])
    assert {item_code_not_available[0]: False} == get_consumables(
        item_codes=item_code_not_available[0], return_individual_results=True)

    # -- input as `list`
    assert True is get_consumables(item_codes=item_code_is_available)
    assert False is get_consumables(item_codes=item_code_not_available)
    assert False is get_consumables(item_codes=item_code_is_available + item_code_not_available)
    assert {item_code_is_available[0]: True, item_code_not_available[0]: False} == get_consumables(
        item_codes=[item_code_is_available[0], item_code_not_available[0]], return_individual_results=True)

    # -- input as `dict`
    assert True is get_consumables(item_codes={i: 10 for i in item_code_is_available})
    assert False is get_consumables(item_codes={i: 10 for i in item_code_not_available})
    assert {item_code_is_available[0]: True, item_code_not_available[0]: False} == get_consumables(
        item_codes={item_code_is_available[0]: 10, item_code_not_available[0]: 10},
        return_individual_results=True
    )

    # Optional items are checked for availability (and the request logged), but do not affect the result
    assert False is get_consumables(item_codes=[item_code_is_available[0], item_code_not_available[0]])
    assert True is get_consumables(item_codes=item_code_is_available[0], optional_item_codes=item_code_not_available[0])
    assert False is get_consumables(item_codes=item_code_not_available[0], optional_item_codes=item_code_is_available[0])

    # If the only consumables requested are optional, then the result is always True
    assert True is get_consumables(item_codes=[], optional_item_codes=item_code_not_available[0])
    assert True is get_consumables(item_codes=None, optional_item_codes=item_code_not_available[0])
    assert True is get_consumables(optional_item_codes=item_code_not_available[0])

    # Check that option `return_individual_results` works as expected when using `optional_item_codes`
    assert {item_code_is_available[0]: True, item_code_not_available[0]: False} == get_consumables(
        item_codes=item_code_is_available[0],
        optional_item_codes=item_code_not_available[0],
        return_individual_results=True
    )

    # Check that providing a treatment id to override sets treatment availability to 100%
    hs.override_cons_availability_for_treatment_ids(treatment_ids=[hsi_event.TREATMENT_ID], prob_available=1.0)
    assert True is get_consumables(item_codes=item_code_not_available[0])
    assert hsi_event.TREATMENT_ID in hs.cons_override_treatment_ids
    assert 1.0 == hs.cons_override_prob

    # check that when the parameter is reset to an empty list that there is no overriding
    hs.override_cons_availability_for_treatment_ids(treatment_ids=[])
    assert False is get_consumables(item_codes=item_code_not_available[0])
    assert 0 == len(hs.cons_override_treatment_ids)


def test_outputs_to_log(tmpdir):
    """Check that logging from Consumables is as expected."""

    class HSI_RequestsConsumables(HSI_Dummy):
        def apply(self, uids, info):
            self.get_consumables(uids, item_codes=[0, 1], to_log=True)

    class ModuleWithHSI(Module):
        def init_post(self):
            super().init_post()
            self.sim.healthsystem.schedule(HSI_RequestsConsumables(self), person_0, topen=0)

    sim = Simulation(start_date=Date(2010, 1, 1), seed=0,
                     log_config={'filename': 'tmp', 'directory': tmpdir, 'suppress_stdout': True})
    sim.register(demography.Demography(), healthsystem.HealthSystem(), ModuleWithHSI(), sort_modules=False,
                 check_all_dependencies=False)
    sim.make_initial_population(n=100)
    sim.initialise(end_date=sim.start_date + pd.DateOffset(days=1))
    sim.healthsystem.override_availability_of_consumables({0: 1.0, 1: 0.0})
    sim.run_simulation_to(to_date=sim.end_date)

    cons_log = parse_log_file(sim.log_filepath)['tlo.methods.healthsystem']['Consumables']
    assert len(cons_log)
    assert "{0: 1}" == cons_log.loc[cons_log.index[0], 'Item_Available']  # Item 0 (1 requested) is available
    assert "{1: 1}" == cons_log.loc[cons_log.index[0], 'Item_NotAvailable']  # Item 1 (1 requested) is not available


# ----------------------------------------------------------------------------
# Checks involving the actual ResourceFile used by default in the simulations
# ----------------------------------------------------------------------------


def test_check_format_of_consumables_file():
    """Run the check on the file used by default for the Consumables data"""
    path_to_file = resourcefilepath / 'healthsystem' / 'consumables'
    check_format_of_consumables_file(
        pd.read_csv(path_to_file / 'ResourceFile_Consumables_availability_small.csv'),
        fac_ids=fac_ids
    )
    check_format_of_consumables_file(
        pd.read_csv(path_to_file / 'ResourceFile_Consumables_availability_small_original.csv'),
        fac_ids=fac_ids
    )


@pytest.mark.slow
def test_every_declared_consumable_for_every_possible_hsi_using_actual_data(recwarn):
    """Check that every item_code that is declared can be requested from a person at every district and facility_level.
    """
    sim, hsi = get_sim(n=2000, end_date=Date(2011, 1, 1))
    hs = sim.healthsystem

    # One person in each district
    alive = sim.people.alive.uids
    _, first = np.unique(sim.demography.district_of_residence[alive], return_index=True)
    uids = alive[first]
    assert len(uids) == len(sim.demography.districts)

    levels = sorted(set(mfl.Facility_Level) - {'5'})
    covered = set()
    for month in range(1, 13):
        set_day(sim, (Date(2010, month, 1) - sim.start_date).days)
        for level in levels:
            covered |= set(hs.facility_ids(uids, level).tolist())
            for _item_code in hs.item_codes:
                hsi.get_consumables(uids, item_codes=int(_item_code), to_log=False, level=level)
    # Every facility (those of level 1b are merged with level 2, as TLO)
    assert covered == fac_ids - set(mfl.loc[mfl.Facility_Level == '1b'].Facility_ID)

    # Check that no item_codes recorded as being not recognised.
    assert len(hs.not_recognised) == 0


def test_get_item_code_from_item_name():
    """Check that can use `get_item_code_from_item_name` to retrieve the correct `item_code`."""
    hs = healthsystem.HealthSystem()
    lookup_df = pd.read_csv(
        resourcefilepath / "healthsystem" / "consumables" / "ResourceFile_Consumables_Items_and_Packages.csv"
    )
    example_item_names = [
        "Syringe, autodisposable, BCG, 0.1 ml, with needle",
        "Pentavalent vaccine (DPT, Hep B, Hib)",
        "Pneumococcal vaccine"
    ]
    for _item_name in example_item_names:
        _item_code = hs.get_item_code_from_item_name(_item_name)
        assert isinstance(_item_code, int)
        assert lookup_df.loc[lookup_df.Item_Code == _item_code].Items.values[0] == _item_name


def test_get_item_codes_from_package_name():
    """Check that can use `get_item_codes_from_package_name` to retrieve the correct `item_code`."""
    hs = healthsystem.HealthSystem()
    lookup_df = pd.read_csv(
        resourcefilepath / "healthsystem" / "consumables" / "ResourceFile_Consumables_Items_and_Packages.csv"
    )
    example_package_names = [
        "Implant",
        "Measles rubella vaccine",
        "HPV vaccine",
        "Tetanus toxoid (pregnant women)"
    ]
    for _pkg_name in example_package_names:
        _item_codes = hs.get_item_codes_from_package_name(_pkg_name)
        assert isinstance(_item_codes, dict)

        res_from_lookup = \
            lookup_df.loc[lookup_df.Intervention_Pkg == _pkg_name].set_index('Item_Code').sort_index()[
                'Expected_Units_Per_Case'].astype(float)

        pd.testing.assert_series_equal(
            res_from_lookup.groupby(res_from_lookup.index).sum(),
            pd.Series(_item_codes).sort_index(),
            check_names=False
        )


def test_consumables_availability_modes_that_depend_on_designations(seed):
    """Test that consumables availability can be manipulated in a manner than depends on the designations of
    consumables."""
    sim, hsi = get_sim(seed=seed, cons_availability='default')
    hs = sim.healthsystem
    assert hs.cons_availability == 'default'

    default_consumables_availability = hs.cons_prob.copy()

    designations = hs.designations
    item_codes = set(hs.item_codes.tolist())
    items_all = item_codes
    items_medicines = set(designations.index[designations['is_medicine']]).intersection(item_codes)
    items_diagnostics = set(designations.index[designations['is_diagnostic']]).intersection(item_codes)
    items_other = set(designations.index[designations['is_other']]).intersection(item_codes)
    items_vital = set(designations.index[designations['is_vital']]).intersection(item_codes)
    items_drug_or_vaccine = set(designations.index[designations['is_drug_or_vaccine']]).intersection(item_codes)

    def prob(items):
        return hs.cons_prob[:, :, np.isin(hs.item_codes, list(items))]

    alive = sim.people.alive.uids
    for availability in sorted(hs.cons_options):
        hs.set_cons_availability(availability)

        if not availability.startswith('scenario'):
            if availability in ('all', 'none'):
                # Every item, recognised or not, is available (or not) everywhere
                for code in [0, 1, 4]:
                    assert (hs.item_available(alive, code, '1a') == (availability == 'all')).all()
                continue
            elif availability == 'all_medicines_available':
                target_items = items_medicines
            elif availability == 'all_diagnostics_available':
                target_items = items_diagnostics
            elif availability == 'all_medicines_and_other_available':
                target_items = items_medicines.union(items_other)
            elif availability == 'all_vital_available':
                target_items = items_vital
            elif availability == 'all_drug_or_vaccine_available':
                target_items = items_drug_or_vaccine
            elif availability == 'default':
                continue
            else:
                raise ValueError(f'Unexpected availability: {availability}')

            # - Check probabilities for selected items are 1.0
            assert target_items
            assert (prob(target_items) == 1.0).all()

            # - Check that probabilities for other items are not all equal to 1.0
            non_target_items = items_all - target_items
            if non_target_items:
                assert not (prob(non_target_items) == 1.0).all()

        else:
            # For the other scenarios, the availability should be different to what it was at default
            assert not np.array_equal(hs.cons_prob, default_consumables_availability), \
                f"No change in actual availability when: {availability=}"


def test_switch_between_different_cons_availability_databases(seed):
    """Check that option to change consumable availability data source works as expected"""
    path_to_files = resourcefilepath / 'healthsystem' / 'consumables'
    options_for_availability = {
        'original': pd.read_csv(path_to_files / 'ResourceFile_Consumables_availability_small_original.csv'),
        'updated': pd.read_csv(path_to_files / 'ResourceFile_Consumables_availability_small.csv'),
    }

    _facility_id = 2
    _month = 1

    def get_sample_availability(df):
        return df.loc[
            (df.Facility_ID == _facility_id) & (df.month == _month),
            ['item_code', 'available_prop']
        ].set_index('item_code')['available_prop'].to_dict()
    sample_availability_in_raw_data = {k: get_sample_availability(v) for k, v in options_for_availability.items()}

    assert sample_availability_in_raw_data['original'] != sample_availability_in_raw_data['updated']

    for which_option in options_for_availability.keys():
        sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=dict(suppress_stdout=True))
        sim.register(demography.Demography(), healthsystem.HealthSystem())

        # Make the decision to switch following module registration
        sim.modules['HealthSystem'].parameters['cons_availability'] = 'default'
        sim.modules['HealthSystem'].parameters['data_source_for_cons_availability_estimates'] = which_option

        sim.make_initial_population(n=100)
        sim.simulate(end_date=sim.start_date)
        hs = sim.modules['HealthSystem']

        # check availability actually held during simulation matches intended data source
        assert get_sample_availability(hs.availability) == sample_availability_in_raw_data[which_option]
