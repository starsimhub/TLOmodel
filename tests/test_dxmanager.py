import collections

import numpy as np
import pytest
import starsim as ss

from tlo import Date, Module, Simulation
from tlo.methods import (
    chronicsyndrome,
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    mockitis,
    simplified_births,
    symptommanager,
)
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI


# --------------------------------------------------------------------------
# Create a very short-run simulation for use in the tests
# --------------------------------------------------------------------------

class DummyProperties(Module):
    """ Properties for testing diagnostic tests on (TLO's tests added these as columns of the dataframe) """
    def __init__(self, name=None):
        super().__init__(name)
        self.define_states(
            ss.BoolArr('AllTrue', default=True),
            ss.BoolArr('AllFalse', default=False),
            ss.FloatArr('AboveThreshold', default=1.0),
            ss.FloatArr('BelowThreshold', default=-1.0),
            ss.FloatArr('AllZero', default=0.0),
            ss.CatArr('CategoricalProperty', ['level0', 'level1', 'level2'], default='level0'),
        )


class HSI_Dummy(HSI):
    """ A dummy HSI from which the use of diagnostics can be tested """
    TREATMENT_ID = 'Dummy'
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{}]

    def apply(self, uids, info):
        pass


@pytest.fixture
def bundle(seed):
    Bundle = collections.namedtuple('Bundle',
                                    ['simulation',
                                     'hsi_event',
                                     'item_code_for_consumable_that_is_not_available',
                                     'item_code_for_consumable_that_is_available'])
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable_and_reject_all=True),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 healthburden.HealthBurden(),
                 mockitis.Mockitis(),
                 chronicsyndrome.ChronicSyndrome(),
                 DummyProperties())
    sim.make_initial_population(n=2000)
    sim.initialise(end_date=sim.start_date)

    hsi_event = HSI_Dummy(sim.modules['Mockitis'])

    # Make consumables with codes that are always and never available (at every facility)
    item_code_for_consumable_that_is_not_available = 0
    item_code_for_consumable_that_is_available = 1
    sim.healthsystem.override_availability_of_consumables({
        item_code_for_consumable_that_is_not_available: 0.0,
        item_code_for_consumable_that_is_available: 1.0})

    uids = sim.people.alive.uids
    assert hsi_event.get_consumables(uids, item_codes=item_code_for_consumable_that_is_available).all()
    assert not hsi_event.get_consumables(uids, item_codes=item_code_for_consumable_that_is_not_available).any()

    return Bundle(sim,
                  hsi_event,
                  item_code_for_consumable_that_is_not_available,
                  item_code_for_consumable_that_is_available)


def new_dx_manager(sim):
    """ The health system's DxManager, with no tests registered (TLO's tests made a new DxManager) """
    dx_manager = sim.healthsystem.dx_manager
    dx_manager.dx_tests = {}
    return dx_manager


def no_test_done(tried):
    return not any(v.any() for v in tried.values())

# --------------------------------------------------------------------------


def test_create_dx_test():
    my_test = DxTest(property='mi_status')
    assert isinstance(my_test, DxTest)

    # Check hash
    hashed = hash(my_test)
    assert isinstance(hashed, int)


def test_create_dx_test_and_register(bundle):
    sim = bundle.simulation

    my_test1 = DxTest(property='mi_status')
    my_test2 = DxTest(property='cs_status')

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=my_test1, my_test2=my_test2)
    dx_manager.register_dx_test(my_tuple_of_tests=(my_test1, my_test2))

    # Try to register the same test again under exactly the same name: should not throw error but not add a duplicate
    dx_manager.register_dx_test(my_test1=my_test1)
    assert 3 == len(dx_manager.dx_tests)

    # Register the same test under a different name: should be accepted
    dx_manager.register_dx_test(my_test2_diff_name_should_not_be_added=my_test2)
    assert 4 == len(dx_manager.dx_tests)

    # Attempt to over-write a test: same name but different DxTest: -> should not add a test and raise an ValueError
    with pytest.raises(ValueError):
        dx_manager.register_dx_test(my_test1=DxTest(property='is_alive'))
    assert 4 == len(dx_manager.dx_tests)


def test_create_duplicate_test_that_should_be_allowed(bundle):
    sim = bundle.simulation
    item_code_for_consumable_that_is_available = bundle.item_code_for_consumable_that_is_available

    my_test1_property_only = DxTest(property='mi_status')
    my_test1_property_and_consumable = DxTest(
        property='mi_status',
        item_codes=item_code_for_consumable_that_is_available,
    )
    my_test1_property_and_consumable_and_sensspec = DxTest(
        property='mi_status',
        item_codes=item_code_for_consumable_that_is_available,
        sensitivity=0.99,
        specificity=0.95
    )

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=my_test1_property_only, my_test1_copy=my_test1_property_only)
    assert len(dx_manager.dx_tests) == 2

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=my_test1_property_and_consumable,
                                my_test1_copy=my_test1_property_and_consumable)
    assert len(dx_manager.dx_tests) == 2

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=my_test1_property_and_consumable_and_sensspec,
                                my_test1_copy=my_test1_property_and_consumable_and_sensspec)
    assert len(dx_manager.dx_tests) == 2

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_list_of_tests1=(my_test1_property_and_consumable_and_sensspec, my_test1_property_only),
        my_list_of_tests1_copy=(my_test1_property_and_consumable_and_sensspec, my_test1_property_only)
    )
    assert len(dx_manager.dx_tests) == 2

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_list_of_tests1=(my_test1_property_and_consumable_and_sensspec, my_test1_property_only),
        my_list_of_tests1_copy=(my_test1_property_only, my_test1_property_and_consumable_and_sensspec)
    )
    assert len(dx_manager.dx_tests) == 2


def test_create_dx_test_and_run(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=DxTest(property='mi_status'))

    # Run it (for everyone at once) and check the result:
    uids = sim.people.alive.uids
    result_from_dx_manager = dx_manager.run_dx_test('my_test1', uids, hsi_event)
    assert np.array_equal(result_from_dx_manager, sim.mockitis.mi_status[uids])

    # Run it and check the result - getting a dict returned rather than a single value
    result_from_dx_manager = dx_manager.run_dx_test('my_test1', uids, hsi_event, use_dict_for_single=True)
    assert isinstance(result_from_dx_manager, dict)
    assert np.array_equal(result_from_dx_manager['my_test1'], sim.mockitis.mi_status[uids])


def test_create_dx_tests_with_consumable_useage_given_by_item_code_only(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_test1=DxTest(item_codes=bundle.item_code_for_consumable_that_is_not_available, property='mi_status'),
        my_test2=DxTest(item_codes=bundle.item_code_for_consumable_that_is_available, property='mi_status'),
    )

    person_id = ss.uids([0])

    # Confirm the my_test1 does not give result (TLO's None: here, whether each test was done)
    _, tried = dx_manager.run_dx_test('my_test1', person_id, hsi_event, report_dxtest_tried=True)
    assert no_test_done(tried)

    # Confirm that my_test2 does give result
    _, tried = dx_manager.run_dx_test('my_test2', person_id, hsi_event, report_dxtest_tried=True)
    assert not no_test_done(tried)


def test_dx_tests_with_optional_consumable(bundle):
    """Check that DxTest can be specified with optional consumables, the non-availability of which does not block
     getting the result."""
    sim = bundle.simulation
    hsi_event = bundle.hsi_event
    code = bundle.item_code_for_consumable_that_is_not_available

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_test_with_item_code_not_available_and_mandatory=DxTest(item_codes=code, property='mi_status'),
        my_test_with_item_code_not_available_and_optional=DxTest(optional_item_codes=code, property='mi_status'),
    )

    person_id = ss.uids([0])
    _, tried = dx_manager.run_dx_test('my_test_with_item_code_not_available_and_mandatory', person_id, hsi_event,
                                      report_dxtest_tried=True)
    assert no_test_done(tried)

    _, tried = dx_manager.run_dx_test('my_test_with_item_code_not_available_and_optional', person_id, hsi_event,
                                      report_dxtest_tried=True)
    assert not no_test_done(tried)


def test_run_batch_of_dx_test_in_one_call(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event
    code = bundle.item_code_for_consumable_that_is_available

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test1=DxTest(item_codes=code, property='mi_status'),
                                my_test2=DxTest(item_codes=code, property='cs_has_cs'))

    person_id = ss.uids([0])
    result = dx_manager.run_dx_test(['my_test1', 'my_test2'], person_id, hsi_event)

    assert isinstance(result, dict)
    assert list(result.keys()) == ['my_test1', 'my_test2']
    assert result['my_test1'][0] == sim.mockitis.mi_status[person_id][0]
    assert result['my_test2'][0] == sim.chronicsyndrome.cs_has_cs[person_id][0]


def test_create_tuple_of_dx_tests_which_fail_and_require_chain_execution(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    my_test1_not_available = DxTest(item_codes=bundle.item_code_for_consumable_that_is_not_available,
                                    property='mi_status')
    my_test2_is_available = DxTest(item_codes=bundle.item_code_for_consumable_that_is_available, property='mi_status')

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(single_test_not_available=my_test1_not_available)
    dx_manager.register_dx_test(tuple_of_tests_with_first_not_available=(my_test1_not_available, my_test2_is_available))
    dx_manager.register_dx_test(tuple_of_tests_with_first_available=(my_test2_is_available, my_test1_not_available))

    person_id = ss.uids([0])
    mi_status = sim.mockitis.mi_status[person_id][0]

    # Run the single test which requires a consumable that is not available: should not return result
    _, tried = dx_manager.run_dx_test('single_test_not_available', person_id, hsi_event, report_dxtest_tried=True)
    assert no_test_done(tried)

    # Run the tuple of test (when the first test fails): should return a result having run test1 and test2
    result, tests_tried = dx_manager.run_dx_test('tuple_of_tests_with_first_not_available', person_id, hsi_event,
                                                 report_dxtest_tried=True)
    assert result[0] == mi_status
    assert len(tests_tried) == 2
    assert not tests_tried['tuple_of_tests_with_first_not_available_0'][0]
    assert tests_tried['tuple_of_tests_with_first_not_available_1'][0]

    # Run the tuple of tests (when the first test succeeds): should return a result having run test1 only (the port
    # reports each test of the tuple, the second as not done)
    result, tests_tried = dx_manager.run_dx_test('tuple_of_tests_with_first_available', person_id, hsi_event,
                                                 report_dxtest_tried=True)
    assert result[0] == mi_status
    assert tests_tried['tuple_of_tests_with_first_available_0'][0]
    assert not tests_tried.get('tuple_of_tests_with_first_available_1', [False])[0]


def run_on_everyone(sim, hsi_event, **kwargs):
    """ Register a test, run it on everyone alive, and return the results """
    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test=DxTest(**kwargs))
    return dx_manager.run_dx_test('my_test', sim.people.alive.uids, hsi_event)


def test_create_dx_test_and_run_with_imperfect_sensitivity(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    # 0% sensitivity and perfect specificity: no positive results
    results = run_on_everyone(sim, hsi_event, property='AllTrue', sensitivity=0.0, specificity=1.0)
    assert sum(results) == 0.0

    # 100% sensitivity and perfect specificity: all positive results
    results = run_on_everyone(sim, hsi_event, property='AllTrue', sensitivity=1.0, specificity=1.0)
    assert sum(results) == len(results)

    # 50% sensitivity and perfect specificity: some (but not all) positive results
    results = run_on_everyone(sim, hsi_event, property='AllTrue', sensitivity=0.5, specificity=1.0)
    assert 0.0 < sum(results) < len(results)


def test_create_dx_test_and_run_with_bool_dx_and_imperfect_specificity(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    # 100% specificity: no positive results
    results = run_on_everyone(sim, hsi_event, property='AllFalse', specificity=1.0)
    assert sum(results) == 0.0

    # 0% specificity: all positive results
    results = run_on_everyone(sim, hsi_event, property='AllFalse', specificity=0.0)
    assert sum(results) == len(results)

    # 50% specificity: some (but not all) positive results
    results = run_on_everyone(sim, hsi_event, property='AllFalse', specificity=0.5)
    assert 0.0 < sum(results) < len(results)


def test_create_dx_test_and_run_with_cont_value_and_cutoff(bundle):
    # This test is for a property represented by a continuous variable and the DxTest should return True if the value
    # is above a certain threshold.
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test_on_above_threshold=DxTest(property='AboveThreshold', threshold=0.0),
                                my_test_on_below_threshold=DxTest(property='BelowThreshold', threshold=0.0))

    person_id = ss.uids([0])
    assert dx_manager.run_dx_test('my_test_on_above_threshold', person_id, hsi_event)[0]
    assert not dx_manager.run_dx_test('my_test_on_below_threshold', person_id, hsi_event)[0]


def test_create_dx_test_and_run_with_cont_dx_and_error(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_test_zero_stdev=DxTest(property='AllZero', measure_error_stdev=0.0),
        my_test_nonzero_stdev=DxTest(property='AllZero', measure_error_stdev=1.0),
    )

    result = dx_manager.run_dx_test(['my_test_zero_stdev', 'my_test_nonzero_stdev'], sim.people.alive.uids, hsi_event)
    assert all([0.0 == e for e in result['my_test_zero_stdev']])
    assert sum([abs(e) for e in result['my_test_nonzero_stdev']]) > 0


def set_categorical_property(sim, p):
    uids = sim.people.alive.uids
    values = np.random.default_rng(0).choice(['level0', 'level1', 'level2'], len(uids), p=p)
    sim.dummyproperties.CategoricalProperty[uids] = values
    return uids, values


def test_dx_with_categorial(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event
    uids, values = set_categorical_property(sim, [0.1, 0.1, 0.8])

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(
        my_test=DxTest(property='CategoricalProperty', target_categories=['level2']),
        my_test_w_no_sens=DxTest(property='CategoricalProperty', target_categories=['level2'], sensitivity=0.0),
        my_test_w_no_spec=DxTest(property='CategoricalProperty', target_categories=['level2'], specificity=0.0),
    )

    # Test with perfect sensitivity and specificity
    assert np.array_equal(dx_manager.run_dx_test('my_test', uids, hsi_event), values == 'level2')

    # Test with no sensitivity: will never detect the category when it is correct
    assert not dx_manager.run_dx_test('my_test_w_no_sens', uids, hsi_event).any()

    # Test with no specificity: will always detect the category if it not correct
    assert dx_manager.run_dx_test('my_test_w_no_spec', uids, hsi_event).all()


def test_dx_with_categorial_multiple_levels_accepted(bundle):
    sim = bundle.simulation
    hsi_event = bundle.hsi_event
    uids, values = set_categorical_property(sim, [0.3, 0.3, 0.4])

    dx_manager = new_dx_manager(sim)
    dx_manager.register_dx_test(my_test=DxTest(property='CategoricalProperty', target_categories=['level2', 'level0']))

    result = dx_manager.run_dx_test('my_test', uids, hsi_event)
    assert np.array_equal(result, (values == 'level2') | (values == 'level0'))
