from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tlo import Date, DateOffset, Simulation, logging
from tlo.analysis.utils import merge_log_files, parse_log_file
from tlo.methods.fullmodel import fullmodel


def _check_basic_simulation_attributes_equal(
    simulation_1: Simulation, simulation_2: Simulation
) -> None:
    for attribute in [
        "start_date",
        "end_date",
        "date",
        "show_progress_bar",
        "seed",
        "initialized",
        "pop_size",
    ]:
        assert getattr(simulation_1, attribute) == getattr(simulation_2, attribute)


def _check_modules_are_equal(simulation_1: Simulation, simulation_2: Simulation) -> None:
    modules_1, modules_2 = simulation_1.modules, simulation_2.modules
    assert modules_1.keys() == modules_2.keys()
    for module_name, module_1 in modules_1.items():
        module_2 = modules_2[module_name]
        assert module_2.parameters.keys() == module_1.parameters.keys()
        assert [s.name for s in getattr(module_1, 'state_list', [])] == [s.name for s in getattr(module_2, 'state_list', [])]


def _check_population_equal(simulation_1: Simulation, simulation_2: Simulation) -> None:
    if not simulation_1.initialized:
        return
    assert np.array_equal(simulation_1.people.alive.uids, simulation_2.people.alive.uids)
    pd.testing.assert_frame_equal(simulation_1.population.props, simulation_2.population.props)


def _check_health_system_equal(simulation_1: Simulation, simulation_2: Simulation) -> None:
    if not simulation_1.initialized:
        return
    hs_1, hs_2 = simulation_1.healthsystem, simulation_2.healthsystem
    assert hs_1.counts == hs_2.counts
    assert hs_1.never_ran_counts == hs_2.never_ran_counts


def _check_simulations_are_equal(
    simulation_1: Simulation, simulation_2: Simulation
) -> None:
    _check_basic_simulation_attributes_equal(simulation_1, simulation_2)
    _check_modules_are_equal(simulation_1, simulation_2)
    _check_health_system_equal(simulation_1, simulation_2)
    _check_population_equal(simulation_1, simulation_2)


@pytest.fixture(scope="module")
def resource_file_path():
    return Path(__file__).parents[1] / "resources"


@pytest.fixture(scope="module")
def initial_population_size():
    return 1000


@pytest.fixture(scope="module")
def start_date():
    return Date(2010, 1, 1)


@pytest.fixture(scope="module")
def end_date(start_date):
    return start_date + DateOffset(days=60)


@pytest.fixture(scope="module")
def intermediate_date(start_date, end_date):
    return start_date + (end_date - start_date) / 2


@pytest.fixture(scope="module")
def logging_custom_levels():
    return {"*": logging.INFO}


def _simulation_factory(
    output_directory, start_date, seed, resource_file_path, logging_custom_levels
):
    log_config = {
        "filename": "test",
        "directory": output_directory,
        "custom_levels": logging_custom_levels,
        "suppress_stdout": True,
    }
    simulation = Simulation(
        start_date=start_date,
        seed=seed,
        log_config=log_config,
        resourcefilepath=resource_file_path
    )
    simulation.register(
        *fullmodel()
    )
    return simulation


@pytest.fixture
def simulation(tmp_path, start_date, seed, resource_file_path, logging_custom_levels):
    return _simulation_factory(
        tmp_path, start_date, seed, resource_file_path, logging_custom_levels
    )


@pytest.fixture(scope="module")
def simulated_simulation(
    tmp_path_factory,
    start_date,
    end_date,
    seed,
    resource_file_path,
    initial_population_size,
    logging_custom_levels,
):
    tmp_path = tmp_path_factory.mktemp("simulated_simulation")
    simulation = _simulation_factory(
        tmp_path, start_date, seed, resource_file_path, logging_custom_levels
    )
    simulation.make_initial_population(n=initial_population_size)
    simulation.simulate(end_date=end_date)
    return simulation


def test_save_to_pickle_creates_file(tmp_path, simulation):
    pickle_path = tmp_path / "simulation.pkl"
    simulation.save_to_pickle(pickle_path=pickle_path)
    assert pickle_path.exists()


def test_save_load_pickle_after_initialising(
    tmp_path, simulation, initial_population_size, end_date
):
    simulation.make_initial_population(n=initial_population_size)
    simulation.initialise(end_date=end_date)
    pickle_path = tmp_path / "simulation.pkl"
    simulation.save_to_pickle(pickle_path=pickle_path)
    loaded_simulation = Simulation.load_from_pickle(pickle_path)
    _check_simulations_are_equal(simulation, loaded_simulation)


def test_save_load_pickle_after_simulating(tmp_path, simulated_simulation):
    pickle_path = tmp_path / "simulation.pkl"
    simulated_simulation.save_to_pickle(pickle_path=pickle_path)
    loaded_simulation = Simulation.load_from_pickle(pickle_path)
    _check_simulations_are_equal(simulated_simulation, loaded_simulation)


def _check_parsed_logs_are_equal(
    log_path_1: Path,
    log_path_2: Path,
    module_name_key_pairs_to_skip: set[tuple[str, str]],
    modules_to_skip: frozenset[str] = frozenset(),
) -> None:
    logs_dict_1 = {k: v for k, v in parse_log_file(log_path_1).items() if k not in modules_to_skip}
    logs_dict_2 = {k: v for k, v in parse_log_file(log_path_2).items() if k not in modules_to_skip}
    assert logs_dict_1.keys() == logs_dict_2.keys()
    for module_name in logs_dict_1.keys():
        module_logs_1 = logs_dict_1[module_name]
        module_logs_2 = logs_dict_2[module_name]
        assert module_logs_1.keys() == module_logs_2.keys()
        for key in module_logs_1:
            if key == "_metadata":
                assert module_logs_1[key] == module_logs_2[key]
            elif (module_name, key) not in module_name_key_pairs_to_skip:
                assert module_logs_1[key].equals(module_logs_2[key]), f"{module_name} log {key} not equal"


@pytest.mark.parametrize('with_deaths_log', [False, True])
def test_continuous_and_interrupted_simulations_equal(
    tmp_path,
    simulation,
    simulated_simulation,
    initial_population_size,
    intermediate_date,
    end_date,
    logging_custom_levels,
    with_deaths_log,
):
    if not with_deaths_log:
        logging.getLogger('tlo.methods.demography.detail').setLevel(logging.WARNING)
    simulation.make_initial_population(n=initial_population_size)
    simulation.initialise(end_date=end_date)
    simulation.run_simulation_to(to_date=intermediate_date)
    pickle_path = tmp_path / "simulation.pkl"
    simulation.save_to_pickle(pickle_path=pickle_path)
    simulation.close_output_file()
    log_config = {
        "filename": "test_continued",
        "directory": tmp_path,
        "custom_levels": logging_custom_levels,
        "suppress_stdout": True,
    }
    interrupted_simulation = Simulation.load_from_pickle(pickle_path, log_config)
    if not with_deaths_log:
        logging.getLogger('tlo.methods.demography.detail').setLevel(logging.WARNING)
    interrupted_simulation.run_simulation_to(to_date=end_date)  # Runs to the end date, so finishes the run
    _check_simulations_are_equal(simulated_simulation, interrupted_simulation)
    merged_log_path = tmp_path / "concatenated.log"
    merge_log_files(
        simulation.log_filepath, interrupted_simulation.log_filepath, merged_log_path
    )
    _check_parsed_logs_are_equal(
        simulated_simulation.log_filepath, merged_log_path,
        {("tlo.simulation", "info")}, set() if with_deaths_log else {"tlo.methods.demography.detail"}
    )


def test_run_simulation_to_past_end_date_raises(
    simulation, initial_population_size, end_date
):
    simulation.make_initial_population(n=initial_population_size)
    simulation.initialise(end_date=end_date)
    with pytest.raises(ValueError, match="after the end date"):
        simulation.run_simulation_to(to_date=end_date + DateOffset(days=1))


def test_run_simulation_without_initialisation_raises(
    simulation, initial_population_size, end_date
):
    simulation.make_initial_population(n=initial_population_size)
    with pytest.raises(RuntimeError, match="initialise"):
        simulation.run_simulation_to(to_date=end_date)


def test_initialise_simulation_twice_raises(
    simulation, initial_population_size, end_date
):
    simulation.make_initial_population(n=initial_population_size)
    simulation.initialise(end_date=end_date)
    with pytest.raises(RuntimeError, match="already initialised"):
        simulation.initialise(end_date=end_date)


def test_resourcefilepath_is_set_correctly(simulation, resource_file_path):
    assert simulation.resourcefilepath == resource_file_path
