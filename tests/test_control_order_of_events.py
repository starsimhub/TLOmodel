import pandas as pd

from tlo import Date, Simulation
from tlo.methods.fullmodel import fullmodel

start_date = Date(2010, 1, 1)


def test_control_of_ordering_in_full_model(seed):
    """Check that the ordering of the work of each day in the full_model is as expected, i.e.
    * Second-to-last in the day is: `HealthSeekingBehaviour` (TLO's `HealthSeekingBehaviourPoll`)
    * Last in the day is: `HealthSystem` (TLO's `HealthSystemScheduler`)
    """
    sim = Simulation(start_date=start_date, seed=seed, log_config={'suppress_stdout': True})
    sim.register(*fullmodel())
    sim.make_initial_population(n=100)
    end_date = start_date + pd.DateOffset(days=10)
    sim.initialise(end_date=end_date)

    # Replace `observe` (which runs each part of a module's day) with a version that records what ran
    original = sim.observe
    ran = []

    def replacement_observe(module, fn):
        ran.append((sim.date, type(module).__name__, fn.__name__))
        return original(module, fn)

    sim.observe = replacement_observe

    # Run simulation
    sim.run_simulation_to(to_date=end_date)

    # Check order is as expected every day
    log = pd.DataFrame(ran, columns=['date', 'module', 'fn'])
    assert log.date.nunique() == 10
    for _date, order_of_events in log.groupby('date'):
        modules = tuple(order_of_events.module)
        assert 'HealthSeekingBehaviour' == modules[-2], "HealthSeekingBehaviour is not the second-to-last of the day"
        assert 'HealthSystem' == modules[-1], "HealthSystem is not the last of the day"
