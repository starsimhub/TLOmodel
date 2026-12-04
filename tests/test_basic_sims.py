"""
Basic simulations of a toy module of random deaths and one of random births (TLO's `tlo.test` modules, which are now
written here), on top of Demography
"""
import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, DateOffset, Module, Simulation, logging
from tlo.methods import demography


class RandomDeath(Module):
    """ Each month, each person alive dies with a given probability """
    INIT_DEPENDENCIES = {'Demography'}

    def __init__(self, name='randomdeath', death_probability=0.0):
        super().__init__(name=name)
        self.define_pars(death_probability=death_probability)
        self.rng = ss.random(name='random_death')

    def init_post(self):
        super().init_post()
        self.regular(self.poll, months=1, start=DateOffset(months=1))

    def poll(self):
        alive = self.sim.people.alive.uids
        self.sim.demography.do_death(alive[self.rng.rvs(alive) < self.pars.death_probability], 'Other')


class RandomBirth(Module):
    """ Each month, each woman alive who is not pregnant becomes pregnant with a given probability, and gives birth 9 months later """
    INIT_DEPENDENCIES = {'Demography'}

    def __init__(self, name='randombirth', pregnancy_probability=0.0):
        super().__init__(name=name)
        self.define_pars(pregnancy_probability=pregnancy_probability)
        self.define_states(
            ss.BoolArr('is_pregnant', default=False),
            ss.FloatArr('ti_birth'),
        )
        self.rng = ss.random(name='random_birth')

    def init_post(self):
        super().init_post()
        self.regular(self.poll, months=1, start=DateOffset(months=1))

    def poll(self):
        women = (self.sim.people.alive & self.sim.people.female & ~self.is_pregnant).uids
        pregnant = women[self.rng.rvs(women) < self.pars.pregnancy_probability]
        self.is_pregnant[pregnant] = True
        self.ti_birth[pregnant] = self.days_from_now(months=9)

    def step(self):
        mothers = (self.sim.people.alive & (self.ti_birth == self.day)).uids
        self.is_pregnant[mothers] = False
        self.ti_birth[mothers] = np.nan
        self.sim.do_births(mothers)


def test_individual_death():
    # Create a new simulation to orchestrate matters
    sim = Simulation(start_date=Date(2010, 1, 1), seed=1, log_config=dict(suppress_stdout=True))

    # Register a test module with random death
    rd = RandomDeath()
    sim.register(demography.Demography(), rd)
    assert sim.modules['RandomDeath'] is rd
    sim.modules['RandomDeath'].parameters['death_probability'] = 0.1
    assert rd.parameters['death_probability'] == 0.1
    rd.parameters['death_probability'] = 1.0  # Everyone dies at the first poll

    # Create a population of 2 individuals
    sim.make_initial_population(n=2)
    sim.initialise(end_date=Date(2010, 5, 1))
    df = sim.population.props
    assert len(df) == 2

    # Test individual-based property access
    assert df.at[0, 'is_alive']

    # Test population-based property access
    assert len(df.is_alive) == 2
    assert isinstance(df.is_alive, pd.Series)
    pd.testing.assert_series_equal(
        pd.Series([True, True]),
        df.is_alive,
        check_names=False,
        check_index=False)

    # Simulate for 4 months
    assert sim.date == Date(2010, 1, 1)
    sim.run_simulation_to(to_date=Date(2010, 5, 1))
    assert sim.date == Date(2010, 5, 1)

    # Check both died at the first poll (the population is a copy, made on each access)
    df = sim.population.props
    assert not df.is_alive.any()
    assert (df.date_of_death == Date(2010, 2, 1)).all()


@pytest.mark.filterwarnings(r"ignore:\s*A death .* was requested after")  # Requested between days, so it happens on the next day
def test_single_step_death():
    # This demonstrates how to test the implementation of a single event in isolation

    # Set up minimal simulation
    sim = Simulation(start_date=Date(2010, 1, 1), seed=1, log_config=dict(suppress_stdout=True))
    rd = RandomDeath(death_probability=0.5)
    sim.register(demography.Demography(), rd)
    sim.make_initial_population(n=100)
    sim.initialise(end_date=Date(2010, 3, 1))
    sim.run_simulation_to(to_date=Date(2010, 1, 2))
    alive_before = sim.people.alive.uids

    # Run the event of interest, then the day for its deaths to happen
    sim.modules['RandomDeath'].poll()
    sim.run_simulation_to(to_date=Date(2010, 1, 3))

    # Check it has behaved as expected: about half died, on that day
    df = sim.population.props
    died = ~df.is_alive[alive_before]
    assert 30 < died.sum() < 70
    assert (df.date_of_death[died[died].index] == Date(2010, 1, 2)).all()


def test_birth_and_death():
    # This combines both population-scope and individual-scope events,
    # with more complex logic.
    # Create a new simulation to orchestrate matters
    sim = Simulation(start_date=Date(2010, 1, 1), seed=2, log_config=dict(suppress_stdout=True))

    # Register modules
    rb = RandomBirth(pregnancy_probability=0.1)
    rd = RandomDeath(death_probability=0.01)
    sim.register(demography.Demography(), rb, rd)
    assert sim.modules['RandomBirth'] is rb
    assert sim.modules['RandomDeath'] is rd

    # Create a population of 200 individuals
    sim.make_initial_population(n=200)
    sim.initialise(end_date=Date(2012, 1, 1))
    assert len(sim.population.props) == 200

    # Simulate for 2 years
    assert sim.date == Date(2010, 1, 1)
    sim.run_simulation_to(to_date=Date(2012, 1, 1))
    assert sim.date == Date(2012, 1, 1)

    # Check there were births and deaths
    df = sim.population.props
    assert len(df) > 200
    assert not df.is_alive.all()

    # Check no-one gave birth after dying, and each child's mother is a woman
    children = df.loc[df.mother_id >= 0]
    mothers = df.loc[children.mother_id]
    assert (mothers.sex == 'F').all()
    assert (children.date_of_birth.values <= mothers.date_of_death.fillna(sim.end_date).values).all()

    # Check people can't become pregnant while already pregnant: births at least 9 months apart
    for _, births in children.groupby('mother_id').date_of_birth:
        births = births.sort_values()
        assert (births.iloc[:-1].values + pd.Timedelta(days=9 * 28) <= births.iloc[1:].values).all()


def test_show_progress_bar(capfd, seed):
    start_date = Date(2010, 1, 1)
    end_date = Date(2010, 2, 1)
    sim = Simulation(start_date=start_date, seed=seed, show_progress_bar=True)
    logger = logging.getLogger('tlo')
    assert not [h for h in logger.handlers if type(h).__name__ == 'StreamHandler']  # No logs to stdout
    rd = RandomDeath()
    sim.register(demography.Demography(), rd)
    sim.modules['RandomDeath'].parameters['death_probability'] = 0.1
    sim.make_initial_population(n=1)
    sim.simulate(end_date=end_date)
    captured = capfd.readouterr()
    assert "%" in captured.out and "2010-01-" in captured.out  # Starsim's progress bar, by date
