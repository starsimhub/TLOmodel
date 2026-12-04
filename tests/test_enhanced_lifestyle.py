""""
This is a test file for Lifestyle Module. It contains a number of checks to ensure everything is running as expected
"""
import pandas as pd
import pytest

from tlo import Date, Simulation
from tlo.core import Module
from tlo.methods import demography, enhanced_lifestyle

start_date = Date(2010, 1, 1)
end_date = Date(2012, 4, 1)
popsize = 20_000


@pytest.fixture
def simulation(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle()
                 )
    return sim


def check_properties(df):
    # no one under 15 can be overweight, low exercise, tobacco, excessive alcohol, married
    under15 = df.age_years < 15
    assert not (under15 & pd.notna(df.li_bmi)).any()
    assert not (under15 & df.li_low_ex).any()
    assert not (under15 & df.li_tob).any()
    assert not (under15 & df.li_ex_alc).any()
    assert not (under15 & (df.li_mar_stat != 1)).any()

    # education: no one 0-5 should be in education
    assert not ((df.age_years < 5) & (df.li_in_ed | (df.li_ed_lev != 1))).any()

    # education: no one under 13 can be in secondary education
    assert not ((df.age_years < 13) & (df.li_ed_lev == 3)).any()

    # education: no one over age 20 in education
    assert not ((df.age_years > 20) & df.li_in_ed).any()

    # Check sex workers, only women and non-zero:
    assert df.loc[df.sex == 'F'].li_is_sexworker.any()
    assert not df.loc[df.sex == 'M'].li_is_sexworker.any()

    # Check circumcision (no women circumcised, some men circumcised)
    assert not df.loc[df.sex == 'F'].li_is_circ.any()
    assert df.loc[df.sex == 'M'].li_is_circ.any()


def test_properties(simulation):
    simulation.make_initial_population(n=popsize)
    simulation.initialise(end_date=end_date)
    check_properties(simulation.population.props)
    simulation.run_simulation_to(to_date=end_date)
    check_properties(simulation.population.props)


def test_assign_rural_urban_by_district(simulation):
    """ Rural or urban status follows the district: everyone in a district with probability 1.0 of being urban (Lilongwe
    City) is urban, and everyone in a district with probability 0 is rural """
    simulation.make_initial_population(n=popsize)
    simulation.initialise(end_date=start_date + pd.DateOffset(days=1))
    prop_urban = simulation.lifestyle.prop_urban
    assert prop_urban['Lilongwe City'] == 1.0
    df = simulation.population.props
    in_city = df.district_of_residence == 'Lilongwe City'
    assert in_city.any()
    assert df.loc[in_city, 'li_urban'].all()
    rural_districts = prop_urban.index[prop_urban == 0]
    in_rural = df.district_of_residence.isin(rural_districts)
    assert not df.loc[in_rural, 'li_urban'].any()


def test_check_properties_daily_event(seed):
    """ A test that seeks to test the integrity of lifestyle properties. It contains a dummy module that checks every
    day that the properties are what they are expected to be """
    class DummyModule(Module):
        """ a dummy module for testing lifestyle properties """
        INIT_DEPENDENCIES = {'Demography', 'Lifestyle'}

        def __init__(self, name='dummymodule', **kwargs):
            super().__init__(name=name)
            self.n_checks = 0

        def step(self):
            check_properties(self.sim.population.props)
            self.n_checks += 1

    # Create simulation:
    end = Date(2011, 1, 1)
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        DummyModule()
    )
    sim.make_initial_population(n=2000)
    sim.simulate(end_date=end)
    assert sim.dummymodule.n_checks == (end - start_date).days
