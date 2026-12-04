import numpy as np
import pandas as pd
import pytest
import starsim as ss
from pytest import approx

from tlo import DAYS_IN_MONTH, DAYS_IN_YEAR, Date, Simulation, logging
from tlo.analysis.utils import compare_number_of_deaths, parse_log_file
from tlo.core import Cause, Module, cause_mappers, resources
from tlo.methods import demography, simplified_births
from tlo.methods.fullmodel import fullmodel

start_date = Date(2010, 1, 1)
end_date = Date(2015, 1, 1)
popsize = 500


@pytest.fixture
def simulation(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    core_module = demography.Demography()
    sim.register(core_module)
    return sim


def increase_risk_of_death(diarrhoea_module):
    """ As TLO's `tlo.methods.diarrhoea.increase_risk_of_death()` (not in the port): more deaths, which depend on
    dehydration and blood in the stool, which treatment cures """
    p = diarrhoea_module.parameters
    p['case_fatality_rate_AWD'] = 0.0001
    p['rr_diarr_death_bloody'] = 1000
    p['rr_diarr_death_severe_dehydration'] = 1000
    for name in ['rr_diarr_death_age24to59mo', 'rr_diarr_death_if_duration_longer_than_13_days', 'rr_diarr_death_untreated_HIV',
                 'rr_diarr_death_SAM', 'rr_diarr_death_alri', 'rr_diarr_death_cryptosporidium', 'rr_diarr_death_shigella']:
        p[name] = 1.0


def make_treatment_perfect(diarrhoea_module):
    """ As TLO's `tlo.methods.diarrhoea.make_treatment_perfect()` (not in the port) """
    p = diarrhoea_module.parameters
    for name in ['prob_WHOPlanC_cures_dehydration_if_severe_dehydration', 'prob_ORS_cures_dehydration_if_severe_dehydration',
                 'prob_ORS_cures_dehydration_if_non_severe_dehydration', 'prob_antibiotic_cures_dysentery',
                 'prob_hospitalization_on_danger_signs', 'sensitivity_severe_dehydration_visual_inspection']:
        p[name] = 1.0


def test_run_and_mothers_female(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(), simplified_births.SimplifiedBirths())
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    assert set(sim.demography.causes_of_death) == {'Other'}
    # check all mothers are female
    df = sim.population.props
    mothers = df.loc[df.mother_id >= 0, 'mother_id']
    assert len(mothers)
    assert (df.loc[mothers.values, 'sex'] == 'F').all()


def test_storage_of_cause_of_death(seed):
    class DummyModule(Module):
        CAUSES_OF_DEATH = {'a_cause': Cause(label='a_cause')}

        def __init__(self, name='dummymodule', **kwargs):
            super().__init__(name=name)

    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        DummyModule()
    )
    sim.make_initial_population(n=20)
    sim.initialise(end_date=Date(2010, 1, 10))
    assert {'Other', 'a_cause'} == set(sim.demography.causes_of_death)

    # Cause a person to die by the DummyModule
    person_id = 0
    sim.demography.do_death(ss.uids([person_id]), cause='a_cause')
    sim.run_simulation_to(to_date=Date(2010, 1, 3))

    person = sim.population.props.loc[person_id]
    assert not person.is_alive
    assert person.cause_of_death == 'a_cause'


@pytest.mark.slow
def test_cause_of_death_being_registered(tmpdir, seed):
    """Test that the modules can declare causes of death, that the mappers between tlo causes of death and gbd
    causes of death can be created correctly and that the analysis helper scripts can be used to produce comparisons
    between model outputs and GBD data."""
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config={
        'filename': 'temp',
        'directory': tmpdir,
        'custom_levels': {
            "*": logging.WARNING,
            'tlo.methods.demography': logging.INFO
        },
        'suppress_stdout': True,
    })

    sim.register(
        *fullmodel(
            module_kwargs={"HealthSystem": {"disable": True}},
        )
    )

    # Increase risk of death of Diarrhoea to ensure that are at least some deaths
    increase_risk_of_death(sim.modules['Diarrhoea'])
    make_treatment_perfect(sim.modules['Diarrhoea'])

    sim.make_initial_population(n=1000)
    sim.simulate(end_date=Date(2010, 12, 31))

    dem = sim.modules['Demography']
    mapper_from_tlo_causes, mapper_from_gbd_causes = cause_mappers(dem.causes_of_death)

    assert set(mapper_from_tlo_causes.keys()) == set(dem.causes_of_death)
    assert set(mapper_from_gbd_causes.keys()) == set().union(*[c.gbd_causes for c in dem.causes_of_death.values()])
    assert set(mapper_from_gbd_causes.values()) == set(mapper_from_tlo_causes.values())

    # check that these mappers come out in the log correctly
    output = parse_log_file(sim.log_filepath)
    demoglog = output['tlo.methods.demography']
    assert mapper_from_tlo_causes == \
           pd.Series(demoglog['mapper_from_tlo_cause_to_common_label'].drop(columns={'date'}).loc[0]).to_dict()
    assert mapper_from_gbd_causes == \
           pd.Series(demoglog['mapper_from_gbd_cause_to_common_label'].drop(columns={'date'}).loc[0]).to_dict()

    # Check that the mortality risks used for deaths from other causes have been reduced from the 'all-cause' rates
    all_cause = dem.mortality.assign(prob=lambda x: 1.0 - np.exp(-x.death_rate * DAYS_IN_MONTH / DAYS_IN_YEAR))
    for (year, sex), g in all_cause.groupby(['fallbackyear', 'sex']):
        g = g[g.prob > 0]
        assert (dem.mort_risk[(year, sex)][g.age_years.values] < g.prob.values).all()

    # check that can recover from the log the proportion of deaths represented by the OtherDeaths
    logged_prop_of_death_by_odp = demoglog['other_deaths'][['Sex', 'Age_Grp', '0']].to_dict()
    dict_of_ser = {k: pd.DataFrame(v)[0] for k, v in logged_prop_of_death_by_odp.items()}
    log_odp = pd.concat(dict_of_ser, axis=1).set_index(['Sex', 'Age_Grp'])['0']
    assert (log_odp < 1.0).all()

    # Run the analysis file:
    results = compare_number_of_deaths(logfile=sim.log_filepath, resourcefilepath=resources)
    # Check the number of deaths in model represented is right (allowing for the scaling factor)
    assert (results['model'].sum() * 5.0) == approx(len(output['tlo.methods.demography']['death']) * dem.scaling_factor)


def test_calc_of_scaling_factor(tmpdir, seed):
    """Test that the scaling factor is computed and put out to the log"""
    popsize = 10_000
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config={
        'filename': 'temp',
        'directory': tmpdir,
        'custom_levels': {
            "*": logging.INFO,
        },
        'suppress_stdout': True,
    })
    sim.register(
        demography.Demography(),
    )
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=sim.start_date)

    # Check that the scaling factor is calculated in the log correctly:
    output = parse_log_file(sim.log_filepath)
    sf = output['tlo.methods.demography']['scaling_factor'].at[0, 'scaling_factor']
    assert sf == approx(14.5e6 / popsize, rel=0.10)

    # Check that the scaling factor is also logged in `tlo.methods.population`
    assert output['tlo.methods.demography']['scaling_factor'].at[0, 'scaling_factor'] == \
           output['tlo.methods.population']['scaling_factor'].at[0, 'scaling_factor']


def person_years(sim, dob, dod=np.nan, alive=True, mask=None):
    """ Set the dates of birth and death (days since the start, for everyone) and who is alive, then the person-years
    lived in the last year by sex and age (TLO's `calc_py_lived_in_last_year()`) """
    n = sim.people.uid.len_used
    dem = sim.demography
    dem.date_of_birth.raw[:n] = dob
    dem.date_of_death.raw[:n] = dod
    sim.people.alive.raw[:n] = alive
    return dem.person_years_last_year(mask=mask)


def test_py_calc(simulation):
    # make population of one person, and move on a day
    simulation.make_initial_population(n=1)
    simulation.initialise(end_date=Date(2011, 1, 1))
    simulation.run_simulation_to(to_date=Date(2010, 1, 3))
    simulation.demography.sex.raw[0] = simulation.demography.sex.code('M')
    now = simulation.ti
    one_year = DAYS_IN_YEAR
    one_month = DAYS_IN_MONTH
    # The port measures the last year as a calendar year (TLO's default `delta`), 365 days here, not 365.25, so the
    # person-years differ from those for a year of 365.25 days by up to 0.25 / 365.25
    close = dict(atol=1e-3)
    py = lambda **kw: person_years(simulation, **kw)

    # calc py: person is born and died before sim.date
    assert (0 == py(dob=now - one_year * 10, dod=now - one_year * 9, alive=False)['M']).all()

    # calc py of person who is not yet born:
    assert (0 == py(dob=np.nan, dod=np.nan, alive=False)['M']).all()

    # calc person who is alive and aged 20, with birthdays on today's date and lives throughout the period
    np.testing.assert_allclose(py(dob=now - one_year * 20)['M'][19], 1.0, **close)

    # calc person who is alive and aged 20, with birthdays on today's date, and dies 3 months ago
    df_py = py(dob=now - one_year * 20, dod=now - one_year * 0.25, alive=False)
    np.testing.assert_allclose(0.75, df_py['M'][19], **close)
    assert df_py['M'][20] == 0.0

    # calc person who is alive and aged 19, has birthday mid-way through the last year, and lives throughout
    df_py = py(dob=now - one_year * 20 - one_month * 6)
    np.testing.assert_allclose(0.5, df_py['M'][19], **close)
    np.testing.assert_allclose(0.5, df_py['M'][20], **close)

    # calc person who is alive and aged 19, has birthday mid-way through the last year, and died 3 months ago
    df_py = py(dob=now - one_year * 20 - one_month * 6, dod=now - one_month * 3, alive=False)
    np.testing.assert_allclose(0.75, df_py['M'].sum(), **close)
    np.testing.assert_allclose(0.5, df_py['M'][19], **close)
    np.testing.assert_allclose(0.25, df_py['M'][20], **close)

    # 0/1 year-old with first birthday during the last year
    df_py = py(dob=now - one_month * 15)
    np.testing.assert_allclose(0.75, df_py['M'][0], **close)
    np.testing.assert_allclose(0.25, df_py['M'][1], **close)

    # 0 year born in the last year
    df_py = py(dob=now - one_month * 9)
    np.testing.assert_allclose(0.75, df_py['M'][0], **close)
    np.testing.assert_allclose(0, df_py['M'][1:], **close)

    # 99 years-old turning 100 in the last year
    df_py = py(dob=now - one_year * 100 - one_month * 6)
    np.testing.assert_allclose(0.5, df_py['M'][99], **close)
    np.testing.assert_allclose(1, df_py['M'].sum(), **close)


def test_py_calc_w_mask(simulation):
    """test that the person-years lived can be calculated for only those without a given condition """

    # make population of two people, and move on a day
    simulation.make_initial_population(n=2)
    simulation.initialise(end_date=Date(2011, 1, 1))
    simulation.run_simulation_to(to_date=Date(2010, 1, 3))
    simulation.demography.sex.raw[:2] = simulation.demography.sex.code('M')
    now = simulation.ti
    one_year = DAYS_IN_YEAR

    # two people who are alive and aged 20, with birthdays on today's date and live throughout the period,
    # neither has hypertension
    nc_hypertension = np.array([False, False])
    df_py = person_years(simulation, dob=now - one_year * 20, mask=~nc_hypertension)
    np.testing.assert_allclose(2.0, df_py['M'][19], atol=2e-3)

    # one has hypertension
    nc_hypertension[0] = True
    df_py = person_years(simulation, dob=now - one_year * 20, mask=~nc_hypertension)
    np.testing.assert_allclose(1.0, df_py['M'][19], atol=1e-3)


def test_max_age_initial(seed):
    """Check that the parameter in the `Demography` module, `max_age_initial`, works as expected
     * `max_age_initial=X`: only persons up to and including age_years (age in whole years) up to X are included in the
      initial population.
    """

    def max_age_in_sim_with_max_age_initial_argument(_max_age_initial):
        """Return the greatest value of `age_years` in a population that is created."""
        sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
        sim.register(
            demography.Demography()
        )
        sim.modules['Demography'].parameters['max_age_initial'] = _max_age_initial
        sim.make_initial_population(n=50_000)
        sim.initialise(end_date=start_date + pd.DateOffset(days=1))
        return sim.population.props.age_years.max()

    # `max_age_initial=5` (using integer)
    assert max_age_in_sim_with_max_age_initial_argument(5) <= 5

    # `max_age_initial=5.5` (using float)
    assert max_age_in_sim_with_max_age_initial_argument(5.5) <= int(5.5)


def test_max_age_initial_invalid(seed):
    """ `max_age_initial=0` or `>MAX_AGE`: results in an error being thrown. """
    from tlo.methods.demography import MAX_AGE

    for value in [0, MAX_AGE + 1]:
        sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
        sim.register(demography.Demography())
        sim.modules['Demography'].parameters['max_age_initial'] = value
        sim.make_initial_population(n=1000)
        with pytest.raises(ValueError):
            sim.initialise(end_date=start_date + pd.DateOffset(days=1))


def test_ageing_of_old_people_up_to_max_age(simulation):
    """Check persons can age naturally up to MAX_AGE and are then assumed to die with cause 'Other'."""

    # Make the intrinsic risk of death zero (to enable ageing up to MAX_AGE)
    simulation.modules['Demography'].mortality['death_rate'] = 0.0

    # Populate the model with persons aged 90 years
    simulation.make_initial_population(n=1000)
    simulation.initialise(end_date=simulation.start_date + pd.DateOffset(years=40))
    dem = simulation.demography
    ever_alive = simulation.people.alive.uids
    dem.date_of_birth[ever_alive] = -(simulation.start_date - (simulation.start_date - pd.DateOffset(years=90))).days
    dem.update_ages(ever_alive, today=0)

    # Simulate the model for 40 years (such that the persons would be 130 years old, greater than MAX_AGE)
    simulation.run_simulation_to(to_date=simulation.end_date)

    # All persons should have died, with a cause of 'Other'
    df = simulation.population.props
    assert not df.loc[ever_alive].is_alive.any()
    assert (df.loc[ever_alive, 'cause_of_death'] == 'Other').all()


def test_equal_allocation_by_district(seed):
    """
    Check when key-word argument `equal_allocation_by_district=True` that each district has an identical population size
    """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(
            equal_allocation_by_district=True,
        )
    )
    population_per_district = 1_000
    number_of_districts = len(sim.modules['Demography'].districts)
    popsize = number_of_districts * population_per_district
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=sim.start_date + pd.DateOffset(days=1))  # Make the population, without running a day (see test_simulate_zero_days)

    # check population size
    df = sim.population.props
    assert sum(df.is_alive) == popsize

    # check total within each district is (close to being) identical and matches the target population of each district
    pop_size_by_district = df.loc[df.is_alive].groupby('district_of_residence', observed=True).size()
    assert len(pop_size_by_district) == number_of_districts
    assert np.allclose(pop_size_by_district.values, population_per_district, rtol=0.15)


def test_simulate_zero_days():
    """ Simulating to the start date runs no events, so no one dies """
    sim = Simulation(start_date=start_date, seed=83563095832589325021, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(equal_allocation_by_district=True))
    sim.make_initial_population(n=32_000)
    sim.simulate(end_date=sim.start_date)
    assert len(sim.people.alive.uids) == 32_000
