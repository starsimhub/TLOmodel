import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Simulation, logging
from tlo.core import AGE_RANGES, DAYS_IN_YEAR
from tlo.methods import demography, simplified_births
from tlo.methods.fullmodel import fullmodel


def get_sim(seed, popsize=1000, **kwargs):
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=dict(suppress_stdout=True, custom_levels={'*': logging.WARNING}))

    # Register the appropriate modules
    sim.register(
        demography.Demography(),
        simplified_births.SimplifiedBirths(**kwargs)
    )

    # Make the population
    sim.make_initial_population(n=popsize)
    return sim


def set_prob_of_pregnancy_to_one(sim):
    """Set the probability of pregnancy to one (for all ages 15-49 and for all years)"""
    sb = sim.simplifiedbirths
    fertile = [AGE_RANGES.index(f'{a}-{a+4}') for a in range(15, 50, 5)]
    for year, probs in sb.asfr.items():
        probs[:] = 0.0
        probs[fertile] = 1.0
    return sim


def set_age(sim, uids, years):
    """Set the exact age of people, and the properties that follow from it"""
    uids = ss.uids(uids)
    dem = sim.demography
    dem.date_of_birth[uids] = sim.ti - years * DAYS_IN_YEAR
    dem.update_ages(uids)


def set_sex(sim, uids, sex):
    uids = ss.uids(uids)
    sim.demography.sex[uids] = sex
    sim.people.female[uids] = sex == 'F'


def check_property_integrity(sim):
    """check that the properties are as expected"""

    # define dataframe
    df = sim.population.props
    alive = df.loc[df.is_alive]

    # For persons not currently pregnant:
    #   - check that no date of delivery is assigned to individuals or that the date is in the past
    np_si_date_of_last_delivery = alive.loc[~alive.is_pregnant, 'si_date_of_last_delivery']
    assert (pd.isnull(np_si_date_of_last_delivery) | (np_si_date_of_last_delivery <= sim.date)).all()

    #   - check that a date of last pregnancy is not assigned to individuals or that the date is prior to last delivery
    np_date_of_last_pregnancy = alive.loc[~alive.is_pregnant, 'date_of_last_pregnancy']
    assert (pd.isnull(np_date_of_last_pregnancy) | (np_date_of_last_pregnancy < np_si_date_of_last_delivery)).all()

    # For persons who are currently pregnant:
    #    - check that all pregnant women have been assigned a date of last pregnancy and that date is in the past
    p_date_of_last_pregnancy = alive.loc[alive.is_pregnant, 'date_of_last_pregnancy']
    assert not pd.isnull(p_date_of_last_pregnancy).any()
    assert (p_date_of_last_pregnancy <= sim.date).all()

    #   - check that all pregnant women have been assigned a date of delivery and that the date is in the future
    p_si_date_of_last_delivery = alive.loc[alive.is_pregnant, 'si_date_of_last_delivery']
    assert not pd.isnull(p_si_date_of_last_delivery).any()
    assert (p_si_date_of_last_delivery > sim.date).all()

    # Check that all women identified as a mother by a newborn have been pregnant and delivered and were alive and >15yo
    # at the time of delivery/birth of that child.
    mothers = df.loc[~df.date_of_birth.isna() & (df.mother_id >= 0)].mother_id.unique()

    if len(mothers) > 0:
        assert not df.loc[
            mothers, ['date_of_last_pregnancy', 'si_date_of_last_delivery']
        ].isna().any().any()

        newborns = df.loc[~df.date_of_birth.isna() & (df.mother_id >= 0), ['date_of_birth', 'mother_id']]
        newborns = newborns.merge(
            df[['date_of_birth', 'date_of_death']],
            left_on='mother_id',
            right_index=True,
            suffixes=("_nb", "_mother")
        )
        assert (
            ~(newborns['date_of_birth_nb'] < (newborns['date_of_birth_mother'] + pd.DateOffset(years=15))) &
            ~(newborns['date_of_birth_nb'] > newborns['date_of_death'])
        ).all()

    # Check that breastfeeding properties are correct
    #  - those aged 6-23mo are either not breastfed or breastfed non-exclusively (limit is >0.6y here to allow for
    #   interval between 6 months being reached and the occurrence of the poll event).
    assert (df.loc[
                df.is_alive &
                (df.age_exact_years > 0.6) &
                (df.age_exact_years < 2.0),
                'nb_breastfeeding_status'].isin(['none', 'non_exclusive'])).all()

    #  - those aged >=24mo are either not breastfed (limit is >2.1y here to allow for interval between 24 months being
    #   reached and the occurrence of the poll event).
    assert (df.loc[
                df.is_alive &
                (df.age_exact_years > 2.1),
                'nb_breastfeeding_status'] == 'none').all()


def test_pregnancy_and_birth_for_one_woman(seed):
    """Test to check that properties and sequence of events work as expected, when considering a single woman."""

    sim = get_sim(seed=seed, popsize=1)
    sim.initialise(end_date=Date(2011, 1, 1))
    check_property_integrity(sim)

    # confirm that the person is alive and eligible to become pregnant
    set_sex(sim, [0], 'F')
    set_age(sim, [0], 17.0)
    df = sim.population.props
    assert df.loc[0, 'is_alive']
    assert not df.loc[0, 'is_pregnant']
    assert pd.isnull(df.loc[0, 'date_of_last_pregnancy'])
    assert pd.isnull(df.loc[0, 'si_date_of_last_delivery'])

    # Set the probability of becoming pregnancy to 1
    sim = set_prob_of_pregnancy_to_one(sim)

    # Run the first day (the poll runs on the first day)
    sim.run_simulation_to(to_date=Date(2010, 1, 2))

    # Check that woman is now pregnant, has a date of pregnancy of the poll, and a delivery date in the future
    df = sim.population.props
    assert df.loc[0, 'is_pregnant']
    assert Date(2010, 1, 1) == df.loc[0, 'date_of_last_pregnancy']
    assert (Date(2010, 1, 1) + pd.DateOffset(months=9)) == df.loc[0, 'si_date_of_last_delivery']

    # Run to the day after the date of delivery
    sim.run_simulation_to(to_date=df.loc[0, 'si_date_of_last_delivery'] + pd.DateOffset(days=1))

    # Check that woman's properties are updated accordingly
    df = sim.population.props
    assert not df.loc[0, 'is_pregnant']

    # Check that a baby is born and has an appropriate value for 'nb_breastfeeding_status'
    assert (2 == len(df.loc[~pd.isnull(df.date_of_birth)]))
    assert (df.loc[1, 'mother_id'] == 0) & (df.loc[1, 'date_of_birth'] == Date(2010, 10, 1))
    assert df.loc[1, 'nb_breastfeeding_status'] in ('none', 'non_exclusive', 'exclusive')

    check_property_integrity(sim)


def test_no_pregnancy_among_in_ineligible_populations(seed):
    """If no one in the population is eligible, the SimplifiedBirthsPoll should not result in any pregnancies:"""

    sim = get_sim(seed=seed, popsize=400)
    sim.initialise(end_date=Date(2011, 1, 1))

    # Set the probability of becoming pregnancy to 1
    sim = set_prob_of_pregnancy_to_one(sim)

    # make everyone ineligible
    set_sex(sim, range(0, 400), 'F')
    set_age(sim, range(0, 400), 30.0)
    set_sex(sim, range(0, 100), 'M')
    sim.people.alive[ss.uids(np.arange(100, 200))] = False
    set_age(sim, range(200, 300), 14.5)
    set_age(sim, range(300, 400), 50.5)

    # make no one pregnant before the SimplifiedBirthsPoll is run:
    sim.simplifiedbirths.is_pregnant[ss.uids(np.arange(400))] = False

    # Run the poll
    sim.simplifiedbirths.poll()

    # Check that no one became pregnant
    assert not sim.population.props.is_pregnant.any()


def test_no_births_if_no_one_is_pregnant(seed):
    """If no one is pregnant, the SimplifiedBirthsPoll should not result in any births:"""
    sim = get_sim(seed=seed, popsize=2000)
    sim.initialise(end_date=Date(2011, 1, 1))
    sb = sim.simplifiedbirths

    # No one is pregnant (and no one becomes pregnant)
    sb.is_pregnant[sim.people.alive.uids] = False
    for probs in sb.asfr.values():
        probs[:] = 0.0

    # Run the poll - and check that there are no births:
    sb.poll()

    df = sim.population.props
    assert 0 == len(df.loc[df.date_of_birth.notna() & (df.mother_id >= 0)])


def test_standard_run_using_simplified_birth_module(seed):
    """Run the model using the SimplifiedBirthsPoll and check that properties are maintained correctly and that some
    number of births result."""

    # Get simulation object
    sim = get_sim(seed=seed, popsize=2000)

    # Force all new borns to be given a breastfeeding status of 'exclusive'
    sim.modules['SimplifiedBirths'].parameters['prob_breastfeeding_type'] = [0, 0, 1]

    # Run the sim, checking the properties every month
    end_date = Date(2012, 1, 1)
    sim.initialise(end_date=end_date)
    for date in pd.date_range(Date(2010, 2, 1), end_date - pd.DateOffset(months=1), freq='MS'):
        sim.run_simulation_to(to_date=date)
        check_property_integrity(sim)
    sim.run_simulation_to(to_date=end_date)

    # check that there are births happening
    df = sim.population.props
    born_in_sim = df.loc[~pd.isnull(df.date_of_birth) & (df.mother_id >= 0)]
    assert len(born_in_sim) > 0

    # check that all newborns have their breastfeeding status set to exclusive if aged under six months
    assert (df.loc[
                df.index.isin(born_in_sim.index) &
                (df.age_exact_years < 0.5),
                'nb_breastfeeding_status'] == 'exclusive'
            ).all()


def test_other_modules_running_with_simplified_births_module(seed):
    """Run a "full simulation" using the simplified_births module and other disease modules"""
    sim = Simulation(
        start_date=Date(2010, 1, 1),
        seed=seed,
        log_config={
            'custom_levels': {
                '*': logging.WARNING,
            },
            'suppress_stdout': True,
        }
    )
    sim.register(
        *fullmodel(use_simplified_births=True,
            module_kwargs={"HealthSystem": {"disable": True}},
        )
    )
    sim.make_initial_population(n=1_000)
    sim.simulate(end_date=Date(2011, 12, 31))
    check_property_integrity(sim)


def test_using_option_force_one_birth_for_one_death(seed):
    """Test that when we have the option `force_one_birth_for_one_death` we see the behaviour expected."""

    sim = get_sim(seed=seed, popsize=1000, force_one_birth_for_one_death=True)

    # Make births happen same month as pregnancy, so that at the end of each month, pregnancies == births
    sim.modules['SimplifiedBirths'].parameters['months_between_pregnancy_and_delivery'] = 0

    # Check that in a simulation, the number of births that occurs does match the number of deaths
    sim.simulate(end_date=Date(2015, 1, 1))
    df = sim.population.props
    num_births = len(df.loc[df.date_of_birth.notnull() & (df.mother_id >= 0)])
    # (Deaths after the last poll, on 2014-12-01, are matched by births at the next poll, after the end)
    num_deaths = len(df.loc[df.date_of_death.notnull() & (df.date_of_death < Date(2014, 12, 1))])

    assert num_births == num_deaths
