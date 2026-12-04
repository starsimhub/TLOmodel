import numpy as np
import pandas as pd
import pytest
import starsim as ss
from pytest import approx
from scipy.stats import norm

from tlo import Date, Simulation
from tlo.methods import demography, enhanced_lifestyle, healthsystem, simplified_births, stunting
from tlo.methods.stunting import HSI_Stunting_ComplementaryFeeding

HAZ = stunting.HAZ  # The categories, in the order of their codes


def get_sim(seed):
    """Return simulation objection with Stunting and other necessary modules registered."""

    start_date = Date(2010, 1, 1)

    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(cons_availability='all'),
                 simplified_births.SimplifiedBirths(),
                 stunting.Stunting(),
                 stunting.StuntingPropertiesOfOtherModules(),
                 )
    return sim


def initialise(sim, end_date=None):
    """ Make the population and the sim, ready to run (TLO's `sim.simulate(end_date=sim.start_date)`) """
    sim.initialise(end_date=end_date or sim.start_date + pd.DateOffset(years=1))
    return sim.stunting


def haz(sim, uids):
    """ Each person's HAZ category, as a label """
    return np.array(sim.stunting.un_HAZ_category.labels(uids))


def queued(sim, hsi_class, person):
    """ The days on which an HSI of this type is due for this person, from the health system's queue """
    q = sim.healthsystem.queue
    q.flush()
    codes = [i for i, (h, _) in enumerate(q.hsis) if isinstance(h, hsi_class)]
    return q.topen[np.isin(q.hsi, codes) & (q.uids == person)]


def random_stunting(sim, uids):
    """ Make each person stunted or severely stunted, at random; returns their categories """
    orig = np.random.default_rng(0).choice(['HAZ<-3', '-3<=HAZ<-2'], len(uids), p=[0.5, 0.5])
    sim.stunting.un_HAZ_category[uids] = np.where(orig == 'HAZ<-3', HAZ.index('HAZ<-3'), HAZ.index('-3<=HAZ<-2'))
    assert np.isin(haz(sim, uids), ['HAZ<-3', '-3<=HAZ<-2']).all()
    return orig


def test_models(seed):
    """Check that all the models defined work"""
    popsize = 1000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)
    st = initialise(sim)
    alive = sim.people.alive.uids

    assert np.isfinite(st.prob_becomes_stunted(alive)).all()
    assert np.isfinite(st.prob_progression(alive)).all()


@pytest.mark.slow
def test_basic_run(seed):
    """Short run of the module using default parameters"""
    dur = pd.DateOffset(years=5)
    popsize = 1000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=sim.start_date + dur)


@pytest.mark.slow
def test_initial_prevalence_of_stunting(seed):
    """Check that initial prevalence of stunting is as expected"""
    sim = get_sim(seed)
    sim.make_initial_population(n=50_000)
    st = initialise(sim)

    # Make all the population under five years old and re-run the initialisation of `Stunting`
    alive = sim.people.alive.uids
    sim.demography.date_of_birth[alive] = -np.random.default_rng(0).integers(1, 5 * 365, len(alive))
    sim.demography.update_ages()
    st.un_HAZ_category[alive] = 'HAZ>=-2'
    st.init_post()

    df = sim.population.props

    def get_agegrp(_exact):
        if _exact < 0.5:
            return '0_5mo'
        elif _exact < 1.0:
            return '6_11mo'
        elif _exact < 2.0:
            return '12_23mo'
        elif _exact < 3.0:
            return '24_35mo'
        elif _exact < 4.0:
            return '36_47mo'
        elif _exact < 5.0:
            return '48_59mo'
        else:
            return np.nan

    df['agegp'] = df.age_exact_years.apply(get_agegrp)
    df['any_stunted'] = (df['un_HAZ_category'] != 'HAZ>=-2')
    df['severely_stunted'] = (df['un_HAZ_category'] == 'HAZ<-3')

    prevalence_of_stunting_by_age = df.groupby(by=['agegp'])['any_stunted'].mean()
    prevalence_of_severe_stunting_given_any_stunting_by_age = df.loc[df['any_stunted']].groupby(by=['agegp'])[
        'severely_stunted'].mean()

    # Compare with targets
    for agegp in ['0_5mo', '6_11mo', '12_23mo', '24_35mo', '36_47mo', '48_59mo']:
        mean, stdev = sim.modules['Stunting'].parameters[f'prev_HAZ_distribution_age_{agegp}']
        haz_distribution = norm(loc=mean, scale=stdev)

        assert haz_distribution.cdf(-2.0) == approx(prevalence_of_stunting_by_age[agegp], abs=0.02)
        assert (haz_distribution.cdf(-3.0) / haz_distribution.cdf(-2.0)) == approx(
            prevalence_of_severe_stunting_given_any_stunting_by_age[agegp], abs=0.05)


def test_polling_event_onset(seed):
    """Test that polling event causes onset of stunting correctly"""
    popsize = 1000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)

    # Make the risk of becoming stunted very high
    params = sim.modules['Stunting'].parameters
    params['base_inc_rate_stunting_by_agegp'] = [1.0] * len(params['base_inc_rate_stunting_by_agegp'])

    # Initialise Simulation
    st = initialise(sim)

    # Make all the population not stunted and low wealth quantile (so at high risk)
    alive = sim.people.alive.uids
    st.un_HAZ_category[alive] = 'HAZ>=-2'
    sim.lifestyle.li_wealth[alive] = 1

    # Run the poll
    st.poll()

    # Check that everyone under age of 5 becomes stunted and no-one over 5 is stunted
    df = sim.population.props
    assert (df.loc[df.is_alive & (df.age_years < 5), 'un_HAZ_category'] == '-3<=HAZ<-2').all()
    assert (df.loc[df.is_alive & (df.age_years >= 5), 'un_HAZ_category'] == 'HAZ>=-2').all()


def test_polling_event_recovery(seed):
    """Test that the polling event causes recovery correctly"""
    popsize = 1000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)

    # Make the risk of recovering very high
    params = sim.modules['Stunting'].parameters
    params['mean_years_to_1stdev_natural_improvement_in_stunting'] = 1e-3

    # Initialise Simulation
    st = initialise(sim)

    # Make all the population under 5 stunted / severely stunted
    alive = sim.people.alive.uids
    young = alive[sim.demography.age_years[alive] < 5]
    old = alive[sim.demography.age_years[alive] >= 5]
    orig = random_stunting(sim, young)

    # Run the poll
    st.poll()

    # Check that everyone under 5 has moved "up" one level (and that those over 5 are still not stunted)
    assert (haz(sim, young[orig == '-3<=HAZ<-2']) == 'HAZ>=-2').all()
    assert (haz(sim, young[orig == 'HAZ<-3']) == '-3<=HAZ<-2').all()
    assert (haz(sim, old) == 'HAZ>=-2').all()


def test_polling_event_progression(seed):
    """Test that the polling event causes progression correctly"""
    popsize = 1000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)

    # Make the risk of progression be very high and no recovery
    params = sim.modules['Stunting'].parameters
    params['r_progression_severe_stunting_by_agegp'] = [1.0] * len(params['r_progression_severe_stunting_by_agegp'])
    params['mean_years_to_1stdev_natural_improvement_in_stunting'] = float('inf')

    # Initialise Simulation
    st = initialise(sim)

    # Make all the population under 5 stunted / severely stunted
    alive = sim.people.alive.uids
    young = alive[sim.demography.age_years[alive] < 5]
    old = alive[sim.demography.age_years[alive] >= 5]
    orig = random_stunting(sim, young)

    # Run the poll
    st.poll()

    # Check that those eligible have moved "down" one level (and those over 5 are still not stunted)
    assert (haz(sim, young[orig == '-3<=HAZ<-2']) == 'HAZ<-3').all()
    assert (haz(sim, young[orig == 'HAZ<-3']) == 'HAZ<-3').all()
    assert (haz(sim, old) == 'HAZ>=-2').all()


def test_routine_assessment_for_chronic_undernutrition_if_stunted_and_correctly_diagnosed(seed):
    """Check that a call to `do_at_generic_first_appt` can lead to immediate recovery for a
    stunted child (via an HSI), if there is checking and correct diagnosis."""
    popsize = 100
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)
    st = initialise(sim)

    # Make one person have non-severe stunting
    person_id = 0
    person = ss.uids([person_id])
    sim.demography.age_years[person] = 2
    st.un_HAZ_category[person] = "-3<=HAZ<-2"

    # Make the probability of stunting checking/diagnosis as 1.0
    sim.modules['Stunting'].parameters['prob_stunting_diagnosed_at_generic_appt'] = 1.0

    # Subject the person to `do_at_generic_first_appt`
    st.do_at_generic_first_appt(person, None)

    # Check that there is an HSI scheduled for this person, today
    days = queued(sim, HSI_Stunting_ComplementaryFeeding, person_id)
    assert 1 == len(days)
    assert sim.ti == days[0]

    # Make probability of treatment success is 1.0 (consumables are available through use of `ignore_cons_constraints`)
    sim.modules['Stunting'].parameters[
        'effectiveness_of_complementary_feeding_education_in_stunting_reduction'] = 1.0
    sim.modules['Stunting'].parameters[
        'effectiveness_of_food_supplementation_in_stunting_reduction'] = 1.0

    # Run the HSI event
    st.feeding.apply(person, np.zeros(1, dtype=int))

    # Check that the person is not longer stunted
    assert haz(sim, person)[0] == 'HAZ>=-2'
    # Check that there is a follow-up appointment scheduled
    days_after_first_appt = queued(sim, HSI_Stunting_ComplementaryFeeding, person_id)
    assert 2 == len(days_after_first_appt)
    assert st.days_from_now(months=6) == days_after_first_appt[1]

    # Run the Follow-up HSI event
    st.feeding.apply(person, np.zeros(1, dtype=int))

    # Check that after running the following appointments there are no further appointments scheduled
    assert list(days_after_first_appt) == list(queued(sim, HSI_Stunting_ComplementaryFeeding, person_id))


def test_routine_assessment_for_chronic_undernutrition_if_stunted_but_no_checking(seed):
    """Check that a call to `do_at_generic_first_appt` does not lead to an HSI for a stunted
    child, if there is no checking/diagnosis."""
    popsize = 100
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)
    st = initialise(sim)

    # Make one person have severe stunting
    person_id = 0
    person = ss.uids([person_id])
    sim.demography.age_years[person] = 2
    st.un_HAZ_category[person] = "HAZ<-3"

    # Make the probability of stunting checking/diagnosis as 0.0
    sim.modules['Stunting'].parameters['prob_stunting_diagnosed_at_generic_appt'] = 0.0

    # Subject the person to `do_at_generic_first_appt`
    st.do_at_generic_first_appt(person, None)

    # Check that there is no HSI scheduled for this person
    assert 0 == len(queued(sim, HSI_Stunting_ComplementaryFeeding, person_id))

    # Then make the probability of stunting checking/diagnosis 1.0
    # and check the HSI is scheduled for this person
    sim.modules['Stunting'].parameters["prob_stunting_diagnosed_at_generic_appt"] = 1.0
    st.do_at_generic_first_appt(person, None)
    assert 1 == len(queued(sim, HSI_Stunting_ComplementaryFeeding, person_id))


def test_routine_assessment_for_chronic_undernutrition_if_not_stunted(seed):
    """Check that a call to `do_at_generic_first_appt` does not lead to an HSI if there is no
    stunting."""
    popsize = 100
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)
    st = initialise(sim)

    # Make one person have no stunting
    person_id = 0
    person = ss.uids([person_id])
    sim.demography.age_years[person] = 2
    st.un_HAZ_category[person] = 'HAZ>=-2'

    # Subject the person to `do_at_generic_first_appt`
    st.do_at_generic_first_appt(person, None)

    # Check that there is no HSI scheduled for this person
    assert 0 == len(queued(sim, HSI_Stunting_ComplementaryFeeding, person_id))


def test_math_of_incidence_calcs(seed):
    """Check that incidence of new stunting happens at the rate that is intended"""
    popsize = 50_000
    sim = get_sim(seed)
    sim.make_initial_population(n=popsize)

    # Define the annual probability of becoming stunted
    annual_prob = 0.25

    # Let there no recovery and no progression
    params = sim.modules['Stunting'].parameters
    params['mean_years_to_1stdev_natural_improvement_in_stunting'] = 1e6
    params['r_progression_severe_stunting_by_agegp'] = [0.0] * len(params['r_progression_severe_stunting_by_agegp'])

    # Initialise Simulation, to run for a year
    st = initialise(sim, end_date=Date(2011, 1, 1))

    # The population will be entirely composed of children under five (aged 2) not stunted
    cohort = sim.people.alive.uids
    sim.demography.date_of_birth[cohort] = -2 * 365.25
    sim.demography.update_ages()
    st.un_HAZ_category[cohort] = 'HAZ>=-2'

    # Over-write model for annual prob of onset (a fixed value and no risk factors):
    st.prob_becomes_stunted = lambda uids: np.where(sim.people.age[uids] < 5, annual_prob, 0.0)

    # Create a comparison simple calculation:
    monthly_risk = 1.0 - np.exp(np.log(1.0 - annual_prob) * (1.0 / 12.0))  # 0.023688424222606752
    x0 = 1.0  # Initial proportion of people not stunted in simple calculation
    x = x0

    # Run the model for a year, with its polling event once a month
    sim.run_simulation_to(to_date=Date(2011, 1, 1))
    for _ in range(12):
        # Do incidence of stunting through the 'simple calculation'
        x = x * (1 - monthly_risk)

    # Compute proportion of person stunted in the model (among the starting cohort) and in the simple calculation
    alive = cohort[sim.people.alive[cohort]]
    prop_model = (haz(sim, alive) == '-3<=HAZ<-2').mean()
    prop_simple = 1.0 - x

    # Check that the proportions of persons stunted after one year matches the target of `annual_prob`
    assert annual_prob == \
           approx(prop_simple) == \
           approx(1.0 - (1.0 - monthly_risk) ** 12) == \
           approx(prop_model, abs=0.008)
