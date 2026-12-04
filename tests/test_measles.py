import numpy as np
import pytest
import starsim as ss

from tlo import Date, Simulation
from tlo.methods import (
    demography,
    enhanced_lifestyle,
    epi,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    measles,
    simplified_births,
    symptommanager,
)

start_date = Date(2010, 1, 1)


@pytest.fixture
def sim(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(
        demography.Demography(),
        simplified_births.SimplifiedBirths(),
        enhanced_lifestyle.Lifestyle(),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        healthburden.HealthBurden(),
        healthsystem.HealthSystem(
            disable=True,  # disables the health system constraints so all HSI events run
        ),
        epi.Epi(),
        measles.Measles(),
    )

    return sim


def test_single_person(sim):
    """
    run sim for one person
    assign infection
    check symptoms scheduled
    check death or recovery scheduled
    """
    sim.make_initial_population(n=1)
    sim.initialise(end_date=Date(2010, 3, 1))
    m = sim.measles
    # change all symptom probabilities to 1
    m.symptom_probs = np.ones_like(m.symptom_probs)
    person = ss.uids([0])

    # measles onset (TLO's MeaslesOnsetEvent)
    m.ti_onset[person] = sim.ti
    m.onsets()
    assert m.me_has_measles[person].all()
    assert not np.isnan(m.me_date_measles[person]).any()

    # check measles death or symptom resolution is scheduled
    assert (~np.isnan(m.ti_death[person]) | ~np.isnan(m.ti_resolve[person])).all()

    # check symptoms are scheduled (to start after the incubation period)
    sm = sim.symptommanager
    assert sm.has(person, 'rash').all() or any(sign == '+' and 0 in uids and 'rash' in symptoms and day > sim.ti
                                               for day, sign, uids, symptoms, *_ in sm.pending)


@pytest.mark.slow
def test_measles_cases_and_hsi_occurring(sim):
    """ Run the measles module
    check infections occurring
    check death or recovery scheduled for those infected
    check symptoms assigned
    check treatments occurring
    """

    end_date = Date(2011, 12, 31)
    popsize = 1000

    # set high transmission probability
    sim.modules['Measles'].parameters['beta_baseline'] = 1.0

    # Make the population
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=end_date)

    # set high death rate and change all symptom probabilities to 1
    m = sim.measles
    m.cfr = np.ones_like(m.cfr)
    m.symptom_probs = np.ones_like(m.symptom_probs)

    sim.run_simulation_to(to_date=end_date)

    df = sim.population.props

    # check people getting measles
    assert df['me_has_measles'].values.sum() > 0  # current cases of measles

    # everyone currently infected has a death or recovery scheduled, on or after their onset
    inf = df.index[df.is_alive & df.me_has_measles].values
    uids = ss.uids(inf)
    scheduled = np.fmin(m.ti_death[uids], m.ti_resolve[uids])
    assert not np.isnan(scheduled).any()
    assert (scheduled >= m.me_date_measles[uids]).all()

    # check symptoms assigned
    # there is an incubation period, so infected people may not have rash immediately
    # if on treatment for measles, must have rash for diagnosis
    has_rash = sim.modules['SymptomManager'].who_has('rash')
    current_measles_tx = df.index[df.is_alive & df.me_has_measles & df.me_on_treatment]
    if len(current_measles_tx):
        assert set(current_measles_tx) <= set(has_rash)

    # check if any measles deaths occurred
    assert df.cause_of_death.loc[~df.is_alive].astype(str).str.startswith('Measles').any()


@pytest.mark.slow
def test_measles_zero_death_rate(sim):

    end_date = Date(2010, 12, 31)
    popsize = 10_000

    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=end_date)

    # set zero death rate
    sim.measles.cfr = np.zeros_like(sim.measles.cfr)

    sim.run_simulation_to(to_date=end_date)
    df = sim.population.props

    # no symptoms should equal no treatment (unless other rash has prompted incorrect tx: unlikely)
    assert not (df.loc[df.is_alive, 'me_on_treatment']).all()

    # check that there have been no deaths caused by measles
    assert not df.cause_of_death.loc[~df.is_alive].astype(str).str.startswith('Measles').any()
