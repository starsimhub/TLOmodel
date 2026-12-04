"""This file has been created to allow a check
that the model is working as originally intended."""

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Simulation
from tlo.methods import (
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    schisto,
    simplified_births,
    symptommanager,
)

start_date = Date(2010, 1, 1)


def get_simulation(seed, start_date, mda_execute=True):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 healthburden.HealthBurden(),
                 healthsystem.HealthSystem(cons_availability='all'),
                 simplified_births.SimplifiedBirths(),
                 schisto.Schisto(),
                 )
    # Override the mda_execute parameter
    sim.modules['Schisto'].parameters['mda_execute'] = mda_execute
    return sim


def queued(sim, hsi_class, person):
    """ The days on which an HSI of this type is due for this person, from the health system's queue """
    q = sim.healthsystem.queue
    q.flush()
    codes = [i for i, (h, _) in enumerate(q.hsis) if isinstance(h, hsi_class)]
    return q.topen[np.isin(q.hsi, codes) & (q.uids == person)]


@pytest.mark.slow
def test_run_without_mda(seed):
    """Run the Schisto module with default parameters for one year on a population of 10_000, with no MDA"""

    end_date = start_date + pd.DateOffset(years=1)
    popsize = 10_000

    sim = get_simulation(seed=seed, start_date=start_date, mda_execute=False)
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    df = sim.population.props
    assert (df.loc[df.is_alive, 'ss_MDA_treatment_counter'] == 0).all()
    assert (df.loc[df.is_alive, 'ss_sm_infection_status'] != 'Non-infected').any()


@pytest.mark.slow
def test_run_with_mda(seed):
    """Run the Schisto module with default parameters for 20 years on a population of 5_000, with MDA"""

    end_date = start_date + pd.DateOffset(years=20)
    popsize = 5_000

    sim = get_simulation(seed=seed, start_date=start_date, mda_execute=True)
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    assert sim.people.alive.uids.any()


def test_diagnosis_and_treatment(seed):
    """ infect person with high worm burden (mansoni) and test whether
    diagnosed correctly, referred for treatment, and treatment effectively reduces
    worm burden in individual """

    sim = get_simulation(seed=seed, start_date=start_date, mda_execute=True)
    sim.make_initial_population(n=1)
    sim.initialise(end_date=start_date + pd.DateOffset(months=2))
    m = sim.schisto
    person = ss.uids([0])

    # give person high juvenile S. mansoni worm burden
    infecting_worms = 500
    m.ss_sm_juvenile_worm_burden[person] = infecting_worms
    m.ss_sm_juvenile_worm_infection_date[person] = sim.ti

    m.ss_sm_infection_status[person] = 'Non-infected'  # this is their initial status
    m.ss_sm_aggregate_worm_burden[person] = 0
    m.ss_sm_susceptibility[person] = 1
    m.ss_sm_harbouring_rate[person] = 0.5

    # run for a month (to 2010-02-01, as TLO's sim.date after simulate()), then mature the worms and assign symptoms
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(months=1, days=1))
    m.mature_juvenile_worms()

    assert m.ss_sm_infection_status.labels(person)[0] == 'Heavy-infection'
    assert m.ss_sm_aggregate_worm_burden[person][0] == infecting_worms

    # check symptoms assigned
    assert sim.modules['SymptomManager'].has(person, 'ss_sm_heavy').all()

    # refer for test
    m.test_hsi.apply(person, np.zeros(1, dtype=int))

    # check referral for treatment is scheduled
    days = queued(sim, schisto.HSI_Schisto_TreatmentFollowingDiagnosis, 0)
    assert len(days) and (days >= sim.ti).all()

    # check tx administered
    m.treatment_hsi.apply(person, np.zeros(1, dtype=int))

    # check worm burden now reduced
    assert m.ss_sm_aggregate_worm_burden[person][0] < infecting_worms
