import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Simulation
from tlo.methods import (
    demography,
    depression,
    enhanced_lifestyle,
    epi,
    epilepsy,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    rti,
    simplified_births,
    symptommanager,
)

# create simulation parameters
start_date = Date(2010, 1, 1)
end_date = Date(2012, 1, 1)
popsize = 1000


def create_basic_rti_sim(population_size, seed):
    # create the basic outline of an rti simulation object
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=['*']),
                 rti.RTI(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 simplified_births.SimplifiedBirths()
                 )

    sim.make_initial_population(n=population_size)
    return sim


def give_everyone_an_injury(sim, seed):
    """ Give everyone one injury (every code at least once, with permanent injuries and 'none' replaced by a fractured
    skull) and the emergency symptom, then schedule an emergency first appointment for each """
    sim.initialise(end_date=end_date)
    rti_module = sim.modules['RTI']
    uids = sim.people.alive.uids
    rng = np.random.default_rng(seed % 2**32)
    # create a list of injuries to assign the individuals in the population
    injuries_to_assign = np.array(rti.INJURY_CODES)
    assert len(injuries_to_assign) == len(uids)
    # Change permanent injuries in the simulation as they have no associated DALY weight, choose fractured skull, and
    # give those who have no injury an injury, choose fractured skull
    injuries_to_assign[np.char.startswith(injuries_to_assign, 'P') | (injuries_to_assign == 'none')] = '112'
    rti_module.rt_injury_1[uids] = rti_module.rt_injury_1.code(list(injuries_to_assign))
    # final check to ensure everyone has a non permanent injury so a daly weight can be assigned
    df = sim.population.props
    assert "none" not in df['rt_injury_1'].unique()
    assert not df['rt_injury_1'].astype(str).str.contains('P').any()
    # Assign people the emergency care triggering symptom so they enter the health system
    sim.modules["SymptomManager"].change_symptom(uids, "severe_trauma", "+", rti_module)
    # Assign an injury date, show that they have been injured
    rti_module.rt_date_inj[uids] = sim.ti
    rti_module.rt_road_traffic_inc[uids] = True
    # Assign them a random ISS score and MAIS score
    rti_module.rt_ISS_score[uids] = rng.integers(1, 76, size=len(uids))
    rti_module.rt_MAIS_military_score[uids] = rng.integers(1, 6, size=len(uids))
    # Assign them a date to check mortality without the health system
    rti_module.rt_date_death_no_med[uids] = sim.ti + 14
    # Assign an injury severity (replacing 'none' with a mild injury severity)
    rti_module.rt_inj_severity[uids] = rng.choice(['mild', 'severe'], len(uids))
    # Assign daly weights to the population (TLO's rti_assign_daly_weights())
    rti_module.rt_disability[uids] = rti_module.initial_weight[rti_module.injuries(uids)].sum(axis=1)
    rti_module.rt_debugging_DALY_wt[uids] = rti_module.rt_disability[uids]
    rti_module.rt_disability[uids] = np.minimum(rti_module.rt_disability[uids], 1)
    # Schedule the generic emergency appointment
    sim.modules['HealthSystem'].schedule(sim.modules['HealthSeekingBehaviour'].emergency, uids, priority=0, topen=sim.ti)


def test_run(seed):
    """
    This test runs a simulation with a functioning health system with full service availability and no set
    constraints
    """
    # create sim object
    sim = create_basic_rti_sim(popsize, seed)
    # run simulation
    sim.simulate(end_date=end_date)


def test_all_injuries_run(seed):
    """
    This test runs a simulation with a functioning health system with full service availability and no set
    constraints
    """
    # create sim object
    sim = create_basic_rti_sim(97, seed)
    give_everyone_an_injury(sim, seed)
    # run simulation
    sim.run_simulation_to(to_date=end_date)
    # Everyone was seen, and treated
    counts = {k: v for year in sim.modules['HealthSystem'].counts.values() for k, v in year.items()}
    assert counts.get('FirstAttendance_Emergency', 0) >= 97
    assert counts.get('Rti_MedicalIntervention', 0) > 0


def test_all_injuries_run_no_healthsystem(seed):
    """
    This test runs a simulation with a functioning health system with full service availability and no set
    constraints
    """
    # create sim object
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=[]),
                 rti.RTI(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 simplified_births.SimplifiedBirths()
                 )
    sim.make_initial_population(n=97)
    give_everyone_an_injury(sim, seed)
    # run simulation
    sim.run_simulation_to(to_date=end_date)


def test_blocked_interventions(seed):
    sim = create_basic_rti_sim(popsize, seed)
    params = sim.modules['RTI'].parameters
    params['blocked_interventions'] = ['Minor Surgery']
    sim.simulate(end_date=end_date)
    sim = create_basic_rti_sim(popsize, seed)
    params = sim.modules['RTI'].parameters
    params['blocked_interventions'] = ['Fracture Casts']
    sim.simulate(end_date=end_date)
    sim = create_basic_rti_sim(popsize, seed)
    params = sim.modules['RTI'].parameters
    params['blocked_interventions'] = ['Minor Surgery', 'Fracture Casts']
    sim.simulate(end_date=end_date)


def test_module_properties(seed):
    """ A test to see whether the logical flows through the module are followed"""
    sim = create_basic_rti_sim(popsize, seed)
    params = sim.modules['RTI'].parameters
    # Increase the incidence so that we get more people flowing through the RTI model
    params['base_rate_injrti'] = params['base_rate_injrti'] * 5
    sim.simulate(end_date=end_date)

    df = sim.population.props
    # Test whether a person involved in a road traffic accident in the last month either died on scene or was assigned
    # a non-fatal injury, but never both
    assert len(df.loc[df.is_alive & df.rt_road_traffic_inc & df.rt_imm_death & (df.rt_inj_severity != 'none')]) == 0
    # Test that those assigned non-fatal injuries have corresponding injury severity scores
    assert (df.loc[df.is_alive & (df.rt_inj_severity != 'none'), 'rt_ISS_score'] > 0).all()
    assert (df.loc[df.is_alive & (df.rt_inj_severity != 'none'), 'rt_MAIS_military_score'] > 0).all()
    # Test that those who died on scene do not have any injuries stored and no injury severity scores
    cols = ['rt_injury_1', 'rt_injury_2', 'rt_injury_3', 'rt_injury_4', 'rt_injury_5', 'rt_injury_6',
            'rt_injury_7', 'rt_injury_8']
    for col in cols:
        assert (df.loc[df.is_alive & df.rt_imm_death, col] == 'none').all()
    assert (df.loc[df.is_alive & df.rt_imm_death, 'rt_ISS_score'] == 0).all()
    assert (df.loc[df.is_alive & df.rt_imm_death, 'rt_MAIS_military_score'] == 0).all()
    # Test that those who have received treatment have been diagnosed in a generic appointment first
    assert (df.loc[df.is_alive & df.rt_road_traffic_inc & df.rt_med_int, 'rt_diagnosed']).all()
    # Test that those who have attempted to get access to treatment, but died because it was unavailable, went through
    # the generic appointments
    assert (df.loc[df.is_alive & df.rt_road_traffic_inc & df.rt_unavailable_med_death, 'rt_diagnosed']).all()
    # Check that recovery dates are after the date of injury
    those_injured_index = df.loc[df.is_alive & df.rt_road_traffic_inc & ~df.rt_imm_death].index
    the_result_of_test = []
    for person in those_injured_index:
        the_result_of_test.append(
            [
                df.loc[person, 'rt_date_inj'] < date
                for date in df.loc[person, rti.RTI.DATE_COLUMNS]
                if date is not pd.NaT
            ]
        )
    did_all_pass_test = [True if all(test_list) else False for test_list in the_result_of_test]
    assert all(did_all_pass_test)

    assert (
        df.loc[
            df.is_alive & df.rt_road_traffic_inc & ~df.rt_imm_death, 'rt_date_inj'
        ] < date
        for date in df.loc[
            df.is_alive & df.rt_road_traffic_inc & ~df.rt_imm_death,
            rti.RTI.DATE_COLUMNS
        ]
    )


def test_with_more_modules(seed):
    # Run the simulation with multiple modules, see if any errors or unexpected changes to the datatypes occurs
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    # Register the core modules
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=['*']),
                 rti.RTI(),
                 depression.Depression(),
                 epi.Epi(),
                 epilepsy.Epilepsy(),
                 simplified_births.SimplifiedBirths(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 )

    # Make the population
    sim.make_initial_population(n=popsize)
    # run the simulation
    sim.simulate(end_date=end_date)


def test_run_health_system_high_squeeze(seed):
    """This test runs a simulation in which the contents of scheduled HSIs will not be performed because the squeeze
    factor is too high. Therefore it tests the logic in the did_not_run functions of the RTI HSIs"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    # Register the modules and change healthsystem parameters
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=['*'], capabilities_coefficient=0.0,
                                           mode_appt_constraints=2),
                 rti.RTI(),
                 simplified_births.SimplifiedBirths(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 )
    # make the initial population
    sim.make_initial_population(n=popsize)
    # Run the simulation
    sim.simulate(end_date=end_date)


def test_run_health_system_events_wont_run(seed):
    """
    Test the model with no service availability
    """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    # Register the core modules, make service availability = []

    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=[]),
                 rti.RTI(),
                 simplified_births.SimplifiedBirths(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 )
    # make initial population
    sim.make_initial_population(n=popsize)
    # Run the simulation
    sim.simulate(end_date=end_date)


def test_sim_high_incidence(seed):
    """
    Run the model with a high incidence, where many people are involved in road traffic injuries
    :return:
    """
    # create the simulation object
    sim = create_basic_rti_sim(popsize, seed)
    # get rti module parameters
    params = sim.modules['RTI'].parameters
    # get the original incidence
    orig_inc = params['base_rate_injrti']
    # incrase simulation incidence
    params['base_rate_injrti'] = orig_inc * 100
    # run simulation
    sim.simulate(end_date=end_date)


def test_tiny_population(seed):
    """
    Run the model with a small population size
    :return:
    """
    # create simulation with a population size of 2
    sim = create_basic_rti_sim(2, seed)
    # run simulation
    sim.simulate(end_date=end_date)


def test_no_capabilities(seed):
    """
    Run the model with a capabilities coefficient of 0.0
    :return:
    """
    # Register the core modules, make capabilities coefficient = 0.0
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(capabilities_coefficient=0.0),
                 rti.RTI(),
                 simplified_births.SimplifiedBirths(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 )
    # make initial population
    sim.make_initial_population(n=popsize)
    # Run the simulation
    sim.simulate(end_date=end_date)


def test_health_system_disabled(seed):
    """
    Test the model with the health system disabled
    :return:
    """
    # create simulation object
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    # register modules, health system is disabled
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 healthsystem.HealthSystem(disable=True),
                 symptommanager.SymptomManager(),
                 rti.RTI(),
                 simplified_births.SimplifiedBirths(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 )
    # make the initial population
    sim.make_initial_population(n=popsize)
    # run the simulation
    sim.simulate(end_date=end_date)
