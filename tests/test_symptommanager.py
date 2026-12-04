from __future__ import annotations

import numpy as np
import pytest
import starsim as ss
from pandas import DateOffset

from tlo import Date, Module, Simulation
from tlo.methods import (
    chronicsyndrome,
    demography,
    enhanced_lifestyle,
    healthseekingbehaviour,
    healthsystem,
    mockitis,
    simplified_births,
    symptommanager,
)
from tlo.methods.symptommanager import HIGH_ODDS_RATIO, Symptom

start_date = Date(2010, 1, 1)
end_date = Date(2011, 1, 1)
popsize = 200


# The port's SymptomManager answers for arrays of people (`has(uids, symptom)`, `caused_by(uids, symptom, module)`);
# these helpers give TLO's answers for one person.

def has_what(sm, person_id, disease_module=None):
    """ The symptoms a person has (caused by a module, if given): TLO's `has_what()` """
    uid = ss.uids([person_id])
    if disease_module is None:
        return [s for s in sm.symptoms if sm.has(uid, s)[0]]
    return [s for s in sm.symptoms if sm.caused_by(uid, s, disease_module)[0]]


def have_what(sm, person_ids):
    """ TLO's `have_what()`: the symptoms of each person """
    return [set(has_what(sm, p)) for p in person_ids]


def causes_of(sm, person_id, symptom):
    """ The names of the modules causing a symptom in a person: TLO's `causes_of()` """
    bits = int(sm.state(symptom)[ss.uids([person_id])][0])
    return [name for i, name in enumerate(sm.causes) if bits & (1 << i)]


def symptom_values(sim, symptom):
    """ The bitmask of causes of a symptom, for everyone alive (TLO's column `sy_<symptom>`) """
    alive = sim.people.alive.uids
    return alive, sim.symptommanager.state(symptom)[alive]


def test_make_a_symptom():
    symp = Symptom(name='weird_sense_of_deja_vu')

    assert isinstance(symp, Symptom)
    assert symp.name == 'weird_sense_of_deja_vu'

    # check the values defaulted to.
    assert symp.no_healthcareseeking['children'] is False
    assert symp.no_healthcareseeking['adults'] is False

    assert symp.prob_emergency['children'] == 0.0
    assert symp.prob_emergency['adults'] == 0.0

    assert symp.odds_ratio['children'] == 1.0
    assert symp.odds_ratio['adults'] == 1.0


def test_emergency_symptom_defined_through_static_method():
    """Check that can create an emergency symptom and that is has the expected properties by default"""
    # Emergency in adults and children
    symp = Symptom.emergency('emergency_symptom')
    assert isinstance(symp, Symptom)
    assert symp.no_healthcareseeking['children'] is False
    assert symp.no_healthcareseeking['adults'] is False
    assert symp.prob_emergency['children'] == 1.0
    assert symp.prob_emergency['adults'] == 1.0
    assert symp.odds_ratio['children'] >= HIGH_ODDS_RATIO
    assert symp.odds_ratio['adults'] >= HIGH_ODDS_RATIO

    # Emergency in adults only
    symp = Symptom.emergency(name='emergency_symptom', which='adults')
    assert symp.no_healthcareseeking['children'] is False
    assert symp.no_healthcareseeking['adults'] is False
    assert symp.prob_emergency['children'] == 0.0
    assert symp.prob_emergency['adults'] == 1.0
    assert symp.odds_ratio['children'] == 0.0
    assert symp.odds_ratio['adults'] >= HIGH_ODDS_RATIO

    # Emergency in children only
    symp = Symptom.emergency(name='emergency_symptom', which='children')
    assert symp.no_healthcareseeking['children'] is False
    assert symp.no_healthcareseeking['adults'] is False
    assert symp.prob_emergency['children'] == 1.0
    assert symp.prob_emergency['adults'] == 0.0
    assert symp.odds_ratio['children'] >= HIGH_ODDS_RATIO
    assert symp.odds_ratio['adults'] == 0.0


def make_symptom_module(name, symptoms):
    """ A module that declares some symptoms """
    return type(name, (Module,), {'SYMPTOMS': symptoms})()


def sim_with_symptom_modules(seed, *modules):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(), symptommanager.SymptomManager(spurious_symptoms=False), *modules,
                 sort_modules=False, check_all_dependencies=False)
    sim.make_initial_population(n=10)
    sim.initialise(end_date=start_date)
    return sim


def test_register_duplicate_symptoms(seed):
    """Symptoms are declared by modules (`SYMPTOMS`): the same symptom declared twice is registered once, and a
    different one is registered too."""
    n_generic = len(symptommanager.SymptomManager().generic)

    # register original and a duplicate (same name and same properties but different instance): only one
    sim = sim_with_symptom_modules(seed, make_symptom_module('A', [Symptom(name='symptom')]),
                                   make_symptom_module('B', [Symptom(name='symptom')]))
    assert n_generic + 1 == len(sim.symptommanager.symptoms)

    # register a second, which is different: should accept it:
    sim = sim_with_symptom_modules(seed, make_symptom_module('A', [Symptom(name='symptom')]),
                                   make_symptom_module('B', [Symptom(name='symptom_a')]))
    assert n_generic + 2 == len(sim.symptommanager.symptoms)


def test_register_duplicate_symptoms_with_different_properties(seed):
    """The part of TLO's `test_register_duplicate_symptoms` where a non-identical duplicate gives an error."""
    with pytest.raises(Exception):
        sim_with_symptom_modules(seed, make_symptom_module('A', [Symptom(name='symptom')]),
                                 make_symptom_module('B', [Symptom.emergency(name='symptom')]))


def test_no_symptoms_if_no_diseases(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable=True),
                 symptommanager.SymptomManager(spurious_symptoms=False),
                 simplified_births.SimplifiedBirths(),
                 )
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    for symp in sim.modules['SymptomManager'].generic.index:
        # No one should have any symptom currently (as no disease modules registered)
        assert 0 == len(sim.modules['SymptomManager'].who_has(symp))


def test_adding_quering_and_removing_symptoms(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable=True),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 simplified_births.SimplifiedBirths(),
                 mockitis.Mockitis(),
                 chronicsyndrome.ChronicSyndrome()
                 )
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=end_date)
    sm = sim.modules['SymptomManager']
    mi = sim.modules['Mockitis']

    symp = 'backache'  # this is a generic symptoms that is not added by any disease module that is registered

    # No one should have any symptom currently
    assert 0 == len(sm.who_has(symp))

    # Add the symptom to a random selection of people
    ids = ss.uids(np.random.default_rng(seed % 2**32).choice(sim.people.alive.uids, 5, replace=False))
    sm.change_symptom(ids, symp, '+', mi)

    # Check who_has() and has_what()
    assert set(sm.who_has(symp)) == set(ids)
    for person_id in ids:
        assert symp in has_what(sm, person_id, disease_module=mi)

    # Check cause of the symptom:
    for person in ids:
        causes = causes_of(sm, person, symp)
        assert mi.name in causes
        assert 1 == len(causes)

    # Remove the symptoms:
    for person in ids:
        sm.clear_symptoms(ss.uids([person]), mi)

    assert 0 == len(sm.who_has(symp))


@pytest.mark.parametrize(
    "supply_disease_module",
    [
        pytest.param(False, id="disease_module kwarg NOT supplied"),
        pytest.param(True, id="disease_module kwarg supplied"),
    ],
)
def test_has_what_via_individual_properties(seed, supply_disease_module: bool):
    """
    Test that has_what returns the expected symptoms for individuals given some of three symptoms, with and without
    the disease module. (TLO's test also compared the answers given a person_id and an `individual_properties`
    context, which the port does not have.)

    id    has_symp1   has_symp2   has_symp3
    0     1           1           1
    1     1           1           0
    ...
    7     0           0           0
    """
    n_symptoms = 3
    n_patients = 2 ** n_symptoms
    symptoms = [f"test_symptom{i}" for i in range(n_symptoms)]

    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(disable=True),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        simplified_births.SimplifiedBirths(),
        mockitis.Mockitis(),
        chronicsyndrome.ChronicSyndrome(),
        make_symptom_module('TestSymptoms', [Symptom(name=symptom) for symptom in symptoms]),
    )
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=end_date)
    disease_module = sim.modules["Mockitis"]
    symptom_manager = sim.modules["SymptomManager"]

    persons_infected_with = np.random.default_rng(seed % 2**32).choice(sim.people.alive.uids, n_patients,
                                                                       replace=False)
    expected = {}
    for i, pid in enumerate(persons_infected_with):
        bin_rep = format(i, f"0{n_symptoms}b")
        expected[pid] = {symptoms[k] for k, digit in enumerate(bin_rep) if digit == "1"}
        for symptom in expected[pid]:
            symptom_manager.change_symptom(ss.uids([pid]), symptom, "+", disease_module)

    for person_id in persons_infected_with:
        got = set(has_what(symptom_manager, person_id,
                           disease_module=disease_module if supply_disease_module else None))
        assert got & set(symptoms) == expected[person_id]


def test_baby_born_has_no_symptoms(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable=True),
                 symptommanager.SymptomManager(spurious_symptoms=False),
                 simplified_births.SimplifiedBirths(),
                 )
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + DateOffset(days=2))
    sim.run_simulation_to(to_date=start_date + DateOffset(days=1))

    # do a birth (from a randomly chosen mother)
    alive = sim.people.alive.uids
    mother_id = alive[sim.people.female[alive]][:1]
    child = sim.do_births(mother_id)

    # check that the new person does not have symptoms:
    assert [] == has_what(sim.modules['SymptomManager'], child[0])


def test_auto_onset_symptom(seed):
    """Test to check that symptoms that are delayed in onset work as expected."""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    # (TLO cleared the event queue, so had no spurious symptoms)
    sim.register(demography.Demography(),
                 symptommanager.SymptomManager(spurious_symptoms=False),
                 mockitis.Mockitis()
                 )
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + DateOffset(days=30))
    sm = sim.modules['SymptomManager']

    # Select a person not infected and with no symptoms
    alive = sim.people.alive.uids
    person_id = alive[~sim.mockitis.mi_is_infected[alive]][0]
    uid = ss.uids([person_id])
    for symptom in sm.symptoms:
        sm.state(symptom)[uid] = 0
    assert 0 == len(has_what(sm, person_id))

    # The symptom:
    symptom_string = 'weird_sense_of_deja_vu'
    duration_in_days = 10
    day_of_onset = 5

    # Mockitis to schedule the onset of a symptom for a date in the future
    sm.change_symptom(uid, symptom_string, '+', sim.modules['Mockitis'], duration_in_days=duration_in_days,
                      date_of_onset=day_of_onset)

    # check that the symptom is not imposed, until the day of onset
    assert 0 == len(has_what(sm, person_id))
    sim.run_simulation_to(to_date=start_date + DateOffset(days=day_of_onset))
    assert 0 == len(has_what(sm, person_id))

    # run the day of onset and check for the changing of symptoms
    sim.run_simulation_to(to_date=start_date + DateOffset(days=day_of_onset + 1))
    assert symptom_string in has_what(sm, person_id)

    # it resolves on the day after the duration
    sim.run_simulation_to(to_date=start_date + DateOffset(days=day_of_onset + duration_in_days))
    assert symptom_string in has_what(sm, person_id)
    sim.run_simulation_to(to_date=start_date + DateOffset(days=day_of_onset + duration_in_days + 1))
    assert 0 == len(has_what(sm, person_id))


def check_spurious_symptom(seed, the_generic_symptom):
    """ With a chance of onset of 1 and a duration of one day, everyone has the symptom after its onset, and no one a
    day later """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 healthsystem.HealthSystem(disable_and_reject_all=True),
                 symptommanager.SymptomManager(spurious_symptoms=True),
                 )

    # Make the probability of onset of one of the generic symptoms be 1.0 and duration of one day
    generic_symptoms = sim.modules['SymptomManager'].generic
    prob_cols = ['prob_spurious_occurrence_in_children_per_day', 'prob_spurious_occurrence_in_adults_per_day']
    generic_symptoms.loc[the_generic_symptom, prob_cols] = (1.0, 1.0)
    generic_symptoms.loc[the_generic_symptom, ['duration_in_days_of_spurious_occurrence_in_children',
                                               'duration_in_days_of_spurious_occurrence_in_adults']] = (1, 1)

    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + DateOffset(days=5))
    sm = sim.modules['SymptomManager']

    # Check that no one has symptoms
    assert 0 == len(sm.who_has(the_generic_symptom))

    # Run the onset (TLO's SymptomManager_SpuriousSymptomOnset) & check that all persons now have the generic symptom
    sm.spurious_onset()
    alive = sim.people.alive.uids
    assert len(alive) > 0
    assert set(alive) == set(sm.who_has(the_generic_symptom))

    # Run a day (with no more onset), after which the symptom resolves, and check that no one has the symptom
    generic_symptoms.loc[the_generic_symptom, prob_cols] = (0.0, 0.0)
    sim.run_simulation_to(to_date=start_date + DateOffset(days=1))
    assert set(alive) == set(sm.who_has(the_generic_symptom))
    sim.run_simulation_to(to_date=start_date + DateOffset(days=2))
    assert 0 == len(sm.who_has(the_generic_symptom))


def test_nonemergency_spurious_symptoms_during_simulation(seed):
    """Test on the functionality of a generic non-emergency spurious symptom"""
    check_spurious_symptom(seed, 'fever')


def test_emergency_spurious_symptom_during_simulation(seed):
    """Test on the functionality of the spurious emergency symptom"""
    check_spurious_symptom(seed, 'spurious_emergency_symptom')


@pytest.fixture
def symptom_manager():
    return symptommanager.SymptomManager()


@pytest.fixture
def disease_module():
    return mockitis.Mockitis()


@pytest.fixture()
def disease_module_symptoms():
    return (
        'weird_sense_of_deja_vu', 'coughing_and_irritable', 'extreme_pain_in_the_nose'
    )


@pytest.fixture
def simulation(seed):
    return Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))


def register_modules_and_initialise(simulation, *modules):
    simulation.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(),
        simplified_births.SimplifiedBirths(),
        *modules
    )
    simulation.make_initial_population(n=popsize)
    simulation.initialise(end_date=start_date)


def with_symptom(simulation, symptom):
    alive, values = symptom_values(simulation, symptom)
    return alive[values > 0]


def without_symptom(simulation, symptom):
    alive, values = symptom_values(simulation, symptom)
    return alive[values == 0]


def test_disease_module_in_recognised_module_names(symptom_manager, disease_module, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    assert disease_module.name in symptom_manager.causes


def test_disease_module_symptoms_registered(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    assert set(symptom_manager.symptoms).issuperset(disease_module_symptoms)


def test_who_has_single_symptom(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        persons_with_symptom = with_symptom(simulation, symptom)
        # Check at least some people have symptom so that check is non-trivial
        assert len(persons_with_symptom) != 0, 'Initial population too small'
        assert set(symptom_manager.who_has(symptom)) == set(persons_with_symptom)


def test_who_has_multiple_symptoms(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    persons_with_symptom = set(with_symptom(simulation, disease_module_symptoms[0])) & \
        set(with_symptom(simulation, disease_module_symptoms[1]))
    assert set(symptom_manager.who_has(disease_module_symptoms[:2])) == persons_with_symptom


def test_who_not_have(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        persons_without_symptom = without_symptom(simulation, symptom)
        # Check at least some people do not have symptom so that check is non-trivial
        assert len(persons_without_symptom) != 0
        assert set(symptom_manager.who_not_have(symptom)) == set(persons_without_symptom)


def test_has_what(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_with_symptom = with_symptom(simulation, symptom)[0]
        assert symptom in has_what(symptom_manager, person_with_symptom)
        person_without_symptom = without_symptom(simulation, symptom)[0]
        assert symptom not in has_what(symptom_manager, person_without_symptom)


def test_has_what_disease_module(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_with_symptom = with_symptom(simulation, symptom)[0]
        assert symptom in has_what(symptom_manager, person_with_symptom, disease_module=disease_module)
        person_without_symptom = without_symptom(simulation, symptom)[0]
        assert symptom not in has_what(symptom_manager, person_without_symptom, disease_module=disease_module)


def test_have_what(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        assert all(symptom in s for s in have_what(symptom_manager, with_symptom(simulation, symptom)))
        assert all(symptom not in s for s in have_what(symptom_manager, without_symptom(simulation, symptom)))


def test_causes_of(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_with_symptom = with_symptom(simulation, symptom)[0]
        assert disease_module.name in causes_of(symptom_manager, person_with_symptom, symptom)


def test_clear_symptoms_individual(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_with_symptom = with_symptom(simulation, symptom)[0]
        symptom_manager.clear_symptoms(ss.uids([person_with_symptom]), disease_module)
        assert all(
            disease_module.name not in causes_of(symptom_manager, person_with_symptom, s)
            for s in symptom_manager.symptoms
        )


def test_clear_symptoms_multiple_persons(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        persons_with_symptom = with_symptom(simulation, symptom)
        symptom_manager.clear_symptoms(persons_with_symptom, disease_module)
        assert all(
            disease_module.name not in causes_of(symptom_manager, p, s)
            for s in symptom_manager.symptoms
            for p in persons_with_symptom
        )


def test_remove_symptom_individual_single_symptom(symptom_manager, disease_module, disease_module_symptoms,
                                                  simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_with_symptom = with_symptom(simulation, symptom)[0]
        symptom_manager.change_symptom(ss.uids([person_with_symptom]), symptom, '-', disease_module)
        assert disease_module.name not in causes_of(symptom_manager, person_with_symptom, symptom)


def test_remove_symptom_multiple_persons_single_symptom(symptom_manager, disease_module, disease_module_symptoms,
                                                        simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        persons_with_symptom = with_symptom(simulation, symptom)
        symptom_manager.change_symptom(persons_with_symptom, symptom, '-', disease_module)
        assert all(disease_module.name not in causes_of(symptom_manager, p, symptom) for p in persons_with_symptom)


def test_add_symptom_individual_single_symptom(symptom_manager, disease_module, disease_module_symptoms, simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        person_without_symptom = without_symptom(simulation, symptom)[0]
        symptom_manager.change_symptom(ss.uids([person_without_symptom]), symptom, '+', disease_module)
        assert disease_module.name in causes_of(symptom_manager, person_without_symptom, symptom)


def test_add_symptom_multiple_persons_single_symptom(symptom_manager, disease_module, disease_module_symptoms,
                                                     simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    for symptom in disease_module_symptoms:
        persons_without_symptom = without_symptom(simulation, symptom)
        symptom_manager.change_symptom(persons_without_symptom, symptom, '+', disease_module)
        assert all(disease_module.name in causes_of(symptom_manager, p, symptom) for p in persons_without_symptom)


def test_change_symptom_individual_multiple_symptoms(symptom_manager, disease_module, disease_module_symptoms,
                                                     simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    alive_person = simulation.people.alive.uids[:1]
    symptom_manager.change_symptom(alive_person, disease_module_symptoms, '+', disease_module)
    assert all(disease_module.name in causes_of(symptom_manager, alive_person[0], s) for s in disease_module_symptoms)
    symptom_manager.change_symptom(alive_person, disease_module_symptoms, '-', disease_module)
    assert all(disease_module.name not in causes_of(symptom_manager, alive_person[0], s)
               for s in disease_module_symptoms)


def test_change_symptom_multiple_persons_multiple_symptoms(symptom_manager, disease_module, disease_module_symptoms,
                                                           simulation):
    register_modules_and_initialise(simulation, symptom_manager, disease_module)
    alive_persons = simulation.people.alive.uids
    symptom_manager.change_symptom(alive_persons, disease_module_symptoms, '+', disease_module)
    assert all(
        disease_module.name in causes_of(symptom_manager, p, s)
        for s in disease_module_symptoms
        for p in alive_persons
    )
    symptom_manager.change_symptom(alive_persons, disease_module_symptoms, '-', disease_module)
    assert all(
        disease_module.name not in causes_of(symptom_manager, p, s)
        for s in disease_module_symptoms
        for p in alive_persons
    )
