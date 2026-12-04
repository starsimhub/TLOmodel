"""Test for HealthCareSeeking Module

(In the port, the HSIs that ran are recorded by wrapping the health system's `run_hsi()`, and those scheduled are read
from the health system's queue; TLO's poll is the HealthSeekingBehaviour module's daily step.)
"""
from collections import Counter
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import pytest
import starsim as ss
from pandas import DateOffset

from tlo import Date, Module, Simulation
from tlo.core import read_pars, resources
from tlo.lm import LinearModel, LinearModelType, Predictor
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
from tlo.methods.healthseekingbehaviour import HSI_GenericNonEmergencyFirstAppt
from tlo.methods.symptommanager import HIGH_ODDS_RATIO, Symptom

resourcefilepath = resources
start_date = Date(2010, 1, 1)


def make_sim(seed, *modules, n=200, days=1, spurious_symptoms=False, force=None, hsb_pars=None, generic=None,
             with_births=False):
    """ An initialised simulation with the core modules and others, that records the HSIs run """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(hsi_event_count_log_period="simulation"),
                 symptommanager.SymptomManager(spurious_symptoms=spurious_symptoms),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 *([simplified_births.SimplifiedBirths()] if with_births else []),
                 *modules)
    hsb = sim.modules['HealthSeekingBehaviour']
    if force is not None:
        # (TLO's argument `force_any_symptom_to_lead_to_healthcareseeking` has no effect in the port: see
        # test_force_healthcare_seeking_control_of_behaviour_through_arguments)
        hsb.parameters['force_any_symptom_to_lead_to_healthcareseeking'] = force
    for k, v in (hsb_pars or {}).items():
        hsb.parameters[k] = v
    if generic is not None:
        generic(sim.modules['SymptomManager'].generic)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=start_date + DateOffset(days=days))
    track_hsis(sim)
    return sim


def track_hsis(sim):
    """ Record each HSI run: (name of the HSI, person, day) """
    hs = sim.healthsystem
    sim.hsis_run = []
    run_hsi = hs.run_hsi

    def run_and_record(hsi, e, held, ran=None):
        if not getattr(hsi, '_tracked', False):
            apply = hsi.apply

            def recording_apply(uids, info):
                sim.hsis_run.extend((type(hsi).__name__, int(u), hs.day) for u in uids)
                return apply(uids, info)
            hsi.apply = recording_apply
            hsi._tracked = True
        return run_hsi(hsi, e, held, ran)

    hs.run_hsi = run_and_record


def queued(sim) -> pd.DataFrame:
    """ The HSIs in the queue: name, person, TREATMENT_ID, facility level (with 1b as 2) and opening day """
    q = sim.healthsystem.queue.flush()
    rows = []
    for code, uid, topen in zip(q.hsi, q.uids, q.topen):
        hsi, level = q.hsis[code]
        rows.append(dict(name=type(hsi).__name__, person=int(uid), treatment_id=hsi.TREATMENT_ID,
                         level=healthsystem.merged(level), topen=int(topen)))
    return pd.DataFrame(rows, columns=['name', 'person', 'treatment_id', 'level', 'topen'])


def get_hsi_events_that_ran(sim, person_ids: Optional[Iterable] = None) -> List:
    return [name for name, p, _ in sim.hsis_run if person_ids is None or p in set(person_ids)]


def get_events_run_and_scheduled(sim) -> List:
    """Returns a list of HSIs that have been run already or are scheduled to run."""
    return get_hsi_events_that_ran(sim) + queued(sim).name.to_list()


def get_events_run_and_scheduled_for_person(sim, person_ids: Iterable) -> List:
    q = queued(sim)
    return get_hsi_events_that_ran(sim, person_ids) + q.loc[q.person.isin(list(person_ids)), 'name'].to_list()


def counts_by_treatment_id(sim) -> Counter:
    return sum((Counter(c) for c in sim.healthsystem.counts.values()), Counter())


def run_poll(sim):
    """ Run TLO's HealthSeekingBehaviourPoll (the module's daily step), with the queue empty """
    hs = sim.healthsystem
    q = hs.queue.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))
    sim.healthseekingbehaviour._day()


def events_for_each_person(sim) -> pd.Series:
    """ The TREATMENT_IDs scheduled for each person alive (NaN for none; a person appears once per HSI) """
    q = queued(sim)
    alive = sim.people.alive.uids
    return pd.Series({int(p): q.loc[q.person == p, 'treatment_id'].to_list() for p in alive}).explode()


def make_disease(*symptoms, who='all', on=None):
    """ A dummy disease whose only job is to give some symptoms to some people (everyone, by default) when the
    simulation starts, or on a date """
    class DummyDisease(Module):
        SYMPTOMS = list(symptoms)

        def init_post(self):
            super().init_post()
            if on is None:
                self.impose()
            else:
                self.regular(self.impose, years=1000, start=on)

        def impose(self):
            uids = self.sim.people.alive.uids if who == 'all' else ss.uids(who)
            self.sim.symptommanager.change_symptom(uids, [s.name for s in symptoms], '+', self)
    return DummyDisease()


def test_healthcareseeking_does_occur_from_symptom_that_does_give_healthcareseeking_behaviour(seed, tmpdir):
    """test that a symptom that gives healthcare seeking results in generic HSI scheduled (and that those without the
    symptom do not seek care)."""
    popsize = 200
    idx_gets_symptom = set(range(100))
    idx_no_symptom = set(range(popsize)) - idx_gets_symptom
    name = 'Symptom_that_does_cause_healthcare_seeking'
    disease = make_disease(Symptom(name=name, odds_ratio_health_seeking_in_adults=HIGH_ODDS_RATIO,
                                   odds_ratio_health_seeking_in_children=HIGH_ODDS_RATIO), who=sorted(idx_gets_symptom))
    sim = make_sim(seed, disease, n=popsize, days=10)
    sim.run_simulation_to(to_date=sim.end_date)

    # Check that the symptom has been registered and is flagged as causing healthcare seeking
    sm = sim.modules['SymptomManager']
    assert name in sm.symptoms
    assert sm.symptoms[name].odds_ratio['children'] == HIGH_ODDS_RATIO
    assert sm.symptoms[name].odds_ratio['adults'] == HIGH_ODDS_RATIO

    # Check that everyone has the symptom
    assert idx_gets_symptom == set(sm.who_has(name).tolist())

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' not in events_run_and_scheduled

    # Check that there is no HSI for those with no symptom
    assert 0 == len(get_events_run_and_scheduled_for_person(sim, idx_no_symptom))


def test_healthcareseeking_does_not_occurs_from_symptom_that_do_not_give_healthcareseeking_behaviour(seed, tmpdir):
    """test that a symptom that should not give healthseeeking does not give health seeking."""
    name = 'Symptom_that_does_not_cause_healthcare_seeking'
    disease = make_disease(Symptom(name=name, no_healthcareseeking_in_adults=True,
                                   no_healthcareseeking_in_children=True))
    sim = make_sim(seed, disease)
    sim.run_simulation_to(to_date=sim.end_date)

    sm = sim.modules['SymptomManager']
    assert name in sm.symptoms
    assert sm.symptoms[name].no_healthcareseeking['children']
    assert sm.symptoms[name].no_healthcareseeking['adults']

    # Check that everyone has the symptom
    assert set(sim.people.alive.uids.tolist()) == set(sm.who_has(name).tolist())

    # Check no GenericFirstAppts at all
    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 0 == len(events_run_and_scheduled)


def test_healthcareseeking_does_occur_from_symptom_that_does_give_emergency_healthcareseeking_behaviour(seed, tmpdir):
    """test that a symptom that give emergency healthcare seeking results in emergency HSI scheduled."""
    name = 'Symptom_that_does_cause_emergency_healthcare_seeking'
    sim = make_sim(seed, make_disease(Symptom.emergency(name)))
    sim.run_simulation_to(to_date=sim.end_date)

    sm = sim.modules['SymptomManager']
    assert name in sm.symptoms
    assert sm.symptoms[name].prob_emergency['children'] > 0
    assert sm.symptoms[name].prob_emergency['adults'] > 0

    # Check that everyone has the symptom
    assert set(sim.people.alive.uids.tolist()) == set(sm.who_has(name).tolist())

    # Check that `HSI_GenericEmergencyFirstAppt` are triggered (but not `HSI_GenericNonEmergencyFirstAppt`)
    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' not in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert all(map(lambda x: x == 'HSI_GenericEmergencyFirstAppt', events_run_and_scheduled))


def test_no_healthcareseeking_when_no_spurious_symptoms_and_no_disease_modules(seed, tmpdir):
    """there should be no generic HSI if there are no spurious symptoms or disease module"""
    sim = make_sim(seed, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)
    assert 0 == len(get_events_run_and_scheduled(sim))


def only_emergency(prob):
    """ Set the chance of each spurious symptom: `prob` for the spurious emergency symptom, `other` for the rest """
    def fn(generic, other=0.0):
        cols = ['prob_spurious_occurrence_in_children_per_day', 'prob_spurious_occurrence_in_adults_per_day']
        generic.loc[generic.index != 'spurious_emergency_symptom', cols] = other
        generic.loc['spurious_emergency_symptom', cols] = prob
    return fn


def test_healthcareseeking_occurs_with_nonemergency_spurious_symptoms_only(seed, tmpdir):
    """Non-emergency spurious symptoms should generate non-emergency HSI"""
    def generic(g):
        non_emergency = g.index != 'spurious_emergency_symptom'
        # Make non-emergency spurious symptoms 100% occur and cause non-emergency care-seeking:
        g.loc[non_emergency, ['prob_spurious_occurrence_in_children_per_day',
                              'prob_spurious_occurrence_in_adults_per_day']] = 1.0
        g.loc[non_emergency, ['odds_ratio_health_seeking_in_children', 'odds_ratio_health_seeking_in_adults']] = 10.0
        # Make spurious emergency symptom never occur
        g.loc[~non_emergency, ['prob_spurious_occurrence_in_children_per_day',
                               'prob_spurious_occurrence_in_adults_per_day']] = 0.0

    sim = make_sim(seed, spurious_symptoms=True, generic=generic, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' not in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' not in events_run_and_scheduled

    # And that the persons who have those HSI do have symptoms currently:
    sm = sim.symptommanager
    persons = ss.uids(np.unique(queued(sim).person.values))
    assert len(persons)
    has_any = np.zeros(len(persons), dtype=bool)
    for s in sm.symptoms:
        has_any |= sm.has(persons, s)
    assert has_any.all()


def test_healthcareseeking_occurs_with_emergency_spurious_symptom_only(seed, tmpdir):
    """Spurious emergency symptom should generate SpuriousEmergencyCare, and with such care provided,
    the symptom should be removed. Also, because SpuriousEmergencyCare is the secondary HSI and
    its primary HSI is FirstAttendance_Emergency, we further check that the counts of the two HSI
    match with each other."""
    def generic(g):
        g.loc['spurious_emergency_symptom', ['prob_spurious_occurrence_in_children_per_day',
                                             'prob_spurious_occurrence_in_adults_per_day']] = 1.0

    sim = make_sim(seed, spurious_symptoms=True, generic=generic, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' not in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' in events_run_and_scheduled

    # check that running this HSI does indeed remove the symptom from a person who has it
    assert 0 == len(sim.symptommanager.who_has('spurious_emergency_symptom'))

    # The number of `FirstAttendance_Emergency` HSI must equate the number of `FirstAttendance_SpuriousEmergencyCare`
    counts = counts_by_treatment_id(sim)
    assert counts['FirstAttendance_Emergency'] > 0
    assert counts['FirstAttendance_Emergency'] == counts['FirstAttendance_SpuriousEmergencyCare']


def test_healthcareseeking_no_error_if_hsi_emergencycare_spurioussymptom_is_run_on_a_dead_person(seed):
    """Check that running HSI_EmergencyCare_SpuriousSymptom does not cause an error and returns a blank footprint"""
    sim = make_sim(seed, spurious_symptoms=True, with_births=True, days=0)

    # Make one person dead and run HSI_EmergencyCare_SpuriousSymptom on them
    dead_person_id = ss.uids([0])
    sim.people.alive[dead_person_id] = False
    hsi = sim.healthseekingbehaviour.spurious
    assert hsi.apply(dead_person_id, np.zeros(1, dtype=int)) is None  # (None: the footprint expected, as TLO's blank)


def test_healthcareseeking_occurs_with_emergency_and_nonemergency_spurious_symptoms(seed, tmpdir):
    """Persons with spurious emergency symptom should generate SpuriousEmergencyCare, those with only non-emergency
    spurious symptoms should generate HSI_GenericNonEmergencyFirstAppt."""
    def generic(g):
        g[['prob_spurious_occurrence_in_children_per_day', 'prob_spurious_occurrence_in_adults_per_day']] = 0.5

    sim = make_sim(seed, spurious_symptoms=True, generic=generic, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' in events_run_and_scheduled
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled


def test_healthcareseeking_occurs_when_triggerd_from_disease_modules(seed, tmpdir):
    """Mockitis and Chronic Syndrome should lead to there being emergency and non-emergency generic HSI"""
    sim = make_sim(seed, mockitis.Mockitis(), chronicsyndrome.ChronicSyndrome(), with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' not in events_run_and_scheduled


def test_healthcareseeking_occurs_with_nonemergency_spurious_symptoms_and_disease_modules(seed, tmpdir):
    """When the population have non-emergency spurious symptoms as well as diseases of Mockitis and Chronic Syndrome,
    emergency and non-emergency generic HSI will be triggered."""
    def generic(g):
        g.loc['spurious_emergency_symptom', ['prob_spurious_occurrence_in_children_per_day',
                                             'prob_spurious_occurrence_in_adults_per_day']] = 0.0

    sim = make_sim(seed, mockitis.Mockitis(), chronicsyndrome.ChronicSyndrome(), spurious_symptoms=True,
                   generic=generic, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' not in events_run_and_scheduled


def test_healthcareseeking_occurs_with_emergency_spurious_symptom_and_disease_modules(seed, tmpdir):
    """When the population have emergency spurious symptom as well as diseases of Mockitis and Chronic Syndrome,
    emergency and non-emergency generic HSI and spurious emergency care will be all triggered, and the count of
    spurious emergency care HSI will not exceed that of generic emergency HSI."""
    sim = make_sim(seed, mockitis.Mockitis(), chronicsyndrome.ChronicSyndrome(), spurious_symptoms=True,
                   generic=only_emergency(0.5), with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' in events_run_and_scheduled

    counts = counts_by_treatment_id(sim)
    assert counts['FirstAttendance_Emergency'] >= counts['FirstAttendance_SpuriousEmergencyCare']


def test_healthcareseeking_occurs_with_emergency_and_nonemergency_spurious_symptoms_and_disease_modules(seed, tmpdir):
    """When the population have emergency and non-emergency symptoms as well as diseases of Mockitis and Chronic
    Syndrome, emergency and non-emergency generic HSI and spurious emergency care will be all triggered."""
    def generic(g):
        g[['prob_spurious_occurrence_in_children_per_day', 'prob_spurious_occurrence_in_adults_per_day']] = 0.25

    sim = make_sim(seed, mockitis.Mockitis(), chronicsyndrome.ChronicSyndrome(), spurious_symptoms=True,
                   generic=generic, with_births=True)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' in events_run_and_scheduled


def test_hsi_schedules_with_emergency_spurious_symptom_and_mockitis_module(seed, tmpdir):
    """When the population have both spurious emergency symptom and the mockitis disease, the emergency HSIs are
    triggered: for persons with both, generic emergency HSI and specific emergency care HSIs are all triggered."""
    sim = make_sim(seed, mockitis.Mockitis(), spurious_symptoms=True, generic=only_emergency(1.0), with_births=True)

    # find persons with extreme_pain_in_the_nose from Mockitis
    person_id = sim.symptommanager.who_has('extreme_pain_in_the_nose').tolist()
    assert len(person_id)
    sim.run_simulation_to(to_date=sim.end_date)

    events_run_and_scheduled = get_events_run_and_scheduled(sim)
    assert 'HSI_GenericNonEmergencyFirstAppt' not in events_run_and_scheduled
    assert 'HSI_GenericEmergencyFirstAppt' in events_run_and_scheduled
    assert 'HSI_EmergencyCare_SpuriousSymptom' in events_run_and_scheduled

    # further check hsi events by person
    for person in person_id:
        hsi_events_by_person = get_events_run_and_scheduled_for_person(sim, [person])
        assert 'HSI_GenericEmergencyFirstAppt' in hsi_events_by_person
        assert 'HSI_EmergencyCare_SpuriousSymptom' in hsi_events_by_person
        assert 'HSI_Mockitis_PresentsForCareWithSevereSymptoms' in hsi_events_by_person


def test_one_generic_emergency_hsi_scheduled_per_day_when_two_emergency_symptoms_are_onset(seed):
    """When an individual is onset with two emergency symptoms, there should be only one generic emergency HSI event
    scheduled."""
    disease = make_disease(Symptom.emergency('EmergencySymptom1'), Symptom.emergency('EmergencySymptom2'), who=[0])
    sim = make_sim(seed, disease, n=1)
    sim.run_simulation_to(to_date=sim.end_date)

    assert get_hsi_events_that_ran(sim) == ['HSI_GenericEmergencyFirstAppt']
    assert counts_by_treatment_id(sim) == {'FirstAttendance_Emergency': 1}


def test_one_per_hsi_scheduled_per_day_when_emergency_and_non_emergency_symptoms_are_onset(seed):
    """When an individual is onset with a set of symptoms including emergency and non-emergency symptoms, there should
    be only scheduled the emergency appointment."""
    disease = make_disease(Symptom(name='NonEmergencySymptom'), Symptom.emergency(name='EmergencySymptom'), who=[0])
    sim = make_sim(seed, disease, force=True, days=0)
    run_poll(sim)

    q = queued(sim)
    evs = q.loc[q.person == 0, 'treatment_id'].to_list()
    assert 'FirstAttendance_Emergency' in evs
    assert 'FirstAttendance_NonEmergency' not in evs


def test_force_healthcare_seeking(seed):
    """Check that the parameter 'force_any_symptom_to_lead_to_healthcare_seeking' causes any symptom onset to lead
    immediately to healthcare seeking, except those symptoms that are declared to not lead to any healthcare seeking
    with the flag `no_healthcareseeking_in_children` or `no_healthcareseeking_in_adults`. (TLO set it with the
    argument to the module.)"""

    def hsi_scheduled_following_symptom_onset(force_any_symptom_to_lead_to_healthcare_seeking,
                                              no_healthcareseeking_in_children=False,
                                              no_healthcareseeking_in_adults=False):
        disease = make_disease(Symptom(
            name='NonEmergencySymptom',
            odds_ratio_health_seeking_in_adults=(0.0001 if not no_healthcareseeking_in_adults else None),
            odds_ratio_health_seeking_in_children=(0.0001 if not no_healthcareseeking_in_children else None),
            no_healthcareseeking_in_adults=no_healthcareseeking_in_adults,
            no_healthcareseeking_in_children=no_healthcareseeking_in_children,
        ), who=[0])
        sim = make_sim(seed, disease, force=force_any_symptom_to_lead_to_healthcare_seeking, days=0)
        run_poll(sim)
        q = queued(sim)
        evs = q.loc[(q.person == 0) & (q.topen == 0), 'treatment_id'].to_list()
        return 'FirstAttendance_NonEmergency' in evs

    # A symptom that is unlikely to cause healthcare seeking usually, does cause healthcare seeking when "forced"
    assert not hsi_scheduled_following_symptom_onset(force_any_symptom_to_lead_to_healthcare_seeking=False)
    assert hsi_scheduled_following_symptom_onset(force_any_symptom_to_lead_to_healthcare_seeking=True)

    # A symptom that declares that it never cause healthcare seeking is not affected by the "force" argument.
    assert not hsi_scheduled_following_symptom_onset(False, True, True)
    assert not hsi_scheduled_following_symptom_onset(True, True, True)


def hsb_force(seed, argument=None, parameter=None) -> bool:
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    kwargs = {} if argument is None else dict(force_any_symptom_to_lead_to_healthcareseeking=argument)
    sim.register(demography.Demography(), symptommanager.SymptomManager(), healthsystem.HealthSystem(),
                 enhanced_lifestyle.Lifestyle(), healthseekingbehaviour.HealthSeekingBehaviour(**kwargs))
    if parameter is not None:
        sim.modules['HealthSeekingBehaviour'].parameters['force_any_symptom_to_lead_to_healthcareseeking'] = parameter
    sim.make_initial_population(n=100)
    sim.simulate(end_date=start_date)
    return sim.modules['HealthSeekingBehaviour'].force


def test_force_healthcare_seeking_control_of_behaviour_through_parameters_and_arguments(seed):
    """Check that behaviour of 'forced healthcare seeking' can be controlled via parameters. (The part with arguments
    is in test_force_healthcare_seeking_control_of_behaviour_through_arguments.)"""
    value_in_resourcefile = bool(read_pars(resourcefilepath / 'ResourceFile_HealthSeekingBehaviour.csv')[
        'force_any_symptom_to_lead_to_healthcareseeking'])

    # No specification with argument --> behaviour is as per the parameter value in the ResourceFile
    assert value_in_resourcefile == hsb_force(seed)
    assert False is hsb_force(seed), "Default behaviour in resourcefile should be 'False'"

    # Editing parameters --> behaviour is as per the edited parameters
    assert (not value_in_resourcefile) == hsb_force(seed, parameter=not value_in_resourcefile)


def test_force_healthcare_seeking_control_of_behaviour_through_arguments(seed):
    """The part of TLO's `test_force_healthcare_seeking_control_of_behaviour_through_parameters_and_arguments` with
    arguments: the argument over-writes the parameter."""
    assert True is hsb_force(seed, argument=True)
    assert True is hsb_force(seed, argument=True, parameter=False)


def test_same_day_healthcare_seeking_for_emergency_symptoms(seed, tmpdir):
    """Check that emergency symptoms cause the FirstGenericEmergency HSI to run on the same day."""
    date_symptom_is_imposed = Date(2010, 1, 3)
    disease = make_disease(Symptom.emergency('Symptom_that_does_cause_emergency_healthcare_seeking'), who=[0],
                           on=date_symptom_is_imposed)
    sim = make_sim(seed, disease, days=10)
    sim.run_simulation_to(to_date=sim.end_date)

    # Check that the 'HSI_GenericEmergencyFirstAppt' was the only HSI to occur, once, on the day of onset
    assert sim.hsis_run == [('HSI_GenericEmergencyFirstAppt', 0, (date_symptom_is_imposed - start_date).days)]
    assert counts_by_treatment_id(sim) == {'FirstAttendance_Emergency': 1}


def test_same_day_healthcare_seeking_when_using_force_healthcareseeking(seed, tmpdir):
    """Check that when using `force_healthcare_seeking` non-emergency symptoms cause the FirstGenericNonEmergency
    HSI to run on the same day."""
    date_symptom_is_imposed = Date(2010, 1, 3)
    disease = make_disease(Symptom(name='Symptom_that_does_not_cause_emergency_healthcare_seeking',
                                   odds_ratio_health_seeking_in_children=0.0001,
                                   odds_ratio_health_seeking_in_adults=0.0001), who=[0], on=date_symptom_is_imposed)
    sim = make_sim(seed, disease, days=10, force=True)
    sim.run_simulation_to(to_date=sim.end_date)

    assert sim.hsis_run == [('HSI_GenericNonEmergencyFirstAppt', 0, (date_symptom_is_imposed - start_date).days)]
    assert counts_by_treatment_id(sim) == {'FirstAttendance_NonEmergency': 1}


def test_everyone_seeks_care_for_symptom_with_high_odds_ratio_of_seeking_care(seed):
    """Check that a non-emergency symptom with a VERY high odds of healthcare seeking will cause everyone who has that
    symptom to seek care (a non-emergency first appointment)."""
    disease = make_disease(Symptom(name='NonEmergencySymptom', odds_ratio_health_seeking_in_adults=HIGH_ODDS_RATIO,
                                   odds_ratio_health_seeking_in_children=HIGH_ODDS_RATIO))
    sim = make_sim(seed, disease, n=1000, days=0, force=False)
    sm = sim.symptommanager
    alive = sim.people.alive.uids

    # Check that everyone has the symptom
    assert set(alive.tolist()) == set(sm.who_has('NonEmergencySymptom').tolist())

    # Check that the model of health-care seeking shows that the prob of seeking care is ~1.0
    hsb = sim.modules['HealthSeekingBehaviour']
    adult = sim.demography.age_years[alive] >= 15
    for group, uids in [('children', alive[~adult]), ('adults', alive[adult])]:
        odds = hsb.odds_of_seeking_care(uids, group, [s for s, sym in sm.symptoms.items()
                                                      if not sym.no_healthcareseeking[group]])
        assert np.allclose(1 / (1 + 1 / odds), 1.0, atol=0.001)

    # Check that all persons are scheduled for the generic HSI when the poll runs
    run_poll(sim)
    evs = events_for_each_person(sim)
    for _person_id in alive:
        assert 'FirstAttendance_NonEmergency' in list(evs.loc[[int(_person_id)]]), \
            f"No FirstAttendance_NonEmergency for {_person_id=}"


def test_care_seeking_from_symptoms_with_intermediate_level_of_care_seeking_and_emergency(seed):
    """Check that a symptom with an intermediate level of healthcare-seeking and intermediate probability of emergency
    care leads to some persons having no care, some having emergency care and some having non-emergency care."""
    disease = make_disease(Symptom(name='TestSymptom',
                                   odds_ratio_health_seeking_in_adults=1.0,
                                   odds_ratio_health_seeking_in_children=1.0,
                                   prob_seeks_emergency_appt_in_adults=0.5,
                                   prob_seeks_emergency_appt_in_children=0.5))
    sim = make_sim(seed, disease, n=1000, days=0, force=False)
    assert set(sim.people.alive.uids.tolist()) == set(sim.symptommanager.who_has('TestSymptom').tolist())

    run_poll(sim)
    evs = events_for_each_person(sim)

    assert evs.isnull().any()  # some people have no HSI
    assert 'FirstAttendance_NonEmergency' in evs.values
    assert 'FirstAttendance_Emergency' in evs.values
    assert not evs.index.has_duplicates  # no person has more than one appointment scheduled for them


def test_care_seeking_from_symptoms_with_different_levels_of_prob_emergency(seed):
    """Check that a symptom with a high degree of healthcare-seeking and probability of emergency care of p%, leads to
     all having some care, and p% having emergency care, and (1-p)% having non-emergency care."""

    def get_evs_generated_by_hcs_poll(prob_seeks_emergency_appt: float) -> pd.Series:
        disease = make_disease(Symptom(name='TestSymptom',
                                       odds_ratio_health_seeking_in_adults=HIGH_ODDS_RATIO,
                                       odds_ratio_health_seeking_in_children=HIGH_ODDS_RATIO,
                                       prob_seeks_emergency_appt_in_adults=prob_seeks_emergency_appt,
                                       prob_seeks_emergency_appt_in_children=prob_seeks_emergency_appt))
        sim = make_sim(seed, disease, n=1000, days=0, force=False)
        assert set(sim.people.alive.uids.tolist()) == set(sim.symptommanager.who_has('TestSymptom').tolist())
        run_poll(sim)
        return events_for_each_person(sim)

    for prob_seeks_emergency_appt in [0.0, 0.25, 0.5, 0.75, 1.0]:
        evs = get_evs_generated_by_hcs_poll(prob_seeks_emergency_appt=prob_seeks_emergency_appt)

        # - check that all people have exactly one HSI
        assert not evs.isnull().any()
        assert not evs.index.has_duplicates

        # - compare proportion of Emergency and Non-Emergency appointments to the expectation
        assert np.isclose((evs == 'FirstAttendance_Emergency').sum() / len(evs), prob_seeks_emergency_appt,
                          atol=0.02)
        assert np.isclose((evs == 'FirstAttendance_NonEmergency').sum() / len(evs), (1.0 - prob_seeks_emergency_appt),
                          atol=0.02)


def two_symptoms():
    return (Symptom(name='EmergencySymptom',
                    odds_ratio_health_seeking_in_adults=1.0,  # <--- intermediate degree of healthcare seeking
                    odds_ratio_health_seeking_in_children=1.0,
                    prob_seeks_emergency_appt_in_adults=0.5,  # <--- possibility of seeking emergency care
                    prob_seeks_emergency_appt_in_children=0.5),
            Symptom(name='NonEmergencySymptom',
                    odds_ratio_health_seeking_in_adults=1.0,
                    odds_ratio_health_seeking_in_children=1.0,
                    prob_seeks_emergency_appt_in_adults=0.0,  # <--- will not seek emergency care
                    prob_seeks_emergency_appt_in_children=0.0))


def test_persons_have_maximum_of_one_hsi_scheduled(seed):
    """Check that when persons have a mixture of symptoms, some emergency and some not, there is only one
    FirstAttendance appointment for them."""
    sim = make_sim(seed, make_disease(*two_symptoms()), n=1000, days=0, force=False)
    alive = set(sim.people.alive.uids.tolist())
    assert alive == set(sim.symptommanager.who_has('EmergencySymptom').tolist())
    assert alive == set(sim.symptommanager.who_has('NonEmergencySymptom').tolist())

    run_poll(sim)
    evs = events_for_each_person(sim)
    assert evs.notnull().any()
    assert not evs.index.has_duplicates


def test_non_emergency_first_appt_can_be_levels_0_1a_1b_2(seed):
    """Check that the parameter `prob_non_emergency_care_seeking_by_level` can control the facility_level at which
    non-emergency care is sought."""

    def get_events_scheduled_following_hcs_poll(prob_non_emergency_care_seeking_by_level):
        disease = make_disease(Symptom(name='NonEmergencySymptom',
                                       odds_ratio_health_seeking_in_adults=HIGH_ODDS_RATIO,
                                       odds_ratio_health_seeking_in_children=HIGH_ODDS_RATIO,
                                       prob_seeks_emergency_appt_in_adults=0.0,
                                       prob_seeks_emergency_appt_in_children=0.0))
        popsize = 1000
        sim = make_sim(seed, disease, n=popsize, days=0, force=False,
                       hsb_pars=dict(prob_non_emergency_care_seeking_by_level=prob_non_emergency_care_seeking_by_level))
        run_poll(sim)
        q = queued(sim)
        counts = Counter(q.loc[q.name == HSI_GenericNonEmergencyFirstAppt.__name__, 'level'])
        return {k: v / popsize for k, v in counts.items()}

    assert {'0': 1.0} == get_events_scheduled_following_hcs_poll([1.0, 0.0, 0.0, 0.0])
    assert {'1a': 1.0} == get_events_scheduled_following_hcs_poll([0.0, 1.0, 0.0, 0.0])
    # (level '1b' occurs at level labelled as '2' with merge of levels '1b & 2')
    assert {'2': 1.0} == get_events_scheduled_following_hcs_poll([0.0, 0.0, 1.0, 0.0])
    assert {'2': 1.0} == get_events_scheduled_following_hcs_poll([0.0, 0.0, 0.0, 1.0])

    # A mixture of 0 / 1a / (1b) / 2
    props = get_events_scheduled_following_hcs_poll([0.25, 0.25, 0.25, 0.25])
    assert ('0' in set(props.keys())) and ('1a' in set(props.keys())) and ('2' in set(props.keys()))
    assert all(np.array(list(props.values())) > 0)


def test_custom_function_is_equivalent_to_linear_model(seed):
    """Check that for persons with a mixture of symptoms, some emergency and some not, the linear model that predicts
    the health seeking behaviour for children and adults is equivalent to the healthseekingbehaviour custom function."""
    sim = make_sim(seed, make_disease(*two_symptoms()), n=1000, days=0, force=False)
    sm = sim.symptommanager
    hsb = sim.modules["HealthSeekingBehaviour"]
    p = hsb.parameters

    newly_symptomatic = sm.get_newly_onset()
    assert len(newly_symptomatic) > 0
    are_under_15 = sim.demography.age_years[newly_symptomatic] < 15

    def linear_model(subgroup, age_predictor, care_seeking_odds_ratios):
        return LinearModel(
            LinearModelType.LOGISTIC,
            p[f'baseline_odds_of_healthcareseeking_{subgroup}'],
            age_predictor,
            Predictor('li_urban').when(True, p[f'odds_ratio_{subgroup}_setting_urban']),
            Predictor('sex').when('F', p[f'odds_ratio_{subgroup}_sex_Female']),
            Predictor('region_of_residence', conditions_are_mutually_exclusive=True
                      ).when('Central', p[f'odds_ratio_{subgroup}_region_Central'])
            .when('Southern', p[f'odds_ratio_{subgroup}_region_Southern']),
            Predictor('li_wealth', conditions_are_mutually_exclusive=True
                      ).when(4, p[f'odds_ratio_{subgroup}_wealth_higher'])
            .when(5, p[f'odds_ratio_{subgroup}_wealth_higher']),
            *(Predictor(f'sy_{symptom}').when('>0', odds) for symptom, odds in care_seeking_odds_ratios.items())
        )

    for uids, subgroup_name, age_predictor in [
        (newly_symptomatic[are_under_15], 'children', Predictor('age_years').when('>=5', p['odds_ratio_children_age_5to14'])),
        (newly_symptomatic[~are_under_15], 'adults',
         Predictor('age_years', conditions_are_mutually_exclusive=True)
         .when('.between(35,59)', p['odds_ratio_adults_age_35to59']).when('>=60', p['odds_ratio_adults_age_60plus'])),
    ]:
        symptoms = [s for s, sym in sm.symptoms.items() if not sym.no_healthcareseeking[subgroup_name]]
        care_seeking_odds_ratios = {s: sm.symptoms[s].odds_ratio[subgroup_name] for s in symptoms}
        has_any = np.zeros(len(uids), dtype=bool)
        for s in symptoms:
            has_any |= sm.has(uids, s)
        uids = uids[has_any]
        assert len(uids) > 0

        will_seek_care_lm = linear_model(subgroup_name, age_predictor, care_seeking_odds_ratios).predict(uids, sim=sim)
        odds = hsb.odds_of_seeking_care(uids, subgroup_name, symptoms)
        will_seek_care_cf = 1 / (1 + 1 / odds)

        # assert that the linear model and custom model give the same results
        assert np.allclose(will_seek_care_lm, will_seek_care_cf)
