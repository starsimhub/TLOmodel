"""
Basic tests for the Diarrhoea Module
"""
from itertools import product

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.methods import (
    demography,
    diarrhoea,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    simplified_births,
    symptommanager,
)
from tlo.methods.diarrhoea import (
    DEHYDRATION,
    PATHOGENS,
    HSI_Diarrhoea_Treatment_Inpatient,
    HSI_Diarrhoea_Treatment_Outpatient,
)

start_date = Date(2010, 1, 1)


# --- TLO's helper functions (in tlo.methods.diarrhoea), which change the parameters

def increase_incidence_of_pathogens(diarrhoea_module):
    """Helper function to increase the incidence of pathogens and symptoms onset with Diarrhoea."""

    # Increase incidence of pathogens (such that almost certain to get at least one pathogen each year)
    for pathogen in PATHOGENS:
        diarrhoea_module.parameters[f"base_inc_rate_diarrhoea_by_{pathogen}"] = [0.95 / len(PATHOGENS)] * 3

    probs = pd.DataFrame([diarrhoea_module.parameters[f"base_inc_rate_diarrhoea_by_{pathogen}"] for pathogen in PATHOGENS])
    assert np.isclose(probs.sum(axis=0), 0.95).all()

    # Increase symptoms so that everyone gets symptoms:
    # (As in TLO, no parameter has these prefixes, so this does nothing)
    for param_name in list(diarrhoea_module.parameters):
        for prefix in ['proportion_AWD_by_', 'fever_by_', 'vomiting_by_', 'dehydration_by_']:
            if param_name.startswith(prefix):
                diarrhoea_module.parameters[param_name] = 1.0


def increase_risk_of_death(diarrhoea_module):
    """Helper function to increase death and make it dependent on dehydration and blood-in-diarrhoea that are cured by
     treatment"""
    p = diarrhoea_module.parameters
    p['case_fatality_rate_AWD'] = 0.0001
    p['rr_diarr_death_bloody'] = 1000
    p['rr_diarr_death_severe_dehydration'] = 1000
    p['rr_diarr_death_age24to59mo'] = 1.0
    p['rr_diarr_death_if_duration_longer_than_13_days'] = 1.0
    p['rr_diarr_death_untreated_HIV'] = 1.0
    p['rr_diarr_death_SAM'] = 1.0
    p['rr_diarr_death_alri'] = 1.0
    p['rr_diarr_death_cryptosporidium'] = 1.0
    p['rr_diarr_death_shigella'] = 1.0


def make_treatment_perfect(diarrhoea_module):
    """Apply perfect efficacy for treatments"""
    p = diarrhoea_module.parameters
    p['prob_WHOPlanC_cures_dehydration_if_severe_dehydration'] = 1.0
    p['prob_ORS_cures_dehydration_if_severe_dehydration'] = 1.0
    p['prob_ORS_cures_dehydration_if_non_severe_dehydration'] = 1.0
    p['prob_antibiotic_cures_dysentery'] = 1.0

    # Apply perfect assessment and referral
    p['prob_hospitalization_on_danger_signs'] = 1.0
    p['sensitivity_severe_dehydration_visual_inspection'] = 1.0
    p['specificity_severe_dehydration_visual_inspection'] = 1.0


# --- Helpers for the tests

def get_sim(seed, hs, log_dir=None, spurious_symptoms=None, force_care_seeking=None, health_burden=True, extra=()):
    log_config = dict(suppress_stdout=True)
    if log_dir is not None:
        log_config.update(filename='tmpfile', directory=log_dir, custom_levels={"tlo.methods.diarrhoea": logging.INFO})
    sim = Simulation(start_date=start_date, seed=seed, log_config=log_config)
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 enhanced_lifestyle.Lifestyle(),
                 hs,
                 symptommanager.SymptomManager(spurious_symptoms=spurious_symptoms),
                 healthseekingbehaviour.HealthSeekingBehaviour(force_any_symptom_to_lead_to_healthcareseeking=force_care_seeking),
                 *([healthburden.HealthBurden()] if health_burden else []),
                 diarrhoea.Diarrhoea(),
                 diarrhoea.DiarrhoeaPropertiesOfOtherModules(),
                 *extra,
                 )
    return sim


def get_combined_log(log_filepath):
    """Merge the logs for incident_case and end_of_episode to give a record of each incident case that has ended"""
    log = parse_log_file(log_filepath)['tlo.methods.diarrhoea']
    m = log['incident_case'][[
        'person_id',
        'age_years',
        'date',
        'date_of_outcome',
        'will_die'
    ]].merge(log['end_of_case'], left_on=['person_id', 'date'], right_on=['person_id', 'date_of_onset'], how='inner',
             suffixes=['_i', '_o'])
    # <-- merging is on person_id and date_of_onset of episode
    return m


def queued_hsis(sim, person):
    """ The HSIs in the health system's queue for this person """
    q = sim.healthsystem.queue
    q.flush()
    return [q.hsis[i][0] for i in q.hsi[q.uids == person]]


def set_episode(sim, person, dehydration='severe', type='bloody', will_die=True):
    """ Make the person a child (aged 2) in an episode of diarrhoea (shigella), lasting 20 days, from today """
    m = sim.diarrhoea
    today = sim.ti
    sim.demography.age_years[person] = 2
    sim.people.age[person] = 2.0
    m.gi_has_diarrhoea[person] = True
    m.gi_pathogen[person] = 'shigella'
    m.gi_type[person] = type
    m.gi_dehydration[person] = dehydration
    m.persistent_diarrhoea_status[person] = True
    m.gi_date_of_onset[person] = today
    m.gi_date_end_of_last_episode[person] = today + 20
    m.gi_scheduled_date_recovery[person] = np.nan if will_die else today + 10
    m.gi_scheduled_date_death[person] = today + 2 if will_die else np.nan
    m.gi_treatment_date[person] = np.nan


@pytest.mark.slow
def test_basic_run_of_diarrhoea_module_with_default_params(tmpdir, seed):
    """Check that the module run and that properties are maintained correctly, using health system and default
    parameters"""
    end_date = Date(2010, 12, 31)
    popsize = 1000

    sim = get_sim(seed, healthsystem.HealthSystem(disable_and_reject_all=True), log_dir=tmpdir)
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    # Get combined log and check its content as are expected
    m = get_combined_log(sim.log_filepath)
    assert len(m)
    assert (m.loc[m.will_die].outcome == 'death').all()
    assert (m.loc[~m.will_die].outcome == 'recovery').all()
    assert not (m.outcome == 'cure').any()
    assert (m['date_of_outcome'] == m['date_o']).all()


@pytest.mark.slow
def test_basic_run_of_diarrhoea_module_with_zero_incidence(seed):
    """Run with zero incidence and check for no cases or deaths"""
    end_date = Date(2015, 12, 31)
    popsize = 1000

    sim = get_sim(seed, healthsystem.HealthSystem(disable=True))

    # **Zero-out incidence**:
    for param_name in list(sim.modules['Diarrhoea'].parameters.keys()):
        if param_name.startswith('base_inc_rate_diarrhoea_by_'):
            sim.modules['Diarrhoea'].parameters[param_name] = \
                [0.0 * v for v in sim.modules['Diarrhoea'].parameters[param_name]]

        # Increase symptoms (to be consistent with other checks): (as in TLO, no parameter has these prefixes)
        for prefix in ['proportion_AWD_by_', 'fever_by_', 'vomiting_by_', 'dehydration_by_']:
            if param_name.startswith(prefix):
                sim.modules['Diarrhoea'].parameters[param_name] = 1.0

    # Increase death (to be consistent with other checks):
    increase_risk_of_death(sim.modules['Diarrhoea'])

    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    # Check for zero-level of diarrhoea
    df = sim.population.props
    assert 0 == df.loc[df.is_alive].gi_has_diarrhoea.sum()
    assert pd.isnull(df.loc[df.is_alive, 'gi_date_end_of_last_episode']).all()

    # Check for zero level of death
    assert not df.loc[~df.is_alive & ~pd.isnull(df.date_of_birth), 'cause_of_death'].astype(str).str.startswith('Diarrhoea').any()


@pytest.mark.slow
def test_basic_run_of_diarrhoea_module_with_high_incidence_and_zero_death(tmpdir, seed):
    """Check that there are incident cases, and that everyone recovers naturally"""
    end_date = Date(2010, 12, 31)
    popsize = 1000

    sim = get_sim(seed, healthsystem.HealthSystem(disable_and_reject_all=True), log_dir=tmpdir)

    # Increase incidence of pathogens:
    increase_incidence_of_pathogens(sim.modules['Diarrhoea'])

    # Make risk of death 0%:
    sim.modules['Diarrhoea'].parameters['case_fatality_rate_AWD'] = 0.0

    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    # Check for non-zero-level of diarrhoea
    df = sim.population.props
    assert pd.notnull(df.loc[df.is_alive, 'gi_date_end_of_last_episode']).any()

    # Check for zero level of death
    assert not df.cause_of_death.loc[~df.is_alive].astype(str).str.startswith('Diarrhoea').any()

    # Examine the log to check that logged outcomes are consistent with the expectations when case is onset and that
    # everyone recovered.
    m = get_combined_log(sim.log_filepath)
    assert not m.will_die.any()
    assert (m.outcome == 'recovery').all()
    assert (m['date_of_outcome'] == m['date_o']).all()


@pytest.mark.slow
def test_basic_run_of_diarrhoea_module_with_high_incidence_and_high_death_and_no_treatment(tmpdir, seed):
    """Check that there are incident cases, treatments and deaths occurring correctly"""
    end_date = Date(2010, 12, 31)
    popsize = 1000

    sim = get_sim(seed, healthsystem.HealthSystem(disable_and_reject_all=True), log_dir=tmpdir)

    # Increase incidence of pathogens:
    increase_incidence_of_pathogens(sim.modules['Diarrhoea'])

    # Increase death:
    increase_risk_of_death(sim.modules['Diarrhoea'])

    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)

    # Check for non-zero-level of diarrhoea
    df = sim.population.props
    assert pd.notnull(df.loc[df.is_alive, 'gi_date_end_of_last_episode']).any()

    # Check for non-zero level of death
    assert df.cause_of_death.loc[~df.is_alive].astype(str).str.startswith('Diarrhoea').any()

    # Check that those with a gi_last_diarrhoea_death_date in the past, are now dead
    # NB. Cannot guarantee that all will have a cause of death that is Diarrhoea, because OtherDeathPoll can also
    #  cause deaths.
    gi_death_date_in_past = ~pd.isnull(df.gi_scheduled_date_death) & (df.gi_scheduled_date_death < sim.date)
    assert 0 < gi_death_date_in_past.sum()
    assert not df.loc[gi_death_date_in_past, 'is_alive'].any()

    # Examine the log to check that logged outcomes are consistent with the expectations when case is onset
    m = get_combined_log(sim.log_filepath)
    assert (m.loc[m.will_die].outcome == 'death').all()
    assert (m.loc[~m.will_die].outcome == 'recovery').all()
    assert not (m.outcome == 'cure').any()
    assert (m['date_of_outcome'] == m['date_o']).all()


@pytest.mark.slow
def test_basic_run_of_diarrhoea_module_with_high_incidence_and_high_death_and_with_perfect_treatment(tmpdir, seed):
    """Run with high incidence and perfect treatment, with and without spurious symptoms of diarrhoea being generated"""

    def run(spurious_symptoms):
        # Run with everyone getting symptoms and seeking care and perfect treatment efficacy:
        # Check that everyone is cured and no deaths;
        end_date = Date(2010, 12, 31)  # reduce run time because with spurious_symptoms=True, things get slow
        popsize = 1000

        sim = get_sim(seed, healthsystem.HealthSystem(disable=True, cons_availability='all'), log_dir=tmpdir,
                      spurious_symptoms=spurious_symptoms, force_care_seeking=True, health_burden=False)

        # Edit rate of spurious symptoms to be limited to additional cases of diarrhoea:
        sp_symps = sim.modules['SymptomManager'].generic
        cols = ['prob_spurious_occurrence_in_adults_per_day', 'prob_spurious_occurrence_in_children_per_day']
        sp_symps[cols] = 0.0
        sp_symps.loc['diarrhoea', cols] = 5.0 / 1000

        # Increase incidence of pathogens:
        increase_incidence_of_pathogens(sim.modules['Diarrhoea'])

        # Increase risk of death (and make it depend only on blood-in-diarrhoea and dehydration)
        increase_risk_of_death(sim.modules['Diarrhoea'])

        # Make treatment perfect
        make_treatment_perfect(sim.modules['Diarrhoea'])

        # Make long duration so as to allow time for healthcare seeking
        for pathogen in PATHOGENS:
            sim.modules['Diarrhoea'].parameters[f"prob_prolonged_diarr_{pathogen}"] = 1.0

        sim.make_initial_population(n=popsize)
        sim.simulate(end_date=end_date)

        # Check for non-zero-level of diarrhoea
        df = sim.population.props
        assert pd.notnull(df.loc[df.is_alive, 'gi_date_end_of_last_episode']).any()

        # check that there have not been any deaths caused by Diarrhoea
        assert not df.cause_of_death.loc[~df.is_alive].astype(str).str.startswith('Diarrhoea').any()

        # open the logs to check that no one died and that there are many cures
        # (there is not a cure in the instance that the natural recovery happens first).
        m = get_combined_log(sim.log_filepath)
        assert m.loc[~m.will_die].outcome.isin(['recovery', 'cure']).all()
        assert (m.loc[m.will_die].outcome == 'cure').all()
        assert not (m.outcome == 'death').any()

    # # run without spurious symptoms
    run(spurious_symptoms=False)

    # run with spurious symptoms
    run(spurious_symptoms=True)


def sim_for_first_appt(seed, sensitivity):
    popsize = 200  # smallest population size that works
    sim = get_sim(seed, healthsystem.HealthSystem(disable=False, cons_availability='all'), force_care_seeking=True)

    # Make DxTest for danger signs perfect (or not functional):
    sim.modules['Diarrhoea'].parameters['sensitivity_severe_dehydration_visual_inspection'] = sensitivity
    sim.modules['Diarrhoea'].parameters['specificity_severe_dehydration_visual_inspection'] = sensitivity

    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    return sim


def first_appt(sim, person):
    """ The generic first appointment's call to Diarrhoea, for one person, with an empty queue of HSIs before it """
    sim.healthsystem.queue = healthsystem.Queue()
    sim.diarrhoea.do_at_generic_first_appt(person, sim.healthseekingbehaviour.non_emergency)
    return queued_hsis(sim, int(person[0]))


def test_do_when_presentation_with_diarrhoea_severe_dehydration(seed):
    """Check that when someone presents with diarrhoea and severe dehydration, the correct HSI is created"""
    sim = sim_for_first_appt(seed, sensitivity=1.0)

    # Set that person_id=0 is a child with bloody diarrhoea and severe dehydration
    person = ss.uids([0])
    set_episode(sim, person, dehydration='severe')
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', sim.diarrhoea)

    sim.modules['Diarrhoea'].parameters['prob_hospitalization_on_danger_signs'] = 1.0
    evs = first_appt(sim, person)
    assert 1 == len(evs)
    assert isinstance(evs[0], HSI_Diarrhoea_Treatment_Inpatient)

    # 2) If DxTest of danger signs perfect but 0% chance of referral --> Inpatient HSI should not be created
    sim.modules['Diarrhoea'].parameters['prob_hospitalization_on_danger_signs'] = 0.0
    evs = first_appt(sim, person)
    assert 1 == len(evs)
    assert isinstance(evs[0], HSI_Diarrhoea_Treatment_Outpatient)


def test_do_when_presentation_with_diarrhoea_severe_dehydration_dxtest_notfunctional(seed):
    """Check that when someone presents with diarrhoea and severe dehydration but the DxTest for danger signs
    is not functional (0% sensitivity, 0% specificity) that an Outpatient appointment is created"""
    sim = sim_for_first_appt(seed, sensitivity=0.0)

    # Set that person_id=0 is a child with bloody diarrhoea and severe dehydration
    person = ss.uids([0])
    set_episode(sim, person, dehydration='severe')
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', sim.diarrhoea)

    # Only an out-patient appointment should be created as the DxTest for danger signs is not functional.
    sim.modules['Diarrhoea'].parameters['prob_hospitalization_on_danger_signs'] = 0.0
    evs = first_appt(sim, person)
    assert 1 == len(evs)
    assert isinstance(evs[0], HSI_Diarrhoea_Treatment_Outpatient)


def test_do_when_presentation_with_diarrhoea_non_severe_dehydration(seed):
    """Check that when someone presents with diarrhoea and non-severe dehydration, the out-patient HSI is created"""
    sim = sim_for_first_appt(seed, sensitivity=1.0)

    # Set that person_id=0 is a child with bloody diarrhoea and 'some' dehydration
    person = ss.uids([0])
    set_episode(sim, person, dehydration='some')
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', sim.diarrhoea)

    # 1) Outpatient HSI should be created
    evs = first_appt(sim, person)
    assert 1 == len(evs)
    assert isinstance(evs[0], HSI_Diarrhoea_Treatment_Outpatient)


def test_run_each_of_the_HSI(seed):
    """Check that HSI specified can be run correctly"""
    popsize = 200  # smallest population size that works
    sim = get_sim(seed, healthsystem.HealthSystem(disable=False, cons_availability='all'), force_care_seeking=True)
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    person = ss.uids([0])
    m = sim.diarrhoea

    # The Out-patient HSI
    m.outpatient.apply(person, np.zeros(1, dtype=int))

    # The In-patient HSI
    m.inpatient.apply(person, np.zeros(1, dtype=int))


def test_does_treatment_prevent_death(seed):
    """Check that the chance that treatment prevents death (1 - risk after treatment / risk before) is as expected.
    (TLO's helper `does_treatment_prevent_death()` draws against that chance; in this port it is part of do_treatment(),
    from the risk of death, prob_death(), which this checks)"""
    popsize = 1000
    sim = get_sim(seed, healthsystem.HealthSystem(disable=True))

    # Increase incidence and risk of death in Diarrhoea episodes
    increase_risk_of_death(sim.modules['Diarrhoea'])
    make_treatment_perfect(sim.modules['Diarrhoea'])

    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    m = sim.diarrhoea

    def prob_treatment_prevents_death(bloody, dehydration):
        """ The chance for a child aged 2 with shigella, (bloody before, after), (dehydration before, after) """
        args = dict(path=np.array([PATHOGENS.index('shigella')]), long=np.array([False]), age=np.array([2.0]),
                    alri=np.array([False]), hiv=np.array([False]), sam=np.array([True]))
        before = m.prob_death(bloody=np.array([bloody[0]]), dehydration=np.array([DEHYDRATION.index(dehydration[0])]), **args)[0]
        after = m.prob_death(bloody=np.array([bloody[1]]), dehydration=np.array([DEHYDRATION.index(dehydration[1])]), **args)[0]
        return 1.0 - after / before if before else 1.0

    # Never if there is no change in characteristics
    assert 0.0 == prob_treatment_prevents_death(bloody=(True, True), dehydration=('severe', 'severe'))

    # Some of the time if there a improvement in dehydration (severe --> none)
    assert 0.0 < prob_treatment_prevents_death(bloody=(False, False), dehydration=('severe', 'none'))

    # Some of the time if there a improvement in type (bloody --> watery)
    assert 0.0 < prob_treatment_prevents_death(bloody=(True, False), dehydration=('none', 'none'))

    # All of the time if there a improvement in type (bloody --> watery) and dehydration
    assert 1.0 == prob_treatment_prevents_death(bloody=(True, False), dehydration=('severe', 'none'))


def sim_for_treatment(seed, cons_availability, perfect=True):
    popsize = 200  # smallest population size that works
    sim = get_sim(seed, healthsystem.HealthSystem(disable=False, cons_availability=cons_availability), force_care_seeking=True)
    if perfect:
        increase_risk_of_death(sim.modules['Diarrhoea'])
        make_treatment_perfect(sim.modules['Diarrhoea'])
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    return sim


def test_do_treatment_for_those_that_will_die_if_consumables_available(seed):
    """Check that when someone who will die and is provided with treatment, that the death is prevented."""
    sim = sim_for_treatment(seed, 'all')
    m = sim.diarrhoea

    # Set that person_id=0 is a child with bloody diarrhoea and severe dehydration:
    person = ss.uids([0])
    set_episode(sim, person, dehydration='severe')
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', m)

    # Run 'do_treatment' from an in-patient HSI.
    m.do_treatment(person, m.inpatient)

    # Check that death is cancelled
    assert np.isnan(m.gi_scheduled_date_death[person][0])

    # Check that cure event is scheduled
    assert m.ti_cure[person][0] > sim.ti

    # Check that treatment is recorded to have occurred
    assert not np.isnan(m.gi_treatment_date[person][0])


def test_do_treatment_for_those_that_will_die_if_consumables_not_available(seed):
    """Check that when someone who will die and is provided with treatment, but that consumables are not available,
    that the death is not prevented"""
    sim = sim_for_treatment(seed, 'none')
    m = sim.diarrhoea

    # Set that person_id=0 is a child with bloody diarrhoea and severe dehydration:
    person = ss.uids([0])
    set_episode(sim, person, dehydration='severe')
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', m)

    # Run 'do_treatment' from an in-patient HSI.
    m.do_treatment(person, m.inpatient)

    # Check that death is not cancelled
    assert not np.isnan(m.gi_scheduled_date_death[person][0])

    # Check that no cure event is scheduled
    assert np.isnan(m.ti_cure[person][0])

    # Check that treatment is recorded to have occurred
    assert not np.isnan(m.gi_treatment_date[person][0])


def test_do_treatment_for_those_that_will_not_die(seed):
    """Check that when someone who will not die and is provided with treatment and gets zinc, that the date of cure is
    brought forward"""
    sim = sim_for_treatment(seed, 'all', perfect=False)
    m = sim.diarrhoea

    # Set that person_id=0 is a child with watery diarrhoea and 'some' dehydration:
    person = ss.uids([0])
    set_episode(sim, person, dehydration='some', type='watery', will_die=False)
    scheduled_date_recovery = m.gi_scheduled_date_recovery[person][0]
    sim.symptommanager.change_symptom(person, 'diarrhoea', '+', m)

    # Run 'do_treatment' from an out-patient HSI.
    m.do_treatment(person, m.outpatient)

    # check that a Cure Event is scheduled for earlier
    cure_day = m.ti_cure[person][0]
    assert cure_day == scheduled_date_recovery - sim.modules['Diarrhoea'].parameters['number_of_days_reduced_duration_with_zinc']

    #  Run to the Cure Event and check episode is ended.
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(cure_day) + 1))
    assert not m.gi_has_diarrhoea[person][0]

    # Check that a recovery event occurring later has no effect and does not error.
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(scheduled_date_recovery) + 1))
    assert not m.gi_has_diarrhoea[person][0]


def test_effect_of_vaccine(seed):
    """Check that if the vaccine is perfect, no one infected with rotavirus and who has the vaccine gets severe
     dehydration."""
    popsize = 200
    sim = get_sim(seed, healthsystem.HealthSystem(disable_and_reject_all=True))
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    m = sim.diarrhoea
    alive = sim.people.alive.uids

    def get_dehydration(pathogen, va_rota_all_doses, age_years):
        """ The dehydration of new episodes of a pathogen, for everyone (as children of this age), from TLO's
        DiarrhoeaIncidentCase (TLO's test drew 100 from its helper `get_dehydration()`) """
        m.gi_has_diarrhoea[alive] = False
        sim.demography.age_years[alive] = age_years
        sim.people.age[alive] = age_years + 0.5
        sim.diarrhoeapropertiesofothermodules.va_rota_all_doses[alive] = va_rota_all_doses
        m.ti_onset[alive] = sim.ti
        m.ti_onset_pathogen[alive] = PATHOGENS.index(pathogen)
        m.onsets()
        return list(m.gi_dehydration.labels(alive))

    # increase probability to ensure at least one case of severe dehydration when vaccine is imperfect
    sim.modules['Diarrhoea'].parameters['prob_dehydration_by_rotavirus'] = 1.0
    sim.modules['Diarrhoea'].parameters['prob_dehydration_by_shigella'] = 1.0

    # 1) Make effect of vaccine perfect
    sim.modules['Diarrhoea'].parameters['rr_severe_dehydration_due_to_rotavirus_with_R1_under1yo'] = 0.0
    sim.modules['Diarrhoea'].parameters['rr_severe_dehydration_due_to_rotavirus_with_R1_over1yo'] = 0.0

    # Check that if person has vaccine and is infected with rotavirus, there is never severe dehydration...
    assert 'severe' not in get_dehydration(pathogen='rotavirus', va_rota_all_doses=True, age_years=1)
    assert 'severe' not in get_dehydration(pathogen='rotavirus', va_rota_all_doses=True, age_years=4)

    # ... but if no vaccine or infected with another pathogen, then sometimes it is severe dehydration.
    assert 'severe' in get_dehydration(pathogen='rotavirus', va_rota_all_doses=False, age_years=1)
    assert 'severe' in get_dehydration(pathogen='shigella', va_rota_all_doses=True, age_years=1)

    # 2) Make effect of vaccine imperfect
    sim.modules['Diarrhoea'].parameters['rr_severe_dehydration_due_to_rotavirus_with_R1_under1yo'] = 0.5
    sim.modules['Diarrhoea'].parameters['rr_severe_dehydration_due_to_rotavirus_with_R1_over1yo'] = 0.5

    # Check that if the vaccine is imperfect and the person is infected with rotavirus, then there sometimes is severe
    # dehydration.
    assert 'severe' in get_dehydration(pathogen='rotavirus', va_rota_all_doses=True, age_years=1)
    assert 'severe' in get_dehydration(pathogen='rotavirus', va_rota_all_doses=True, age_years=2)


def test_check_perfect_treatment_leads_to_zero_risk_of_death(seed):
    """Check that for any permutation of condition, if the treatment is successful, then it prevents death
    (that is, with the blood in diarrhoea and the dehydration removed, the risk of death is zero, so that treatment
    blocks a death with a chance of 1 - 0 / risk before)"""
    popsize = 200
    sim = get_sim(seed, healthsystem.HealthSystem(disable_and_reject_all=True))
    sim.make_initial_population(n=popsize)
    sim.initialise(end_date=start_date + pd.DateOffset(months=1))
    m = sim.diarrhoea

    combos = np.array(list(product(
        range(len(PATHOGENS)),
        [False, True],  # bloody before treatment
        [False, True],  # duration longer than 13 days
        range(3),  # dehydration before treatment
        range(0, 4, 1),  # age
        [False, True],  # current ALRI
        [False, True],  # untreated HIV
        [False, True],  # SAM
    )))
    path, bloody, long, dehydration, age, alri, hiv, sam = combos.T
    args = dict(path=path, long=long.astype(bool), age=age.astype(float), alri=alri.astype(bool), hiv=hiv.astype(bool), sam=sam.astype(bool))
    before = m.prob_death(bloody=bloody.astype(bool), dehydration=dehydration, **args)
    # successful treatment removes blood in diarrhoea and dehydration
    after = m.prob_death(bloody=np.zeros(len(path), dtype=bool), dehydration=np.zeros(len(path), dtype=int), **args)
    prob_blocks = np.where(before != 0, 1.0 - after / np.where(before != 0, before, 1.0), 1.0)
    assert (prob_blocks == 1.0).all(), "Perfect treatment does not prevent death"


class EveryoneGetsDiarrhoea(Module):
    """Dummy module that will cause everyone to have diarrhoea from the first day of the simulation"""
    INIT_DEPENDENCIES = {'Diarrhoea'}

    def __init__(self, name=None, **kwargs):
        super().__init__(name=name)
        self.rng_pathogen = ss.randint(0, len(PATHOGENS), name='dummy_pathogen')

    def init_post(self):
        super().init_post()
        m = self.sim.diarrhoea
        alive = self.sim.people.alive.uids
        m.ti_onset[alive] = 0
        m.ti_onset_pathogen[alive] = self.rng_pathogen.rvs(alive)


@pytest.mark.slow
def test_zero_deaths_when_perfect_treatment(seed):
    """Check that there are no deaths when treatment is perfect and there is perfect healthcare seeking, and no
    healthcare constraints."""

    def get_number_of_deaths_from_cohort_of_children_with_diarrhoea(
        force_any_symptom_to_lead_to_healthcareseeking,
        do_make_treatment_perfect,
        do_increase_risk_of_death=True,
    ) -> int:
        """Run a cohort of children all with newly onset diarrhoea and return number of them that die from diarrhoea."""
        popsize = 10_000
        sim = get_sim(seed, healthsystem.HealthSystem(disable=True, cons_availability='all'), health_burden=False,
                      force_care_seeking=force_any_symptom_to_lead_to_healthcareseeking, extra=[EveryoneGetsDiarrhoea()])

        # Make entire population under five years old
        sim.modules['Demography'].parameters['max_age_initial'] = 5

        # Set high risk of death and perfect treatment
        if do_increase_risk_of_death:
            increase_risk_of_death(sim.modules['Diarrhoea'])

        if do_make_treatment_perfect:
            make_treatment_perfect(sim.modules['Diarrhoea'])

        sim.make_initial_population(n=popsize)
        sim.simulate(end_date=start_date + pd.DateOffset(months=3))

        df = sim.population.props

        # Return number of children who have died with a cause of Diarrhoea
        died_of_diarrhoea = df.loc[~df.is_alive & df['cause_of_death'].astype(str).str.startswith('Diarrhoea')].index
        return len(died_of_diarrhoea)

    # Some deaths with imperfect treatment and default healthcare seeking
    assert 0 < get_number_of_deaths_from_cohort_of_children_with_diarrhoea(
        force_any_symptom_to_lead_to_healthcareseeking=False,
        do_make_treatment_perfect=False,
    )

    # Some deaths with imperfect treatment and perfect healthcare seeking
    assert 0 < get_number_of_deaths_from_cohort_of_children_with_diarrhoea(
        force_any_symptom_to_lead_to_healthcareseeking=True,
        do_make_treatment_perfect=False,
    )

    # No deaths with perfect healthcare seeking and perfect treatment
    assert 0 == get_number_of_deaths_from_cohort_of_children_with_diarrhoea(
        force_any_symptom_to_lead_to_healthcareseeking=True,
        do_make_treatment_perfect=True,
    )
