"""Test file for the COPD module."""
import numpy as np
import pytest
import starsim as ss

from tlo import DAYS_IN_YEAR, Date, Simulation
from tlo.analysis.utils import parse_log_file, unflatten_flattened_multi_index_in_logging
from tlo.methods import (
    copd,
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    simplified_births,
    symptommanager,
)
from tlo.methods.copd import HSI_Copd_InhalerDispensation, HSI_Copd_TreatmentOnSevereExacerbation
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt, HSI_GenericNonEmergencyFirstAppt

start_date = Date(2010, 1, 1)
end_date = Date(2010, 2, 1)


def modules():
    return [demography.Demography(),
            simplified_births.SimplifiedBirths(),
            enhanced_lifestyle.Lifestyle(),
            healthsystem.HealthSystem(disable=False, cons_availability='all'),
            symptommanager.SymptomManager(),
            healthseekingbehaviour.HealthSeekingBehaviour(  # force symptoms to lead to health care seeking:
                force_any_symptom_to_lead_to_healthcareseeking=True),
            healthburden.HealthBurden(),
            copd.Copd(),
            ]


@pytest.mark.slow
def test_basic_run(tmpdir, seed):
    """Run the simulation with the Copd module and read the log from the Copd module."""

    popsize = 1000
    sim = Simulation(
        start_date=start_date,
        seed=seed,
        log_config={
            'filename': 'bed_days',
            'directory': tmpdir,
            'suppress_stdout': True,
        },
    )

    sim.register(*modules())
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=Date(2030, 1, 1))  # Long run
    log = parse_log_file(sim.log_filepath)['tlo.methods.copd']

    # Unpack logged prevalence
    log_prev_copd = log['copd_prevalence']

    def unflatten(date):
        select_record = lambda df, _date: df.loc[df['date'] == _date].drop(columns=['date'])  # noqa: E731
        return unflatten_flattened_multi_index_in_logging(select_record(log_prev_copd, date)).iloc[0].T.unstack()

    prev = unflatten(log_prev_copd['date'].iloc[-1])
    assert prev.values.sum() > 0


def get_simulation(pop_size, seed=0):
    """ Return a simulation object, initialised on its first day (nothing has run yet)

    :param pop_size: total number of individuals at the start of simulation """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(*modules())
    sim.make_initial_population(n=pop_size)
    sim.initialise(end_date=end_date)
    return sim


def set_age(sim, uids, years):
    """ Make these people these ages (in whole years) today """
    dem = sim.modules['Demography']
    dem.date_of_birth[uids] = sim.ti - np.asarray(years) * DAYS_IN_YEAR - 1
    dem.update_ages(uids)


def queued(sim, person_id):
    """ The HSIs waiting to run for a person, as (HSI, facility level, info) (TLO's `find_events_for_person()`) """
    q = sim.modules['HealthSystem'].queue.flush()
    rows = q.uids == person_id
    return [(q.hsis[code][0], q.hsis[code][1], info) for code, info in zip(q.hsi[rows], q.info[rows])]


def run_hsi(sim, person_id, hsi_type):
    """ Run, for a person, the HSI of a type waiting for them (TLO's `hsi_event.run()`) """
    hsi, _, info = [x for x in queued(sim, person_id) if isinstance(x[0], hsi_type)][0]
    hsi.apply(ss.uids([person_id]), np.array([info]))


def test_ch_lungfunction(seed):
    """ test everyone ends up in lung function category 6 if high progression rate is set """
    sim = get_simulation(10, seed)
    copd_module = sim.modules['Copd']
    uids = sim.people.alive.uids

    # make all individuals qualify for progressing to the next lung function
    copd_module.ch_lungfunction[uids] = 0
    set_age(sim, uids, np.random.default_rng(seed % 2**32).choice(range(20, 50), len(uids)))

    # check they're all eligible to progress to the next lung function
    assert (sim.modules['Demography'].age_years[uids] >= copd_module.parameters['min_age_lung_function_assessment']).all()

    # set probability of progressing to next lung function to 1. This will ensure everyone progresses
    # to the next lung function
    copd_module.parameters['prob_progress_to_next_cat'] = 1.0
    copd_module.parameters['rel_risk_progress_per_higher_cat'] = 1.0

    # Run the poll (which progresses lung function) six times and ensure all individuals have progressed to the highest
    # lung function (6)
    for _ in range(6):
        copd_module.poll()
    assert (copd_module.ch_lungfunction[uids] == 6).all()


def test_exacerbations(seed):
    """ test copd exacerbations. Zero risk of exacerbation should lead to no exacerbation scheduled and higher
    risk of exacerbation should lead to exacerbations (moderate and severe) scheduled """
    sim = get_simulation(1, seed)
    copd_module = sim.modules['Copd']
    person = ss.uids([0])

    # 1)--------------- NO RISK OF EXACERBATION DUE TO NON-ELIGIBILITY
    # reset age to <15 and lung function to 0
    set_age(sim, person, 10)
    copd_module.ch_lungfunction[person] = 0

    # run the copd poll and confirm no exacerbation has been scheduled for the person
    copd_module.poll()
    assert np.isnan(copd_module.ti_moderate_exacerbation[person]).all()
    assert np.isnan(copd_module.ti_severe_exacerbation[person]).all()

    # 2)----------  HIGH RISK EXACERBATION
    # reset age to >15 and lung function to 6
    set_age(sim, person, 20)
    copd_module.ch_lungfunction[person] = 6

    # set severe and moderate exacerbation probability to maximum(1). This ensures all exacerbations are scheduled
    copd_module.parameters['prob_mod_exacerb'][6] = 1.0
    copd_module.parameters['prob_sev_exacerb'][6] = 1.0

    copd_module.poll()

    # confirm both a moderate and a severe exacerbation have been scheduled
    assert not np.isnan(copd_module.ti_moderate_exacerbation[person]).any()
    assert not np.isnan(copd_module.ti_severe_exacerbation[person]).any()


def check_inhaler_at_first_appointment(seed, service_availability):
    """ Run a first appointment for someone breathless, with only these services; returns whether they got an inhaler """
    sim = get_simulation(10, seed)
    hs = sim.modules['HealthSystem']
    module = sim.modules['Copd']
    person = ss.uids([0])
    set_age(sim, person, module.parameters['min_age_first_appt'] + 1)
    module.ch_has_inhaler[person] = False
    hs.service_availability = service_availability

    sim.modules['SymptomManager'].change_symptom(person, 'breathless_moderate', '+', module)
    hs.schedule(sim.modules['HealthSeekingBehaviour'].non_emergency, person, topen=sim.ti)
    assert not module.ch_has_inhaler[person].any()

    sim.run_simulation_to(to_date=Date(2010, 1, 3))  # The first appointment, and what it schedules
    return module.ch_has_inhaler[person].all()


def test_inhaler_dispensation_at_first_appointment(seed):
    """First attendance provides an inhaler when COPD treatment is allowed."""
    assert check_inhaler_at_first_appointment(seed, ['FirstAttendance_NonEmergency', 'Copd_Treatment'])

    # Check that if Copd_Treatment is not available, the individual does not
    # receive an inhaler i.e. inhaler is not dispensed in First appointment
    assert not check_inhaler_at_first_appointment(seed, ['FirstAttendance_NonEmergency'])


def test_moderate_exacerbation(seed):
    """ test moderate exacerbation leads to;
          i) moderate symptoms
         ii) non-emergency care seeking
        iii) getting inhaler """

    sim = get_simulation(1, seed)
    copd_module = sim.modules['Copd']
    sm = sim.modules['SymptomManager']
    person_id = 0
    person = ss.uids([person_id])

    # reset individual properties. An individual should be alive and without an inhaler
    set_age(sim, person, 20)
    copd_module.ch_has_inhaler[person] = False

    # check individuals do not have symptoms before an event is run
    assert not sm.has(person, 'breathless_moderate').any()

    # run a moderate exacerbation for the individual and confirm they now have a
    # non-emergency symptom(breathless moderate)
    copd_module.ti_moderate_exacerbation[person] = sim.ti
    copd_module.do_events()
    assert sm.has(person, 'breathless_moderate').all()

    # Run health seeking behavior and check non-emergency care is sought
    sim.modules['HealthSeekingBehaviour']._day()
    assert isinstance(queued(sim, person_id)[0][0], HSI_GenericNonEmergencyFirstAppt)

    # check an individual has no inhaler before the first appointment
    assert not copd_module.ch_has_inhaler[person].any()

    # Run the first appointment
    run_hsi(sim, person_id, HSI_GenericNonEmergencyFirstAppt)

    # Moderate symptoms must not schedule severe-exacerbation treatment.
    for hsi, _, _ in queued(sim, person_id):
        assert not isinstance(hsi, HSI_Copd_TreatmentOnSevereExacerbation)

    # Triage schedules dispensing; the inhaler is provided only when that HSI runs.
    assert not copd_module.ch_has_inhaler[person].any()
    assert len([x for x in queued(sim, person_id) if isinstance(x[0], HSI_Copd_InhalerDispensation)]) == 1
    run_hsi(sim, person_id, HSI_Copd_InhalerDispensation)
    assert copd_module.ch_has_inhaler[person].all()


def test_severe_exacerbation(seed):
    """ test severe exacerbation leads to;
          i) emergency symptoms
         ii) emergency care seeking
        iii) gets treatment """

    sim = get_simulation(1, seed)
    copd_module = sim.modules['Copd']
    sm = sim.modules['SymptomManager']
    person_id = 0
    person = ss.uids([person_id])

    # reset value to make an individual eligible for severe exacerbations
    set_age(sim, person, 20)
    copd_module.ch_has_inhaler[person] = False

    # check an individual do not have emergency symptoms before an event is run
    assert not sm.has(person, 'breathless_severe').any()

    # run a severe exacerbation for the individual
    copd_module.ti_severe_exacerbation[person] = sim.ti
    copd_module.do_events()

    # severe exacerbation should lead to severe symptom(breathless severe in this case), caused by Copd
    assert sm.caused_by(person, 'breathless_severe', copd_module).all()

    # Run health seeking behavior and check emergency care is sought
    sim.modules['HealthSeekingBehaviour']._day()
    assert isinstance(queued(sim, person_id)[0][0], HSI_GenericEmergencyFirstAppt)

    # check an individual has no inhaler before the first appointment
    assert not copd_module.ch_has_inhaler[person].any()

    # Run the emergency first appointment
    run_hsi(sim, person_id, HSI_GenericEmergencyFirstAppt)

    # check that HSI_Copd_TreatmentOnSevereExacerbation is scheduled
    assert [x for x in queued(sim, person_id) if isinstance(x[0], HSI_Copd_TreatmentOnSevereExacerbation)]

    # Emergency triage also schedules the separate inhaler-dispensation HSI.
    assert not copd_module.ch_has_inhaler[person].any()
    assert len([x for x in queued(sim, person_id) if isinstance(x[0], HSI_Copd_InhalerDispensation)]) == 1
    run_hsi(sim, person_id, HSI_Copd_InhalerDispensation)
    assert copd_module.ch_has_inhaler[person].all()


def test_death_rate(seed):
    """A function that is testing death rate logic. What we want to test;
            i)   Zero death rate should lead to No death
            ii)  High death rate but perfect treatment should lead to No deaths
            iii) High death rate should lead to Many deaths
    """
    sim = get_simulation(100, seed)
    copd_module = sim.modules['Copd']
    uids = sim.people.alive.uids

    # reset some properties
    set_age(sim, uids, 30)
    copd_module.ch_lungfunction[uids] = 6
    copd_module.ch_will_die_this_episode[uids] = False

    def exacerbation():
        """ A severe exacerbation for everyone today """
        copd_module.ti_severe_exacerbation[uids] = sim.ti
        copd_module.do_events()

    def copd_death():
        """ TLO's `CopdDeath` for everyone today; returns who dies """
        copd_module.ti_copd_death[uids] = sim.ti
        copd_module.do_events()
        return sim.people.ti_dead[uids] == sim.ti

    # 1) -------------TEST ZERO DEATH RATE LEAD TO ZERO DEATH------------------------
    # make death rate due to severe exacerbation to zero. This will ensure no copd death rate is scheduled
    copd_module.parameters['prob_will_die_sev_exacerbation_3039'] = 0.0

    # run exacerbations and check no one is scheduled to die
    exacerbation()
    assert not copd_module.ch_will_die_this_episode[uids].any(), 'no one should be scheduled to die when death rate is 0'

    # no one should die
    assert not copd_death().any(), 'no one should die when death rate is 0'

    # 2) -------- TEST HIGH DEATH RATE BUT PERFECT TREATMENT SHOULD LEAD TO NO DEATHS ------------
    # reset death rate due to severe exacerbation to 1. This will ensure many deaths are scheduled
    copd_module.parameters['prob_will_die_sev_exacerbation_3039'] = 1.0

    # reset will survive given oxygen probability to 1.0 to ensure all survive when care is given
    copd_module.parameters['eff_oxygen'] = 1.0

    # run exacerbations and confirm all have been scheduled to die
    exacerbation()
    assert copd_module.ch_will_die_this_episode[uids].all(), 'not all individuals are scheduled to die'

    # run treatment on severe exacerbation and check that deaths has been canceled. we assume perfect treatment
    copd_module.severe_hsi.apply(uids, np.zeros(len(uids), dtype=int))

    # all individuals should now not be scheduled to die
    assert not copd_module.ch_will_die_this_episode[uids].any(), \
        'now that individuals have received perfect treatment, death should be canceled'

    # no one should die
    assert not copd_death().any(), 'individuals who have received perfect copd treatment should not die'

    # 3) -------------TEST HIGH DEATH RATE LEAD TO HIGH DEATHS------------------------
    # (the death rate is still 1; TLO's test also set 'prob_will_die_sev_exacerbation', which isn't a parameter)
    exacerbation()

    # all individuals should be scheduled to die
    assert copd_module.ch_will_die_this_episode[uids].all(), 'not all individuals are scheduled to die'

    # all individuals should die
    assert copd_death().all(), 'all individuals should die when death rate is set to max rate'


def test_initialise_lung_function(seed):
    """ check individuals are assigned lung function/obstruction correctly.
    1.  individuals <15 should be assigned a lung function of 0 """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(*modules())
    # 1 ----------- CHECK LUNG FUNCTION ASSIGNMENT ON INDIVIDUALS <15 YEARS ------------
    # (TLO's test set everyone's age under 15 and ran the initialisation again; here, the population is made so)
    sim.modules['Demography'].parameters['max_age_initial'] = 14
    sim.make_initial_population(n=10_000)
    sim.initialise(end_date=end_date)
    uids = sim.people.alive.uids
    assert (sim.modules['Demography'].age_years[uids] < 15).all()

    # check individuals <15 years should have a lung function of 0
    assert (sim.modules['Copd'].ch_lungfunction[uids] == 0).all(), \
        'individuals <15 years should have lung function of 0 at population initialisation'


def test_referral_logic(seed):
    """ Check referrals are happening as expected. An HSI event in COPD module run at a facility where oxygen is not
    available should refer the individual to the next higher level facility """
    sim = get_simulation(1, seed)
    copd_module = sim.modules['Copd']
    sm = sim.modules['SymptomManager']
    person_id = 0
    person = ss.uids([person_id])

    # reset value to make an individual eligible for severe exacerbations
    set_age(sim, person, 20)
    copd_module.ch_has_inhaler[person] = False

    # check an individual do not have emergency symptoms before an event is run
    assert not sm.has(person, 'breathless_severe').any()

    # run a severe exacerbation for the individual
    copd_module.ti_severe_exacerbation[person] = sim.ti
    copd_module.do_events()
    assert sm.caused_by(person, 'breathless_severe', copd_module).all()

    # Run health seeking behavior and check emergency care is sought
    sim.modules['HealthSeekingBehaviour']._day()
    assert isinstance(queued(sim, person_id)[0][0], HSI_GenericEmergencyFirstAppt)

    # Run the emergency first appointment
    run_hsi(sim, person_id, HSI_GenericEmergencyFirstAppt)

    # confirm facility level is '1a' before HSI_Copd_TreatmentOnSevereExacerbation is run. This is the default
    # facility level where this event should occur
    severe = [x for x in queued(sim, person_id) if isinstance(x[0], HSI_Copd_TreatmentOnSevereExacerbation)]
    assert [level for _, level, _ in severe] == ['1a'], 'facility level should be 1a'

    # make oxygen unavailable
    hs = sim.modules['HealthSystem']
    hs.override_availability_of_consumables({copd_module.item_codes['oxygen']: 0.0})
    hs._cons_day = None  # Draw today's availability again (TLO's `_refresh_availability_of_consumables()`)

    # Run the HSI and confirm referrals are happening as expected (facility level should move up to the next level)
    run_hsi(sim, person_id, HSI_Copd_TreatmentOnSevereExacerbation)
    severe = [x for x in queued(sim, person_id) if isinstance(x[0], HSI_Copd_TreatmentOnSevereExacerbation)]
    assert [level for _, level, _ in severe] == ['1a', '1b'], 'referrals are not happening'
