import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import DAYS_IN_YEAR, Date, Simulation
from tlo.methods import (
    cardio_metabolic_disorders,
    demography,
    depression,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    simplified_births,
    symptommanager,
)
from tlo.methods.cardio_metabolic_disorders import (
    ALL,
    CONDITIONS,
    EVENTS,
    HSI_CardioMetabolicDisorders_Investigations,
    HSI_CardioMetabolicDisorders_Refill_Medication,
    HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment,
    HSI_CardioMetabolicDisorders_StartWeightLossAndMedication,
)

start_date = Date(2010, 1, 1)


# --- Helpers for the port's API (TLO's tests used the population dataframe and the event queues)

def set_par(sim, name, **values):
    """ Change some values of a parameter of CardioMetabolicDisorders that is a dict (e.g. 'diabetes_onset') """
    p = sim.modules['CardioMetabolicDisorders'].parameters
    p[name] = {**p[name], **values}


def scale_par(sim, name, factor):
    """ Multiply every value of a parameter that is a dict (TLO's `p[name] *= factor`, on a Series) """
    p = sim.modules['CardioMetabolicDisorders'].parameters
    p[name] = {k: v * factor for k, v in p[name].items()}


def adults(sim, min_age=20):
    """ The people alive aged `min_age` or over """
    uids = sim.people.alive.uids
    return uids[sim.modules['Demography'].age_years[uids] >= min_age]


def set_age(sim, uids, years):
    """ Make these people these ages today """
    dem = sim.modules['Demography']
    dem.date_of_birth[uids] = sim.ti - np.asarray(years) * DAYS_IN_YEAR - 1
    dem.update_ages(uids)


def nc(sim, name):
    """ A property of CardioMetabolicDisorders by its name (e.g. 'nc_diabetes') """
    return sim.modules['CardioMetabolicDisorders'][name]


def queued(sim, person_id):
    """ The HSIs waiting to run for a person, as (HSI, facility level, info) (TLO's `find_events_for_person()`) """
    q = sim.modules['HealthSystem'].queue.flush()
    rows = q.uids == person_id
    return [(q.hsis[code][0], q.hsis[code][1], info) for code, info in zip(q.hsi[rows], q.info[rows])]


def reset_queue(sim):
    """ Empty the queue of HSIs (TLO's `HealthSystem.reset_queue()`) """
    q = sim.modules['HealthSystem'].queue.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))


def start_sim_and_clear_event_queues(sim, end_date=Date(2010, 2, 1)):
    """Make the population and initialise the simulation, without running a day, then clear the queue of HSIs"""
    sim.initialise(end_date=end_date)
    reset_queue(sim)
    cmd = sim.modules['CardioMetabolicDisorders']
    for e in EVENTS:  # And the events scheduled for individuals
        cmd[f'ti_{e}'].raw[:] = np.nan
    for c in CONDITIONS:
        cmd[f'ti_death_{c}'].raw[:] = np.nan
    cmd.weight_loss = {}
    return sim


def died_of(sim, cause):
    """ Whether anyone ever has died of a cause """
    df = sim.population.props
    return (df.loc[~df.is_alive & ~df.date_of_birth.isna(), 'cause_of_death'] == cause).any()


def routine_checks(sim):
    """
    Basic checks for the module: onset and deaths of each condition and event
    """
    # check that someone has had onset of each condition

    df = sim.population.props
    assert df.nc_diabetes.any()
    assert df.nc_hypertension.any()
    assert df.nc_chronic_lower_back_pain.any()
    assert df.nc_chronic_kidney_disease.any()
    assert df.nc_chronic_ischemic_hd.any()

    # check that someone has had onset of each event

    assert df.nc_ever_stroke.any()
    assert df.nc_ever_heart_attack.any()

    # check that someone dies of each condition that has a death rate associated with it
    for cause in ['diabetes', 'chronic_ischemic_hd', 'chronic_kidney_disease', 'ever_stroke', 'ever_heart_attack']:
        assert died_of(sim, cause)


def all_modules(**hs_kwargs):
    return [demography.Demography(),
            enhanced_lifestyle.Lifestyle(),
            healthsystem.HealthSystem(**hs_kwargs),
            symptommanager.SymptomManager(),
            healthseekingbehaviour.HealthSeekingBehaviour(),
            healthburden.HealthBurden(),
            simplified_births.SimplifiedBirths(),
            depression.Depression(),
            cardio_metabolic_disorders.CardioMetabolicDisorders()
            ]


def test_basic_run(seed):
    # --------------------------------------------------------------------------
    # Create and run a short but big population simulation for use in the tests
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(*all_modules(disable=True))

    # Set incidence/death rates of conditions to high values to decrease run time
    for c in ['diabetes', 'hypertension', 'chronic_lower_back_pain', 'chronic_kidney_disease', 'chronic_ischemic_hd',
              'ever_stroke', 'ever_heart_attack']:
        set_par(sim, f'{c}_onset', baseline_annual_probability=0.75)
    for c in ['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd', 'ever_stroke', 'ever_heart_attack']:
        set_par(sim, f'{c}_death', baseline_annual_probability=0.75)

    sim.make_initial_population(n=5000)
    sim.simulate(end_date=Date(year=2011, month=1, day=1))

    routine_checks(sim)
    hsi_checks(sim)


def test_basic_run_with_high_incidence_hypertension(seed):
    """This sim makes one condition very common and the others non-existent to check basic functions for prevalence and
    death"""

    # Create and run a short but big population simulation for use in the tests
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(*all_modules(disable=True))

    # Set incidence of hypertension very high and incidence of all other conditions to 0, set initial prevalence of
    # other conditions to 0
    set_par(sim, 'hypertension_onset', baseline_annual_probability=float('inf'))
    set_par(sim, 'chronic_ischemic_hd_onset', baseline_annual_probability=float('inf'))
    for name in ['diabetes_onset', 'chronic_lower_back_pain_onset', 'chronic_kidney_disease_onset', 'diabetes_initial_prev',
                 'chronic_lower_back_pain_initial_prev', 'chronic_kidney_disease_initial_prev']:
        scale_par(sim, name, 0.0)

    # Increase RR of heart disease very high if individual has hypertension
    set_par(sim, 'chronic_ischemic_hd_onset', rr_hypertension=float('inf'))

    sim.make_initial_population(n=2000)
    sim.simulate(end_date=Date(year=2013, month=1, day=1))

    df = sim.population.props

    # check that no one has any conditions that were set to zero incidence
    assert not df.nc_diabetes.any()
    assert not df.nc_chronic_lower_back_pain.any()
    assert not df.nc_chronic_kidney_disease.any()

    # check that no one has died from conditions that were set to zero incidence
    assert not died_of(sim, 'diabetes')
    assert not died_of(sim, 'chronic_kidney_disease')

    # restrict population to individuals aged >=20 at beginning of sim
    df['diff_years'] = (pd.Timestamp(start_date) - df.date_of_birth).dt.days / DAYS_IN_YEAR
    df = df[df['diff_years'] >= 20]
    df = df[df.is_alive]

    # check that everyone has hypertension and CIHD by end
    assert df.loc[df.is_alive & (df.age_years >= 20)].nc_hypertension.all()
    assert df.loc[df.is_alive & (df.age_years >= 20)].nc_chronic_ischemic_hd.all()


def hsi_checks(sim):
    """
    Basic checks for the module: diagnosis and treatment of each condition and event
    """

    df = sim.population.props

    # check that all conditions and events have someone diagnosed
    for c in ALL:
        assert df[f'nc_{c}_ever_diagnosed'].any()

    # check that all conditions and events have someone on medication
    for c in ALL:
        assert df[f'nc_{c}_on_medication'].any()

    # check that those who have ever been diagnosed have a date of last test
    for c in CONDITIONS:
        assert pd.notnull(df.loc[df[f'nc_{c}_ever_diagnosed'], f'nc_{c}_date_last_test']).all()

    # check that everyone receiving medication for a condition has been diagnosed
    for c in ALL:
        assert df.loc[df.is_alive & df[f'nc_{c}_on_medication'], f'nc_{c}_ever_diagnosed'].all()


def test_if_health_system_cannot_run(seed):
    # Make the health-system unavailable to run any HSI event and check events to make sure no one initiates or
    # continues treatment

    popsize = 1000
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(capabilities_coefficient=0.0, mode_appt_constraints=2),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 cardio_metabolic_disorders.CardioMetabolicDisorders(),
                 depression.Depression()
                 )

    # Make the population
    sim.make_initial_population(n=popsize)

    # Get the simulation running and clear the event queues:
    sim = start_sim_and_clear_event_queues(sim)
    cmd = sim.modules['CardioMetabolicDisorders']
    dem = sim.modules['Demography']

    # person_id=0:  Adult woman with diabetes, diagnosed and ready to start medication
    # person_id=1:  Adult woman with diabetes, diagnosed and already on medication
    people = ss.uids([0, 1])
    dem.sex[people] = 'F'
    sim.people.female[people] = True
    set_age(sim, people, 60)
    cmd.nc_diabetes[people] = True
    cmd.nc_diabetes_ever_diagnosed[people] = True
    cmd.nc_diabetes_on_medication[people] = np.array([False, True])

    # schedule each person  a treatment
    hs = sim.modules['HealthSystem']
    k = ALL.index('diabetes')
    hs.schedule(cmd.start_hsi, ss.uids([0]), topen=sim.ti, tclose=sim.ti + 1, priority=0, info=k)
    hs.schedule(cmd.refill_hsi, ss.uids([1]), topen=sim.ti, tclose=sim.ti + 1, priority=0, info=k)

    # Run the health system for some days (the HSI should not be run and the never_run function should be called)
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=3))

    # check that neither person is on medication
    assert not cmd.nc_diabetes_on_medication[people].any()


# helper function to run the sim with the healthcare system disabled
def make_simulation_health_system_disabled(seed):
    """Make the simulation with the healthcare system disabled
    """
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(*all_modules(disable_and_reject_all=True))
    return sim


# helper function to run the sim with the healthcare system disabled
def make_simulation_health_system_functional(seed, cons_availability='all'):
    """Make the simulation with the healthcare system enabled and no cons constraints
    """
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(*all_modules(disable=False, mode_appt_constraints=1, cons_availability=cons_availability))
    return sim


def test_if_no_health_system_and_zero_death(seed):
    """"
    Make the health-system unavailable to run any HSI event and set death rate to zero to check that no one dies
    """

    # Make a list of all conditions and events to run this test for
    condition_list = ['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd']

    for condition in condition_list:
        # Disable the healthcare system
        sim = make_simulation_health_system_disabled(seed)

        # set annual probability of death from condition to zero
        set_par(sim, f'{condition}_death', baseline_annual_probability=0)

        # make initial population
        sim.make_initial_population(n=2000)
        sim.initialise(end_date=Date(year=2011, month=1, day=1))

        # force all individuals to have condition
        nc(sim, f'nc_{condition}')[adults(sim)] = True

        # simulate for one year
        sim.run_simulation_to(to_date=Date(year=2011, month=1, day=1))

        # check that no one died of condition
        assert not died_of(sim, condition)


def test_if_no_health_system_and_high_risk_of_death(seed):
    """"
    Make the health-system unavailable to run any HSI event and set death rate to 100% to check that everyone dies
    """

    # Make a list of all conditions and events to run this test for
    condition_list = ['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd']

    for condition in condition_list:
        # Disable the healthcare system
        sim = make_simulation_health_system_disabled(seed)

        # set annual probability of death from condition to 1
        set_par(sim, f'{condition}_death', baseline_annual_probability=float('inf'),
                **{f'rr_{a}_{a + 4}': 1 for a in range(20, 60, 5)})
        set_par(sim, f'{condition}_onset', baseline_annual_probability=0)
        set_par(sim, f'{condition}_hsi', pr_treatment_works=0)

        # make initial population
        sim.make_initial_population(n=50)
        sim.initialise(end_date=Date(year=2011, month=1, day=1))

        # force all individuals to have condition
        nc(sim, f'nc_{condition}')[adults(sim)] = True

        # simulate for one year
        sim.run_simulation_to(to_date=Date(year=2011, month=1, day=1))

        # check that everyone one died
        df = sim.population.props

        assert not (df.loc[~df.date_of_birth.isna() & df[f'nc_{condition}'] & (df.age_years >= 20), 'is_alive']).any()

    event_list = ['ever_stroke', 'ever_heart_attack']

    for event in event_list:
        # Disable the healthcare system
        sim = make_simulation_health_system_disabled(seed)

        # increase annual probability of onset and death (values > 1 to ensure probability is still greater than 1.0
        #  after accounting for protective characteristics).
        set_par(sim, f'{event}_onset', baseline_annual_probability=10_000.0)
        set_par(sim, f'{event}_death', baseline_annual_probability=10_000.0)

        # make initial population
        sim.make_initial_population(n=50)

        # simulate for one year
        sim.simulate(end_date=Date(year=2011, month=1, day=1))

        # check that everyone who had the event died of it
        df = sim.population.props
        assert not (df.loc[~df.date_of_birth.isna() & df[f'nc_{event}'] & (df.age_years >= 20), 'is_alive']).any()


def test_if_medication_prevents_all_death(seed):
    """"
    Make medication 100% effective to check that no one dies
    """

    # Make a list of all conditions and events to run this test for
    condition_list = ['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd']
    for condition in condition_list:
        sim = make_simulation_health_system_functional(seed=seed, cons_availability='all')

        # set probability of treatment working to 1 and increase annual risk of death
        set_par(sim, f'{condition}_hsi', pr_treatment_works=1)
        set_par(sim, f'{condition}_death', baseline_annual_probability=float('inf'))

        sim.make_initial_population(n=50)
        sim.initialise(end_date=Date(year=2011, month=1, day=1))

        # force all individuals to have condition and be on medication
        for prop in [f'nc_{condition}', f'nc_{condition}_on_medication', f'nc_{condition}_medication_prevents_death']:
            nc(sim, prop)[adults(sim)] = True

        sim.run_simulation_to(to_date=Date(year=2011, month=1, day=1))

        # check that no one died of condition while on medication
        assert not died_of(sim, condition)

    event_list = ['ever_stroke', 'ever_heart_attack']

    for event in event_list:
        # Create the sim with an enabled healthcare system
        sim = make_simulation_health_system_functional(seed=seed, cons_availability='all')

        # increase annual probability of onset & probability of death ((values > 1 to ensure probability is still
        #  greater than 1.0 after accounting for protective characteristics).
        set_par(sim, f'{event}_onset', baseline_annual_probability=10_000.0)
        set_par(sim, f'{event}_death', baseline_annual_probability=10_000.0)

        # set probability of treatment working to 1
        set_par(sim, f'{event}_hsi', pr_treatment_works=1)
        sim.modules['CardioMetabolicDisorders'].parameters['prob_care_provided_given_seek_emergency_care'] = 1.0

        # make initial population
        sim.make_initial_population(n=50)

        # simulate for one year
        sim.simulate(end_date=Date(year=2011, month=1, day=1))

        # check that no one died of event
        assert not died_of(sim, event)


def test_symptoms(seed):
    """"
    Test that if symptoms are onset with 100% probability, all persons with condition have symptoms
    """

    # Create and run a short simulation for use in the tests
    sim = Simulation(start_date=Date(year=2010, month=1, day=1), seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(*all_modules(disable=True))

    for c in ['diabetes', 'chronic_ischemic_hd', 'chronic_lower_back_pain', 'chronic_kidney_disease']:
        set_par(sim, f'{c}_onset', baseline_annual_probability=10_000.0)
        set_par(sim, f'{c}_symptoms', **{f'{c}_symptoms': 10_000.0})

    sim.make_initial_population(n=100)
    sim.simulate(end_date=Date(year=2011, month=1, day=1))

    df = sim.population.props
    df = df[df.is_alive]
    sm = sim.modules['SymptomManager']
    for c in ['diabetes', 'chronic_ischemic_hd', 'chronic_lower_back_pain', 'chronic_kidney_disease']:
        assert df[df[f'nc_{c}']].index.to_list() == list(sm.who_has(f'{c}_symptoms'))


def make_person_with_condition(seed, condition, diagnosed=False, cons_availability='all'):
    """ A simulation (initialised, with an empty queue) in which person 0 has the condition, isn't on medication, and is
    overweight """
    sim = make_simulation_health_system_functional(seed=seed, cons_availability=cons_availability)
    sim.make_initial_population(n=50)
    sim = start_sim_and_clear_event_queues(sim)
    person = ss.uids([0])
    nc(sim, f'nc_{condition}')[person] = True
    nc(sim, f'nc_{condition}_ever_diagnosed')[person] = diagnosed
    nc(sim, f'nc_{condition}_on_medication')[person] = False
    sim.modules['Lifestyle'].li_bmi[person] = 4
    return sim, person


def run_hsi(sim, person_id, hsi_type):
    """ Run, for a person, the HSIs of a type waiting for them (TLO's `hsi_event.apply()`) """
    for hsi, _, info in [x for x in queued(sim, person_id) if isinstance(x[0], hsi_type)]:
        hsi.apply(ss.uids([person_id]), np.array([info]))


def test_hsi_investigation_not_following_symptoms(seed):
    """Create a person and check if the functions in `HSI_CardioMetabolicDisorders_Investigations`
    create the correct HSI"""

    # Make a list of all conditions to run this test for
    condition_list = ['diabetes', 'hypertension', 'chronic_lower_back_pain', 'chronic_kidney_disease',
                      'chronic_ischemic_hd']
    for condition in condition_list:
        # Get target person and make them have condition but not be diagnosed yet, and high enough BMI for them to
        # receive weight loss treatment
        sim, person = make_person_with_condition(seed, condition)
        cmd = sim.modules['CardioMetabolicDisorders']

        # Run the Investigations HSI for the condition
        cmd.investigations_hsi.apply(person, np.array([1 << CONDITIONS.index(condition)]))

        # Check that there is StartWeightLossAndMedication event scheduled
        starts = [x for x in queued(sim, 0) if isinstance(x[0], HSI_CardioMetabolicDisorders_StartWeightLossAndMedication)]
        assert [info for _, _, info in starts] == [ALL.index(condition)]

        # Run the event:
        run_hsi(sim, 0, HSI_CardioMetabolicDisorders_StartWeightLossAndMedication)

        # Check that the person has now experienced weight loss treatment (except for CKD)
        if condition != 'chronic_kidney_disease':
            assert cmd.nc_ever_weight_loss_treatment[person].all()


def test_hsi_investigation_following_symptoms(seed):
    """Create a person and check if the functions in `HSI_CardioMetabolicDisorders_Investigations`
    creates the correct HSI"""

    # Make a list of all conditions to run this test for (N.B. excluding hypertension and there is no symptom for
    # hypertension).
    condition_list = ['diabetes', 'chronic_lower_back_pain', 'chronic_kidney_disease', 'chronic_ischemic_hd']
    for condition in condition_list:
        # Get target person and make them have condition, be symptomatic, but not be diagnosed yet, and high enough
        # BMI for them to receive weight loss treatment
        sim, person = make_person_with_condition(seed, condition)
        cmd = sim.modules['CardioMetabolicDisorders']
        sim.modules['SymptomManager'].change_symptom(person, f'{condition}_symptoms', '+', cmd)

        # Run the Investigations HSI for the condition (bit 5: with a symptom)
        cmd.investigations_hsi.apply(person, np.array([(1 << CONDITIONS.index(condition)) | (1 << 5)]))

        # Check that there is StartWeightLossAndMedication event scheduled
        starts = [x for x in queued(sim, 0) if isinstance(x[0], HSI_CardioMetabolicDisorders_StartWeightLossAndMedication)]
        assert ALL.index(condition) in [info for _, _, info in starts]

        # Run the event:
        run_hsi(sim, 0, HSI_CardioMetabolicDisorders_StartWeightLossAndMedication)

        # Check that the person has now experienced weight loss treatment (except for CKD)
        if condition != 'chronic_kidney_disease':
            assert cmd.nc_ever_weight_loss_treatment[person].all()


def test_hsi_weight_loss_and_medication(seed):
    """Create a person and check if the functions in HSI_CardioMetabolicDisorders_StartWeightLossAndMedication
    create the correct HSI"""

    # Make a list of all conditions and events to run this test for
    condition_list = ['diabetes', 'chronic_lower_back_pain', 'chronic_kidney_disease', 'chronic_ischemic_hd']
    for condition in condition_list:
        # Get target person and make them have condition and diagnosed but not on medication yet
        sim, person = make_person_with_condition(seed, condition, diagnosed=True)
        cmd = sim.modules['CardioMetabolicDisorders']

        # set probability of weight loss working to 1
        cmd.parameters["pr_bmi_reduction"] = 1

        # Run the StartWeightLossAndMedication HSI
        cmd.start_hsi.apply(person, np.array([ALL.index(condition)]))

        # Check that the individual has received weight loss treatment, is now on medication, and that there is a
        # Refill_Medication event scheduled
        assert nc(sim, f'nc_{condition}_on_medication')[person].all()
        assert isinstance(queued(sim, 0)[0][0], HSI_CardioMetabolicDisorders_Refill_Medication)

        if condition != 'chronic_kidney_disease':  # those with CKD are not recommended to lose weight
            # Check that the individual has received weight loss treatment
            assert cmd.nc_ever_weight_loss_treatment[person].all()
            # Check that the individual has a weight loss event (TLO's CardioMetabolicDisordersWeightLossEvent) scheduled
            scheduled = [(day, uids) for day, groups in cmd.weight_loss.items() for uids in groups if 0 in uids]
            assert 1 == len(scheduled)
            next_event_day, _ = scheduled[0]
            assert next_event_day >= sim.ti

            # Run the weight loss event today
            cmd.weight_loss = {sim.ti: [person]}
            cmd.do_events()

            # Check that individual's BMI has reduced by 1 and they are flagged as having experienced weight loss
            assert (sim.modules['Lifestyle'].li_bmi[person] == sim.modules['Lifestyle'].li_bmi.code(3)).all()
            assert cmd.nc_weight_loss_worked[person].all()


def test_hsi_emergency_events(seed):
    """Create a person and check if the functions in HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment
    result in the correct order of events and create the correct HSI"""

    # Make a list of all events to run this test for
    event_list = ['ever_stroke', 'ever_heart_attack']
    for event in event_list:
        # Create the sim with an enabled healthcare system
        sim = make_simulation_health_system_functional(seed=seed)

        # change treatment parameter to always work
        set_par(sim, f'{event}_hsi', pr_treatment_works=1)
        sim.modules['CardioMetabolicDisorders'].parameters['prob_care_provided_given_seek_emergency_care'] = 1.0

        # make initial population
        sim.make_initial_population(n=50)
        sim = start_sim_and_clear_event_queues(sim)
        cmd = sim.modules['CardioMetabolicDisorders']

        # Get target person and make them have condition and diagnosed but not on medication yet
        person = ss.uids([0])
        nc(sim, f'nc_{event}')[person] = True
        nc(sim, f'nc_{event}_ever_diagnosed')[person] = True
        nc(sim, f'nc_{event}_on_medication')[person] = False
        nc(sim, f'nc_{event}_scheduled_date_death')[person] = sim.ti + 7

        # Make them have symptoms of event
        sim.modules['SymptomManager'].change_symptom(person, f'{event}_damage', '+', cmd)

        # Run the SeeksEmergencyCareAndGetsTreatment HSI for the event
        cmd.emergency_hsi.apply(person, np.array([1 << EVENTS.index(event)]))

        # Check that the individual is now diagnosed, on medication, there is a StartMedication event scheduled, and
        # symptoms have been removed
        assert (nc(sim, f'nc_{event}_date_diagnosis')[person] == sim.ti).all()
        assert nc(sim, f'nc_{event}_on_medication')[person].all()
        assert np.isnan(nc(sim, f'nc_{event}_scheduled_date_death')[person]).all()
        assert (cmd.start_hsi, '1b', ALL.index(event)) in queued(sim, 0)
        assert not sim.modules['SymptomManager'].has(person, f'{event}_damage').any()


def test_no_availability_of_consumables_for_conditions(seed):
    """Check if consumables aren't available that everyone drops off of treatment"""

    # Make a list of all conditions and events to run this test for
    condition_list = ['diabetes', 'chronic_lower_back_pain', 'chronic_kidney_disease', 'chronic_ischemic_hd']
    for condition in condition_list:
        # Create the sim with an enabled healthcare system but no consumables; the person is diagnosed and on medication
        sim, person = make_person_with_condition(seed, condition, diagnosed=True, cons_availability='none')
        nc(sim, f'nc_{condition}_on_medication')[person] = True

        # Run the Refill_Medication HSI
        sim.modules['CardioMetabolicDisorders'].refill_hsi.apply(person, np.array([ALL.index(condition)]))

        # Check that the individual has dropped off of medication due to lack of consumables
        assert not nc(sim, f'nc_{condition}_on_medication')[person].any()


def test_no_availability_of_consumables_for_events(seed):
    """Check if consumables aren't available that HSI events are commissioned but individual dies of event anyway"""

    # Make a list of all events to run this test for
    event_list = ['ever_stroke', 'ever_heart_attack']
    for event in event_list:
        # Create the sim with an enabled healthcare system but no consumables
        sim = make_simulation_health_system_functional(seed=seed, cons_availability='none')

        # Make probability of death 100%
        set_par(sim, f'{event}_death', baseline_annual_probability=10_000.0)
        # (Use very high value to ensure that risk will be >1 for all individuals (this is the intercept term to a
        # linear model).

        # make initial population
        sim.make_initial_population(n=100)
        sim = start_sim_and_clear_event_queues(sim)
        cmd = sim.modules['CardioMetabolicDisorders']

        # Get target person and make them not have the event, nor be diagnosed or on medication
        person = ss.uids([0])
        nc(sim, f'nc_{event}')[person] = False
        nc(sim, f'nc_{event}_ever_diagnosed')[person] = False
        nc(sim, f'nc_{event}_on_medication')[person] = False

        # Set age and BMI of target to ensure high probability of death
        set_age(sim, person, 70)
        sim.modules['Lifestyle'].li_bmi[person] = 4

        # Run the event (TLO's CardioMetabolicDisordersEvent) for the person today
        cmd[f'ti_{event}'][person] = sim.ti
        cmd.do_events()

        # A death is scheduled (TLO's CardioMetabolicDisordersDeathEvent), and nothing else
        next_event_day = nc(sim, f'nc_{event}_scheduled_date_death')[person][0]
        assert next_event_day >= sim.ti
        assert np.isnan([cmd[f'ti_{e}'][person][0] for e in EVENTS]).all()

        # Run the SeeksEmergencyCareAndGetsTreatment HSI for this person
        cmd.emergency_hsi.apply(person, np.array([1 << EVENTS.index(event)]))

        # Check that the individual is not on medication due to lack of consumables, and that there is a scheduled date
        # of death still
        assert not nc(sim, f'nc_{event}_on_medication')[person].any()
        assert nc(sim, f'nc_{event}_scheduled_date_death')[person][0] == next_event_day

        # change date of death to today's date, and run the day (with its deaths)
        nc(sim, f'nc_{event}_scheduled_date_death')[person] = sim.ti
        sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=1))

        df = sim.population.props
        assert not df.at[0, 'is_alive']
        assert df.at[0, 'cause_of_death'] == f'{event}'


def test_logging_works_for_person_older_than_100(seed):
    """Check that no error is caused when someone older than 100 years is onset with a prevalent condition. (This has
    previously caused an error.) """

    sim = make_simulation_health_system_functional(seed=seed)
    sim.make_initial_population(n=100)
    sim.initialise(end_date=Date(2010, 2, 1))

    cdm = sim.modules['CardioMetabolicDisorders']
    event = EVENTS[0]
    person = ss.uids([0])

    for age in (80.0, 90.0, 100.0, 110.0, 120.0, 121.0):
        # Make one person that age
        set_age(sim, person, age)

        # Call the tracker
        cdm.track('prevalent_event', event, person)


def test_hsi_following_presentation_at_generic_non_emergency_hsi(seed):
    """Check that:
     * a person that has symptoms of multiple CMD conditions is (following the non-emergency generic HSI) scheduled for
      ONE follow-up appointment, which leads to multiple streams of treatment for each condition;
     * person that has no symptom of CMD condition is not scheduled for any follow-up appointments.
     """
    sim = make_simulation_health_system_functional(seed=seed)
    sim.make_initial_population(n=100)
    sim = start_sim_and_clear_event_queues(sim)

    cmd = sim.modules['CardioMetabolicDisorders']
    sm = sim.modules['SymptomManager']

    # Remove symptoms from everyone
    for s in sm.symptoms:
        sm.state(s)[sim.people.alive.uids] = 0

    # Onset person 0 with the conditions and the symptoms for all conditions, and make them old enough to be assessed
    # (N.B. The person will have hypertension but there is no symptom for hypertension.)
    person = ss.uids([0])
    set_age(sim, person, 50)
    for condition in CONDITIONS:
        nc(sim, f'nc_{condition}')[person] = True
    sm.change_symptom(person, [f'{c}_symptoms' for c in CONDITIONS if c != 'hypertension'], '+', cmd)

    # Make the probability of testing for persons without the symptom 1.0.
    for condition in CONDITIONS:
        cmd.parameters[f'{condition}_hsi']['pr_assessed_other_symptoms'] = 1.0

    # Run a generic non-emergency HSI for person id 0
    hsb = sim.modules['HealthSeekingBehaviour']
    hsb.non_emergency.apply(person, np.zeros(1, dtype=int))

    # Examine HSI scheduled for that person
    evs_after_hsi_generic = queued(sim, 0)
    reset_queue(sim)

    # There should be only ONE instance of `HSI_CardioMetabolicDisorders_Investigations` for that person that will
    # look at multiple conditions
    assert 1 == len(evs_after_hsi_generic)
    hsi, level, info = evs_after_hsi_generic[0]
    assert isinstance(hsi, HSI_CardioMetabolicDisorders_Investigations)
    assert {c for i, c in enumerate(CONDITIONS) if (info >> i) & 1} == set(CONDITIONS)

    # Run the single instance of `HSI_CardioMetabolicDisorders_Investigations`
    hsi.apply(person, np.array([info]))

    # Check that multiple HSI scheduled for that person
    conditions_being_treated = []
    for hsi, _, info in queued(sim, 0):
        assert isinstance(hsi, HSI_CardioMetabolicDisorders_StartWeightLossAndMedication)
        conditions_being_treated.append(ALL[info])

    assert len(conditions_being_treated) == len(set(conditions_being_treated))  # Check no duplicates
    assert set(conditions_being_treated) == set(CONDITIONS)

    # Check that a persons without symptoms does not have investigation HSI scheduled for them

    # Make the probability of testing for persons without the symptom to be 0.
    for condition in CONDITIONS:
        cmd.parameters[f'{condition}_hsi']['pr_assessed_other_symptoms'] = 0.0

    hsb.non_emergency.apply(ss.uids([1]), np.zeros(1, dtype=int))
    assert [] == queued(sim, 1)


def test_hsi_following_presentation_at_generic_emergency_hsi(seed):
    """Check that:
     * a person that has symptoms of multiple CMD events is (following the emergency generic HSI) scheduled for ONE
     treatemnt appointment, which leads to multiple treatment for each event;
     * person that has no symptom of CMD events is not scheduled for any follow-up appointments.
     """
    sim = make_simulation_health_system_functional(seed=seed)
    sim.make_initial_population(n=100)
    sim = start_sim_and_clear_event_queues(sim)

    cmd = sim.modules['CardioMetabolicDisorders']
    sm = sim.modules['SymptomManager']

    # Remove symptoms from everyone
    for s in sm.symptoms:
        sm.state(s)[sim.people.alive.uids] = 0

    # Onset person 0 with symptom for damage following the event
    person = ss.uids([0])
    for ev in EVENTS:
        nc(sim, f'nc_{ev}')[person] = True
        nc(sim, f'nc_{ev}_date_last_event')[person] = sim.ti
    sm.change_symptom(person, [f'{ev}_damage' for ev in EVENTS], '+', cmd)

    # Run a generic emergency HSI for person id 0
    hsb = sim.modules['HealthSeekingBehaviour']
    hsb.emergency.apply(person, np.zeros(1, dtype=int))

    # Examine HSI scheduled for that person
    evs_after_hsi_generic = queued(sim, 0)
    reset_queue(sim)

    # There should be only ONE instance of `HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment` for that
    # person that will look at multiple conditions
    assert 1 == len(evs_after_hsi_generic)
    hsi, level, info = evs_after_hsi_generic[0]
    assert isinstance(hsi, HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment)
    assert {e for i, e in enumerate(EVENTS) if (info >> i) & 1} == set(EVENTS)

    # Run the single instance of `HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment`
    hsi.apply(person, np.array([info]))

    # Check that a persons without symptoms does not have investigation HSI scheduled for them
    hsb.emergency.apply(ss.uids([1]), np.zeros(1, dtype=int))
    assert [] == queued(sim, 1)
