import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Simulation
from tlo.methods import (
    demography,
    diarrhoea,
    enhanced_lifestyle,
    epi,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    hiv,
    malaria,
    simplified_births,
    symptommanager,
    tb,
)

start_date = Date(2010, 1, 1)
end_date = Date(2015, 12, 31)
popsize = 500
seed = 10

ZERO = np.zeros(1, dtype=int)  # The `info` of one entry, for calling an HSI's apply()


def make_sim(seed, hs=None, other_modules=None):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        hs or healthsystem.HealthSystem(disable=True),
        simplified_births.SimplifiedBirths(),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        healthburden.HealthBurden(),
        enhanced_lifestyle.Lifestyle(),
        malaria.Malaria(),
        *(other_modules if other_modules is not None else [tb.Tb(), hiv.Hiv(), epi.Epi()]),
    )
    return sim


@pytest.fixture
def sim(seed):
    return make_sim(seed)


def initialise(sim, days=10):
    """ Make the sim, ready to run (TLO's `sim.simulate(end_date=start_date)`, which sets everything up) """
    sim.initialise(end_date=start_date + pd.DateOffset(days=days))
    return sim.malaria


def queued(sim, hsi_class, person):
    """ The days on which an HSI of this type is due for this person, from the health system's queue """
    q = sim.healthsystem.queue
    q.flush()
    codes = [i for i, (h, _) in enumerate(q.hsis) if isinstance(h, hsi_class)]
    return q.topen[np.isin(q.hsi, codes) & (q.uids == person)]


def clear_queue(sim):
    sim.healthsystem.queue = healthsystem.Queue()


def infect(m, uids, inf_type):
    m.ma_is_infected[uids] = True
    m.ma_date_infected[uids] = m.day
    m.ma_date_symptoms[uids] = m.day
    m.ma_inf_type[uids] = inf_type


def inf_type(m, uids):
    return np.array(m.ma_inf_type.labels(uids))


def tx(m, uids):
    return np.array(m.ma_tx.labels(uids))


@pytest.mark.parametrize('treatment_allowed', [True, False], ids=['allowed', 'blocked'])
def test_rdt_at_first_appointment(seed, treatment_allowed):
    """First attendance runs the malaria assessment only when Malaria_Test is allowed."""
    service_availability = ['FirstAttendance_NonEmergency']
    if treatment_allowed:
        service_availability.append('Malaria_Test')
    sim = make_sim(seed, hs=healthsystem.HealthSystem(
        disable=False, mode_appt_constraints=1, cons_availability='all',
        service_availability=service_availability,
    ))
    sim.modules['Malaria'].parameters['sensitivity_rdt'] = 1.0
    sim.make_initial_population(n=200)
    m = initialise(sim)

    person = ss.uids([0])
    infect(m, person, 'clinical')
    m.ma_tx[person] = 'none'
    m.ma_dx_counter[person] = 0
    sim.symptommanager.change_symptom(person, 'fever', '+', m)

    # Only this person's first appointment, then the health system's day
    hs = sim.healthsystem
    clear_queue(sim)
    hs.schedule(sim.healthseekingbehaviour.non_emergency, person, topen=sim.ti, priority=0)
    hs._day()

    counts = hs.counts[2010]
    assert counts['FirstAttendance_NonEmergency'] == 1
    assert counts['Malaria_Test'] == int(treatment_allowed)
    assert m.ma_dx_counter[person][0] == int(treatment_allowed)


@pytest.mark.slow
def test_sims(sim):
    # Run the simulation
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    m = sim.malaria

    # IRS rates should be 0 or 0.8
    irs = np.concatenate([cov[1] for cov in m.coverage.values()])
    assert np.isin(irs[~np.isnan(irs)], [0, 0.8]).all()

    # check malaria deaths only being scheduled due to severe malaria (not clinical or asym)
    df = sim.population.props
    assert not (~df.ma_date_death.isna() & ~(df.ma_inf_type == "severe")).any()

    # check cases /  treatment are occurring
    assert not (df.ma_clinical_counter == 0).all()
    assert df.ma_date_tx.notna().any()

    # check clinical malaria in pregnancy counter not including males
    assert not any((df.sex == "M") & (df.ma_clinical_preg_counter > 0))

    # check symptoms are being assigned - fever assigned to all clinical cases
    sm = sim.symptommanager
    # (Before sim.date: the end date itself is not simulated, so symptoms due that day have not begun)
    clinical = ss.uids(df.index[df.is_alive & (df.ma_inf_type == "clinical") & (sim.date > df.ma_date_symptoms)].values)
    assert sm.has(clinical, 'fever').all()
    assert sm.caused_by(clinical, 'fever', m).all()

    # if symptoms due to malaria, check malaria properties correctly set
    alive = sim.people.alive.uids
    fever_from_malaria = alive[sm.caused_by(alive, 'fever', m)]
    assert not np.isnan(m.ma_date_infected[fever_from_malaria]).any()
    assert not (inf_type(m, fever_from_malaria) == 'none').any()

    # if infected with malaria, must have date_infected and infection_type
    for person in df.index[df.ma_is_infected]:
        assert not pd.isnull(df.at[person, "ma_date_infected"])
        assert not df.at[person, "ma_inf_type"] == "none"

    # if on treatment, must have treatment start date
    for person in df.index[df.ma_tx.isin(["uncomplicated", "complicated"])]:
        assert not pd.isnull(df.at[person, "ma_date_tx"])


# remove scheduled rdt testing and disable health system, should be no rdts and no treatment
@pytest.mark.slow
def test_remove_malaria_test(seed):
    service_availability = list([" "])  # no treatments available

    end_date = Date(2018, 12, 31)
    sim = make_sim(seed, hs=healthsystem.HealthSystem(
        service_availability=service_availability,
        mode_appt_constraints=1,
        cons_availability='all',
        ignore_priority=True,
        capabilities_coefficient=0.0,
        disable=False,
    ))
    # Run the simulation
    sim.make_initial_population(n=2000)
    # (TLO's test also set parameters 'testing_adj' and 'cfr', which no longer existed in TLO's Malaria, so had no effect)
    sim.simulate(end_date=end_date)

    df = sim.population.props

    # check no-one on malaria treatment
    assert df.ma_date_tx.isna().all()

    # Check malaria cases occurring
    assert 0 < df.ma_clinical_counter.sum()
    assert df['ma_date_infected'].notna().any()
    assert df['ma_date_symptoms'].notna().any()
    assert df['ma_date_death'].notna().any()

    # check all with severe malaria are assigned death date
    for person in df.index[(df.ma_inf_type == "severe")]:
        assert not pd.isnull(df.at[person, "ma_date_death"])

    # Check deaths are occurring
    assert (df.cause_of_death.loc[~df.is_alive & ~df.date_of_birth.isna()].isin({'severe_malaria', 'Malaria'})).any()

    # Check that those with a malaria death in the past, are now dead with a cause of death Malaria
    dead_due_to_malaria = ~df.is_alive & ~df.date_of_birth.isna() & df.cause_of_death.isin(
        {'severe_malaria', 'Malaria'})
    malaria_death_date_in_past = ~pd.isnull(df.ma_date_death) & (df.ma_date_death <= sim.date)
    assert (dead_due_to_malaria == malaria_death_date_in_past).all()


# test everyone regularly and check no treatment without positive rdt
@pytest.mark.slow
def test_schedule_rdt_for_all(sim):
    # Run the simulation
    sim.make_initial_population(n=popsize)
    sim.modules['Malaria'].parameters['prob_malaria_case_tests'] = 10
    sim.simulate(end_date=end_date)

    df = sim.population.props

    # check no treatment unless infected
    for person in df.index[df.ma_tx.isin(["uncomplicated", "complicated"])]:
        assert not pd.isnull(df.at[person, "ma_date_infected"])

    # check clinical counter is working
    assert sum(df["ma_clinical_counter"]) > 0


@pytest.mark.parametrize(
    "ma_inf_type, expected_diagnosis",
    [
        pytest.param("clinical", "clinical_malaria", id="Clinical diagnosis"),
        pytest.param("severe", "severe_malaria", id="Severe diagnosis"),
    ],
)
def test_dx_algorithm_for_malaria_outcomes_clinical(
    sim,
    ma_inf_type: str,
    expected_diagnosis: str,
    person_id: int = 0,
):
    """
    Create a person with clinical malaria and check if the functions in
    dx_algorithm_child return the correct diagnosis.
    """
    sim.make_initial_population(n=200)
    sim.modules['Malaria'].parameters['sensitivity_rdt'] = 1.0
    m = initialise(sim)

    # Set up the person - clinical malaria
    person = ss.uids([person_id])
    infect(m, person, ma_inf_type)

    symptom_list = {"fever", "headache", "vomiting", "stomachache"}
    sim.symptommanager.change_symptom(person, list(symptom_list), '+', m)

    assert sim.symptommanager.has(person, 'fever').all()

    hsi = m.rdt['1a']  # The HSI notionally doing the call on the diagnostic algorithm
    assert m.check_if_fever_is_caused_by_malaria(person, hsi, np.array([True]), 'DummyHSIEvent')[0] == expected_diagnosis


# check non-malarial fever returns correct diagnosis string (and no malaria treatment)
def test_dx_algorithm_for_non_malaria_outcomes(seed):
    """Create a person and check if the functions in dx_algorithm_child return the correct diagnosis"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable=True),
                 malaria.Malaria(),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(
                     force_any_symptom_to_lead_to_healthcareseeking=True
                     # every symptom leads to health-care seeking
                 ),
                 healthburden.HealthBurden(),
                 diarrhoea.Diarrhoea(),
                 # Supporting modules (TLO's test also registered Tb, Hiv and Epi, but they were ignored: see the trailing comma)
                 diarrhoea.DiarrhoeaPropertiesOfOtherModules(),
                 )
    sim.make_initial_population(n=200)
    m = initialise(sim)

    # Set up the person with fever caused by Diarrhoea and no malaria
    person = ss.uids([0])
    m.ma_is_infected[person] = False
    m.ma_inf_type[person] = 'none'
    sim.symptommanager.change_symptom(person, 'fever', '+', sim.diarrhoea)
    assert sim.symptommanager.has(person, 'fever').all()

    hsi = m.rdt['1a']  # The HSI notionally doing the call on the diagnostic algorithm
    assert m.check_if_fever_is_caused_by_malaria(person, hsi, np.array([True]), 'DummyHSIEvent')[0] == "negative_malaria_test"


def die_of_malaria(sim, m, person):
    """ TLO's `MalariaDeathEvent` for one person, then a day for the deaths of the day to be resolved """
    m.death(person)
    sim.run_simulation_to(to_date=sim.date + pd.DateOffset(days=2))


def test_severe_malaria_deaths_perfect_treatment(sim):
    # -------------- Perfect treatment for severe malaria -------------- #
    # set perfect treatment for severe malaria cases - no deaths should occur
    sim.modules['Malaria'].parameters['treatment_adjustment'] = 0

    sim.make_initial_population(n=10)
    m = initialise(sim)

    # select person and assign severe malaria
    person = ss.uids([0])
    m.ma_is_infected[person] = True
    m.ma_inf_type[person] = 'severe'

    # put person on treatment
    m.treatment_complicated.apply(person, ZERO)
    assert tx(m, person)[0] != "none"
    assert m.ma_date_tx[person][0] == sim.ti
    assert m.ma_tx_counter[person][0] > 0

    # run the death event
    m.death(person)

    # should not cause death but result in cure
    assert inf_type(m, person)[0] == "none"
    sim.run_simulation_to(to_date=sim.date + pd.DateOffset(days=2))  # (So that any death requested would happen)
    assert sim.people.alive[person].all()


def test_severe_malaria_deaths_treatment_failure(sim):
    # -------------- treatment failure for severe malaria -------------- #

    # set treatment with zero efficacy for severe malaria cases - death should occur
    sim.modules['Malaria'].parameters['treatment_adjustment'] = 1

    sim.make_initial_population(n=10)
    m = initialise(sim)

    # select person and assign severe malaria
    person = ss.uids([0])
    m.ma_is_infected[person] = True
    m.ma_inf_type[person] = 'severe'

    # put person on treatment
    m.treatment_complicated.apply(person, ZERO)
    assert tx(m, person)[0] != 'none'
    assert m.ma_date_tx[person][0] == sim.ti
    assert m.ma_tx_counter[person][0] > 0

    # run the death event
    die_of_malaria(sim, m, person)

    # should cause death - no cure
    df = sim.population.props
    assert not df.at[0, 'is_alive']
    assert df.at[0, 'cause_of_death'] == "Malaria"

    # -------------- no treatment for severe malaria -------------- #
    # select person and assign severe malaria
    person = ss.uids([1])
    m.ma_is_infected[person] = True
    m.ma_inf_type[person] = 'severe'

    assert tx(m, person)[0] == "none"
    assert np.isnan(m.ma_date_tx[person][0])
    assert m.ma_tx_counter[person][0] == 0

    # run the death event
    die_of_malaria(sim, m, person)

    # should cause death - no cure
    df = sim.population.props
    assert not df.at[1, 'is_alive']
    assert df.at[1, 'cause_of_death'] == "Malaria"


def get_sim(seed):
    """
    get sim with the checks for configuration of properties running in the malaria module
    """
    return make_sim(seed, hs=healthsystem.HealthSystem(cons_availability="all", disable=False))


def test_individual_testing_and_treatment(sim):
    """ test treatment is initiated for clinical malaria case
    """

    sim = get_sim(seed)

    sim.modules['Malaria'].parameters['prob_malaria_case_tests'] = 1.0  # all cases referred for rdt
    sim.modules["Malaria"].parameters["sensitivity_rdt"] = 1.0

    sim.make_initial_population(n=10)
    m = initialise(sim)
    sm = sim.symptommanager

    # -------- clinical infection
    person_id = 0
    person = ss.uids([person_id])

    # assign person_id malaria infection
    infect(m, person, 'clinical')
    sim.demography.age_years[person] = 3

    # assign clinical symptoms and schedule rdt
    m.update()

    assert not np.isnan(m.ma_date_symptoms[person]).any()
    for s in ["fever", "headache", "vomiting", "stomachache"]:
        assert sm.has(person, s).all()

    # check rdt is scheduled
    days = queued(sim, malaria.HSI_Malaria_rdt, person_id)
    assert len(days) and days[0] > sim.ti

    # screen and test person_id
    m.rdt['1a'].apply(person, ZERO)

    # check person diagnosed
    assert m.ma_dx_counter[person][0] == 1

    # check treatment event is scheduled
    days = queued(sim, malaria.HSI_Malaria_Treatment, person_id)
    assert len(days) and days[0] >= sim.ti

    # run treatment event and check person is treated and treatment counter incremented
    assert m.ma_tx_counter[person][0] == 0
    m.treatment.apply(person, ZERO)

    assert m.ma_tx_counter[person][0] == 1
    assert tx(m, person)[0] != 'none'

    # -------- asymptomatic infection
    person_id = 1
    person = ss.uids([person_id])

    # assign person_id malaria
    infect(m, person, 'asym')
    sim.demography.age_years[person] = 3

    # check no clinical symptoms set and no rdt scheduled
    m.update()

    assert not any(sm.has(person, s).any() for s in sm.symptoms)

    # (TLO's test then checked that no rdt is scheduled, but its check could not fail: as in TLO, an rdt is scheduled for
    # anyone whose date of symptoms is today, asymptomatic or not)

    # screen and test person_id
    m.ma_is_infected[person] = True
    m.rdt['1a'].apply(person, ZERO)

    # check person diagnosed (with asym infection but no clinical symptoms)
    assert m.ma_dx_counter[person][0] == 1

    # check treatment event is scheduled
    days = queued(sim, malaria.HSI_Malaria_Treatment, person_id)
    assert len(days) and days[0] >= sim.ti

    # run treatment event and check person is treated and treatment counter incremented
    assert m.ma_tx_counter[person][0] == 0
    m.treatment.apply(person, ZERO)

    assert m.ma_tx_counter[person][0] == 1
    assert tx(m, person)[0] != 'none'

    # -------- severe infection
    person_id = 2
    person = ss.uids([person_id])

    # assign person_id malaria
    infect(m, person, 'severe')
    sim.demography.age_years[person] = 3

    # assign clinical symptoms and schedule rdt
    m.update()

    assert not np.isnan(m.ma_date_symptoms[person]).any()

    # check rdt is scheduled
    days = queued(sim, malaria.HSI_Malaria_rdt, person_id)
    assert len(days) and days[0] > sim.ti

    # screen and test person_id
    m.rdt['1a'].apply(person, ZERO)

    # check person diagnosed
    assert m.ma_dx_counter[person][0] == 1

    # check treatment event is scheduled
    days = queued(sim, malaria.HSI_Malaria_Treatment_Complicated, person_id)
    assert len(days) and days[0] >= sim.ti

    # run treatment event and check person is treated and treatment counter incremented
    assert m.ma_tx_counter[person][0] == 0
    m.treatment_complicated.apply(person, ZERO)

    assert m.ma_tx_counter[person][0] == 1
    assert tx(m, person)[0] != "none"


def test_population_testing_and_treatment(sim):
    """ test treatment is initiated for set of clinical cases
    set of clinical cases -> ensure clinical counter recording correct number
    ensure dx_counter correct
    """

    sim = get_sim(seed)

    sim.modules['Malaria'].parameters['prob_malaria_case_tests'] = 1.0  # all cases referred for rdt
    sim.modules["Malaria"].parameters["sensitivity_rdt"] = 1.0

    pop = 100
    sim.make_initial_population(n=pop)
    m = initialise(sim)

    # Clear the queue of HSIs, and make everyone a clinical case
    clear_queue(sim)
    alive = sim.people.alive.uids
    infect(m, alive, 'clinical')
    m.ma_clinical_counter[alive] = 0
    m.ma_tx[alive] = 'none'

    # assign clinical symptoms and schedule rdt
    m.update()

    assert m.ma_clinical_counter[alive].sum() == pop

    # check one rdt is scheduled for each person
    for person in alive:
        days = queued(sim, malaria.HSI_Malaria_rdt, person)
        assert 1 == (days >= sim.ti).sum()

    # run the rdt for everyone
    m.rdt['1a'].apply(alive, np.zeros(len(alive), dtype=int))

    assert m.ma_clinical_counter[alive].sum() == len(alive)

    # check one treatment event is scheduled for each person
    for person in alive:
        days = queued(sim, malaria.HSI_Malaria_Treatment, person)
        assert 1 == (days >= sim.ti).sum()

    # run the treatment for everyone
    m.treatment.apply(alive, np.zeros(len(alive), dtype=int))

    assert m.ma_tx_counter[alive].sum() == pop


def test_linear_model_for_clinical_malaria(sim):
    sim = get_sim(seed)

    # -------------- Perfect protection through IPTp -------------- #
    # set perfect protection for IPTp against clinical malaria - no cases should occur
    sim.modules['Malaria'].parameters['rr_clinical_malaria_iptp'] = 0

    sim.make_initial_population(n=25)
    m = initialise(sim)

    # make the whole population infected with parasitaemia
    # and therefore eligible for clinical/severe malaria poll
    alive = sim.people.alive.uids
    dem = sim.demography
    dem.district_of_residence[alive] = 'Balaka'  # put everyone in high-risk district
    dem.district_num_of_residence[alive] = dem.district_of_residence[alive]
    m.ma_is_infected[alive] = True
    m.ma_date_infected[alive] = sim.ti
    m.ma_inf_type[alive] = 'asym'
    sim.simplifiedbirths.is_pregnant[alive] = True
    m.ma_iptp[alive] = True

    # run malaria poll
    m.poll()

    # make sure no-one assigned clinical or severe malaria
    assert not np.isin(inf_type(m, alive), ['clinical', 'severe']).any()
