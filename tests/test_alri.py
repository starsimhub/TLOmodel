"""Test file for the Alri module"""
import itertools

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.methods import (
    alri,
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    simplified_births,
    symptommanager,
)
from tlo.methods.alri import (
    BACTERIAL,
    COMPLICATIONS,
    DISEASE_TYPES,
    PATHOGENS,
    VIRAL,
    AlriPropertiesOfOtherModules,
    HSI_Alri_Treatment,
    _make_high_risk_of_death,
    _make_treatment_and_diagnosis_perfect,
    _make_treatment_ineffective,
    _make_treatment_perfect,
    imci_classification,
)
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt

# Default date for the start of simulations
start_date = Date(2010, 1, 1)
SPO2 = ['<90%', '90-92%', '>=93%']

# The characteristics of TLO's test cases, `AlriIncidentCase_Lethal_DangerSigns_Pneumonia` and
# `AlriIncidentCase_NonLethal_Fast_Breathing_Pneumonia` (each lasting 10 days)
LETHAL_DANGER_SIGNS_PNEUMONIA = dict(symptoms=['cough', 'chest_indrawing', 'danger_signs'], oxygen_saturation='<90%', will_die=True)
NON_LETHAL_FAST_BREATHING_PNEUMONIA = dict(symptoms=['cough', 'tachypnoea'], oxygen_saturation='>=93%', will_die=False)


# --- Helpers

def _get_person_id(sim, age_bounds: tuple = (0.0, np.inf)) -> int:
    """Return the person_id of one alive person, who is not infected aged is between the bounds specified
    (inclusively)."""
    df = sim.population.props
    return int(df.loc[
        df.is_alive & ~df['ri_current_infection_status'] & df['age_exact_years'].between(*age_bounds)
        ].index[0])


def get_sim(tmpdir, seed, cons_available, equip_available='all', force_care_seeking=None, hs_kwargs=None, extra=()):
    """Return simulation objection with Alri and other necessary modules registered."""
    sim = Simulation(
        start_date=start_date,
        seed=seed,
        log_config={
            'filename': 'tmp',
            'directory': tmpdir,
            'custom_levels': {
                "*": logging.WARNING,
                "tlo.methods.alri": logging.INFO,
            },
            'suppress_stdout': True,
        },
    )
    sim.register(
        demography.Demography(),
        simplified_births.SimplifiedBirths(),
        enhanced_lifestyle.Lifestyle(),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(force_any_symptom_to_lead_to_healthcareseeking=force_care_seeking),
        healthburden.HealthBurden(),
        healthsystem.HealthSystem(cons_availability=cons_available, equip_availability=equip_available, **(hs_kwargs or {})),
        alri.Alri(log_indivdual=0),
        AlriPropertiesOfOtherModules(),
        *extra,
    )
    return sim


@pytest.fixture
def sim_hs_all_consumables_and_equipment(tmpdir, seed):
    """Return simulation objection with Alri and other necessary modules registered.
    All consumables available"""
    return get_sim(tmpdir=tmpdir, seed=seed, cons_available='all', equip_available='all')


def zero_incidence(sim):
    """ No new cases (TLO's tests clear the event queue, and so the polling event, instead) """
    params = sim.modules['Alri'].parameters
    for p in list(params):
        if p.startswith('base_inc_rate_ALRI_by_'):
            params[p] = [0.0 * v for v in params[p]]


def start(sim, months=3):
    """ Make the sim, ready to run (TLO's `sim.simulate(end_date=start_date)`) """
    sim.initialise(end_date=start_date + pd.DateOffset(months=months))
    return sim.alri


def run_to_day(sim, day):
    """ Run the simulation until the end of a day (in days since the start) """
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(day) + 1))


def incident_case(sim, person, pathogen, seek_care=True):
    """ TLO's AlriIncidentCase, today; with `seek_care=False`, no care is sought for its symptoms (TLO's tests of the
    natural history clear the event queue, so that its HealthSeekingBehaviourPoll never runs) """
    m = sim.alri
    m.ti_onset[person] = sim.ti
    m.ti_onset_pathogen[person] = PATHOGENS.index(pathogen)
    m.onsets()
    if not seek_care:
        sim.symptommanager.get_newly_onset()


def special_case(sim, uids, pathogens, symptoms, oxygen_saturation, will_die):
    """ TLO's test cases, `AlriIncidentCase_Lethal_DangerSigns_Pneumonia` and
    `AlriIncidentCase_NonLethal_Fast_Breathing_Pneumonia`: pneumonia with no co-infection, these symptoms and
    hypoxaemia, lasting 10 days, today (TLO's `apply_characteristics_of_the_case()`) """
    m = sim.alri
    uids = ss.uids(uids)
    today = sim.ti
    m.ri_current_infection_status[uids] = True
    m.ri_primary_pathogen[uids] = np.array([PATHOGENS.index(p) for p in np.broadcast_to(pathogens, len(uids))])
    m.ri_secondary_bacterial_pathogen[uids] = -1
    m.ri_disease_type[uids] = 'pneumonia'
    m.ri_SpO2_level[uids] = oxygen_saturation
    m.ri_on_treatment[uids] = False
    m.ri_start_of_current_episode[uids] = today
    m.ri_end_of_current_episode[uids] = today + 10 + m.pars.days_between_treatment_and_cure
    m.ri_complication_hypoxaemia[uids] = True
    sim.symptommanager.change_symptom(uids, symptoms, '+', m)
    m.ri_scheduled_death_date[uids] = today + 10 if will_die else np.nan
    m.ri_scheduled_recovery_date[uids] = np.nan if will_die else today + 10
    m.track('incident_cases', uids)
    m.trackers['hypoxaemic_cases'] += len(uids)


def queued(sim, person):
    """ The HSIs due for this person in the health system's queue, with the day, info and level of each """
    q = sim.healthsystem.queue
    q.flush()
    rows = np.flatnonzero(q.uids == person)
    return [(q.hsis[q.hsi[i]][0], q.topen[i], q.info[i], q.hsis[q.hsi[i]][1]) for i in rows]


def run_hsi(hsi, person, level, info=0):
    """ Run an HSI for one person now, at a facility level """
    hsi.level = level
    try:
        return hsi.apply(ss.uids([person]), np.array([info]))
    finally:
        hsi.level = hsi.FACILITY_LEVEL


def totals(sim):
    """ The totals of the trackers (TLO's `logging_event.trackers[...].report_current_total()`) """
    return {k: int(np.sum(v)) for k, v in sim.alri.trackers.items()}


def has_alri_symptoms(sim, person):
    sm = sim.symptommanager
    return [s for s in sm.symptoms if sm.caused_by(ss.uids([person]), s, sim.alri)[0]]


def person_props(sim, person):
    return sim.population.props.loc[person]


def check_not_infected(sim, person):
    p = person_props(sim, person)
    assert p['is_alive']
    assert not p['ri_current_infection_status']
    assert pd.isnull(p['ri_primary_pathogen'])
    assert pd.isnull(p['ri_start_of_current_episode'])
    assert pd.isnull(p['ri_scheduled_recovery_date'])
    assert pd.isnull(p['ri_scheduled_death_date'])


def test_integrity_of_linear_models(sim_hs_all_consumables_and_equipment):
    """Run the models to make sure that is specified correctly and can run.
    (TLO's test called each method of its `Models` class; this port has the same models as methods of `Alri`, or within
    its events, so they are checked through those; TLO's check of `_ultimate_treatment_indicated_for_patient()` has no
    counterpart here, as the treatment indicated is decided within the HSI)"""
    sim = sim_hs_all_consumables_and_equipment
    sim.make_initial_population(n=5000)
    m = start(sim)
    others = sim.alripropertiesofothermodules
    alive = sim.people.alive.uids
    under5 = alive[sim.demography.age_years[alive] < 5]

    # --- risk of acquisition:
    # 1) if no vaccine:
    others.va_pneumo_all_doses[alive] = False
    others.va_hib_all_doses[alive] = False
    rr = m.incidence_rr(under5)
    assert (rr > 0).all() and np.isfinite(rr).all()
    assert np.isfinite(m.age_effects).all() and (m.age_effects > 0).all()

    # 2) If there are vaccines: if efficacy of vaccine is perfect, whoever has vaccine should have no infection
    # from Strep_pneumoniae_PCV13 or Hib (with a high incidence, so that there are many new infections)
    m.parameters['rr_Strep_pneum_VT_ALRI_with_PCV13_age<2y'] = 0.0
    m.parameters['rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y'] = 0.0
    m.parameters['rr_Hib_ALRI_with_Hib_vaccine'] = 0.0
    others.va_pneumo_all_doses[alive] = True
    others.va_hib_all_doses[alive] = True
    m.age_effects = m.age_effects * 100
    m.ti_onset[alive] = np.nan
    m.poll()
    new = (~np.isnan(m.ti_onset)).uids
    assert len(new) > 100
    assert not np.isin(m.ti_onset_pathogen[new], [PATHOGENS.index('Strep_pneumoniae_PCV13'), PATHOGENS.index('Hib')]).any()

    # --- disease type and secondary bacterial co-infection, for each pathogen (the vaccine is perfect)
    for patho in PATHOGENS:
        m.ri_current_infection_status[under5] = False
        incident_case(sim, under5, patho)
        disease_type = m.ri_disease_type[under5]
        secondary = m.ri_secondary_bacterial_pathogen[under5]
        assert np.isin(disease_type, range(len(DISEASE_TYPES))).all()
        if patho in VIRAL:
            # viral primary infection- may have a bacterial coinfection or may not; not `Strep_pneumoniae_PCV13`,
            # as all have had the pneumococcal vaccine
            assert np.isin(secondary, [-1, *range(len(BACTERIAL))]).all()
            assert not (secondary == BACTERIAL.index('Strep_pneumoniae_PCV13')).any()
        else:
            assert (secondary == -1).all()

    # --- death
    combos = np.array(list(itertools.product(
        np.arange(0, 5, 1.0), [False, True], range(len(PATHOGENS)), range(len(SPO2)), range(len(COMPLICATIONS)),
        [False, True], [False, True])))
    age, female, path, spo2, comp_i, danger, sam = combos.T
    comp = {c: comp_i == i for i, c in enumerate(COMPLICATIONS)}
    res = m.prob_die(age, female.astype(bool), path.astype(int), spo2.astype(int), comp, np.ones(len(age), bool), danger.astype(bool), sam.astype(bool))
    assert np.isfinite(res).all() and ((0.0 <= res) & (res <= 1.0)).all()

    # Treatment failure:
    # Check that `_prob_treatment_fails` returns a sensible value for all permutations of its arguments.
    for (imci, needs_oxygen, pneumonia, any_comp, cyanosis, hiv, am, antibiotic, oxygen) in itertools.product(
        ('fast_breathing_pneumonia', 'danger_signs_pneumonia', 'chest_indrawing_pneumonia', 'cough_or_cold'),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        ('MAM', 'SAM', 'well'),
        ['1st_line_IV_antibiotics', 'Amoxicillin_tablet_or_suspension_3days', 'Amoxicillin_tablet_or_suspension_5days',
         'Amoxicillin_tablet_or_suspension_7days', ''],
        (False, True),
    ):
        res = m.prob_treatment_fails(imci, needs_oxygen, pneumonia, any_comp, cyanosis, hiv, am, antibiotic, oxygen)
        assert isinstance(res, float) and (0.0 <= res <= 1.0), f"Problem with: {imci, needs_oxygen, antibiotic, oxygen}"


def test_basic_run(sim_hs_all_consumables_and_equipment):
    """Short run of the module using default parameters"""
    sim = sim_hs_all_consumables_and_equipment

    dur = pd.DateOffset(months=1)
    popsize = 100
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=start_date + dur)


@pytest.mark.slow
def test_basic_run_lasting_two_years(sim_hs_all_consumables_and_equipment):
    """Check logging results in a run of the model for two years, including HSI"""
    sim = sim_hs_all_consumables_and_equipment

    dur = pd.DateOffset(years=2)
    popsize = 5000
    sim.make_initial_population(n=popsize)

    # increase death risk
    _make_high_risk_of_death(sim.modules['Alri'])

    sim.simulate(end_date=start_date + dur)

    # Read the log for the population counts of incidence:
    log_counts = parse_log_file(sim.log_filepath)['tlo.methods.alri']['event_counts']
    assert 0 < log_counts['incident_cases'].sum()
    assert 0 < log_counts['recovered_cases'].sum()
    assert 0 < log_counts['deaths'].sum()
    assert 0 < log_counts['cured_cases'].sum()

    # Read the log for the one individual being tracked:
    log_one_person = parse_log_file(sim.log_filepath)['tlo.methods.alri']['log_individual']
    log_one_person['date'] = pd.to_datetime(log_one_person['date'])
    log_one_person = log_one_person.set_index('date')
    assert log_one_person.index.equals(pd.date_range(sim.start_date, sim.end_date - pd.DateOffset(days=1)))
    assert set(log_one_person.columns) == {s.name for s in sim.alri.state_list if not s.name.startswith('ti_')}


def test_alri_polling(sim_hs_all_consumables_and_equipment):
    """Check polling events leads to incident cases"""
    sim = sim_hs_all_consumables_and_equipment

    # get simulation object:
    popsize = 100
    sim.make_initial_population(n=popsize)

    # Make incidence of alri very high :
    params = sim.modules['Alri'].parameters
    for p in list(params):
        if p.startswith('base_inc_rate_ALRI_by_'):
            params[p] = [10 * v for v in params[p]]

    # start simulation, with no cases scheduled
    m = start(sim)
    m.ti_onset[sim.people.alive.uids] = np.nan

    # Run polling event: check that an incident case is produced:
    m.poll()
    assert (~np.isnan(m.ti_onset)).sum() > 0


def nat_hist_sim(sim, will_die, popsize=100):
    """ The sim started, with no new cases, and death certain or impossible for a case """
    sim.make_initial_population(n=popsize)
    zero_incidence(sim)
    m = start(sim)
    # make probability of death 0% or 100%
    m.prob_die = lambda age, *args: np.full(len(age), 1.0 if will_die else 0.0)
    return m


def an_under5(sim):
    df = sim.population.props
    person_id = int(df.loc[df.is_alive & (df['age_years'] < 5)].index[0])
    assert not df.loc[person_id, 'ri_current_infection_status']
    return person_id


def test_nat_hist_recovery(sim_hs_all_consumables_and_equipment):
    """Check: Infection onset --> recovery"""
    sim = sim_hs_all_consumables_and_equipment

    # make probability of symptoms very high
    params = sim.modules['Alri'].parameters
    all_symptoms = {
        'cough', 'difficult_breathing', 'tachypoea', 'chest_indrawing', 'danger_signs'
    }
    for p in list(params):
        if any([p.startswith(f"prob_{symptom}") for symptom in all_symptoms]):
            if isinstance(params[p], (int, float)):
                params[p] = 1.0
            else:
                params[p] = [1.0] * len(params[p])

    nat_hist_sim(sim, will_die=False)
    m = sim.alri

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case:
    pathogen = PATHOGENS[0]
    incident_case(sim, ss.uids([person_id]), pathogen, seek_care=False)

    # Check properties of this individual: (should now be infected and with scheduled_recovery_date)
    person = person_props(sim, person_id)
    assert person['ri_current_infection_status']
    assert person['ri_primary_pathogen'] == pathogen
    assert person['ri_start_of_current_episode'] == sim.date
    assert not pd.isnull(person['ri_scheduled_recovery_date'])
    assert pd.isnull(person['ri_scheduled_death_date'])

    # Check that they have some symptoms caused by ALRI
    assert 0 < len(has_alri_symptoms(sim, person_id))

    # Check that there is a natural recovery scheduled for this person:
    date_of_scheduled_recov = m.ri_scheduled_recovery_date[ss.uids([person_id])][0]
    assert date_of_scheduled_recov > sim.ti

    # Run to the recovery:
    run_to_day(sim, date_of_scheduled_recov)

    # Check properties of this individual: (should now not be infected)
    check_not_infected(sim, person_id)

    # check they they have no symptoms:
    assert 0 == len(has_alri_symptoms(sim, person_id))

    # check it's logged (one infection + one recovery)
    t = totals(sim)
    assert 1 == t['incident_cases']
    assert 1 == t['recovered_cases']
    assert 0 == t['deaths']
    assert 0 == t['cured_cases']


def test_nat_hist_death(sim_hs_all_consumables_and_equipment):
    """Check: Infection onset --> death"""
    sim = sim_hs_all_consumables_and_equipment
    m = nat_hist_sim(sim, will_die=True)

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case:
    pathogen = PATHOGENS[0]
    incident_case(sim, ss.uids([person_id]), pathogen, seek_care=False)

    # Check properties of this individual: (should now be infected and with a scheduled_death_date)
    person = person_props(sim, person_id)
    assert person['ri_current_infection_status']
    assert person['ri_primary_pathogen'] == pathogen
    assert person['ri_start_of_current_episode'] == sim.date
    assert pd.isnull(person['ri_scheduled_recovery_date'])
    assert not pd.isnull(person['ri_scheduled_death_date'])

    # Check that there is a death scheduled for this person:
    date_of_scheduled_death = m.ri_scheduled_death_date[ss.uids([person_id])][0]
    assert date_of_scheduled_death > sim.ti

    # Run to the death:
    run_to_day(sim, date_of_scheduled_death)

    # Check properties of this individual: (should now be dead)
    assert not person_props(sim, person_id)['is_alive']

    # check it's logged (one infection + one death)
    t = totals(sim)
    assert 1 == t['incident_cases']
    assert 0 == t['recovered_cases']
    assert 1 == t['deaths']
    assert 0 == t['cured_cases']


def cure_now(sim, person_id):
    """ TLO's AlriCureEvent, today """
    m = sim.alri
    m.ti_cure[ss.uids([person_id])] = sim.ti
    m.ends()


def test_nat_hist_cure_if_recovery_scheduled(sim_hs_all_consumables_and_equipment):
    """Show that if a cure event is run before when a person was going to recover naturally, it cause the episode to
    end earlier."""
    sim = sim_hs_all_consumables_and_equipment
    m = nat_hist_sim(sim, will_die=False)

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case:
    pathogen = PATHOGENS[0]
    incident_case(sim, ss.uids([person_id]), pathogen, seek_care=False)

    # Check properties of this individual: (should now be infected and with a scheduled_recovery_date)
    person = person_props(sim, person_id)
    assert person['ri_current_infection_status']
    assert person['ri_primary_pathogen'] == pathogen
    assert person['ri_start_of_current_episode'] == sim.date
    assert not pd.isnull(person['ri_scheduled_recovery_date'])
    assert pd.isnull(person['ri_scheduled_death_date'])

    # Check that there is a natural recovery scheduled for this person:
    date_of_scheduled_recov = m.ri_scheduled_recovery_date[ss.uids([person_id])][0]
    assert date_of_scheduled_recov > sim.ti

    # Run a Cure Event
    cure_now(sim, person_id)

    # Check that the person is not infected and is alive still:
    check_not_infected(sim, person_id)

    # Run to the recovery that was originally scheduled - this should have no effect
    run_to_day(sim, date_of_scheduled_recov)
    check_not_infected(sim, person_id)

    # check it's logged (one infection + one cure)
    t = totals(sim)
    assert 1 == t['incident_cases']
    assert 0 == t['recovered_cases']
    assert 0 == t['deaths']
    assert 1 == t['cured_cases']


def test_nat_hist_cure_if_death_scheduled(sim_hs_all_consumables_and_equipment):
    """Show that if a cure event is run before when a person was going to die, it cause the episode to end without
    the person dying."""
    sim = sim_hs_all_consumables_and_equipment
    m = nat_hist_sim(sim, will_die=True)

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case:
    pathogen = PATHOGENS[0]
    incident_case(sim, ss.uids([person_id]), pathogen, seek_care=False)

    # Check properties of this individual:
    person = person_props(sim, person_id)
    assert person['ri_current_infection_status']
    assert person['ri_primary_pathogen'] == pathogen
    assert person['ri_start_of_current_episode'] == sim.date
    assert pd.isnull(person['ri_scheduled_recovery_date'])
    assert not pd.isnull(person['ri_scheduled_death_date'])

    # Check that there is a death scheduled for this person:
    date_of_scheduled_death = m.ri_scheduled_death_date[ss.uids([person_id])][0]
    assert date_of_scheduled_death > sim.ti

    # Run a Cure Event:
    cure_now(sim, person_id)

    # Check that the person is not infected and is alive still:
    check_not_infected(sim, person_id)

    # Run to the death that was originally scheduled - this should have no effect and the person should not die
    run_to_day(sim, date_of_scheduled_death)
    assert person_props(sim, person_id)['is_alive']

    # check it's logged (one infection + one cure)
    t = totals(sim)
    assert 1 == t['incident_cases']
    assert 0 == t['recovered_cases']
    assert 0 == t['deaths']
    assert 1 == t['cured_cases']


def test_immediate_onset_complications(sim_hs_all_consumables_and_equipment):
    """Check that if probability of immediately onsetting complications is 100%, then a person has all those
    complications immediately onset"""
    sim = sim_hs_all_consumables_and_equipment

    popsize = 100
    sim.make_initial_population(n=popsize)

    # make risk of immediate onset complications be 100% (so that person has all the complications)
    params = sim.modules['Alri'].parameters
    params['prob_pulmonary_complications_in_pneumonia'] = 1.0
    params['prob_bacteraemia_in_pneumonia'] = 1.0
    params['prob_progression_to_sepsis_with_bacteraemia'] = 1.0
    for p in list(params):
        if any([p.startswith(f'prob_{c}') for c in COMPLICATIONS]):
            params[p] = 1.0

    # start simulation
    start(sim)

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case for a viral pathogen:
    pathogen = 'other_viral_pathogens'
    incident_case(sim, ss.uids([person_id]), pathogen)

    # Check has some complications ['pneumothorax', 'pleural_effusion', 'hypoxaemia'] are present for pneumonia disease
    # caused by viruses
    df = sim.population.props
    if df.at[person_id, 'ri_disease_type'] == 'pneumonia':
        complications_cols = [
            f"ri_complication_{complication}" for complication in
            ['pneumothorax', 'pleural_effusion', 'hypoxaemia']]
        assert df.loc[person_id, complications_cols].all()

    # Check SpO2<93% if hypoxaemia is present
    if df.at[person_id, 'ri_complication_hypoxaemia']:
        assert df.at[person_id, 'ri_SpO2_level'] != '>=93%'


def test_no_immediate_onset_complications(sim_hs_all_consumables_and_equipment):
    """Check that if probability of immediately onsetting complications is 0%, then a person has none of those
    complications immediately onset
    """
    sim = sim_hs_all_consumables_and_equipment

    popsize = 100

    # make risk of immediate-onset complications be 0%
    params = sim.modules['Alri'].parameters
    params['prob_pulmonary_complications_in_pneumonia'] = 0.0
    params['prob_bacteraemia_in_pneumonia'] = 0.0
    for p in list(params):
        if any([p.startswith(f'prob_{c}') for c in COMPLICATIONS]):
            params[p] = 0.0

    sim.make_initial_population(n=popsize)
    start(sim)

    # Get person to use:
    person_id = an_under5(sim)

    # Run incident case:
    incident_case(sim, ss.uids([person_id]), PATHOGENS[0])

    # Check has no complications following onset (check #1)
    df = sim.population.props
    complications_cols = [f"ri_complication_{complication}" for complication in COMPLICATIONS]
    assert not df.loc[person_id, complications_cols].any()


def make_hw_assesement_perfect(sim):
    p = sim.modules['Alri'].parameters
    p['sensitivity_of_classification_of_fast_breathing_pneumonia_facility_level0'] = 1.0
    p['sensitivity_of_classification_of_danger_signs_pneumonia_facility_level0'] = 1.0
    p['sensitivity_of_classification_of_non_severe_pneumonia_facility_level1'] = 1.0
    p['sensitivity_of_classification_of_severe_pneumonia_facility_level1'] = 1.0
    p['sensitivity_of_classification_of_non_severe_pneumonia_facility_level2'] = 1.0
    p['sensitivity_of_classification_of_severe_pneumonia_facility_level2'] = 1.0


def test_classification_based_on_symptoms_and_imci(sim_hs_all_consumables_and_equipment):
    """Check that the classification of disease used for the treatment decision is the expected one: the IMCI
    classification from the symptoms (given by a perfect health worker), unless an oximeter shows that oxygen is
    needed, when it is 'danger_signs_pneumonia'."""
    sim = sim_hs_all_consumables_and_equipment
    make_hw_assesement_perfect(sim)
    sim.make_initial_population(n=1000)
    zero_incidence(sim)
    m = start(sim)
    hsi = m.outpatient

    # Construct examples of the correct classification of disease, given a range of symptoms, age and facility level
    imci_classification_on_symptoms = (
        # -- Children older than 2 months
        ('chest_indrawing_pneumonia', {'symptoms': ['chest_indrawing'], 'child_is_younger_than_2_months': False}),
        ('chest_indrawing_pneumonia', {'symptoms': ['chest_indrawing', 'tachypnoea'], 'child_is_younger_than_2_months': False}),
        ('fast_breathing_pneumonia', {'symptoms': ['tachypnoea'], 'child_is_younger_than_2_months': False}),
        ('danger_signs_pneumonia', {'symptoms': ['danger_signs'], 'child_is_younger_than_2_months': False}),
        ('danger_signs_pneumonia', {'symptoms': ['danger_signs', 'chest_indrawing'], 'child_is_younger_than_2_months': False}),
        ('chest_indrawing_pneumonia', {'symptoms': ['chest_indrawing'], 'child_is_younger_than_2_months': False}),

        # -- Children younger than 2 months
        ('danger_signs_pneumonia', {'symptoms': ['danger_signs', 'chest_indrawing'], 'child_is_younger_than_2_months': True}),
        ('fast_breathing_pneumonia', {'symptoms': ['tachypnoea'], 'child_is_younger_than_2_months': True}),
        ('cough_or_cold', {'symptoms': ['cough'], 'child_is_younger_than_2_months': True}),
        ('danger_signs_pneumonia', {'symptoms': ['cough', 'danger_signs', 'difficult_breathing', 'fever', 'chest_indrawing'],
                                    'child_is_younger_than_2_months': True}),
    )

    recognised_classifications = {
        'fast_breathing_pneumonia',
        'chest_indrawing_pneumonia',
        'danger_signs_pneumonia',
        'cough_or_cold',
    }
    assert set([x[0] for x in imci_classification_on_symptoms]).issubset(recognised_classifications)

    person_id = an_under5(sim)
    person = ss.uids([person_id])
    for _correct_imci_classification_on_symptoms, chars in imci_classification_on_symptoms:
        # The IMCI classification from the symptoms
        imci = imci_classification(chars['child_is_younger_than_2_months'], lambda s: s in chars['symptoms'])
        assert _correct_imci_classification_on_symptoms == imci

        # If no oximeter is used, and perfect HW assessment: classification should be the IMCI classification
        # (whatever the oxygen saturation, which the health worker can't see), at level '1b' (as '2')
        hsi.level = '2'
        assert _correct_imci_classification_on_symptoms == hsi.health_worker_classification(person, np.array([imci], dtype=object))[0]
        hsi.level = hsi.FACILITY_LEVEL

    # If oximeter available and does need oxygen, then classification should be the 'danger_signs_pneumonia': with
    # only a cough (so 'cough_or_cold'), the outpatient appointment sends the child to in-patient care
    special_case(sim, person, PATHOGENS[0], ['cough'], '<90%', will_die=True)
    sim.healthsystem.queue = healthsystem.Queue()
    run_hsi(hsi, person_id, level='2')
    assert [h.TREATMENT_ID for h, *_ in queued(sim, person_id)] == ['Alri_Pneumonia_Treatment_Inpatient']


def test_do_effects_of_alri_treatment(sim_hs_all_consumables_and_equipment):
    """Check that running `do_alri_treatment` can prevent a death from occurring."""
    sim = sim_hs_all_consumables_and_equipment
    popsize = 100
    sim.make_initial_population(n=popsize)
    zero_incidence(sim)

    # Make treatment perfect
    _make_treatment_and_diagnosis_perfect(sim.modules['Alri'])

    # start simulation
    m = start(sim, months=2)

    # Get person to use (not currently infected) aged between 2 months and 5 years and not infected:
    person_id = _get_person_id(sim, (2.0 / 12.0, 5.0))
    person = ss.uids([person_id])

    # Make the incident case one that should cause 'severe_pneumonia' to need to be provided
    pathogen = PATHOGENS[0]
    special_case(sim, person, pathogen, **LETHAL_DANGER_SIGNS_PNEUMONIA)

    # Check properties of this individual:
    p = person_props(sim, person_id)
    assert p['ri_current_infection_status']
    assert p['ri_primary_pathogen'] == pathogen
    assert p['ri_start_of_current_episode'] == sim.date
    assert pd.isnull(p['ri_scheduled_recovery_date'])
    assert not pd.isnull(p['ri_scheduled_death_date'])

    # Check that there is a death scheduled for this person:
    date_of_scheduled_death = m.ri_scheduled_death_date[person][0]
    assert date_of_scheduled_death > sim.ti

    # Run the 'do_alri_treatment' function (as if from the HSI)
    m.do_effects_of_treatment(person, np.array(['1st_line_IV_antibiotics']), np.array([True]))

    # Run to the death that was originally scheduled - this should have no effect and the person should not die
    run_to_day(sim, date_of_scheduled_death)
    p = person_props(sim, person_id)
    assert p['is_alive']
    assert p['ri_current_infection_status']

    # Check that a cure has been scheduled, and run to it
    cure_day = m.ti_cure[person][0]
    assert cure_day > sim.ti
    run_to_day(sim, cure_day)

    # Check that the person is not infected and is alive still:
    check_not_infected(sim, person_id)

    # check it's logged (one infection + one cure)
    t = totals(sim)
    assert 1 == t['incident_cases']
    assert 0 == t['recovered_cases']
    assert 0 == t['deaths']
    assert 1 == t['cured_cases']


def test_severe_pneumonia_referral_from_hsi_first_appts(sim_hs_all_consumables_and_equipment):
    """Check that a person is scheduled a treatment HSI following a presentation at
    HSI_GenericFirstApptAtFacilityLevel0 with severe pneumonia."""
    sim = sim_hs_all_consumables_and_equipment

    popsize = 100
    sim.make_initial_population(n=popsize)
    zero_incidence(sim)
    m = start(sim)
    sim.healthsystem.queue = healthsystem.Queue()

    # Get person to use (not currently infected) aged between 2 months and 5 years and not infected:
    person_id = _get_person_id(sim, (2.0 / 12.0, 5.0))

    # Give this person severe pneumonia:
    special_case(sim, ss.uids([person_id]), PATHOGENS[0], **LETHAL_DANGER_SIGNS_PNEUMONIA)

    # Check infected and not on treatment:
    assert not m.ri_on_treatment[ss.uids([person_id])][0]

    # Run the healthcare seeking behaviour poll
    sim.healthseekingbehaviour._day()

    # Check that the person has an Emergency Generic HSI scheduled
    generic = [(h, info, lvl) for h, _, info, lvl in queued(sim, person_id) if isinstance(h, HSI_GenericEmergencyFirstAppt)]
    assert len(generic)

    # Run generic appt and check that there is an Outpatient `HSI_Alri_Treatment` scheduled
    h, info, lvl = generic[0]
    run_hsi(h, person_id, level=lvl, info=info)

    hsi1 = [(h, info, lvl) for h, _, info, lvl in queued(sim, person_id) if isinstance(h, HSI_Alri_Treatment)]
    assert hsi1[0][0].TREATMENT_ID == 'Alri_Pneumonia_Treatment_Outpatient'

    # Check not on treatment before referral:
    assert not m.ri_on_treatment[ss.uids([person_id])][0]

    # run the first outpatient HSI ... which will lead to an in-patient HSI being scheduled
    h, info, lvl = hsi1[0]
    run_hsi(h, person_id, level=lvl, info=info)

    hsi2 = [(h, info, lvl) for h, _, info, lvl in queued(sim, person_id)
            if isinstance(h, HSI_Alri_Treatment) and h.TREATMENT_ID == 'Alri_Pneumonia_Treatment_Inpatient']
    h, info, lvl = hsi2[0]
    run_hsi(h, person_id, level=lvl, info=info)

    # Check that the person is now on treatment
    assert m.ri_on_treatment[ss.uids([person_id])][0]


def generate_hsi_sequence(sim, case, age_of_person_under_2_months=False, treatment_effect='perfectly_effective'):
    """For a given simulation, let one person be affected by Alri, and record all the HSI that they have.
    (TLO's test read them from the health system's per-HSI log, which this port does not have: they are recorded here
    as each HSI runs, with the facility level the health system logs, as TLO's, levels 1b and 2 merged as '2')"""

    def make_non_emergency_hsi_happen_immediately(sim):
        """Set the delay between symptoms onset and the generic HSI occurring to the least possible number of days."""
        sim.modules['HealthSeekingBehaviour'].parameters['max_days_delay_to_generic_HSI_after_symptoms'] = 0

    def make_population_children_only(sim):
        """Make the population be composed only of children."""
        sim.modules['Demography'].parameters['max_age_initial'] = 5

    def force_any_symptom_to_lead_to_healthcareseeking(sim):
        sim.modules['HealthSeekingBehaviour'].parameters['force_any_symptom_to_lead_to_healthcareseeking'] = True

    def make_all_non_emergency_care_seeking_go_first_to_level_0(sim):
        sim.modules['HealthSeekingBehaviour'].parameters['prob_non_emergency_care_seeking_by_level'] = [1.0, 0.0, 0.0, 0.0]

    def make_followup_treatment_always_happen(sim):
        sim.modules['Alri'].parameters['prob_for_followup_if_treatment_failure'] = 1.0

    make_population_children_only(sim)
    make_hw_assesement_perfect(sim)
    make_non_emergency_hsi_happen_immediately(sim)
    force_any_symptom_to_lead_to_healthcareseeking(sim)
    make_all_non_emergency_care_seeking_go_first_to_level_0(sim)
    make_followup_treatment_always_happen(sim)

    # Control effectiveness of treatment:
    if treatment_effect == "perfectly_effective":
        _make_treatment_perfect(sim.modules['Alri'])
    elif treatment_effect == "perfectly_ineffective":
        _make_treatment_ineffective(sim.modules['Alri'])

    # No other cases (TLO's test replaced Alri's `initialise_simulation()`, so that there was no polling event)
    zero_incidence(sim)

    sim.make_initial_population(n=5000)
    sim.initialise(end_date=Date(2010, 3, 1))

    # Let one person have the disease, at the start
    if not age_of_person_under_2_months:
        # Get person to use (not currently infected) aged between 2 months and 5 years and not infected:
        person_id = _get_person_id(sim, (2.0 / 12.0, 5.0))
    else:
        person_id = _get_person_id(sim, (0.0, 1.99 / 12.0))
    special_case(sim, ss.uids([person_id]), PATHOGENS[0], **case)

    # Record each HSI the person has, as it runs
    hsis = [sim.healthseekingbehaviour.non_emergency, sim.healthseekingbehaviour.emergency,
            sim.alri.outpatient, sim.alri.inpatient, sim.alri.followup]
    record = []
    for hsi in hsis:
        def apply(uids, info, hsi=hsi, apply=hsi.apply):
            if person_id in uids:
                record.append((hsi.TREATMENT_ID, healthsystem.merged(hsi.level)))
            return apply(uids, info)
        hsi.apply = apply

    sim.run_simulation_to(to_date=Date(2010, 3, 1))
    return record


@pytest.mark.slow
def test_treatment_pathway_if_all_consumables_mild_case(tmpdir, seed):
    """Examine the treatment pathway for a person with a particular category of disease if consumables are available."""
    # Mild case (fast_breathing_pneumonia) and available consumables --> treatment at level 0, following non-emergency
    # appointment. If treatment is perfect there will be no follow-up, but if treatment is completely ineffective there
    # will be a follow-up appointment.

    # - If Treatments Works --> No follow-up
    assert [
               ('FirstAttendance_NonEmergency', '0'),
               ('Alri_Pneumonia_Treatment_Outpatient', '0'),
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=NON_LETHAL_FAST_BREATHING_PNEUMONIA,
                                      treatment_effect='perfectly_effective')

    # - If Treatment Does Not Work --> One follow-up as an inpatient.
    assert [
               ('FirstAttendance_NonEmergency', '0'),
               ('Alri_Pneumonia_Treatment_Outpatient', '0'),
               ('Alri_Pneumonia_Treatment_Inpatient_Followup', '1a'),  # follow-up as in-patient at next level up.
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=NON_LETHAL_FAST_BREATHING_PNEUMONIA,
                                      treatment_effect='perfectly_ineffective')


@pytest.mark.slow
def test_treatment_pathway_if_all_consumables_severe_case(seed, tmpdir):
    """Examine the treatment pathway for a person with a particular category of disease if consumables are available."""
    # Severe case and available consumables --> treatment as in-patient at level 1b, following emergency appointment
    # and referral. If treatment is perfect there will be no follow-up, but if treatment is completely ineffective
    # there will be a follow-up appointment.

    # If the child is older than 2 months (classification will be `danger_signs_pneumonia`).
    # - If Treatments Works --> No follow-up
    assert [
               ('FirstAttendance_Emergency', '2'),  # <-- these would all be '1b' if levels '1b' and '2' are separate
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient', '2'),
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=LETHAL_DANGER_SIGNS_PNEUMONIA,
                                      treatment_effect='perfectly_effective',
                                      ), \
        "Problem when child is younger than 2months old and treatment does work"

    # - If Treatment Does Not Work --> One follow-up as an inpatient.
    assert [
               ('FirstAttendance_Emergency', '2'),   # <-- these would all be '1b' if levels '1b' and '2' are separate
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient_Followup', '2')
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=LETHAL_DANGER_SIGNS_PNEUMONIA,
                                      treatment_effect='perfectly_ineffective',
                                      ), \
        "Problem when child is younger than 2months old and treatment does not work"

    # If the child is younger than 2 months
    # - If Treatments Works --> No follow-up
    assert [
               ('FirstAttendance_Emergency', '2'),   # <-- these would all be '1b' if levels '1b' and '2' are separate
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient', '2'),
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=LETHAL_DANGER_SIGNS_PNEUMONIA,
                                      age_of_person_under_2_months=True,
                                      treatment_effect='perfectly_effective',), \
        "Problem when child is older than 2months old and treatment does work"

    # - If Treatment Does Not Work --> One follow-up as an inpatient.
    assert [
               ('FirstAttendance_Emergency', '2'),   # <-- these would all be '1b' if levels '1b' and '2' are separate
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient', '2'),
               ('Alri_Pneumonia_Treatment_Inpatient_Followup', '2'),
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='all'),
                                      case=LETHAL_DANGER_SIGNS_PNEUMONIA,
                                      age_of_person_under_2_months=True,
                                      treatment_effect='perfectly_ineffective',), \
        "Problem when child is older than 2months old and treatment does not work"


@pytest.mark.slow
def test_treatment_pathway_if_no_consumables_mild_case(seed, tmpdir):
    """Examine the treatment pathway for a person with a particular category of disease if consumables are available."""
    # Mild case (fast_breathing_pneumonia) and not available consumables --> successive referrals up to level 2,
    # following non-emergency appointment, plus follow-up appointment because treatment was not successful.
    assert [
               ('FirstAttendance_NonEmergency', '0'),
               ('Alri_Pneumonia_Treatment_Outpatient', '0'),
               ('Alri_Pneumonia_Treatment_Outpatient', '1a'),  # <-- referral due to lack of consumables
               # ('Alri_Pneumonia_Treatment_Outpatient', '1b'),  # <-- referral due to lack of consumables
               #                                                    (would occur if levels '1b' and '2' are separate)
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),  # <-- referral due to lack of consumables
               ('Alri_Pneumonia_Treatment_Inpatient_Followup', '2'),  # <-- follow-up because treatment not successful
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='none'),
                                      case=NON_LETHAL_FAST_BREATHING_PNEUMONIA,
                                      treatment_effect='perfectly_ineffective')


@pytest.mark.slow
def test_treatment_pathway_if_no_consumables_severe_case(seed, tmpdir):
    """Examine the treatment pathway for a person with a particular category of disease if consumables are available."""
    # Severe case and not available consumables --> successive referrals up to level 2, following emergency
    # appointment, plus follow-up appointment because treatment was not successful.
    assert [
               ('FirstAttendance_Emergency', '2'),
               ('Alri_Pneumonia_Treatment_Outpatient', '2'),
               # ('Alri_Pneumonia_Treatment_Inpatient', '1b'),  # <-- would occur if levels '1b' and '2' are separate
               ('Alri_Pneumonia_Treatment_Inpatient', '2'),  # <-- referral due to lack of consumables
               ('Alri_Pneumonia_Treatment_Inpatient_Followup', '2'),  # <-- follow-up because treatment not successful
           ] == generate_hsi_sequence(sim=get_sim(seed=seed, tmpdir=tmpdir, cons_available='none'),
                                      case=LETHAL_DANGER_SIGNS_PNEUMONIA)


class EveryoneGetsAlri(Module):
    """Dummy module that will cause everyone to have Alri from the first day of the simulation (with a pathogen at
    random), or with `case`, a case with these characteristics"""
    INIT_DEPENDENCIES = {'Alri'}

    def __init__(self, name=None, case=None, **kwargs):
        super().__init__(name=name)
        self.case = case
        self.rng_pathogen = ss.randint(0, len(PATHOGENS), name='dummy_alri_pathogen')

    def init_post(self):
        super().init_post()
        m = self.sim.alri
        alive = self.sim.people.alive.uids
        pathogens = self.rng_pathogen.rvs(alive)
        if self.case is None:
            m.ti_onset[alive] = 0
            m.ti_onset_pathogen[alive] = pathogens
        else:
            special_case(self.sim, alive, np.array(PATHOGENS)[pathogens], **self.case)


@pytest.mark.slow
def test_impact_of_all_hsi(seed, tmpdir):
    """Test that when there are no HSI for ALRI allowed, or there is no healthcare seeking, that there are deaths to
    Alri; but also that hen when HSI are allowed and treatment is perfect, that there are ZERO deaths among large
    cohort of infected persons."""

    def get_number_of_deaths_from_cohort_of_children_with_alri(
        force_any_symptom_to_lead_to_healthcareseeking=False,
        do_make_treatment_perfect=False,
        disable_and_reject_all=False
    ) -> int:
        """Run a cohort of children all with newly onset Alri and return number of them that die from Alri (excluding
        those with oxygen saturation of 90-92% or >=93%, which is never treated according to this module)."""
        popsize = 10_000
        sim = get_sim(tmpdir, seed, cons_available='all', equip_available='all',
                      force_care_seeking=force_any_symptom_to_lead_to_healthcareseeking,
                      hs_kwargs=dict(disable_and_reject_all=disable_and_reject_all), extra=[EveryoneGetsAlri()])

        # Make entire population under five years old
        sim.modules['Demography'].parameters['max_age_initial'] = 5

        # Set high risk of death
        _make_high_risk_of_death(sim.modules['Alri'])

        if do_make_treatment_perfect:
            _make_treatment_and_diagnosis_perfect(sim.modules['Alri'])

        sim.make_initial_population(n=popsize)
        sim.simulate(end_date=start_date + pd.DateOffset(months=1))

        # Return number of children who have died with a cause of Alri (excluding those who die with oxygen saturation
        # 90-92%, or >=93% for which there is no oxygen provided, and so die even if treatment is perfect).
        return sim.alri.trackers['deaths_among_persons_with_SpO2<90%']

    # Some deaths when all HSI are disallowed
    assert 0 < get_number_of_deaths_from_cohort_of_children_with_alri(
        disable_and_reject_all=True,
    )

    # Some deaths with imperfect treatment and default healthcare seeking
    assert 0 < get_number_of_deaths_from_cohort_of_children_with_alri(
        force_any_symptom_to_lead_to_healthcareseeking=False,
        do_make_treatment_perfect=False,
    )

    # Some deaths with imperfect treatment and perfect healthcare seeking
    assert 0 < get_number_of_deaths_from_cohort_of_children_with_alri(
        force_any_symptom_to_lead_to_healthcareseeking=True,
        do_make_treatment_perfect=False,
    )

    # No deaths with perfect healthcare seeking and perfect treatment
    assert 0 == get_number_of_deaths_from_cohort_of_children_with_alri(
        force_any_symptom_to_lead_to_healthcareseeking=True,
        do_make_treatment_perfect=True,
    )


@pytest.mark.slow
def test_specific_effect_of_pulse_oximeter_and_oxgen_for_danger_signs_pneumonia(seed, tmpdir):
    """Check that there are fewer deaths to those that have AlriIncidentCase_Lethal_DangerSigns_Pneumonia overall when
     pulse-oximeter and oxygen are available."""

    def get_number_of_deaths_from_cohort_of_children_with_alri(
        pulse_oximeter_and_oxygen_is_available=False,
        do_make_treatment_perfect=False,
    ) -> int:
        """Run a cohort of children all with newly onset lethal danger_signs pneumonia Alri and return number of them
         that die from Alri. All HSI run and there is perfect healthcare seeking, all consumables are available,
         except for the pulse_oximeter/oxygen for which the availability is determined by these parameters."""
        popsize = 1_000
        sim = get_sim(tmpdir, seed, cons_available='all', equip_available='all', force_care_seeking=True,
                      extra=[EveryoneGetsAlri(case=LETHAL_DANGER_SIGNS_PNEUMONIA)])

        # Make entire population under five years old
        sim.modules['Demography'].parameters['max_age_initial'] = 5

        if do_make_treatment_perfect:
            _make_treatment_and_diagnosis_perfect(sim.modules['Alri'])

        if pulse_oximeter_and_oxygen_is_available:
            sim.modules['Alri'].parameters['pulse_oximeter_and_oxygen_is_available'] = 'Yes'
        else:
            sim.modules['Alri'].parameters['pulse_oximeter_and_oxygen_is_available'] = 'No'

        sim.make_initial_population(n=popsize)
        sim.simulate(end_date=start_date + pd.DateOffset(months=1))

        # Check that over-riding of consumables works (looking only at oxygen_therapy)
        item_codes_oxygen_therapy = set(sim.alri.cons['Oxygen_Therapy'].keys())
        summary = sim.healthsystem.cons_summary
        if pulse_oximeter_and_oxygen_is_available:
            assert item_codes_oxygen_therapy.intersection(summary['Available'].keys())
            assert not item_codes_oxygen_therapy.intersection(summary['NotAvailable'].keys())
        else:
            assert not item_codes_oxygen_therapy.intersection(summary['Available'].keys())
            assert item_codes_oxygen_therapy.intersection(summary['NotAvailable'].keys())

        # Return number of children who have died with a cause of Alri
        return int(sim.alri.trackers['deaths'].sum())

    def compare_deaths_with_and_without_pulse_oximeter_and_oxygen(do_make_treatment_perfect):
        """Check that the number of deaths when the pulse oximeter and oxygen are not available is GREATER than when
         they are available."""
        num_deaths_no_po_or_ox = get_number_of_deaths_from_cohort_of_children_with_alri(
            pulse_oximeter_and_oxygen_is_available=False,
            do_make_treatment_perfect=do_make_treatment_perfect,
        )

        num_deaths_with_po_and_ox = get_number_of_deaths_from_cohort_of_children_with_alri(
            pulse_oximeter_and_oxygen_is_available=True,
            do_make_treatment_perfect=do_make_treatment_perfect,
        )

        assert num_deaths_no_po_or_ox > num_deaths_with_po_and_ox, \
            f"There were not fewer deaths when the oximeter and oxygen were available, assuming" \
            f" {do_make_treatment_perfect=}"

    compare_deaths_with_and_without_pulse_oximeter_and_oxygen(do_make_treatment_perfect=False)
    # N.B. The comparison with treatment being perfect would not make sense, as there would be zero deaths even without
    # oxygen.
