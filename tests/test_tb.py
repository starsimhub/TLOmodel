""" Tests for the TB Module """

import numpy as np
import pandas as pd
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
    hiv,
    simplified_births,
    symptommanager,
    tb,
)

start_date = Date(2010, 1, 1)
ZERO = np.zeros(1, dtype=int)  # The `info` of one entry, for calling an HSI's apply()
SYMPTOM_LIST = ["fever", "respiratory_symptoms", "fatigue", "night_sweats"]


def get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True, cons_availability='all'):
    """
    get sim with the checks for configuration of properties running in the TB module
    (TLO's test could also make one with the maternal modules, which no test used)
    """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(disable=disable_HS, cons_availability=cons_availability),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 epi.Epi(),
                 hiv.Hiv(),
                 tb.Tb(),
                 )
    return sim


def start_sim(sim, end_date=Date(2011, 1, 1)):
    """ Complete all the initialisation steps (dxtests etc: TLO's `simulate()` for 0 days); nothing has run yet """
    sim.initialise(end_date=end_date)
    return sim.tb


def queued(sim, hsi_class, person):
    """ The days on which an HSI of this type is due for this person, from the health system's queue """
    q = sim.healthsystem.queue
    q.flush()
    codes = [i for i, (h, _) in enumerate(q.hsis) if type(h) is hsi_class]
    return q.topen[np.isin(q.hsi, codes) & (q.uids == person)]


def events(module, kind, person):
    """ The days of the events of a kind scheduled for this person, in the module's own queue """
    q = module.events.q.get(kind)
    return np.zeros(0) if q is None else q[1][q[0] == person]


def run_hsi(hsi, person, level=None, info=None):
    """ Run an HSI for one person now, at a facility level (default: the HSI's own) """
    hsi.level = level or hsi.FACILITY_LEVEL
    info = ZERO if info is None else info
    try:
        hsi.apply(person, info)
    finally:
        hsi.level = hsi.FACILITY_LEVEL


def screen(t, person, level='1a'):
    """ TLO's HSI_Tb_ScreeningAndRefer for one person, at level 1a or 2; returns the footprint it used """
    key = t.screening_hsi.new(1, facility=0 if level == '1a' else 1)
    run_hsi(t.screening_hsi, person, level='1a' if level == '1a' else '2', info=key)
    return t.screening_hsi[key[0]]


def start_treatment(t, person, level='1a'):
    run_hsi(t.treatment_hsi, person, level=level)


def make_active(sim, person, strain='ds', smear=True, age=20, hiv_inf=False):
    """ Give a person active TB, with its symptoms """
    t = sim.tb
    t.tb_inf[person] = 'active'
    t.tb_strain[person] = strain
    t.tb_date_active[person] = sim.ti
    t.tb_smear[person] = smear
    sim.demography.age_years[person] = age
    sim.people.age[person] = age
    sim.hiv.hv_inf[person] = hiv_inf
    if not hiv_inf:
        sim.hiv.hv_diagnosed[person] = False
    sim.symptommanager.clear_symptoms(person, sim.hiv)  # (Only TB's symptoms)
    sim.symptommanager.change_symptom(person, SYMPTOM_LIST, '+', t)


def a_year_ago(sim, person):
    """ As if the person's treatment and tests were a year ago (TLO's test moves `sim.date` on to 2010-12-31 instead) """
    t = sim.tb
    for arr in [t.tb_date_treated, t.tb_date_tested, t.tb_date_active, t.tb_date_diagnosed]:
        arr[person] = arr[person] - 364


def labels(arr, uids):
    return np.array(arr.labels(uids))


def check_config_of_properties(sim):
    """ The checks of TLO's `Tb.check_config_of_properties()`: the properties are configured consistently """
    df = sim.population.props
    df_alive = df.loc[df.is_alive]

    def is_subset(col_for_set, col_for_subset):
        return set(col_for_subset.loc[col_for_subset].index).issubset(col_for_set.loc[col_for_set].index)

    # Check that core properties of current status are never None/NaN/NaT
    for col in ['tb_inf', 'tb_strain', 'tb_smear', 'tb_on_treatment', 'tb_treatment_regimen', 'tb_ever_treated', 'tb_on_ipt']:
        assert not df_alive[col].isna().any()

    # Check that the core TB properties are 'nested' in the way expected.
    assert is_subset(col_for_set=(df_alive.tb_inf != "uninfected"), col_for_subset=df_alive.tb_diagnosed)
    assert is_subset(col_for_set=df_alive.tb_diagnosed, col_for_subset=df_alive.tb_on_treatment)

    # Check that if person is infected, the dates of active TB is NOT missing
    assert not df.loc[(df.tb_inf == "active"), "tb_date_active"].isna().all()


# simple checks
def test_basic_run(seed):
    """ test basic run and properties assigned correctly
    """

    end_date = Date(2012, 12, 31)
    popsize = 1000

    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # Make the population
    sim.make_initial_population(n=popsize)
    start_sim(sim, end_date=end_date)

    df = sim.population.props

    # check properties assigned correctly for baseline population
    # should be no latent infections, no active infections
    num_latent = len(df[(df.tb_inf == 'latent') & df.is_alive])
    assert num_latent == 0

    assert not pd.isnull(df.loc[~df.date_of_birth.isna(), [
        'tb_inf',
        'tb_strain',
        'tb_date_latent']
                         ]).all().all()

    # no-one should be on tb treatment yet
    assert not df.tb_on_treatment.any()
    assert pd.isnull(df.tb_date_treated).all()

    # run the simulation
    sim.run_simulation_to(to_date=end_date)

    df = sim.population.props  # updated dataframe

    # some should have treatment dates
    assert not pd.isnull(df.loc[~df.date_of_birth.isna() & df.is_alive, [
        'tb_on_treatment',
        'tb_date_treated',
        'tb_ever_treated',
        'tb_diagnosed']
                         ]).all().all()


# check natural history of TB infection
def test_natural_history(seed):
    """
    test natural history and progression
    """

    popsize = 1000

    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # set very high incidence rates for poll
    sim.modules['Tb'].parameters['scaling_factor_WHO'] = 50
    rates = sim.modules["Tb"].parameters["rate_testing_active_tb"].copy()
    rates["treatment_coverage"] = 100
    sim.modules["Tb"].parameters["rate_testing_active_tb"] = rates
    sim.modules['Tb'].parameters['prop_smear_positive'] = 1.0
    sim.modules['Tb'].parameters['prop_smear_positive_hiv'] = 1.0

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)

    # run TB polling event to schedule progression to active stage
    t.active_case_poll()

    df = sim.population.props

    # some should have TbActiveEvent date scheduled
    assert not pd.isnull(df.loc[~df.date_of_birth.isna() & df.is_alive, [
        'tb_scheduled_date_active']]).all().all()

    # select one person with scheduled active date (an adult not diagnosed with HIV, so that they have a sputum test at
    # level 1a below, rather than a referral for Xpert or an x-ray)
    tb_case = df.loc[df.is_alive & ~pd.isnull(df.tb_scheduled_date_active) & (df.age_years >= 15) & ~df.hv_diagnosed].index[0]
    person = ss.uids([tb_case])

    # change scheduled date active to now
    t.tb_scheduled_date_active[person] = sim.ti

    # run TbActiveEvent
    t.become_active()

    # check properties set
    assert labels(t.tb_inf, person)[0] == 'active'
    assert t.tb_date_active[person][0] == sim.ti
    assert t.tb_smear[person][0]

    # check for TB-related symptoms
    for s in SYMPTOM_LIST:
        assert sim.symptommanager.has(person, s).all()

    # Check person_id has a ScreeningAndRefer event scheduled by TbActiveEvent
    days = queued(sim, tb.HSI_Tb_ScreeningAndRefer, tb_case)
    assert len(days) and days[0] > sim.ti

    # test and treat this person
    screen(t, person)
    start_treatment(t, person)

    assert not np.isnan(t.tb_date_tested[person][0])
    assert t.tb_diagnosed[person][0]
    assert t.tb_on_treatment[person][0]
    assert t.tb_date_treated[person][0] == sim.ti


def test_treatment_schedule(seed):
    """ test treatment schedules
    check dates of follow-up appts following schedule
    check treatment ends at appropriate time
    """

    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # Make the population
    sim.make_initial_population(n=popsize)

    # change prob treatment success for tb treatment end checks
    # (TLO's test set 'prob_tx_success_new', a parameter TLO's Tb did not have)
    sim.modules['Tb'].parameters['prob_tx_success_ds'] = 1.0

    t = start_sim(sim)
    person_id = 0
    person = ss.uids([person_id])

    # assign person_id active tb, with symptoms
    make_active(sim, person)

    # screen and test person_id
    screen(t, person)

    assert not np.isnan(t.tb_date_tested[person][0])
    assert t.tb_diagnosed[person][0]
    assert not t.tb_diagnosed_mdr[person][0]

    # schedule treatment start
    # this schedules HSI_Tb_FollowUp
    start_treatment(t, person)

    # check follow-up event is scheduled
    days = queued(sim, tb.HSI_Tb_FollowUp, person_id)
    assert len(days) and days[0] > sim.ti

    # end treatment, as if a year later, so person will be ready to stop treatment
    a_year_ago(sim, person)
    t.end_treatment()

    # check individual properties consistent with treatment end
    assert not t.tb_on_treatment[person][0]
    assert not t.tb_treated_mdr[person][0]
    assert labels(t.tb_strain, person)[0] == 'ds'  # should not have changed


def test_record_of_appt_of_tb_start_treatment_hsi(seed):
    """
    This is to test the appointment footprint recorded with the trigger of HSI_Tb_StartTreatment:
    if consumables are available, the HSI is scheduled only once and the footprint should be TBNew;
    if consumables are not available, the HSI is scheduled repeatedly where the first footprint is TBNew
    and the rest should be PharmDispensing.
    """

    def get_appt_footprints(_consumables_availability):
        """
        The numbers of each footprint the health system records for HSI_Tb_StartTreatment, for one person
        (TLO's test read them, in order, from the per-HSI log, which this port does not have)
        """
        popsize = 1
        sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=False,
                      cons_availability=_consumables_availability)

        # Make the population
        sim.make_initial_population(n=popsize)
        t = start_sim(sim, end_date=start_date + pd.DateOffset(months=2))

        # assign person_id active tb and diagnosed, not on treatment, etc.
        person = ss.uids([0])
        t.tb_inf[person] = 'active'
        t.tb_strain[person] = 'ds'
        t.tb_date_active[person] = sim.ti
        t.tb_smear[person] = True
        sim.demography.age_years[person] = 20
        sim.people.age[person] = 20
        t.tb_diagnosed[person] = True
        t.tb_on_treatment[person] = False
        t.tb_diagnosed_mdr[person] = False

        # schedule treatment start
        sim.healthsystem.schedule(t.treatment_hsi, person, topen=sim.ti, priority=0)

        # let the simulation run 2 months so that the HSI could be rescheduled.
        # the maximum reschedule number is 5, requiring a period of 4 weeks (NB. the first run
        # date is the sim.start_date)
        sim.run_simulation_to(to_date=start_date + pd.DateOffset(months=2))

        # the footprints recorded for Tb_Treatment, with how many times each
        hs = sim.healthsystem
        counts = hs.cumulative_counts + hs.period_counts
        out = {}
        for details, key in hs.details.items():
            if details[2] == 'Tb_Treatment' and counts[key]:
                fp = dict(details[4])
                out[tuple(fp.items())] = out.get(tuple(fp.items()), 0) + counts[key]
        return out

    # 1) If consumables available, the HSI will only be run once and the appt footprint should be TBNew:
    assert {(('TBNew', 1),): 1} == get_appt_footprints(_consumables_availability='all')
    # 2) If consumables not available, there should be multiple footprints where the first is TBNew
    # and the rest is PharmDispensing
    appts = get_appt_footprints(_consumables_availability='none')
    assert sum(appts.values()) > 1
    assert appts[(('TBNew', 1),)] == 1
    assert sum(appts.values()) - 1 == appts[(('PharmDispensing', 1),)]


def test_treatment_failure(seed):
    """
    test treatment failure occurs and properties set correctly
    treatment failure will schedule referral for xpert test at level 2
    """

    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # Make the population
    sim.make_initial_population(n=popsize)

    # change prob treatment success - all treatment will fail
    # (TLO's test also set 'prop_presumptive_mdr_has_xpert', a parameter TLO's Tb did not have)
    sim.modules['Tb'].parameters['prob_tx_success_ds'] = 0.0

    t = start_sim(sim)
    person_id = 0
    person = ss.uids([person_id])

    # assign person_id active tb, with symptoms
    make_active(sim, person)
    # change district so facilities available
    sim.demography.district_of_residence[person] = 'Lilongwe'

    # screen and test person_id
    screen(t, person)

    assert not np.isnan(t.tb_date_tested[person][0])
    assert t.tb_diagnosed[person][0]
    assert not t.tb_diagnosed_mdr[person][0]

    # schedule treatment start
    # this calls clinical_monitoring which should schedule all follow-up appts
    start_treatment(t, person)

    assert t.tb_on_treatment[person][0]

    # end treatment, as if a year later, so person will be ready to stop treatment (and make treatment fail)
    a_year_ago(sim, person)
    t.end_treatment()

    # check individual properties consistent with treatment failure
    assert t.tb_treatment_failure[person][0]
    assert t.tb_ever_treated[person][0]

    # HSI_Tb_ScreeningAndRefer should be scheduled
    # check referral for screening/testing again
    # screen and test person_id
    footprint = screen(t, person, level='1a')

    # should schedule a referral for xpert testing at facility level 2
    # check that the event returned a footprint Over5OPD
    assert footprint == {'Over5OPD': 1}

    # check tb.HSI_Tb_ScreeningAndRefer scheduled
    days = queued(sim, tb.HSI_Tb_ScreeningAndRefer, person_id)
    assert days[-1] > sim.ti

    # schedule follow-up test at level 2 to get xpert
    screen(t, person, level='2')

    # assert now should be diagnosed as active TB again
    assert t.tb_diagnosed[person][0]


def test_children_referrals(seed):
    """
    check referrals for children
    should be x-ray at screening/testing
    """
    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # Make the population
    sim.make_initial_population(n=popsize)

    # make clinical diagnosis perfect
    # (TLO's test also set 'probability_access_to_xray', a parameter TLO's Tb did not have)
    for k in ["sens_clinical", "spec_clinical", "sens_xray_smear_negative", "sens_xray_smear_positive",
              "spec_xray_smear_negative", "spec_xray_smear_positive"]:
        sim.modules['Tb'].parameters[k] = 1.0

    t = start_sim(sim)
    person_id = 0
    person = ss.uids([person_id])

    # child with active tb, and the symptoms
    make_active(sim, person, age=2)

    sm = sim.symptommanager
    assert {s for s in sm.symptoms if sm.has(person, s)[0]} == set(SYMPTOM_LIST)

    # run HSI_Tb_ScreeningAndRefer and check outcomes
    screen(t, person)

    # Check person_id has a HSI_Tb_Xray event scheduled
    days = queued(sim, tb.HSI_Tb_Xray_level1b, person_id)
    assert days[0] == sim.ti

    # run HSI_Tb_Xray and check outcomes
    run_hsi(t.xray_1b_hsi, person)

    # should be diagnosed by x-ray
    assert t.tb_diagnosed[person][0]


def test_relapse_risk(seed):
    """
    check risk of relapse
    """
    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)
    sim.modules['Tb'].parameters['monthly_prob_relapse_tx_incomplete'] = 1.0

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    person = ss.uids([0])

    # risk of relapse <2 years after active onset
    t.tb_inf[person] = 'latent'
    t.tb_ever_treated[person] = True
    t.tb_strain[person] = 'ds'
    t.tb_date_treated[person] = sim.ti + 30
    t.tb_treatment_failure[person] = True
    sim.hiv.hv_inf[person] = False
    sim.demography.age_years[person] = 25

    # run relapse event
    t.relapse()

    # check relapse to active tb is scheduled to occur
    assert not np.isnan(t.tb_scheduled_date_active[person][0])


def test_ipt_to_child_of_tb_mother(seed):
    """
    if child born to mother with diagnosed tb, check give ipt
    """
    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # allow IPT to be given on_birth prior to 2014
    sim.modules['Tb'].parameters['ipt_start_date'] = 2010

    # make IPT protection against active disease perfect
    sim.modules['Tb'].parameters['rr_ipt_child'] = 0.0

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    mother_id, child_id = 0, 1
    mother, child = ss.uids([mother_id]), ss.uids([child_id])

    # give mother active tb
    t.tb_inf[mother] = 'active'
    t.tb_strain[mother] = 'ds'
    sim.hiv.hv_inf[mother] = False
    sim.demography.age_years[mother] = 25
    t.tb_diagnosed[mother] = True

    # the 'child' (as TLO's test, a person already alive) is a newborn, uninfected and without symptoms
    sim.demography.age_years[child] = 0
    sim.people.age[child] = 0.0
    sim.hiv.hv_inf[child] = False
    t.tb_inf[child] = 'uninfected'
    t.tb_scheduled_date_active[child] = np.nan
    sim.symptommanager.clear_symptoms(child, t)

    # check HSI_Tb_Start_or_Continue_Ipt scheduled for child
    t.on_birth(mother, child)

    # check HSI IPT event scheduled
    days = queued(sim, tb.HSI_Tb_Start_or_Continue_Ipt, child_id)
    assert days[0] == sim.ti

    # give IPT to child
    run_hsi(t.ipt_hsi, child)

    assert t.tb_on_ipt[child][0]
    assert t.tb_date_ipt[child][0] == sim.ti

    # give child latent tb, ipt should prevent progression to active
    # (TLO's check here, `not ... == pd.NaT`, could not fail)
    t.tb_inf[child] = 'latent'
    t.active_case_poll()
    assert np.isnan(t.tb_scheduled_date_active[child][0])

    # child should have Tb_DecisionToContinueIPT scheduled
    days = events(t, 'continue_ipt', child_id)
    assert days[0] == sim.ti + sim.modules['Tb'].parameters['number_doses_ipt_per_dispensation']


def test_mdr(seed):
    """
    mdr infection to first-line treatment
    failure on first line
    MDR to treatment
    death
    checking that death is logged in the right way (two permutations with and without HIV)
    """

    popsize = 10

    # disable HS, all HSI events will run
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=True, ignore_con_constraints=True)

    # change sensitivity of xpert test to ensure mdr diagnosis on treatment failure
    # (TLO's test set 'sens_xpert' and 'prop_presumptive_mdr_has_xpert', parameters TLO's Tb did not have)
    sim.modules['Tb'].parameters['sens_xpert_smear_positive'] = 1.0
    sim.modules['Tb'].parameters['sens_xpert_smear_negative'] = 1.0

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    person = ss.uids([0])

    # assign person_id active tb
    make_active(sim, person, strain='mdr')

    # screen and test person_id
    # no previous infection and HIV-negative so will get sputum smear test
    # should be incorrect diagnosis of ds-tb
    screen(t, person)

    assert not np.isnan(t.tb_date_tested[person][0])
    assert t.tb_diagnosed[person][0]
    assert not t.tb_diagnosed_mdr[person][0]

    # schedule treatment start
    start_treatment(t, person)

    # end treatment, as if a year later, so person will be ready to stop treatment
    a_year_ago(sim, person)
    t.end_treatment()

    # check individual properties consistent with treatment failure
    assert t.tb_treatment_failure[person][0]
    assert t.tb_ever_treated[person][0]

    # next screening should pick up case as retreatment / mdr
    screen(t, person, level='2')

    assert t.tb_diagnosed_mdr[person][0]

    # schedule mdr treatment start
    start_treatment(t, person, level='2')

    # check treatment appropriate for mdr-tb
    assert t.tb_treated_mdr[person][0]


def test_cause_of_death(seed):
    """
    schedule death for people with tb and tb-hiv
    check causes of death are assigned correctly
    """

    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # set mortality rates to 1
    sim.modules['Tb'].parameters['death_rate_smear_pos_untreated'] = 1.0
    # (and the chance of an AIDS-TB death: TLO's test relied on its seed, as the chance is 0.5)
    sim.modules['Hiv'].parameters['aids_tb_death_rate_no_tb_treatment'] = 1.0

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    h = sim.hiv

    # create person with tb, no HIV
    person_id0 = 0
    p0 = ss.uids([person_id0])
    t.tb_inf[p0] = 'active'
    t.tb_strain[p0] = 'ds'
    t.tb_date_active[p0] = sim.ti
    t.tb_smear[p0] = True
    h.hv_inf[p0] = False

    # death (TbDeathEvent), with the chance of the death rate model
    result = np.random.default_rng(0).random() < t.death_rate(p0)[0]

    if result:
        sim.demography.do_death(p0, 'TB')
    sim.run_simulation_to(to_date=sim.date + pd.DateOffset(days=1))  # The day's deaths are resolved at its end

    df = sim.population.props
    assert not df.at[person_id0, 'is_alive']
    assert df.at[person_id0, 'cause_of_death'] == "TB"

    # create person with tb-hiv
    person_id1 = 1
    p1 = ss.uids([person_id1])
    h.events = hiv.Events()
    t.tb_inf[p1] = 'latent'
    t.tb_strain[p1] = 'ds'
    t.tb_scheduled_date_active[p1] = sim.ti
    h.hv_inf[p1] = True
    h.hv_art[p1] = 'not'

    # AIDS onset through TbActiveEvent (in this port, at once)
    t.become_active()

    # check properties set
    assert labels(t.tb_inf, p1)[0] == 'active'
    assert t.tb_date_active[p1][0] == sim.ti

    # the AIDS onset event for this person has scheduled AIDS death:
    assert sim.symptommanager.has(p1, 'aids_symptoms').all()

    # schedule AIDS death - cause AIDS_TB
    days = events(h, 'aids_tb_death', person_id1)
    assert len(days) and days[0] > sim.ti

    # run the AIDS death event for this person:
    h.events = hiv.Events()
    h.on_aids_tb_death(p1, ZERO)
    sim.run_simulation_to(to_date=sim.date + pd.DateOffset(days=2))  # Requested after today's deaths: so tomorrow

    # confirm the person is dead
    df = sim.population.props
    assert False is bool(df.at[person_id1, "is_alive"])
    assert sim.date == df.at[person_id1, "date_of_death"]
    assert "AIDS_TB" == df.at[person_id1, "cause_of_death"]


def test_active_tb_linear_model(seed):
    """
    check the weighting for active tb applied to sub-groups
    using linear model
    """

    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # set parameters
    sim.modules['Tb'].parameters['scaling_factor_WHO'] = 5

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    h, ls = sim.hiv, sim.lifestyle
    alive = sim.people.alive.uids

    # set properties - no risk factors
    t.tb_inf[alive] = 'uninfected'
    sim.demography.age_years[alive] = 25
    sim.epi.va_bcg_all_doses[alive] = True

    ls.li_bmi[alive] = ls.li_bmi.code(1)  # 4=obese
    ls.li_ex_alc[alive] = False
    ls.li_tob[alive] = False

    t.tb_on_ipt[alive] = False

    h.hv_inf[alive] = False
    sim.symptommanager.clear_symptoms(alive, h)
    h.hv_art[alive] = "not"

    # no risk factors
    rr_base = t.active_tb_risk(ss.uids([0]))
    assert rr_base[0] == 1.0

    # hiv+, no tx
    p1 = ss.uids([1])
    h.hv_inf[p1] = True
    h.hv_art[p1] = "not"
    rr_hiv = t.active_tb_risk(p1)
    assert rr_hiv[0] > rr_base[0]

    # hiv+, ART and virally suppressed
    p2 = ss.uids([2])
    h.hv_inf[p2] = True
    h.hv_art[p2] = "on_VL_suppressed"
    rr_hiv_art = t.active_tb_risk(p2)
    assert rr_hiv_art[0] < rr_hiv[0]  # protective effect vs untreated hiv

    # hiv+, ART and virally suppressed, on IPT
    p3 = ss.uids([3])
    h.hv_inf[p3] = True
    h.hv_art[p3] = "on_VL_suppressed"
    t.tb_on_ipt[p3] = True
    rr_hiv_art_ipt = t.active_tb_risk(p3)
    assert rr_hiv_art_ipt[0] < rr_hiv[0]  # protective effect vs untreated hiv


@pytest.mark.slow
def test_basic_run_with_default_parameters(seed):
    """Run the TB module and check the configuration of the properties"""
    end_date = Date(2010, 6, 30)

    sim = get_sim(seed=seed)
    sim.make_initial_population(n=1000)
    sim.simulate(end_date=end_date)
    # confirm configuration of properties at the end of the simulation:
    check_config_of_properties(sim)


@pytest.mark.slow
def test_use_dummy_version(seed):
    """check that the dummy version of the TB module works with the dummy HIV version
    """
    popsize = 1000
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    # Register the appropriate modules
    sim.register(demography.Demography(),
                 simplified_births.SimplifiedBirths(),
                 symptommanager.SymptomManager(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 enhanced_lifestyle.Lifestyle(),
                 healthsystem.HealthSystem(),
                 epi.Epi(),
                 hiv.DummyHivModule(hiv_prev=1.0),
                 tb.DummyTbModule(active_tb_prev=0.01),
                 )

    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=Date(2014, 12, 31))
    df = sim.population.props
    assert (df.loc[df.is_alive, 'tb_inf'] == 'active').any()


def test_hsi_scheduling(seed):
    """
    check HSI_Tb_ScreeningAndRefer schedules the correct events for children / adults / adults with HIV

    children should have an xray and hiv test scheduled
    adults should have treatment and hiv test scheduled
    adults already diagnosed with hiv should not have further hiv test scheduled

    assert multiple tests not being scheduled accidentally in each HSI_Tb_ScreeningAndRefer call

    """
    popsize = 10
    sim = get_sim(seed, use_simplified_birth=True, disable_HS=False, ignore_con_constraints=True)

    # Make the population
    sim.make_initial_population(n=popsize)
    t = start_sim(sim)
    sm = sim.symptommanager

    # child under 5yrs, with the symptoms
    person_id = 0
    person = ss.uids([person_id])
    make_active(sim, person, age=2)
    assert {s for s in sm.symptoms if sm.has(person, s)[0]} == set(SYMPTOM_LIST)

    screen(t, person)

    # Check person_id has a HSI_Tb_Xray event scheduled
    days = queued(sim, tb.HSI_Tb_Xray_level1b, person_id)
    assert days[0] == sim.ti

    # repeat checks for person over 5 years
    person_id = 1
    person = ss.uids([person_id])
    make_active(sim, person, age=25)
    assert {s for s in sm.symptoms if sm.has(person, s)[0]} == set(SYMPTOM_LIST)

    screen(t, person)

    # Check person_id has a treatment event scheduled
    days = queued(sim, tb.HSI_Tb_StartTreatment, person_id)
    assert days[0] == sim.ti

    # repeat checks for person over 5 years, HIV+, smear-ve
    person_id = 2
    person = ss.uids([person_id])
    make_active(sim, person, age=25, smear=False, hiv_inf=True)
    sim.hiv.hv_diagnosed[person] = True
    assert set(SYMPTOM_LIST) <= {s for s in sm.symptoms if sm.has(person, s)[0]}

    screen(t, person)

    # person is HIV+ and will be referred for xpert - only available at level 2
    # Check person_id has a further testing event scheduled
    days = queued(sim, tb.HSI_Tb_ScreeningAndRefer, person_id)
    assert days[0] >= sim.ti

    # run testing event for xpert
    screen(t, person, level='2')

    # person should now have treatment event scheduled
    # Check person_id has a treatment event scheduled
    days = queued(sim, tb.HSI_Tb_StartTreatment, person_id)
    assert days[0] == sim.ti
