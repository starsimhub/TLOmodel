"""
 Basic tests for the Wasting Module
 """
import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.methods import (
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    simplified_births,
    symptommanager,
    wasting,
)
from tlo.methods.wasting import (
    HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM,
    HSI_Wasting_OutpatientTherapeuticProgramme_SAM,
)

# Default date for the start of simulations
start_date = Date(2010, 1, 1)
end_date = Date(2011, 1, 1)


def get_sim(tmpdir):
    """
    Return simulation objection with Wasting and other necessary
    modules registered.
    """
    sim = Simulation(start_date=start_date, seed=0,
                     show_progress_bar=False,
                     log_config={
                         'filename': 'tmp',
                         'directory': tmpdir,
                         'custom_levels': {
                             "*": logging.WARNING,
                             "tlo.methods.wasting": logging.INFO},
                         'suppress_stdout': True,
                     })

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(disable=False, cons_availability="all", equip_availability="all"),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(force_any_symptom_to_lead_to_healthcareseeking=True),
        healthburden.HealthBurden(),
        simplified_births.SimplifiedBirths(),
        wasting.Wasting(),
    )
    return sim


# --- Helpers

def start(sim):
    """
    Make the sim, ready to run (TLO's `sim.simulate(end_date=start_date)`), then stop care seeking and the health
    system (TLO's tests clear the event queue, so that the HealthSeekingBehaviourPoll and the HealthSystemScheduler
    never run: here they do nothing, and are run by hand with `seek_care()`), with an empty queue of HSIs
    """
    sim.initialise(end_date=end_date)
    sim.healthseekingbehaviour._day = lambda: None
    sim.healthsystem._day = lambda: None
    sim.healthsystem.queue = healthsystem.Queue()
    return sim.wasting


def run_to_day(sim, day):
    """ Run the simulation until the end of a day (in days since the start) """
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(day) + 1))


def an_under5(sim):
    df = sim.population.props
    return int(df.loc[df.is_alive & (df['age_years'] < 5)].index[0])


def make_well(w, person):
    """ Reset the properties of this individual to be well-nourished """
    w.un_WHZ_category[person] = 'WHZ>=-2'  # not wasted
    w.un_am_MUAC_category[person] = '>=125mm'
    w.un_am_nutritional_oedema[person] = False
    w.un_clinical_acute_malnutrition[person] = 'well'
    w.un_sam_with_complications[person] = False
    w.un_sam_death_date[person] = np.nan


def certain_incidence(w):
    """ The incidence of wasting at 100% (TLO's `wasting_incidence_lm = LinearModel.multiplicative()`) """
    w.incidence_intercept = 1.0
    w.incidence_rr = lambda uids: np.ones(len(uids))


def set_progression(w, prob):
    """ The chance of progression to severe wasting (TLO's `severe_wasting_progression_lm`) """
    w.pars.progression_severe_wasting_by_agegp = [prob] * 6


def set_recovery_with_sam_treatment(w, rate):
    """ The chance of full recovery with treatment of SAM (TLO's `acute_malnutrition_recovery_sam_lm`) """
    w.pars.recovery_rate_with_standard_RUTF = rate
    w.pars.recovery_rate_with_inpatient_care = rate


def set_recovery_with_mam_treatment(w, rate):
    """ The chance of full recovery with treatment of MAM (TLO's `acute_malnutrition_recovery_mam_lm`) """
    w.pars.recovery_rate_with_soy_RUSF = rate
    w.pars['recovery_rate_with_CSB++'] = rate


def queued(sim, person):
    """ The HSIs due for this person in the health system's queue, with the info and level of each """
    q = sim.healthsystem.queue
    q.flush()
    return [(q.hsis[q.hsi[i]][0], q.info[i], q.hsis[q.hsi[i]][1]) for i in np.flatnonzero(q.uids == person)]


def run_hsi(hsi, person, info, level):
    hsi.level = level
    try:
        hsi.apply(ss.uids([person]), np.array([info]))
    finally:
        hsi.level = hsi.FACILITY_LEVEL


def seek_care(sim, person, tx_class):
    """ The health-seeking poll, then the generic first appointment it creates, then check that one treatment HSI of
    this type is scheduled, and run it """
    hsb = sim.healthseekingbehaviour
    type(hsb)._day(hsb)  # TLO's HealthSeekingBehaviourPoll
    # check non-emergency care event is scheduled
    generic = [e for e in queued(sim, person) if isinstance(e[0], healthseekingbehaviour.HSI_GenericNonEmergencyFirstAppt)]
    assert len(generic)
    # run the created instance of HSI_GenericNonEmergencyFirstAppt
    hsi, info, level = generic[0]
    run_hsi(hsi, person, info, level)
    # Check the treatment HSI is scheduled
    tx = [e for e in queued(sim, person) if isinstance(e[0], tx_class)]
    assert 1 == len(tx)
    # run it
    hsi, info, level = tx[0]
    run_hsi(hsi, person, info, level)


def wasting_symptoms(sim, person):
    sm = sim.symptommanager
    return [s for s in sm.symptoms if sm.caused_by(ss.uids([person]), s, sim.wasting)[0]]


def props(sim, person):
    return sim.population.props.loc[person]


def check_onset_in_previous_month(sim, onset):
    days_in_month = (sim.date - pd.DateOffset(days=1)).days_in_month
    assert (onset < sim.date).all() and (onset >= sim.date - pd.to_timedelta(days_in_month, unit='D')).all()


class CheckPropertyIntegrity(Module):
    """ A module that ensures wasting properties are as expected on a daily basis """
    INIT_DEPENDENCIES = {'Wasting'}

    def step(self):
        """ check wasting properties on a daily basis to ensure integrity """
        sim = self.sim
        w = sim.wasting
        n = sim.people.uid.len_used
        raw = lambda arr: arr.raw[:n]
        alive, today = raw(sim.people.alive), sim.ti
        age = raw(sim.people.age)
        born = ~np.isnan(raw(sim.demography.date_of_birth))
        whz, muac, oedema, am = raw(w.un_WHZ_category), raw(w.un_am_MUAC_category), raw(w.un_am_nutritional_oedema), raw(w.un_clinical_acute_malnutrition)
        death, recovery, onset = raw(w.un_sam_death_date), raw(w.un_am_recovery_date), raw(w.un_last_wasting_date_of_onset)
        SAM, MAM = 0, 1

        # Those that were never wasted, should have normal WHZ score:
        assert (whz[~raw(w.un_ever_wasted) & born] == 2).all()

        # Those for whom the death date has past should be dead
        assert not alive[death < today].any()
        # Those who died due to SAM should have SAM
        assert (am[death < today] == SAM).all()

        # Check that those in a current episode before recovery are not also before death (among those alive)
        in_episode = alive & raw(w.un_ever_wasted) & (onset <= today)
        assert not (in_episode & (today <= recovery) & (today <= death)).any()

        # WHZ standard deviation of -3, MUAC < 115mm, and oedema should cause severe acute malnutrition
        assert (am[whz == 0] == SAM).all()
        assert (am[muac == 0] == SAM).all()
        assert (am[oedema] == SAM).all()

        # all SAM individuals should have symptoms of wasting (caused by the wasting module)
        uids = ss.uids(np.arange(n))
        has_symptoms = sim.symptommanager.caused_by(uids, 'weight_loss', w)
        under5 = alive & (age < 5)
        assert has_symptoms[under5 & (am == SAM)].all()

        # All MAM individuals should have no symptoms of wasting
        # (TLO's check here, `set(...) not in set(...)`, could not fail)
        assert not has_symptoms[under5 & (am == MAM)].any()
        self.n_checks = getattr(self, 'n_checks', 0) + 1


@pytest.mark.slow
def test_integrity_of_properties_of_wasting_module(tmpdir):
    """ Run the simulation and do some daily checks on properties integrity. """
    popsize = 10_000
    sim = get_sim(tmpdir)
    sim.register(CheckPropertyIntegrity(), sort_modules=False, check_all_dependencies=False)  # (Registered after Wasting)
    sim.make_initial_population(n=popsize)
    sim.simulate(end_date=end_date)
    assert sim.checkpropertyintegrity.n_checks == 365


def test_wasting_incidence(tmpdir):
    """ Check incidence of wasting is happening as expected. """
    # get simulation object:
    popsize = 1000
    sim = get_sim(tmpdir)
    sim.make_initial_population(n=popsize)
    w = start(sim)

    # Reset properties of all individuals so that they are well-nourished
    alive = sim.people.alive.uids
    make_well(w, alive)
    w.un_ever_wasted[alive] = False
    w.un_last_wasting_date_of_onset[alive] = np.nan

    # Set incidence of wasting at 100%
    certain_incidence(w)

    # Run polling event: check that all children should now have moderate wasting
    w.poll()

    # Check properties of individuals: should now be moderately wasted with onset in previous month
    df = sim.population.props
    under5s = df.loc[df.is_alive & (df['age_years'] < 5)]
    assert all(under5s['un_ever_wasted'])
    assert (under5s['un_WHZ_category'].eq('-3<=WHZ<-2')).all()
    check_onset_in_previous_month(sim, under5s['un_last_wasting_date_of_onset'])


def test_report_daly_weights(tmpdir):
    """ Check if daly weights reporting is done as expected. Four checks are made:
    1. For an individual who is well (No weight is expected/must be 0.0)
    2. For an individual with moderate wasting and oedema (expected daly weight is 0.051)
    3. For an individual with severe wasting and oedema (expected daly weight is 0.172)
    4. For an individual with severe wasting without oedema (expected daly weight is 0.128)
    (The state is assigned by `clinical_signs()`, which draws MUAC and oedema (TLO's `clinical_acute_malnutrition_state()`
    reads them): so these are made certain here, by their parameters) """
    popsize = 1
    sim = get_sim(tmpdir)
    sim.modules['Demography'].parameters['max_age_initial'] = 4.9
    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars
    p['MUAC_distribution_WHZ>=-2'] = [100.0, 0.01]  # Always >=125mm
    p['MUAC_distribution_-3<=WHZ<-2'] = [100.0, 0.01]
    p['proportion_-3<=WHZ<-2_with_MUAC<115mm'] = 0.0
    p['proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm'] = 0.0
    p.prevalence_nutritional_oedema = 0.0

    # Get person to use
    person_id = 0
    person = ss.uids([person_id])

    def diagnose(whz, oedema):
        w.un_WHZ_category[person] = whz
        p['proportion_WHZ<-2_with_oedema'] = float(oedema)
        w.clinical_signs(person)
        assert w.un_am_nutritional_oedema[person][0] == oedema
        return w.un_clinical_acute_malnutrition.labels(person)[0]

    # 1. Check daly weight for well-nourished person (weight is 0.0)
    # Verify diagnosis - an individual should be well
    assert diagnose('WHZ>=-2', False) == 'well'

    # Verify that individual has no daly weight
    assert w.report_daly_values()[0] == 0.0

    get_daly_weights = sim.modules['HealthBurden'].get_daly_weight
    daly_wts = dict()

    # 2. Check daly weight for person with moderate wasting and oedema (weight is 0.051)
    assert diagnose('-3<=WHZ<-2', True) == 'SAM'
    daly_wts['mod_wasting_with_oedema'] = get_daly_weights(461)
    assert daly_wts['mod_wasting_with_oedema'] == w.report_daly_values()[0]

    # 3. Check daly weight for person with severe wasting and oedema (weight is 0.172)
    assert diagnose('WHZ<-3', True) == 'SAM'
    daly_wts['sev_wasting_with_oedema'] = get_daly_weights(463)
    assert daly_wts['sev_wasting_with_oedema'] == w.report_daly_values()[0]

    # 4. Check daly weight for person with severe wasting without oedema (weight is 0.128)
    assert diagnose('WHZ<-3', False) == 'SAM'
    daly_wts['sev_wasting_w/o_oedema'] = get_daly_weights(462)
    assert daly_wts['sev_wasting_w/o_oedema'] == w.report_daly_values()[0]


def test_nat_recovery_moderate_wasting(tmpdir):
    """ Check natural recovery after onset of moderate wasting with MAM diagnosis. """
    for am_state_expected in ['MAM', 'SAM']:
        popsize = 1000
        sim = get_sim(tmpdir)
        sim.make_initial_population(n=popsize)
        w = start(sim)
        p = w.pars

        # Get person to use:
        person_id = an_under5(sim)
        person = ss.uids([person_id])
        # Reset properties of this individual to be well-nourished
        make_well(w, person)
        w.un_ever_wasted[person] = False
        w.un_last_wasting_date_of_onset[person] = np.nan

        # Set moderate wasting incidence rate at 100% and rate of progression to severe wasting at 0%.
        # (Hence, all children with normal wasting should get onset of moderate wasting and be scheduled for natural
        # recovery.)
        certain_incidence(w)
        set_progression(w, 0.0)
        if am_state_expected == 'MAM':
            # Set probability of MUAC < 115mm with moderate wasting, and probability of oedema with moderate wasting
            # at 0% in order to have MAM with onset of wasting
            p['proportion_-3<=WHZ<-2_with_MUAC<115mm'] = 0.0
            p['proportion_WHZ<-2_with_oedema'] = 0.0
        else:  # am_state_expected == 'SAM'
            # Set probability of oedema with moderate wasting at 100% in order to have SAM with onset of wasting
            p['proportion_WHZ<-2_with_oedema'] = 1.0

        # Run Wasting Polling event: This event should cause all young children to be moderately wasted
        w.poll()

        # Check properties of this individual: should now be moderately wasted with MAM or SAM respectively and
        # onset in previous month
        pp = props(sim, person_id)
        assert pp['un_ever_wasted']
        assert pp['un_WHZ_category'] == '-3<=WHZ<-2'
        check_onset_in_previous_month(sim, pd.Series([pp['un_last_wasting_date_of_onset']]))
        assert pd.isnull(pp['un_am_tx_start_date'])
        assert pd.isnull(pp['un_am_recovery_date'])
        assert pp['un_clinical_acute_malnutrition'] == am_state_expected

        # Check that there is a natural recovery scheduled:
        #  full recovery if this person has MAM, recovery to MAM if this person has SAM
        recov = w.un_full_recov_date if am_state_expected == 'MAM' else w.un_recov_to_mam_date
        date_of_scheduled_recov = recov[person][0]
        assert date_of_scheduled_recov > sim.ti

        # Check no progression to severe wasting is scheduled
        assert np.isnan(w.un_progression_date[person][0])

        # Run to the natural recovery:
        run_to_day(sim, date_of_scheduled_recov)

        # Check properties of this individual, if recovered from MAM should be well, if recovered from SAM should be MAM
        pp = props(sim, person_id)
        if am_state_expected == 'MAM':  # with moderate wasting
            assert pp['un_WHZ_category'] == 'WHZ>=-2'
            assert pp['un_am_MUAC_category'] == '>=125mm'
            assert not pp['un_am_nutritional_oedema']
            assert pp['un_clinical_acute_malnutrition'] == 'well'
            assert not pp['un_sam_with_complications']
            assert pp['un_am_recovery_date'] == sim.date
            assert pd.isnull(pp['un_sam_death_date'])
        else:  # am_state_expected == 'SAM' with moderate wasting
            assert not pp['un_am_nutritional_oedema']
            assert pp['un_clinical_acute_malnutrition'] == 'MAM'
            assert not pp['un_sam_with_complications']
            assert pd.isnull(pp['un_am_recovery_date'])
            assert pd.isnull(pp['un_sam_death_date'])


def test_tx_recovery_to_MAM_severe_acute_malnutrition_without_complications(tmpdir):
    """ Assume: untreated SAM causes certain death, no complications occur, incidence and progression to severe wasting
    are certain, and treatment prevents death.
    Check: child progresses to SAM without complications, death is scheduled but cancelled by treatment, and recovery to
    MAM follows treatment. """
    popsize = 1000
    sim = get_sim(tmpdir)

    # Set death due to untreated SAM at 100% for all, hence no natural recovery from severe wasting
    sim.modules['Wasting'].parameters['base_death_rate_untreated_SAM'] = 1.0
    sim.modules['Wasting'].parameters['rr_death_rate_by_agegp'] = [1, 1, 1, 1, 1, 1]

    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars

    # Get person to use, and manually set this individual properties to be well
    person_id = an_under5(sim)
    person = ss.uids([person_id])
    make_well(w, person)

    # Ensure the individual has no complications when SAM occurs
    p['prob_complications_in_SAM'] = 0.0
    # Set incidence of wasting at 100%
    certain_incidence(w)
    # Set progress to severe wasting at 100% as well, hence no natural recovery from moderate wasting
    set_progression(w, 1.0)
    # Set complete recovery from SAM to zero. We want those with SAM to recover to MAM with treatment
    set_recovery_with_sam_treatment(w, 0.0)
    # Set probability of death after treatment at 0% (hence recovery to MAM with treatment at 100%)
    p['prob_death_after_SAMcare'] = 0.0

    # Run Wasting Polling event to get new incident cases:
    w.poll()

    # Check properties of this individual: should now be moderately wasted
    assert props(sim, person_id)['un_WHZ_category'] == '-3<=WHZ<-2'

    # Check that there is a progression to severe wasting scheduled for this person:
    date_of_scheduled_progression = w.un_progression_date[person][0]
    assert date_of_scheduled_progression > sim.ti

    # Run to the progression to severe wasting:
    run_to_day(sim, date_of_scheduled_progression)

    # Check this individual has symptom (weight loss) caused by Wasting (SAM only)
    assert 'weight_loss' in wasting_symptoms(sim, person_id)

    # Check properties of this individual
    # (should now be severely wasted, diagnosed as SAM
    pp = props(sim, person_id)
    assert pp['un_WHZ_category'] == 'WHZ<-3'
    assert pp['un_clinical_acute_malnutrition'] == 'SAM'

    # Check death is scheduled
    date_of_scheduled_death = w.un_sam_death_date[person][0]
    assert date_of_scheduled_death > sim.ti

    # Care seeking, the generic first appointment, and the OTP treatment
    seek_care(sim, person_id, HSI_Wasting_OutpatientTherapeuticProgramme_SAM)

    # Check death was canceled with treatment
    assert np.isnan(w.un_sam_death_date[person][0])

    # Check recovery to MAM due to treatment is scheduled
    date_of_scheduled_recovery_to_mam = w.un_recov_to_mam_date[person][0]
    assert date_of_scheduled_recovery_to_mam > sim.ti

    # Run to the death (death should not happen) & recovery to MAM, in order
    run_to_day(sim, max(date_of_scheduled_death, date_of_scheduled_recovery_to_mam))

    # Check properties of this individual
    pp = props(sim, person_id)
    assert pp['is_alive']
    assert pd.isnull(pp['un_sam_death_date'])
    assert pp['un_clinical_acute_malnutrition'] == 'MAM'
    # check they have no symptoms:
    assert 0 == len(wasting_symptoms(sim, person_id))


def test_tx_full_recovery_severe_acute_malnutrition_with_complications(tmpdir):
    """ Check the onset of symptoms with complicated SAM, check full recovery with treatment when the natural death due
    to SAM is certain but canceled with treatment, and symptoms resolved when fully recovered with treatment. """
    popsize = 1000
    sim = get_sim(tmpdir)

    # Set death due to untreated SAM at 100% for all, hence no natural recovery from severe wasting
    sim.modules['Wasting'].parameters['base_death_rate_untreated_SAM'] = 1.0
    sim.modules['Wasting'].parameters['rr_death_rate_by_agegp'] = [1, 1, 1, 1, 1, 1]

    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars

    # Get person to use, and manually set this individual properties to have SAM
    person_id = an_under5(sim)
    person = ss.uids([person_id])
    w.un_WHZ_category[person] = 'WHZ<-3'
    w.un_last_wasting_date_of_onset[person] = sim.ti

    # Ensure the individual has complications due to SAM
    p['prob_complications_in_SAM'] = 1.0
    # Set full recovery rate to 100% so that this individual should fully recover with treatment
    set_recovery_with_sam_treatment(w, 1.0)

    # Assign diagnosis
    w.clinical_signs(person)

    # Check properties of this individual:
    pp = props(sim, person_id)
    # should be diagnosed as SAM due to severe wasting
    assert pp['un_clinical_acute_malnutrition'] == 'SAM'
    # should have complications
    assert pp['un_sam_with_complications']
    # symptoms should be applied
    assert person_id in set(sim.symptommanager.who_has('weight_loss'))

    # Check death is scheduled
    date_of_scheduled_death = w.un_sam_death_date[person][0]
    assert date_of_scheduled_death > sim.ti

    # Run care seeking and ensure HSI for complicated SAM is scheduled, and run it
    seek_care(sim, person_id, HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM)

    # Check scheduled death was canceled due to treatment
    assert np.isnan(w.un_sam_death_date[person][0])

    # Check full recovery due to treatment is scheduled
    date_of_scheduled_full_recovery = w.un_full_recov_date[person][0]
    assert date_of_scheduled_full_recovery > sim.ti

    # Run to the death (death should not happen) & full recovery, in order
    run_to_day(sim, max(date_of_scheduled_death, date_of_scheduled_full_recovery))

    # Check properties of this individual. Should now be well and alive
    pp = props(sim, person_id)
    assert pp['un_WHZ_category'] == 'WHZ>=-2'
    assert pp['un_am_MUAC_category'] == '>=125mm'
    assert not pp['un_am_nutritional_oedema']
    assert pp['un_clinical_acute_malnutrition'] == 'well'
    assert pd.isnull(pp['un_sam_death_date'])
    assert pp['is_alive']

    # check they have no symptoms:
    assert 0 == len(wasting_symptoms(sim, person_id))


def test_nat_death_overwritten_by_tx_death(tmpdir):
    """ Check if the risk of death when untreated is 100%, the person is scheduled to die due to natural history. But
     with treatment the natural death is cancelled. Check if also chance to fully recover with treatment is 0%, and
     risk of death when treated is 100%, the person will die. Test for uncomplicated SAM."""
    popsize = 1000
    sim = get_sim(tmpdir)

    # Set death due to untreated SAM at 100% for all, hence no natural recovery from severe wasting,
    # hence all SAM cases should die without treatment
    sim.modules['Wasting'].parameters['base_death_rate_untreated_SAM'] = 1.0
    sim.modules['Wasting'].parameters['rr_death_rate_by_agegp'] = [1, 1, 1, 1, 1, 1]

    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars

    # Set full recovery with treatment at 0%
    set_recovery_with_sam_treatment(w, 0.0)
    # Set death rate with treatment at 100%, hence all SAM cases should die with treatment
    p['prob_death_after_SAMcare'] = 1.0
    # Ensure the individual has no complications when SAM occurs
    p['prob_complications_in_SAM'] = 0.0

    # Get person to use, and manually set this individual properties to have SAM due to severe wasting, hence natural
    # death should be applied
    person_id = an_under5(sim)
    person = ss.uids([person_id])
    w.un_WHZ_category[person] = 'WHZ<-3'
    w.un_last_wasting_date_of_onset[person] = sim.ti

    # Assign diagnosis
    w.clinical_signs(person)

    # Check properties of this individual:
    pp = props(sim, person_id)
    # should be diagnosed as SAM due to severe wasting
    assert pp['un_clinical_acute_malnutrition'] == 'SAM'
    # symptoms should be applied
    assert person_id in set(sim.symptommanager.who_has('weight_loss'))
    # natural death should be scheduled
    nat_death_date = w.un_sam_death_date[person][0]
    assert not np.isnan(nat_death_date)

    # Run health seeking behavior a week later, and the OTP treatment for uncomplicated SAM
    run_to_day(sim, sim.ti + 6)
    seek_care(sim, person_id, HSI_Wasting_OutpatientTherapeuticProgramme_SAM)

    # Check death is scheduled for another day than natural death was scheduled for since there is no recovery
    # with treatment
    death_with_tx_date = w.un_sam_death_date[person][0]
    assert death_with_tx_date != nat_death_date

    # Run to the natural death, nothing should happen, person should be still alive:
    assert nat_death_date > sim.ti
    run_to_day(sim, nat_death_date)
    # check properties of this individual: (should be still alive, with death scheduled to another day)
    pp = props(sim, person_id)
    assert w.un_sam_death_date[person][0] != nat_death_date
    assert pp['is_alive']

    # Run to the death with treatment, ensure the person is now dead:
    assert death_with_tx_date > sim.ti
    run_to_day(sim, death_with_tx_date)
    # check properties of this individual: (should now be dead)
    pp = props(sim, person_id)
    assert not pd.isnull(pp['un_sam_death_date'])
    assert pp['un_sam_death_date'] == sim.date
    assert not pp['is_alive']


def test_tx_recovery_before_nat_recovery_moderate_wasting_scheduled(tmpdir):
    """ Show that if recovered with a treatment event before the person was going to recover naturally from moderate
    wasting with moderate or severe acute malnutrition, it causes the episode to end earlier, natural recovery is
    cancelled.
    Test for MAM and complicated SAM. """
    for am_state_expected in ['MAM', 'SAM']:
        popsize = 1000
        sim = get_sim(tmpdir)
        sim.make_initial_population(n=popsize)
        w = start(sim)
        p = w.pars

        # Set moderate wasting incidence rate at 100% and rate of progression to severe wasting at 0%.
        # (Hence, all children with no wasting should get onset of moderate wasting and be scheduled for natural
        # recovery.)
        certain_incidence(w)
        set_progression(w, 0.0)
        # Set probs of full recovery from MAM and SAM at 100%, so with treatment they always fully recover
        set_recovery_with_mam_treatment(w, 1.0)
        set_recovery_with_sam_treatment(w, 1.0)

        # Get person to use, and manually set this individual properties to be well
        person_id = an_under5(sim)
        person = ss.uids([person_id])
        make_well(w, person)

        if am_state_expected == 'MAM':
            # Set probability of MUAC < 115mm with moderate wasting, and probability of oedema with moderate wasting
            # at 0% in order to have MAM with onset of wasting
            p['proportion_-3<=WHZ<-2_with_MUAC<115mm'] = 0.0
            p['proportion_WHZ<-2_with_oedema'] = 0.0
        else:  # am_state_expected == 'SAM'
            # Set probability of oedema with moderate wasting at 100% in order to have SAM with onset of wasting
            p['proportion_WHZ<-2_with_oedema'] = 1.0
            # Ensure the individual has always complications when SAM occurs
            p['prob_complications_in_SAM'] = 1.0

        # Run Wasting Polling event to get new incident cases:
        w.poll()

        # Check that there is a natural recovery scheduled:
        #  full recovery if this person has MAM, recovery to MAM if this person has SAM
        nat_recov = w.un_full_recov_date if am_state_expected == 'MAM' else w.un_recov_to_mam_date
        date_of_scheduled_nat_recov = nat_recov[person][0]
        assert date_of_scheduled_nat_recov > sim.ti

        # Start appropriate treatment
        if am_state_expected == 'MAM':
            w.un_am_treatment_type[person] = 'CSB++'
            w.do_when_am_treatment(person, treatment='SFP')
        else:  # complicated SAM
            w.un_am_treatment_type[person] = 'inpatient_care'
            w.do_when_am_treatment(person, treatment='ITC')
        assert w.un_am_tx_start_date[person][0] == sim.ti

        # Check full recovery with treatment is scheduled before the natural recovery (and the natural recovery is
        # cancelled: TLO's natural recovery event stays in its queue, to do nothing when it runs)
        date_of_scheduled_tx_recov = w.un_full_recov_date[person][0]
        assert date_of_scheduled_tx_recov > sim.ti
        assert date_of_scheduled_tx_recov < date_of_scheduled_nat_recov
        if am_state_expected == 'SAM':
            assert np.isnan(w.un_recov_to_mam_date[person][0])

        # Run to the recovery due to treatment first
        run_to_day(sim, date_of_scheduled_tx_recov)
        # check properties of this individual, should have recovered today, is not wasted, is well-nourished and alive
        pp = props(sim, person_id)
        assert pp['un_am_recovery_date'] == sim.date
        assert pp['un_WHZ_category'] == 'WHZ>=-2'
        assert pp['un_am_MUAC_category'] == '>=125mm'
        assert not pp['un_am_nutritional_oedema']
        assert pp['un_clinical_acute_malnutrition'] == 'well'
        assert pp['is_alive']
        assert pd.isnull(pp['un_sam_death_date'])

        # Check natural recovery is going to be cancelled
        if am_state_expected == 'MAM':
            assert pd.isnull(pp['un_full_recov_date'])
        else:  # complicated SAM
            assert pd.isnull(pp["un_recov_to_mam_date"])
        # Run to the natural recovery, this should have no effect
        run_to_day(sim, date_of_scheduled_nat_recov)
        # check properties of this individual are still exact the same
        pp = props(sim, person_id)
        assert pp['un_am_recovery_date'] == start_date + pd.Timedelta(days=int(date_of_scheduled_tx_recov))
        assert date_of_scheduled_tx_recov < sim.ti
        assert pp['un_WHZ_category'] == 'WHZ>=-2'
        assert pp['un_am_MUAC_category'] == '>=125mm'
        assert not pp['un_am_nutritional_oedema']
        assert pp['un_clinical_acute_malnutrition'] == 'well'
        assert pp['is_alive']
        assert pd.isnull(pp['un_sam_death_date'])


def test_recovery_before_death_scheduled(tmpdir):
    """ Test that if a recovery event following a treatment occurs before a scheduled death due to untreated SAM, the
    person recovers and does not die."""
    popsize = 1000
    sim = get_sim(tmpdir)

    # Set death due to untreated SAM at 0% for all, so natural recovery from SAM is always scheduled
    sim.modules['Wasting'].parameters['base_death_rate_untreated_SAM'] = 0.0
    sim.modules['Wasting'].parameters['rr_death_rate_by_agegp'] = [1, 1, 1, 1, 1, 1]

    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars

    # Set moderate wasting incidence, progression to severe wasting, and death rate after SAM care at 100%
    certain_incidence(w)
    set_progression(w, 1.0)
    p['prob_death_after_SAMcare'] = 1.0
    # Set full recovery with SAM care at 0%. With a 100% death rate after SAM care, there will be no recovery to MAM;
    # all individuals will die after receiving SAM care.
    set_recovery_with_sam_treatment(w, 0.0)
    # Ensure the individual has no complications when SAM occurs
    p['prob_complications_in_SAM'] = 0.0

    # Get person to use, and manually set this individual properties to be well
    person_id = an_under5(sim)
    person = ss.uids([person_id])
    make_well(w, person)

    # Run Wasting Polling event to get new incident cases:
    w.poll()

    # Check properties of this individual: should now be moderately wasted  with onset in previous month
    pp = props(sim, person_id)
    assert pp['un_ever_wasted']
    assert pp['un_WHZ_category'] == '-3<=WHZ<-2'
    assert pp['un_clinical_acute_malnutrition'] != 'well'
    assert not pp['un_sam_with_complications']
    check_onset_in_previous_month(sim, pd.Series([pp['un_last_wasting_date_of_onset']]))
    assert pd.isnull(pp['un_am_tx_start_date'])
    assert pd.isnull(pp['un_am_recovery_date'])
    assert pd.isnull(pp['un_sam_death_date'])  # no death due to untreated SAM

    # Check that there is a progression to severe wasting scheduled for this person
    date_of_scheduled_progression = w.un_progression_date[person][0]
    assert date_of_scheduled_progression > sim.ti

    # Run to the progression to severe wasting:
    run_to_day(sim, date_of_scheduled_progression)

    # Check properties of this individual: should now be severely wasted
    pp = props(sim, person_id)
    assert pp['un_ever_wasted']
    assert pp['un_WHZ_category'] == 'WHZ<-3'
    assert pp['un_clinical_acute_malnutrition'] == 'SAM'
    assert not pp['un_sam_with_complications']
    assert pd.isnull(pp['un_am_tx_start_date'])
    assert pd.isnull(pp['un_am_recovery_date'])
    # since there is no natural death, no death date should be scheduled,
    assert pd.isnull(pp['un_sam_death_date'])  # no death due to untreated SAM
    # Check that there is a natural recovery to MAM scheduled
    date_of_scheduled_nat_recov = w.un_recov_to_mam_date[person][0]
    assert date_of_scheduled_nat_recov > sim.ti

    # Run health seeking behavior, the generic appointment, and the OTP treatment
    seek_care(sim, person_id, HSI_Wasting_OutpatientTherapeuticProgramme_SAM)

    # Check death is scheduled since there is zero recovery rate with treatment
    date_of_scheduled_death = w.un_sam_death_date[person][0]
    assert not np.isnan(date_of_scheduled_death)

    # Check a date of scheduled death
    # we assume OTC treatment to be longer than natural recovery from sev. wasting,
    # (if decided in future to change this assumption, the test will need to be updated)
    assert p['tx_length_weeks_OutpatientSAM'] * 7 > p['duration_of_untreated_sev_wasting']
    # hence the death should be scheduled after the natural recovery
    assert date_of_scheduled_death > sim.ti
    assert date_of_scheduled_death > date_of_scheduled_nat_recov

    # Run a full recovery event (it is not scheduled though)
    w.un_full_recov_date[person] = sim.ti
    w.full_recoveries()

    # Check that the person is fully recovered and is still alive
    pp = props(sim, person_id)
    assert pp['un_WHZ_category'] == 'WHZ>=-2'
    assert pp['un_am_MUAC_category'] == '>=125mm'
    assert not pp['un_am_nutritional_oedema']
    assert pp['un_clinical_acute_malnutrition'] == 'well'
    assert not pp['un_sam_with_complications']
    assert pp['un_am_recovery_date'] == sim.date
    assert pd.isnull(pp['un_sam_death_date'])
    assert pd.isnull(pp['un_recov_to_mam_date'])
    assert pd.isnull(pp['un_full_recov_date'])
    assert pd.isnull(pp['un_progression_date'])
    assert pp['is_alive']

    # Run to the death that was originally scheduled - this should have no effect and the person should not die
    run_to_day(sim, date_of_scheduled_death)
    assert props(sim, person_id)['is_alive']


def test_no_wasting_after_recent_recovery(tmpdir):
    """ Test that a person who recovered from wasting 5 days ago does not become wasted again. (The 5-day interval is
    used as an example within the assumed min_days_to_relapse-day relapse-free window.) """
    popsize = 1000
    sim = get_sim(tmpdir)
    sim.make_initial_population(n=popsize)
    w = start(sim)
    p = w.pars

    # Get person to use:
    person_id = an_under5(sim)
    person = ss.uids([person_id])

    # Manually set this individual properties to be well and recovered 5 days ago
    nmb_days_recovered_ago_to_test_no_relapse = 5
    assert nmb_days_recovered_ago_to_test_no_relapse <= p['min_days_to_relapse']
    make_well(w, person)
    w.un_am_recovery_date[person] = sim.ti - nmb_days_recovered_ago_to_test_no_relapse

    # Set incidence of wasting at 100%
    certain_incidence(w)

    # Run polling event
    w.poll()

    # Check properties of this individual: should still be well
    assert props(sim, person_id)['un_clinical_acute_malnutrition'] == 'well'
