import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.core import DAYS_IN_MONTH, DAYS_IN_YEAR
from tlo.methods import (
    alri,
    cardio_metabolic_disorders,
    care_of_women_during_pregnancy,
    contraception,
    demography,
    depression,
    diarrhoea,
    enhanced_lifestyle,
    epi,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    hiv,
    labour,
    malaria,
    newborn_outcomes,
    postnatal_supervisor,
    pregnancy_supervisor,
    stunting,
    symptommanager,
    tb,
    wasting,
)
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt
from tlo.methods.pregnancy_helper_functions import alive_now

start_date = Date(2010, 1, 1)


def constant(value):
    """A linear model that predicts the same value for everyone (TLO's `LinearModel(MULTIPLICATIVE, value)`)"""
    return lambda module, uids, **kwargs: np.full(len(uids), float(value))


def maternal_modules(**hs_kwargs):
    """All the modules that can be called when running the full suite of pregnancy modules"""
    return [demography.Demography(),
            contraception.Contraception(),
            enhanced_lifestyle.Lifestyle(),
            healthburden.HealthBurden(),
            symptommanager.SymptomManager(),
            healthsystem.HealthSystem(**(hs_kwargs or dict(service_availability=['*'], cons_availability='all'))),
            newborn_outcomes.NewbornOutcomes(),
            pregnancy_supervisor.PregnancySupervisor(),
            care_of_women_during_pregnancy.CareOfWomenDuringPregnancy(),
            labour.Labour(),
            postnatal_supervisor.PostnatalSupervisor(),
            healthseekingbehaviour.HealthSeekingBehaviour(),
            ]


def make_sim(seed, modules=None, tmpdir=None):
    log_config = dict(suppress_stdout=True, custom_levels={'*': logging.WARNING})
    if tmpdir is not None:
        log_config = dict(filename='log', directory=tmpdir, suppress_stdout=True)
    sim = Simulation(start_date=start_date, seed=seed, log_config=log_config)
    sim.register(*(modules or maternal_modules() + [hiv.DummyHivModule()]))
    return sim


def set_all_women_as_pregnant_and_reset_baseline_parity(sim):
    """Force all women of reproductive age to be pregnant at the start of the simulation and overrides parity set at
     initialisation of simulation"""
    d, ppl, co = sim.demography, sim.people, sim.contraception
    alive = ppl.alive.uids
    women = alive[ppl.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]
    co.is_pregnant[women] = True
    co.date_of_last_pregnancy[women] = sim.ti
    co.co_contraception[women] = 'not_using'
    sim.labour.set_date_of_labour(women)
    all_women = alive[ppl.female[alive] & (d.age_years[alive] > 14)]
    sim.labour.la_parity[all_women] = 0
    return women


def start(seed, n=100, all_pregnant=True, end_date=Date(2012, 1, 1), **kwargs):
    """A simulation initialised (run for 0 days), with all women of reproductive age pregnant, the linear models
    scaled (as TLO does at initialisation), and (optionally) the queues cleared"""
    sim = make_sim(seed, **kwargs)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=end_date)
    if all_pregnant:
        set_all_women_as_pregnant_and_reset_baseline_parity(sim)
    sim.pregnancysupervisor.scale_all_models()
    return sim


def clear_queues(sim):
    """Clear the health system's queue and the maternal modules' queue of events"""
    q = sim.healthsystem.queue
    q.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))
    sim.maternal_events.heap.clear()


def hsis_for(sim, person_id):
    """The types of the HSIs in the queue for a person"""
    q = sim.healthsystem.queue
    q.flush()
    return [type(q.hsis[h][0]) for u, h in zip(q.uids, q.hsi) if u == person_id]


def events_for(sim, person_id):
    """The names of the maternal events queued for a person (functions of the modules)"""
    out = []
    for day, _, _, fn, uids in sim.maternal_events.heap:
        if uids is not None and person_id in uids:
            out.append(getattr(fn, 'func', fn).__name__)
    return out


def pregnant_women(sim):
    alive = sim.people.alive.uids
    return alive[sim.contraception.is_pregnant[alive]]


def advance(sim, uids, weeks):
    """Move the pregnancies of these women on by some weeks (as TLO's tests move the date on)"""
    sim.contraception.date_of_last_pregnancy[uids] = sim.contraception.date_of_last_pregnancy[uids] - 7 * weeks


def reset_mni(sim, uids):
    """A new entry in the mni for each woman (TLO's `update_mni_dictionary()`)"""
    sim.pregnancysupervisor.mni.reset(uids)


def turn_off_antenatal_pregnancy_loss(sim):
    """Set all parameters which output probability of pregnancy loss to 0"""
    ps = sim.pregnancysupervisor
    params = ps.current_parameters
    params['prob_ectopic_pregnancy'] = 0.0
    params['prob_induced_abortion_per_month'] = 0.0
    params['prob_still_birth_per_month'] = 0.0
    ps.ps_linear_models['spontaneous_abortion'] = constant(0.0)


def check_no_errors_logged(sim, modules=('pregnancy_supervisor', 'care_of_women_during_pregnancy')):
    output = parse_log_file(sim.log_filepath)
    for module in modules:
        if f'tlo.methods.{module}' in output:
            assert 'error' not in output[f'tlo.methods.{module}']


def test_run_core_modules_normal_allocation_of_pregnancy(seed, tmpdir):
    """Runs the simulation using only core modules without manipulation of pregnancy rates or parameters"""
    sim = make_sim(seed, tmpdir=tmpdir)
    sim.make_initial_population(n=1000)
    sim.simulate(end_date=Date(2011, 2, 1))  # run to ensure ParameterUpdateEvent is called and works
    check_no_errors_logged(sim)


def test_run_core_modules_high_volumes_of_pregnancy(seed, tmpdir):
    """Runs the simulation with the core modules and all women of reproductive age being pregnant at the start of the
    simulation"""
    sim = make_sim(seed, tmpdir=tmpdir)
    sim.make_initial_population(n=5000)
    sim.initialise(end_date=Date(2011, 1, 2))
    set_all_women_as_pregnant_and_reset_baseline_parity(sim)
    sim.run_simulation_to(to_date=Date(2011, 1, 2))
    check_no_errors_logged(sim)


def test_run_core_modules_high_volumes_of_pregnancy_hsis_cant_run(seed, tmpdir):
    """As above, but with scheduled HSI events not able to run (mode 2) - testing the did_not_run functions of the
     relevant HSIs"""
    modules = maternal_modules(mode_appt_constraints=2, cons_availability='all') + [hiv.DummyHivModule()]
    sim = make_sim(seed, modules=modules, tmpdir=tmpdir)
    sim.make_initial_population(n=5000)
    sim.initialise(end_date=Date(2011, 1, 2))
    set_all_women_as_pregnant_and_reset_baseline_parity(sim)
    sim.run_simulation_to(to_date=Date(2011, 1, 2))
    check_no_errors_logged(sim, modules=['pregnancy_supervisor', 'care_of_women_during_pregnancy', 'labour',
                                         'postnatal_supervisor', 'newborn_outcomes'])


def test_run_with_all_referenced_modules_registered(seed, tmpdir):
    """Runs the simulation for one year where all the referenced modules are registered"""
    modules = maternal_modules() + [
        # Register all the modules that are reference in the maternal perinatal health suite (including their
        # dependencies)
        alri.Alri(),
        hiv.Hiv(),
        malaria.Malaria(),
        cardio_metabolic_disorders.CardioMetabolicDisorders(),
        depression.Depression(),
        stunting.Stunting(),
        wasting.Wasting(),
        diarrhoea.Diarrhoea(),
        epi.Epi(),
        tb.Tb(),
    ]
    sim = make_sim(seed, modules=modules, tmpdir=tmpdir)
    sim.make_initial_population(n=5000)
    sim.initialise(end_date=Date(2011, 1, 2))
    set_all_women_as_pregnant_and_reset_baseline_parity(sim)  # keep high volume of pregnancy to increase risk of error
    sim.run_simulation_to(to_date=Date(2011, 1, 2))
    check_no_errors_logged(sim)


def test_store_dalys_in_mni_function_and_daly_calculations(seed):
    """This test checks how we calculate, store and report back individuals disability weight for the previous month
    in the model. (The dates are moved back rather than the date forward.)"""
    sim = start(seed)
    clear_queues(sim)
    ps = sim.pregnancysupervisor
    mni = ps.mni
    weights = ps.daly_weights

    women = pregnant_women(sim)
    reset_mni(sim, women)
    mother_id = women[0]
    one = ss.uids([mother_id])

    def dalys():
        alive = sim.people.alive.uids
        return ps.report_daly_values()[np.searchsorted(alive, mother_id)]

    # First we test the logic for 'acute' complications
    mni.store(one, 'ectopic_onset', sim.ti)
    mni.store(one, 'ectopic_rupture_onset', sim.ti)
    assert mni.ectopic_onset[mother_id] == sim.ti
    assert mni.ectopic_rupture_onset[mother_id] == sim.ti

    # This woman should have accrued the sum of these two weight values this month
    total_weight = round((weights['ectopic'] + weights['ectopic_rupture']), 4)
    assert round(dalys(), 4) == total_weight

    # Chronic complications: the onset of severe anaemia a month ago, unresolved: 1 months weight
    month_ago = ps.days_from_now(months=-1)
    mni.store(one, 'severe_anaemia_onset', month_ago)
    assert mni.severe_anaemia_onset[mother_id] == month_ago
    reported = dalys()
    assert reported > 0
    assert round((weights['severe_anaemia'] / DAYS_IN_YEAR) * DAYS_IN_MONTH, 2) == round(reported, 2)

    # Onset more than a month ago, resolved two weeks into the last month: half a month
    mni.store(one, 'severe_anaemia_onset', month_ago - 28)
    mni.store(one, 'severe_anaemia_resolution', month_ago + 14)
    reported = dalys()
    assert reported > 0
    # Ensure the complication variables are reset within the report_daly_values
    assert np.isnan(mni.severe_anaemia_onset[mother_id])
    assert np.isnan(mni.severe_anaemia_resolution[mother_id])
    assert round((weights['severe_anaemia'] / DAYS_IN_YEAR) * 14, 3) == round(reported, 3)


def test_calculation_of_gestational_age(seed):
    """This is a simple test to check that when called, the pregnancy supervisor event updates the age of all women's
    gestational age correctly"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    clear_queues(sim)
    co, ps = sim.contraception, sim.pregnancysupervisor

    # Set each pregnant womans conception date as some random date in the past
    women = pregnant_women(sim)
    reset_mni(sim, women)
    co.date_of_last_pregnancy[women] = sim.ti - np.random.default_rng(seed % 2**32).integers(1, 274, len(women))

    # Run the event
    ps.pregnancy_supervisor_event()

    women = women[alive_now(sim, women) & co.is_pregnant[women]]
    assert (ps.ps_gestational_age_in_weeks[women] != 0).all()

    # Gestational age is 2 weeks greater than total number of weeks pregnant
    foetal_age_weeks = np.ceil((sim.ti - co.date_of_last_pregnancy[women]) / 7)
    assert (ps.ps_gestational_age_in_weeks[women] == foetal_age_weeks + 2).all()


def test_application_of_risk_of_twin_pregnancy(seed):
    """All reproductive age women are pregnant and all pregnancies are twins"""
    sim = start(seed)
    ps = sim.pregnancysupervisor
    params = ps.current_parameters
    params['prob_multiples'] = 1.0
    params['prob_ectopic_pregnancy'] = 0.0

    women = pregnant_women(sim)
    advance(sim, women, 1)
    reset_mni(sim, women)

    ps.pregnancy_supervisor_event()

    assert ps.ps_multiple_pregnancy[women].all()


def test_spontaneous_abortion_ends_pregnancies_as_expected(seed):
    """Test to check that risk of spontaneous abortion is applied as expected within the population and leads to the
    end of pregnancy"""
    sim = start(seed)
    ps = sim.pregnancysupervisor
    women = pregnant_women(sim)
    advance(sim, women, 2)
    reset_mni(sim, women)

    # Set risk of miscarriage to 1 (block other pregnancy loss)
    params = ps.current_parameters
    params['prob_ectopic_pregnancy'] = 0.0
    params['prob_induced_abortion_per_month'] = 0.0
    ps.ps_linear_models['spontaneous_abortion'] = constant(1.0)

    ps.pregnancy_supervisor_event()

    df = sim.population.props
    assert not df.loc[women, 'is_pregnant'].any()
    assert df.loc[women, 'ps_prev_spont_abortion'].all()
    assert (df.loc[women, 'ps_gestational_age_in_weeks'] == 0).all()
    assert pd.isnull(df.loc[women, 'la_due_date_current_pregnancy']).all()
    assert ps.mni.delete_mni[women].all()


def test_induced_abortion_ends_pregnancies_as_expected(seed):
    """Test to check that risk of induced abortion is applied as expected within the population and leads to the
    end of pregnancy"""
    sim = start(seed)
    ps = sim.pregnancysupervisor
    params = ps.current_parameters
    params['prob_ectopic_pregnancy'] = 0.0
    ps.ps_linear_models['spontaneous_abortion'] = constant(0.0)
    params['prob_induced_abortion_per_month'] = 1.0

    women = pregnant_women(sim)
    sim.contraception.co_unintended_preg[women] = True
    advance(sim, women, 6)
    reset_mni(sim, women)

    ps.pregnancy_supervisor_event()

    df = sim.population.props
    assert not df.loc[women, 'is_pregnant'].any()
    assert (df.loc[women, 'ps_gestational_age_in_weeks'] == 0).all()
    assert pd.isnull(df.loc[women, 'la_due_date_current_pregnancy']).all()
    assert ps.mni.delete_mni[women].all()


@pytest.mark.parametrize('abortion_type', ['spontaneous', 'induced'])
def test_abortion_complications(seed, abortion_type):
    """Test that complications associate with abortion are correctly applied via the pregnancy supervisor event. Also
     test women seek care and/or experience risk of death as expected """
    sim = start(seed)
    ps = sim.pregnancysupervisor
    cow = sim.careofwomenduringpregnancy
    params = ps.current_parameters

    # Set the relevant risk of pregnancy loss to 1
    if abortion_type == 'spontaneous':
        ps.ps_linear_models['spontaneous_abortion'] = constant(1.0)
        weeks = 2
        params['prob_spontaneous_abortion_death'] = 1.0
    else:
        ps.ps_linear_models['spontaneous_abortion'] = constant(0.0)
        params['prob_induced_abortion_per_month'] = 1.0
        params['prob_induced_abortion_death'] = 1.0
        weeks = 6

    # Set risk of complications and care seeking to 1 - set treatment to 100% effective
    params['prob_complicated_sa'] = 1.0
    params['prob_complicated_ia'] = 1.0
    params['prob_seek_care_pregnancy_loss'] = 1.0
    params['prob_haemorrhage_post_abortion'] = 1.0
    params['prob_sepsis_post_abortion'] = 1.0
    params['prob_injury_post_abortion'] = 1.0
    params['prob_ectopic_pregnancy'] = 0.0
    params['treatment_effect_post_abortion_care'] = 0.0

    lab_params = sim.labour.current_parameters
    lab_params['mean_hcw_competence_hc'] = 1.0
    lab_params['mean_hcw_competence_hp'] = 1.0
    lab_params['prob_hcw_avail_retained_prod'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)
    clear_queues(sim)
    mother_id = women[0]
    one = ss.uids([mother_id])

    advance(sim, women, weeks)
    ps.pregnancy_supervisor_event()

    # check abortion complications correctly stored in bitset properties
    bits = ps.ps_abortion_complications[mother_id]
    comps = pregnancy_supervisor.ABORTION_COMPLICATIONS
    assert bits & comps['haemorrhage']
    assert bits & comps['sepsis']
    if abortion_type == 'induced':
        assert bits & comps['injury']

    # Check that date of onset stored in mni dict to allow for daly calculations
    mni = ps.mni
    assert mni.abortion_onset[mother_id] == sim.ti
    assert mni.abortion_haem_onset[mother_id] == sim.ti
    assert mni.abortion_sep_onset[mother_id] == sim.ti

    # Check the queue for the death event
    assert 'early_pregnancy_loss_death_event' in events_for(sim, mother_id)

    # And then check the HSI queue for the care seeking event, care is sought via generic appts
    assert HSI_GenericEmergencyFirstAppt in hsis_for(sim, mother_id)

    ps.emergency_hsi.apply(one, np.zeros(1, dtype=int))
    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement in \
        hsis_for(sim, mother_id)

    cow.pac_hsi.apply(one, np.zeros(1, dtype=int))
    assert cow.ac_received_post_abortion_care[mother_id]

    # Run the death event: she survives (treatment is fully effective)
    ps.early_pregnancy_loss_death_event(one, cause=f'{abortion_type}_abortion')
    assert alive_now(sim, one)[0]
    assert mni.delete_mni[mother_id]


def test_still_births_ends_pregnancies_as_expected(seed):
    """All women of reproductive age pregnant, with an antenatal still birth risk of 1"""
    sim = start(seed)
    ps = sim.pregnancysupervisor

    # Only allow pregnancy loss from stillbirth
    params = ps.current_parameters
    params['prob_ectopic_pregnancy'] = 0.0
    params['prob_induced_abortion_per_month'] = 0.0
    ps.ps_linear_models['spontaneous_abortion'] = constant(0.0)
    ps.ps_linear_models['early_onset_labour'] = constant(0.0)
    params['prob_still_birth_per_month'] = 1.0

    # And no emergencies, which make women seek care rather than face the risk of stillbirth (with TLO's random
    # numbers no one had one)
    for key in ['prob_pre_eclampsia_per_month', 'prob_gest_htn_per_month', 'prob_prom_per_month',
                'prob_placental_abruption_per_month', 'prob_placenta_praevia']:
        params[key] = 0.0

    women = pregnant_women(sim)
    advance(sim, women, 25)
    reset_mni(sim, women)

    ps.pregnancy_supervisor_event()

    df = sim.population.props
    assert not df.loc[women, 'is_pregnant'].any()
    assert df.loc[women, 'ps_prev_stillbirth'].all()
    assert (df.loc[women, 'ps_gestational_age_in_weeks'] == 0).all()
    assert pd.isnull(df.loc[women, 'la_due_date_current_pregnancy']).all()
    assert ps.mni.delete_mni[women].all()


def test_run_all_births_end_ectopic_no_care_seeking(seed):
    """Test to check that risk of ectopic pregnancy, progression, careseeking and treatment occur as expected"""
    sim = start(seed)
    ps = sim.pregnancysupervisor

    # We force all pregnancies to be ectopic, never trigger care seeking, always lead to rupture and death
    params = ps.current_parameters
    params['prob_ectopic_pregnancy'] = 1.0
    params['prob_seek_care_pregnancy_loss'] = 0.0
    params['prob_ectopic_pregnancy_death'] = 1.0
    params['treatment_effect_ectopic_pregnancy_treatment'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)
    clear_queues(sim)
    mother_id = women[0]
    one = ss.uids([mother_id])

    advance(sim, women, 1)
    ps.pregnancy_supervisor_event()

    # Check she has experience ectopic pregnancy as expected, and the correct event is scheduled
    assert ps.ps_ectopic_pregnancy.labels(one)[0] == 'not_ruptured'
    assert 'ectopic_pregnancy_event' in events_for(sim, mother_id)

    # run the ectopic even and check she is no longer pregnant and will experience rupture as she hasnt sought care
    ps.ps_gestational_age_in_weeks[one] = 8
    ps.ectopic_pregnancy_event(one)
    assert not sim.contraception.is_pregnant[mother_id]
    assert 'ectopic_pregnancy_rupture_event' in events_for(sim, mother_id)

    # Run the rupture event, check rupture has occurred and that death has been scheduled
    ps.ectopic_pregnancy_rupture_event(one)
    assert ps.ps_ectopic_pregnancy.labels(one)[0] == 'ruptured'
    assert 'early_pregnancy_loss_death_event' in events_for(sim, mother_id)

    # run the death event checking death has occurred as expected
    ps.early_pregnancy_loss_death_event(one, cause='ectopic_pregnancy')
    assert not alive_now(sim, one)[0]


def test_preterm_labour_logic(seed):
    """Test to check that risk of preterm labour is applied as expected and triggers early labour through correct event
     scheduling """
    sim = start(seed)
    ps, la = sim.pregnancysupervisor, sim.labour
    params = ps.current_parameters

    # We force risk of preterm birth to be 1, meaning all women will go into labour at month 5
    ps.ps_linear_models['early_onset_labour'] = constant(1.0)

    # And stop attendance to ANC
    ps.ps_linear_models['early_initiation_anc4'] = constant(0.0)
    params['prob_late_initiation_anc4'] = 1.0
    params['prob_anc1_months_5_to_9'] = [0, 0, 0, 0, 0, 1]

    # Stop any pregnancies ending in pregnancy loss
    turn_off_antenatal_pregnancy_loss(sim)

    # Clear events, including original scheduling of labour
    clear_queues(sim)

    women = pregnant_women(sim)
    reset_mni(sim, women)
    advance(sim, women, 20)

    ps.pregnancy_supervisor_event()

    # check due date for all women has been reset to occur in less than one months time
    latest_labour_can_happen = sim.ti + (27 - 22) * 7
    assert (la.la_due_date_current_pregnancy[women] <= latest_labour_can_happen).all()

    # Check that each woman has had a new labour onset event scheduled
    mother_id = women[0]
    assert 'labour_onset_event' in events_for(sim, mother_id)

    # Run to her due date, and check that labour has gone ahead, with the birth and death events scheduled
    due = int(la.la_due_date_current_pregnancy[mother_id])
    clear_queues(sim)
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=due))  # Up to the day before
    la.la_due_date_current_pregnancy[ss.uids([mother_id])] = sim.ti
    la.labour_onset_event(ss.uids([mother_id]))
    assert la.la_currently_in_labour[mother_id]
    events = events_for(sim, mother_id)
    assert 'labour_death_and_still_birth_event' in events
    assert 'birth_and_postnatal_outcomes_event' in events


def test_check_first_anc_visit_scheduling(seed):
    """Test to ensure first ANC visit is scheduled for women as expected """
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor

    # Set parameters so that women will attend ANC in 1 months time
    params = ps.current_parameters
    ps.ps_linear_models['early_initiation_anc4'] = constant(1.0)
    params['prob_anc1_months_2_to_4'] = [1, 0, 0]

    women = pregnant_women(sim)
    advance(sim, women, 6)
    reset_mni(sim, women)
    clear_queues(sim)

    ps.pregnancy_supervisor_event()

    # ANC will occur within the next week
    assert (ps.ps_date_of_anc1[women] >= sim.ti).all()
    assert (ps.ps_date_of_anc1[women] <= sim.ti + 6).all()

    # Finally check that the HSI event has been correctly scheduled
    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact in \
        hsis_for(sim, women[0])


def test_pregnancy_supervisor_anaemia(seed):
    """Tests the application of risk of maternal anaemia within the pregnancy supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps, cow = sim.pregnancysupervisor, sim.careofwomenduringpregnancy
    mni = ps.mni

    # Set the risk of anaemia to 1
    params = ps.current_parameters
    params['baseline_prob_anaemia_per_month'] = 1.0
    params['prob_mild_mod_sev_anaemia'] = [0, 0, 1]
    clear_queues(sim)

    women = pregnant_women(sim)
    reset_mni(sim, women)

    # When the event is run women will be 4 weeks pregnant, when risk of anaemia is first applied
    advance(sim, women, 2)
    ps.pregnancy_supervisor_event()

    assert (ps.ps_anaemia_in_pregnancy.labels(women) == 'severe').all()
    assert (mni.severe_anaemia_onset[women] == sim.ti).all()
    assert np.isnan(mni.severe_anaemia_resolution[women]).all()

    # Reset anaemia status, and set that they are receiving iron and folic acid treatment, fully effective
    ps.ps_anaemia_in_pregnancy[women] = 'none'
    mni.severe_anaemia_onset[women] = np.nan
    cow.ac_receiving_iron_folic_acid[women] = True
    params['treatment_effect_iron_folic_acid_anaemia'] = 0.0

    advance(sim, women, 5)
    ps.pregnancy_supervisor_event()

    women = women[alive_now(sim, women)]
    assert (ps.ps_anaemia_in_pregnancy.labels(women) == 'none').all()
    assert np.isnan(mni.severe_anaemia_onset[women]).all()


def test_pregnancy_supervisor_placental_conditions_and_antepartum_haemorrhage(seed):
    """Tests the application of risk of placenta praevia, abruption and antenatal haemorrhage within the pregnancy
    supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor

    params = ps.current_parameters
    params['prob_placenta_praevia'] = 1.0
    params['prob_placental_abruption_per_month'] = 1.0
    params['prob_seek_care_pregnancy_complication'] = 1.0
    params['prob_aph_placenta_praevia'] = 1.0
    params['prob_aph_placental_abruption'] = 1.0
    params['prob_mod_sev_aph'] = [0, 1]  # Force all haemorrhage as severe

    women = pregnant_women(sim)

    # Run the PregnancySupervisorEvent to generate the mni dictionary
    advance(sim, women, 1)
    ps.pregnancy_supervisor_event()
    assert ps.ps_placenta_praevia[women].all()

    # Move on to when risk of placental abruption and antepartum haemorrhage is applied
    clear_queues(sim)
    advance(sim, women, 19)
    ps.pregnancy_supervisor_event()

    assert ps.ps_placental_abruption[women].all()
    assert (ps.ps_antepartum_haemorrhage.labels(women) == 'severe').all()
    assert (ps.mni.severe_aph_onset[women] == sim.ti).all()

    # She has sought care
    mother_id = women[0]
    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare in \
        hsis_for(sim, mother_id)

    # Now clear the queue and reset haemorrhage variables
    clear_queues(sim)
    ps.ps_antepartum_haemorrhage[women] = 'none'
    ps.ps_emergency_event[women] = False

    # No care seeking, and risk of death 1: all women who experience haemorrhage should die
    params['prob_seek_care_pregnancy_complication'] = 0.0
    params['prob_antepartum_haemorrhage_death'] = 1.0

    advance(sim, women, 5)
    ps.pregnancy_supervisor_event()

    assert not alive_now(sim, ss.uids([mother_id]))[0]
    assert not ps.mni.has[mother_id]


def test_pregnancy_supervisor_pre_eclampsia_and_progression(seed):
    """Tests the application of risk of pre-eclampsia within the pregnancy supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor
    mni = ps.mni

    # The monthly risk of pre-eclampsia is 1: all women develop the condition at 22 weeks
    params = ps.current_parameters
    params['prob_pre_eclampsia_per_month'] = 1.0
    params['treatment_effect_calcium_pre_eclamp'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)

    advance(sim, women, 20)
    ps.pregnancy_supervisor_event()

    assert (ps.ps_htn_disorders.labels(women) == 'mild_pre_eclamp').all()
    assert ps.ps_prev_pre_eclamp[women].all()

    # Women with mild pre-eclampsia progress to severe pre-eclampsia at week 27, and seek care
    params['probs_for_mpe_matrix'] = [0, 0, 0, 1, 0]
    params['prob_seek_care_pregnancy_complication'] = 1.0

    advance(sim, women, 5)
    ps.pregnancy_supervisor_event()

    assert (ps.ps_htn_disorders.labels(women) == 'severe_pre_eclamp').all()
    assert mni.new_onset_spe[women].all()
    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare in \
        hsis_for(sim, women[0])

    clear_queues(sim)

    # Monthly risk of death from severe pre-eclampsia is 1, with no care seeking
    params['prob_severe_pre_eclampsia_death'] = 1.0
    params['prob_seek_care_pregnancy_complication'] = 0.0

    # prevent womans disease state from changing during the next event run
    params['probs_for_spe_matrix'] = [0, 0, 0, 1, 0]
    mni.new_onset_spe[women] = True
    ps.ps_emergency_event[women] = True

    advance(sim, women, 4)
    ps.pregnancy_supervisor_event()

    assert not alive_now(sim, women).any()


def test_pregnancy_supervisor_gestational_hypertension_and_progression(seed):
    """Tests the application of risk of gestational_hypertension within the pregnancy supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor

    params = ps.current_parameters
    params['prob_pre_eclampsia_per_month'] = 0.0
    params['prob_gest_htn_per_month'] = 1.0
    params['treatment_effect_gest_htn_calcium'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)

    advance(sim, women, 20)
    ps.pregnancy_supervisor_event()

    assert (ps.ps_htn_disorders.labels(women) == 'gest_htn').all()


def test_pregnancy_supervisor_gdm(seed):
    """Tests the application of risk of gestational diabetes within the pregnancy supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor
    ps.current_parameters['prob_gest_diab_per_month'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)
    ps.mni.delivery_setting[women] = 'home_birth'

    advance(sim, women, 20)
    ps.pregnancy_supervisor_event()

    assert (ps.ps_gest_diab.labels(women) == 'uncontrolled').all()
    assert ps.ps_prev_gest_diab[women].all()

    # A birth, and check GDM has resolved
    mother_id = women[0]
    sim.do_births(ss.uids([mother_id]))
    assert ps.ps_gest_diab.labels(ss.uids([mother_id]))[0] == 'none'


def test_pregnancy_supervisor_chorio_and_prom(seed):
    """Tests the application of risk of chorioamnionitis and PROM within the pregnancy supervisor event"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor

    params = ps.current_parameters
    params['prob_prom_per_month'] = 0.0
    params['prob_chorioamnionitis'] = 1.0
    params['prob_seek_care_pregnancy_complication'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)

    advance(sim, women, 20)
    ps.pregnancy_supervisor_event()

    # Despite risk of chorio being 1, none develop it because PROM cannot occur
    assert not ps.ps_premature_rupture_of_membranes[women].any()

    advance(sim, women, 5)
    ps.pregnancy_supervisor_event()

    assert not ps.ps_premature_rupture_of_membranes[women].any()
    assert not ps.ps_chorioamnionitis[women].any()

    params['prob_prom_per_month'] = 1.0
    params['prob_chorioamnionitis'] = 1.0
    clear_queues(sim)

    ps.ps_premature_rupture_of_membranes[women] = True
    ps.pregnancy_supervisor_event()  # The same week of gestation again

    # Check women have correctly developed chorio, and care seeking has occurred as expected
    assert ps.ps_chorioamnionitis[women].all()
    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare in \
        hsis_for(sim, women[0])

    clear_queues(sim)
    ps.ps_chorioamnionitis[women] = False

    # Finally, block care seeking and set risk of death to high
    params['prob_seek_care_pregnancy_complication'] = 0.0
    params['prob_antenatal_sepsis_death'] = 1.0
    params['baseline_prob_early_labour_onset'] = [0.0, 0.0, 0.0, 0.0]

    ps.pregnancy_supervisor_event()

    assert ps.ps_chorioamnionitis[women].all()
    assert not alive_now(sim, women).any()
    assert not ps.mni.has[women].any()


def test_induction_of_labour_logic(seed):
    """Tests the that woman who are post-term are seeking care for induction of labour"""
    sim = start(seed)
    turn_off_antenatal_pregnancy_loss(sim)
    ps = sim.pregnancysupervisor

    params = ps.current_parameters
    params['prob_seek_care_induction'] = 1.0

    women = pregnant_women(sim)
    reset_mni(sim, women)
    clear_queues(sim)

    # Run the event, all women are now 41 weeks pregnant
    advance(sim, women, 39)
    ps.pregnancy_supervisor_event()

    assert care_of_women_during_pregnancy.HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour in \
        hsis_for(sim, women[0])

    clear_queues(sim)

    # block care seeking for induction; the weekly risk of stillbirth is the monthly risk / 4.5, so set it to 4.5
    params['prob_seek_care_induction'] = 0.0
    params['prob_still_birth_per_month'] = 4.5

    ps.pregnancy_supervisor_event()
    assert not sim.contraception.is_pregnant[women].any()
    assert ps.ps_prev_stillbirth[women].all()
    assert ps.mni.delete_mni[women].all()
