import functools

import numpy as np
import starsim as ss

from tlo import Date, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.methods import (
    care_of_women_during_pregnancy,
    contraception,
    demography,
    enhanced_lifestyle,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    hiv,
    labour,
    newborn_outcomes,
    postnatal_supervisor,
    pregnancy_helper_functions,
    pregnancy_supervisor,
    symptommanager,
)
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt

start_date = Date(2010, 1, 1)


def register_modules(sim):
    """Defines sim variable and registers all modules that can be called when running the full suite of pregnancy
    modules"""

    sim.register(demography.Demography(),
                 contraception.Contraception(),
                 enhanced_lifestyle.Lifestyle(),
                 healthburden.HealthBurden(),
                 symptommanager.SymptomManager(),
                 healthsystem.HealthSystem(service_availability=['*'], cons_availability='all'),
                 newborn_outcomes.NewbornOutcomes(),
                 pregnancy_supervisor.PregnancySupervisor(),
                 care_of_women_during_pregnancy.CareOfWomenDuringPregnancy(),
                 labour.Labour(),
                 postnatal_supervisor.PostnatalSupervisor(),
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 hiv.DummyHivModule(),
                 )


def get_sim(seed, n=100):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True, custom_levels={'*': logging.WARNING}))
    register_modules(sim)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=Date(2011, 1, 1))
    sim.pregnancysupervisor.scale_all_models()  # As before the first maternal event
    return sim


def get_mother_ids(sim):
    """The women of reproductive age"""
    d = sim.demography
    alive = sim.people.alive.uids
    return alive[sim.people.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]


def run_sim_for_0_days_get_mother_id(sim):
    """An id number for a woman used within tests"""
    return ss.uids([get_mother_ids(sim)[0]])


def set_pregnancy_characteristics(sim, mother_id):
    """Set key pregnancy characteristics in order for events to run correctly"""
    sim.contraception.is_pregnant[mother_id] = True
    sim.labour.la_due_date_current_pregnancy[mother_id] = sim.ti
    sim.contraception.date_of_last_pregnancy[mother_id] = sim.ti - 38 * 7
    sim.pregnancysupervisor.ps_gestational_age_in_weeks[mother_id] = 40
    sim.pregnancysupervisor.mni.reset(mother_id)


def const(v):
    return lambda m, uids, **kw: np.full(len(uids), float(v))


def find_and_return_events_list(sim, individual_id):
    """The names of the maternal events scheduled for a person"""
    out = []
    for day, _, _, fn, uids in sim.maternal_events.heap:
        if uids is not None and int(individual_id[0]) in uids:
            f = fn.func if isinstance(fn, functools.partial) else fn
            out.append(f.__name__)
    return out


def find_and_return_hsi_events_list(sim, individual_id):
    """The HSIs (and their topen) in the queue for a person"""
    q = sim.healthsystem.queue
    q.flush()
    return [(q.hsis[h][0], t) for u, h, t in zip(q.uids, q.hsi, q.topen) if u == int(individual_id[0])]


def hsi_types(sim, individual_id):
    return [type(h) for h, _ in find_and_return_hsi_events_list(sim, individual_id)]


def clear_queues(sim):
    sim.maternal_events.heap.clear()
    q = sim.healthsystem.queue
    q.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))


def run_hsi(hsi, uids, level=None):
    hsi.level = level or hsi.FACILITY_LEVEL
    out = hsi.apply(ss.uids(uids), np.zeros(len(uids), dtype=np.int64))
    hsi.level = hsi.FACILITY_LEVEL
    return out


def test_run_no_constraints(tmpdir, seed):
    """This test runs a simulation with a functioning health system with full service availability and no set
    constraints"""
    sim = Simulation(start_date=start_date, seed=seed, log_config={"filename": "log", "directory": tmpdir,
                                                                   'suppress_stdout': True})

    register_modules(sim)
    sim.make_initial_population(n=1000)
    sim.simulate(end_date=Date(2015, 1, 1))

    # check that no errors have been logged during the simulation run
    output = parse_log_file(sim.log_filepath)
    assert 'error' not in output['tlo.methods.labour']


def test_event_scheduling_for_labour_onset_and_home_birth_no_care_seeking(seed):
    """This test checks that women who choose to give birth at home will correctly deliver at home and the scheduling
    events if she chooses not to seek care following a complication"""
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    mni = sim.pregnancysupervisor.mni
    params = sim.labour.cp

    # Set pregnancy characteristics that will allow the labour events to run
    set_pregnancy_characteristics(sim, mother_id)

    # Force a home birth (TLO's test_care_seeking_probs = [1, 0, 0])
    sim.labour.la_linear_models['probability_delivery_at_home'] = const(1.0)
    sim.labour.la_linear_models['probability_delivery_health_centre'] = const(0.0)
    params['probability_delivery_hospital'] = 0.0
    sim.labour.la_linear_models['postnatal_check'] = const(0.0)
    params['cfr_pp_sepsis'] = 0.0
    params['cfr_eclampsia'] = 0.0
    params['cfr_severe_pre_eclamp'] = 0.0
    params['cfr_pp_pph'] = 0.0

    # run labour onset
    sim.labour.labour_onset_event(mother_id)
    assert mni.labour_state[mother_id[0]] == 'term_labour'
    assert mni.delivery_setting[mother_id[0]] == 'home_birth'

    # Check that the correct events are scheduled for this woman whose labour has started
    events = find_and_return_events_list(sim, mother_id)
    assert 'birth_and_postnatal_outcomes_event' in events
    assert 'labour_death_and_still_birth_event' in events
    assert 'labour_at_home_event' in events

    # Check she will not attend for facility delivery
    assert labour.HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour not in hsi_types(sim, mother_id)

    # run birth event as this event manages scheduling of postpartum events
    clear_queues(sim)

    # Set care seeking odds to 0
    params['prob_careseeking_for_complication'] = 0.0
    params['prob_careseeking_for_complication_pn'] = 0.0

    sim.labour.birth_and_postnatal_outcomes_event(mother_id)

    # And finally check the first event of the postnatal module is correctly scheduled and no PNC is scheduled
    assert 'postnatal_week_one_maternal_event' in find_and_return_events_list(sim, mother_id)
    assert labour.HSI_Labour_ReceivesPostnatalCheck not in hsi_types(sim, mother_id)


def test_event_scheduling_for_care_seeking_during_home_birth(seed):
    """This test checks that women who choose to give birth at home will correctly deliver at home and the scheduling
    events if shes chooses to seek care following a complication"""
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    set_pregnancy_characteristics(sim, mother_id)
    mni = sim.pregnancysupervisor.mni
    params = sim.labour.cp

    # Run the labour onset
    sim.labour.labour_onset_event(mother_id)

    # Clear the event queues
    clear_queues(sim)

    # Force the woman to experience some complications and force that she will seek care
    mni.delivery_setting[mother_id] = 'home_birth'
    params['prob_obstruction_cpd'] = 1.0
    params['prob_careseeking_for_complication'] = 1.0

    # Run the intrapartum home birth event
    sim.labour.labour_at_home_event(mother_id)

    # check the correct variables are stored in the mni
    assert sim.labour.la_obstructed_labour[mother_id[0]]
    assert mni.sought_care_for_complication[mother_id[0]]
    assert mni.sought_care_labour_phase[mother_id[0]] == 'intrapartum'

    # Check that the woman will correctly seek care through HSI_GenericEmergencyFirstAppt
    assert HSI_GenericEmergencyFirstAppt in hsi_types(sim, mother_id)

    # Now run the event
    run_hsi(sim.labour.emergency_hsi, mother_id)

    # Check she has been correctly identified as being in labour and is sent to the labour ward
    assert labour.HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour in hsi_types(sim, mother_id)

    # Clear the queues
    clear_queues(sim)

    # update key variables
    mni.sought_care_for_complication[mother_id] = False
    mni.sought_care_labour_phase[mother_id] = 'none'

    # force a complication and care seeking
    params['prob_pph_uterine_atony'] = 1.0
    params['prob_careseeking_for_complication_pn'] = 1.0

    # run postpartum home event
    sim.labour.birth_and_postnatal_outcomes_event(mother_id)
    assert labour.HSI_Labour_ReceivesPostnatalCheck in hsi_types(sim, mother_id)


def test_event_scheduling_for_labour_onset_and_facility_delivery(seed):
    """This test checks that women who choose to give birth at a facility will correctly seek care and the scheduling
    of the events is correct"""
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    mni = sim.pregnancysupervisor.mni

    # Set pregnancy characteristics that will allow the labour events to run
    set_pregnancy_characteristics(sim, mother_id)

    # force this woman to decide to deliver at a health centre (TLO's test_care_seeking_probs = [0, 1, 0])
    sim.labour.la_linear_models['probability_delivery_at_home'] = const(0.0)
    sim.labour.la_linear_models['probability_delivery_health_centre'] = const(1.0)
    sim.labour.cp['probability_delivery_hospital'] = 0.0

    # run the labour onset event, check the correct mni variables are updated
    sim.labour.labour_onset_event(mother_id)
    assert mni.labour_state[mother_id[0]] == 'term_labour'
    assert mni.delivery_setting[mother_id[0]] == 'health_centre'

    # check birth and death events scheduled
    events = find_and_return_events_list(sim, mother_id)
    assert 'birth_and_postnatal_outcomes_event' in events
    assert 'labour_death_and_still_birth_event' in events

    # now check the woman has correctly been scheduled the labour HSI
    topen = [t for h, t in find_and_return_hsi_events_list(sim, mother_id)
             if isinstance(h, labour.HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour)][0]
    assert topen == sim.ti


def test_event_scheduling_for_admissions_from_antenatal_inpatient_ward_for_caesarean_section(seed):
    """This test checks that women who have been admitted from antenatal care to delivery via caesarean have the correct
     care and event scheduled"""
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    mni = sim.pregnancysupervisor.mni

    # Set pregnancy characteristics that will allow the labour events to run
    set_pregnancy_characteristics(sim, mother_id)

    # Set the property that shows shes been admitted from AN care
    sim.careofwomenduringpregnancy.ac_admitted_for_immediate_delivery[mother_id] = 'caesarean_now'

    # set key parameters
    params = sim.labour.cp
    params['mean_hcw_competence_hc'] = 1.0
    params['mean_hcw_competence_hp'] = 1.0
    params['prob_hcw_avail_surg'] = 1.0

    # Run the labour onset, check she will correctly deliver at a hospital level facility
    sim.labour.labour_onset_event(mother_id)
    assert mni.labour_state[mother_id[0]] == 'term_labour'
    assert mni.delivery_setting[mother_id[0]] == 'hospital'

    # Check the first HSI is scheduled
    topen = [t for h, t in find_and_return_hsi_events_list(sim, mother_id)
             if isinstance(h, labour.HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour)][0]
    assert topen == sim.ti

    # Run the first HSI
    run_hsi(sim.labour.sba_hsi, mother_id, level='2')

    # Check she has correctly been sent to the next HSI where the caesarean occurs
    topen = [t for h, t in find_and_return_hsi_events_list(sim, mother_id)
             if isinstance(h, labour.HSI_Labour_ReceivesComprehensiveEmergencyObstetricCare)][0]
    assert topen == sim.ti

    # Run the caesarean HSI
    run_hsi(sim.labour.cemonc['intrapartum'], mother_id, level='1b')

    # Check key variables are updated
    assert mni.mode_of_delivery[mother_id[0]] == 'caesarean_section'
    assert mni.amtsl_given[mother_id[0]]
    assert sim.labour.la_previous_cs_delivery[mother_id[0]]

    # Run the birth event
    sim.labour.birth_and_postnatal_outcomes_event(mother_id)
    assert sim.labour.la_is_postpartum[mother_id[0]]


def test_application_of_risk_of_complications_in_intrapartum_and_postpartum_phases(seed):
    """This test checks that risk of complication in the intrapartum and postpartum phase are applied to women as
    expected """
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    set_pregnancy_characteristics(sim, mother_id)
    mni = sim.pregnancysupervisor.mni
    la = sim.labour

    # Force all complications and preceding complications to occur
    params = la.cp
    params['prob_obstruction_cpd'] = 1.0
    params['prob_obstruction_malpos_malpres'] = 1.0
    params['prob_placental_abruption_during_labour'] = 1.0
    params['prob_aph_placental_abruption_labour'] = 1.0
    params['prob_sepsis_chorioamnionitis'] = 1.0
    params['prob_uterine_rupture'] = 1.0

    # Call the function responsible to applying risk of complications
    for complication in ['obstruction_cpd', 'obstruction_malpos_malpres',
                         'placental_abruption', 'antepartum_haem', 'sepsis_chorioamnionitis', 'uterine_rupture']:
        la.set_intrapartum_complications(mother_id, complication=complication)

    # Check that this mother is experiencing all complications as she should
    m = mother_id[0]
    assert la.la_obstructed_labour[m]
    assert mni.cpd[m]
    assert la.la_placental_abruption[m]
    assert la.la_antepartum_haem[m] != la.la_antepartum_haem.code('none')
    assert la.la_sepsis[m]
    assert mni.chorio_in_preg[m]
    assert la.la_uterine_rupture[m]

    # Now repeat this process checking the application of risk of complications in the immediate postpartum period
    params['prob_sepsis_endometritis'] = 1.0
    params['prob_sepsis_urinary_tract'] = 1.0
    params['prob_sepsis_skin_soft_tissue'] = 1.0
    params['prob_sepsis_other_maternal_infection_pp'] = 1.0
    params['prob_pph_uterine_atony'] = 1.0
    params['prob_pph_retained_placenta'] = 1.0
    params['prob_pph_other_causes'] = 1.0

    for complication in ['sepsis_endometritis', 'sepsis_urinary_tract', 'sepsis_skin_soft_tissue',
                         'pph_uterine_atony', 'pph_retained_placenta', 'pph_other']:
        la.set_postpartum_complications(mother_id, complication=complication)

    assert la.la_sepsis_pp[m]
    assert mni.endo_pp[m]
    assert la.la_postpartum_haem[m]
    assert mni.uterine_atony[m]
    assert mni.retained_placenta[m]


def test_logic_within_death_and_still_birth_events(seed):
    """This test checks that risk of death and stillbirth during labour are applied as expected"""
    sim = get_sim(seed)
    mothers = get_mother_ids(sim)
    mother_id = ss.uids([mothers[0]])
    la, ps, P = sim.labour, sim.pregnancysupervisor, sim.labour.props
    mni = ps.mni

    # set the intercept values for the death LMs to 1 to force death to occur
    params = la.cp
    params['cfr_sepsis'] = 1.0
    params['cfr_eclampsia'] = 1.0
    params['cfr_severe_pre_eclamp'] = 1.0
    params['cfr_aph'] = 1.0
    params['cfr_uterine_rupture'] = 1.0
    params['cfr_pp_pph'] = 1.0

    sim.contraception.is_pregnant[mother_id] = True
    mni.reset(mother_id)

    # set some complications to cause death
    la.la_sepsis[mother_id] = True
    la.la_antepartum_haem[mother_id] = 'severe'
    la.la_uterine_rupture[mother_id] = True
    ps.ps_htn_disorders[mother_id] = 'eclampsia'

    causes = pregnancy_helper_functions.check_for_risk_of_death_from_cause_maternal(la, mother_id, timing='intrapartum')

    # ensure they are correctly captured in the death event
    assert causes[0] is not None

    # Reset variables to now test the postpartum application of risk
    sim.contraception.is_pregnant[mother_id] = False
    la.la_sepsis_pp[mother_id] = True
    la.la_postpartum_haem[mother_id] = True
    P['pn_htn_disorders'][mother_id] = 'severe_pre_eclamp'
    mni.new_onset_spe[mother_id] = True

    causes = pregnancy_helper_functions.check_for_risk_of_death_from_cause_maternal(la, mother_id, timing='postnatal')
    assert causes[0] is not None

    # Now we test the event as a whole...
    set_pregnancy_characteristics(sim, mother_id)
    la.women_in_labour.has[mother_id] = True
    la.la_currently_in_labour[mother_id] = True

    # run death event
    la.labour_death_and_still_birth_event(mother_id)

    # Check the mother has died
    assert not la.alive(mother_id)[0]

    # Use a second woman (the first can't be brought back to life), with the same complications
    mother_id = ss.uids([mothers[1]])
    set_pregnancy_characteristics(sim, mother_id)
    la.women_in_labour.has[mother_id] = True
    la.la_currently_in_labour[mother_id] = True
    la.la_sepsis[mother_id] = True
    la.la_antepartum_haem[mother_id] = 'severe'
    la.la_uterine_rupture[mother_id] = True
    ps.ps_htn_disorders[mother_id] = 'eclampsia'

    # set risk of death to 0 but set risk of stillbirth to 1
    for k in ['cfr_sepsis', 'cfr_pp_sepsis', 'cfr_eclampsia', 'cfr_severe_pre_eclamp', 'cfr_aph', 'cfr_uterine_rupture',
              'cfr_pp_pph']:
        params[k] = 0.0
    params['prob_ip_still_birth'] = 1.0

    # run the event again and check the correct variables have been updated to signify stillbirth
    la.labour_death_and_still_birth_event(mother_id)
    m = mother_id[0]
    assert la.alive(mother_id)[0]
    assert la.la_intrapartum_still_birth[m]
    assert ps.ps_prev_stillbirth[m]
    assert not sim.contraception.is_pregnant[m]


def test_bemonc_treatments_are_delivered_correctly_with_no_cons_or_quality_constraints_via_functions(seed):
    """This test checks that interventions delivered during the primary delivery HSI are correctly administered and
    effect death/outcome in the way that is expected """
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    m = mother_id[0]
    la, ps = sim.labour, sim.pregnancysupervisor
    mni = ps.mni
    sim.contraception.is_pregnant[mother_id] = True
    mni.reset(mother_id)

    # set key parameters
    params = la.cp
    params['mean_hcw_competence_hc'] = 1.0
    params['mean_hcw_competence_hp'] = 1.0
    params['prob_hcw_avail_iv_abx'] = 1.0
    params['prob_hcw_avail_uterotonic'] = 1.0
    params['prob_hcw_avail_anticonvulsant'] = 1.0
    params['prob_hcw_avail_avd'] = 1.0
    params['prob_hcw_avail_man_r_placenta'] = 1.0

    # an HSI that the treatment functions will call
    hsi_event = la.sba_hsi

    # Set woman to have severe pre-eclampsia, run function and check that treatment (mgso4) is delivered
    ps.ps_htn_disorders[mother_id] = 'severe_pre_eclamp'
    mni.new_onset_spe[mother_id] = True

    la.assessment_and_treatment_of_severe_pre_eclampsia_mgso4(hsi_event, mother_id, 'ip')
    assert la.la_severe_pre_eclampsia_treatment[m]

    # Now check she also would receive antihypertensives
    la.assessment_and_treatment_of_hypertension(hsi_event, mother_id, 'ip')
    assert la.la_maternal_hypertension_treatment[m]

    # Set disease status to eclampsia and run the appropriate intervention function, check treatment delivered
    ps.ps_htn_disorders[mother_id] = 'eclampsia'
    la.assessment_and_treatment_of_eclampsia(hsi_event, mother_id, 'ip')
    assert la.la_eclampsia_treatment[m]

    # Set woman to be in obstructed labour due to CPD
    la.la_obstructed_labour[mother_id] = True
    mni.cpd[mother_id] = True

    # Run the event and check she has correctly been referred for caesarean
    la.assessment_for_assisted_vaginal_delivery(hsi_event, mother_id, indication='ol')
    assert mni.referred_for_cs[m]

    # Remove CPD as a cause and set probability of AVD being successful to 1
    mni.cpd[mother_id] = False
    params['prob_successful_assisted_vaginal_delivery'] = 1.0
    la.assessment_for_assisted_vaginal_delivery(hsi_event, mother_id, indication='ol')
    assert mni.mode_of_delivery[m] == 'instrumental'

    # Next set the women to have sepsis and check she is treated
    la.la_sepsis[mother_id] = True
    la.assessment_and_treatment_of_maternal_sepsis(hsi_event, mother_id, 'ip')
    assert la.la_sepsis_treatment[m]

    # Severe antepartum haemorrhage: referred for blood and a caesarean section
    la.la_antepartum_haem[mother_id] = 'severe'
    la.assessment_and_plan_for_antepartum_haemorrhage(hsi_event, mother_id)
    assert mni.referred_for_cs[m]
    assert mni.referred_for_blood[m]

    # Reset those properties
    mni.referred_for_cs[mother_id] = False
    mni.referred_for_blood[mother_id] = False

    # Now check a woman with uterine rupture is correctly referred for surgery, caesarean and blood
    la.la_uterine_rupture[mother_id] = True
    la.assessment_for_referral_uterine_rupture(hsi_event, mother_id)
    assert mni.referred_for_cs[m]
    assert mni.referred_for_blood[m]
    assert mni.referred_for_surgery[m]


def test_cemonc_event_and_treatments_are_delivered_correct_with_no_cons_or_quality_constraints(seed):
    """This test checks that interventions delivered during the CEmONC HSI are correctly administered and
    effect death/outcome in the way that is expected """
    sim = get_sim(seed)
    mother_id = run_sim_for_0_days_get_mother_id(sim)
    m = mother_id[0]
    set_pregnancy_characteristics(sim, mother_id)
    la = sim.labour
    mni = sim.pregnancysupervisor.mni

    # set key parameters
    params = la.cp
    params['mean_hcw_competence_hc'] = 1.0
    params['mean_hcw_competence_hp'] = 1.0
    params['prob_hcw_avail_surg'] = 1.0
    params['prob_hcw_avail_blood_tran'] = 1.0

    # Run labour onset event to update additional variables
    la.labour_onset_event(mother_id)

    ip_cemonc_event = la.cemonc['intrapartum']
    pp_cemonc_event = la.cemonc['postpartum']

    # Test uterine rupture surgery
    mni.referred_for_surgery[mother_id] = True
    mni.referred_for_cs[mother_id] = True
    la.la_uterine_rupture[mother_id] = True

    # Force success rate of surgery to 1
    params['success_rate_uterine_repair'] = 1.0

    # Run the surgery and check the treatment has been delivered
    run_hsi(ip_cemonc_event, mother_id, level='1b')
    assert la.la_uterine_rupture_treatment[m]
    assert not la.la_has_had_hysterectomy[m]

    # Now set the success rate of repair to 0 and run the event again: hysterectomy
    params['success_rate_uterine_repair'] = 0.0
    run_hsi(ip_cemonc_event, mother_id, level='1b')
    assert la.la_has_had_hysterectomy[m]

    # Test blood transfusion
    la.la_uterine_rupture[mother_id] = False
    la.la_has_had_hysterectomy[mother_id] = False
    mni.referred_for_blood[mother_id] = True
    run_hsi(ip_cemonc_event, mother_id, level='1b')

    # Check the transfusion is delivered
    assert mni.received_blood_transfusion[m]

    # reset the property
    mni.referred_for_blood[mother_id] = False

    # Test PPH surgery - uterine atony
    la.la_postpartum_haem[mother_id] = True
    la.la_is_postpartum[mother_id] = True
    mni.referred_for_surgery[mother_id] = True
    mni.uterine_atony[mother_id] = True
    la.la_date_most_recent_delivery[mother_id] = sim.ti

    # force surgery to be successful
    params['success_rate_pph_surgery'] = 1.0

    # run event, check the women underwent successful surgery and didnt have a hysterectomy
    run_hsi(pp_cemonc_event, mother_id, level='1b')
    assert not (la.la_postpartum_haem_treatment[m] & labour.PPH_TREATMENT['hysterectomy'])
    assert not la.la_has_had_hysterectomy[m]

    # clear queues and add woman back onto labour list
    clear_queues(sim)
    la.women_in_labour.has[mother_id] = True
    la.la_currently_in_labour[mother_id] = True
    la.la_postpartum_haem[mother_id] = True
    mni.referred_for_surgery[mother_id] = True

    # now set surgery success to 0 and check that hysterectomy occurred
    params['success_rate_pph_surgery'] = 0.0
    la.la_postpartum_haem_treatment[mother_id] = 0
    run_hsi(pp_cemonc_event, mother_id, level='1b')

    assert la.la_has_had_hysterectomy[m]
