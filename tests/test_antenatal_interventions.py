import numpy as np
import starsim as ss

from tlo import Date, Simulation, logging
from tlo.methods import (
    care_of_women_during_pregnancy,
    contraception,
    demography,
    depression,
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
    symptommanager,
    tb,
)
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt
from tlo.methods.pregnancy_helper_functions import alive_now

start_date = Date(2010, 1, 1)
cow_hsis = care_of_women_during_pregnancy


def core_modules():
    return [demography.Demography(),
            contraception.Contraception(),
            enhanced_lifestyle.Lifestyle(),
            healthburden.HealthBurden(),
            healthsystem.HealthSystem(service_availability=['*'], cons_availability='all'),
            newborn_outcomes.NewbornOutcomes(),
            pregnancy_supervisor.PregnancySupervisor(),
            care_of_women_during_pregnancy.CareOfWomenDuringPregnancy(),
            symptommanager.SymptomManager(),
            labour.Labour(),
            postnatal_supervisor.PostnatalSupervisor(),
            healthseekingbehaviour.HealthSeekingBehaviour()]


def register_all_modules(seed, modules=None):
    """Register all modules that are required for ANC to run"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True,
                                                                         custom_levels={'*': logging.WARNING}))
    sim.register(*(modules or core_modules() + [hiv.DummyHivModule()]))
    return sim


def run_sim_for_0_days_get_mother_id(sim, n=100):
    """Initialise a simulation (run for 0 days), and select a woman of reproductive age, with an entry in the mni"""
    if sim.pop_size is None:
        sim.make_initial_population(n=n)
    sim.initialise(end_date=Date(2012, 1, 1))
    sim.pregnancysupervisor.scale_all_models()
    d, ppl = sim.demography, sim.people
    alive = ppl.alive.uids
    women_repro = alive[ppl.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]
    mother_id = women_repro[0]
    sim.pregnancysupervisor.mni.reset(ss.uids([mother_id]))
    clear_queues(sim)
    return ss.uids([mother_id])


def clear_queues(sim):
    q = sim.healthsystem.queue
    q.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))
    sim.maternal_events.heap.clear()


def queued_hsis(sim, one):
    """The HSIs in the queue for a person: (HSI, topen) for each"""
    q = sim.healthsystem.queue
    q.flush()
    return [(q.hsis[h][0], t) for u, h, t in zip(q.uids, q.hsi, q.topen) if u == one[0]]


def hsi_names(sim, one):
    return [type(hsi).__name__ for hsi, _ in queued_hsis(sim, one)]


def hsi_date(sim, one, cls):
    """The first day of an HSI of a type in the queue for a person"""
    return [t for hsi, t in queued_hsis(sim, one) if isinstance(hsi, cls)][0]


def event_days(sim, one, name):
    """The days of the maternal events of a kind queued for a person"""
    return [day for day, _, _, fn, uids in sim.maternal_events.heap
            if uids is not None and one[0] in uids and getattr(fn, 'func', fn).__name__ == name]


def apply(hsi, one):
    """Run an HSI for one person (as TLO's tests call `apply()`, outside the health system: any bed-days it imposes do
    not make her an in-patient)"""
    hs = hsi.sim.healthsystem
    inpatient = hs.hs_is_inpatient[one].copy()
    out = hsi.apply(one, np.zeros(len(one), dtype=np.int64))
    hs.hs_is_inpatient[one] = inpatient
    return out


def move_on(sim, one, weeks):
    """Move a woman's pregnancy on by some weeks: the dates in the past and gestational age forward (as TLO's tests move
    the date of the simulation on)"""
    days = 7 * weeks
    for arr in [sim.contraception.date_of_last_pregnancy, sim.pregnancysupervisor.ps_date_of_anc1,
                sim.careofwomenduringpregnancy.ac_date_next_contact]:
        arr[one] = arr[one] - days
    mni = sim.pregnancysupervisor.mni
    for name in ['hypertension_onset', 'gest_diab_onset']:
        getattr(mni, name)[one] = getattr(mni, name)[one] - days
    sim.pregnancysupervisor.ps_gestational_age_in_weeks[one] = sim.pregnancysupervisor.ps_gestational_age_in_weeks[one] + weeks


def test_perfect_run_of_anc_contacts_no_constraints(seed):
    """This test calls all 8 of the ANC contacts for a relevant woman and tests that sequential daisy-chain event
    scheduling is happening correctly and that (when no quality or consumable constraints are applied) women receive all
    the correct screening and medication-based interventions during ANC (at the correct gestational age).
    """
    sim = register_all_modules(seed, core_modules() + [depression.Depression(), malaria.Malaria(), epi.Epi(), tb.Tb(),
                                                       hiv.Hiv()])
    sim.make_initial_population(n=100)

    params = sim.modules['CareOfWomenDuringPregnancy'].parameters
    params_dep = sim.modules['Depression'].parameters

    # Set sensitivity/specificity of dx_tests to one
    params_dep['sensitivity_of_assessment_of_depression'] = 1.0
    for test in ['bp_monitoring', 'urine_protein_1_plus', 'poc_hb_test', 'fbc_hb_test', 'blood_test_glucose']:
        params[f'sensitivity_{test}'] = 1.0
        params[f'specificity_{test}'] = 1.0

    # Set prob of depression screening for perinatal female to one
    params_dep['pr_assessed_for_depression_for_perinatal_female'] = 1.0

    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow, la = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy, sim.labour

    # Set key pregnancy variables: the first ANC is today, 8 weeks into the pregnancy
    co.is_pregnant[one] = True
    co.date_of_last_pregnancy[one] = sim.ti - 8 * 7
    ps.ps_anc4[one] = True
    ps.ps_date_of_anc1[one] = sim.ti
    ps.ps_gestational_age_in_weeks[one] = 10
    sim.lifestyle.li_bmi[one] = 1
    la.la_parity[one] = 0
    ps.ps_prev_gest_diab[one] = True

    # Set some complications that should be detected in ANC leading to further action
    ps.ps_htn_disorders[one] = 'mild_pre_eclamp'
    sim.depression.de_depr[one] = True

    # ensure care seeking will continue for all ANC visits
    params = cow.current_parameters
    for k in [2, 3, 5, 6, 7, 8]:
        params[f'prob_seek_anc{k}'] = 1.0

    # Set parameters used to determine if HCW will deliver intervention (if consumables available) to 1
    for k in ['urine_ds', 'bp', 'depression_screen', 'gdm_test', 'bep', 'llitn', 'iptp', 'hiv_test', 'poct', 'tt']:
        params[f'prob_intervention_delivered_{k}'] = 1.0
    params['prob_adherent_ifa'] = 1.0

    # ========================================== ANC 1 TESTING =======================================================
    # Check that this HSI will schedule the next HSI at the right gestation in the contact scheduled for this woman
    assert cow.determine_gestational_age_for_next_contact(one)[0] == 20

    # Run the event and check that the visit has been recorded along with the date of the next visit
    apply(cow.anc[1], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 1

    # Key interventions started at ANC1: iron & folic acid supplementation, balanced energy and protein supplementation
    assert cow.ac_receiving_iron_folic_acid[mother_id]
    assert cow.ac_receiving_bep_supplements[mother_id]

    hsi_events = hsi_names(sim, one)

    # Individual should have undergone depression screening, and then been diagnosed and started on treatment
    assert sim.depression.de_ever_diagnosed_depression[mother_id]
    assert 'HSI_Depression_TalkingTherapy' in hsi_events
    assert 'HSI_Depression_Start_Antidepressant' in hsi_events

    # Additionally she should be scheduled to receive tetanus vaccination, and HIV testing
    assert any(isinstance(hsi, epi.HSI_TdVaccine) for hsi, _ in queued_hsis(sim, one))
    assert 'HSI_Hiv_TestAndRefer' in hsi_events

    # As she has pre-eclampsia, she should have been admitted for treatment (and that DALY onset is stored)
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare' in hsi_events
    assert ps.mni.hypertension_onset[mother_id] == sim.ti

    # The next ANC event in the schedule has been scheduled (and at the correct time)
    assert 'HSI_CareOfWomenDuringPregnancy_SecondAntenatalCareContact' in hsi_events
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 10 * 7

    # =============================================== ANC 2 TESTING ==================================================
    move_on(sim, one, 10)
    clear_queues(sim)

    # Assume she is now on treatment for her hypertension (via inpatient ward)
    cow.ac_gest_htn_on_treatment[one] = True

    apply(cow.anc[2], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 2

    # Interventions specific to visit 2: calcium supplementation
    assert cow.ac_receiving_calcium_supplements[mother_id]

    # A woman with a pre-exsisting condition who is on treatment is not readmitted if her condition has not progressed
    hsi_events = hsi_names(sim, one)
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare' not in hsi_events
    assert any(isinstance(hsi, epi.HSI_TdVaccine) for hsi, _ in queued_hsis(sim, one))
    assert 'HSI_CareOfWomenDuringPregnancy_ThirdAntenatalCareContact' in hsi_events
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 6 * 7

    # =============================================== ANC 3 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 6)

    # She has developed gestational diabetes (and has a risk factor for GDM, which should trigger screening)
    ps.ps_gest_diab[one] = 'uncontrolled'
    ps.ps_prev_gest_diab[one] = True
    sim.lifestyle.li_bmi[one] = 4

    apply(cow.anc[3], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 3

    # She has been screened for diabetes, and will be admitted for treatment
    hsi_events = hsi_names(sim, one)
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare' in hsi_events
    assert ps.mni.gest_diab_onset[mother_id] == sim.ti
    assert 'HSI_CareOfWomenDuringPregnancy_FourthAntenatalCareContact' in hsi_events
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 4 * 7

    # =============================================== ANC 4 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 4)

    # Her diabetes is now controlled by treatment
    ps.ps_gest_diab[one] = 'controlled'
    cow.ac_gest_diab_on_treatment[one] = 'insulin'

    apply(cow.anc[4], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 4
    assert 'HSI_CareOfWomenDuringPregnancy_FifthAntenatalCareContact' in hsi_names(sim, one)
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 4 * 7

    # =============================================== ANC 5 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 4)

    # The woman has experienced progression of her disease between appointments
    ps.ps_htn_disorders[one] = 'severe_pre_eclamp'
    ps.mni.new_onset_spe[one] = True

    apply(cow.anc[5], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 5

    # Her severe pre-eclampsia has been identified and she is admitted (despite already being on antihypertensives)
    hsi_events = hsi_names(sim, one)
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare' in hsi_events
    assert 'HSI_CareOfWomenDuringPregnancy_SixthAntenatalCareContact' in hsi_events
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 2 * 7

    # =============================================== ANC 6 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 2)

    # She has developed severe anaemia between appointments
    ps.ps_htn_disorders[one] = 'mild_pre_eclamp'
    ps.ps_anaemia_in_pregnancy[one] = 'severe'

    apply(cow.anc[6], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 6

    # Her severe anaemia has been identified via point of care screening and she is admitted
    hsi_events = hsi_names(sim, one)
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare' in hsi_events
    assert 'HSI_CareOfWomenDuringPregnancy_SeventhAntenatalCareContact' in hsi_events
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 2 * 7

    # =============================================== ANC 7 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 2)
    ps.ps_anaemia_in_pregnancy[one] = 'none'

    apply(cow.anc[7], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 7
    assert 'HSI_CareOfWomenDuringPregnancy_EighthAntenatalCareContact' in hsi_names(sim, one)
    assert cow.ac_date_next_contact[mother_id] == sim.ti + 2 * 7

    # =============================================== ANC 8 TESTING ==================================================
    clear_queues(sim)
    move_on(sim, one, 2)

    apply(cow.anc[8], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 8


def test_anc_contacts_that_should_not_run_wont_run(seed):
    """This test checks the inbuilt functions within ANC1 and ANC subsequent that should block, and in some cases
     reschedule, ANC visits for women when the HSI runs and is no longer appropriate for them """
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow, la = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy, sim.labour

    params = cow.current_parameters
    for k in [2, 3, 5, 6, 7, 8]:
        params[f'prob_seek_anc{k}'] = 1.0

    # Set key pregnancy variables: the first ANC is today, 8 weeks into the pregnancy
    co.is_pregnant[one] = True
    co.date_of_last_pregnancy[one] = sim.ti - 8 * 7
    ps.ps_date_of_anc1[one] = sim.ti
    la.set_date_of_labour(one)

    # ----------------------------------------- ANC 1 ----------------------------------------------------------------
    # Set mother to being currently in labour: the HSI doesn't run and another ANC is not scheduled
    la.la_currently_in_labour[one] = True
    apply(cow.anc[1], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 0
    assert np.isnan(cow.ac_date_next_contact[mother_id])

    # Very young gestational age (ANC likely scheduled from the last pregnancy): the HSI doesn't run
    la.la_currently_in_labour[one] = False
    ps.ps_gestational_age_in_weeks[one] = 4
    apply(cow.anc[1], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 0
    assert np.isnan(cow.ac_date_next_contact[mother_id])

    # An inpatient when she is due for her first ANC appointment: ANC hasn't run but she is scheduled to return for ANC 1
    # at the next gestational age in the schedule
    ps.ps_gestational_age_in_weeks[one] = 10
    sim.healthsystem.hs_is_inpatient[one] = True
    clear_queues(sim)
    apply(cow.anc[1], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 0
    assert np.isnan(cow.ac_date_next_contact[mother_id])

    date_event = hsi_date(sim, one, cow_hsis.HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact)
    assert date_event == sim.ti + 10 * 7
    assert ps.ps_date_of_anc1[mother_id] == sim.ti + 10 * 7

    # ----------------------------------- SUBSEQUENT ANC CONTACTS ----------------------------------------------------
    clear_queues(sim)
    ps.ps_gestational_age_in_weeks[one] = 20
    cow.ac_total_anc_visits_current_pregnancy[one] = 1
    sim.healthsystem.hs_is_inpatient[one] = True

    # Run the event and check its hasnt ran as expected, and has been rescheduled for the next gestational age
    apply(cow.anc[2], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 1
    assert 'HSI_CareOfWomenDuringPregnancy_SecondAntenatalCareContact' in hsi_names(sim, one)
    assert not np.isnan(cow.ac_date_next_contact[mother_id])


def test_daisy_chain_care_seeking_logic_to_ensure_certain_number_of_contact(seed):
    """Women who are predicted at least 4 visits are automatically scheduled the next visit in the schedule (if that
    visit number is below 4); women who are not predicted 4 or more visits will seek care based on the value of a care
    seeking parameter"""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    ps, cow = sim.pregnancysupervisor, sim.careofwomenduringpregnancy
    ps.ps_gestational_age_in_weeks[one] = 10

    # This woman has been determined to attend at least four visits
    ps.ps_anc4[one] = True
    cow.antenatal_care_scheduler(one, 2, np.array([20]))

    date_event = hsi_date(sim, one, cow_hsis.ANC_HSIS[2])
    assert date_event == sim.ti + 10 * 7
    assert cow.ac_date_next_contact[mother_id] == date_event

    # Clear the queue and reset 'ps_anc4'
    clear_queues(sim)
    cow.ac_date_next_contact[one] = np.nan
    ps.ps_anc4[one] = False

    # Not predetermined to attend at least 4: a probability (here 0) determines whether she will return for the next visit
    cow.current_parameters['prob_seek_anc3'] = 0
    cow.antenatal_care_scheduler(one, 3, np.array([26]))
    assert 'HSI_CareOfWomenDuringPregnancy_ThirdAntenatalCareContact' not in hsi_names(sim, one)


def test_initiation_of_treatment_for_maternal_anaemia_during_antenatal_inpatient_care(seed):
    """Test the treatment delivered to women who are admitted to the antenatal ward with anaemia of differing
    severities"""
    sim = register_all_modules(seed)
    sim.make_initial_population(n=100)

    # Set DxTest parameters to 1 to ensure anaemia is detected correctly, and treatment parameters to 1
    params = sim.modules['CareOfWomenDuringPregnancy'].parameters
    params['sensitivity_fbc_hb_test'] = 1.0
    params['specificity_fbc_hb_test'] = 1.0
    params['treatment_effect_blood_transfusion_anaemia'] = 1.0
    params['prob_adherent_ifa'] = 1.0

    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    co.is_pregnant[one] = True
    ps.ps_gestational_age_in_weeks[one] = 22

    lparams = sim.labour.current_parameters
    lparams['prob_hcw_avail_blood_tran'] = 1.0
    lparams['mean_hcw_competence_hp'] = 1.0

    ps.ps_anaemia_in_pregnancy[one] = 'severe'

    apply(cow.antenatal_ward_hsi, one)

    # She has been treated via blood transfusion and is no longer anaemic (and the date of resolution is stored)
    assert ps.ps_anaemia_in_pregnancy.labels(one)[0] == 'none'
    assert ps.mni.severe_anaemia_resolution[mother_id] == sim.ti

    # She has now been started on regular iron and folic acid
    assert cow.ac_receiving_iron_folic_acid[mother_id]

    # And she has been scheduled to return for follow up testing in 1 months time
    date_event = hsi_date(sim, one, cow_hsis.HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia)
    assert date_event == sim.ti + 28

    clear_queues(sim)

    # The womans anaemia has returned between inpatient care and outpatient care, she has ANC visit in 2 weeks time
    ps.ps_anaemia_in_pregnancy[one] = 'moderate'
    cow.ac_date_next_contact[one] = sim.ti + 14

    apply(cow.anaemia_hsi, one)

    # She has been identified as anaemic again and will be readmitted for treatment
    date_event = hsi_date(sim, one, cow_hsis.HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare)
    assert date_event == sim.ti
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia' not in hsi_names(sim, one)


def test_initiation_of_treatment_for_hypertensive_disorder_during_antenatal_inpatient_care(seed):
    """Test that the correct treatment is delivered to women with differing severities of hypertensive disorder when
    admitted to inpatient ward"""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    params = sim.labour.current_parameters
    params['mean_hcw_competence_hc'] = 1
    params['mean_hcw_competence_hp'] = 1
    params['prob_hcw_avail_anticonvulsant'] = 1

    co.is_pregnant[one] = True
    ps.ps_gestational_age_in_weeks[one] = 22
    ps.ps_htn_disorders[one] = 'mild_pre_eclamp'

    apply(cow.antenatal_ward_hsi, one)

    # She has been started on treatment and no further HSIs have been scheduled
    assert cow.ac_gest_htn_on_treatment[mother_id]
    assert len(hsi_names(sim, one)) == 0

    # Severe gestational hypertension: treatment and her hypertension is set to mild
    ps.ps_htn_disorders[one] = 'severe_gest_htn'
    apply(cow.antenatal_ward_hsi, one)
    assert ps.ps_htn_disorders.labels(one)[0] == 'gest_htn'

    # Severe pre-eclampsia
    ps.ps_htn_disorders[one] = 'severe_pre_eclamp'
    ps.ps_gestational_age_in_weeks[one] = 32
    apply(cow.antenatal_ward_hsi, one)

    assert cow.ac_mag_sulph_treatment[mother_id]
    assert cow.ac_iv_anti_htn_treatment[mother_id]
    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] in ('induction_now', 'avd_now', 'caesarean_now')
    assert event_days(sim, one, 'labour_onset_event')


def test_initiation_of_treatment_for_gestational_diabetes_during_antenatal_inpatient_care(seed):
    """Test that the correct treatment is delivered to women with gestational diabetes when
    admitted to inpatient ward"""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    co.is_pregnant[one] = True
    ps.ps_gestational_age_in_weeks[one] = 22
    ps.ps_gest_diab[one] = 'uncontrolled'

    apply(cow.antenatal_ward_hsi, one)

    # She is now being treated with diet/exercise and her diabetes is assumed to be controlled
    assert ps.ps_gest_diab.labels(one)[0] == 'controlled'
    assert cow.ac_gest_diab_on_treatment.labels(one)[0] == 'diet_exercise'

    # Both the glycaemic control event and outpatient follow-up are scheduled
    assert event_days(sim, one, 'gestational_diabetes_glycaemic_control_event')
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes' in hsi_names(sim, one)

    clear_queues(sim)

    # Diet and exercise alone won't control this woman's diabetes
    params = ps.current_parameters
    params['prob_glycaemic_control_diet_exercise'] = 0.0
    ps.gestational_diabetes_glycaemic_control_event(one)
    assert ps.ps_gest_diab.labels(one)[0] == 'uncontrolled'

    # The outpatient HSI starts the next treatment, and her diabetes is assumed to be controlled
    apply(cow.gdm_hsi, one)
    assert ps.ps_gest_diab.labels(one)[0] == 'controlled'
    assert cow.ac_gest_diab_on_treatment.labels(one)[0] == 'orals'
    assert event_days(sim, one, 'gestational_diabetes_glycaemic_control_event')
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes' in hsi_names(sim, one)

    # Oral medication alone won't control this womans diabetes
    params['prob_glycaemic_control_orals'] = 0.0
    ps.gestational_diabetes_glycaemic_control_event(one)
    assert ps.ps_gest_diab.labels(one)[0] == 'uncontrolled'

    apply(cow.gdm_hsi, one)
    assert ps.ps_gest_diab.labels(one)[0] == 'controlled'
    assert cow.ac_gest_diab_on_treatment.labels(one)[0] == 'insulin'
    assert event_days(sim, one, 'gestational_diabetes_glycaemic_control_event')
    assert 'HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes' in hsi_names(sim, one)


def test_initiation_of_treatment_for_prom_with_or_without_chorioamnionitis_during_antenatal_inpatient_care(seed):
    """Test that the correct treatment is delivered to women with PROM +/- chorioamnionitis when admitted to inpatient
    ward"""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    params = sim.labour.current_parameters
    params['mean_hcw_competence_hc'] = 1
    params['mean_hcw_competence_hp'] = 1
    params['prob_hcw_avail_iv_abx'] = 1

    co.is_pregnant[one] = True
    ps.ps_gestational_age_in_weeks[one] = 22
    ps.ps_premature_rupture_of_membranes[one] = True
    ps.ps_chorioamnionitis[one] = False

    apply(cow.antenatal_ward_hsi, one)

    # Antibiotics have been given, and she will be induced when she is the correct gestational age
    assert cow.ac_received_abx_for_prom[mother_id]
    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'induction_future'
    days_until_safe_for_cs = int((37 * 7) - (22 * 7))
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti + days_until_safe_for_cs]

    clear_queues(sim)

    # She has an infection: treatment and immediate delivery
    ps.ps_gestational_age_in_weeks[one] = 29
    ps.ps_chorioamnionitis[one] = True
    apply(cow.antenatal_ward_hsi, one)

    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'induction_now'
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti]


def test_initiation_of_treatment_for_antepartum_haemorrhage_during_antenatal_inpatient_care(seed):
    """Test that the correct treatment is delivered to women with antenatal haemorrhage when admitted to inpatient
    ward"""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    co.is_pregnant[one] = True
    ps.ps_gestational_age_in_weeks[one] = 28
    ps.ps_antepartum_haemorrhage[one] = 'severe'
    ps.ps_placental_abruption[one] = True

    apply(cow.antenatal_ward_hsi, one)

    # Any woman with placental abruption is scheduled for immediate caesarean regardless of gestation
    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'caesarean_now'
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti]

    clear_queues(sim)
    ps.ps_placental_abruption[one] = False

    # Severe bleeding with placenta praevia: immediate caesarean
    ps.ps_placenta_praevia[one] = True
    apply(cow.antenatal_ward_hsi, one)
    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'caesarean_now'
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti]

    clear_queues(sim)

    # Mild/moderate bleeding: labour onset when her gestation is 37 weeks
    ps.ps_antepartum_haemorrhage[one] = 'mild_moderate'
    ps.ps_gestational_age_in_weeks[one] = 30
    apply(cow.antenatal_ward_hsi, one)

    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'caesarean_future'
    days_until_safe_for_cs = int((37 * 7) - (30 * 7))
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti + days_until_safe_for_cs]

    clear_queues(sim)

    # A later gestation: caesarean now
    ps.ps_gestational_age_in_weeks[one] = 38
    apply(cow.antenatal_ward_hsi, one)
    assert cow.ac_admitted_for_immediate_delivery.labels(one)[0] == 'caesarean_now'
    assert event_days(sim, one, 'labour_onset_event') == [sim.ti]


def test_scheduling_and_treatment_effect_of_post_abortion_care(seed):
    """Test women who present to the health system with complications of abortion are sent to the correct HSI, receive
    treatment and this reduces their risk of death from abortion complications """
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    co.is_pregnant[one] = False

    params = sim.labour.current_parameters
    params['mean_hcw_competence_hc'] = 1
    params['mean_hcw_competence_hp'] = 1
    params['prob_hcw_avail_retained_prod'] = 1

    # set complications
    comps = pregnancy_supervisor.ABORTION_COMPLICATIONS
    ps.ps_abortion_complications[one] = comps['haemorrhage'] | comps['sepsis'] | comps['injury']

    # The emergency first appointment, where women with abortion complications are sent on
    apply(HSI_GenericEmergencyFirstAppt(ps), one)
    assert 'HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement' in hsi_names(sim, one)

    # Post Abortion Care HSI
    apply(cow.pac_hsi, one)
    assert cow.ac_received_post_abortion_care[mother_id]

    # The risk of death is 1 but treatment is completely effective
    ps.ps_linear_models['spontaneous_abortion_death'] = \
        lambda m, uids, **kw: np.where(cow.ac_received_post_abortion_care[uids], 0.0, 1.0)
    ps.early_pregnancy_loss_death_event(one, cause='spontaneous_abortion')

    # She survived thanks to treatment; the mni will be deleted and treatment properties have been reset
    assert alive_now(sim, one)[0]
    assert ps.mni.delete_mni[mother_id]
    assert not cow.ac_received_post_abortion_care[mother_id]


def test_scheduling_and_treatment_effect_of_ectopic_pregnancy_case_management(seed):
    """Test women who present to the health system with complications of ectopic pregnancy are sent to the correct HSI,
    receive treatment and this reduces their risk of death from abortion complications """
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    co.is_pregnant[one] = True
    ps.ps_ectopic_pregnancy[one] = 'not_ruptured'
    ps.ps_gestational_age_in_weeks[one] = 8

    params = ps.current_parameters
    l_params = sim.labour.current_parameters
    params['prob_care_seeking_ectopic_pre_rupture'] = 1
    l_params['prob_hcw_avail_surg'] = 1
    l_params['mean_hcw_competence_hp'] = 1

    ps.ectopic_pregnancy_event(one)

    # She has sought care via the emergency first appointment, and is then scheduled treatment for ectopic pregnancy
    assert 'HSI_GenericEmergencyFirstAppt' in hsi_names(sim, one)
    apply(HSI_GenericEmergencyFirstAppt(ps), one)
    assert 'HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy' in hsi_names(sim, one)

    # The consumables are available
    sim.healthsystem.override_availability_of_consumables({k: 1.0 for k in cow.items['ectopic_pregnancy_core']})

    apply(cow.ectopic_hsi, one)

    # The rupture is blocked (and so the risk of death)
    assert not event_days(sim, one, 'ectopic_pregnancy_rupture_event')

    # Treatment for ruptured ectopic pregnancy, through the emergency appointment
    ps.ps_ectopic_pregnancy[one] = 'ruptured'
    apply(HSI_GenericEmergencyFirstAppt(ps), one)
    assert 'HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy' in hsi_names(sim, one)

    apply(cow.ectopic_hsi, one)
    assert cow.ac_ectopic_pregnancy_treated[mother_id]
    assert ps.mni.delete_mni[mother_id]

    # Treatment averts the risk of death
    ps.ps_linear_models['ectopic_pregnancy_death'] = \
        lambda m, uids, **kw: np.where(cow.ac_ectopic_pregnancy_treated[uids], 0.0, 1.0)
    ps.early_pregnancy_loss_death_event(one, cause='ectopic_pregnancy')
    assert ps.ps_ectopic_pregnancy.labels(one)[0] == 'none'
    assert alive_now(sim, one)[0]


def test_focused_anc_scheduling(seed):
    """Tests scheduling of Focused ANC HSI is occurring as expected."""
    sim = register_all_modules(seed)
    one = run_sim_for_0_days_get_mother_id(sim)
    mother_id = one[0]
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    def check_hsi_schedule_and_visit_number(vn):
        focused = [hsi for hsi, _ in queued_hsis(sim, one)
                   if isinstance(hsi, cow_hsis.HSI_CareOfWomenDuringPregnancy_FocusedANCVisit)]
        assert focused
        assert all(hsi.visit == vn for hsi in focused)

    co.is_pregnant[one] = True
    co.date_of_last_pregnancy[one] = sim.ti
    ps.ps_anc4[one] = True
    ps.ps_date_of_anc1[one] = sim.ti + 8 * 7
    ps.ps_gestational_age_in_weeks[one] = 10

    params = cow.current_parameters
    params['prob_seek_anc2'] = 1.0
    params['prob_seek_anc3'] = 1.0
    ps.current_parameters['anc_service_structure'] = 4

    apply(cow.focused_anc[1], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 1
    check_hsi_schedule_and_visit_number(2)

    for visit, ga in [(2, 22), (3, 30)]:
        clear_queues(sim)
        ps.ps_gestational_age_in_weeks[one] = ga
        apply(cow.focused_anc[visit], one)
        assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == visit
        check_hsi_schedule_and_visit_number(visit + 1)

    # At the fourth visit no further routine ANC is scheduled
    clear_queues(sim)
    ps.ps_gestational_age_in_weeks[one] = 36
    apply(cow.focused_anc[4], one)
    assert cow.ac_total_anc_visits_current_pregnancy[mother_id] == 4
    assert 'HSI_CareOfWomenDuringPregnancy_FocusedANCVisit' not in hsi_names(sim, one)
