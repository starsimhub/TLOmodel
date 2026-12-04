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
    pregnancy_supervisor,
    symptommanager,
)

start_date = Date(2010, 1, 1)


def register_core_modules(sim):
    sim.register(demography.Demography(),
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
                 healthseekingbehaviour.HealthSeekingBehaviour(),
                 hiv.DummyHivModule(),
                 )

    return sim


def get_sim(seed, n=100):
    """A simulation, initialised (as TLO's run for 0 days), with the maternal linear models scaled"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True, custom_levels={'*': logging.WARNING}))
    register_core_modules(sim)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=Date(2011, 1, 1))
    sim.pregnancysupervisor.scale_all_models()
    return sim


def women_repro(sim):
    d = sim.demography
    alive = sim.people.alive.uids
    return alive[sim.people.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]


def generate_postnatal_women(sim):
    """Make the women of reproductive age two weeks postnatal, with entries in the mni"""
    women = women_repro(sim)
    sim.labour.la_is_postpartum[women] = True
    sim.labour.la_date_most_recent_delivery[women] = sim.ti - 14
    sim.pregnancysupervisor.mni.reset(women)
    return women


def get_mother_id_from_dataframe(sim):
    """A woman who has just become pregnant, with an entry in the mni (but not pregnant, as TLO's test)"""
    mother_id = ss.uids([women_repro(sim)[0]])
    sim.contraception.date_of_last_pregnancy[mother_id] = sim.ti
    sim.pregnancysupervisor.mni.reset(mother_id)
    return mother_id


def give_birth(sim, mother_id):
    """A birth to a mother (who must be pregnant for the birth)"""
    sim.contraception.is_pregnant[mother_id] = True
    return ss.uids(sim.do_births(mother_id))


def hsi_topen(sim, individual_id, hsi_type):
    """The days on which HSIs of a type are queued to open for a person"""
    q = sim.healthsystem.queue
    q.flush()
    return [t for u, h, t in zip(q.uids, q.hsi, q.topen) if u == int(individual_id[0]) and isinstance(q.hsis[h][0], hsi_type)]


def clear_queues(sim):
    sim.maternal_events.heap.clear()
    q = sim.healthsystem.queue
    q.flush()
    q.drop(np.ones(len(q.uids), dtype=bool))


def test_run_and_check_dtypes(tmpdir, seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config={"filename": "log", "directory": tmpdir, 'suppress_stdout': True})
    register_core_modules(sim)
    sim.make_initial_population(n=1000)
    sim.simulate(end_date=Date(2015, 1, 1))

    # check that no errors have been logged during the simulation run
    output = parse_log_file(sim.log_filepath)
    assert 'error' not in output['tlo.methods.postnatal_supervisor']


def test_antenatal_disease_is_correctly_carried_over_to_postnatal_period_on_birth(seed):
    """Test that complications which may continue from the antenatal period to the postnatal period transition as
    expected"""
    sim = get_sim(seed)
    mother_id = get_mother_id_from_dataframe(sim)
    m = mother_id[0]

    # Set properties from the antenatal period that we would expect to be carried into the postnatal period
    sim.careofwomenduringpregnancy.ac_gest_htn_on_treatment[mother_id] = True
    sim.pregnancysupervisor.ps_anaemia_in_pregnancy[mother_id] = 'moderate'
    sim.pregnancysupervisor.ps_htn_disorders[mother_id] = 'mild_pre_eclamp'
    sim.pregnancysupervisor.mni.delivery_setting[mother_id] = 'health_centre'

    # The birth
    give_birth(sim, mother_id)

    # check the properties are carried across into new postnatal properties
    pn = sim.postnatalsupervisor
    assert sim.labour.la_gest_htn_on_treatment[m]
    assert pn.pn_anaemia_following_pregnancy.labels(mother_id)[0] == 'moderate'
    assert pn.pn_htn_disorders.labels(mother_id)[0] == 'mild_pre_eclamp'


def test_application_of_maternal_complications_and_care_seeking_postnatal_week_one_event(seed):
    """Test that risk of complications is correctly applied in the first week postnatal and that women seek care as
    expected"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    # set risk of maternal complications (occurring in week one) to one to insure risk applied as expected
    params = pn.cp
    params['prob_secondary_pph'] = 1.0
    params['prob_late_sepsis_endometritis'] = 1.0
    params['prob_late_sepsis_urinary_tract'] = 1.0
    params['prob_late_sepsis_skin_soft_tissue'] = 1.0
    params['baseline_prob_anaemia_per_week'] = 1.0
    params['prob_type_of_anaemia_pn'] = [1, 0, 0]
    params['weekly_prob_gest_htn_pn'] = 1.0
    params['prob_care_seeking_postnatal_emergency'] = 1.0

    mni = sim.pregnancysupervisor.mni
    mother_id = get_mother_id_from_dataframe(sim)
    m = mother_id[0]
    sim.labour.la_is_postpartum[mother_id] = True
    sim.labour.la_date_most_recent_delivery[mother_id] = sim.ti - 2
    sim.labour.women_in_labour.has[mother_id] = True

    # run the event
    pn.postnatal_week_one_maternal_event(mother_id)

    assert mni.passed_through_week_one[m]

    # check that complications have been correctly set (storing dalys where appropriate)
    assert pn.pn_sepsis_late_postpartum[m]
    assert mni.sepsis_onset[m] == sim.ti
    assert mni.endo_pp[m]

    assert pn.pn_postpartum_haem_secondary[m]
    assert mni.secondary_pph_onset[m] == sim.ti

    assert pn.pn_anaemia_following_pregnancy.labels(mother_id)[0] == 'mild'
    assert pn.pn_htn_disorders.labels(mother_id)[0] == 'gest_htn'

    # Check HSI has been correctly scheduled
    assert hsi_topen(sim, mother_id, labour.HSI_Labour_ReceivesPostnatalCheck)[0] == sim.ti


def test_application_of_neonatal_complications_and_care_seeking_postnatal_week_one_event(seed):
    """Test that risk of complications is correctly applied in the first week postnatal and that women seek care as
    expected"""
    sim = get_sim(seed)
    pn, nb = sim.postnatalsupervisor, sim.newbornoutcomes

    # set risk of newborn complications (occurring in week one) to one to insure risk applied as expected
    params = pn.cp
    params['prob_early_onset_neonatal_sepsis_week_1'] = 1.0
    params['prob_care_seeking_postnatal_emergency_neonate'] = 1.0

    mother_id = get_mother_id_from_dataframe(sim)

    # Set mother to be pregnant with twins to test twin logic of this event
    sim.pregnancysupervisor.ps_multiple_pregnancy[mother_id] = True
    sim.pregnancysupervisor.mni.delivery_setting[mother_id] = 'health_centre'

    # The birth
    child_id = give_birth(sim, mother_id)
    nb.nci.will_receive_pnc[child_id] = 'late'

    # ensure breastfeeding is none so that effect doesnt prevent sepsis onset
    nb.nb_early_init_breastfeeding[child_id] = False

    # run the event
    pn.postnatal_week_one_neonatal_event(child_id)

    assert nb.nci.passed_through_week_one[child_id[0]]
    assert pn.pn_sepsis_early_neonatal[child_id[0]]
    assert hsi_topen(sim, child_id, newborn_outcomes.HSI_NewbornOutcomes_ReceivesPostnatalCheck)[0] == sim.ti


def test_application_of_risk_of_death_to_mothers_postnatal_week_one_event(seed):
    """Test that risk of death is applied to women in the first week postnatal in the context of complications, as
    expected"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    # set risk of complications at 1 so woman is at risk of death
    params = pn.cp
    params['prob_secondary_pph'] = 1.0
    params['prob_late_sepsis_endometritis'] = 1.0
    params['prob_late_sepsis_urinary_tract'] = 1.0

    # Prevent care seeking and set risk of death due to comps as 1
    params['prob_care_seeking_postnatal_emergency'] = 0.0
    params['cfr_secondary_postpartum_haemorrhage'] = 1.0
    params['cfr_postpartum_sepsis'] = 1.0

    mother_id = get_mother_id_from_dataframe(sim)
    sim.labour.la_is_postpartum[mother_id] = True
    sim.labour.la_date_most_recent_delivery[mother_id] = sim.ti - 2
    sim.labour.women_in_labour.has[mother_id] = True

    # Run the event, as care seeking is blocked risk of death should be applied in the event and then carried out
    pn.postnatal_week_one_maternal_event(mother_id)

    assert not pn.alive(mother_id)[0]


def test_application_of_risk_of_death_to_neonates_postnatal_week_one_event(seed):
    """Test that risk of death is applied to neonates in the first week postnatal in the context of complications, as
    expected"""
    sim = get_sim(seed)
    pn, nb = sim.postnatalsupervisor, sim.newbornoutcomes

    # set risk of complications at 1 so woman is at risk of death
    params = pn.cp
    params['prob_early_onset_neonatal_sepsis_week_1'] = 1.0

    # Prevent care seeking and set risk of death due to comps as 1
    params['prob_care_seeking_postnatal_emergency_neonate'] = 0.0
    params['cfr_early_onset_neonatal_sepsis'] = 1.0

    mother_id = get_mother_id_from_dataframe(sim)
    sim.pregnancysupervisor.mni.delivery_setting[mother_id] = 'health_centre'
    child_id = give_birth(sim, mother_id)
    nb.nci.will_receive_pnc[child_id] = 'none'  # (A late check would be sought for a septic newborn)

    # Run the event, as care seeking is blocked risk of death should be applied in the event and then carried out
    pn.postnatal_week_one_neonatal_event(child_id)

    assert pn.pn_sepsis_early_neonatal[child_id[0]]
    assert not pn.alive(child_id)[0]


def test_application_of_risk_of_infection_and_sepsis_postnatal_supervisor_event(seed):
    """Test that risk of maternal infection is applied within the population level postnatal event as expected,
     including care seeking and application of risk of death"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    # set risk of infection and sepsis to 1, and of care seeking
    params = pn.cp
    params['prob_late_sepsis_endometritis'] = 1.0
    params['prob_late_sepsis_urinary_tract'] = 1.0
    params['prob_late_sepsis_skin_soft_tissue'] = 1.0
    params['prob_care_seeking_postnatal_emergency'] = 1.0

    mni = sim.pregnancysupervisor.mni
    postnatal_women = generate_postnatal_women(sim)

    pn.postnatal_supervisor_event()

    # Select a mother to check properties against
    mother_id = ss.uids([postnatal_women[0]])
    m = mother_id[0]

    # Check that she has developed sepsis, DALYS are stored
    assert pn.pn_sepsis_late_postpartum[m]
    assert mni.sepsis_onset[m] == sim.ti
    assert mni.endo_pp[m]
    assert pn.alive(mother_id)[0]

    # finally check she will now seek care
    assert hsi_topen(sim, mother_id, labour.HSI_Labour_ReceivesPostnatalCheck)[0] == sim.ti

    # clear queues, reset variables
    clear_queues(sim)
    pn.pn_sepsis_late_postpartum[mother_id] = False

    # set risk of care seeking to 0, risk of death to 1
    params['prob_care_seeking_postnatal_emergency'] = 0.0
    params['cfr_postpartum_sepsis'] = 1.0

    # call the event again
    pn.postnatal_supervisor_event()

    # check women die, rather than seek care
    assert not pn.alive(mother_id)[0]


def test_application_of_risk_of_spph_postnatal_supervisor_event(seed):
    """Test that risk of maternal haemorrhage is applied within the population level postnatal event as expected,
    including care seeking and application of risk of death"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    params = pn.cp
    params['prob_secondary_pph'] = 1.0
    params['prob_care_seeking_postnatal_emergency'] = 1.0

    postnatal_women = generate_postnatal_women(sim)
    mni = sim.pregnancysupervisor.mni

    pn.postnatal_supervisor_event()

    # check that properties are set correctly
    mother_id = ss.uids([postnatal_women[0]])
    m = mother_id[0]
    assert pn.pn_postpartum_haem_secondary[m]
    assert mni.secondary_pph_onset[m] == sim.ti
    assert pn.alive(mother_id)[0]

    # and care has been sought
    assert hsi_topen(sim, mother_id, labour.HSI_Labour_ReceivesPostnatalCheck)[0] == sim.ti

    # clear queues, reset variables
    clear_queues(sim)
    pn.pn_postpartum_haem_secondary[mother_id] = False

    # set risk of care seeking to 0, risk of death to 1
    params['prob_care_seeking_postnatal_emergency'] = 0.0
    params['cfr_secondary_postpartum_haemorrhage'] = 1.0

    pn.postnatal_supervisor_event()

    # check women die, rather than seek care
    assert not pn.alive(mother_id)[0]


def test_application_of_risk_of_anaemia_postnatal_supervisor_event(seed):
    """Test that risk of maternal anaemia is applied within the population level postnatal event as expected"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    params = pn.cp
    params['baseline_prob_anaemia_per_week'] = 1.0
    params['prob_type_of_anaemia_pn'] = [1, 0, 0]

    postnatal_women = generate_postnatal_women(sim)
    mni = sim.pregnancysupervisor.mni

    pn.postnatal_supervisor_event()

    # check the properties are set correctly
    mother_id = ss.uids([postnatal_women[0]])
    assert pn.pn_anaemia_following_pregnancy.labels(mother_id)[0] == 'mild'
    assert mni.mild_anaemia_pp_onset[mother_id[0]] == sim.ti


def test_application_of_risk_of_hypertensive_disorders_postnatal_supervisor_event(seed):
    """Test that risk of maternal hypertensive disorders is applied within the population level postnatal event as
     expected, including care seeking and application of risk of death"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    # Set parameters to force resolution and onset of disease
    params = pn.cp
    params['prob_htn_resolves'] = 1.0
    params['weekly_prob_pre_eclampsia_pn'] = 1.0

    mni = sim.pregnancysupervisor.mni
    postnatal_women = generate_postnatal_women(sim)

    # Select two women, one who should experience resolution of her disease during the event
    mother_id_resolve = ss.uids([postnatal_women[0]])
    pn.pn_htn_disorders[mother_id_resolve] = 'mild_pre_eclamp'
    mni.hypertension_onset[mother_id_resolve] = sim.ti - 35

    # one who should develop disease for the first time
    mother_id_onset = ss.uids([postnatal_women[1]])

    pn.postnatal_supervisor_event()

    # check this mother has developed disease as expected
    assert pn.pn_htn_disorders.labels(mother_id_onset)[0] == 'mild_pre_eclamp'

    # check this mother has resolved as expected
    assert pn.pn_htn_disorders.labels(mother_id_resolve)[0] == 'resolved'
    assert mni.hypertension_resolution[mother_id_resolve[0]] == sim.ti

    # now force woman with new disease to progress to severe disease (block resolution and force care seeking)
    params['probs_for_mpe_matrix_pn'] = [0, 0, 0, 0, 1]
    params['prob_care_seeking_postnatal_emergency'] = 1.0
    params['prob_htn_resolves'] = 0.0

    # run the event and check disease has progressed
    pn.postnatal_supervisor_event()
    assert pn.pn_htn_disorders.labels(mother_id_onset)[0] == 'eclampsia'

    # Check shes correctly sought care
    assert hsi_topen(sim, mother_id_onset, labour.HSI_Labour_ReceivesPostnatalCheck)[0] == sim.ti

    # now reset her disease to a more mild form, block care seeking and run the event again
    pn.pn_htn_disorders[mother_id_onset] = 'mild_pre_eclamp'
    params['prob_care_seeking_postnatal_emergency'] = 0.0
    params['cfr_eclampsia'] = 1.0

    pn.postnatal_supervisor_event()

    # check this time that she will die as she didnt seek care
    assert not pn.alive(mother_id_onset)[0]


def test_application_of_risk_of_late_onset_neonatal_sepsis(seed):
    """Test that risk of neonatal sepsis is applied within the population level postnatal event as
    expected, including care seeking and application of risk of death"""
    sim = get_sim(seed)
    pn = sim.postnatalsupervisor

    # Set parameters to force onset of disease
    params = pn.cp
    params['prob_late_onset_neonatal_sepsis'] = 1.0
    params['prob_care_seeking_postnatal_emergency_neonate'] = 1.0
    params['treatment_effect_early_init_bf'] = 1.0

    mother_id = get_mother_id_from_dataframe(sim)
    sim.pregnancysupervisor.mni.delivery_setting[mother_id] = 'health_centre'
    child_id = give_birth(sim, mother_id)
    clear_queues(sim)

    # set child and mother to be in week 2 postnatal (as TLO's test, with the date of birth after the start)
    sim.labour.la_date_most_recent_delivery[mother_id] = sim.ti - 10
    sim.demography.age_days[child_id] = 10
    sim.demography.date_of_birth[child_id] = sim.ti + 10

    pn.postnatal_supervisor_event()

    # check he's developed late sepsis
    assert pn.pn_sepsis_late_neonatal[child_id[0]]

    # and care has been sought
    assert hsi_topen(sim, child_id, newborn_outcomes.HSI_NewbornOutcomes_ReceivesPostnatalCheck)[0] == sim.ti

    # reset the property and set care seeking to 0, risk of death to 1
    pn.pn_sepsis_late_neonatal[child_id] = False
    params['prob_care_seeking_postnatal_emergency_neonate'] = 0.0
    params['cfr_late_neonatal_sepsis'] = 1.0

    # run event again but check the child has died
    pn.postnatal_supervisor_event()
    assert not pn.alive(child_id)[0]
