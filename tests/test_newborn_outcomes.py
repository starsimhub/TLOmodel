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


def register_modules(sim):
    """Register all modules that are required for newborn outcomes to run"""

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
    register_modules(sim)
    sim.make_initial_population(n=n)
    sim.initialise(end_date=Date(2011, 1, 1))
    sim.pregnancysupervisor.scale_all_models()
    return sim


def get_mother(sim, ga=38):
    """A woman of reproductive age, made pregnant, with an entry in the mni"""
    d = sim.demography
    alive = sim.people.alive.uids
    mother_id = ss.uids([alive[sim.people.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)][0]])
    sim.contraception.date_of_last_pregnancy[mother_id] = sim.ti
    sim.pregnancysupervisor.ps_gestational_age_in_weeks[mother_id] = ga
    sim.contraception.is_pregnant[mother_id] = True
    sim.pregnancysupervisor.mni.reset(mother_id)
    return mother_id


def find_and_return_hsi_events_list(sim, individual_id):
    """The HSI types in the queue for a person"""
    q = sim.healthsystem.queue
    q.flush()
    return [type(q.hsis[h][0]) for u, h in zip(q.uids, q.hsi) if u == int(individual_id)]


def run_hsi(hsi, uids, level=None):
    hsi.level = level or hsi.FACILITY_LEVEL
    out = hsi.apply(ss.uids(uids), np.zeros(len(uids), dtype=np.int64))
    hsi.level = hsi.FACILITY_LEVEL
    return out


def test_run_and_check_dtypes(tmpdir, seed):
    """Run the sim for five years and check no errors are logged"""
    sim = Simulation(start_date=start_date, seed=seed, log_config={"filename": "log", "directory": tmpdir, 'suppress_stdout': True})
    register_modules(sim)
    sim.make_initial_population(n=1000)
    sim.simulate(end_date=Date(2015, 1, 1))

    # check that no errors have been logged during the simulation run
    output = parse_log_file(sim.log_filepath)
    assert 'error' not in output['tlo.methods.newborn_outcomes']


def test_care_seeking_for_babies_delivered_at_home_who_develop_complications(seed):
    """Test that babies that are born at home and develop complications will have care sought for them as expected
    """
    sim = get_sim(seed)

    # set risk of comps to 1 and force care seeking
    params = sim.newbornoutcomes.cp
    params['prob_early_onset_neonatal_sepsis_day_0'] = 1.0
    params['prob_early_breastfeeding_hb'] = 0.0
    params['prob_care_seeking_for_complication'] = 1.0
    params['prob_timings_pnc_newborns'] = [1.0, 0.0]

    mother_id = get_mother(sim)
    mni = sim.pregnancysupervisor.mni

    # set delivery setting for the mother as home_birth
    mni.delivery_setting[mother_id] = 'home_birth'
    child_id = sim.do_births(mother_id)[0]

    # Check the baby has developed the complication and care will be sought
    assert sim.newbornoutcomes.nb_early_onset_neonatal_sepsis[child_id]
    assert newborn_outcomes.HSI_NewbornOutcomes_ReceivesPostnatalCheck in find_and_return_hsi_events_list(sim, child_id)


def test_twin_and_single_twin_still_birth_logic_for_twins(seed):
    """Test that for women who experience a single twin stillbirth only produce one newborn child as expected"""
    sim = get_sim(seed)
    mother_id = get_mother(sim)
    mni = sim.pregnancysupervisor.mni
    la = sim.labour

    # Show mother is pregnant with twins and has lost one twin during labour
    sim.pregnancysupervisor.ps_multiple_pregnancy[mother_id] = True
    mni.single_twin_still_birth[mother_id] = True
    mni.delivery_setting[mother_id] = 'health_centre'
    la.la_due_date_current_pregnancy[mother_id] = sim.ti - 5
    la.la_currently_in_labour[mother_id] = True
    la.women_in_labour.has[mother_id] = True

    # Run the birth event
    la.birth_and_postnatal_outcomes_event(mother_id)

    # Check that only one child was born, that child is of a twin pair, but has no matched sibling
    df = sim.population.props
    child = df.loc[(df.mother_id == mother_id[0]) & df.is_alive]
    assert len(child) == 1
    for person in child.index:
        assert df.at[person, 'nb_is_twin']
        assert df.at[person, 'nb_twin_sibling_id'] == -1

    # Check only one twin was born
    assert mni.twin_count[mother_id[0]] == 1


def test_care_seeking_for_twins_delivered_at_home_who_develop_complications(seed):
    """Test that for twin births, if both develop a complication and care is sought for one twin, care will be received
    by both"""
    sim = get_sim(seed)

    # set risk of complications to 1 so that both twins develop sepsis immediately following birth and set probability
    # of care seeking to 1
    params = sim.newbornoutcomes.cp
    params['prob_early_onset_neonatal_sepsis_day_0'] = 1.0
    params['prob_early_breastfeeding_hb'] = 0.0
    params['prob_pnc_check_newborn'] = 1.0

    mother_id = get_mother(sim)
    sim.pregnancysupervisor.ps_multiple_pregnancy[mother_id] = True
    mni = sim.pregnancysupervisor.mni
    mni.delivery_setting[mother_id] = 'home_birth'

    # The twins are born one after the other: care is sought early for the first, and so for the second (although by
    # its own chances it would not be). (In TLO's test this followed from the random numbers, and on_birth() ran twice.)
    params['prob_care_seeking_for_complication'] = 1.0
    params['prob_timings_pnc_newborns'] = [1.0, 0.0]
    child_id_one = sim.do_births(mother_id)[0]
    params['prob_care_seeking_for_complication'] = 0.0
    params['prob_timings_pnc_newborns'] = [0.0, 1.0]
    child_id_two = sim.do_births(mother_id)[0]

    # check both twins have developed complications as expected
    nb = sim.newbornoutcomes
    assert nb.nb_early_onset_neonatal_sepsis[child_id_one]
    assert nb.nb_early_onset_neonatal_sepsis[child_id_two]

    # and that care will be sought
    assert nb.nci.will_receive_pnc[child_id_one] == 'early'
    assert nb.nci.will_receive_pnc[child_id_two] == 'early'

    # Check the event is scheduled for both twins
    assert newborn_outcomes.HSI_NewbornOutcomes_ReceivesPostnatalCheck in find_and_return_hsi_events_list(sim, child_id_one)
    assert newborn_outcomes.HSI_NewbornOutcomes_ReceivesPostnatalCheck in find_and_return_hsi_events_list(sim, child_id_two)


def test_on_birth_applies_risk_of_complications_and_death_in_term_newborns_delivered_at_home_correctly(seed):
    """Test that for neonates born at home that develop complications, care seeking and risk of death is applied as
    expected"""
    sim = get_sim(seed)

    # set risk of comps to 1 and force care seeking
    params = sim.newbornoutcomes.cp
    params['prob_early_onset_neonatal_sepsis_day_0'] = 1.0
    params['treatment_effect_early_init_bf'] = 1.0
    params['prob_failure_to_transition'] = 1.0
    params['prob_encephalopathy'] = 1.0
    params['prob_enceph_severity'] = [0, 0, 1]
    params['prob_congenital_heart_anomaly'] = 1.0
    params['prob_limb_musc_skeletal_anomaly'] = 1.0
    params['prob_urogenital_anomaly'] = 1.0
    params['prob_digestive_anomaly'] = 1.0
    params['prob_other_anomaly'] = 1.0

    params['prob_pnc_check_newborn'] = 0

    params['cfr_preterm_birth'] = 1.0
    params['cfr_failed_to_transition'] = 1.0
    params['cfr_enceph'] = 1.0
    params['cfr_early_onset_sepsis'] = 1.0

    # Also set the risk of preterm comps to 1 and check these are not applied to this newborn as they are born term
    params['prob_retinopathy_preterm_early'] = 1.0
    params['prob_retinopathy_preterm_late'] = 1.0
    params['prob_respiratory_distress_preterm'] = 1.0

    mother_id = get_mother(sim)
    sim.pregnancysupervisor.mni.delivery_setting[mother_id] = 'home_birth'

    # run on_birth
    child_id = sim.do_births(mother_id)[0]

    # Check that the newborn has developed all the complications as expected
    nb = sim.newbornoutcomes
    assert nb.nb_early_onset_neonatal_sepsis[child_id]
    assert nb.nb_not_breathing_at_birth[child_id]
    assert nb.nb_encephalopathy.labels(ss.uids([child_id]))[0] == 'severe_enceph'
    for bit in [1, 2, 4, 8, 16]:  # heart, limb_musc_skeletal, urogenital, digestive, other (nb_congenital_anomaly bits)
        assert nb.nb_congenital_anomaly[child_id] & bit

    # Ensure no complications specific to preterm newborns have occurred to this term baby (despite risk being set to 1)
    assert not nb.nb_preterm_respiratory_distress[child_id]
    assert nb.nb_retinopathy_prem.labels(ss.uids([child_id]))[0] == 'none'


def test_on_birth_applies_risk_of_complications_and_death_in_preterm_newborns_delivered_at_home_correctly(seed):
    """Test that for preterm neonates (who are at risk of a different complication set) that born at home and develop
     complications, care seeking and risk of death is applied as expected"""
    sim = get_sim(seed)

    # set risk of comps to 1
    params = sim.newbornoutcomes.cp
    params['prob_retinopathy_preterm_early'] = 1.0
    params['prob_respiratory_distress_preterm'] = 1.0

    # (Gestational age 31 weeks, so that the risk of retinopathy for those born before 32 weeks applies: TLO's test
    # used 32 weeks, but its second call of on_birth() saw the gestational age already reset to 0)
    mother_id = get_mother(sim, ga=31)
    mni = sim.pregnancysupervisor.mni
    mni.delivery_setting[mother_id] = 'home_birth'
    mni.labour_state[mother_id] = 'early_preterm_labour'

    # The birth
    child_id = sim.do_births(mother_id)[0]

    # check complications are applied
    nb = sim.newbornoutcomes
    assert nb.nb_preterm_respiratory_distress[child_id]
    assert nb.nb_not_breathing_at_birth[child_id]

    # check retinopathy risk applied during disability function
    nb.cp['prob_retinopathy_severity_no_treatment'] = [0, 0, 0, 0, 1]
    nb.nci.has[child_id] = True  # (Even if the baby died, as TLO's function doesn't check)
    nb.set_disability_status(ss.uids([child_id]))
    assert nb.nb_retinopathy_prem.labels(ss.uids([child_id]))[0] == 'blindness'


def test_sba_hsi_deliveries_resuscitation_treatment_as_expected(seed):
    """ Test that resuscitation treatment is delivered as expected to newborns in respiratory distress who deliver in
    facilities """
    sim = get_sim(seed)

    # set risk of comps very high and force care seeking
    params = sim.newbornoutcomes.cp
    params['prob_encephalopathy'] = 1.0
    params['prob_enceph_severity'] = [0, 0, 1]
    params['treatment_effect_resuscitation'] = 0.0
    params['cfr_enceph'] = 1.0
    params['prob_pnc_check_newborn'] = 0.0

    la_params = sim.labour.cp
    la_params['prob_hcw_avail_neo_resus'] = 1.0
    la_params['mean_hcw_competence_hc'] = 1.0
    la_params['mean_hcw_competence_hp'] = 1.0

    mother_id = get_mother(sim)
    mni = sim.pregnancysupervisor.mni
    mni.delivery_setting[mother_id] = 'health_centre'

    run_hsi(sim.labour.sba_hsi, mother_id, level='2')
    assert mni.neo_will_receive_resus_if_needed[mother_id[0]]

    # do the birth
    child_id = sim.do_births(mother_id)[0]

    nb = sim.newbornoutcomes
    assert nb.nb_encephalopathy.labels(ss.uids([child_id]))[0] == 'severe_enceph'
    assert nb.nb_received_neonatal_resus[child_id]
    assert nb.alive(ss.uids([child_id]))[0]


def test_newborn_postnatal_check_hsi_delivers_treatment_as_expected(seed):
    """ Test that interventions delivered as part of PNC are delivered as expected to newborns with complications"""
    sim = get_sim(seed)
    nb = sim.newbornoutcomes

    # set probabilities that effect delivery of treatment to 1
    nb.cp['prob_kmc_available'] = 1.0
    la_params = sim.labour.cp
    la_params['prob_hcw_avail_iv_abx'] = 1.0
    la_params['mean_hcw_competence_hc'] = 1.0
    la_params['mean_hcw_competence_hp'] = 1.0

    mother_id = get_mother(sim, ga=32)
    mni = sim.pregnancysupervisor.mni
    mni.delivery_setting[mother_id] = 'health_centre'
    mni.clean_birth_practices[mother_id] = True

    # do the birth
    child_id = sim.do_births(mother_id)[0]

    nb.nb_early_onset_neonatal_sepsis[ss.uids([child_id])] = True
    nb.nb_low_birth_weight_status[ss.uids([child_id])] = 'low_birth_weight'
    nb.nci.delivery_setting[child_id] = 'hospital'

    # Run the newborn care HSI (at a hospital)
    run_hsi(nb.pnc_hsi, ss.uids([child_id]), level='1b')

    assert nb.nb_pnc_check[child_id] == 1
    assert nb.nb_supp_care_neonatal_sepsis[child_id]
    assert nb.nci.tetra_eye_d[child_id]
    assert nb.nci.vit_k[child_id]
    assert nb.nb_kangaroo_mother_care[child_id]
