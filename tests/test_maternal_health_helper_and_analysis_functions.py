import numpy as np
import starsim as ss

from tlo import Date, Simulation, logging
from tlo.lm import props_of
from tlo.methods import pregnancy_helper_functions
from tlo.methods.fullmodel import fullmodel
from tlo.methods.healthsystem import HSI

start_date = Date(2010, 1, 1)


class HSI_Dummy(HSI):
    """A dummy HSI, to test that consumables truly are unavailable when using standard method"""
    TREATMENT_ID = 'Dummy'
    FOOTPRINTS = [{}]

    def apply(self, uids, info):
        pass


def get_dummy_hsi(sim, fl):
    hsi = HSI_Dummy(sim.modules['CareOfWomenDuringPregnancy'])
    hsi.level = fl
    return hsi


def make_sim(seed, cw=None, lab=None, preg=None):
    """The full model, with parameters changed ({name: value} for CareOfWomenDuringPregnancy, Labour and
    PregnancySupervisor), run for one day"""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True,
                                                                         custom_levels={'*': logging.WARNING}))
    sim.register(*fullmodel())
    sim.make_initial_population(n=100)
    for name, pars in [('CareOfWomenDuringPregnancy', cw), ('Labour', lab), ('PregnancySupervisor', preg)]:
        for k, v in (pars or {}).items():
            sim.modules[name].parameters[k] = v
    sim.initialise(end_date=Date(2011, 1, 1))
    sim.run_simulation_to(to_date=Date(2010, 1, 2))
    return sim


def get_mother(sim):
    """A woman of reproductive age, with an entry in the mni"""
    d, ppl = sim.demography, sim.people
    alive = ppl.alive.uids
    women = alive[ppl.female[alive] & (d.age_years[alive] > 14) & (d.age_years[alive] < 50)]
    one = ss.uids(women[:1])
    sim.pregnancysupervisor.mni.reset(one)
    return one


def set_cons(sim, item_codes, value):
    """Override the availability of some items, from today (TLO's override and refresh of the consumables)"""
    hs = sim.healthsystem
    hs.override_availability_of_consumables({k: value for k in item_codes})
    hs._cons_day = None
    return item_codes


def apply(hsi, one, level):
    hsi.level = level
    out = hsi.apply(one, np.zeros(len(one), dtype=np.int64))
    hsi.level = hsi.FACILITY_LEVEL
    return out


def test_interventions_are_delivered_as_expected_not_during_analysis(seed):
    tests = ['bp_monitoring', 'urine_protein_1_plus', 'poc_hb_test', 'fbc_hb_test', 'blood_test_glucose',
             'blood_test_syphilis']
    cw = {f'{k}_{t}': 1.0 for t in tests for k in ['sensitivity', 'specificity']}
    sim = make_sim(seed, cw=cw)
    one = get_mother(sim)
    int_function = pregnancy_helper_functions.check_int_deliverable
    hsi_event = get_dummy_hsi(sim, fl='0')
    ps, cow = sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    def override_dummy_cons(value):
        return set_cons(sim, sim.labour.items['delivery_core'], value)

    for intervention in ps.current_parameters['all_interventions']:
        assert not int_function(ps, hsi_event, one, name=intervention, q_param=[0.0], cons=override_dummy_cons(0.0))[0]
        assert not int_function(ps, hsi_event, one, name=intervention, q_param=[1.0], cons=override_dummy_cons(0.0))[0]
        assert not int_function(ps, hsi_event, one, name=intervention, q_param=[0.0], cons=override_dummy_cons(1.0))[0]
        assert int_function(ps, hsi_event, one, name=intervention, q_param=[1.0], cons=override_dummy_cons(1.0))[0]

    dx_tests = [('ps_htn_disorders', 'severe_pre_eclamp', 'bp_measurement', 'blood_pressure_measurement'),
                ('ps_htn_disorders', 'severe_pre_eclamp', 'urine_dipstick', 'urine_dipstick_protein'),
                ('ps_anaemia_in_pregnancy', 'moderate', 'hb_test', 'point_of_care_hb_test'),
                ('ps_anaemia_in_pregnancy', 'moderate', 'full_blood_count', 'full_blood_count_hb'),
                ('ps_gest_diab', 'uncontrolled', 'gdm_test', 'blood_test_glucose'),
                ('ps_syphilis', True, 'syphilis_test', 'blood_test_syphilis'),
                ('pn_anaemia_following_pregnancy', 'moderate', 'full_blood_count', 'full_blood_count_hb_pn')]

    for prop, value, name, dx_test in dx_tests:
        props_of(sim)[prop][one] = value
        assert int_function(cow, hsi_event, one, name=name, q_param=[1.0], cons=override_dummy_cons(1.0),
                            dx_test=dx_test)[0]
        assert not int_function(cow, hsi_event, one, name=name, q_param=[0.0], cons=override_dummy_cons(1.0),
                                dx_test=dx_test)[0]
        assert not int_function(cow, hsi_event, one, name=name, q_param=[1.0], cons=override_dummy_cons(0.0),
                                dx_test=dx_test)[0]


def test_interventions_are_delivered_as_expected_during_analysis(seed):
    sim = make_sim(seed, preg=dict(analysis_year=2010, interventions_analysis=True))
    ps = sim.pregnancysupervisor
    pparams = ps.current_parameters
    assert pparams['ps_analysis_in_progress']

    one = get_mother(sim)
    int_function = pregnancy_helper_functions.check_int_deliverable
    hsi_event = get_dummy_hsi(sim, fl='0')

    def override_dummy_cons(value):
        return set_cons(sim, sim.labour.items['delivery_core'], value)

    for intervention in ps.parameters['all_interventions']:
        pparams['interventions_under_analysis'] = [intervention]
        pparams['intervention_analysis_availability'] = 1.0

        assert int_function(ps, hsi_event, one, name=intervention, q_param=[0.0], cons=override_dummy_cons(0.0))[0]
        assert int_function(ps, hsi_event, one, name=intervention, q_param=[1.0], cons=override_dummy_cons(0.0))[0]
        assert int_function(ps, hsi_event, one, name=intervention, q_param=[0.0], cons=override_dummy_cons(1.0))[0]

        pparams['intervention_analysis_availability'] = 0.0
        assert not int_function(ps, hsi_event, one, name=intervention, q_param=[1.0], cons=override_dummy_cons(1.0))[0]


def test_analysis_analysis_events_run_as_expected_and_update_parameters(seed):
    """Test that the analysis events run when scheduled and that they update the correct parameters as expected
    when they run"""
    new_avail_prob = 0.5
    new_avail_odds = 1.5
    preg = dict(analysis_year=2010, alternative_anc_coverage=True, alternative_anc_quality=True,
                anc_availability_probability=new_avail_prob)
    lab = dict(analysis_year=2010, alternative_bemonc_availability=True, alternative_cemonc_availability=True,
               bemonc_availability=new_avail_prob, cemonc_availability=new_avail_prob, alternative_pnc_coverage=True,
               alternative_pnc_quality=True, pnc_availability_probability=new_avail_prob,
               pnc_availability_odds=new_avail_odds)
    sim = make_sim(seed, lab=lab, preg=preg)

    # the parameters determining care seeking before the change
    unchanged_odds_anc = sim.modules['PregnancySupervisor'].parameters['odds_early_init_anc4'][0]
    unchanged_odds_pnc = sim.modules['Labour'].parameters['odds_will_attend_pnc'][0]

    p_current_params = sim.modules['PregnancySupervisor'].current_parameters
    l_current_params = sim.modules['Labour'].current_parameters
    nbparams = sim.modules['NewbornOutcomes'].current_parameters

    assert p_current_params['ps_analysis_in_progress']
    assert l_current_params['la_analysis_in_progress']

    # Check antenatal parameters correctly updated
    assert p_current_params['prob_anc1_months_2_to_4'] == [1.0, 0, 0]
    assert p_current_params['prob_late_initiation_anc4'] == 0
    assert p_current_params['odds_early_init_anc4'] != unchanged_odds_anc

    # Now check corrent labour/newborn/postnatal parameters have been updated
    assert l_current_params['prob_intervention_delivered_anaemia_assessment_pnc'] == new_avail_prob
    assert l_current_params['odds_will_attend_pnc'] != unchanged_odds_pnc
    assert l_current_params['prob_timings_pnc'] == [1.0, 0.0]
    assert nbparams['prob_pnc_check_newborn'] == \
           l_current_params['pnc_availability_odds'] / (l_current_params['pnc_availability_odds'] + 1)
    assert nbparams['prob_timings_pnc_newborns'] == [1.0, 0.0]


def test_analysis_analysis_events_run_as_expected_when_using_sensitivity_max_parameters(seed):
    pnc_avail_prob = 1.0
    sim = make_sim(seed, preg=dict(analysis_year=2010, sens_analysis_max=True),
                   lab=dict(analysis_year=2010, sba_sens_analysis_max=True, pnc_sens_analysis_max=True,
                            pnc_availability_probability=pnc_avail_prob))

    p_current_params = sim.modules['PregnancySupervisor'].current_parameters
    c_current_params = sim.modules['CareOfWomenDuringPregnancy'].current_parameters
    l_current_params = sim.modules['Labour'].current_parameters
    pn_current_params = sim.modules['PostnatalSupervisor'].current_parameters
    nb_current_params = sim.modules['NewbornOutcomes'].current_parameters

    assert p_current_params['ps_analysis_in_progress']
    assert l_current_params['la_analysis_in_progress']

    # Check ANC max
    for parameter in ['prob_seek_anc5', 'prob_seek_anc6', 'prob_seek_anc7', 'prob_seek_anc8']:
        assert c_current_params[parameter] == 1.0
    assert p_current_params['prob_seek_care_pregnancy_complication'] == 1.0

    # Check labour max
    assert l_current_params['odds_deliver_at_home'] == 0.0

    # Check PNC max
    assert l_current_params['prob_timings_pnc'] == [pnc_avail_prob, (1 - pnc_avail_prob)]
    assert l_current_params['prob_careseeking_for_complication_pn'] == pnc_avail_prob
    assert pn_current_params['prob_care_seeking_postnatal_emergency'] == pnc_avail_prob
    assert nb_current_params['prob_pnc_check_newborn'] == pnc_avail_prob
    assert nb_current_params['prob_timings_pnc_newborns'] == [pnc_avail_prob, (1 - pnc_avail_prob)]
    assert nb_current_params['prob_care_seeking_for_complication'] == pnc_avail_prob
    assert pn_current_params['prob_care_seeking_postnatal_emergency_neonate'] == pnc_avail_prob


def test_analysis_analysis_events_run_as_expected_when_using_sensitivity_min_parameters(seed):
    pnc_avail_prob = 0.0
    sim = make_sim(seed, preg=dict(analysis_year=2010, sens_analysis_min=True),
                   lab=dict(analysis_year=2010, pnc_sens_analysis_min=True, pnc_availability_probability=pnc_avail_prob))

    p_current_params = sim.modules['PregnancySupervisor'].current_parameters
    l_current_params = sim.modules['Labour'].current_parameters
    pn_current_params = sim.modules['PostnatalSupervisor'].current_parameters
    nb_current_params = sim.modules['NewbornOutcomes'].current_parameters

    assert p_current_params['ps_analysis_in_progress']
    assert l_current_params['la_analysis_in_progress']
    assert p_current_params['prob_seek_care_pregnancy_complication'] == 0.0

    # Check PNC min
    assert l_current_params['prob_timings_pnc'] == [pnc_avail_prob, (1 - pnc_avail_prob)]
    assert l_current_params['prob_careseeking_for_complication_pn'] == pnc_avail_prob
    assert pn_current_params['prob_care_seeking_postnatal_emergency'] == pnc_avail_prob
    assert nb_current_params['prob_pnc_check_newborn'] == pnc_avail_prob
    assert nb_current_params['prob_timings_pnc_newborns'] == [pnc_avail_prob, (1 - pnc_avail_prob)]
    assert nb_current_params['prob_care_seeking_for_complication'] == pnc_avail_prob
    assert pn_current_params['prob_care_seeking_postnatal_emergency_neonate'] == pnc_avail_prob


def test_analysis_events_force_availability_of_consumables_when_scheduled_in_anc(seed):
    """Test that when analysis is being conducted during a simulation that consumable availability is determined
    via some pre-defined analysis parameter and not via the health system within the ANC HSIs"""
    sim = make_sim(seed, preg=dict(analysis_year=2010, alternative_anc_quality=True, anc_availability_probability=1.0),
                   cw=dict(sensitivity_blood_test_syphilis=[1.0, 1.0], specificity_blood_test_syphilis=[1.0, 1.0]))
    co, ps, cow = sim.contraception, sim.pregnancysupervisor, sim.careofwomenduringpregnancy

    # check the event ran
    assert ps.current_parameters['ps_analysis_in_progress']

    one = get_mother(sim)
    mother_id = one[0]

    # Set key pregnancy variables so ANC will run
    co.is_pregnant[one] = True
    co.date_of_last_pregnancy[one] = 0
    ps.ps_gestational_age_in_weeks[one] = 26
    ps.ps_date_of_anc1[one] = sim.ti + 2
    sim.lifestyle.li_bmi[one] = 1
    sim.labour.la_parity[one] = 0
    ps.ps_syphilis[one] = True

    for params in ['prob_adherent_ifa', 'prob_intervention_delivered_syph_test']:
        cow.current_parameters[params] = 1.0

    # Override the availability of the consumables within the health system- set to 0. If analysis was not running no
    # interventions requiring these consumable would run
    names = ['iron_folic_acid', 'balanced_energy_protein', 'calcium', 'syphilis_test', 'syphilis_treatment']
    for cons in names:
        set_cons(sim, cow.items[cons], 0.0)

    # check that none of the consumables are available
    hsi_event = get_dummy_hsi(sim, fl='0')
    for cons in names:
        assert not hsi_event.get_consumables(one, item_codes=cow.items[cons])[0]

    # Then run the ANC HSI: the analysis logic ensures that all interventions will be delivered
    apply(cow.anc[1], one, '1a')

    assert cow.ac_receiving_iron_folic_acid[mother_id]
    assert cow.ac_receiving_bep_supplements[mother_id]
    assert cow.ac_receiving_calcium_supplements[mother_id]
    assert not ps.ps_syphilis[mother_id]


def set_up_woman_in_labour_with_complications(sim):
    co, ps, la = sim.contraception, sim.pregnancysupervisor, sim.labour
    mni = ps.mni
    one = get_mother(sim)

    # Set key pregnancy variables so SBA will run
    co.is_pregnant[one] = True
    la.la_currently_in_labour[one] = True
    co.date_of_last_pregnancy[one] = sim.ti - 33 * 7
    ps.ps_gestational_age_in_weeks[one] = 35

    # Add some complications so that treatment should be delivered
    ps.ps_premature_rupture_of_membranes[one] = True
    ps.ps_htn_disorders[one] = 'severe_pre_eclamp'
    la.la_obstructed_labour[one] = True
    la.la_sepsis[one] = True

    mni.cpd[one] = False
    mni.new_onset_spe[one] = True
    mni.labour_state[one] = 'late_preterm_labour'
    la.current_parameters['prob_progression_severe_pre_eclamp'] = 0.0
    return one


def test_analysis_events_force_availability_of_consumables_for_sba_analysis(seed):
    """Test that when analysis is being conducted during a simulation that consumable availability is determined
    via some pre-defined analysis parameter and not via the health system within the SBA HSIs"""
    sim = make_sim(seed, lab=dict(analysis_year=2010, alternative_bemonc_availability=True,
                                  alternative_cemonc_availability=True, bemonc_availability=1.0,
                                  cemonc_availability=1.0))
    la = sim.labour
    params = la.current_parameters
    assert params['la_analysis_in_progress']

    mni = sim.pregnancysupervisor.mni
    one = set_up_woman_in_labour_with_complications(sim)
    mother_id = one[0]

    # Override the availability of the consumables within the health system. set to 0.
    names = ['abx_for_prom', 'antenatal_steroids', 'delivery_core', 'vacuum', 'magnesium_sulfate', 'iv_antihypertensives',
             'maternal_sepsis_core', 'resuscitation']
    for cons in names:
        set_cons(sim, la.items[cons], 0.0)

    hsi_event = get_dummy_hsi(sim, fl='2')
    for cons in names:
        assert not hsi_event.get_consumables(one, item_codes=la.items[cons])[0]

    # Ensure AVD can occur
    params['prob_successful_assisted_vaginal_delivery'] = 1.0

    apply(la.sba_hsi, one, '2')

    # Check that the interventions are delivered as expected
    assert mni.abx_for_prom_given[mother_id]
    assert mni.corticosteroids_given[mother_id]
    assert la.la_severe_pre_eclampsia_treatment[mother_id]
    assert la.la_maternal_hypertension_treatment[mother_id]
    assert mni.mode_of_delivery[mother_id] == 'instrumental'
    assert la.la_sepsis_treatment[mother_id]
    assert mni.clean_birth_practices[mother_id]
    assert mni.neo_will_receive_resus_if_needed[mother_id]

    # Now repeat to test the CEmONC event
    params['success_rate_uterine_repair'] = 1.0
    la.la_uterine_rupture[one] = True
    mni.referred_for_surgery[one] = True
    mni.referred_for_blood[one] = True
    mni.referred_for_cs[one] = True
    mni.cs_indication[one] = 'ur'

    for cons in ['caesarean_delivery_core', 'blood_transfusion']:
        set_cons(sim, la.items[cons], 0.0)
        assert not hsi_event.get_consumables(one, item_codes=la.items[cons])[0]

    apply(la.cemonc['intrapartum'], one, '2')

    assert mni.mode_of_delivery[mother_id] == 'caesarean_section'
    assert la.la_uterine_rupture_treatment[mother_id]
    assert mni.received_blood_transfusion[mother_id]


def test_analysis_events_force_availability_of_consumables_for_pnc_analysis(seed):
    """Test that when analysis is being conducted during a simulation that consumable availability is determined
    via some pre-defined analysis parameter and not via the health system within the PNC HSIs"""
    sim = make_sim(seed, lab=dict(analysis_year=2010, alternative_pnc_coverage=True, alternative_pnc_quality=True,
                                  pnc_availability_probability=1.0))
    la = sim.labour
    assert la.current_parameters['la_analysis_in_progress']
    mni = sim.pregnancysupervisor.mni

    one = get_mother(sim)
    mother_id = one[0]
    la.la_is_postpartum[one] = True
    la.la_date_most_recent_delivery[one] = sim.ti
    mni.will_receive_pnc[one] = 'early'

    # This blocks death being calculated, which resets treatment variables
    mni.referred_for_surgery[one] = True

    # set some complications
    la.la_sepsis_pp[one] = True

    set_cons(sim, la.items['maternal_sepsis_core'], 0.0)
    hsi_event = get_dummy_hsi(sim, fl='2')
    assert not hsi_event.get_consumables(one, item_codes=la.items['maternal_sepsis_core'])[0]

    apply(la.pnc_hsi, one, '2')

    assert la.la_sepsis_treatment[mother_id]


def test_analysis_events_force_availability_of_consumables_for_newborn_hsi(seed):
    """Test that when analysis is being conducted during a simulation that consumable availability is determined
    via some pre-defined analysis parameter and not via the health system within the newborn HSIs. (TLO's test set
    'analysis_date', which isn't a parameter, so the analysis didn't run there: here 'analysis_year' is set.)"""
    sim = make_sim(seed, lab=dict(analysis_year=2010, alternative_bemonc_availability=True, alternative_pnc_coverage=True,
                                  alternative_pnc_quality=True, pnc_availability_probability=1.0,
                                  bemonc_availability=1.0))
    co, ps, nb = sim.contraception, sim.pregnancysupervisor, sim.newbornoutcomes
    mni = ps.mni

    one = get_mother(sim)
    co.date_of_last_pregnancy[one] = sim.ti
    ps.ps_gestational_age_in_weeks[one] = 38
    co.is_pregnant[one] = True
    co.co_contraception[one] = 'not_using'

    # The mother has delivered in hospital
    mni.delivery_setting[one] = 'hospital'
    child = sim.do_births(one)
    child_id = child[0]

    # set comps
    nb.nb_encephalopathy[child] = 'severe_enceph'
    sim.postnatalsupervisor.pn_sepsis_early_neonatal[child] = True

    sepsis_care = nb.items['sepsis_supportive_care_core']
    set_cons(sim, sepsis_care, 0.0)
    hsi_event = get_dummy_hsi(sim, fl='2')
    assert not hsi_event.get_consumables(child, item_codes=sepsis_care)[0]

    apply(nb.pnc_hsi, child, '2')

    assert nb.nb_supp_care_neonatal_sepsis[child_id]


def test_analysis_events_circumnavigates_sf_and_competency_parameters(seed):
    """Test that the analysis event correctly overrides the parameters which controle whether the B/CEmONC signal
    functions can run"""
    sim = make_sim(seed, lab=dict(analysis_year=2010, alternative_bemonc_availability=True,
                                  alternative_cemonc_availability=True, bemonc_availability=1.0,
                                  cemonc_availability=1.0))
    la = sim.labour
    params = la.current_parameters
    assert params['la_analysis_in_progress']
    mni = sim.pregnancysupervisor.mni

    one = set_up_woman_in_labour_with_complications(sim)
    mother_id = one[0]

    # Override sf parameters which would block intervention delivery if analysis wasnt being conducted
    params['prob_hcw_avail_iv_abx'] = 0.0
    params['prob_hcw_avail_anticonvulsant'] = 0.0
    params['prob_hcw_avail_avd'] = 0.0
    params['mean_hcw_competence_hp'] = 0.0
    params['mean_hcw_competence_hc'] = 0.0

    # Ensure AVD can occur
    params['prob_successful_assisted_vaginal_delivery'] = 1.0

    apply(la.sba_hsi, one, '2')

    assert la.la_severe_pre_eclampsia_treatment[mother_id]
    assert mni.mode_of_delivery[mother_id] == 'instrumental'
    assert la.la_sepsis_treatment[mother_id]
