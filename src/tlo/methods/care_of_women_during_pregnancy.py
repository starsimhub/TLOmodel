"""
CareOfWomenDuringPregnancy: the health system's care in pregnancy (as TLO's
`tlo.methods.care_of_women_during_pregnancy`): up to eight routine antenatal care (ANC) contacts with their
screening and interventions, the antenatal ward for complications (and admission for delivery), follow-up for
anaemia and gestational diabetes, induction of labour after term, and treatment after abortion and for ectopic
pregnancy.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.epi import HSI_TdVaccine as EpiTd
from tlo.methods.pregnancy_helper_functions import MaternalHSI, MaternalModule, check_int_deliverable, equipment, pick

__all__ = ['CareOfWomenDuringPregnancy']

logger = logging.getLogger('tlo.methods.care_of_women_during_pregnancy')
logger.setLevel(logging.INFO)

ADMISSION = ['none', 'induction_now', 'induction_future', 'caesarean_now', 'caesarean_future', 'avd_now']
ITEMS = dict( # Item names and quantities, by intervention (TLO's get_and_store_pregnancy_item_codes())
    blood_test_equipment={'Blood collecting tube, 5 ml': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Disposables gloves, powder free, 100 pieces per box': 1},
    iv_drug_equipment={'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                       'Disposables gloves, powder free, 100 pieces per box': 1},
    ectopic_pregnancy_core={'Halothane (fluothane)_250ml_CMST': 100},
    ectopic_pregnancy_optional={'Scalpel blade size 22 (individually wrapped)_100_CMST': 1, 'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000,
                                'Paracetamol, tablet, 500 mg': 8000, 'Pethidine, 50 mg/ml, 2 ml ampoule': 6, 'Suture pack': 1, 'Gauze, absorbent 90cm x 40m_each_CMST': 30,
                                'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                                'Disposables gloves, powder free, 100 pieces per box': 1},
    post_abortion_care_core={'Misoprostol, tablet, 200 mcg': 600},
    post_abortion_care_optional={'Complete blood count': 1, 'Blood collecting tube, 5 ml': 1, 'Paracetamol, tablet, 500 mg': 8000, 'Gauze, absorbent 90cm x 40m_each_CMST': 30,
                                 'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                                 'Disposables gloves, powder free, 100 pieces per box': 1},
    post_abortion_care_sepsis_core={'Benzathine benzylpenicillin, powder for injection, 2.4 million IU': 8, 'Gentamycin, injection, 40 mg/ml in 2 ml vial': 6},
    post_abortion_care_sepsis_optional={'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                                        'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Disposables gloves, powder free, 100 pieces per box': 1,
                                        'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040},
    post_abortion_care_shock={'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040},
    post_abortion_care_shock_optional={'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                                       'Disposables gloves, powder free, 100 pieces per box': 1},
    urine_dipstick={'Urine analysis': 1}, iron_folic_acid={'Ferrous Salt + Folic Acid, tablet, 200 + 0.25 mg': 1},
    balanced_energy_protein={'Dietary supplements (country-specific)': 1}, itn={'Insecticide-treated net': 1}, calcium={'Calcium, tablet, 600 mg': 1},
    hb_test={'Haemoglobin test (HB)': 1}, albendazole={'Albendazole 200mg_1000_CMST': 400}, hep_b_test={'Hepatitis B test kit-Dertemine_100 tests_CMST': 1},
    syphilis_test={'Test, Rapid plasma reagin (RPR)': 1}, syphilis_treatment={'Benzathine benzylpenicillin, powder for injection, 2.4 million IU': 1},
    gdm_test={'Blood glucose level test': 1}, full_blood_count={'Complete blood count': 1}, blood_transfusion={'Blood, one unit': 2},
    oral_antihypertensives={'Methyldopa 250mg_1000_CMST': 1}, iv_antihypertensives={'Hydralazine, powder for injection, 20 mg ampoule': 1},
    magnesium_sulfate={'Magnesium sulfate, injection, 500 mg/ml in 10-ml ampoule': 2},
    eclampsia_management_optional={'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                                   'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Disposables gloves, powder free, 100 pieces per box': 1,
                                   'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040, 'Complete blood count': 1, 'Blood collecting tube, 5 ml': 1,
                                   'Foley catheter': 1, 'Bag, urine, collecting, 2000 ml': 1},
    abx_for_prom={'Benzathine benzylpenicillin, powder for injection, 2.4 million IU': 8}, oral_diabetic_treatment={'Glibenclamide 5mg_1000_CMST': 1},
    insulin_treatment={'Insulin soluble 100 IU/ml, 10ml_each_CMST': 1})
DRIP = {'Drip stand', 'Infusion pump'}
ULTRASOUND = {'Ultrasound, combined 2/4 pole interferential with vacuum and dual frequency 1-3MHZ', 'Ultrasound quality control'}


class CareOfWomenDuringPregnancy(MaternalModule):
    """ Antenatal care, and the other care of women in pregnancy and after pregnancy loss """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'PregnancySupervisor'}
    ADDITIONAL_DEPENDENCIES = {'Contraception', 'Labour', 'Lifestyle'}

    def __init__(self, name='careofwomenduringpregnancy', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_AntenatalCare' / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.IntArr('ac_total_anc_visits_current_pregnancy', default=0),
            ss.FloatArr('ac_date_next_contact', label='Day of the next ANC contact'),
            ss.BoolArr('ac_to_be_admitted'),
            ss.BoolArr('ac_receiving_iron_folic_acid'),
            ss.BoolArr('ac_receiving_bep_supplements'),
            ss.BoolArr('ac_receiving_calcium_supplements'),
            ss.BoolArr('ac_gest_htn_on_treatment'),
            ss.CatArr('ac_gest_diab_on_treatment', ['none', 'diet_exercise', 'orals', 'insulin'], default='none'),
            ss.BoolArr('ac_ectopic_pregnancy_treated'),
            ss.BoolArr('ac_received_post_abortion_care'),
            ss.BoolArr('ac_received_abx_for_prom'),
            ss.BoolArr('ac_mag_sulph_treatment'),
            ss.BoolArr('ac_iv_anti_htn_treatment'),
            ss.CatArr('ac_admitted_for_immediate_delivery', ADMISSION, default='none'),
        )
        self.rng = ss.random(name='care_of_women')
        self.anc_counter = {k: 0 for k in range(1, 9)}
        self.anc = {k: ANC_HSIS[k](self) for k in range(1, 9)}
        self.focused_anc = {k: HSI_CareOfWomenDuringPregnancy_FocusedANCVisit(self, k) for k in range(1, 9)}
        self.induction_hsi = HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour(self)
        self.antenatal_ward_hsi = HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(self)
        self.anaemia_hsi = HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia(self)
        self.gdm_hsi = HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes(self)
        self.pac_hsi = HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement(self)
        self.ectopic_hsi = HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy(self)
        return

    def init_post(self):
        super().init_post()
        self.update_current_parameter_dictionary(list_position=0)
        p = self.cp
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        self.items = {k: {code(name): n for name, n in v.items()} for k, v in ITEMS.items()}
        # TLO bug (kept to match TLO): post-abortion care adds the items for each complication to the dicts it shares
        # with every later woman, so once one woman has had sepsis (say), every woman is given sepsis care; fix: copies
        self.pac_cons, self.pac_opt_cons = self.items['post_abortion_care_core'], self.items['post_abortion_care_optional']
        hs.dx_manager.register_dx_test(
            blood_pressure_measurement=DxTest(property='ps_htn_disorders', target_categories=['gest_htn', 'mild_pre_eclamp', 'severe_gest_htn', 'severe_pre_eclamp', 'eclampsia'],
                                              sensitivity=p['sensitivity_bp_monitoring'], specificity=p['specificity_bp_monitoring']),
            urine_dipstick_protein=DxTest(property='ps_htn_disorders', target_categories=['mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia'],
                                          sensitivity=p['sensitivity_urine_protein_1_plus'], specificity=p['specificity_urine_protein_1_plus']),
            point_of_care_hb_test=DxTest(property='ps_anaemia_in_pregnancy', target_categories=['mild', 'moderate', 'severe'],
                                         sensitivity=p['sensitivity_poc_hb_test'], specificity=p['specificity_poc_hb_test']),
            full_blood_count_hb=DxTest(property='ps_anaemia_in_pregnancy', target_categories=['mild', 'moderate', 'severe'],
                                       sensitivity=p['sensitivity_fbc_hb_test'], specificity=p['specificity_fbc_hb_test']),
            blood_test_glucose=DxTest(property='ps_gest_diab', target_categories=['uncontrolled'],
                                      sensitivity=p['sensitivity_blood_test_glucose'], specificity=p['specificity_blood_test_glucose']),
            blood_test_syphilis=DxTest(property='ps_syphilis', sensitivity=p['sensitivity_blood_test_syphilis'], specificity=p['specificity_blood_test_syphilis']))
        epi = self.other('epi')
        self.td_hsi = HSI_TdVaccine(epi) if epi is not None else None
        self.regular(self.logging_event, months=12, start=pd.DateOffset(days=364))
        return

    def care_of_women_in_pregnancy_property_reset(self, uids):
        self.ac_total_anc_visits_current_pregnancy[uids] = 0
        self.ac_date_next_contact[uids] = np.nan
        for name in ['ac_to_be_admitted', 'ac_receiving_iron_folic_acid', 'ac_receiving_bep_supplements', 'ac_receiving_calcium_supplements',
                     'ac_gest_htn_on_treatment', 'ac_ectopic_pregnancy_treated', 'ac_received_post_abortion_care', 'ac_received_abx_for_prom',
                     'ac_mag_sulph_treatment', 'ac_iv_anti_htn_treatment']:
            self[name][uids] = False
        self.ac_gest_diab_on_treatment[uids] = 'none'
        self.ac_admitted_for_immediate_delivery[uids] = 'none'

    def further_on_birth_care_of_women_in_pregnancy(self, mothers):
        """ At a birth (or intrapartum stillbirth): the count of ANC visits, and the gestational age at the first """
        mothers = mothers[self.alive(mothers)]
        n = self.ac_total_anc_visits_current_pregnancy[mothers]
        for k in n:
            self.counter['anc8+' if k > self.pars.max_anc_visits else f'anc{k}'] += 1
        if logger.isEnabledFor(logging.INFO):
            for u, ga in zip(mothers, self.mni.ga_anc_one[mothers]):
                logger.info(key='ga_at_anc1', data={'person_id': u, 'ga_anc_one': float(ga)}, description='A dictionary containing the number of ANC visits each woman has on birth')

    def logging_event(self):
        logger.info(key='anc_visits_which_ran', data=self.anc_counter)
        self.anc_counter = {k: 0 for k in range(1, 9)}

    def log_intervention(self, uids, name):
        if logger.isEnabledFor(logging.INFO):
            for u in uids:
                logger.info(key='anc_interventions', data={'mother': u, 'intervention': name})

    # --- Helpers of the ANC schedule

    def ga(self, uids):
        return self.props['ps_gestational_age_in_weeks'][uids]

    def get_approx_days_of_pregnancy(self, uids):
        """ Days left until 40 weeks (7 if fewer than 2) """
        days = (40 - self.ga(uids)) * 7
        return np.round(np.where(days <= 1, 7, days)).astype(int)

    def determine_gestational_age_for_next_contact(self, uids):
        """ The gestational age (weeks) of the next contact in the schedule: 20, 26, 30, 34, 36, 38, 40, then 42 for those late, else 50 """
        p = self.cp
        cuts = [p[f'anc_gestational_age_weeks_anc{k}'] for k in range(2, 9)] + [p['anc_gestational_age_weeks_late_anc']]
        ga = self.ga(uids)
        return np.array(cuts + [p['gestational_age_weeks_upper_bound']])[np.searchsorted(cuts, ga, side='right')]

    def antenatal_care_scheduler(self, uids, visit, next_ga):
        """ The next ANC contact, if the woman will attend it: always up to the fourth for those predicted to attend four, otherwise by chance """
        p = self.cp
        ga = self.ga(uids)
        ok = (ga < p['anc_gestational_age_weeks_late_anc']) & (ga <= next_ga)
        uids, next_ga, ga = uids[ok], next_ga[ok], ga[ok]
        anc4 = self.props['ps_anc4'][uids]
        th = p['anc_consistency_threshold']
        if visit <= th:
            go = anc4.copy()
            if visit < th:
                go[~anc4] = self.chance(uids[~anc4], p[f'prob_seek_anc{visit}'])
        else:
            go = self.chance(uids, p[f'prob_seek_anc{visit}'])
        uids = uids[go]
        date = self.day + 7 * (next_ga[go] - ga[go]).astype(int)
        self.sim.healthsystem.schedule(self.anc_contacts[visit], uids, topen=date, tclose=date + 7, priority=0)
        self.ac_date_next_contact[uids] = date

    @property
    def anc_contacts(self):
        """ The HSI of each contact, by number, in the schedule of 8 contacts, or of 4 (focused ANC, as in Malawi before 2016) """
        return self.anc if self.ps.cp['anc_service_structure'] == 8 else self.focused_anc

    def schedule_admission(self, uids):
        uids = uids[self.ac_to_be_admitted[uids]]
        self.log_intervention(uids, 'admission')
        self.sim.healthsystem.schedule(self.antenatal_ward_hsi, uids, topen=self.day, tclose=self.day + 1, priority=0)
        self.ac_to_be_admitted[uids] = False

    def deliver(self, hsi, uids, **kw):
        return check_int_deliverable(self, hsi, uids, **kw)

    def deliver_doses(self, hsi, uids, item, doses, **kw):
        """ An intervention whose quantity of one item differs by person (by days of pregnancy left) """
        out = np.zeros(len(uids), dtype=bool)
        for d in np.unique(doses):
            rows = doses == d
            out[rows] = self.deliver(hsi, uids[rows], cons={k: v * d for k, v in self.items[item].items()}, **kw)
        return out

    def first_given(self, uids, int_1, int_2):
        """ TLO's `check_intervention_should_run_and_update_mni()`, with its shared list (see PregnancySupervisor.anc_ints) """
        ints = self.ps.anc_ints
        out = np.zeros(len(uids), dtype=bool)
        for i in range(len(uids)):
            if int_2 in ints:
                break
            ints.add(int_1 if int_1 not in ints else int_2)
            out[i] = True
        return out

    # --- Interventions at ANC

    def screening_interventions_delivered_at_every_contact(self, hsi, uids):
        p, P = self.cp, self.props
        htn_arr = P['ps_htn_disorders']
        protein = self.deliver(hsi, uids, name='urine_dipstick', q_param=[p['prob_intervention_delivered_urine_ds']], equipment={'Urine dip Stick'},
                               cons=self.items['urine_dipstick'], dx_test='urine_dipstick_protein')
        htn = self.deliver(hsi, uids, name='bp_measurement', q_param=[p['prob_intervention_delivered_bp']], equipment={'Sphygmomanometer'}, dx_test='blood_pressure_measurement')
        on_tx = self.ac_gest_htn_on_treatment[uids]
        new = htn & ~on_tx & (htn_arr[uids] != htn_arr.code('none')) & np.isnan(self.mni.hypertension_onset[uids])
        self.mni.store(uids[new], 'hypertension_onset', self.day)
        severe = np.isin(htn_arr[uids], htn_arr.code(['severe_pre_eclamp', 'eclampsia']))
        self.ac_to_be_admitted[uids[(htn | protein) & (severe | ~on_tx)]] = True
        dep = self.other('depression')
        if dep is not None:
            self.log_intervention(uids, 'depression_screen')
            dep.do_on_presentation_to_care(uids, hsi)

    def iron_and_folic_acid_supplementation(self, hsi, uids):
        p = self.cp
        uids = uids[~self.ac_receiving_iron_folic_acid[uids]]
        given = uids[self.deliver_doses(hsi, uids, 'iron_folic_acid', self.get_approx_days_of_pregnancy(uids) * 2, name='iron_folic_acid')]
        self.log_intervention(given, 'iron_folic_acid')
        adherent = given[self.chance(given, p['prob_adherent_ifa'])]
        self.ac_receiving_iron_folic_acid[adherent] = True
        resolved = adherent[self.chance(adherent, p['effect_of_ifa_for_resolving_anaemia'])]
        anaemia = self.props['ps_anaemia_in_pregnancy']
        for code, level in enumerate(anaemia.categories):
            self.mni.store(resolved[anaemia[resolved] == code], f'{level}_anaemia_resolution', self.day)
        anaemia[resolved] = 'none'

    def balance_energy_and_protein_supplementation(self, hsi, uids):
        uids = uids[~self.ac_receiving_bep_supplements[uids]]
        given = self.deliver_doses(hsi, uids, 'balanced_energy_protein', self.get_approx_days_of_pregnancy(uids), name='protein_supplement')
        these = uids[given & (self.props['li_bmi'][uids] == 1)]
        self.ac_receiving_bep_supplements[these] = True
        self.log_intervention(these, 'b_e_p')

    def insecticide_treated_bed_net(self, hsi, uids):
        hsi.get_consumables(uids, self.items['itn'])

    def tb_screening(self, hsi, uids):
        tb = self.other('tb')
        if tb is not None:
            tb.screening_hsi.schedule(uids, topen=self.day, tclose=self.day + 1, priority=0)

    def tetanus_vaccination(self, hsi, uids):
        if self.td_hsi is not None:
            self.sim.healthsystem.schedule(self.td_hsi, uids, topen=self.day, priority=0)

    def calcium_supplementation(self, hsi, uids):
        parity = self.props['la_parity'][uids]
        uids = uids[~self.ac_receiving_calcium_supplements[uids] & ((parity == 0) | (parity > 4))]
        these = uids[self.deliver_doses(hsi, uids, 'calcium', self.get_approx_days_of_pregnancy(uids) * 3, name='calcium_supplement')]
        self.ac_receiving_calcium_supplements[these] = True
        self.log_intervention(these, 'calcium')

    def point_of_care_hb_testing(self, hsi, uids):
        uids = uids[self.first_given(uids, 'hb_1', 'hb_2')]
        self.log_intervention(uids, 'hb_screen')
        found = self.deliver(hsi, uids, name='hb_test', cons=self.items['hb_test'], opt_cons=self.items['blood_test_equipment'], dx_test='point_of_care_hb_test')
        self.ac_to_be_admitted[uids[found]] = True

    def albendazole_administration(self, hsi, uids):
        if 'albend' in self.ps.anc_ints or not len(uids):
            return
        self.ps.anc_ints.add('albend') # Only the first woman (see first_given())
        uids = uids[:1]
        self.log_intervention(uids[hsi.get_consumables(uids, self.items['albendazole'])], 'albendazole')

    def hep_b_testing(self, hsi, uids):
        uids = uids[self.first_given(uids, 'hep_b_1', 'hep_b_2')]
        self.log_intervention(uids[hsi.get_consumables(uids, self.items['hep_b_test'], self.items['blood_test_equipment'])], 'hep_b')

    def syphilis_screening_and_treatment(self, hsi, uids):
        uids = uids[self.first_given(uids, 'syph_1', 'syph_2')]
        found = uids[self.deliver(hsi, uids, name='syphilis_test', q_param=[self.cp['prob_intervention_delivered_syph_test']], cons=self.items['syphilis_test'],
                                  opt_cons=self.items['blood_test_equipment'], dx_test='blood_test_syphilis')]
        treated = found[self.deliver(hsi, found, name='syphilis_treatment', cons=self.items['syphilis_treatment'], opt_cons=self.items['blood_test_equipment'])]
        self.props['ps_syphilis'][treated] = False
        self.log_intervention(treated, 'syphilis_treat')

    def hiv_testing(self, hsi, uids):
        hiv = self.other('hiv')
        for u in uids: # Until one is tested (see first_given())
            if 'hiv' in self.ps.anc_ints or hiv is None:
                return
            if hiv.decide_whether_hiv_test_for_mother(ss.uids([u]), referred_from='care_of_women_during_pregnancy')[0]:
                self.ps.anc_ints.add('hiv')
            self.log_intervention([u], 'hiv_screen')

    def iptp_administration(self, hsi, uids):
        malaria = self.other('malaria')
        if malaria is not None:
            self.sim.healthsystem.schedule(malaria.iptp_hsi, uids, topen=self.day, priority=0)

    def gdm_screening(self, hsi, uids):
        p, P = self.cp, self.props
        risk = (P['li_bmi'][uids] >= p['bmi_min_gdm']) | P['ps_prev_gest_diab'][uids] | P['ps_prev_stillbirth'][uids]
        uids = uids[risk]
        found = uids[self.deliver(hsi, uids, name='gdm_test', q_param=[p['prob_intervention_delivered_gdm_test']], cons=self.items['gdm_test'],
                                  opt_cons=self.items['blood_test_equipment'], dx_test='blood_test_glucose', equipment={'Glucometer'})]
        found = found[self.ac_gest_diab_on_treatment[found] == self.ac_gest_diab_on_treatment.code('none')]
        self.mni.store(found, 'gest_diab_onset', self.day)
        self.ac_to_be_admitted[found] = True

    def interventions_delivered_each_visit_from_anc2(self, hsi, uids):
        self.screening_interventions_delivered_at_every_contact(hsi, uids)
        self.iron_and_folic_acid_supplementation(hsi, uids)
        self.balance_energy_and_protein_supplementation(hsi, uids)
        self.calcium_supplementation(hsi, uids)

    # --- Inpatient care

    def full_blood_count_testing(self, hsi, uids):
        """ The anaemia a full blood count finds (codes of ps_anaemia_in_pregnancy; 0 for none) """
        done = self.deliver(hsi, uids, name='full_blood_count', opt_cons=self.items['blood_test_equipment'], equipment={'Analyser, Haematology'}, dx_test='full_blood_count_hb')
        return np.where(done, self.props['ps_anaemia_in_pregnancy'][uids], 0)

    def antenatal_blood_transfusion(self, hsi, uids):
        lp = self.sim.labour.cp
        given = uids[self.deliver(hsi, uids, name='blood_transfusion', q_param=[lp['prob_hcw_avail_blood_tran'], lp['mean_hcw_competence_hp']], cons=self.items['blood_transfusion'],
                                  opt_cons=self.items['blood_test_equipment'], equipment=equipment(self.sim.healthsystem, pkgs=['Blood Transfusion']))]
        fixed = given[self.chance(given, self.cp['treatment_effect_blood_transfusion_anaemia'])]
        self.mni.store(fixed, 'severe_anaemia_resolution', self.day)
        self.props['ps_anaemia_in_pregnancy'][fixed] = 'none'

    def initiate_maintenance_anti_hypertensive_treatment(self, hsi, uids):
        given = self.deliver_doses(hsi, uids, 'oral_antihypertensives', self.get_approx_days_of_pregnancy(uids) * 4, name='oral_antihypertensives')
        self.ac_gest_htn_on_treatment[uids[given]] = True

    def initiate_treatment_for_severe_hypertension(self, hsi, uids):
        given = uids[self.deliver(hsi, uids, name='iv_antihypertensives', cons=self.items['iv_antihypertensives'], opt_cons=self.items['iv_drug_equipment'], equipment=DRIP)]
        htn = self.props['ps_htn_disorders']
        htn[given[htn[given] == htn.code('severe_gest_htn')]] = 'gest_htn'
        self.ac_iv_anti_htn_treatment[given[np.isin(htn[given], htn.code(['severe_pre_eclamp', 'eclampsia']))]] = True

    def treatment_for_severe_pre_eclampsia_or_eclampsia(self, hsi, uids):
        lp = self.sim.labour.cp
        given = self.deliver(hsi, uids, name='mgso4', q_param=[lp['prob_hcw_avail_anticonvulsant'], lp['mean_hcw_competence_hp']], cons=self.items['magnesium_sulfate'],
                             opt_cons=self.items['eclampsia_management_optional'], equipment=DRIP)
        self.ac_mag_sulph_treatment[uids[given]] = True

    def antibiotics_for_prom(self, hsi, uids):
        lp = self.sim.labour.cp
        given = self.deliver(hsi, uids, name='abx_for_prom', q_param=[lp['prob_hcw_avail_iv_abx'], lp['mean_hcw_competence_hp']], cons=self.items['abx_for_prom'],
                             opt_cons=self.items['iv_drug_equipment'], equipment=DRIP)
        self.ac_received_abx_for_prom[uids[given]] = True

    def ectopic_pregnancy_treatment_doesnt_run(self, uids):
        """ Untreated ectopic pregnancies that haven't ruptured will rupture """
        e = self.props['ps_ectopic_pregnancy']
        uids = uids[e[uids] == e.code('not_ruptured')]
        self.schedule(self.day + self.cp['days_to_rupture_ectopic_untreated'], self.ps.ectopic_pregnancy_rupture_event, uids)

    def calculate_beddays(self, uids):
        """ Days on the antenatal ward: until 28 weeks for abruption, severe bleeding with praevia, or infection; until 37 for milder bleeding or PROM """
        P = self.props
        ga = self.ga(uids)
        aph = P['ps_antepartum_haemorrhage'][uids]
        praevia, chorio = P['ps_placenta_praevia'][uids], P['ps_chorioamnionitis'][uids]
        a28 = (P['ps_placental_abruption'][uids] | (praevia & (aph == 2)) | chorio) & (ga < 28)
        a37 = ((praevia & (aph == 1)) | (P['ps_premature_rupture_of_membranes'][uids] & ~chorio)) & (ga < 37)
        return np.select([a28, a37], [(28 * 7 - ga * 7).astype(int), (37 * 7 - ga * 7).astype(int)], int(self.cp['beddays_default']))


class HSI_CareOfWomenDuringPregnancy_AntenatalCareContact(MaternalHSI):
    """ A routine ANC contact (the first, or one of the seven after), with its interventions, and the next contact scheduled """
    TREATMENT_ID = 'AntenatalCare_Outpatient'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'ANCSubsequent': 1}]
    visit = 0
    items, pkgs = (), ('ANC',) # The equipment used at the contact
    from_week = None # The first of the interventions by gestational age at this contact (see BY_GA)

    def run(self, uids, info):
        m = self.module
        p = m.cp
        nxt = m.determine_gestational_age_for_next_contact(uids)
        ok = self.can_run(uids, nxt)
        out = np.where(ok, -2, -1)
        uids, nxt = uids[ok], nxt[ok]
        m.anc_counter[self.visit] += len(uids)
        m.ac_total_anc_visits_current_pregnancy[uids] += 1
        self.add_equipment(uids, equipment(self.hs, *self.items, pkgs=self.pkgs))
        ga = m.ga(uids)
        self.interventions(uids, ga)
        if self.visit < 8:
            if self.visit == 7:
                m.iptp_administration(self, uids[ga < p['anc_gestational_age_weeks_anc8']])
            m.antenatal_care_scheduler(uids[ga < p['anc_gestational_age_weeks_anc8']], self.visit + 1, nxt[ga < p['anc_gestational_age_weeks_anc8']])
        if self.from_week is not None: # TLO's if/elif chain of interventions by gestational age
            done = np.zeros(len(uids), dtype=bool)
            for week, ints in BY_GA[BY_GA_WEEKS.index(self.from_week):]:
                rows = ~done & (ga < p[f'anc_gestational_age_weeks_{week}'])
                done |= rows
                for name in ints:
                    getattr(m, name)(self, uids[rows])
        m.schedule_admission(uids[m.ac_to_be_admitted[uids]])
        return out

    def interventions(self, uids, ga):
        self.module.interventions_delivered_each_visit_from_anc2(self, uids)

    def can_run(self, uids, nxt):
        """ TLO's `check_subsequent_anc_can_run()`: alive, pregnant (not in labour), at the right gestation and in order; an in-patient comes to the next contact instead """
        m = self.module
        P = m.props
        diff = m.day - m.ac_date_next_contact[uids]
        ok = m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~P['la_is_postpartum'][uids] \
            & (m.ga(uids) >= m.cp[f'anc_gestational_age_weeks_anc{self.visit}']) & ~(diff > 7) \
            & (m.ac_total_anc_visits_current_pregnancy[uids] == self.visit - 1)
        inpatient = ok & self.hs.hs_is_inpatient[uids]
        m.antenatal_care_scheduler(uids[inpatient], self.visit, nxt[inpatient])
        return ok & ~inpatient


BY_GA = [('anc3', ['albendazole_administration', 'iptp_administration']), ('anc4', ['iptp_administration', 'gdm_screening']),
         ('anc5', ['iptp_administration']), ('anc6', ['iptp_administration', 'hep_b_testing', 'syphilis_screening_and_treatment']),
         ('anc7', ['point_of_care_hb_testing']), ('anc8', ['iptp_administration'])]
BY_GA_WEEKS = [w for w, _ in BY_GA]


class HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact(HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    FOOTPRINTS = [{'AntenatalFirst': 1}]
    visit = 1
    items = ('Height Pole (Stadiometer)', 'MUAC tape', *ULTRASOUND)

    def can_run(self, uids, nxt):
        """ TLO's `check_anc1_can_run()`: alive, pregnant (not in labour), seven weeks or more, on time, and no visit yet; an in-patient comes at the next gestation in the schedule """
        m = self.module
        P = m.props
        diff = m.day - P['ps_date_of_anc1'][uids]
        ok = m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids]
        ok &= ~(diff > 7) & (m.ac_total_anc_visits_current_pregnancy[uids] == 0) & (m.ga(uids) >= 7)
        inpatient = ok & self.hs.hs_is_inpatient[uids]
        u = uids[inpatient]
        date = m.day + 7 * (nxt[inpatient] - m.ga(u)).astype(int)
        self.hs.schedule(self, u, topen=date, tclose=date + 7, priority=0)
        P['ps_date_of_anc1'][u] = date
        return ok & ~inpatient

    def interventions(self, uids, ga):
        m = self.module
        p = m.cp
        m.mni.ga_anc_one[uids] = ga
        for name in ['screening_interventions_delivered_at_every_contact', 'iron_and_folic_acid_supplementation', 'balance_energy_and_protein_supplementation',
                     'insecticide_treated_bed_net', 'tb_screening', 'hiv_testing', 'hep_b_testing', 'syphilis_screening_and_treatment',
                     'point_of_care_hb_testing', 'tetanus_vaccination']:
            getattr(m, name)(self, uids)
        late = uids[ga > p['anc_gestational_age_weeks_anc2'] - 1]
        self.add_equipment(late, {'Stethoscope, foetal, monaural, Pinard, plastic'})
        for name in ['point_of_care_hb_testing', 'albendazole_administration', 'iptp_administration', 'calcium_supplementation']:
            getattr(m, name)(self, late)
        m.gdm_screening(self, uids[ga >= p['anc_gestational_age_weeks_anc3']])


def anc_contact(visit, from_week, items=(), pkgs=('ANC',), td=False):
    """ The class of one of the subsequent contacts (TLO has one class for each) """
    def interventions(self, uids, ga):
        self.module.interventions_delivered_each_visit_from_anc2(self, uids)
        if td:
            self.module.tetanus_vaccination(self, uids)
    names = {2: 'Second', 3: 'Third', 4: 'Fourth', 5: 'Fifth', 6: 'Sixth', 7: 'Seventh', 8: 'Eighth'}
    name = f'HSI_CareOfWomenDuringPregnancy_{names[visit]}AntenatalCareContact'
    return type(name, (HSI_CareOfWomenDuringPregnancy_AntenatalCareContact,), dict(visit=visit, from_week=from_week, items=items, pkgs=pkgs, interventions=interventions))


ANC_HSIS = {1: HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact,
            2: anc_contact(2, 'anc3', ULTRASOUND, td=True), 3: anc_contact(3, 'anc4'), 4: anc_contact(4, 'anc5'), 5: anc_contact(5, 'anc6', ULTRASOUND),
            6: anc_contact(6, 'anc7', ('Weighing scale', 'Measuring tapes', 'Stethoscope, foetal, monaural, Pinard, plastic'), pkgs=()),
            7: anc_contact(7, None), 8: anc_contact(8, None)}


class HSI_CareOfWomenDuringPregnancy_FocusedANCVisit(MaternalHSI):
    """ A visit in the schedule of four (focused ANC), with its interventions, and the next visit scheduled """
    TREATMENT_ID = 'AntenatalCare_Outpatient'
    FACILITY_LEVEL = '1a'

    def __init__(self, module, visit):
        self.visit = visit
        self.FOOTPRINTS = [{'AntenatalFirst' if visit == 1 else 'ANCSubsequent': 1}]
        super().__init__(module)

    def run(self, uids, info):
        m, p, P = self.module, self.module.pars, self.module.props
        dates = P['ps_date_of_anc1'] if self.visit == 1 else m.ac_date_next_contact
        visits = m.ac_total_anc_visits_current_pregnancy
        cuts = [p[f'focused_anc_gestational_age_weeks_visit{k}'] for k in (2, 3, 4)]
        ga = m.ga(uids)
        nxt = np.array(cuts + [p.gestational_age_weeks_upper_bound])[np.searchsorted(cuts, ga, side='right')]
        ok = m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~(m.day - dates[uids] > 7) & (ga >= 7) \
            & (visits[uids] < 4) & (self.visit <= 4) & (visits[uids] == self.visit - 1)
        inpatient = ok & self.hs.hs_is_inpatient[uids] & (ga < 37) # They come at the next gestation in the schedule
        u = uids[inpatient]
        date = m.day + 7 * (nxt[inpatient] - ga[inpatient]).astype(int)
        self.hs.schedule(self, u, topen=date, tclose=date + 7, priority=0)
        dates[u] = date
        ok &= ~inpatient
        out = np.where(ok, -2, -1)
        uids, ga, nxt = uids[ok], ga[ok], nxt[ok]
        m.anc_counter[self.visit] += len(uids)
        if self.visit == 1:
            m.mni.ga_anc_one[uids] = ga
        visits[uids] += 1
        m.screening_interventions_delivered_at_every_contact(self, uids)
        m.iron_and_folic_acid_supplementation(self, uids)
        m.iptp_administration(self, uids)
        ints = {1: ['tb_screening', 'hiv_testing', 'syphilis_screening_and_treatment', 'point_of_care_hb_testing', 'tetanus_vaccination'],
                2: ['albendazole_administration', 'tetanus_vaccination'], 3: ['point_of_care_hb_testing']}
        for name in ints.get(self.visit, []):
            getattr(m, name)(self, uids)
        if self.visit < 4:
            m.antenatal_care_scheduler(uids, self.visit + 1, nxt)
        m.schedule_admission(uids[m.ac_to_be_admitted[uids]])
        return out


class HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour(MaternalHSI):
    TREATMENT_ID = 'AntenatalCare_Inpatient'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{}]
    BEDDAYS_FOOTPRINT = {'maternity_bed': 1}

    def run(self, uids, info):
        m = self.module
        P = m.props
        uids = uids[m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~self.hs.hs_is_inpatient[uids]]
        m.ac_admitted_for_immediate_delivery[uids] = 'induction_now'
        m.schedule(m.day, m.sim.labour.labour_onset_event, uids)


class HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(MaternalHSI):
    """ The antenatal ward: treatment of anaemia, gestational diabetes, hypertensive disorders, bleeding, PROM and infection, and admission for delivery """
    TREATMENT_ID = 'AntenatalCare_Inpatient'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{}]

    def did_not_run(self, uids, info):
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def run(self, uids, info):
        m = self.module
        p, P, mni = m.cp, m.props, m.mni
        hs = self.hs
        # TLO bug (kept to match TLO): the bed-days are set in apply(), after the health system has issued the beds
        # (none), so they are imposed afterwards whatever is free, also for those who aren't treated; fix: set them before
        beddays = m.calculate_beddays(uids)
        alive = m.alive(uids)
        go = alive & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~hs.hs_is_inpatient[uids]
        imposed = uids[alive]
        uids = uids[go]
        snap = {k: P[k][uids].copy() for k in ['ps_anaemia_in_pregnancy', 'ps_gest_diab', 'ps_htn_disorders', 'ps_antepartum_haemorrhage',
                                               'ps_placental_abruption', 'ps_placenta_praevia', 'ps_premature_rupture_of_membranes',
                                               'ps_chorioamnionitis', 'ac_receiving_iron_folic_acid', 'ac_gest_diab_on_treatment', 'ac_gest_htn_on_treatment',
                                               'ac_date_next_contact']}
        ga = m.ga(uids)
        assumed = np.full(len(uids), float(p['delivery_ga_weeks_cs']))

        # Anaemia
        anaemic = uids[snap['ps_anaemia_in_pregnancy'] != 0]
        fbc = m.full_blood_count_testing(self, anaemic)
        no_ifa = ~snap['ac_receiving_iron_folic_acid'][snap['ps_anaemia_in_pregnancy'] != 0]
        m.iron_and_folic_acid_supplementation(self, anaemic[((fbc == 1) | (fbc == 2)) & no_ifa])
        m.antenatal_blood_transfusion(self, anaemic[fbc == 3])
        m.iron_and_folic_acid_supplementation(self, anaemic[(fbc == 3) & no_ifa])
        follow = p['follow_up_days_anaemia']
        nxt = snap['ac_date_next_contact'][snap['ps_anaemia_in_pregnancy'] != 0]
        f = anaemic[(fbc > 0) & (np.isnan(nxt) | (nxt - m.day > follow))]
        hs.schedule(m.anaemia_hsi, f, topen=m.day + follow, tclose=m.day + follow + 7, priority=0)

        # Gestational diabetes
        gdm = uids[(snap['ps_gest_diab'] == 1) & (snap['ac_gest_diab_on_treatment'] == 0)]
        m.ac_gest_diab_on_treatment[gdm] = 'diet_exercise'
        P['ps_gest_diab'][gdm] = 'controlled'
        m.schedule(m.day + p['days_to_glycaemic_control_event'], m.ps.gestational_diabetes_glycaemic_control_event, gdm)
        check = m.day + p['follow_up_days_gestational_diabetes']
        hs.schedule(m.gdm_hsi, gdm, topen=check, tclose=check + 3, priority=0)

        # Hypertensive disorders: oral treatment, then for severe disease IV treatment (and magnesium and delivery for severe pre-eclampsia and eclampsia)
        htn_arr = P['ps_htn_disorders']
        htn = snap['ps_htn_disorders']
        no_tx = ~snap['ac_gest_htn_on_treatment']
        mild = np.isin(htn, htn_arr.code(['gest_htn', 'mild_pre_eclamp']))
        sgh = htn == htn_arr.code('severe_gest_htn')
        sev = np.isin(htn, htn_arr.code(['severe_pre_eclamp', 'eclampsia']))
        m.initiate_maintenance_anti_hypertensive_treatment(self, uids[(mild | sgh | sev) & no_tx])
        m.initiate_treatment_for_severe_hypertension(self, uids[sgh])
        m.treatment_for_severe_pre_eclampsia_or_eclampsia(self, uids[sev])
        m.initiate_treatment_for_severe_hypertension(self, uids[sev])
        adm = m.ac_admitted_for_immediate_delivery
        modes = adm.code(['induction_now', 'avd_now', 'caesarean_now'])
        for label, key in [('eclampsia', 'prob_delivery_modes_ec'), ('severe_pre_eclamp', 'prob_delivery_modes_spe')]:
            these = uids[htn == htn_arr.code(label)]
            adm[these] = modes[pick(m.u(these), p[key])]
            mni.cs_indication[these[np.isin(adm[these], adm.code(['caesarean_now', 'caesarean_future']))]] = 'spe_ec'

        # Antepartum haemorrhage: caesarean now or later, by its cause and gestation
        aph = snap['ps_antepartum_haemorrhage']
        bleed = aph != 0
        abruption = bleed & snap['ps_placental_abruption']
        for rows, label, weeks in [(abruption & (ga >= p['delivery_weeks_placental_abruption']), 'caesarean_now', None),
                                   (abruption & (ga < p['delivery_weeks_placental_abruption']), 'caesarean_future', p['delivery_weeks_placental_abruption'])]:
            adm[uids[rows]] = label
            mni.cs_indication[uids[rows]] = 'an_aph_pa'
            if weeks is not None:
                assumed[rows] = weeks
        praevia = bleed & snap['ps_placenta_praevia']
        severe = aph == 2
        now = praevia & ((severe & (ga >= p['delivery_weeks_placenta_praevia_severe'])) | (ga >= p['delivery_weeks_placenta_praevia_mild']))
        later_severe = praevia & ~now & severe & (ga <= p['delivery_weeks_placenta_praevia_severe'])
        later_mild = praevia & ~now & ~later_severe & ~severe & (ga < p['delivery_weeks_placenta_praevia_mild'])
        for rows, label, weeks in [(now, 'caesarean_now', None), (later_severe, 'caesarean_future', p['delivery_weeks_placenta_praevia_severe']),
                                   (later_mild, 'caesarean_future', p['delivery_weeks_placenta_praevia_mild'])]:
            adm[uids[rows]] = label
            mni.cs_indication[uids[rows]] = 'an_aph_pp'
            if weeks is not None:
                assumed[rows] = weeks

        # PROM without infection: antibiotics, and induction now or later; with infection, induction
        prom = snap['ps_premature_rupture_of_membranes'] & ~snap['ps_chorioamnionitis']
        m.antibiotics_for_prom(self, uids[prom])
        wk = p['delivery_weeks_prom_no_infection']
        adm[uids[prom & (ga >= wk)]] = 'induction_now'
        adm[uids[prom & (ga < wk)]] = 'induction_future'
        assumed[prom & (ga < wk)] = wk
        chorio = snap['ps_chorioamnionitis']
        wk = p['delivery_weeks_chorioamnionitis']
        adm[uids[chorio & (ga >= wk)]] = 'induction_now'
        adm[uids[chorio & (ga < wk)]] = 'induction_future'
        assumed[chorio & (ga < wk)] = wk

        # Delivery: today, or once she has reached the gestation for it
        a = adm[uids]
        now = np.isin(a, adm.code(['avd_now', 'induction_now', 'caesarean_now']))
        m.schedule(m.day, m.sim.labour.labour_onset_event, uids[now])
        later = np.isin(a, adm.code(['caesarean_future', 'induction_future']))
        days = np.where(ga < assumed, (assumed * 7 - ga * 7).astype(int), 1)
        m.schedule(m.day + days[later], m.sim.labour.labour_onset_event, uids[later])

        days = np.zeros((len(imposed), len(hs.beds.types)), dtype=int)
        days[:, hs.beds.types.index('maternity_bed')] = beddays[alive]
        hs.beds.impose(imposed, days)
        self.add_equipment(imposed, {int(c) for c in hs.in_patient_equipment})


class HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia(MaternalHSI):
    TREATMENT_ID = 'AntenatalCare_FollowUp'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def run(self, uids, info):
        m = self.module
        P = m.props
        uids = uids[m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~self.hs.hs_is_inpatient[uids]]
        anaemic = uids[m.full_blood_count_testing(self, uids) > 0]
        self.hs.schedule(m.antenatal_ward_hsi, anaemic, topen=m.day, tclose=m.day + 1, priority=0)


class HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes(MaternalHSI):
    TREATMENT_ID = 'AntenatalCare_FollowUp'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def run(self, uids, info):
        m = self.module
        p, P = m.cp, m.props
        tx = m.ac_gest_diab_on_treatment
        gdm = P['ps_gest_diab']
        ok = m.alive(uids) & P['is_pregnant'][uids] & ~P['la_currently_in_labour'][uids] & ~self.hs.hs_is_inpatient[uids] \
            & (gdm[uids] != gdm.code('none')) & (tx[uids] != tx.code('none')) & (m.ga(uids) > 21)
        uids = uids[ok]
        days = m.get_approx_days_of_pregnancy(uids)
        uncontrolled = gdm[uids] == gdm.code('uncontrolled')
        was = tx[uids].copy()
        diet = uncontrolled & (was == tx.code('diet_exercise'))
        orals = diet.copy()
        orals[diet] = m.deliver_doses(self, uids[diet], 'oral_diabetic_treatment', days[diet] * 10, name='gdm_treatment_orals')
        tx[uids[orals]] = 'orals'
        gdm[uids[orals]] = 'controlled'
        m.schedule(m.day + 7, m.ps.gestational_diabetes_glycaemic_control_event, uids[orals])
        check = m.day + p['follow_up_days_gestational_diabetes']
        self.hs.schedule(self, uids[orals], topen=check, tclose=check + 3, priority=0)
        on_orals = uncontrolled & (was == tx.code('orals'))
        vials = np.ceil(p['avg_mother_weight_kg'] * (0.8 * days[on_orals]) / 1000)
        insulin = on_orals.copy()
        insulin[on_orals] = m.deliver_doses(self, uids[on_orals], 'insulin_treatment', vials, name='gdm_treatment_insulin')
        tx[uids[insulin]] = 'insulin'
        gdm[uids[insulin]] = 'controlled'


class HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement(MaternalHSI):
    TREATMENT_ID = 'AntenatalCare_PostAbortion'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{}]

    def did_not_run(self, uids, info):
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'maternity_bed': self.module.pars.beddays_postabortion})

    def run(self, uids, info):
        m = self.module
        lp = m.sim.labour.cp
        bits = m.props['ps_abortion_complications']
        uids = uids[m.alive(uids) & (bits[uids] != 0)]
        items = m.items
        for u in uids: # One at a time: each woman's items are added to the shared dicts (see init_post())
            b = bits[ss.uids([u])][0]
            for bit, core, opt in [(1, 'post_abortion_care_sepsis_core', 'post_abortion_care_sepsis_optional'), (2, 'blood_transfusion', 'iv_drug_equipment'),
                                   (4, 'post_abortion_care_shock', 'post_abortion_care_shock_optional')]:
                if b & bit:
                    m.pac_cons.update(items[core])
                    m.pac_opt_cons.update(items[opt])
            one = ss.uids([u])
            if m.deliver(self, one, name='post_abortion_care_core', q_param=[lp['prob_hcw_avail_retained_prod'], lp['mean_hcw_competence_hp']], cons=m.pac_cons, opt_cons=m.pac_opt_cons,
                         equipment={'D&C set', 'Suction Curettage machine', 'Drip stand', 'Infusion pump', 'Evacuation set'})[0]:
                m.ac_received_post_abortion_care[one] = True


class HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy(MaternalHSI):
    TREATMENT_ID = 'AntenatalCare_PostEctopicPregnancy'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MajorSurg': 1}]

    def did_not_run(self, uids, info):
        self.never_ran(uids, info)
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'maternity_bed': self.module.pars.beddays_etopic_pregnancy})

    def run(self, uids, info):
        m = self.module
        lp = m.sim.labour.cp
        e = m.props['ps_ectopic_pregnancy']
        uids = uids[m.alive(uids) & (e[uids] != e.code('none'))]
        ok = m.deliver(self, uids, name='ectopic_pregnancy_treatment', q_param=[lp['prob_hcw_avail_surg'], lp['mean_hcw_competence_hp']], cons=m.items['ectopic_pregnancy_core'],
                       opt_cons=m.items['ectopic_pregnancy_optional'], equipment={'Laparotomy Set'})
        treated = uids[ok]
        m.mni.delete_mni[treated[m.mni.has[treated]]] = True
        m.ac_ectopic_pregnancy_treated[treated[e[treated] == e.code('ruptured')]] = True
        m.ectopic_pregnancy_treatment_doesnt_run(uids[~ok])

    def never_ran(self, uids, info):
        self.module.ectopic_pregnancy_treatment_doesnt_run(uids)


class HSI_TdVaccine(EpiTd):
    """ Epi's tetanus vaccine given at ANC, with no footprint of its own (TLO's `suppress_footprint=True`) """
    FOOTPRINTS = [{}]
