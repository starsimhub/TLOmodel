"""
Labour: labour, birth and the first 48 hours after it (as TLO's `tlo.methods.labour`): the onset of labour (at term,
preterm, or on admission), where women deliver, intrapartum complications (obstructed labour, antepartum
haemorrhage, sepsis, uterine rupture, worse hypertensive disorders), skilled birth attendance and comprehensive
emergency obstetric care (caesarean section, surgery, blood), intrapartum stillbirth and maternal death, birth
(made by `sim.do_births()`), postpartum complications, and the first postnatal check.

Each woman's labour runs as TLO's events do: onset (day 0), delivery at home or a facility (day 0), the risk of death
and stillbirth (day 4), and birth (day 5).
"""
import numpy as np
import pandas as pd
import scipy.stats
import starsim as ss
from tlo import logging

from tlo.methods import labour_lm as lm
from tlo.core import read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt
from tlo.methods.pregnancy_helper_functions import (MaternalHSI, MaternalModule, Table, check_for_risk_of_death_from_cause_maternal, check_int_deliverable,
                                         equipment, log_mni_for_maternal_death, pick, randint, scale_linear_model_at_initialisation, scaled_odds)
from tlo.methods.pregnancy_supervisor import MATERNAL

__all__ = ['Labour', 'log_props_row']

logger = logging.getLogger('tlo.methods.labour')
logger.setLevel(logging.INFO)

PPH_TREATMENT = dict(manual_removal_placenta=1, surgery=2, hysterectomy=4) # Bits of la_postpartum_haem_treatment
IV = {'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
      'Disposables gloves, powder free, 100 pieces per box': 1}
SURGERY_OPTIONAL = {'Scalpel blade size 22 (individually wrapped)_100_CMST': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                    'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                    'Disposables gloves, powder free, 100 pieces per box': 1, 'Foley catheter': 1, 'Bag, urine, collecting, 2000 ml': 1,
                    'Paracetamol, tablet, 500 mg': 8000, 'Declofenac injection_each_CMST': 2, "ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 2000}
SURGERY_CORE = {'Halothane (fluothane)_250ml_CMST': 100, 'Ceftriaxone 1g, PFR_each_CMST': 2, 'Metronidazole 200mg_1000_CMST': 1}
ITEMS = dict( # Item names and quantities, by intervention (TLO's get_and_store_labour_item_codes())
    blood_test_equipment={'Blood collecting tube, 5 ml': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Disposables gloves, powder free, 100 pieces per box': 1},
    iv_drug_equipment=IV, full_blood_count={'Complete blood count': 1},
    delivery_core={'Clean delivery kit': 1, 'Chlorhexidine 1.5% solution_5_CMST': 20},
    delivery_optional={'Gauze, absorbent 90cm x 40m_each_CMST': 30, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                       'Disposables gloves, powder free, 100 pieces per box': 1, 'Paracetamol, tablet, 500 mg': 8000},
    caesarean_delivery_core=SURGERY_CORE, caesarean_delivery_optional=SURGERY_OPTIONAL, obstetric_surgery_core=SURGERY_CORE, obstetric_surgery_optional=SURGERY_OPTIONAL,
    abx_for_prom={'Benzathine benzylpenicillin, powder for injection, 2.4 million IU': 8}, antenatal_steroids={'Dexamethasone 5mg/ml, 5ml_each_CMST': 12},
    iv_antihypertensives={'Hydralazine, powder for injection, 20 mg ampoule': 1}, oral_antihypertensives={'Methyldopa 250mg_1000_CMST': 1},
    magnesium_sulfate={'Magnesium sulfate, injection, 500 mg/ml in 10-ml ampoule': 2},
    eclampsia_management_optional={'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                                   'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Disposables gloves, powder free, 100 pieces per box': 1,
                                   'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040, 'Complete blood count': 1, 'Blood collecting tube, 5 ml': 1,
                                   'Foley catheter': 1, 'Bag, urine, collecting, 2000 ml': 1},
    obstructed_labour={'Lidocaine HCl (in dextrose 7.5%), ampoule 2 ml': 1, 'Benzathine benzylpenicillin, powder for injection, 2.4 million IU': 8,
                       'Gentamycin, injection, 40 mg/ml in 2 ml vial': 6, 'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000,
                       'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                       'Disposables gloves, powder free, 100 pieces per box': 1, 'Complete blood count': 1, 'Blood collecting tube, 5 ml': 1, 'Foley catheter': 1,
                       'Bag, urine, collecting, 2000 ml': 1, 'Paracetamol, tablet, 500 mg': 8000, 'Pethidine, 50 mg/ml, 2 ml ampoule': 6,
                       'Gauze, absorbent 90cm x 40m_each_CMST': 30, 'Suture pack': 1},
    vacuum={'Vacuum, obstetric': 1},
    maternal_sepsis_core={'Benzylpenicillin 3g (5MU), PFR_each_CMST': 8, 'Gentamycin, injection, 40 mg/ml in 2 ml vial': 6},
    maternal_sepsis_optional={'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040,
                              'Paracetamol, tablet, 500 mg': 8000, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Foley catheter': 1,
                              'Bag, urine, collecting, 2000 ml': 1, 'Disposables gloves, powder free, 100 pieces per box': 1, 'Complete blood count': 1},
    amtsl={'Oxytocin, injection, 10 IU in 1 ml ampoule': 1}, pph_core={'Oxytocin, injection, 10 IU in 1 ml ampoule': 5},
    pph_optional={'Misoprostol, tablet, 200 mcg': 600, 'Pethidine, 50 mg/ml, 2 ml ampoule': 6, 'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040,
                  'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Foley catheter': 1,
                  'Bag, urine, collecting, 2000 ml': 1, 'Disposables gloves, powder free, 100 pieces per box': 1, 'Complete blood count': 1},
    blood_transfusion={'Blood, one unit': 2}, hb_test={'Haemoglobin test (HB)': 1}, iron_folic_acid={'Ferrous Salt + Folic Acid, tablet, 200 + 0.25 mg': 1},
    resuscitation={'Infant resuscitator, clear plastic + mask + bag_each_CMST': 1})
DELIVERY_EQUIPMENT = {'Delivery set', 'Weighing scale', 'Stethoscope, foetal, monaural, Pinard, plastic', 'Resuscitaire', 'Sphygmomanometer', 'Tray, emergency',
                      'Suction machine', 'Thermometer', 'Drip stand', 'Infusion pump', 'Board for Cord Knotting', 'Cot, baby (bassinet), hospital-type',
                      'Delivery Beds with Stirrups', 'Fetoscope', 'Mucous Extractor for neonates', 'Amnio hook', 'Incubator, infant'}
INTRAPARTUM = ['obstruction_cpd', 'obstruction_malpos_malpres', 'obstruction_other', 'placental_abruption', 'antepartum_haem', 'sepsis_chorioamnionitis', 'uterine_rupture']
POSTPARTUM = ['sepsis_endometritis', 'sepsis_urinary_tract', 'sepsis_skin_soft_tissue', 'pph_uterine_atony', 'pph_retained_placenta', 'pph_other']


def log_props_row(log, key, sim, uids):
    """ Every property of each person, as TLO's `get_dataframe_row_as_dict_for_logging()` (day counters left out) """
    from tlo.lm import props_of
    start = sim.t.start.to_pandas()
    cols = {}
    for name, arr in props_of(sim).items():
        if not hasattr(arr, 'raw') or arr.raw.ndim != 1 or name.startswith('ti_'):
            continue
        vals = arr.labels(uids) if isinstance(arr, ss.CatArr) else arr[uids]
        if ('date' in name or '_day_' in name) and isinstance(arr, ss.FloatArr): # Dates (and the health system's days in bed), as days since the start
            vals = (np.datetime64(start) + np.where(np.isnan(vals), 0, vals).astype('timedelta64[D]')).astype('datetime64[ns]')
            vals[np.isnan(arr[uids])] = np.datetime64('NaT', 'ns') # As TLO's datetime64 values
        cols[name] = vals
    for i in range(len(uids)):
        log.info(key=key, data={k: v[i] for k, v in cols.items()})


class Labour(MaternalModule):
    """ Labour and birth, and the first postnatal check of mothers """
    INIT_DEPENDENCIES = {'Demography'}
    OPTIONAL_INIT_DEPENDENCIES = {'Stunting'}
    ADDITIONAL_DEPENDENCIES = {'CareOfWomenDuringPregnancy', 'Contraception', 'HealthSystem', 'Lifestyle', 'NewbornOutcomes', 'PostnatalSupervisor', 'PregnancySupervisor'}
    CAUSES_OF_DEATH = {c: MATERNAL for c in ['uterine_rupture', 'intrapartum_sepsis', 'antepartum_haemorrhage', 'postpartum_sepsis', 'postpartum_haemorrhage',
                                             'secondary_postpartum_haemorrhage', 'severe_pre_eclampsia', 'eclampsia']}
    CAUSES_OF_DISABILITY = {'maternal': MATERNAL}

    def __init__(self, name='labour', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_LabourSkilledBirthAttendance' / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.FloatArr('la_due_date_current_pregnancy', label='Day labour is due'),
            ss.BoolArr('la_currently_in_labour'),
            ss.BoolArr('la_intrapartum_still_birth'),
            ss.FloatArr('la_parity', default=0.0),
            ss.IntArr('la_previous_cs_delivery', default=0),
            ss.BoolArr('la_obstructed_labour'),
            ss.BoolArr('la_placental_abruption'),
            ss.CatArr('la_antepartum_haem', ['none', 'mild_moderate', 'severe'], default='none'),
            ss.BoolArr('la_uterine_rupture'),
            ss.BoolArr('la_uterine_rupture_treatment'),
            ss.BoolArr('la_sepsis'),
            ss.BoolArr('la_sepsis_pp'),
            ss.BoolArr('la_sepsis_treatment'),
            ss.BoolArr('la_eclampsia_treatment'),
            ss.BoolArr('la_severe_pre_eclampsia_treatment'),
            ss.BoolArr('la_maternal_hypertension_treatment'),
            ss.BoolArr('la_gest_htn_on_treatment'),
            ss.BoolArr('la_postpartum_haem'),
            ss.IntArr('la_postpartum_haem_treatment', default=0, label='Bitset of the treatments for postpartum haemorrhage'),
            ss.BoolArr('la_has_had_hysterectomy'),
            ss.FloatArr('la_date_most_recent_delivery'),
            ss.BoolArr('la_is_postpartum'),
            ss.IntArr('la_pn_checks_maternal', default=0),
            ss.BoolArr('la_iron_folic_acid_postnatal'),
        )
        self.rng = ss.random(name='labour')
        self.rng_normal = ss.normal(name='birth_weight')
        self.women_in_labour = Table() # TLO's list of women in labour (`has`), kept until the postnatal week one event
        self.la_linear_models = dict(
            parity=lm.predict_parity, post_term_labour=lm.predict_post_term_labour, obstruction_cpd_ip=lm.predict_obstruction_cpd_ip,
            sepsis_chorioamnionitis_ip=lm.predict_sepsis_chorioamnionitis_ip, sepsis_endometritis_pp=lm.predict_sepsis_endometritis_pp,
            sepsis_skin_soft_tissue_pp=lm.predict_sepsis_skin_soft_tissue_pp, sepsis_urinary_tract_pp=lm.predict_sepsis_urinary_tract_pp,
            intrapartum_sepsis_death=lm.predict_sepsis_death, postpartum_sepsis_death=lm.predict_sepsis_death, eclampsia_death=lm.predict_eclampsia_death,
            severe_pre_eclampsia_death=lm.predict_severe_pre_eclamp_death, placental_abruption_ip=lm.predict_placental_abruption_ip,
            antepartum_haem_ip=lm.predict_antepartum_haem_ip, antepartum_haemorrhage_death=lm.predict_antepartum_haem_death,
            pph_uterine_atony_pp=lm.predict_pph_uterine_atony_pp, pph_retained_placenta_pp=lm.predict_pph_retained_placenta_pp,
            postpartum_haemorrhage_death=lm.predict_postpartum_haem_pp_death, uterine_rupture_ip=lm.predict_uterine_rupture_ip,
            uterine_rupture_death=lm.predict_uterine_rupture_death, intrapartum_still_birth=lm.predict_intrapartum_still_birth,
            probability_delivery_health_centre=lm.predict_probability_delivery_health_centre,
            probability_delivery_at_home=lm.predict_probability_delivery_at_home, postnatal_check=lm.predict_postnatal_check)
        self.sba_hsi = HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour(self)
        self.pnc_hsi = HSI_Labour_ReceivesPostnatalCheck(self)
        self.cemonc = {t: HSI_Labour_ReceivesComprehensiveEmergencyObstetricCare(self, t) for t in ['intrapartum', 'postpartum']}
        self.pn_ward_hsi = HSI_Labour_PostnatalWardInpatientCare(self)
        self.emergency_hsi = HSI_GenericEmergencyFirstAppt(self)
        return

    def init_post(self):
        super().init_post()
        self.women_in_labour.grow(self.sim.people.uid.len_used)
        self.update_current_parameter_dictionary(list_position=0)
        p = self.cp
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        women = alive[self.sim.people.female[alive] & (d.age_years[alive] > p['min_reproductive_age'])]
        self.la_parity[women] = lm.predict_parity(self, women)
        repro = women[(d.age_years[women] < p['max_reproductive_age']) & (self.la_parity[women] > 0)]
        self.la_previous_cs_delivery[repro[self.chance(repro, p['prob_previous_caesarean_at_baseline'])]] = 1
        code = self.sim.healthsystem.get_item_code_from_item_name
        self.items = {k: {code(name): n for name, n in v.items()} for k, v in ITEMS.items()}
        self.sim.healthsystem.dx_manager.register_dx_test(full_blood_count_hb_pn=DxTest(
            property='pn_anaemia_following_pregnancy', target_categories=['mild', 'moderate', 'severe'], sensitivity=p['anemia_diagnostic_sensitivity']))
        self.regular(self.logging_event, years=1, start=pd.DateOffset(years=1))
        if self.date.year <= p['analysis_year']:
            self.schedule((pd.Timestamp(int(p['analysis_year']), 1, 1) - self.sim.t.start.to_pandas()).days, self.analysis_event)
        return

    def analysis_event(self):
        """ TLO's `LabourAndPostnatalCareAnalysisEvent`: changes to the coverage or quality of delivery or postnatal care, if an analysis is set """
        p, pn, nb = self.cp, self.sim.postnatalsupervisor.cp, self.sim.newbornoutcomes.cp
        if not any(p[k] for k in ['alternative_bemonc_availability', 'alternative_cemonc_availability', 'alternative_pnc_coverage', 'alternative_pnc_quality',
                                  'sba_sens_analysis_max', 'pnc_sens_analysis_max', 'pnc_sens_analysis_min']):
            return
        p['la_analysis_in_progress'] = True
        if p['alternative_pnc_coverage']:
            alive = self.sim.people.alive.uids
            age = self.sim.demography.age_years[alive]
            women = alive[self.sim.people.female[alive] & (age > p['min_reproductive_age']) & (age < p['max_reproductive_age'])]
            target = p['pnc_availability_odds']
            p['odds_will_attend_pnc'] = 1
            p['odds_will_attend_pnc'] = scaled_odds(self, self.la_linear_models['postnatal_check'], women, target,
                                                    mode_of_delivery=self.mni.mode_of_delivery[women], delivery_setting=self.mni.delivery_setting[women])
            p['prob_timings_pnc'] = p['prob_timings_pnc_<48_scenario']
            nb['prob_pnc_check_newborn'] = target / (target + 1)
            nb['prob_timings_pnc_newborns'] = p['prob_timings_pnc_newborns_<48_scenario']
        if p['alternative_pnc_quality']:
            p['prob_intervention_delivered_anaemia_assessment_pnc'] = p['pnc_availability_probability']
        if p['pnc_sens_analysis_max'] or p['pnc_sens_analysis_min']:
            prob = p['pnc_availability_probability']
            self.la_linear_models['postnatal_check'] = lambda m, uids, **ext: np.full(len(uids), float(prob))
            p['prob_timings_pnc'] = nb['prob_timings_pnc_newborns'] = [prob, 1 - prob]
            p['prob_careseeking_for_complication_pn'] = nb['prob_pnc_check_newborn'] = nb['prob_care_seeking_for_complication'] = prob
            pn['prob_care_seeking_postnatal_emergency'] = pn['prob_care_seeking_postnatal_emergency_neonate'] = prob
        if p['sba_sens_analysis_max']:
            p['odds_deliver_at_home'] = p['home_delivery_sens_analysis_prob']

    def scale_models(self):
        for name, key in [('uterine_rupture_ip', 'prob_uterine_rupture'), ('postnatal_check', 'odds_will_attend_pnc'),
                          ('probability_delivery_at_home', 'odds_deliver_at_home'), ('probability_delivery_health_centre', 'odds_deliver_in_health_centre')]:
            scale_linear_model_at_initialisation(self, self.la_linear_models[name], key)

    def on_birth(self, mothers, children):
        self.women_in_labour.grow(self.sim.people.uid.len_used)

    def further_on_birth_labour(self, mothers):
        """ At a birth (or intrapartum stillbirth): the mode and place of delivery, and parity """
        mni = self.mni
        if logger.isEnabledFor(logging.INFO):
            for u in mothers:
                logger.info(key='delivery_mode', data={'mother': u, 'mode': mni.mode_of_delivery[u]})
        for setting in mni.delivery_setting[mothers]:
            self.counter[f'{setting}_delivery'] += 1
        live = mothers[~self.la_intrapartum_still_birth[mothers]]
        np.add.at(self.la_parity.raw, live, 1) # Only live births count (twins twice: see NewbornOutcomes.on_birth())
        self.la_gest_htn_on_treatment[mothers[self.props['ac_gest_htn_on_treatment'][mothers]]] = True

    def report_daly_values(self):
        return np.zeros(len(self.sim.people.alive.uids)) # PregnancySupervisor reports the disability of all the maternal modules

    def reset_due_date(self, uids, day):
        self.la_due_date_current_pregnancy[uids] = day

    def set_date_of_labour(self, uids):
        """ The due date of each new pregnancy, at 37-41 weeks' gestation, or 42-44 for those who will go past term """
        post = self.chance(uids, lm.predict_post_term_labour(self, uids))
        start = self.props['date_of_last_pregnancy'][uids]
        due = start + np.where(post, 7 * 40 + randint(self.u(uids), 0, 7 * 3), 7 * 35 + randint(self.u(uids), 0, 7 * 4))
        self.la_due_date_current_pregnancy[uids] = due
        self.schedule(due, self.labour_onset_event, uids)

    def predict(self, model, uids):
        """ Whether each woman has an outcome, by a linear model with what the mni says about her delivery """
        mni = self.mni
        ext = dict(received_blood_transfusion=mni.received_blood_transfusion[uids], mode_of_delivery=mni.mode_of_delivery[uids],
                   received_clean_delivery=mni.clean_birth_practices[uids], received_abx_for_prom=mni.abx_for_prom_given[uids],
                   amtsl_given=mni.amtsl_given[uids], delivery_setting=mni.delivery_setting[uids], macrosomia=mni.birth_weight[uids] == 'macrosomia')
        return self.chance(uids, self.la_linear_models[model](self, uids, **ext))

    # --- Complications

    def set_intrapartum_complications(self, uids, complication):
        p, P, mni = self.cp, self.props, self.mni
        if complication == 'antepartum_haem':
            uids = uids[P['ps_antepartum_haemorrhage'][uids] == 0]
        elif complication == 'placental_abruption':
            uids = uids[~P['ps_placental_abruption'][uids]]
        elif complication == 'sepsis_chorioamnionitis':
            uids = uids[~P['ps_chorioamnionitis'][uids]]
        if complication in ('obstruction_malpos_malpres', 'obstruction_other'):
            new = uids[self.chance(uids, p[f'prob_{complication}'])]
        else:
            new = uids[self.predict(f'{complication}_ip', uids)]
        if complication.startswith('obstruction'):
            self.la_obstructed_labour[new] = True
            mni.store(new, 'obstructed_labour_onset', self.day)
            self.counter[complication] += len(new)
            if complication == 'obstruction_cpd':
                mni.cpd[new] = True
        elif complication == 'placental_abruption':
            self.la_placental_abruption[new] = True
            self.counter['placental_abruption'] += len(new)
        elif complication == 'antepartum_haem':
            severe = pick(self.u(new), p['severity_maternal_haemorrhage']) == 1
            self.la_antepartum_haem[new] = np.where(severe, 2, 1)
            mni.store(new[~severe], 'mild_mod_aph_onset', self.day)
            self.counter['mild_mod_antepartum_haemorrhage'] += int((~severe).sum())
            mni.store(new[severe], 'severe_aph_onset', self.day)
            self.counter['severe_antepartum_haemorrhage'] += int(severe.sum())
        elif complication == 'sepsis_chorioamnionitis':
            self.la_sepsis[new] = True
            mni.chorio_in_preg[new] = True
            mni.store(new, 'sepsis_onset', self.day)
            self.counter['sepsis_intrapartum'] += len(new)
        elif complication == 'uterine_rupture':
            self.la_uterine_rupture[new] = True
            mni.store(new, 'uterine_rupture_onset', self.day)
            self.counter['uterine_rupture'] += len(new)

    def set_postpartum_complications(self, uids, complication):
        p, mni = self.cp, self.mni
        if complication == 'pph_other':
            new = uids[self.chance(uids, p['prob_pph_other_causes'])]
        else:
            new = uids[self.predict(f'{complication}_pp', uids)]
        if complication.startswith('sepsis'):
            self.la_sepsis_pp[new] = True
            mni.store(new, 'sepsis_onset', self.day)
            if complication == 'sepsis_endometritis':
                mni.endo_pp[new] = True
        else:
            self.la_postpartum_haem[new] = True
            self.counter[complication] += len(new)
            if complication == 'pph_uterine_atony':
                mni.uterine_atony[new] = True
            if complication == 'pph_retained_placenta':
                mni.retained_placenta[new] = True
            first = new[np.isnan(mni.mild_mod_pph_onset[new]) & np.isnan(mni.severe_pph_onset[new])] # The severity, once, for the disability
            severe = pick(self.u(first), p['severity_maternal_haemorrhage']) == 1
            mni.store(first[~severe], 'mild_mod_pph_onset', self.day)
            mni.store(first[severe], 'severe_pph_onset', self.day)

    def progression_of_hypertensive_disorders(self, uids, prefix):
        """ Worse hypertensive disorders during labour or just after (property prefix 'ps' or 'pn'), less likely with treatment """
        p, P, mni = self.cp, self.props, self.mni
        arr = P[f'{prefix}_htn_disorders']
        is_ = lambda label: uids[arr[uids] == arr.code(label)]
        spe = is_('severe_pre_eclamp')
        treated = P['la_severe_pre_eclampsia_treatment'][spe] | (P['ac_mag_sulph_treatment'][spe] & (P['ac_admitted_for_immediate_delivery'][spe] != 0))
        ec = spe[self.chance(spe, np.where(treated, p['prob_progression_severe_pre_eclamp'] * p['eclampsia_treatment_effect_severe_pe'], p['prob_progression_severe_pre_eclamp']))]
        arr[ec] = 'eclampsia'
        mni.store(ec, 'eclampsia_onset', self.day)
        self.counter['eclampsia'] += len(ec)
        gh = is_('gest_htn')
        tx = P['la_maternal_hypertension_treatment'][gh] | P['la_gest_htn_on_treatment'][gh] | P['ac_gest_htn_on_treatment'][gh]
        sgh = gh[self.chance(gh, np.where(tx, p['prob_progression_gest_htn'] * p['anti_htns_treatment_effect_progression'], p['prob_progression_gest_htn']))]
        arr[sgh] = 'severe_gest_htn'
        self.counter['severe_gest_htn'] += len(sgh)
        for label, key in [('severe_gest_htn', 'prob_progression_severe_gest_htn'), ('mild_pre_eclamp', 'prob_progression_mild_pre_eclamp')]:
            these = is_(label)
            new = these[self.chance(these, p[key])]
            arr[new] = 'severe_pre_eclamp'
            mni.new_onset_spe[new] = True
            self.counter['severe_pre_eclamp'] += len(new)

    def apply_risk_of_early_postpartum_death(self, uids):
        """ Death from the complications of birth, else their resolution, and the postnatal week one event a few days on """
        p, P, mni = self.cp, self.props, self.mni
        causes = check_for_risk_of_death_from_cause_maternal(self, uids, timing='postnatal')
        dead = causes != None # noqa: E711
        self.ps.maternal_deaths(uids[dead], causes[dead], delete=False)
        s = uids[~dead]
        pn = P['pn_htn_disorders']
        pn[s[pn[s] == pn.code('eclampsia')]] = 'severe_pre_eclamp'
        mni.new_onset_spe[s[(pn[s] == pn.code('severe_pre_eclamp')) & mni.new_onset_spe[s]]] = False
        for name in ['pn_postpartum_haem_secondary', 'pn_sepsis_late_postpartum', 'la_severe_pre_eclampsia_treatment', 'la_maternal_hypertension_treatment',
                     'la_eclampsia_treatment', 'la_sepsis_treatment']:
            P[name][s] = False
        mni.retained_placenta[s] = False
        mni.uterine_atony[s] = False
        self.la_postpartum_haem_treatment[s] = 0
        s = s[~mni.passed_through_week_one[s]]
        self.la_currently_in_labour[s] = False
        self.la_due_date_current_pregnancy[s] = np.nan
        for name in ['la_intrapartum_still_birth', 'la_postpartum_haem', 'la_obstructed_labour', 'la_placental_abruption', 'la_uterine_rupture',
                     'la_sepsis', 'la_sepsis_pp', 'la_uterine_rupture_treatment']:
            self[name][s] = False
        self.la_antepartum_haem[s] = 'none'
        since = (self.day - self.la_date_most_recent_delivery[s]).astype(int)
        day = np.array([2, 3, 4, 5, 6])[pick(self.u(s), p['probs_of_attending_pn_event_by_day'])]
        day = np.where(day + since > 6, 1, day)
        self.schedule(self.day + day, self.sim.postnatalsupervisor.postnatal_week_one_maternal_event, s)

    # --- Interventions

    def deliver(self, hsi, uids, **kw):
        return check_int_deliverable(self, hsi, uids, **kw)

    def quality(self, hsi, key):
        return [self.cp[key], self.cp[f'mean_hcw_competence_{hsi.location}']]

    def prophylactic_labour_interventions(self, hsi, uids):
        P, mni = self.props, self.mni
        prom = uids[P['ps_premature_rupture_of_membranes'][uids]]
        had = P['ac_received_abx_for_prom'][prom]
        mni.abx_for_prom_given[prom[had]] = True
        rest = prom[~had]
        mni.abx_for_prom_given[rest[self.deliver(hsi, rest, name='abx_for_prom', q_param=self.quality(hsi, 'prob_hcw_avail_iv_abx'), cons=self.items['abx_for_prom'],
                                                 opt_cons=self.items['iv_drug_equipment'])]] = True
        pre = uids[np.isin(mni.labour_state[uids], ['early_preterm_labour', 'late_preterm_labour'])]
        mni.corticosteroids_given[pre[self.deliver(hsi, pre, name='antenatal_corticosteroids', cons=self.items['antenatal_steroids'], opt_cons=self.items['iv_drug_equipment'])]] = True

    def refer_for_cs(self, uids, indication):
        if indication != 'other':
            self.mni.referred_for_cs[uids] = True
        if indication in ('spe_ec', 'ol'):
            self.mni.cs_indication[uids] = indication

    def determine_delivery_mode_in_spe_or_ec(self, hsi, uids, complication):
        mode = pick(self.u(uids), self.cp[f'prob_delivery_modes_{complication}'])
        self.assessment_for_assisted_vaginal_delivery(hsi, uids[mode == 1], indication='spe_ec')
        cs = uids[mode == 2]
        self.mni.referred_for_cs[cs] = True
        self.mni.cs_indication[cs] = 'spe_ec'

    def htn(self, uids, label):
        ps, pn = self.props['ps_htn_disorders'], self.props['pn_htn_disorders']
        return (ps[uids] == ps.code(label)) | (pn[uids] == pn.code(label))

    def assessment_and_treatment_of_severe_pre_eclampsia_mgso4(self, hsi, uids, stage):
        uids = uids[self.htn(uids, 'severe_pre_eclamp')]
        if stage == 'ip':
            self.determine_delivery_mode_in_spe_or_ec(hsi, uids[self.props['ac_admitted_for_immediate_delivery'][uids] == 0], 'spe')
        ok = self.deliver(hsi, uids, name='mgso4', q_param=self.quality(hsi, 'prob_hcw_avail_anticonvulsant'), cons=self.items['magnesium_sulfate'],
                          opt_cons=self.items['eclampsia_management_optional'])
        self.la_severe_pre_eclampsia_treatment[uids[ok]] = True

    def assessment_and_treatment_of_hypertension(self, hsi, uids, stage):
        P = self.props
        ps, pn = P['ps_htn_disorders'], P['pn_htn_disorders']
        uids = uids[(ps[uids] != 0) | (pn[uids] != 0)]
        given = uids[self.deliver(hsi, uids, name='iv_antihypertensives', cons=self.items['iv_antihypertensives'], opt_cons=self.items['iv_drug_equipment'])]
        self.la_maternal_hypertension_treatment[given] = True
        arr = ps if stage == 'ip' else pn
        arr[given[arr[given] == arr.code('severe_gest_htn')]] = 'gest_htn'
        oral = self.deliver(hsi, given, name='oral_antihypertensives', cons={k: (7 * 4) * 6 for k in self.items['oral_antihypertensives']})
        self.la_gest_htn_on_treatment[given[oral]] = True

    def assessment_and_treatment_of_eclampsia(self, hsi, uids, stage):
        uids = uids[self.htn(uids, 'eclampsia')]
        ok = self.deliver(hsi, uids, name='mgso4', q_param=self.quality(hsi, 'prob_hcw_avail_anticonvulsant'), cons=self.items['magnesium_sulfate'],
                          opt_cons=self.items['eclampsia_management_optional'])
        if stage == 'ip':
            self.determine_delivery_mode_in_spe_or_ec(hsi, uids[self.props['ac_admitted_for_immediate_delivery'][uids] == 0], 'ec')
        self.la_eclampsia_treatment[uids[ok]] = True

    def assessment_for_assisted_vaginal_delivery(self, hsi, uids, indication):
        adm = self.props['ac_admitted_for_immediate_delivery']
        uids = uids[~np.isin(adm[uids], adm.code(['caesarean_now', 'caesarean_future']))]
        if indication not in ('spe_ec', 'other'):
            uids = uids[self.la_obstructed_labour[uids]]
        cpd = self.mni.cpd[uids]
        self.refer_for_cs(uids[cpd], indication)
        rest = uids[~cpd]
        ok = self.deliver(hsi, rest, name='avd', q_param=self.quality(hsi, 'prob_hcw_avail_avd'), cons=self.items['vacuum'], opt_cons=self.items['obstructed_labour'],
                          equipment={'Delivery Forceps', 'Vacuum extractor'})
        success = ok.copy()
        success[ok] = self.cp['prob_successful_assisted_vaginal_delivery'] > self.u(rest[ok])
        self.mni.mode_of_delivery[rest[success]] = 'instrumental'
        self.refer_for_cs(rest[~success], indication)

    def assessment_and_treatment_of_maternal_sepsis(self, hsi, uids, stage):
        P = self.props
        sepsis = self.la_sepsis[uids] | self.la_sepsis_pp[uids] | ((stage == 'ip') & P['ps_chorioamnionitis'][uids]) | ((stage == 'pp') & P['pn_sepsis_late_postpartum'][uids])
        uids = uids[sepsis]
        ok = self.deliver(hsi, uids, name='sepsis_treatment', q_param=self.quality(hsi, 'prob_hcw_avail_iv_abx'), cons=self.items['maternal_sepsis_core'], opt_cons=self.items['maternal_sepsis_optional'])
        self.la_sepsis_treatment[uids[ok]] = True

    def assessment_and_plan_for_antepartum_haemorrhage(self, hsi, uids):
        P, mni = self.props, self.mni
        an = (P['ps_antepartum_haemorrhage'][uids] != 0) & (P['ac_admitted_for_immediate_delivery'][uids] != 0)
        mni.referred_for_blood[uids[an]] = True
        la = uids[~an & (self.la_antepartum_haem[uids] != 0)]
        mni.referred_for_cs[la] = True
        mni.cs_indication[la] = 'la_aph'
        mni.referred_for_blood[la] = True

    def assessment_for_referral_uterine_rupture(self, hsi, uids):
        mni = self.mni
        ur = uids[self.la_uterine_rupture[uids]]
        mni.referred_for_surgery[ur] = True
        mni.referred_for_cs[ur] = True
        mni.cs_indication[ur] = 'ur'
        mni.referred_for_blood[ur] = True

    def active_management_of_the_third_stage_of_labour(self, hsi, uids):
        ok = self.deliver(hsi, uids, name='amtsl', q_param=self.quality(hsi, 'prob_hcw_avail_uterotonic'), cons=self.items['amtsl'], opt_cons=self.items['iv_drug_equipment'])
        self.mni.amtsl_given[uids[ok]] = True

    def refer_surgery_and_blood(self, uids):
        self.mni.referred_for_surgery[uids] = True
        self.mni.referred_for_blood[uids] = True

    def assessment_and_treatment_of_pph_uterine_atony(self, hsi, uids):
        mni = self.mni
        uids = uids[self.la_postpartum_haem[uids] & ~mni.retained_placenta[uids]]
        given = uids[self.deliver(hsi, uids, name='pph_treatment_uterotonics', q_param=self.quality(hsi, 'prob_hcw_avail_uterotonic'), cons=self.items['pph_core'], opt_cons=self.items['pph_optional'])]
        stop = self.chance(given, self.cp['prob_haemostatis_uterotonics'])
        self.la_postpartum_haem[given[stop]] = False
        mni.uterine_atony[given[stop]] = False
        self.refer_surgery_and_blood(given[~stop])

    def assessment_and_treatment_of_pph_retained_placenta(self, hsi, uids):
        mni, P = self.mni, self.props
        uids = uids[(self.la_postpartum_haem[uids] & mni.retained_placenta[uids]) | P['pn_postpartum_haem_secondary'][uids]]
        given = uids[self.deliver(hsi, uids, name='pph_treatment_mrrp', q_param=self.quality(hsi, 'prob_hcw_avail_man_r_placenta'), opt_cons=self.items['pph_optional'])]
        stop = self.chance(given, self.cp['prob_successful_manual_removal_placenta'])
        ok = given[stop]
        self.la_postpartum_haem[ok] = False
        mni.retained_placenta[ok] = False
        P['pn_postpartum_haem_secondary'][ok] = False
        self.refer_surgery_and_blood(given[~stop])

    def surgical_management_of_pph(self, hsi, uids):
        given = uids[self.deliver(hsi, uids, name='pph_treatment_surg', q_param=self.quality(hsi, 'prob_hcw_avail_surg'), cons=self.items['obstetric_surgery_core'],
                                  opt_cons=self.items['obstetric_surgery_optional'], equipment=equipment(self.sim.healthsystem, pkgs=['Major Surgery']))]
        success = self.chance(given, self.cp['success_rate_pph_surgery'])
        bits = self.la_postpartum_haem_treatment
        bits[given[success]] = bits[given[success]] | PPH_TREATMENT['surgery']
        hyst = given[~success]
        hsi.add_equipment(hyst, {'Hysterectomy set'})
        bits[hyst] = bits[hyst] | PPH_TREATMENT['hysterectomy']
        self.la_has_had_hysterectomy[hyst] = True

    def blood_transfusion(self, hsi, uids):
        given = uids[self.deliver(hsi, uids, name='blood_transfusion', q_param=self.quality(hsi, 'prob_hcw_avail_blood_tran'), cons=self.items['blood_transfusion'],
                                  opt_cons=self.items['blood_test_equipment'], equipment=equipment(self.sim.healthsystem, pkgs=['Blood Transfusion']))]
        self.mni.received_blood_transfusion[given] = True
        an = self.props['pn_anaemia_following_pregnancy']
        anaemic = given[an[given] != 0]
        fixed = anaemic[self.chance(anaemic, self.cp['treatment_effect_blood_transfusion_anaemia'])]
        self.mni.store(fixed, 'severe_anaemia_resolution', self.day)
        an[fixed] = 'none'

    def assessment_and_treatment_of_anaemia(self, hsi, uids):
        p, P = self.cp, self.props
        an = P['pn_anaemia_following_pregnancy']
        was_ifa, was_severe = self.la_iron_folic_acid_postnatal[uids].copy(), an[uids] == an.code('severe')
        done = self.deliver(hsi, uids, name='full_blood_count', opt_cons=self.items['blood_test_equipment'], equipment={'Analyser, Haematology'}, dx_test='full_blood_count_hb_pn')
        start = uids[done & ~was_ifa]
        dose = (((6 - P['pn_postnatal_period_in_weeks'][start]) * 7).astype(int)) * 3
        given = np.zeros(len(start), dtype=bool)
        for d in np.unique(dose):
            rows = dose == d
            given[rows] = self.deliver(hsi, start[rows], name='iron_folic_acid', cons={k: d for k in self.items['iron_folic_acid']})
        g = start[given]
        self.la_iron_folic_acid_postnatal[g] = True
        fixed = g[self.chance(g, p['effect_of_ifa_for_resolving_anaemia'])]
        for code, level in enumerate(an.categories):
            self.mni.store(fixed[an[fixed] == code], f'{level}_anaemia_resolution', self.day)
        an[fixed] = 'none'
        self.mni.referred_for_blood[uids[done & was_severe]] = True

    def assessment_for_depression(self, hsi, uids):
        dep = self.other('depression')
        if dep is not None:
            dep.do_on_presentation_to_care(uids, hsi)

    def interventions_delivered_pre_discharge(self, hsi, uids):
        hiv = self.other('hiv')
        if hiv is not None:
            hiv.decide_whether_hiv_test_for_mother(uids, referred_from='labour')
        given = uids[self.deliver(hsi, uids, name='iron_folic_acid', cons={k: self.cp['number_ifa_tablets_required_postnatally'] for k in self.items['iron_folic_acid']})]
        self.la_iron_folic_acid_postnatal[given[self.chance(given, self.cp['prob_adherent_ifa'])]] = True

    def cemonc_level(self, hsi, uids):
        """ The level for comprehensive care: the same hospital, or a hospital for those at a health centre """
        return np.full(len(uids), hsi.merged_level, dtype=object) if hsi.merged_level != '1a' else np.array(['1b', '2'], dtype=object)[randint(self.u(uids), 0, 2)]

    def schedule_by_level(self, hsi, uids, levels, **kw):
        for lvl in np.unique(levels):
            self.sim.healthsystem.schedule(hsi, uids[levels == lvl], level=lvl, **kw)

    def schedule_pnc(self, uids, topen, tclose):
        """ The maternal postnatal check: at a hospital for an early check after a hospital birth, else at a health centre """
        mni = self.mni
        hosp = mni.has[uids] & (mni.will_receive_pnc[uids] == 'early') & (mni.delivery_setting[uids] == 'hospital')
        levels = np.where(hosp, np.array(['1b', '2'], dtype=object)[randint(self.u(uids), 0, 2)], '1a')
        topen, tclose = np.broadcast_to(topen, len(uids)), np.broadcast_to(tclose, len(uids))
        for lvl in np.unique(levels):
            rows = levels == lvl
            self.sim.healthsystem.schedule(self.pnc_hsi, uids[rows], topen=topen[rows], tclose=tclose[rows], priority=0, level=lvl)

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ Women who sought care for a complication of labour at home are delivered at a facility """
        mni = self.mni
        uids = uids[self.women_in_labour.has[uids] & self.la_currently_in_labour[uids] & mni.sought_care_for_complication[uids]
                    & (mni.sought_care_labour_phase[uids] == 'intrapartum')]
        levels = np.array(['1a', '1b'], dtype=object)[randint(self.u(uids), 0, 2)]
        self.schedule_by_level(self.sba_hsi, uids, levels, topen=self.day, tclose=self.day + self.cp['hsi_event_standard_delay_window'], priority=0)

    # --- Events

    def labour_onset_event(self, uids):
        """ TLO's LabourOnsetEvent: labour, its term, the baby's weight, and where it happens, then death and birth events """
        p, P, mni = self.cp, self.props, self.mni
        uids = ss.uids(np.unique(uids))
        adm = P['ac_admitted_for_immediate_delivery']
        ok = self.alive(uids) & P['is_pregnant'][uids] & ~self.la_currently_in_labour[uids]
        admitted = adm[uids] != 0
        due_today = self.la_due_date_current_pregnancy[uids] == self.day
        uids, admitted = uids[ok & (due_today | admitted)], admitted[ok & (due_today | admitted)]
        self.la_due_date_current_pregnancy[uids] = self.day
        self.la_currently_in_labour[uids] = True
        self.women_in_labour.has[uids] = True
        mni.reset(uids, names=list(self.ps_labour_fields))
        mni.twins[uids] = P['ps_multiple_pregnancy'][uids]
        mni.an_placental_abruption[uids] = P['ps_placental_abruption'][uids]

        # The term of labour
        ga_days = self.day - P['date_of_last_pregnancy'][uids] + 14
        lim = p['list_limits_for_defining_term_status']
        state = np.select([(ga_days >= lim[0]) & (ga_days <= lim[1]), (ga_days >= lim[2]) & (ga_days <= lim[3]), (ga_days >= lim[4]) & (ga_days <= lim[5]),
                           ga_days >= lim[6]], ['term_labour', 'early_preterm_labour', 'late_preterm_labour', 'postterm_labour'], None)
        mni.labour_state[uids] = state
        for s, key in [('early_preterm_labour', 'early_preterm_labour'), ('late_preterm_labour', 'late_preterm_labour'), ('postterm_labour', 'post_term_labour')]:
            self.counter[key] += int((state == s).sum())

        # The baby's weight and size for gestational age
        ga = P['ps_gestational_age_in_weeks'][uids]
        loc = np.where(ga < 24, 1, (np.minimum(41, ga) - 24).astype(int))
        mean, sd = np.array(p['mean_birth_weights'])[loc], np.array(p['standard_deviation_birth_weights'])[loc]
        bw = mean + sd * self.rng_normal.rvs(uids)
        resid = self.u(uids) < p['residual_prob_of_macrosomia']
        mni.birth_weight[uids] = np.select([bw >= p['birth_weight_threshold_macrosomia'], (bw >= p['birth_weight_threshold_normal']) & resid,
                                            bw >= p['birth_weight_threshold_normal'], bw >= p['birth_weight_threshold_low'], bw >= p['birth_weight_threshold_very_low']],
                                           ['macrosomia', 'macrosomia', 'normal_birth_weight', 'low_birth_weight', 'very_low_birth_weight'], 'extremely_low_birth_weight')
        mni.birth_size[uids] = np.select([bw < scipy.stats.norm.ppf(0.1, loc=mean, scale=sd), bw > scipy.stats.norm.ppf(0.9, loc=mean, scale=sd)],
                                         ['small_for_gestational_age', 'large_for_gestational_age'], 'average_for_gestational_age')

        # Where she delivers: at home, a health centre or a hospital (a hospital for those admitted)
        hb = self.la_linear_models['probability_delivery_at_home'](self, uids)
        hc = self.la_linear_models['probability_delivery_health_centre'](self, uids)
        hp = p['probability_delivery_hospital']
        probs = np.column_stack([hb, hc, np.full(len(uids), hp)]) / (hb + hc + hp)[:, None]
        setting = np.array(['home_birth', 'health_centre', 'hospital'], dtype=object)[pick(self.u(uids), probs)]
        setting[admitted] = 'hospital'
        mni.delivery_setting[uids] = setting
        self.schedule(self.day, self.labour_at_home_event, uids[setting == 'home_birth'])
        kw = dict(topen=self.day, tclose=self.day + p['delivery_event_delay_window'], priority=0)
        self.sim.healthsystem.schedule(self.sba_hsi, uids[setting == 'health_centre'], level='1a', **kw)
        hosp = uids[setting == 'hospital']
        self.schedule_by_level(self.sba_hsi, hosp, np.array(['1b', '2'], dtype=object)[randint(self.u(hosp), 0, 2)], **kw)
        self.schedule(self.day + p['death_stillbirth_event_delay'], self.labour_death_and_still_birth_event, uids)
        self.schedule(self.day + p['birth_event_delay'], self.birth_and_postnatal_outcomes_event, uids)

    @property
    def ps_labour_fields(self):
        from tlo.methods.pregnancy_supervisor import LABOUR_DEFAULTS
        return LABOUR_DEFAULTS

    def labour_at_home_event(self, uids):
        """ TLO's LabourAtHomeEvent: complications of a home birth, and perhaps care seeking for them """
        p, P, mni = self.cp, self.props, self.mni
        uids = uids[self.alive(uids) & (mni.delivery_setting[uids] == 'home_birth')]
        for c in INTRAPARTUM:
            self.set_intrapartum_complications(uids, c)
        self.counter['obstructed_labour'] += int(self.la_obstructed_labour[uids].sum())
        self.progression_of_hypertensive_disorders(uids, 'ps')
        uids = uids[~mni.hsi_cant_run[uids]]
        htn = P['ps_htn_disorders']
        comp = self.la_obstructed_labour[uids] | (self.la_antepartum_haem[uids] != 0) | self.la_sepsis[uids] | (htn[uids] == htn.code('eclampsia')) \
            | ((htn[uids] == htn.code('severe_pre_eclamp')) & mni.new_onset_spe[uids]) | self.la_uterine_rupture[uids]
        uids = uids[comp]
        seek = self.chance(uids, p['prob_careseeking_for_complication'])
        s = uids[seek]
        mni.sought_care_for_complication[s] = True
        mni.sought_care_labour_phase[s] = 'intrapartum'
        self.sim.healthsystem.schedule(self.emergency_hsi, s, topen=self.day, tclose=self.day + p['hsi_event_standard_delay_window'], priority=0)
        mni.didnt_seek_care[uids[~seek]] = True

    def labour_death_and_still_birth_event(self, uids):
        """ TLO's LabourDeathAndStillBirthEvent (four days after onset): maternal death and intrapartum stillbirth """
        p, P, mni = self.cp, self.props, self.mni
        uids = uids[self.alive(uids)]
        causes = check_for_risk_of_death_from_cause_maternal(self, uids, timing='intrapartum')
        dead = causes != None # noqa: E711
        self.ps.maternal_deaths(uids[dead], causes[dead], delete=False)
        mni.death_in_labour[uids[dead]] = True
        sb = (P['ps_gestational_age_in_weeks'][uids] < 24) | self.predict('intrapartum_still_birth', uids)
        draw = self.u(uids)
        twins = P['ps_multiple_pregnancy'][uids]
        both = sb & (~twins | (draw < p['prob_both_twins_ip_still_birth']))
        one = sb & twins & (draw > p['prob_both_twins_ip_still_birth'])
        self.la_intrapartum_still_birth[uids[both]] = True
        P['ps_prev_stillbirth'][uids[both | one]] = True
        self.sim.contraception.end_pregnancy(uids[both])
        mni.single_twin_still_birth[uids[one]] = True
        gone = uids[mni.death_in_labour[uids] & self.la_intrapartum_still_birth[uids]]
        self.counter['intrapartum_stillbirth'] += int((self.la_intrapartum_still_birth[uids] | mni.single_twin_still_birth[uids]).sum())
        mni.has[gone] = False
        mni.didnt_seek_care[uids[mni.has[uids]]] = False
        s = uids[~dead]
        for name in ['la_maternal_hypertension_treatment', 'ac_iv_anti_htn_treatment', 'ac_mag_sulph_treatment', 'la_eclampsia_treatment', 'la_severe_pre_eclampsia_treatment']:
            P[name][s] = False

    def birth_and_postnatal_outcomes_event(self, uids):
        """ TLO's BirthAndPostnatalOutcomesEvent (five days after onset): birth (twice for twins), postpartum complications, and postnatal care """
        p, P, mni = self.cp, self.props, self.mni
        alive = self.alive(uids)
        sb = self.la_intrapartum_still_birth[uids]
        uids, alive, sb = uids[alive | ~sb], alive[alive | ~sb], sb[alive | ~sb]
        born = uids[~sb & ((alive & P['is_pregnant'][uids]) | (~alive & mni.death_in_labour[uids]))]
        if logger.isEnabledFor(logging.INFO):
            for u in born:
                logger.info(key='message', data=f'A Birth is now occurring, to mother {u}')
        first = self.sim.do_births(born)
        twins = mni.has[born] & P['ps_multiple_pregnancy'][born] & ~mni.single_twin_still_birth[born]
        second = self.sim.do_births(born[twins])
        self.sim.newbornoutcomes.link_twins(first[twins], second, born[twins])

        uids = uids[self.alive(uids)]
        still = uids[self.la_intrapartum_still_birth[uids]]
        self.further_on_birth_labour(still)
        self.ps.further_on_birth_pregnancy_supervisor(still)
        self.sim.postnatalsupervisor.further_on_birth_postnatal_supervisor(still)
        self.sim.careofwomenduringpregnancy.further_on_birth_care_of_women_in_pregnancy(still)

        self.la_is_postpartum[uids] = True
        self.la_date_most_recent_delivery[uids] = self.day
        for c in POSTPARTUM:
            self.set_postpartum_complications(uids, c)
        self.counter['sepsis_postnatal'] += int(self.la_sepsis_pp[uids].sum())
        self.counter['primary_postpartum_haemorrhage'] += int(self.la_postpartum_haem[uids].sum())
        self.progression_of_hypertensive_disorders(uids, 'pn')
        pn = P['pn_htn_disorders']
        comps = self.la_sepsis_pp[uids] | self.la_postpartum_haem[uids] | ((pn[uids] == pn.code('severe_pre_eclamp')) & mni.new_onset_spe[uids]) | (pn[uids] == pn.code('eclampsia'))
        prob = np.where(comps, p['prob_careseeking_for_complication_pn'],
                        self.la_linear_models['postnatal_check'](self, uids, mode_of_delivery=mni.mode_of_delivery[uids], delivery_setting=mni.delivery_setting[uids]))
        pnc = self.chance(uids, prob)
        early = np.zeros(len(uids), dtype=bool)
        early[pnc] = (pick(self.u(uids[pnc]), p['prob_timings_pnc']) == 0) | comps[pnc]
        e = uids[early]
        mni.will_receive_pnc[e] = 'early'
        self.schedule_pnc(e, self.day, self.day + 2)
        late = uids[pnc & ~early]
        mni.will_receive_pnc[late] = 'late'
        none = uids[~early]
        mni.didnt_seek_care[none] = True
        self.apply_risk_of_early_postpartum_death(none)

    def logging_event(self):
        p, P = self.cp, self.props
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        w = alive[self.sim.people.female[alive] & (age > p['min_reproductive_age']) & (age < p['max_reproductive_age'])]
        share = lambda x: x.sum() / len(w) * 100
        logger.info(key='women_data_debug', data={'hyst': share(self.la_has_had_hysterectomy[w]), 'labour': share(self.la_currently_in_labour[w]),
                                                  'pn': share(self.la_is_postpartum[w]), 'ip': share(self.sim.healthsystem.hs_is_inpatient[w])})


class HSI_Labour_ReceivesSkilledBirthAttendanceDuringLabour(MaternalHSI):
    """ Skilled birth attendance: prophylaxis, complications and their basic treatment, and referral for comprehensive care """
    TREATMENT_ID = 'DeliveryCare_Basic'
    FOOTPRINTS = [{'NormalDelivery': 1}, {'CompDelivery': 1}]

    def did_not_run(self, uids, info):
        self.never_ran(uids, info)
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'maternity_bed': self.module.cp['beddays_regular_delivery']})

    def run(self, uids, info):
        m = self.module
        p, P, mni = m.cp, m.props, m.mni
        keep = m.alive(uids)
        out = np.full(len(uids), -2)
        uids = uids[keep]
        home = uids[(mni.delivery_setting[uids] == 'home_birth') & mni.sought_care_for_complication[uids]]
        mni.delivery_setting[home] = 'health_centre'
        adm = P['ac_admitted_for_immediate_delivery']
        mni.referred_for_cs[uids[np.isin(adm[uids], adm.code(['caesarean_now', 'caesarean_future']))]] = True
        m.assessment_for_assisted_vaginal_delivery(self, uids[adm[uids] == adm.code('avd_now')], indication='spe_ec')
        mni.clean_birth_practices[uids[m.deliver(self, uids, name='birth_kit', cons=m.items['delivery_core'], opt_cons=m.items['delivery_optional'])]] = True
        self.add_equipment(uids, DELIVERY_EQUIPMENT | ({'Cardiotocography'} if self.merged_level == '2' else set()))
        m.prophylactic_labour_interventions(self, uids)
        m.assessment_and_treatment_of_severe_pre_eclampsia_mgso4(self, uids, 'ip')
        fresh = uids[~mni.sought_care_for_complication[uids]] # Those who sought care for a complication had their risks applied at home
        for c in INTRAPARTUM:
            m.set_intrapartum_complications(fresh, c)
        m.progression_of_hypertensive_disorders(fresh, 'ps')
        m.counter['obstructed_labour'] += int(m.la_obstructed_labour[fresh].sum())
        m.assessment_for_assisted_vaginal_delivery(self, uids, indication='ol')
        m.assessment_and_treatment_of_maternal_sepsis(self, uids, 'ip')
        m.assessment_and_treatment_of_hypertension(self, uids, 'ip')
        m.assessment_and_plan_for_antepartum_haemorrhage(self, uids)
        m.assessment_and_treatment_of_eclampsia(self, uids, 'ip')
        m.assessment_for_referral_uterine_rupture(self, uids)
        fresh = uids[~mni.sought_care_for_complication[uids]]
        m.active_management_of_the_third_stage_of_labour(self, fresh)

        # Caesarean section or assisted delivery for reasons not modelled
        rest = uids[~mni.referred_for_cs[uids] & (mni.mode_of_delivery[uids] != 'instrumental')]
        scar = m.la_previous_cs_delivery[rest] > 1
        mni.referred_for_cs[rest[scar]] = True
        mni.cs_indication[rest[scar]] = 'previous_scar'
        rest = rest[~scar]
        cs = m.chance(rest, p['residual_prob_caesarean'])
        mni.referred_for_cs[rest[cs]] = True
        mni.cs_indication[rest[cs]] = 'other'
        rest = rest[~cs]
        m.assessment_for_assisted_vaginal_delivery(self, rest[m.chance(rest, p['residual_prob_avd'])], indication='other')

        ok = m.deliver(self, fresh, name='neo_resus', q_param=m.quality(self, 'prob_hcw_avail_neo_resus'), cons=m.items['resuscitation'],
                       equipment={'Ambu bag, infant with mask', 'Resuscitator, manual, infant'})
        mni.neo_will_receive_resus_if_needed[fresh[ok]] = True
        refer = uids[mni.referred_for_cs[uids] | mni.referred_for_surgery[uids] | mni.referred_for_blood[uids]]
        m.schedule_by_level(m.cemonc['intrapartum'], refer, m.cemonc_level(self, refer), topen=m.day, tclose=m.day + 2, priority=0)
        htn = P['ps_htn_disorders']
        comp = m.la_sepsis[uids] | (m.la_antepartum_haem[uids] != 0) | m.la_obstructed_labour[uids] | m.la_uterine_rupture[uids] \
            | np.isin(htn[uids], htn.code(['eclampsia', 'severe_pre_eclamp']))
        out[keep] = np.where(comp, 1, -2) # CompDelivery for a complicated delivery
        return out

    def never_ran(self, uids, info):
        """ Those who couldn't be seen deliver at home (unless they came with a complication from home) """
        m = self.module
        uids = uids[~m.mni.sought_care_for_complication[uids]]
        m.mni.delivery_setting[uids] = 'home_birth'
        m.schedule(m.day, m.labour_at_home_event, uids)
        m.mni.hsi_cant_run[uids] = True


class HSI_Labour_ReceivesPostnatalCheck(MaternalHSI):
    """ The postnatal check of a mother: treatment of complications, then the risk of death (or comprehensive care first) """
    TREATMENT_ID = 'PostnatalCare_Maternal'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def did_not_run(self, uids, info):
        self.never_ran(uids, info)
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def run(self, uids, info):
        m = self.module
        p, P, mni = m.cp, m.props, m.mni
        uids = uids[m.alive(uids) & ~np.isnan(m.la_date_most_recent_delivery[uids])]
        if logger.isEnabledFor(logging.INFO):
            for u, s, n, t in zip(uids, mni.delivery_setting[uids], m.la_pn_checks_maternal[uids], mni.will_receive_pnc[uids]):
                logger.info(key='postnatal_check', data={'person_id': u, 'delivery_setting': str(s), 'visit_number': n, 'timing': t})
        m.la_pn_checks_maternal[uids] += 1
        mni.will_receive_pnc[uids] = 'none'
        m.assessment_and_treatment_of_eclampsia(self, uids, 'pp')
        m.assessment_and_treatment_of_pph_retained_placenta(self, uids)
        m.assessment_and_treatment_of_pph_uterine_atony(self, uids)
        m.assessment_and_treatment_of_maternal_sepsis(self, uids, 'pp')
        m.assessment_and_treatment_of_severe_pre_eclampsia_mgso4(self, uids, 'pp')
        m.assessment_and_treatment_of_hypertension(self, uids, 'pp')
        m.assessment_and_treatment_of_anaemia(self, uids[m.chance(uids, p['prob_intervention_delivered_anaemia_assessment_pnc'])])
        m.assessment_for_depression(self, uids)
        m.interventions_delivered_pre_discharge(self, uids)
        levels = m.cemonc_level(self, uids)
        refer = mni.referred_for_surgery[uids] | mni.referred_for_blood[uids]
        m.schedule_by_level(m.cemonc['postpartum'], uids[refer], levels[refer], topen=m.day, tclose=m.day + 1, priority=0)
        ward = ~refer & (m.la_sepsis_treatment[uids] | m.la_eclampsia_treatment[uids] | m.la_severe_pre_eclampsia_treatment[uids]
                         | m.la_maternal_hypertension_treatment[uids] | ((m.la_postpartum_haem_treatment[uids] & PPH_TREATMENT['manual_removal_placenta']) != 0))
        m.schedule_by_level(m.pn_ward_hsi, uids[ward], levels[ward], topen=m.day, tclose=m.day + 1, priority=0)
        m.apply_risk_of_early_postpartum_death(uids[~refer])

    def never_ran(self, uids, info):
        self.module.apply_risk_of_early_postpartum_death(uids)


class HSI_Labour_ReceivesComprehensiveEmergencyObstetricCare(MaternalHSI):
    """ Comprehensive emergency obstetric care: caesarean section, surgery for uterine rupture or haemorrhage, and blood """
    TREATMENT_ID = 'PostnatalCare_Comprehensive' # The default, as TLO (intrapartum care is DeliveryCare_Comprehensive)
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MajorSurg': 1}, {'Csection': 1}, {'InpatientDays': 1}]

    def did_not_run(self, uids, info):
        self.never_ran(uids, info)
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def __init__(self, module, timing):
        super().__init__(module)
        self.timing = timing
        self.TREATMENT_ID = 'DeliveryCare_Comprehensive' if timing == 'intrapartum' else 'PostnatalCare_Comprehensive'

    def run(self, uids, info):
        m = self.module
        p, P, mni = m.cp, m.props, m.mni
        out = np.full(len(uids), -2)
        ip = self.timing == 'intrapartum'
        if ip:
            cs = uids[mni.referred_for_cs[uids]]
            ok = m.deliver(self, cs, name='caesarean_section', q_param=m.quality(self, 'prob_hcw_avail_surg'), cons=m.items['caesarean_delivery_core'], opt_cons=m.items['caesarean_delivery_optional'])
            done = cs[ok | (mni.cs_indication[cs] == 'other')]
            if p['la_analysis_in_progress'] and p['cemonc_availability'] == 0:
                done = done[:0] # Blocked for the analysis
            self.add_equipment(done, equipment(self.hs, pkgs=['Major Surgery']))
            if logger.isEnabledFor(logging.INFO):
                log_props_row(logger, 'caesarean_delivery', m.sim, done)
                for u in done:
                    logger.info(key='cs_indications', data={'id': u, 'indication': mni.cs_indication[u]})
            mni.mode_of_delivery[done] = 'caesarean_section'
            mni.amtsl_given[done] = True
            m.la_previous_cs_delivery[done] += 1
            ur = uids[mni.referred_for_surgery[uids] & m.la_uterine_rupture[uids] & (mni.mode_of_delivery[uids] == 'caesarean_section')]
            repaired = m.chance(ur, p['success_rate_uterine_repair'])
            m.la_uterine_rupture_treatment[ur[repaired]] = True
            self.add_equipment(ur[~repaired], {'Hysterectomy set'})
            m.la_has_had_hysterectomy[ur[~repaired]] = True
        else:
            m.surgical_management_of_pph(self, uids[mni.referred_for_surgery[uids] & (m.la_postpartum_haem[uids] | P['pn_postpartum_haem_secondary'][uids])])
        m.blood_transfusion(self, uids[mni.referred_for_blood[uids]])
        if not ip:
            m.apply_risk_of_early_postpartum_death(uids)
        alive = uids[m.alive(uids)]
        m.schedule_by_level(m.pn_ward_hsi, alive, np.full(len(alive), self.merged_level, dtype=object), topen=m.day, tclose=m.day + 1, priority=0)
        no_surgery = ~m.la_uterine_rupture_treatment[uids] & ~m.la_has_had_hysterectomy[uids] & ((m.la_postpartum_haem_treatment[uids] & PPH_TREATMENT['surgery']) == 0)
        out[no_surgery] = 2
        if ip:
            out[mni.mode_of_delivery[uids] == 'caesarean_section'] = 1
        return out

    def never_ran(self, uids, info):
        if self.timing == 'postpartum':
            self.module.apply_risk_of_early_postpartum_death(uids)


class HSI_Labour_PostnatalWardInpatientCare(MaternalHSI):
    """ The days in hospital of a mother treated after birth """
    TREATMENT_ID = 'PostnatalCare_Maternal_Inpatient'
    FOOTPRINTS = [{}]

    def did_not_run(self, uids, info):
        return np.zeros(len(uids), dtype=bool) # Not tried again

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'maternity_bed': self.module.cp['beddays_extended_delivery']})

    def run(self, uids, info):
        return None
