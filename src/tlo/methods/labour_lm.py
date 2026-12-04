"""
The linear models of Labour (as TLO's `tlo.methods.labour_lm`): each gives the probability of an outcome (or, for
parity, a number) for the people given, from the module's current parameters (`m.cp`), the people's properties, and
external values per person (e.g. `mode_of_delivery`) from the mni.
"""
import numpy as np

from tlo.methods.pregnancy_helper_functions import alive_now

__all__ = ['predict_parity', 'predict_post_term_labour', 'predict_obstruction_cpd_ip', 'predict_sepsis_chorioamnionitis_ip',
           'predict_sepsis_endometritis_pp', 'predict_sepsis_skin_soft_tissue_pp', 'predict_sepsis_urinary_tract_pp', 'predict_sepsis_death',
           'predict_eclampsia_death', 'predict_severe_pre_eclamp_death', 'predict_placental_abruption_ip', 'predict_antepartum_haem_ip',
           'predict_antepartum_haem_death', 'predict_pph_uterine_atony_pp', 'predict_pph_retained_placenta_pp', 'predict_postpartum_haem_pp_death',
           'predict_uterine_rupture_ip', 'predict_uterine_rupture_death', 'predict_intrapartum_still_birth',
           'predict_probability_delivery_health_centre', 'predict_probability_delivery_at_home', 'predict_postnatal_check']


def base(m, uids, key):
    return np.full(len(uids), float(m.cp[key]))


def times(r, mask, rr):
    r[np.asarray(mask, dtype=bool)] *= rr
    return r


def not_none(m, name, uids):
    arr = m.props[name]
    return arr[uids] != arr.code('none')


def predict_post_term_labour(m, uids, **ext):
    bmi = m.props['li_bmi'][uids]
    r = base(m, uids, 'risk_post_term_labour')
    times(r, bmi == 4, m.cp['rr_potl_bmi_30_35'])
    return times(r, bmi == 5, m.cp['rr_potl_bmi_35+'])


def predict_parity(m, uids, **ext):
    """ Additive: the number of previous births, rounded, at least 0 """
    p, P = m.cp, m.props
    mar, wealth, ed = (P[k][uids] for k in ['li_mar_stat', 'li_wealth', 'li_ed_lev'])
    r = p['intercept_parity_lr2010'] + m.sim.demography.age_years[uids] * p['effect_age_parity_lr2010']
    for k in [2, 3]:
        r = r + (mar == k) * p[f'effect_mar_stat_{k}_parity_lr2010']
    for k in [1, 2, 3, 4]:
        r = r + (wealth == k) * p[f'effect_wealth_lev_{k}_parity_lr2010']
    for k in [2, 3]:
        r = r + (ed == k) * p[f'effect_edu_lev_{k}_parity_lr2010']
    r = r + ~P['li_urban'][uids] * p['effect_rural_parity_lr2010']
    return np.maximum(np.round(r), 0).astype(int)


def predict_obstruction_cpd_ip(m, uids, macrosomia=False, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_obstruction_cpd')
    if 'un_HAZ_category' in P:
        times(r, P['un_HAZ_category'][uids] != P['un_HAZ_category'].code('HAZ>=-2'), p['rr_obstruction_cpd_stunted_mother'])
    return times(r, macrosomia, p['rr_obstruction_foetal_macrosomia'])


def predict_sepsis_chorioamnionitis_ip(m, uids, received_abx_for_prom=False, received_clean_delivery=False, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_sepsis_chorioamnionitis')
    times(r, P['ps_premature_rupture_of_membranes'][uids], p['rr_sepsis_chorio_prom'])
    times(r, P['ac_received_abx_for_prom'][uids] | received_abx_for_prom, p['treatment_effect_maternal_chorio_abx_prom'])
    return times(r, received_clean_delivery, p['treatment_effect_maternal_infection_clean_delivery'])


def sepsis_pp(m, uids, key, rr_cs, mode_of_delivery=None, received_clean_delivery=False):
    r = base(m, uids, key)
    if rr_cs is not None:
        times(r, mode_of_delivery == 'caesarean_section', m.cp[rr_cs])
    return times(r, received_clean_delivery, m.cp['treatment_effect_maternal_infection_clean_delivery'])


def predict_sepsis_endometritis_pp(m, uids, mode_of_delivery=None, received_clean_delivery=False, **ext):
    return sepsis_pp(m, uids, 'prob_sepsis_endometritis', 'rr_sepsis_endometritis_post_cs', mode_of_delivery, received_clean_delivery)


def predict_sepsis_skin_soft_tissue_pp(m, uids, mode_of_delivery=None, received_clean_delivery=False, **ext):
    return sepsis_pp(m, uids, 'prob_sepsis_skin_soft_tissue', 'rr_sepsis_sst_post_cs', mode_of_delivery, received_clean_delivery)


def predict_sepsis_urinary_tract_pp(m, uids, received_clean_delivery=False, **ext):
    return sepsis_pp(m, uids, 'prob_sepsis_urinary_tract', None, received_clean_delivery=received_clean_delivery)


def predict_sepsis_death(m, uids, **ext):
    return times(base(m, uids, 'cfr_pp_sepsis'), m.props['la_sepsis_treatment'][uids], m.cp['sepsis_treatment_effect_md'])


def predict_eclampsia_death(m, uids, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'cfr_eclampsia')
    times(r, P['la_eclampsia_treatment'][uids] | P['ac_mag_sulph_treatment'][uids], p['eclampsia_treatment_effect_md'])
    return times(r, P['la_maternal_hypertension_treatment'][uids] | P['ac_iv_anti_htn_treatment'][uids], p['anti_htns_treatment_effect_md'])


def predict_severe_pre_eclamp_death(m, uids, **ext):
    P = m.props
    return times(base(m, uids, 'cfr_severe_pre_eclamp'), P['la_maternal_hypertension_treatment'][uids] | P['ac_iv_anti_htn_treatment'][uids],
                 m.cp['anti_htns_treatment_effect_md'])


def predict_placental_abruption_ip(m, uids, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_placental_abruption_during_labour')
    times(r, P['la_previous_cs_delivery'][uids] > 0, p['rr_placental_abruption_previous_cs'])
    return times(r, not_none(m, 'ps_htn_disorders', uids), p['rr_placental_abruption_hypertension'])


def predict_antepartum_haem_ip(m, uids, **ext):
    """ Additive: no bleeding without placenta praevia or abruption """
    p, P = m.cp, m.props
    return P['ps_placenta_praevia'][uids] * p['prob_aph_placenta_praevia_labour'] + \
        (P['ps_placental_abruption'][uids] | P['la_placental_abruption'][uids]) * p['prob_aph_placental_abruption_labour']


def predict_antepartum_haem_death(m, uids, received_blood_transfusion=False, mode_of_delivery=None, **ext):
    p = m.cp
    r = times(base(m, uids, 'cfr_aph'), received_blood_transfusion, p['aph_bt_treatment_effect_md'])
    return times(r, mode_of_delivery == 'caesarean_section', p['aph_cs_treatment_effect_md'])


def predict_pph_uterine_atony_pp(m, uids, amtsl_given=False, macrosomia=False, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'prob_pph_uterine_atony'), amtsl_given, p['treatment_effect_amtsl'])
    htn = not_none(m, 'pn_htn_disorders', uids)
    times(r, htn, p['rr_pph_ua_hypertension'])
    if 'nc_hypertension' in P:
        times(r, ~htn & P['nc_hypertension'][uids], p['rr_pph_ua_hypertension'])
    times(r, P['ps_multiple_pregnancy'][uids], p['rr_pph_ua_multiple_pregnancy'])
    times(r, P['la_placental_abruption'][uids] | P['ps_placental_abruption'][uids], p['rr_pph_ua_placental_abruption'])
    return times(r, macrosomia, p['rr_pph_ua_macrosomia'])


def predict_pph_retained_placenta_pp(m, uids, amtsl_given=False, **ext):
    return times(base(m, uids, 'prob_pph_retained_placenta'), amtsl_given, m.cp['treatment_effect_amtsl'])


def predict_postpartum_haem_pp_death(m, uids, received_blood_transfusion=False, **ext):
    p = m.cp
    surgery = (m.props['la_postpartum_haem_treatment'][uids] & 6) != 0 # Surgery or hysterectomy
    r = times(base(m, uids, 'cfr_pp_pph'), surgery, p['pph_treatment_effect_surg_md'])
    return times(r, received_blood_transfusion, p['pph_bt_treatment_effect_md'])


def predict_uterine_rupture_ip(m, uids, **ext):
    p, P = m.cp, m.props
    parity = P['la_parity'][uids]
    r = base(m, uids, 'prob_uterine_rupture')
    times(r, parity == 2, p['rr_ur_parity_2'])
    times(r, (parity > 2) & (parity < 5), p['rr_ur_parity_3_or_4'])
    times(r, parity >= 5, p['rr_ur_parity_5+'])
    times(r, P['la_previous_cs_delivery'][uids] > 0, p['rr_ur_prev_cs'])
    return times(r, P['la_obstructed_labour'][uids], p['rr_ur_obstructed_labour'])


def predict_uterine_rupture_death(m, uids, received_blood_transfusion=False, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'cfr_uterine_rupture'), P['la_uterine_rupture_treatment'][uids] | P['la_has_had_hysterectomy'][uids], p['ur_repair_treatment_effect_md'])
    return times(r, received_blood_transfusion, p['ur_treatment_effect_bt_md'])


def predict_intrapartum_still_birth(m, uids, mode_of_delivery=None, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_ip_still_birth')
    times(r, ~alive_now(m.sim, uids), p['rr_still_birth_maternal_death'])
    times(r, P['la_uterine_rupture'][uids], p['rr_still_birth_ur'])
    times(r, P['la_obstructed_labour'][uids], p['rr_still_birth_ol'])
    times(r, not_none(m, 'la_antepartum_haem', uids), p['rr_still_birth_aph'])
    times(r, not_none(m, 'ps_antepartum_haemorrhage', uids), p['rr_still_birth_aph'])
    times(r, not_none(m, 'ps_htn_disorders', uids), p['rr_still_birth_hypertension'])
    times(r, P['la_sepsis'][uids] | P['ps_chorioamnionitis'][uids], p['rr_still_birth_sepsis'])
    times(r, P['ps_multiple_pregnancy'][uids], p['rr_still_birth_multiple_pregnancy'])
    times(r, mode_of_delivery == 'caesarean_section', p['treatment_effect_cs_still_birth'])
    return times(r, mode_of_delivery == 'instrumental', p['treatment_effect_avd_still_birth'])


def by_age(r, age, prefix, p, ranges):
    for lo, hi in ranges:
        times(r, (age >= lo) & (age <= hi), p[f'{prefix}_{lo}_{hi}'])


AGES = [(20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49)]


def predict_probability_delivery_health_centre(m, uids, **ext):
    """ Logistic """
    p, P = m.cp, m.props
    r = base(m, uids, 'odds_deliver_in_health_centre')
    by_age(r, m.sim.demography.age_years[uids], 'rrr_hc_delivery_age', p, AGES)
    wealth = P['li_wealth'][uids]
    for k in [1, 2, 3, 4]:
        times(r, wealth == k, p[f'rrr_hc_delivery_wealth_{k}'])
    parity = P['la_parity'][uids]
    times(r, (parity > 2) & (parity < 5), p['rrr_hc_delivery_parity_3_to_4'])
    times(r, parity > 4, p['rrr_hc_delivery_parity_>4'])
    times(r, ~P['li_urban'][uids], p['rrr_hc_delivery_rural'])
    times(r, P['li_mar_stat'][uids] == 2, p['rrr_hc_delivery_married'])
    return r / (1 + r)


def predict_probability_delivery_at_home(m, uids, **ext):
    """ Logistic """
    p, P = m.cp, m.props
    r = base(m, uids, 'odds_deliver_at_home')
    by_age(r, m.sim.demography.age_years[uids], 'rrr_hb_delivery_age', p, AGES)
    times(r, ~P['li_urban'][uids], p['rrr_hb_delivery_rural'])
    parity = P['la_parity'][uids]
    times(r, (parity > 2) & (parity < 5), p['rrr_hb_delivery_parity_3_to_4'])
    times(r, parity > 4, p['rrr_hb_delivery_parity_>4'])
    ed = P['li_ed_lev'][uids]
    times(r, ed == 2, p['rrr_hb_delivery_primary_education'])
    times(r, ed == 3, p['rrr_hb_delivery_secondary_education'])
    wealth = P['li_wealth'][uids]
    for k in [1, 2, 3, 4]:
        times(r, wealth == k, p[f'rrr_hb_delivery_wealth_{k}'])
    times(r, P['li_mar_stat'][uids] == 3, p['rrr_hb_delivery_married'])
    return r / (1 + r)


def predict_postnatal_check(m, uids, mode_of_delivery=None, delivery_setting=None, **ext):
    """ Logistic """
    p, P = m.cp, m.props
    r = base(m, uids, 'odds_will_attend_pnc')
    age = m.sim.demography.age_years[uids]
    times(r, (age > 29) & (age < 36), p['or_pnc_age_30_35'])
    times(r, age >= 36, p['or_pnc_age_>35'])
    times(r, ~P['li_urban'][uids], p['or_pnc_rural'])
    times(r, P['li_wealth'][uids] == 1, p['or_pnc_wealth_level_1'])
    times(r, P['la_parity'][uids] > 4, p['or_pnc_parity_>4'])
    times(r, P['ac_total_anc_visits_current_pregnancy'][uids] > 3, p['or_pnc_anc4+'])
    times(r, np.asarray(mode_of_delivery) == 'caesarean_section', p['or_pnc_caesarean_delivery'])
    setting = np.asarray(delivery_setting, dtype=object)
    times(r, (setting == 'health_centre') | (setting == 'hospital'), p['or_pnc_facility_delivery'])
    return r / (1 + r)
