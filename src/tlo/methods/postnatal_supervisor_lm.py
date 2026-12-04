"""
The linear models of PostnatalSupervisor (as TLO's `tlo.methods.postnatal_supervisor_lm`): the probability of each
outcome for the mothers or newborns given, from the module's current parameters (`m.cp`) and their properties.
"""
import numpy as np


__all__ = ['predict_obstetric_fistula', 'predict_secondary_postpartum_haem', 'predict_sepsis_endometritis_late_postpartum',
           'predict_sepsis_sst_late_postpartum', 'predict_gest_htn_pn', 'predict_pre_eclampsia_pn', 'predict_anaemia_after_pregnancy',
           'predict_early_onset_neonatal_sepsis_week_1', 'predict_late_onset_neonatal_sepsis', 'predict_care_seeking_for_fistula_repair']


def times(r, mask, rr):
    r[np.asarray(mask, dtype=bool)] *= rr
    return r


def base(m, uids, key):
    return np.full(len(uids), float(m.cp[key]))


def predict_obstetric_fistula(m, uids, **ext):
    return times(base(m, uids, 'prob_obstetric_fistula'), m.props['la_obstructed_labour'][uids], m.cp['rr_obstetric_fistula_obstructed_labour'])


def predict_secondary_postpartum_haem(m, uids, endometritis=False, **ext):
    return times(base(m, uids, 'prob_secondary_pph'), endometritis, m.cp['rr_secondary_pph_endometritis'])


def predict_sepsis_endometritis_late_postpartum(m, uids, mode_of_delivery=None, **ext):
    return times(base(m, uids, 'prob_late_sepsis_endometritis'), np.asarray(mode_of_delivery) == 'caesarean_section', m.cp['rr_sepsis_endometritis_post_cs'])


def predict_sepsis_sst_late_postpartum(m, uids, mode_of_delivery=None, **ext):
    return times(base(m, uids, 'prob_late_sepsis_skin_soft_tissue'), np.asarray(mode_of_delivery) == 'caesarean_section', m.cp['rr_sepsis_sst_post_cs'])


def obese(m, uids):
    return m.props['li_bmi'][uids] > m.cp['bmi_obesity']


def predict_gest_htn_pn(m, uids, **ext):
    return times(base(m, uids, 'weekly_prob_gest_htn_pn'), obese(m, uids), m.cp['rr_gest_htn_obesity'])


def predict_pre_eclampsia_pn(m, uids, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'weekly_prob_pre_eclampsia_pn'), obese(m, uids), p['rr_gest_htn_obesity']) # TLO bug (kept to match TLO): the relative risk of gestational hypertension; fix: rr_pre_eclampsia_obesity
    if 'nc_hypertension' in P:
        times(r, P['nc_hypertension'][uids], p['rr_pre_eclampsia_chronic_htn'])
        times(r, P['nc_diabetes'][uids], p['rr_pre_eclampsia_diabetes_mellitus'])
    return r


def predict_anaemia_after_pregnancy(m, uids, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'baseline_prob_anaemia_per_week'), P['la_iron_folic_acid_postnatal'][uids], p['treatment_effect_iron_folic_acid_anaemia'])
    if m.other('hiv') is not None:
        times(r, P['hv_inf'][uids] & (P['hv_art'][uids] != P['hv_art'].code('not')), p['rr_anaemia_hiv_no_art']) # TLO bug (kept to match TLO): those on ART, not off it; fix: hv_art == 'not'
    if 'ma_is_infected' in P:
        times(r, P['ma_is_infected'][uids], p['rr_anaemia_maternal_malaria'])
    return r


def predict_early_onset_neonatal_sepsis_week_1(m, uids, maternal_chorioamnionitis=False, maternal_prom=False, received_abx_for_prom=False, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_early_onset_neonatal_sepsis_week_1')
    times(r, maternal_chorioamnionitis, p['rr_eons_maternal_chorio'])
    times(r, maternal_prom, p['rr_eons_maternal_prom'])
    times(r, P['nb_early_preterm'][uids], p['rr_eons_preterm_neonate'])
    times(r, P['nb_late_preterm'][uids], p['rr_eons_preterm_neonate'])
    times(r, received_abx_for_prom, p['treatment_effect_abx_prom'])
    times(r, P['nb_clean_birth'][uids], p['treatment_effect_clean_birth'])
    return times(r, P['nb_early_init_breastfeeding'][uids], p['treatment_effect_early_init_bf'])


def predict_late_onset_neonatal_sepsis(m, uids, **ext):
    return times(base(m, uids, 'prob_late_onset_neonatal_sepsis'), m.props['nb_early_init_breastfeeding'][uids], m.cp['treatment_effect_early_init_bf'])


def predict_care_seeking_for_fistula_repair(m, uids, **ext):
    """ Logistic """
    p = m.cp
    age = m.sim.demography.age_years[uids]
    r = times(base(m, uids, 'odds_care_seeking_fistula_repair'), (age >= 14) & (age <= 20), p['aor_cs_fistula_age_15_19'])
    times(r, m.props['li_ed_lev'][uids] == 1, p['aor_cs_fistula_age_lowest_education'])
    return r / (1 + r)
