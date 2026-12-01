"""
The linear models of PregnancySupervisor (as TLO's `tlo.methods.pregnancy_supervisor_lm`): each gives the probability
of an outcome for the people given, from the module's current parameters (`m.cp`) and the people's properties.
"""
import numpy as np


__all__ = ['preterm_labour', 'placenta_praevia', 'antepartum_haem', 'ectopic_pregnancy_death', 'induced_abortion_death',
           'spontaneous_abortion', 'spontaneous_abortion_death', 'maternal_anaemia', 'gest_diab', 'gest_htn', 'pre_eclampsia',
           'placental_abruption', 'antenatal_stillbirth', 'early_initiation_anc4', 'by_gestation']


def by_gestation(m, uids, key, weeks):
    """ The intercept by gestational age: each of `weeks` has its value of the list parameter `key`, others 1 """
    ga = m.props['ps_gestational_age_in_weeks'][uids]
    out = np.ones(len(uids))
    for w, v in zip(weeks, m.cp[key]):
        out[ga == w] *= v
    return out


def is_(m, name, uids, label):
    arr = m.props[name]
    return arr[uids] == arr.code(label)


def preterm_labour(m, uids, **ext):
    p, P = m.cp, m.props
    r = by_gestation(m, uids, 'baseline_prob_early_labour_onset', [22, 27, 31, 35])
    r[P['ps_premature_rupture_of_membranes'][uids]] *= p['rr_preterm_labour_post_prom']
    r[~is_(m, 'ps_anaemia_in_pregnancy', uids, 'none')] *= p['rr_preterm_labour_anaemia']
    r[P['ps_multiple_pregnancy'][uids]] *= p['rr_preterm_labour_multiple_pregnancy']
    if 'ma_is_infected' in P:
        r[P['ma_is_infected'][uids]] *= p['rr_preterm_labour_malaria']
    return r


def placenta_praevia(m, uids, **ext):
    r = np.full(len(uids), float(m.cp['prob_placenta_praevia']))
    r[m.props['la_previous_cs_delivery'][uids] > 0] *= m.cp['rr_placenta_praevia_previous_cs']
    return r


def antepartum_haem(m, uids, **ext):
    """ Additive: no bleeding without placenta praevia or abruption """
    P = m.props
    return P['ps_placenta_praevia'][uids] * m.cp['prob_aph_placenta_praevia'] + P['ps_placental_abruption'][uids] * m.cp['prob_aph_placental_abruption']


def ectopic_pregnancy_death(m, uids, **ext):
    return np.where(m.props['ac_ectopic_pregnancy_treated'][uids], m.cp['prob_ectopic_pregnancy_death'] * m.cp['treatment_effect_ectopic_pregnancy_treatment'],
                    m.cp['prob_ectopic_pregnancy_death'])


def induced_abortion_death(m, uids, **ext):
    return np.where(m.props['ac_received_post_abortion_care'][uids], m.cp['prob_induced_abortion_death'] * m.cp['treatment_effect_post_abortion_care'],
                    m.cp['prob_induced_abortion_death'])


def spontaneous_abortion(m, uids, **ext):
    p, P = m.cp, m.props
    r = by_gestation(m, uids, 'prob_spontaneous_abortion_per_month', [4, 8, 13, 17, 22])
    age = m.sim.demography.age_years[uids]
    r[P['ps_prev_spont_abortion'][uids]] *= p['rr_spont_abortion_prev_sa']
    r[(age > 29) & (age < 35)] *= p['rr_spont_abortion_age_31_34']
    r[age > 34] *= p['rr_spont_abortion_age_35']
    return r


def spontaneous_abortion_death(m, uids, **ext):
    return np.where(m.props['ac_received_post_abortion_care'][uids], m.cp['prob_spontaneous_abortion_death'] * m.cp['treatment_effect_post_abortion_care'],
                    m.cp['prob_spontaneous_abortion_death'])


def maternal_anaemia(m, uids, **ext):
    p, P = m.cp, m.props
    r = np.full(len(uids), float(p['baseline_prob_anaemia_per_month']))
    r[P['ac_receiving_iron_folic_acid'][uids]] *= p['treatment_effect_iron_folic_acid_anaemia']
    if 'ma_is_infected' in P:
        r[P['ma_is_infected'][uids]] *= p['rr_anaemia_maternal_malaria']
    if m.other('hiv') is not None:
        # TLO bug (kept to match TLO): HIV on ART (not untreated) raises the risk, by malaria's relative risk; fix: hv_art == 'not', rr_anaemia_hiv_no_art
        r[P['hv_inf'][uids] & ~is_(m, 'hv_art', uids, 'not')] *= p['rr_anaemia_maternal_malaria']
    return r


def obese(m, uids):
    return m.props['li_bmi'][uids] > 3


def gest_diab(m, uids, **ext):
    r = np.full(len(uids), float(m.cp['prob_gest_diab_per_month']))
    r[obese(m, uids)] *= m.cp['rr_gest_diab_obesity']
    return r


def gest_htn(m, uids, **ext):
    p = m.cp
    r = np.full(len(uids), float(p['prob_gest_htn_per_month']))
    r[m.props['ac_receiving_calcium_supplements'][uids]] *= p['treatment_effect_gest_htn_calcium']
    r[obese(m, uids)] *= p['rr_gest_htn_obesity']
    return r


def pre_eclampsia(m, uids, **ext):
    p, P = m.cp, m.props
    r = np.full(len(uids), float(p['prob_pre_eclampsia_per_month']))
    r[P['ac_receiving_calcium_supplements'][uids]] *= p['treatment_effect_calcium_pre_eclamp']
    r[obese(m, uids)] *= p['rr_pre_eclampsia_obesity']
    r[P['ps_multiple_pregnancy'][uids]] *= p['rr_pre_eclampsia_multiple_pregnancy']
    if 'nc_hypertension' in P:
        r[P['nc_hypertension'][uids]] *= p['rr_pre_eclampsia_chronic_htn']
        r[P['nc_diabetes'][uids]] *= p['rr_pre_eclampsia_diabetes_mellitus']
    return r


def placental_abruption(m, uids, **ext):
    p, P = m.cp, m.props
    r = np.full(len(uids), float(p['prob_placental_abruption_per_month']))
    r[P['la_previous_cs_delivery'][uids] > 0] *= p['rr_placental_abruption_previous_cs']
    r[~is_(m, 'ps_htn_disorders', uids, 'none')] *= p['rr_placental_abruption_hypertension']
    return r


def antenatal_stillbirth(m, uids, **ext):
    p, P = m.cp, m.props
    r = np.full(len(uids), float(p['prob_still_birth_per_month']))
    ga = P['ps_gestational_age_in_weeks'][uids]
    r[P['ac_receiving_bep_supplements'][uids]] *= p['treatment_effect_still_birth_food_sups']
    r[ga == 41] *= p['rr_still_birth_ga_41']
    r[ga == 42] *= p['rr_still_birth_ga_42']
    r[ga > 42] *= p['rr_still_birth_ga_>42']
    for label, rr in [('mild_pre_eclamp', 'pre_eclampsia'), ('severe_pre_eclamp', 'pre_eclampsia'), ('gest_htn', 'gest_htn'), ('severe_gest_htn', 'gest_htn')]:
        r[is_(m, 'ps_htn_disorders', uids, label)] *= p[f'rr_still_birth_{rr}'] # TLO's model has no effect of eclampsia
    r[~is_(m, 'ps_antepartum_haemorrhage', uids, 'none')] *= p['rr_still_birth_aph']
    r[P['ps_chorioamnionitis'][uids]] *= p['rr_still_birth_chorio']
    r[is_(m, 'ps_gest_diab', uids, 'controlled') & ~is_(m, 'ac_gest_diab_on_treatment', uids, 'none')] *= p['rr_still_birth_gest_diab'] * p['treatment_effect_gdm_case_management']
    r[P['ps_syphilis'][uids]] *= p['rr_still_birth_maternal_syphilis']
    if 'ma_is_infected' in P:
        r[P['ma_is_infected'][uids]] *= p['rr_still_birth_maternal_malaria']
    if 'nc_hypertension' in P:
        r[P['nc_hypertension'][uids]] *= p['rr_still_birth_chronic_htn']
        r[P['nc_diabetes'][uids]] *= p['rr_still_birth_diab_mellitus']
    return r


def early_initiation_anc4(m, uids, year=None, **ext):
    """ Logistic: the odds of four or more ANC visits, the first by month 4, as a probability """
    p, P = m.cp, m.props
    age = m.sim.demography.age_years[uids]
    r = np.full(len(uids), float(p['odds_early_init_anc4']))
    for lo, hi in [(20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49)]:
        r[(age >= lo) & (age <= hi)] *= p[f'aor_early_anc4_{lo}_{hi}']
    r *= p['aor_early_anc4_2010'] if (year or m.date.year) < 2015 else p['aor_early_anc4_2015']
    parity = P['la_parity'][uids]
    r[(parity > 1) & (parity < 4)] *= p['aor_early_anc4_parity_2_3']
    r[(parity > 3) & (parity < 6)] *= p['aor_early_anc4_parity_4_5']
    r[parity > 5] *= p['aor_early_anc4_parity_6+']
    r[P['li_ed_lev'][uids] == 3] *= p['aor_early_anc4_secondary_edu'] # TLO's model has no effect of tertiary education
    r[P['li_wealth'][uids] == 1] *= p['aor_early_anc4_richest_wealth']
    return r / (1 + r)
