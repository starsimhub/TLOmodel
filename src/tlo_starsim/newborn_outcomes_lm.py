"""
The linear models of NewbornOutcomes (as TLO's `tlo.methods.newborn_outcomes_lm`): the probability of each outcome
for the newborns given, from the module's current parameters (`m.cp`), their properties and their mothers'.
"""
import numpy as np

__all__ = ['predict_early_onset_neonatal_sepsis', 'predict_encephalopathy', 'predict_rds_preterm', 'predict_preterm_birth_other_death',
           'predict_not_breathing_at_birth_death', 'predict_enceph_death', 'predict_neonatal_sepsis_death', 'predict_respiratory_distress_death']


def times(r, mask, rr):
    r[np.asarray(mask, dtype=bool)] *= rr
    return r


def base(m, uids, key):
    return np.full(len(uids), float(m.cp[key]))


def mothers(m, uids):
    return np.abs(m.sim.demography.mother_id[uids])


def predict_early_onset_neonatal_sepsis(m, uids, maternal_chorioamnionitis=False, received_abx_for_prom=False, **ext):
    p, P = m.cp, m.props
    r = base(m, uids, 'prob_early_onset_neonatal_sepsis_day_0')
    times(r, maternal_chorioamnionitis, p['rr_eons_maternal_chorio'])
    times(r, P['ps_premature_rupture_of_membranes'][uids], p['rr_eons_maternal_prom']) # TLO bug (kept to match TLO): the newborn's own (always False) PROM, not the mother's; fix: the mother's
    times(r, P['nb_early_preterm'][uids] | P['nb_late_preterm'][uids], p['rr_eons_preterm_neonate'])
    times(r, P['nb_clean_birth'][uids], p['treatment_effect_clean_birth'])
    times(r, P['nb_early_init_breastfeeding'][uids], p['treatment_effect_early_init_bf'])
    return times(r, received_abx_for_prom, p['treatment_effect_abx_prom'])


def predict_encephalopathy(m, uids, **ext):
    p, P = m.cp, m.props
    mo = mothers(m, uids)
    r = times(base(m, uids, 'prob_encephalopathy'), P['nb_early_onset_neonatal_sepsis'][uids], p['rr_enceph_neonatal_sepsis'])
    times(r, P['la_obstructed_labour'][mo], p['rr_enceph_obstructed_labour'])
    hypoxic = P['la_uterine_rupture'][mo] | (P['la_antepartum_haem'][mo] != 0) | (P['ps_antepartum_haemorrhage'][mo] != 0)
    return times(r, hypoxic, p['rr_enceph_acute_hypoxic_event'])


def predict_rds_preterm(m, uids, received_corticosteroids=False, **ext):
    p, P = m.cp, m.props
    mo = mothers(m, uids)
    r = times(base(m, uids, 'prob_respiratory_distress_preterm'), P['nb_early_preterm'][uids], p['rr_rds_early_preterm'])
    times(r, P['ps_gest_diab'][mo] != 0, p['rr_rds_maternal_gestational_diab'])
    times(r, received_corticosteroids, p['treatment_effect_steroid_preterm'])
    if 'nc_diabetes' in P:
        times(r, P['nc_diabetes'][mo], p['rr_rds_maternal_diabetes_mellitus'])
    return r


def predict_preterm_birth_other_death(m, uids, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'cfr_preterm_birth'), P['nb_early_preterm'][uids], p['rr_preterm_death_early_preterm'])
    return times(r, P['nb_kangaroo_mother_care'][uids], p['treatment_effect_kmc'])


def predict_not_breathing_at_birth_death(m, uids, **ext):
    return times(base(m, uids, 'cfr_failed_to_transition'), m.props['nb_received_neonatal_resus'][uids], m.cp['treatment_effect_resuscitation'])


def predict_enceph_death(m, uids, **ext):
    p, P = m.cp, m.props
    enc = P['nb_encephalopathy']
    r = times(base(m, uids, 'cfr_enceph'), enc[uids] == enc.code('severe_enceph'), p['cfr_multiplier_severe_enceph'])
    return times(r, P['nb_received_neonatal_resus'][uids], p['treatment_effect_resuscitation'])


def predict_neonatal_sepsis_death(m, uids, **ext):
    p, P = m.cp, m.props
    r = times(base(m, uids, 'cfr_early_onset_sepsis'), P['nb_inj_abx_neonatal_sepsis'][uids], p['treatment_effect_inj_abx_sep'])
    return times(r, P['nb_supp_care_neonatal_sepsis'][uids], p['treatment_effect_supp_care_sep'])


def predict_respiratory_distress_death(m, uids, **ext):
    return times(base(m, uids, 'cfr_respiratory_distress_syndrome'), m.props['nb_received_neonatal_resus'][uids], m.cp['treatment_effect_resuscitation_preterm'])
