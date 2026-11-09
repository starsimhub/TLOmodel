import pandas as pd


def _predict(self, df, intercept, *effects):
    """Returns (as a series indexed as `df`, which holds a single individual) the parameter `intercept` multiplied by
    the parameter `effect` for each `(applies, effect)` of `effects` for which `applies` is True"""
    params = self.parameters
    result = params[intercept]
    for applies, effect in effects:
        if applies:
            result *= params[effect]
    return pd.Series(data=[result], index=df.index)


def predict_early_onset_neonatal_sepsis(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing early onset neonatal sepsis.
    Risk increased by the presence of maternal chorioamnionitis, PROM, or prematurity. Risk decreased by clean birth
    practices, early initiation of breastfeeding and antibiotic therapy for PROM
    """
    person = df.iloc[0]
    return _predict(self, df, 'prob_early_onset_neonatal_sepsis_day_0',
                    (externals['maternal_chorioamnionitis'], 'rr_eons_maternal_chorio'),
                    (person['ps_premature_rupture_of_membranes'], 'rr_eons_maternal_prom'),
                    (person['nb_early_preterm'] or person['nb_late_preterm'], 'rr_eons_preterm_neonate'),
                    (person['nb_clean_birth'], 'treatment_effect_clean_birth'),
                    (person['nb_early_init_breastfeeding'], 'treatment_effect_early_init_bf'),
                    (externals['received_abx_for_prom'], 'treatment_effect_abx_prom'))


def predict_encephalopathy(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing neonatal encephalopathy
    Risk increased by the presence of neonatal sepsis, maternal obstructed labour, maternal uterine rupture, or
    maternal antepartum haemorrhage
    """
    person = df.iloc[0]
    at = self.module.sim.population.props.at
    mother_id = person['mother_id']
    return _predict(self, df, 'prob_encephalopathy',
                    (person['nb_early_onset_neonatal_sepsis'], 'rr_enceph_neonatal_sepsis'),
                    (at[mother_id, 'la_obstructed_labour'], 'rr_enceph_obstructed_labour'),
                    (at[mother_id, 'la_uterine_rupture'] or (at[mother_id, 'la_antepartum_haem'] != 'none') or
                     (at[mother_id, 'ps_antepartum_haemorrhage'] != 'none'), 'rr_enceph_acute_hypoxic_event'))


def predict_rds_preterm(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing preterm respiratory distress
    syndrome.  Risk increased by the presence maternal gestational diabetes and diabetes mellitus. Risk decreased by
    steroid treatment
    """
    person = df.iloc[0]
    main_df, mother_id = self.module.sim.population.props, person['mother_id']
    return _predict(self, df, 'prob_respiratory_distress_preterm',
                    (person['nb_early_preterm'], 'rr_rds_early_preterm'),
                    (main_df.at[mother_id, 'ps_gest_diab'] != 'none', 'rr_rds_maternal_gestational_diab'),
                    (externals['received_corticosteroids'], 'treatment_effect_steroid_preterm'),
                    ('CardioMetabolicDisorders' in self.module.sim.modules and main_df.at[mother_id, 'nc_diabetes'],
                     'rr_rds_maternal_diabetes_mellitus'))


def predict_preterm_birth_other_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to prematurity (other causes)
    syndrome.  Risk increased by in early preterm neonates and decreased following kangaroo mother care
    """
    person = df.iloc[0]
    return _predict(self, df, 'cfr_preterm_birth', (person['nb_early_preterm'], 'rr_preterm_death_early_preterm'),
                    (person['nb_kangaroo_mother_care'], 'treatment_effect_kmc'))


def predict_not_breathing_at_birth_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to not breathing at birth.
    Risk decreased by neonatal resuscitation
    """
    return _predict(self, df, 'cfr_failed_to_transition',
                    (df.iloc[0]['nb_received_neonatal_resus'], 'treatment_effect_resuscitation'))


def predict_enceph_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to neonatal encephalopathy
    Risk decreased by neonatal resuscitation and increased in severe cases.
    """
    person = df.iloc[0]
    return _predict(self, df, 'cfr_enceph',
                    (person['nb_encephalopathy'] == 'severe_enceph', 'cfr_multiplier_severe_enceph'),
                    (person['nb_received_neonatal_resus'], 'treatment_effect_resuscitation'))


def predict_neonatal_sepsis_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to neonatal sepsis.
    Risk decreased by treatment (either just antibiotics or full supportive care)
    """
    person = df.iloc[0]
    return _predict(self, df, 'cfr_early_onset_sepsis',
                    (person['nb_inj_abx_neonatal_sepsis'], 'treatment_effect_inj_abx_sep'),
                    (person['nb_supp_care_neonatal_sepsis'], 'treatment_effect_supp_care_sep'))


def predict_respiratory_distress_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to preterm respiratory
    distress. Risk decreased by neonatal resuscitation
    """
    return _predict(self, df, 'cfr_respiratory_distress_syndrome',
                    (df.iloc[0]['nb_received_neonatal_resus'], 'treatment_effect_resuscitation_preterm'))
