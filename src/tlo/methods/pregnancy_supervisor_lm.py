import numpy as np
import pandas as pd


def _abortion_death(self, df, intercept):
    """Returns the probability of death (the parameter `intercept`) following an abortion for the (single) individual
    in `df`, modified by the treatment effect of post abortion care"""
    result = self.parameters[intercept]
    if df.iloc[0]['ac_received_post_abortion_care']:
        result *= self.parameters['treatment_effect_post_abortion_care']
    return pd.Series(data=[result], index=df.index)


def preterm_labour(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of preterm labour onset for a subset of
    the population. In this model the 'intercept' value varies dependent on a womans gestational age to generate the
    correct distribution of early/late preterm births. Premature rupture of membranes, maternal anaemia, twin pregnancy
    and malaria all increase risk of preterm labour.
    """
    params = self.module.current_parameters
    result = np.full(len(df), 1, dtype=float)

    for i, week in enumerate((22, 27, 31, 35)):
        result[df.ps_gestational_age_in_weeks == week] *= params['baseline_prob_early_labour_onset'][i]

    result[df.ps_premature_rupture_of_membranes] *= params['rr_preterm_labour_post_prom']
    result[df.ps_anaemia_in_pregnancy != 'none'] *= params['rr_preterm_labour_anaemia']
    result[df.ps_multiple_pregnancy] *= params['rr_preterm_labour_multiple_pregnancy']

    # Only include effect of malaria infection if the correct module is scheduled
    if 'Malaria' in self.module.sim.modules:
        result[df.ma_is_infected] *= params['rr_preterm_labour_malaria']

    return pd.Series(result, index=df.index)


def placenta_praevia(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of placenta praevia for a subset of
    the population at initiation of pregnancy. Previous delivery via caesarean section increases risk of praevia at
    conception
    """
    params = self.parameters
    result = np.full(len(df), params['prob_placenta_praevia'], dtype=float)

    result[df.la_previous_cs_delivery > 0] *= params['rr_placenta_praevia_previous_cs']

    return pd.Series(result, index=df.index)


def antepartum_haem(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of antepartum haemorrhage for a subset
    of the population at different time points of pregnancy. We assume no risk of bleeding in the absence of
    predictors included in the model. We therefore use an additive approach to determine risk of bleeding in the
    presence of either placental abruption or placenta praevia
    """
    params = self.parameters
    result = np.full(len(df), 0, dtype=float)

    result[df.ps_placenta_praevia] += params['prob_aph_placenta_praevia']
    result[df.ps_placental_abruption] += params['prob_aph_placental_abruption']

    return pd.Series(result, index=df.index)


def ectopic_pregnancy_death(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of death following ectopic pregnancy
    for a subset of the population following onset of disease and potential treatment. Risk of death is only modified in
    the presence of treatment
    """
    params = self.parameters
    result = np.full(len(df), params['prob_ectopic_pregnancy_death'], dtype=float)

    result[df.ac_ectopic_pregnancy_treated] *= params['treatment_effect_ectopic_pregnancy_treatment']

    return pd.Series(result, index=df.index)


def induced_abortion_death(self, df, rng=None, **externals):
    """
    Individual level linear model which returns a df containing the probability of death following induced abortion
    for a subset of the population following onset of disease and potential treatment. Risk of death is only modified in
    the presence of treatment
    """
    return _abortion_death(self, df, 'prob_induced_abortion_death')


def spontaneous_abortion(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of spontaneous abortion for a subset
    of the population at different time points of pregnancy. In this model the 'intercept' value varies dependent on a
    womans gestational age to generate the correct distribution of miscarriage by gestational age. Previous miscarriage
     and older maternal age increase risk of spontaneous abortion
    """
    params = self.parameters
    result = np.full(len(df), 1, dtype=float)

    for i, week in enumerate((4, 8, 13, 17, 22)):
        result[df.ps_gestational_age_in_weeks == week] *= params['prob_spontaneous_abortion_per_month'][i]

    result[df.ps_prev_spont_abortion] *= params['rr_spont_abortion_prev_sa']

    result[(df.age_years > 29) & (df.age_years < 35)] *= params['rr_spont_abortion_age_31_34']
    result[df.age_years > 34] *= params['rr_spont_abortion_age_35']

    return pd.Series(result, index=df.index)


def spontaneous_abortion_death(self, df, rng=None, **externals):
    """
    Individual level linear model which returns a df containing the probability of death following spontaneous abortion
    for a subset of the population following onset of disease and potential treatment. Risk of death is only modified in
    the presence of treatment
    """
    return _abortion_death(self, df, 'prob_spontaneous_abortion_death')


def maternal_anaemia(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability anaemia onset for a subset of the
    population during each month of pregnancy. Risk of onset is reduced for women receiving daily iron supplementation
    and increased in the presence of malaria infection and untreated HIV infection
    """
    params = self.module.current_parameters
    result = np.full(len(df), params['baseline_prob_anaemia_per_month'], dtype=float)

    result[df.ac_receiving_iron_folic_acid] *= params['treatment_effect_iron_folic_acid_anaemia']

    # Effect of malaria or HIV infection only applied if the correct modules are registered
    if 'Malaria' in self.module.sim.modules:
        result[df.ma_is_infected] *= params['rr_anaemia_maternal_malaria']
    if 'Hiv' in self.module.sim.modules:
        result[df.hv_inf & (df.hv_art != 'not')] *= params['rr_anaemia_maternal_malaria']

    return pd.Series(result, index=df.index)


def gest_diab(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability gestational diabetes onset for a subset
    of the population during set months of pregnancy. Obesity increases risk of gestational diabetes
    """
    params = self.parameters
    result = np.full(len(df), params['prob_gest_diab_per_month'], dtype=float)

    result[df.li_bmi > 3] *= params['rr_gest_diab_obesity']

    return pd.Series(result, index=df.index)


def gest_htn(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability gestational hypertension onset for a
    subset of the population during set months of pregnancy. Risk is decreased for women receiving calcium
    supplementation in pregnancy but increased in obese women
    """
    params = self.parameters
    result = np.full(len(df), params['prob_gest_htn_per_month'], dtype=float)

    result[df.ac_receiving_calcium_supplements] *= params['treatment_effect_gest_htn_calcium']
    result[df.li_bmi > 3] *= params['rr_gest_htn_obesity']

    return pd.Series(result, index=df.index)


def pre_eclampsia(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability mild pre-eclampsia onset for a
    subset of the population during set months of pregnancy. Risk is reduced in women receiving calcium supplementation
    and increased in presence of obesity, twin pregnancy, hypertension and diabetes mellitus
    """
    params = self.module.current_parameters
    result = np.full(len(df), params['prob_pre_eclampsia_per_month'], dtype=float)

    result[df.ac_receiving_calcium_supplements] *= params['treatment_effect_calcium_pre_eclamp']
    result[df.li_bmi > 3] *= params['rr_pre_eclampsia_obesity']
    result[df.ps_multiple_pregnancy] *= params['rr_pre_eclampsia_multiple_pregnancy']

    # Effect of NCDs on risk only applied if module is registered
    if 'CardioMetabolicDisorders' in self.module.sim.modules:
        result[df.nc_hypertension] *= params['rr_pre_eclampsia_chronic_htn']
        result[df.nc_diabetes] *= params['rr_pre_eclampsia_diabetes_mellitus']

    return pd.Series(result, index=df.index)


def placental_abruption(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of placental abruption onset for a
    subset of the population during set months of pregnancy. Risk is increased in women who have previously delivered
    via caesarean section and in women with gestational hypertension
    """
    params = self.parameters
    result = np.full(len(df), params['prob_placental_abruption_per_month'], dtype=float)

    result[df.la_previous_cs_delivery > 0] *= params['rr_placental_abruption_previous_cs']
    result[df.ps_htn_disorders != 'none'] *= params['rr_placental_abruption_hypertension']

    return pd.Series(result, index=df.index)


def antenatal_stillbirth(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of antenatal stillbirth for a
    subset of the population during set months of pregnancy. Risk of stillbirth increases with later gestational
    age (41+), all hypertensive disorders of pregnancy, antepartum haemorrhage, chorioamnionitis, gestational diabetes,
    syphilis, malaria, non-gestational hypertension and diabetes mellitus
    """
    params = self.module.current_parameters
    result = np.full(len(df), params['prob_still_birth_per_month'], dtype=float)

    result[df.ac_receiving_bep_supplements] *= params['treatment_effect_still_birth_food_sups']

    result[df.ps_gestational_age_in_weeks == 41] *= params['rr_still_birth_ga_41']
    result[df.ps_gestational_age_in_weeks == 42] *= params['rr_still_birth_ga_42']
    result[df.ps_gestational_age_in_weeks > 42] *= params['rr_still_birth_ga_>42']

    for disorder, parameter in (('mild_pre_eclamp', 'pre_eclampsia'), ('severe_pre_eclamp', 'pre_eclampsia'),
                                ('gest_htn', 'gest_htn'), ('severe_gest_htn', 'gest_htn')):
        result[df.ps_htn_disorders == disorder] *= params[f'rr_still_birth_{parameter}']

    result[df.ps_antepartum_haemorrhage != 'none'] *= params['rr_still_birth_aph']
    result[df.ps_chorioamnionitis] *= params['rr_still_birth_chorio']
    result[(df.ps_gest_diab == 'controlled') & (df.ac_gest_diab_on_treatment != 'none')] *=\
        (params['rr_still_birth_gest_diab'] * params['treatment_effect_gdm_case_management'])
    result[df.ps_syphilis] *= params['rr_still_birth_maternal_syphilis']

    # Effect of malaria and NCDs only applied in the modules are registered
    if 'Malaria' in self.module.sim.modules:
        result[df.ma_is_infected] *= params['rr_still_birth_maternal_malaria']

    if 'CardioMetabolicDisorders' in self.module.sim.modules:
        result[df.nc_hypertension] *= params['rr_still_birth_chronic_htn']
        result[df.nc_diabetes] *= params['rr_still_birth_diab_mellitus']

    return pd.Series(result, index=df.index)


def early_initiation_anc4(self, df, rng=None, **externals):
    """
    Population level linear model which returns a df containing the probability of attending at least four antenatal
    care visits, with the first visit prior to 5 months, during pregnancy to subset of the population. This is a
    logistic model and the parameters are odds/odds ratios therefore the result is converted to a probability.
    Odds of attending early ANC are reduced in women with parity >=2 and is increased as women get older, become more
    educated, become richer, are married or were previously married
    """
    params = self.parameters
    result = np.full(len(df), params['odds_early_init_anc4'], dtype=float)

    for age in range(20, 50, 5):
        result[(df.age_years > age - 1) & (df.age_years < age + 5)] *= params[f'aor_early_anc4_{age}_{age + 4}']

    result *= params['aor_early_anc4_2010' if externals['year'] < 2015 else 'aor_early_anc4_2015']

    result[(df.la_parity > 1) & (df.la_parity < 4)] *= params['aor_early_anc4_parity_2_3']
    result[(df.la_parity > 3) & (df.la_parity < 6)] *= params['aor_early_anc4_parity_4_5']
    result[df.la_parity > 5] *= params['aor_early_anc4_parity_6+']

    result[df.li_ed_lev == 3] *= params['aor_early_anc4_secondary_edu']

    result[df.li_wealth == 1] *= params['aor_early_anc4_richest_wealth']

    result = result / (1 + result)
    return pd.Series(result, index=df.index)
