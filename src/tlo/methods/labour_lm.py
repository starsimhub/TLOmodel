"""Module contains functions to be passed to LinearModel.custom function

The following template can be used for implementing:

def predict_for_individual(self, df, rng=None, **externals):
    # this is a single row dataframe. get the individual record.
    person = df.iloc[0]
    params = self.parameters
    result = 0.0  # or other intercept value
    # ...implement model here, adjusting result...
    # caller expects a series to be returned
    return pd.Series(data=[result], index=df.index)

or

def predict_for_dataframe(self, df, rng=None, **externals):
    params = self.parameters
    result = pd.Series(data=params['some_intercept'], index=df.index)
    # result series has same index as dataframe, update as required
    # e.g. result[df.age == 5.0] += params['some_value']
    return result
"""
import pandas as pd


def _individual_risk(index, params, intercept_key, *effects):
    """Returns (as a single row series, as expected by the caller of an individual level model) the value of the
    parameter `intercept_key` multiplied, in turn, by the parameter `key` of each (applies, key) pair of `effects` for
    which `applies` is true"""
    result = params[intercept_key]
    for applies, key in effects:
        if applies:
            result *= params[key]
    return pd.Series(data=[result], index=index)


def _scale_population(result, params, effects):
    """Multiplies the rows of the series `result` selected by each (mask, key) pair of `effects` by the parameter `key`
    and returns the result converted from odds to a probability"""
    for mask, key in effects:
        result[mask] *= params[key]
    return result / (1 + result)


def _age_band_effects(df, prefix):
    """(mask, parameter key) pairs for the five year age bands from 20-24 to 45-49 used in the care seeking models"""
    return [((df.age_years > lower - 1) & (df.age_years < lower + 5), f'{prefix}_{lower}_{lower + 4}')
            for lower in range(20, 50, 5)]


def predict_post_term_labour(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of post term labour. Risk is increased in
    women who are obses
    """
    person = df.iloc[0]
    return _individual_risk(df.index, self.parameters, 'risk_post_term_labour', (person['li_bmi'] == 4, 'rr_potl_bmi_30_35'),
                            (person['li_bmi'] == 5, 'rr_potl_bmi_35+'))


def predict_parity(self, df, rng=None, **externals):
    """
    Population level linear model (additive) which returns a df containing the predicted parity (previous number of
    births) for all women aged >15 at initialisation of the simulation. The result is returned as a rounded integer.
    """
    params = self.parameters
    result = pd.Series(data=params['intercept_parity_lr2010'], index=df.index)

    result += (df.age_years * params['effect_age_parity_lr2010'])

    for mask, key in ((df.li_mar_stat == 2, 'effect_mar_stat_2_parity_lr2010'),
                      (df.li_mar_stat == 3, 'effect_mar_stat_3_parity_lr2010'),
                      *((df.li_wealth == lev, f'effect_wealth_lev_{lev}_parity_lr2010') for lev in (1, 2, 3, 4)),
                      (df.li_ed_lev == 2, 'effect_edu_lev_2_parity_lr2010'),
                      (df.li_ed_lev == 3, 'effect_edu_lev_3_parity_lr2010'),
                      (~df.li_urban, 'effect_rural_parity_lr2010')):
        result[mask] += params[key]

    # Return the result as a rounded integer (values are originally floats and can be negative)
    result = result.round()
    result.loc[result < 0] = 0
    return result.astype(int)


def predict_obstruction_cpd_ip(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing obstructed labour
    secondary to cephalopelvic disproportion. Risk is increased in women who were extremely stunted as children and in
     women whose foetus is macrosomic (>4kg)
    """
    person = df.iloc[0]
    # Effect of stunting only applied if the module is registered
    return _individual_risk(
        df.index, self.module.current_parameters, 'prob_obstruction_cpd',
        ('Stunting' in self.module.sim.modules and person['un_HAZ_category'] != 'HAZ>=-2',
         'rr_obstruction_cpd_stunted_mother'),
        (externals['macrosomia'], 'rr_obstruction_foetal_macrosomia'))


def predict_sepsis_chorioamnionitis_ip(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing sepsis secondary
    to chorioamnionitis during labour. Risk is increased in women with premature rupture of membranes (PROM) but is
    decreased for women who have received antibiotics for PROM and in those who experienced clean delivery practices
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'prob_sepsis_chorioamnionitis',
        (person['ps_premature_rupture_of_membranes'], 'rr_sepsis_chorio_prom'),
        (person['ac_received_abx_for_prom'] or externals['received_abx_for_prom'],
         'treatment_effect_maternal_chorio_abx_prom'),
        (externals['received_clean_delivery'], 'treatment_effect_maternal_infection_clean_delivery'))


def predict_sepsis_endometritis_pp(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing sepsis secondary
    to endometritis during the postnatal period. Risk is increased in women who delivered via caesarean section and
    decreased in those who experienced clean delivery practices
    """
    return _individual_risk(
        df.index, self.parameters, 'prob_sepsis_endometritis',
        (externals['mode_of_delivery'] == 'caesarean_section', 'rr_sepsis_endometritis_post_cs'),
        (externals['received_clean_delivery'], 'treatment_effect_maternal_infection_clean_delivery'))


def predict_sepsis_skin_soft_tissue_pp(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing sepsis secondary
    to skin/soft tissue infection during the postnatal period.Risk is increased in women who delivered via caesarean
    section and decreased in those who experienced clean delivery practices
    """
    return _individual_risk(
        df.index, self.parameters, 'prob_sepsis_skin_soft_tissue',
        (externals['mode_of_delivery'] == 'caesarean_section', 'rr_sepsis_sst_post_cs'),
        (externals['received_clean_delivery'], 'treatment_effect_maternal_infection_clean_delivery'))


def predict_sepsis_urinary_tract_pp(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing sepsis secondary
    to urinary tract infection during the postnatal period. Risk is decreased in those who experienced clean
    delivery practices
    """
    return _individual_risk(
        df.index, self.parameters, 'prob_sepsis_urinary_tract',
        (externals['received_clean_delivery'], 'treatment_effect_maternal_infection_clean_delivery'))


def predict_sepsis_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to postpartum sepsis.
    Probability of death is reduced in the presence of treatment.
    """
    return _individual_risk(df.index, self.parameters, 'cfr_pp_sepsis',
                            (df.la_sepsis_treatment.iloc[0], 'sepsis_treatment_effect_md'))


def predict_eclampsia_death(self, df, rng=None, **externals):
    """
    This is an individual level linear model which predicts an individuals probability of death due to eclampsia.
    Probability of death is reduced in the presence of treatment. Separate treatment effects are present for
    magnesium sulphate and IV antihypertensives
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'cfr_eclampsia',
        (person['la_eclampsia_treatment'] or person['ac_mag_sulph_treatment'], 'eclampsia_treatment_effect_md'),
        (person['la_maternal_hypertension_treatment'] or person['ac_iv_anti_htn_treatment'],
         'anti_htns_treatment_effect_md'))


def predict_severe_pre_eclamp_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to severe
    pre-eclampsia. Probability of death is reduced in the presence of treatment.
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'cfr_severe_pre_eclamp',
        (person['la_maternal_hypertension_treatment'] or person['ac_iv_anti_htn_treatment'],
         'anti_htns_treatment_effect_md'))


def predict_placental_abruption_ip(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing placental
    abruption during labour. Risk is increased in women who have previously delivered
    via caesarean section and in women with gestational hypertension
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'prob_placental_abruption_during_labour',
        (person['la_previous_cs_delivery'] > 0, 'rr_placental_abruption_previous_cs'),
        (person['ps_htn_disorders'] != 'none', 'rr_placental_abruption_hypertension'))


def predict_antepartum_haem_ip(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing an antepartum
    haemorrhage during labour. We assume no risk of bleeding in the absence of
    predictors included in the model. We therefore use an additive approach to determine risk of bleeding in the
    presence of either placental abruption or placenta praevia
    """
    person = df.iloc[0]
    params = self.parameters
    result = 0.0

    if person['ps_placenta_praevia']:
        result += params['prob_aph_placenta_praevia_labour']
    if person['ps_placental_abruption'] or person['la_placental_abruption']:
        result += params['prob_aph_placental_abruption_labour']

    return pd.Series(data=[result], index=df.index)


def predict_antepartum_haem_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death due to antepartum
    haemorrhage. Probability of death is reduced in the presence of treatment. Separate treatment effects are present
    for blood transfusion and caesarean delivery
    """
    return _individual_risk(
        df.index, self.parameters, 'cfr_aph', (externals['received_blood_transfusion'], 'aph_bt_treatment_effect_md'),
        (externals['mode_of_delivery'] == 'caesarean_section', 'aph_cs_treatment_effect_md'))


def predict_pph_uterine_atony_pp(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing a postpartum haemorrhage due
    to an atonic uterus following birth. Risk is increased due to hypertension and decreased in the presence of
     prophylactic treatment
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.module.current_parameters, 'prob_pph_uterine_atony',
        (externals['amtsl_given'], 'treatment_effect_amtsl'),
        (person['pn_htn_disorders'] != 'none', 'rr_pph_ua_hypertension'),
        ('CardioMetabolicDisorders' in self.module.sim.modules and
         (person['pn_htn_disorders'] == 'none') and (person['nc_hypertension']), 'rr_pph_ua_hypertension'),
        (person['ps_multiple_pregnancy'], 'rr_pph_ua_multiple_pregnancy'),
        (person['la_placental_abruption'] or person['ps_placental_abruption'], 'rr_pph_ua_placental_abruption'),
        (externals['macrosomia'], 'rr_pph_ua_macrosomia'))


def predict_pph_retained_placenta_pp(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of developing a postpartum
    haemorrhage due to an retained placenta following birth. Risk reduced by the presence of
    prophylactic treatment
    """
    return _individual_risk(df.index, self.parameters, 'prob_pph_retained_placenta',
                            (externals['amtsl_given'], 'treatment_effect_amtsl'))


def predict_postpartum_haem_pp_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death following a postpartum
    haemorrhage. Probability of death is reduced in the presence of treatment and increased in women with anaemia.
    Seperate treatment effects are present for surgical management or blood transfusion
    """
    treatment = self.module.pph_treatment.to_strings(df.la_postpartum_haem_treatment.iloc[0])
    # todo: replace bitset property with bool?
    return _individual_risk(
        df.index, self.module.current_parameters, 'cfr_pp_pph',
        (('surgery' in treatment) or ('hysterectomy' in treatment), 'pph_treatment_effect_surg_md'),
        (externals['received_blood_transfusion'], 'pph_bt_treatment_effect_md'))


def predict_uterine_rupture_ip(self, df, rng=None, **externals):
    """
    Population level linear model to allow for the model to be scaled at initialisation of the simulation. The model
    returns a df containing the probability of developing a uterine rupture during labour/delivery. Risk is increased
    for women of greater parity, those who've delivered previously via caesarean section and women in obstructed labour
    """
    params = self.parameters
    result = pd.Series(data=params['prob_uterine_rupture'], index=df.index)

    for mask, key in ((df.la_parity == 2, 'rr_ur_parity_2'),
                      ((df.la_parity > 2) & (df.la_parity < 5), 'rr_ur_parity_3_or_4'),
                      (df.la_parity >= 5, 'rr_ur_parity_5+'),
                      (df.la_previous_cs_delivery > 0, 'rr_ur_prev_cs'),
                      (df.la_obstructed_labour, 'rr_ur_obstructed_labour')):
        result[mask] *= params[key]

    return result


def predict_uterine_rupture_death(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of death following a uterine
    rupture. Probability of death is reduced in the presence of treatment. Separate treatment effects represent surgical
    interventions and blood transfusion
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'cfr_uterine_rupture',
        (person['la_uterine_rupture_treatment'] or person['la_has_had_hysterectomy'], 'ur_repair_treatment_effect_md'),
        (externals['received_blood_transfusion'], 'ur_treatment_effect_bt_md'))


def predict_intrapartum_still_birth(self, df, rng=None, **externals):
    """
    Individual level linear model which predicts an individuals probability of experiencing an intrapartum
    stillbirth during labour/delivery. Risk is increased due to maternal death, uterine rupture, obstructed labour,
    haemorrhage, hypertension, infection, twin pregnancy and is decreased in women delivering via caesarean section or
    assisted vaginal delivery
    """
    person = df.iloc[0]
    return _individual_risk(
        df.index, self.parameters, 'prob_ip_still_birth',
        (not person['is_alive'], 'rr_still_birth_maternal_death'),
        (person['la_uterine_rupture'], 'rr_still_birth_ur'),
        (person['la_obstructed_labour'], 'rr_still_birth_ol'),
        (person['la_antepartum_haem'] != 'none', 'rr_still_birth_aph'),
        (person['ps_antepartum_haemorrhage'] != 'none', 'rr_still_birth_aph'),
        (person['ps_htn_disorders'] != 'none', 'rr_still_birth_hypertension'),
        (person['la_sepsis'] or person['ps_chorioamnionitis'], 'rr_still_birth_sepsis'),
        (person['ps_multiple_pregnancy'], 'rr_still_birth_multiple_pregnancy'),
        (externals['mode_of_delivery'] == 'caesarean_section', 'treatment_effect_cs_still_birth'),
        (externals['mode_of_delivery'] == 'instrumental', 'treatment_effect_avd_still_birth'))


def predict_probability_delivery_health_centre(self, df, rng=None, **externals):
    """
    Population level to allow for scaling at the initialisation of the simulation. This model predicts an
    individuals probability of seeking delivery care in a health centre instead of a hospital. This model is logistic
    as the parameters are odds and odds ratios and the result is returned as a probability. Odds of delivering in a
    health centre are decreased as women get older, decreased as women get richer, increased at higher parity,
    increased in married women and rural women
    """
    params = self.parameters
    return _scale_population(
        pd.Series(data=params['odds_deliver_in_health_centre'], index=df.index), params,
        [*_age_band_effects(df, 'rrr_hc_delivery_age'),
         *((df.li_wealth == lev, f'rrr_hc_delivery_wealth_{lev}') for lev in (1, 2, 3, 4)),
         ((df.la_parity > 2) & (df.la_parity < 5), 'rrr_hc_delivery_parity_3_to_4'),
         ((df.la_parity > 4), 'rrr_hc_delivery_parity_>4'),
         (~df.li_urban, 'rrr_hc_delivery_rural'),
         (df.li_mar_stat == 2, 'rrr_hc_delivery_married')])


def predict_probability_delivery_at_home(self, df, rng=None, **externals):
    """
    Population level to allow for scaling at the initialisation of the simulation. This model predicts an
    individuals probability of undergoing a home birth  instead of a hospital. This model is logistic
    as the parameters are odds and odds ratios and the result is returned as a probability. Odds of homebirth are
     increased in younger women and decreased in older women, are higher in rural women, decreased in women with primary
     or secondary education, decreased in higher wealth and increased in higher parity
    """
    params = self.parameters
    return _scale_population(
        pd.Series(data=params['odds_deliver_at_home'], index=df.index), params,
        [*_age_band_effects(df, 'rrr_hb_delivery_age'),
         (~df.li_urban, 'rrr_hb_delivery_rural'),
         ((df.la_parity > 2) & (df.la_parity < 5), 'rrr_hb_delivery_parity_3_to_4'),
         ((df.la_parity > 4), 'rrr_hb_delivery_parity_>4'),
         (df.li_ed_lev == 2, 'rrr_hb_delivery_primary_education'),
         (df.li_ed_lev == 3, 'rrr_hb_delivery_secondary_education'),
         *((df.li_wealth == lev, f'rrr_hb_delivery_wealth_{lev}') for lev in (1, 2, 3, 4)),
         (df.li_mar_stat == 3, 'rrr_hb_delivery_married')])


def predict_postnatal_check(self, df, rng=None, **externals):
    """
    Population level to allow for scaling at the initialisation of the simulation. This model predicts an
    individuals probability of receiving postnatal care following their delivery. This model is logistic
    as the parameters are odds and odds ratios and the result is returned as a probability. Odds of PNC are higher in
    older women, lower in rural women, lower in the poorest women, higher in women with ANC4+, higher in those
    delivering in a facility and via caeasrean section and lower in women with higher parity
    """
    params = self.parameters
    return _scale_population(
        pd.Series(data=params['odds_will_attend_pnc'], index=df.index), params,
        [((df.age_years > 29) & (df.age_years < 36), 'or_pnc_age_30_35'),
         ((df.age_years >= 36), 'or_pnc_age_>35'),
         (~df.li_urban, 'or_pnc_rural'),
         (df.li_wealth == 1, 'or_pnc_wealth_level_1'),
         ((df.la_parity > 4), 'or_pnc_parity_>4'),
         ((df.ac_total_anc_visits_current_pregnancy > 3), 'or_pnc_anc4+'),
         (externals['mode_of_delivery'] == 'caesarean_section', 'or_pnc_caesarean_delivery'),
         ((externals['delivery_setting'] == 'health_centre') | (externals['delivery_setting'] == 'hospital'),
          'or_pnc_facility_delivery')])
