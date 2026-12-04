"""
Lifestyle: the risk factors that disease modules read (urban or rural, wealth, BMI, diet, exercise, tobacco, alcohol,
marriage, education, water and sanitation, sex work, circumcision), as TLO's `tlo.methods.enhanced_lifestyle`.

Each property is drawn at the start from TLO's linear models, then changes every 3 months at TLO's rates.
TLO's numbered categories (wealth 1-5, BMI 1-5, marital status 1-3, education level 1-3) are `ss.CatArr`s of the
numbers themselves.
"""
import itertools

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from tlo import logging

from tlo.core import AGE_RANGES, Module, read_pars, resources
from tlo.lm import LinearModel, LinearModelType, Predictor

__all__ = ['Lifestyle']

logger = logging.getLogger('tlo.methods.enhanced_lifestyle')
logger.setLevel(logging.INFO)

POP_MALAWI_2010 = 14_539_609 # TLO's population for scaling the number of sex workers to the sim

INHERITED = ['li_urban', 'li_wealth', 'li_high_salt', 'li_high_sugar', 'li_unimproved_sanitation',
             'li_no_access_handwashing', 'li_no_clean_drinking_water', 'li_wood_burn_stove'] # Newborns take their mother's
CAMPAIGNS = ['weight_reduction', 'exercise_increase', 'salt_reduction', 'sugar_reduction', 'quit_smoking', 'alcohol_reduction']
DATES = ['li_date_not_tob', 'li_date_trans_to_urban', 'li_date_acquire_improved_sanitation',
         'li_date_acquire_access_handwashing', 'li_date_acquire_clean_drinking_water', 'li_date_acquire_non_wood_burn_stove']
DECISIONS = ['urban', 'wealth', 'low_ex', 'tob', 'ex_alc', 'ex_alc_stop', 'mar_stat', 'ed_lev', 'ed_primary', 'ed_secondary',
             'ed_stop', 'unimproved_sanitation', 'no_clean_drinking_water', 'wood_burn_stove', 'no_access_handwashing',
             'high_salt', 'high_sugar', 'bmi', 'bmi_up', 'bmi_down', 'circ', 'circ_birth', 'sw_stop', 'sw_start']


# TLO's logs of each property, in its order: who is counted (ages, inclusive), and by what (TLO's `LifestylesLoggingEvent`)
ADULTS = (15, np.inf)
ALL = (0, np.inf)
LOGS = dict(
    li_urban=(ALL, ['sex', 'li_urban', 'age_range']),
    li_wealth=(ALL, ['li_urban', 'sex', 'li_wealth', 'age_range']),
    li_low_ex=(ADULTS, ['li_urban', 'sex', 'li_low_ex', 'age_range']),
    li_tob=(ADULTS, ['sex', 'li_tob', 'age_range']),
    li_ex_alc=(ADULTS, ['li_urban', 'sex', 'li_ex_alc', 'age_range']),
    li_mar_stat=(ADULTS, ['sex', 'li_mar_stat', 'age_range']),
    li_in_ed=((5, 19), ['sex', 'li_wealth', 'li_in_ed', 'age_years']),
    li_ed_lev=((15, 49), ['sex', 'li_wealth', 'li_ed_lev', 'age_years']),
    li_unimproved_sanitation=(ALL, ['li_urban', 'sex', 'li_unimproved_sanitation', 'age_range']),
    li_no_clean_drinking_water=(ALL, ['li_urban', 'sex', 'li_no_clean_drinking_water', 'age_range']),
    li_wood_burn_stove=(ALL, ['li_urban', 'sex', 'li_wood_burn_stove', 'age_range']),
    li_no_access_handwashing=(ALL, ['sex', 'li_no_access_handwashing', 'age_range']),
    li_high_salt=(ALL, ['sex', 'li_high_salt', 'age_range']),
    li_high_sugar=(ALL, ['sex', 'li_high_sugar', 'age_range']),
    li_bmi=(ADULTS, ['li_urban', 'sex', 'li_bmi', 'age_range']),
    li_is_circ=(ALL, ['sex', 'li_is_circ', 'age_range']),
    li_is_sexworker=((15, 49), ['sex', 'li_is_sexworker', 'age_range']),
)
WASH = dict(sanitation='li_unimproved_sanitation', handwashing='li_no_access_handwashing', drinkingwater='li_no_clean_drinking_water')


def odds(p):
    return p / (1 - p)


def pick(u, probs):
    """ The index of the category each uniform draw `u` falls in, given category probabilities (one row for all, or one per person) """
    cum = np.cumsum(np.atleast_2d(probs), axis=1)
    return np.minimum((u[:, None] >= cum).sum(axis=1), cum.shape[1] - 1)


def by_wealth(effect):
    """ A predictor of wealth level, with `effect(level)` for each level """
    pred = Predictor('li_wealth')
    for level in range(1, 6):
        pred.when(level, effect(level))
    return pred


class Lifestyle(Module):
    """ The lifestyle properties of each person, as TLO's `Lifestyle` and its `LifestyleModels` """
    INIT_DEPENDENCIES = {'Demography'}
    def __init__(self, name='lifestyle', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_Lifestyle_Enhanced'
        self.define_pars(**read_pars(d / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.prop_urban = pd.read_csv(d / 'urban_rural_by_district.csv').set_index('district').prop_urban # TLO's init_p_urban
        self.define_states( # BoolArr, not BoolState, since these need no daily counts
            ss.BoolArr('li_urban'),
            ss.CatArr('li_wealth', [1, 2, 3, 4, 5]), # 1 (high) to 5 (low)
            ss.CatArr('li_bmi', [1, 2, 3, 4, 5]), # <18, 18-25, 25-30, 30-35, 35+; none under 15
            ss.BoolArr('li_low_ex'),
            ss.BoolArr('li_high_salt'),
            ss.BoolArr('li_high_sugar'),
            ss.BoolArr('li_tob'),
            ss.BoolArr('li_ex_alc'),
            ss.CatArr('li_mar_stat', [1, 2, 3], default=1), # Never, currently, or formerly (widowed or divorced) married
            ss.BoolArr('li_in_ed'),
            ss.CatArr('li_ed_lev', [1, 2, 3], default=1), # None, primary, secondary
            ss.BoolArr('li_unimproved_sanitation'),
            ss.BoolArr('li_no_access_handwashing'),
            ss.BoolArr('li_no_clean_drinking_water'),
            ss.BoolArr('li_wood_burn_stove'),
            ss.BoolArr('li_is_sexworker'),
            ss.BoolArr('li_is_circ'),
            *[ss.BoolArr(f'li_exposed_to_campaign_{c}') for c in CAMPAIGNS],
            *[ss.FloatArr(name) for name in DATES], # Days since the start of the sim
        )
        self.rand = sc.objdict({k: ss.random(name=f'lifestyle_{k}') for k in DECISIONS}) # One stream per decision
        self.day_last_update = 0
        return

    def init_post(self):
        super().init_post()
        uids = self.sim.people.alive.uids
        self.scaling_factor = POP_MALAWI_2010 / len(uids)
        self.init_population(uids)
        self.regular(self.update, months=3, start=pd.DateOffset(months=3)) # TLO's LifestyleEvent
        self.regular(self.log, months=3) # TLO's LifestylesLoggingEvent
        return

    def predict(self, model, uids, rng=None):
        return model.predict(uids, rng=rng, sim=self.sim)

    def init_population(self, uids):
        """ The initial properties, as TLO's `initialise_all_properties()` """
        p = self.pars
        R = self.rand
        dem = self.sim.demography
        age = dem.age_years[uids]
        lms = self.init_models()

        urban = R.urban.rvs(uids) < self.prop_urban[dem.districts].values[dem.district_of_residence[uids]]
        self.li_urban[uids] = urban
        u = R.wealth.rvs(uids)
        self.li_wealth[uids] = np.where(urban, pick(u, p.init_p_wealth_urban), pick(u, p.init_p_wealth_rural)) + 1
        for name in ['li_low_ex', 'li_tob', 'li_ex_alc', 'li_unimproved_sanitation', 'li_no_clean_drinking_water', 'li_wood_burn_stove',
                     'li_no_access_handwashing', 'li_high_salt', 'li_high_sugar']:
            self[name][uids] = self.predict(lms[name], uids, R[name[3:]]) # The draws are named for the property, without li_

        mar = np.ones(len(uids), dtype=int)
        u = R.mar_stat.rvs(uids)
        for lo, hi, key in [(15, 20, 'age1520'), (20, 30, 'age2030'), (30, 40, 'age3040'), (40, 50, 'age4050'), (50, 60, 'age5060'), (60, np.inf, 'agege60')]:
            group = (age >= lo) & (age < hi)
            mar[group] = pick(u[group], p[f'init_dist_mar_stat_{key}']) + 1
        self.li_mar_stat[uids] = mar

        # TLO bug (kept to match TLO): education is drawn twice with fresh draws, li_in_ed from the first and li_ed_lev from the second, so they disagree; fix: draw once
        self.li_in_ed[uids] = self.init_education(uids, lms)[0]
        self.li_ed_lev[uids] = self.init_education(uids, lms)[1]

        adults = uids[age >= 15]
        probs = np.column_stack([self.predict(self.bmi_model(index, power), adults) for index, power in enumerate([-2, -1, 0, 1, 2])])
        self.li_bmi[adults] = pick(R.bmi.rvs(adults), probs / probs.sum(axis=1, keepdims=True)) + 1

        men = uids[~self.sim.people.female[uids]]
        self.li_is_circ[men] = R.circ.rvs(men) < p.proportion_of_men_circumcised_at_initiation
        self.update_sex_work(uids, months=0)
        return

    def init_models(self):
        """ TLO's linear models for the initial properties """
        p = self.pars
        LOGISTIC, ADDITIVE, MULT = LinearModelType.LOGISTIC, LinearModelType.ADDITIVE, LinearModelType.MULTIPLICATIVE
        rural = lambda name, odds_ratio: LinearModel(LOGISTIC, odds(p[f'init_p_{name}_urban']), Predictor('li_urban').when(False, p[odds_ratio]))
        ages = lambda pre, under13: (Predictor('age_years').when('<13', under13).when('.between(13, 19)', p[f'{pre}_age1320']).when('.between(30, 39)', p[f'{pre}_age3040'])
                                     .when('.between(40, 49)', p[f'{pre}_age4050']).when('.between(50, 59)', p[f'{pre}_age5060']).when('>=60', p[f'{pre}_agege60']))
        return dict(
            li_low_ex=LinearModel(LOGISTIC, odds(p.init_p_low_ex_urban_m), Predictor('age_years').when('<15', 0),
                                  Predictor('sex').when('F', p.init_or_low_ex_f), Predictor('li_urban').when(False, p.init_or_low_ex_rural)),
            li_tob=LinearModel(LOGISTIC, odds(p.init_p_tob_age1519_m_wealth1), Predictor('age_years').when('<15', 0.0), Predictor('sex').when('F', p.init_or_tob_f),
                               Predictor().when('(sex == "M") & (age_years >= 20) & (age_years < 40)', p.init_or_tob_age2039_m),
                               Predictor().when('(sex == "M") & (age_years >= 40)', p.init_or_tob_agege40_m),
                               by_wealth(lambda w: w)), # TLO bug (kept to match TLO): the odds ratios by wealth are hard-coded (as 1-5); fix: use init_or_tob_wealth2..5 (the same values)
            li_ex_alc=LinearModel(ADDITIVE, 0.0, Predictor().when('(age_years >= 15) & (sex == "M")', p.init_p_ex_alc_m).when('(age_years >= 15) & (sex == "F")', p.init_p_ex_alc_f)),
            some_ed=LinearModel(MULT, p.init_age2030_w5_some_ed, ages('init_rp_some_ed', p.init_rp_some_ed_age0513),
                                by_wealth(lambda w: p.init_rp_some_ed_per_higher_wealth ** (5 - w))),
            ed_lev_3=LinearModel(MULT, p.init_prop_age2030_w5_some_ed_sec, ages('init_rp_some_ed_sec', 0.0),
                                 by_wealth(lambda w: p.init_rp_some_ed_sec_per_higher_wealth ** (5 - w))),
            li_unimproved_sanitation=rural('unimproved_sanitation', 'init_or_unimproved_sanitation_rural'),
            li_no_clean_drinking_water=rural('no_clean_drinking_water', 'init_or_no_clean_drinking_water_rural'),
            li_wood_burn_stove=rural('wood_burn_stove', 'init_or_wood_burn_stove_rural'),
            # TLO bug (kept to match TLO): the baseline odds are 1/(1-p) rather than p/(1-p); fix: odds(init_p_no_access_handwashing_wealth1)
            li_no_access_handwashing=LinearModel(LOGISTIC, 1 / (1 - p.init_p_no_access_handwashing_wealth1),
                                                 by_wealth(lambda w: p.init_or_no_access_handwashing_per_lower_wealth ** (w - 1))),
            li_high_salt=rural('high_salt', 'init_or_high_salt_rural'),
            li_high_sugar=LinearModel(ADDITIVE, p.init_p_high_sugar),
        )

    def bmi_model(self, index, power):
        """ The odds of BMI category `index`, from odds ratios for higher BMI raised to `power` (-2 to 2), as TLO's `bmi_linear_model()` """
        p = self.pars
        p0 = p.init_p_bmi_urban_m_not_high_sugar_age1529_not_tob_wealth1[index]
        return LinearModel(LinearModelType.LOGISTIC, odds(p0),
                           Predictor('sex').when('F', p.init_or_higher_bmi_f ** power),
                           Predictor('li_urban').when(False, p.init_or_higher_bmi_rural ** power),
                           Predictor('li_high_sugar').when(True, p.init_or_higher_bmi_high_sugar ** power),
                           # TLO bug (kept to match TLO): the age groups are 31-50 and 51+, not 30-49 and 50+; fix: '.between(30, 49)'
                           Predictor('age_years').when('.between(30, 50, inclusive="right")', p.init_or_higher_bmi_age3049 ** power)
                                                 .when('>= 50', p.init_or_higher_bmi_agege50 ** power),
                           Predictor('li_tob').when(True, p.init_or_higher_bmi_tob ** power),
                           # TLO bug (kept to match TLO): wealth levels 2-5 take the odds ratio to the power 2-5, not 1-4; fix: w - 1
                           by_wealth(lambda w: (p.init_or_higher_bmi_per_higher_wealth_level ** (w if w > 1 else 0)) ** power))

    def init_education(self, uids, lms):
        """ Education level (none, primary, secondary) from two linear models, then who is in school, as TLO's `EduPropertyInitialiser` """
        p = self.pars
        age = self.sim.demography.age_years[uids]
        u = self.rand.ed_lev.rvs(uids)
        lev = np.where(u > 1 - self.predict(lms['ed_lev_3'], uids), 3, 2)
        lev[(u < 1 - self.predict(lms['some_ed'], uids)) | (age < 5)] = 1
        primary = (age >= 5) & (age <= 12) & (lev == 2) & (self.rand.ed_primary.rvs(uids) < p.init_prop_primary_edu)
        in_ed = primary | ((age >= 13) & (age <= 19) & (lev == 3))
        return in_ed, lev

    def on_birth(self, mothers, children):
        """ Newborns take some properties from their mother; the rest start at their defaults """
        for name in INHERITED:
            self[name][children] = self[name][mothers]
        # TLO bug (kept to match TLO): girls can be circumcised at birth too; fix: only boys
        self.li_is_circ[children] = self.rand.circ_birth.rvs(children) < self.pars.proportion_of_men_that_are_assumed_to_be_circumcised_at_birth
        return

    def counts(self, uids, by, ages=None):
        """
        The number of people in every combination of the categories of `by` (including empty ones), keyed as TLO's
        `flatten_multi_index_series_into_dict_for_logging(grouped_counts_with_all_combinations(...))`, e.g.
        'sex=M|li_tob=True|age_range=15-19'; booleans have categories [True, False], and age_years `ages`
        """
        dem = self.sim.demography
        codes, cats = [], []
        for name in by:
            arr = getattr(dem, name) if name in ('sex', 'age_range', 'age_years') else self[name]
            if name == 'age_years':
                codes.append(arr[uids] - ages[0])
                cats.append(ages)
            elif isinstance(arr, ss.CatArr):
                codes.append(arr.index(uids))
                cats.append(arr.categories)
            else:
                codes.append((~arr[uids]).astype(int))
                cats.append([True, False])
        shape = [len(c) for c in cats]
        ok = np.all([c >= 0 for c in codes], axis=0) # Unset categories (e.g. BMI) aren't counted
        n = np.bincount(np.ravel_multi_index([c[ok] for c in codes], shape), minlength=np.prod(shape))
        keys = ['|'.join(f'{k}={v}' for k, v in zip(by, combo)) for combo in itertools.product(*cats)]
        return dict(zip(keys, n.tolist()))

    def log(self):
        """ TLO's `LifestylesLoggingEvent`: counts of each property by sex, age and more (`LOGS`), and the WASH summary """
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        groups = dict(ALL=alive, PSAC=alive[age < 5], SAC=alive[(age >= 5) & (age <= 15)])
        wash = {f'no_{k}_{g}': self[name][u].mean() if len(u) else 0 for k, name in WASH.items() for g, u in groups.items()}
        for name, ((lo, hi), by) in LOGS.items():
            who = alive[(age >= lo) & (age <= hi)]
            logger.info(key=name, data=self.counts(who, by, ages=range(lo, hi + 1) if 'age_years' in by else None))
            # TLO bug (kept to match TLO): the WASH summary is logged after each property, so 17 times each time (fix: once, after the loop)
            logger.info(key='summary_WASH_properties', data=wash, description='Summary of current status of WASH properties')
        return

    def update(self):
        """ Every property's transitions, in TLO's order, each seeing the ones before """
        p = self.pars
        R = self.rand
        ppl = self.sim.people
        uids = ppl.alive.uids
        age = self.sim.demography.age_years[uids]
        exact = ppl.age[uids]
        female = ppl.female[uids]
        wealth = self.li_wealth[uids]
        campaign = {c: self[f'li_exposed_to_campaign_{c}'][uids] for c in CAMPAIGNS}
        # TLO bug (kept to match TLO): TLO sets the campaign flags (and li_date_not_tob) on a copy of its dataframe, so they stay False and no campaign has any effect; fix: set all six for everyone alive on 2010-07-01 (TLO's start_date_campaign_*)

        # Urban and rural
        u = R.urban.rvs(uids)
        urban = np.where(self.li_urban[uids], u >= p.r_rural, u < p.r_urban)
        self.li_urban[uids] = urban
        # TLO bug (kept to match TLO): li_date_trans_to_urban is never set, so sanitation, water and stove are never redrawn on moving to urban; fix: set it here for those who move

        # Low exercise, tobacco, and excess alcohol: adults start, anyone stops
        low_ex = self.li_low_ex[uids]
        r_start = p.r_low_ex * np.where(female, p.rr_low_ex_f, 1) * np.where(urban, p.rr_low_ex_urban, 1)
        r_stop = p.r_not_low_ex * np.where(campaign['exercise_increase'], p.rr_not_low_ex_pop_advice_exercise, 1)
        u = R.low_ex.rvs(uids)
        self.li_low_ex[uids] = np.where(low_ex, u >= r_stop, (age >= 15) & (u < r_start))

        tob = self.li_tob[uids]
        # TLO bug (kept to match TLO): `(df.sex == 'M') & df.age_years >= 40` selects nobody, so rr_tob_agege40 never applies; fix: also multiply by it for men 40+
        r_start = p.r_tob * np.where(~female & (age >= 20) & (age < 40), p.rr_tob_age2039, 1) * np.where(female, p.rr_tob_f, 1) * p.rr_tob_wealth ** (wealth - 1)
        r_stop = p.r_not_tob * np.where(campaign['quit_smoking'], p.rr_not_tob_pop_advice_tobacco, 1)
        u = R.tob.rvs(uids)
        self.li_tob[uids] = np.where(tob, u >= r_stop, (age >= 15) & (u < r_start))

        ex_alc = self.li_ex_alc[uids]
        u = R.ex_alc.rvs(uids)
        new = np.where(ex_alc, u >= p.r_not_ex_alc, (age >= 15) & (u < p.r_ex_alc * np.where(female, p.rr_ex_alc_f, 1)))
        # TLO bug (kept to match TLO): heavy drinkers get two chances to stop, the first without the campaign's effect; fix: only this one
        r_stop = p.r_not_ex_alc * np.where(campaign['alcohol_reduction'], p.rr_not_ex_alc_pop_advice_alcohol, 1)
        new[ex_alc & (R.ex_alc_stop.rvs(uids) < r_stop)] = False
        self.li_ex_alc[uids] = new

        # Marriage, then divorce or widowhood
        mar = self.li_mar_stat[uids]
        u = R.mar_stat.rvs(uids)
        marry = (mar == 1) & (age >= 15) & (age <= 29) & (u < p.r_mar)
        mar[(mar == 2) & (u < p.r_div_wid)] = 3
        mar[marry] = 2
        self.li_mar_stat[uids] = mar

        # TLO bug (kept to match TLO): education changes twice with fresh draws, li_in_ed from the first and li_ed_lev from the second (which starts from the new li_in_ed); fix: once
        self.li_in_ed[uids] = self.update_education(uids, age, exact, wealth)[0]
        self.li_ed_lev[uids] = self.update_education(uids, age, exact, wealth)[1]

        # Sanitation, clean water, stove, and hand-washing improve at a rate
        for name, rate in [('li_unimproved_sanitation', p.r_improved_sanitation), ('li_no_clean_drinking_water', p.r_clean_drinking_water),
                           ('li_wood_burn_stove', p.r_non_wood_burn_stove), ('li_no_access_handwashing', p.r_access_handwashing)]:
            state = self[name]
            state[uids] = state[uids] & (R[name[3:]].rvs(uids) >= rate)

        # High salt and sugar
        salt = self.li_high_salt[uids]
        # TLO bug (kept to match TLO): rr_high_salt_rural multiplies the rate for urban people; fix: for rural
        r_start = p.r_high_salt_urban * np.where(urban, p.rr_high_salt_rural, 1)
        r_stop = p.r_not_high_salt * np.where(campaign['salt_reduction'], p.rr_not_high_salt_pop_advice_salt, 1)
        u = R.high_salt.rvs(uids)
        self.li_high_salt[uids] = np.where(salt, u >= r_stop, u < r_start)

        sugar = self.li_high_sugar[uids]
        r_stop = p.r_not_high_sugar * np.where(campaign['sugar_reduction'], p.rr_not_high_sugar_pop_advice_sugar, 1)
        u = R.high_sugar.rvs(uids)
        sugar = np.where(sugar, u >= r_stop, u < p.r_high_sugar)
        self.li_high_sugar[uids] = sugar

        # BMI: category 2 on reaching 15, then up or down a category
        bmi = self.li_bmi[uids]
        new = np.where((exact >= 15) & (exact < 15.25), 2, bmi)
        tob = self.li_tob[uids]
        # TLO bug (kept to match TLO): wealth levels 2-5 take rr_higher_bmi_per_higher_wealth to the power 2-5, not 1-4; fix: wealth - 1
        r_up = (p.r_higher_bmi * np.where(urban, p.rr_higher_bmi_urban, 1) * np.where(female, p.rr_higher_bmi_f, 1)
                * np.where((age >= 30) & (age <= 49), p.rr_higher_bmi_age3049, 1) * np.where(age >= 50, p.rr_higher_bmi_agege50, 1)
                * np.where(tob, p.rr_higher_bmi_tob, 1) * p.rr_higher_bmi_per_higher_wealth ** np.where(wealth > 1, wealth, 0)
                * np.where(sugar, p.rr_higher_bmi_high_sugar, 1))
        # TLO bug (kept to match TLO): rr_lower_bmi_tob multiplies the rate for urban people, not tobacco users; fix: np.where(tob, ...)
        r_down = p.r_lower_bmi * np.where(urban, p.rr_lower_bmi_tob, 1) * np.where(campaign['weight_reduction'], p.rr_lower_bmi_pop_advice_weight, 1)
        up = (age >= 15) & (bmi >= 1) & (bmi <= 4) & (R.bmi_up.rvs(uids) < r_up)
        down = (age >= 15) & (bmi >= 3) & (R.bmi_down.rvs(uids) < r_down)
        self.li_bmi[uids] = new + up - down

        # TLO bug (kept to match TLO): the months since the last update are truncated (90 or 91 days give 2), so fewer sex workers stop in the first half of each year; fix: round
        months = int((self.day - self.day_last_update) / 30.5)
        self.update_sex_work(uids, months)
        self.day_last_update = self.day
        return

    def update_education(self, uids, age, exact, wealth):
        """ Starting primary school at 5 and secondary at 13, dropping out, and leaving at 20; returns (in school, level) """
        p = self.pars
        R = self.rand
        was_in = self.li_in_ed[uids]
        in_ed = was_in.copy()
        lev = self.li_ed_lev[uids]
        age5 = (exact >= 5) & (exact < 5.25)
        primary = age5 & (R.ed_primary.rvs(uids) < p.p_ed_primary * p.rp_ed_primary_higher_wealth ** (5 - wealth))
        lev[age5] = np.where(primary[age5], 2, 1)
        in_ed[age5] = primary[age5]
        age13 = (age == 13) & was_in & (lev == 2)
        secondary = R.ed_secondary.rvs(uids) < p.p_ed_secondary * p.rp_ed_secondary_higher_wealth ** (5 - wealth)
        lev[age13 & secondary] = 3
        in_ed[age13 & ~secondary] = False
        in_ed[was_in & ((R.ed_stop.rvs(uids) < p.r_stop_ed * p.rr_stop_ed_lower_wealth ** (wealth - 1)) | (age == 20))] = False
        return in_ed, lev

    def update_sex_work(self, uids, months):
        """ Some sex workers stop, then unmarried women aged 15-49 start, enough to keep the number at TLO's (scaled) target """
        sw = self.li_is_sexworker[uids]
        stop = sw & (self.rand.sw_stop.rvs(uids) < self.pars.fsw_transition * months / 12)
        age = self.sim.demography.age_years[uids]
        eligible = uids[self.sim.people.female[uids] & ~sw & (age >= 15) & (age <= 49) & (self.li_mar_stat[uids] != 2)]
        # TLO bug (kept to match TLO): the deficit counts those who stop today as sex workers, so the number falls short of the target; fix: count after they stop
        deficit = int(self.pars.number_female_sex_workers / self.scaling_factor) - sw.sum()
        self.li_is_sexworker[uids[stop]] = False
        if deficit > 0:
            start = eligible if deficit >= len(eligible) else eligible[np.argsort(self.rand.sw_start.rvs(eligible))[:deficit]]
            self.li_is_sexworker[start] = True
        return

    def summary(self):
        """ Every property as a share of everyone alive, of men and women 15+, and of under-15s (as `tlo_baseline.py` summarizes TLO) """
        ppl = self.sim.people
        alive = ppl.alive.uids
        age = self.sim.demography.age_years[alive]
        female = ppl.female[alive]
        groups = {'all': alive, '15+M': alive[(age >= 15) & ~female], '15+F': alive[(age >= 15) & female], '<15': alive[age < 15]}
        out = {}
        for group, u in groups.items():
            for s in self.state_list:
                v = s[u]
                if isinstance(s, ss.CatArr):
                    out.update({f'{s.name}={k} {group}': float(np.mean(v == s.code(k))) for k in s.categories})
                elif s.name in DATES:
                    out[f'{s.name} set {group}'] = float(np.mean(~np.isnan(v)))
                else:
                    out[f'{s.name} {group}'] = float(np.mean(v))
        out['li_in_ed 5-19'] = float(self.li_in_ed[alive[(age >= 5) & (age <= 19)]].mean())
        out['n_sexworker'] = int(self.li_is_sexworker[alive].sum())
        return out
