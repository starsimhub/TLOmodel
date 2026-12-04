"""
Stunting: low height-for-age (HAZ) in children under 5, its onset, progression and natural recovery, and complementary
feeding for children found stunted at a first appointment (as TLO's `tlo.methods.stunting`). No deaths or disability of
its own: its effects come through Diarrhoea (and, in TLO, Labour).
"""
import numpy as np
import pandas as pd
import starsim as ss
from scipy.stats import norm
from tlo import logging

from tlo.core import DAYS_IN_YEAR, Module, read_pars, resources
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.wasting import PREVALENCE_GROUPS, preterm_and_size_rr

__all__ = ['Stunting']

logger = logging.getLogger('tlo.methods.stunting')
logger.setLevel(logging.INFO)

HAZ = ['HAZ<-3', '-3<=HAZ<-2', 'HAZ>=-2']
AGE_EDGES = np.array([0, 0.5, 1, 2, 3, 4]) # The age groups of the models: <0.5, 0.5-1, 1-2, 2-3, 3-4, 4-5 years


class Stunting(Module):
    """ Stunting ('-3<=HAZ<-2') and severe stunting ('HAZ<-3') in children under 5 """
    INIT_DEPENDENCIES = {'Demography', 'Diarrhoea', 'Hiv', 'NewbornOutcomes', 'Wasting'}

    def __init__(self, name='stunting', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_Stunting', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(ss.CatArr('un_HAZ_category', HAZ, default='HAZ>=-2'))
        self.rng = ss.random(name='stunting')
        self.feeding = HSI_Stunting_ComplementaryFeeding(self)
        return

    def init_post(self):
        """ The starting prevalence by age group, from the distributions of HAZ, scaled to the mix of risk factors in each (TLO's `initialise_population()`) """
        super().init_post()
        p = self.pars
        self.props = props_of(self.sim)
        code = self.sim.healthsystem.get_item_code_from_item_name
        self.items = dict(supplementary_feeding=code('Supplementary spread, sachet 92g/CAR-150'),
                          education_for_supplementary_feeding=code('Complementary feeding--education only drugs/supplies to service a client'))
        ppl = self.sim.people
        alive = ppl.alive.uids
        age = ppl.age[alive]
        for lo, hi in PREVALENCE_GROUPS:
            uids = alive[(age >= lo / 12) & (age < (1 + hi) / 12)]
            haz = norm(*p[f'prev_HAZ_distribution_age_{lo}_{hi}mo'])
            p_stunted = haz.cdf(p.haz_threshold_stunted)
            p_severe = haz.cdf(p.haz_threshold_severe_stunted) / p_stunted
            odds = self.init_odds_ratio(uids)
            mean = (odds / (1 + odds)).mean() if len(uids) else np.nan # The mean probability with an intercept of 1
            target = p_stunted / (1 - p_stunted)
            intercept = target / (mean / (1 - mean)) if not np.isnan(mean) else target
            stunted = uids[self.rng.rvs(uids) < intercept * odds / (1 + intercept * odds)]
            severe = self.rng.rvs(stunted) < p_severe
            self.un_HAZ_category[stunted] = np.where(severe, 0, 1)
        self.regular(self.poll, months=int(p.main_polling_frequency_months))
        self.regular(self.log, years=1)
        return

    def init_odds_ratio(self, uids):
        """ The odds ratio of being stunted at the start, by sex, wealth, and size and term at birth """
        p, props = self.pars, self.props
        wealth = props['li_wealth'][uids]
        out = np.where(props['sex'][uids] == props['sex'].code('M'), p.or_stunting_male, 1.0)
        out *= np.select([wealth == w for w in [2, 3, 4, 5]], [p[f'or_stunting_hhwealth_Q{w}'] for w in [2, 3, 4, 5]], 1.0)
        return out * preterm_and_size_rr(props, uids, p.or_stunting_SGA_and_term, p.or_stunting_SGA_and_preterm, p.or_stunting_preterm_and_AGA)

    def untreated_hiv(self, uids):
        props = self.props
        return props['hv_inf'][uids] & (props['hv_art'][uids] == props['hv_art'].code('not'))

    def by_age(self, age, values, beyond):
        i = np.searchsorted(AGE_EDGES, age, side='right') - 1
        return np.where(age >= self.pars.max_age_for_stunting_years, beyond, np.asarray(values, dtype=float)[np.clip(i, 0, 5)])

    def prob_becomes_stunted(self, uids):
        """ The chance a year of becoming stunted (TLO's `lm_prob_becomes_stunted`) """
        p, props = self.pars, self.props
        age = self.sim.people.age[uids]
        bf = props['nb_breastfeeding_status']
        status = bf[uids]
        out = self.by_age(age, p.base_inc_rate_stunting_by_agegp, 0.0)
        out *= np.where(props['li_wealth'][uids] == 1, 1.0, p.rr_stunting_wealth_level)
        out *= p.rr_stunting_per_diarrhoeal_episode ** props['gi_number_of_episodes'][uids]
        out *= np.where(props['un_ever_wasted'][uids], p.rr_stunting_prior_wasting, 1.0)
        out *= preterm_and_size_rr(props, uids, p.rr_stunting_SGA_and_term, p.rr_stunting_SGA_and_preterm, p.rr_stunting_preterm_and_AGA)
        out *= np.where(self.untreated_hiv(uids), p.rr_stunting_untreated_HIV, 1.0)
        out *= np.where(((status == bf.code('non_exclusive')) | (status == bf.code('none'))) & (age < 0.5), p.rr_stunting_no_exclusive_breastfeeding, 1.0)
        out *= np.where((status == bf.code('none')) & (age >= 0.5) & (age < 2.0), p.rr_stunting_no_continued_breastfeeding, 1.0)
        return out

    def prob_progression(self, uids):
        """ The chance a year of severe stunting, for the stunted (TLO's `lm_prob_progression_to_severe_stunting`) """
        p = self.pars
        out = self.by_age(self.sim.people.age[uids], p.r_progression_severe_stunting_by_agegp, 1.0)
        out *= np.where(self.props['un_ever_wasted'][uids], p.rr_progress_severe_stunting_if_prior_wasting, 1.0)
        # TLO bug (kept to match TLO): uses rr_stunting_untreated_HIV, so rr_progress_severe_stunting_untreated_HIV is never used; fix: p.rr_progress_severe_stunting_untreated_HIV
        return out * np.where(self.untreated_hiv(uids), p.rr_stunting_untreated_HIV, 1.0)

    def happens(self, uids, annual_prob, days):
        """ Who has an event in the next `days`, given its chance a year (TLO's `apply_model()`) """
        prob = 1.0 - (1.0 - np.minimum(annual_prob, 1.0)) ** (days / DAYS_IN_YEAR)
        return uids[prob > self.rng.rvs(uids)]

    def poll(self):
        """ TLO's `StuntingPollingEvent`: onset, natural recovery by one category, and progression to severe """
        p = self.pars
        months = int(p.main_polling_frequency_months)
        alive = self.sim.people.alive.uids
        days = self.days_from_now(months=months) - self.day
        young = alive[self.sim.people.age[alive] < p.max_age_for_stunting_years]
        haz = self.un_HAZ_category[young]
        well = young[haz == 2]
        onset = self.happens(well, self.prob_becomes_stunted(well), days)
        self.un_HAZ_category[onset] = '-3<=HAZ<-2'
        stunted = young[haz != 2] # Not those stunted just now
        recover = self.happens(stunted, np.full(len(stunted), 1.0 - np.exp(-1.0 / p.mean_years_to_1stdev_natural_improvement_in_stunting)), days)
        self.recover(recover)
        moderate = young[(haz == 1) & ~np.isin(young, recover)]
        self.un_HAZ_category[self.happens(moderate, self.prob_progression(moderate), days)] = 'HAZ<-3'

    def recover(self, uids):
        """ Up one category: severe to stunted, stunted to not stunted """
        self.un_HAZ_category[uids] = self.un_HAZ_category[uids] + 1

    def log(self):
        """ TLO's `StuntingLoggingEvent`: the number of children in each category by single year of age """
        max_age = int(self.pars.max_age_for_stunting_years)
        alive = self.sim.people.alive.uids
        years = self.sim.demography.age_years[alive]
        rows = years < max_age
        counts = np.bincount(years[rows] * len(HAZ) + self.un_HAZ_category[alive[rows]], minlength=max_age * len(HAZ))
        data = {str((a, h)): int(counts[a * len(HAZ) + j]) for a in range(max_age) for j, h in enumerate(HAZ)}
        logger.info(key='prevalence', data=data, description='Current number of children in each stunting category by single year of age.')

    def do_at_generic_first_appt(self, uids, hsi):
        """ A stunted child under 5 (inclusive) may be found and sent for complementary feeding """
        p = self.pars
        uids = uids[(self.sim.demography.age_years[uids] <= p.max_age_for_stunting_years) & (self.un_HAZ_category[uids] != 2)]
        found = uids[p.prob_stunting_diagnosed_at_generic_appt > self.rng.rvs(uids)]
        self.sim.healthsystem.schedule(self.feeding, found, priority=2)


class HSI_Stunting_ComplementaryFeeding(HSI):
    """ Supplementary food if available, else education only, each with a chance of moving the child up a category; again in 6 months """
    TREATMENT_ID = 'Undernutrition_Feeding'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'U5Malnutr': 1}]

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        uids = uids[(m.sim.demography.age_years[uids] < p.max_age_for_stunting_years) & (m.un_HAZ_category[uids] != 2)]
        food = self.get_consumables(uids, m.items['supplementary_feeding'])
        self.get_consumables(uids[~food], m.items['education_for_supplementary_feeding'])
        prob = np.where(food, p.effectiveness_of_food_supplementation_in_stunting_reduction, p.effectiveness_of_complementary_feeding_education_in_stunting_reduction)
        m.recover(uids[prob > m.rng.rvs(uids)])
        self.hs.schedule(self, uids, topen=m.days_from_now(months=int(p.followup_appointment_months)), priority=2)


class StuntingPropertiesOfOtherModules(Module):
    """ The properties of other modules that this one reads, with fixed values, in their place (for tests) """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Hiv', 'Wasting', 'Diarrhoea'}

    def __init__(self, name='stuntingpropertiesofothermodules', **kwargs):
        super().__init__(name=name)
        self.define_states(
            ss.BoolArr('hv_inf'), ss.CatArr('hv_art', ['not', 'on_VL_suppressed', 'on_not_VL_suppressed'], default='not'),
            ss.CatArr('nb_low_birth_weight_status', ['extremely_low_birth_weight', 'very_low_birth_weight', 'low_birth_weight', 'normal_birth_weight'], default='normal_birth_weight'),
            ss.CatArr('nb_size_for_gestational_age', ['small_for_gestational_age', 'average_for_gestational_age'], default='average_for_gestational_age'),
            ss.BoolArr('nb_late_preterm'), ss.BoolArr('nb_early_preterm'),
            ss.CatArr('nb_breastfeeding_status', ['none', 'non_exclusive', 'exclusive'], default='exclusive'),
            ss.BoolArr('un_ever_wasted'), ss.IntArr('gi_number_of_episodes', default=0),
        )
