"""
Chronic obstructive pulmonary disease: lung function, exacerbations, inhalers and oxygen (as TLO's `tlo.methods.copd`)
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import AGE_RANGES, Cause, Module, read_pars, resources
from tlo.methods.healthsystem import HSI, LEVELS
from tlo.methods.symptommanager import Symptom

__all__ = ['Copd']

logger = logging.getLogger('tlo.methods.copd')
logger.setLevel(logging.INFO)

LUNG_FUNCTION = list(range(7)) # 0 (perfect) to 6 (end-stage COPD)
GBD = 'Chronic obstructive pulmonary disease'


def first_appt_level(hsi):
    """
    The facility level of the first appointment someone was seen at (set by the health system for each `apply()`, since
    routine first appointments may be at levels 0 to 2), or else the HSI's own level
    """
    return getattr(hsi, 'level', None) or hsi.FACILITY_LEVEL


def by_level(uids, info, levels):
    """ The people at each facility level, for HSIs whose `info` is the index of their level in `levels` """
    for i in np.unique(info):
        yield levels[i], info == i


class Copd(Module):
    """
    COPD: lung function worsens one category at a time, every 3 months; each period brings a chance of a moderate
    exacerbation (breathlessness, care at a first appointment) and of a severe one (an emergency, which may kill the
    next day unless oxygen is given)
    """
    INIT_DEPENDENCIES = {'HealthSystem', 'Lifestyle', 'SymptomManager'}
    CAUSES_OF_DEATH = {f'COPD_cat{c}': Cause('COPD', GBD) for c in LUNG_FUNCTION}
    CAUSES_OF_DISABILITY = {'COPD': Cause('COPD', GBD)}
    SYMPTOMS = [Symptom('breathless_moderate'), Symptom.emergency('breathless_severe')]
    DISABILITY = np.array([0.0, 0.0, 0.0, 0.0, 0.02, 0.2, 0.4]) # By lung function
    ITEMS = {'bronchodilater_inhaler': 'Salbutamol Inhaler 100mcg/dose - 200 doses ', 'oxygen': 'Oxygen, 1000 liters, primarily with oxygen cylinders',
             'aminophylline': 'Aminophylline 100mg, tablets', 'amoxycillin': 'Amoxycillin 250mg_1000_CMST', 'prednisolone': 'Prednisolone 5mg_100_CMST'}
    DEATH_AGES = [(80, 200, 'ge80'), (70, 79, '7079'), (60, 69, '6069'), (50, 59, '5059'), (40, 49, '4049'), (30, 39, '3039'), (0, 29, 'lt30')]

    def __init__(self, name='copd', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_COPD', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.CatArr('ch_lungfunction', LUNG_FUNCTION, default=0),
            ss.BoolArr('ch_will_die_this_episode'),
            ss.BoolArr('ch_has_inhaler'),
            ss.FloatArr('ti_moderate_exacerbation'), # Days of the exacerbations and death TLO schedules as events
            ss.FloatArr('ti_severe_exacerbation'),
            ss.FloatArr('ti_copd_death'),
        )
        p = self.pars
        self.rng = ss.random(name='copd')
        self.rng_init = {f'{tob}_{ages}': ss.choice(a=7, p=p[f'prob_{tob}_lung_func_{ages}'], name=f'copd_init_{tob}_{ages}')
                         for tob in ['tob', 'not_tob'] for ages in ['15_39', '40_59', 'gr59']}
        self.inhaler_hsi = HSI_Copd_InhalerDispensation(self)
        self.moderate_hsi = HSI_Copd_TreatmentOnModerateExacerbation(self)
        self.severe_hsi = HSI_Copd_TreatmentOnSevereExacerbation(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        self.item_codes = {k: self.sim.healthsystem.get_item_code_from_item_name(v) for k, v in self.ITEMS.items()}
        uids = self.sim.people.alive.uids
        age = self.sim.demography.age_years[uids]
        tob = self.sim.lifestyle.li_tob[uids]
        groups = {'15_39': (age >= p.min_age_lung_function_assessment) & (age <= p.age_group_1_max),
                  '40_59': (age >= p.age_group_1_max + 1) & (age <= p.age_group_2_max), 'gr59': age >= p.age_group_3_min}
        for ages, rows in groups.items():
            for name, smokes in [('not_tob', ~tob), ('tob', tob)]:
                these = uids[rows & smokes]
                self.ch_lungfunction[these] = self.rng_init[f'{name}_{ages}'].rvs(these)
        self.regular(self.poll, months=int(p.main_polling_frequency_months))
        return

    def death_prob(self, uids):
        """ The chance of dying of a severe exacerbation, by age (TLO's `__Prob_Will_Die_SevereExacerbation__`) """
        age = self.sim.demography.age_years[uids]
        out = np.zeros(len(uids))
        for lo, hi, key in self.DEATH_AGES:
            out[(age >= lo) & (age <= hi)] = self.pars[f'prob_will_die_sev_exacerbation_{key}']
        return out

    def step(self):
        self.do_events()
        return

    def poll(self):
        """ TLO's `CopdPollEvent`: progression of lung function, exacerbations in the next 3 months, and the log """
        p = self.pars
        alive = self.sim.people.alive.uids
        lf = self.ch_lungfunction[alive]
        ls = self.sim.lifestyle
        can = (self.sim.demography.age_years[alive] >= p.min_age_lung_function_assessment) & (lf != LUNG_FUNCTION[-1])
        el = alive[can]
        prob = p.prob_progress_to_next_cat * p.rel_risk_progress_per_higher_cat ** self.ch_lungfunction[el]
        prob = prob * np.where(ls.li_tob[el], p.rel_risk_tob, 1) * np.where(ls.li_wood_burn_stove[el], p.rel_risk_wood_burn_stove, 1)
        up = el[self.rng.rvs(el) < prob]
        self.ch_lungfunction[up] = self.ch_lungfunction[up] + 1

        today = self.date.to_pandas()
        n_days = (today + pd.DateOffset(months=int(p.main_polling_frequency_months)) - today).days
        lf = self.ch_lungfunction[alive]
        for kind, probs in [('moderate', p.prob_mod_exacerb), ('severe', p.prob_sev_exacerb)]:
            gets = alive[self.rng.rvs(alive) < np.array(probs)[lf]]
            getattr(self, f'ti_{kind}_exacerbation')[gets] = self.day + np.floor(self.rng.rvs(gets) * n_days) # TLO's random_date()
        self.log_prevalence(alive)
        return

    def do_events(self):
        """ The exacerbations (TLO's `CopdExacerbationEvent`) and deaths (`CopdDeath`) due today """
        p = self.pars
        sm = self.sim.symptommanager
        for kind in ['moderate', 'severe']:
            ti = getattr(self, f'ti_{kind}_exacerbation')
            due = (ti == self.day).uids
            if not len(due):
                continue
            ti[due] = np.nan
            sm.change_symptom(due, f'breathless_{kind}', '+', self, duration_in_days=int(p.exacerbation_symptom_duration_days))
            if kind == 'severe':
                dies = due[self.rng.rvs(due) < self.death_prob(due)]
                self.ch_will_die_this_episode[dies] = True
                self.ti_copd_death[dies] = self.day + int(p.death_delay_days)
        due = (self.ti_copd_death == self.day).uids
        if len(due):
            self.ti_copd_death[due] = np.nan
            dies = due[self.ch_will_die_this_episode[due]]
            lf = self.ch_lungfunction[dies]
            for c in np.unique(lf):
                self.sim.demography.do_death(dies[lf == c], f'COPD_cat{c}')
        return

    def log_prevalence(self, alive):
        """ The 'copd_prevalence' log: the number alive by sex, age range, tobacco and lung function """
        d = self.sim.demography
        tob = self.sim.lifestyle.li_tob[alive].astype(int)
        tobs = np.unique(tob)
        dims = [('sex', d.sex.categories, d.sex[alive]), ('age_range', AGE_RANGES, d.age_range[alive]),
                ('li_tob', [bool(t) for t in tobs], np.searchsorted(tobs, tob)), ('ch_lungfunction', LUNG_FUNCTION, self.ch_lungfunction[alive])]
        shape = [len(cats) for _, cats, _ in dims]
        counts = np.bincount(np.ravel_multi_index([x for _, _, x in dims], shape), minlength=np.prod(shape)).reshape(shape)
        data = {'|'.join(f'{name}={cats[i]}' for (name, cats, _), i in zip(dims, idx)): int(counts[idx]) for idx in np.ndindex(*shape)}
        logger.info(key='copd_prevalence', description='Proportion of alive persons in each COPD category currently (by age and sex)', data=data)

    def report_daly_values(self):
        return self.DISABILITY[self.ch_lungfunction[self.sim.people.alive.uids]]

    def first_appt(self, uids, hsi):
        """ Someone breathless gets an inhaler if they have none, and treatment for the exacerbation """
        sm = self.sim.symptommanager
        hs = self.sim.healthsystem
        moderate, severe = sm.has(uids, 'breathless_moderate'), sm.has(uids, 'breathless_severe')
        level = first_appt_level(hsi)
        hs.schedule(self.inhaler_hsi, uids[(moderate | severe) & ~self.ch_has_inhaler[uids]], level=level, info=LEVELS.index(level))
        hs.schedule(self.moderate_hsi, uids[moderate])
        hs.schedule(self.severe_hsi, uids[severe])

    def do_at_generic_first_appt(self, uids, hsi):
        self.first_appt(uids[self.sim.demography.age_years[uids] > self.pars.min_age_first_appt], hsi)

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        self.first_appt(uids, hsi)

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_with_poor_ch_lungfunction': self.count_by_sex_and_age(np.isin(self.ch_lungfunction[alive], [4, 5, 6]))}


class HSI_Copd_InhalerDispensation(HSI):
    """ An inhaler for someone without one, if available (at the level of the first appointment: `LEVELS[info]`) """
    TREATMENT_ID = 'Copd_Treatment'
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{}]

    def apply(self, uids, info):
        m = self.module
        for level, rows in by_level(uids, info, LEVELS):
            these = uids[rows]
            available = self.get_consumables(these, {m.item_codes['bronchodilater_inhaler']: 1}, level=level)
            m.ch_has_inhaler[these[available & ~m.ch_has_inhaler[these]]] = True


class HSI_Copd_TreatmentOnModerateExacerbation(HSI):
    """ Community care for a moderate exacerbation: a bronchodilator, if available (with no effect in the model) """
    TREATMENT_ID = 'Copd_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        self.add_equipment(uids, {'Incentive spirometers', 'Analyser, Blood Gas'})
        self.get_consumables(uids, {self.module.item_codes['bronchodilater_inhaler']: 1})


class HSI_Copd_TreatmentOnSevereExacerbation(HSI):
    """
    Oxygen for a severe exacerbation, which may prevent death; without oxygen, a referral to the next level (1a, then
    1b, then 2), the same day; `info` is the index of the level
    """
    TREATMENT_ID = 'Copd_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]
    LEVELS = ['1a', '1b', '2']
    EQUIPMENT_USED = {'Oxygen cylinder, with regulator', 'Nasal Prongs', 'Drip stand', 'Infusion pump', 'Incentive spirometers',
                      'Analyser, Blood Gas', 'Ambu bag, adult with mask', 'Postural Drainage Couch', 'Resuscitator'}

    def __init__(self, module):
        super().__init__(module)
        self.BEDDAYS_FOOTPRINT = {'general_bed': int(module.pars.beddays_severe_exacerbation)}

    def apply(self, uids, info):
        m = self.module
        oxygen = {m.item_codes['oxygen']: 23_040} # 8 L a minute for 2 days
        for level, rows in by_level(uids, info, self.LEVELS):
            these, i = uids[rows], self.LEVELS.index(level)
            ok = self.get_consumables(these, oxygen, level=level)
            if i + 1 < len(self.LEVELS):
                self.hs.schedule(self, these[~ok], level=self.LEVELS[i + 1], info=i + 1)
                # Not kept from TLO (the engine can't yet): TLO reschedules the HSI object itself, which moves it to the new
                # level before it is logged, so the appointment that referred someone is logged (and uses staff time) there
            given = these[ok]
            has_oxygen = self.get_consumables(given, oxygen, level=level) # Asked again, as TLO
            self.get_consumables(given, {m.item_codes['aminophylline']: 600}, level=level)
            # Oxygen saves a life with eff_oxygen times the chance of death (TLO's `__Prob_OxygenEffect_On_Mortality__`)
            saved = has_oxygen & (m.rng.rvs(given) < m.pars.eff_oxygen * m.death_prob(given))
            self.add_equipment(given, self.EQUIPMENT_USED)
            m.ch_will_die_this_episode[given[saved]] = False
