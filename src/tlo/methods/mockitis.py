"""A made-up infectious disease: an example of a disease module, with symptoms, care and disability."""
import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.core import DAYS_IN_YEAR, Cause, Module
from tlo.methods.healthsystem import HSI
from tlo.methods.symptommanager import Symptom

__all__ = ['Mockitis']

logger = logging.getLogger('tlo.methods.mockitis')

SYMPTOMS = ['weird_sense_of_deja_vu', 'coughing_and_irritable', 'extreme_pain_in_the_nose'] # Or none


class Mockitis(Module):
    """ Infects people in proportion to its prevalence; kills those not cured after some years """
    INIT_DEPENDENCIES = {'Demography', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'Mockitis': Cause('Mockitis_Disability_And_Death')}
    CAUSES_OF_DISABILITY = {'Mockitis': Cause('Mockitis_Disability_And_Death')}
    SYMPTOMS = [Symptom(SYMPTOMS[0]), Symptom(SYMPTOMS[1]), Symptom.emergency(SYMPTOMS[2])] # The first two don't affect care seeking

    def __init__(self, name='mockitis', **kwargs):
        super().__init__(name=name)
        self.define_pars(p_infection=0.001, p_cure=0.99, initial_prevalence=0.5, prob_symptoms=[0.25, 0.25, 0.25, 0.25]) # No symptoms, or each of SYMPTOMS
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('mi_is_infected', label='Infected now'),
            ss.CatArr('mi_status', ['N', 'C', 'P'], default='N', label='Infected never, currently or previously'),
            ss.FloatArr('mi_date_infected', label='Day of the latest infection'),
            ss.FloatArr('mi_scheduled_date_death', label='Day of death if not cured'),
            ss.FloatArr('mi_date_cure', label='Day of cure'),
        )
        self.rng = ss.random(name='mockitis')
        self.cons_code = 0
        self.severe_hsi = HSI_Mockitis_PresentsForCareWithSevereSymptoms(self)
        self.treatment_hsi = HSI_Mockitis_StartTreatment(self)
        self.monitoring_hsi = HSI_Mockitis_TreatmentMonitoring(self)

    def init_post(self):
        super().init_post()
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = {s: hb.get_daly_weight(code) for s, code in zip(SYMPTOMS, [48, 49, 50])}
        alive = self.sim.people.alive.uids
        infected = alive[self.rng.rvs(alive) < self.pars.initial_prevalence]
        self.infect(infected, years_to_death=self.exponential(infected, 20), duration_in_days=20)
        self.mi_date_infected[infected] = -self.exponential(infected, 5) * DAYS_IN_YEAR
        self.regular(self.poll, months=1, start=pd.DateOffset(months=1))
        self.regular(self.log, months=6, start=pd.DateOffset(months=6))

    def exponential(self, uids, mean):
        return -mean * np.log(1 - self.rng.rvs(uids))

    def infect(self, uids, years_to_death, **symptoms):
        """ Infect people, with a symptom (or none) and a day of death """
        self.mi_is_infected[uids] = True
        self.mi_status[uids] = 'C'
        self.mi_date_infected[uids] = self.day
        self.mi_scheduled_date_death[uids] = np.floor(self.day + years_to_death * DAYS_IN_YEAR)
        self.mi_date_cure[uids] = np.nan
        which = np.searchsorted(np.cumsum(self.pars.prob_symptoms), self.rng.rvs(uids), side='right')
        for i, s in enumerate(SYMPTOMS):
            self.sim.symptommanager.change_symptom(uids[which == i + 1], s, '+', self, **symptoms)

    def poll(self):
        """ New infections, with symptoms starting 1-5 days later """
        alive = self.sim.people.alive.uids
        n_inf, susc = self.mi_is_infected[alive].sum(), alive[self.mi_status[alive] == self.mi_status.code('N')]
        prevalence = n_inf / (n_inf + len(susc)) if n_inf + len(susc) else 0
        new = susc[self.rng.rvs(susc) < prevalence]
        onset = self.day + 1 + np.floor(self.rng.rvs(new) * 5)
        for day in np.unique(onset):
            self.infect(new[onset == day], years_to_death=5, date_of_onset=int(day), duration_in_days=30)

    def step(self):
        due = (self.mi_scheduled_date_death == self.day).uids
        self.sim.demography.do_death(due[self.mi_is_infected[due]], 'Mockitis')

    def on_birth(self, mothers, children):
        """ Infected if their mother is """
        known = mothers >= 0
        infected = children[known][self.mi_is_infected[mothers[known]]]
        self.infect(infected, years_to_death=self.exponential(infected, 10))

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        return sum(self.sim.symptommanager.has(alive, s) * w for s, w in self.daly_wts.items())

    def report_summary_stats(self):
        return {'infected': self.count_by_sex_and_age(self.mi_is_infected[self.sim.people.alive.uids])}

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        sick = uids[self.sim.symptommanager.has(uids, 'extreme_pain_in_the_nose')]
        self.sim.healthsystem.schedule(self.severe_hsi, sick, topen=self.day, priority=1)

    def log(self):
        alive = self.sim.people.alive.uids
        since = self.days_from_now(months=-6)
        infected = int(self.mi_is_infected[alive].sum())
        logger.info(key='summary', data={'TotalInf': infected, 'PropInf': infected / self.sim.people.uid.len_used,
                                         'PrevMonth': int((self.mi_date_infected[alive] > since).sum()), 'Cured': int((self.mi_date_cure[alive] > since).sum())})
        counts = {s: int((self.mi_status[alive] == i).sum()) for i, s in enumerate(self.mi_status.categories)}
        logger.info(key='status_counts', data={'N': 0, 'T1': 0, 'T2': 0, 'P': 0, **counts})


class HSI_Mockitis_PresentsForCareWithSevereSymptoms(HSI):
    """ The first appointment of someone with severe symptoms, who starts treatment at the next """
    TREATMENT_ID = 'Mockitis_PresentsForCareWithSevereSymptoms'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        self.hs.schedule(self.module.treatment_hsi, uids, priority=2)

    def did_not_run(self, uids, info):
        return np.zeros(len(uids), dtype=bool) # Not tried again


class HSI_Mockitis_StartTreatment(HSI):
    """ Treatment, which may cure, and a follow-up appointment """
    TREATMENT_ID = 'Mockitis_Treatment_Initiation'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1, 'NewAdult': 1}]

    def apply(self, uids, info):
        m = self.module
        works = uids[m.rng.rvs(uids) < m.pars.p_cure]
        cured = works[self.get_consumables(works, m.cons_code)]
        m.mi_is_infected[cured] = False
        m.mi_status[cured] = 'P'
        m.mi_scheduled_date_death[cured] = np.nan
        m.mi_date_cure[cured] = m.day
        self.sim.symptommanager.clear_symptoms(cured, m)
        m.monitoring_hsi.schedule(uids)


class HSI_Mockitis_TreatmentMonitoring(HSI):
    """ A follow-up appointment every six months, which does nothing """
    TREATMENT_ID = 'Mockitis_TreatmentMonitoring'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1, 'NewAdult': 1}]

    def schedule(self, uids):
        day = self.module.days_from_now(months=6)
        self.hs.schedule(self, uids, topen=day, tclose=day + 14, priority=2)

    def apply(self, uids, info):
        self.schedule(uids)
