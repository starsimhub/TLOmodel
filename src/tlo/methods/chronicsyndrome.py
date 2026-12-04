"""A made-up chronic disease: an example of a disease module, with symptoms, emergency care and outreach."""
import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.core import DAYS_IN_YEAR, Cause, Module
from tlo.methods.healthsystem import HSI
from tlo.methods.symptommanager import Symptom

__all__ = ['ChronicSyndrome']

logger = logging.getLogger('tlo.methods.chronicsyndrome')


class ChronicSyndrome(Module):
    """ Begins at a constant rate; kills those not cured after some years """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'ChronicSyndrome': Cause('ChronicSyndrome_Disability_And_Death')}
    CAUSES_OF_DISABILITY = {'ChronicSyndrome': Cause('ChronicSyndrome_Disability_And_Death')}
    SYMPTOMS = [Symptom('inappropriate_jokes', odds_ratio_health_seeking_in_adults=3.0), Symptom.emergency('craving_sandwiches', which='adults')]

    def __init__(self, name='chronicsyndrome', **kwargs):
        super().__init__(name=name)
        self.define_pars(p_acquisition_per_year=0.10, p_cure=0.10, initial_prevalence=0.30, prob_of_symptoms={'inappropriate_jokes': 0.95, 'craving_sandwiches': 0.5},
                         prob_dev_severe_symptoms_per_year=0.50, prob_severe_symptoms_seek_emergency_care=0.95)
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('cs_has_cs', label='Has it now'),
            ss.CatArr('cs_status', ['N', 'C', 'P'], default='N', label='Has it never, currently or previously'),
            ss.FloatArr('cs_date_acquired', label='Day it began'),
            ss.FloatArr('cs_scheduled_date_death', label='Day of death if not cured'),
            ss.FloatArr('cs_date_cure', label='Day of cure'),
        )
        self.rng = ss.random(name='chronicsyndrome')
        self.emergency_hsi = HSI_ChronicSyndrome_SeeksEmergencyCareAndGetsTreatment(self)
        self.outreach_hsi = HSI_ChronicSyndrome_Outreach_Individual(self)

    def init_post(self):
        super().init_post()
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = {'inappropriate_jokes': hb.get_daly_weight(86), 'craving_sandwiches': hb.get_daly_weight(87)}
        alive = self.sim.people.alive.uids
        cases = alive[self.rng.rvs(alive) < self.pars.initial_prevalence]
        self.acquire(cases)
        self.cs_date_acquired[cases] = -self.exponential(cases, 10) * DAYS_IN_YEAR
        self.regular(self.poll, months=1, start=pd.DateOffset(months=1))
        self.regular(self.outreach, years=1000, start=pd.DateOffset(months=6))
        self.regular(self.behaviour_change, years=1000)

    def exponential(self, uids, mean):
        return -mean * np.log(1 - self.rng.rvs(uids))

    def acquire(self, uids):
        self.cs_has_cs[uids] = True
        self.cs_status[uids] = 'C'
        self.cs_date_acquired[uids] = self.day
        self.cs_scheduled_date_death[uids] = np.floor(self.day + self.exponential(uids, 20) * DAYS_IN_YEAR)
        self.cs_date_cure[uids] = np.nan
        for s, prob in self.pars.prob_of_symptoms.items(): # Each independently
            self.sim.symptommanager.change_symptom(uids[self.rng.rvs(uids) < prob], s, '+', self)

    def poll(self):
        """ New cases, and severe symptoms among the rest """
        alive = self.sim.people.alive.uids
        well = alive[~self.cs_has_cs[alive]]
        self.acquire(well[self.rng.rvs(well) < self.pars.p_acquisition_per_year / 12])
        mild = alive[self.cs_has_cs[alive] & ~self.sim.symptommanager.has(alive, 'craving_sandwiches')]
        severe = mild[self.rng.rvs(mild) < self.pars.prob_dev_severe_symptoms_per_year / 12]
        self.sim.symptommanager.change_symptom(severe, 'craving_sandwiches', '+', self)

    def step(self):
        due = (self.cs_scheduled_date_death == self.day).uids
        self.sim.demography.do_death(due[self.cs_has_cs[due]], 'ChronicSyndrome')

    def outreach(self):
        """ Outreach to every woman """
        alive = self.sim.people.alive.uids
        self.sim.healthsystem.schedule(self.outreach_hsi, alive[self.sim.people.female[alive]], priority=1)

    def behaviour_change(self):
        """ A change in everyone's behaviour that halves the risk """
        self.pars.p_acquisition_per_year *= 0.5

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        return sum(self.sim.symptommanager.has(alive, s) * w for s, w in self.daly_wts.items())

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        sick = uids[self.sim.symptommanager.has(uids, 'craving_sandwiches')]
        self.sim.healthsystem.schedule(self.emergency_hsi, sick, topen=self.day, priority=1)


class HSI_ChronicSyndrome_SeeksEmergencyCareAndGetsTreatment(HSI):
    """ Emergency care for severe symptoms, with treatment, which may cure """
    TREATMENT_ID = 'ChronicSyndrome_SeeksEmergencyCareAndGetsTreatment'
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        cured = uids[m.rng.rvs(uids) < m.pars.p_cure]
        m.cs_has_cs[cured] = False
        m.cs_status[cured] = 'P'
        m.cs_scheduled_date_death[cured] = np.nan
        m.cs_date_cure[cured] = m.day
        self.sim.symptommanager.clear_symptoms(cured, m)


class HSI_ChronicSyndrome_Outreach_Individual(HSI):
    """ An outreach visit, which takes twice the time expected """
    TREATMENT_ID = 'ChronicSyndrome_Outreach_Individual'
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{'ConWithDCSA': 0.5}, {'ConWithDCSA': 1.0}]

    def apply(self, uids, info):
        return np.ones(len(uids), dtype=int) # The second footprint
