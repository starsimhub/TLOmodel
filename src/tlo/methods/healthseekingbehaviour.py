"""
Seeking care for symptoms, and the generic first appointments where modules see the people who come (as TLO's
`tlo.methods.healthseekingbehaviour` and `tlo.methods.hsi_generic_first_appts`)

A module that acts at a first appointment defines `do_at_generic_first_appt(uids, hsi)` and/or
`do_at_generic_first_appt_emergency(uids, hsi)`, called with everyone seen that day at once.
"""
import numpy as np
import starsim as ss

from tlo.core import Module, read_pars, resources
from tlo.methods.healthsystem import HSI

__all__ = ['HealthSeekingBehaviour', 'HSI_GenericNonEmergencyFirstAppt', 'HSI_GenericEmergencyFirstAppt', 'HSI_EmergencyCare_SpuriousSymptom']


class _GenericFirstAppt(HSI):
    """ A first appointment: every module that wants to sees the people who came """
    hook = None

    def apply(self, uids, info):
        for mod in self.sim.custom.values():
            fn = getattr(mod, self.hook, None)
            if fn is not None:
                fn(uids, self)
        return


class HSI_GenericNonEmergencyFirstAppt(_GenericFirstAppt):
    TREATMENT_ID = 'FirstAttendance_NonEmergency'
    FACILITY_LEVEL = '0'
    hook = 'do_at_generic_first_appt'


class HSI_GenericEmergencyFirstAppt(_GenericFirstAppt):
    TREATMENT_ID = 'FirstAttendance_Emergency'
    FACILITY_LEVEL = '1b'
    hook = 'do_at_generic_first_appt_emergency'


class HSI_EmergencyCare_SpuriousSymptom(HSI):
    TREATMENT_ID = 'FirstAttendance_SpuriousEmergencyCare'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'AccidentsandEmerg': 1}]

    def apply(self, uids, info):
        sm = self.sim.symptommanager
        sm.change_symptom(uids, 'spurious_emergency_symptom', '-', sm)


class HealthSeekingBehaviour(Module):
    """
    Each day, people whose symptoms began seek care or not, as emergency or routine first appointments

    Args:
        force_any_symptom_to_lead_to_healthcareseeking (bool): everyone with a symptom seeks care at once (default: the resource file's value)
    """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    ADDITIONAL_DEPENDENCIES = {'Lifestyle'}
    PINNED = 2 # TLO's poll runs late in the day (priority LAST_HALF_OF_DAY), before the health system
    def __init__(self, name='healthseekingbehaviour', path=resources, force_any_symptom_to_lead_to_healthcareseeking=None, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_HealthSeekingBehaviour.csv'))
        self.update_pars(**kwargs)
        self.rng_seek = ss.random(name='seeks_care')
        self.rng_emergency = ss.random(name='seeks_emergency_care')
        self.rng_delay = ss.randint(0, self.pars.max_days_delay_to_generic_HSI_after_symptoms + 1, name='care_delay')
        self.rng_level = ss.choice(a=4, p=self.pars.prob_non_emergency_care_seeking_by_level, name='care_level')
        self.non_emergency = HSI_GenericNonEmergencyFirstAppt(self)
        self.emergency = HSI_GenericEmergencyFirstAppt(self)
        self.spurious = HSI_EmergencyCare_SpuriousSymptom(self)
        return

    @property
    def force(self):
        arg = self._made_with[1].get('force_any_symptom_to_lead_to_healthcareseeking') # The argument overrides the parameter, as TLO
        return bool(self.pars.force_any_symptom_to_lead_to_healthcareseeking if arg is None else arg)

    def odds_of_seeking_care(self, uids, group, symptoms):
        """ The odds of seeking care for each person, as TLO's `predict_healthcareseeking()` """
        p = self.pars
        d = self.sim.demography
        ls = self.sim.lifestyle
        age = d.age_years[uids]
        odds = np.full(len(uids), p[f'baseline_odds_of_healthcareseeking_{group}'])
        if group == 'children':
            odds[age >= 5] *= p.odds_ratio_children_age_5to14
        else:
            odds[(age >= 35) & (age <= 59)] *= p.odds_ratio_adults_age_35to59
            odds[age >= 60] *= p.odds_ratio_adults_age_60plus
        odds[ls.li_urban[uids]] *= p[f'odds_ratio_{group}_setting_urban']
        odds[d.sex[uids] == d.sex.code('F')] *= p[f'odds_ratio_{group}_sex_Female']
        region = d.region_of_residence[uids]
        odds[region == d.region_of_residence.code('Central')] *= p[f'odds_ratio_{group}_region_Central']
        odds[region == d.region_of_residence.code('Southern')] *= p[f'odds_ratio_{group}_region_Southern']
        wealth = ls.li_wealth[uids]
        odds[(wealth == ls.li_wealth.code(1)) | (wealth == ls.li_wealth.code(2))] *= p[f'odds_ratio_{group}_wealth_higher']
        sm = self.sim.symptommanager
        for s in symptoms:
            odds[sm.has(uids, s)] *= sm.symptoms[s].odds_ratio[group]
        return odds

    def step(self):
        """ TLO's `HealthSeekingBehaviourPoll`, which runs daily after the other modules and before the health system """
        sm = self.sim.symptommanager
        hs = self.sim.healthsystem
        new = sm.get_newly_onset()
        if not len(new):
            return
        adult = self.sim.demography.age_years[new] >= 15
        for group, uids in [('children', new[~adult]), ('adults', new[adult])]:
            symptoms = [s for s, sym in sm.symptoms.items() if not sym.no_healthcareseeking[group]]
            any_symptom = np.zeros(len(uids), dtype=bool)
            for s in symptoms:
                any_symptom |= sm.has(uids, s)
            if self.force:
                seek = uids[any_symptom]
            else:
                cand = uids[any_symptom]
                odds = self.odds_of_seeking_care(cand, group, symptoms)
                seek = cand[self.rng_seek.rvs(cand) < 1 / (1 + 1 / odds)]
                seek = ss.uids(np.union1d(seek, uids[hs.hs_is_inpatient[uids]]))
            p_emerg = np.zeros(len(seek))
            for s in symptoms:
                p_emerg = np.maximum(p_emerg, sm.has(seek, s) * sm.symptoms[s].prob_emergency[group])
            emerg = p_emerg > self.rng_emergency.rvs(seek)
            hs.schedule(self.emergency, seek[emerg], topen=self.day)
            routine = seek[~emerg]
            delay = 0 if self.force else self.rng_delay.rvs(routine)
            level = self.rng_level.rvs(routine)
            for i, lvl in enumerate(['0', '1a', '1b', '2']):
                rows = level == i
                hs.schedule(self.non_emergency, routine[rows], topen=self.day + (delay[rows] if np.ndim(delay) else delay), level=lvl)
        return

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ Emergency care for a spurious emergency symptom """
        spurious = uids[self.sim.symptommanager.has(uids, 'spurious_emergency_symptom')]
        self.sim.healthsystem.schedule(self.spurious, spurious, topen=self.day)
