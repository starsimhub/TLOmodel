"""
Symptoms, and which modules cause them (as TLO's `tlo.methods.symptommanager`)

Each symptom is a state `sy_<name>` holding, for each person, a bitmask of the modules causing it (as TLO's bitsets).
Modules declare the symptoms they can cause as a class attribute, `SYMPTOMS = [Symptom(...)]`, rather than
registering them at runtime.
"""
import numpy as np
import pandas as pd
import starsim as ss

from tlo.core import Module, read_pars, resources

__all__ = ['Symptom', 'SymptomManager']

HIGH_ODDS_RATIO = 1e5 # Of seeking care for an emergency symptom


class Symptom:
    """ A symptom, and how it affects seeking care, in adults (15+) and children (as TLO) """
    def __init__(self, name, no_healthcareseeking_in_adults=False, no_healthcareseeking_in_children=False,
                 odds_ratio_health_seeking_in_adults=1.0, odds_ratio_health_seeking_in_children=1.0,
                 prob_seeks_emergency_appt_in_adults=0.0, prob_seeks_emergency_appt_in_children=0.0):
        self.name = name
        self.no_healthcareseeking = dict(adults=no_healthcareseeking_in_adults, children=no_healthcareseeking_in_children)
        self.odds_ratio = dict(adults=odds_ratio_health_seeking_in_adults, children=odds_ratio_health_seeking_in_children)
        self.prob_emergency = dict(adults=prob_seeks_emergency_appt_in_adults, children=prob_seeks_emergency_appt_in_children)

    @staticmethod
    def emergency(name, which='both'):
        """ A symptom that always leads to emergency care, in adults, children, or both """
        a, c = which in ('adults', 'both'), which in ('children', 'both')
        return Symptom(name, odds_ratio_health_seeking_in_adults=HIGH_ODDS_RATIO if a else 0.0,
                       odds_ratio_health_seeking_in_children=HIGH_ODDS_RATIO if c else 0.0,
                       prob_seeks_emergency_appt_in_adults=float(a), prob_seeks_emergency_appt_in_children=float(c))

    def __repr__(self):
        return f'Symptom({self.name!r})'

    def __eq__(self, other):
        return isinstance(other, Symptom) and vars(self) == vars(other)

    __hash__ = object.__hash__


class DuplicateSymptomWithNonIdenticalPropertiesError(Exception):
    def __init__(self):
        super().__init__('A symptom with this name has been registered already but with different properties')


class SymptomManager(Module):
    """
    Who has which symptoms, caused by which modules

    Args:
        spurious_symptoms (bool): whether generic symptoms also arise by chance (default: the resource file's value)
    """
    INIT_DEPENDENCIES = {'Demography'}
    def __init__(self, name='symptommanager', path=resources, spurious_symptoms=None, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_SymptomManager.csv'))
        self.update_pars(**kwargs)
        self.spurious_symptoms = bool(self.pars.spurious_symptoms if spurious_symptoms is None else spurious_symptoms)
        self.generic = pd.read_csv(path / 'ResourceFile_GenericSymptoms_and_HealthSeeking.csv', skipinitialspace=True).set_index('name').sort_index()
        self.rng_spurious = ss.random(name='spurious_symptoms')
        self.newly_onset = [] # The people whose symptoms began since care seeking last looked
        self.pending = [] # Symptoms that will start or stop on a later day: (day, '+'/'-', uids, symptoms, module)
        return

    def init_pre(self, sim, **kwargs):
        """ Collect every module's symptoms and make a state for each, before the states are made """
        self.symptoms = {}
        for _, r in self.generic.iterrows():
            self.symptoms[r.name] = Symptom(r.name, odds_ratio_health_seeking_in_adults=r.odds_ratio_health_seeking_in_adults,
                                            odds_ratio_health_seeking_in_children=r.odds_ratio_health_seeking_in_children,
                                            prob_seeks_emergency_appt_in_adults=r.prob_seeks_emergency_appt_in_adults,
                                            prob_seeks_emergency_appt_in_children=r.prob_seeks_emergency_appt_in_children)
        self.causes = [self.name] # The modules that can cause symptoms, by bit
        for mod in sim.modules:
            if getattr(mod, 'SYMPTOMS', None):
                self.causes.append(mod.name)
                for sym in mod.SYMPTOMS:
                    if self.symptoms.setdefault(sym.name, sym) != sym and sym.name not in self.generic.index: # A generic symptom is defined here, whoever names it
                        raise DuplicateSymptomWithNonIdenticalPropertiesError
        self.define_states(*[ss.IntArr(f'sy_{s}', default=0) for s in sorted(self.symptoms)])
        return super().init_pre(sim, **kwargs)

    def bit(self, module):
        """ The bit of a module that causes symptoms (registered the first time it does, if it declares none) """
        name = module if isinstance(module, str) else module.name
        if name not in self.causes:
            self.causes.append(name)
        return 1 << self.causes.index(name)

    def state(self, symptom):
        return getattr(self, f'sy_{symptom}')

    def change_symptom(self, uids, symptom, add_or_remove, disease_module, duration_in_days=None, date_of_onset=None):
        """
        Add ('+') or remove ('-') symptoms caused by a module, for some people (as TLO)

        Args:
            uids (array): the people
            symptom (str/list): the symptom(s)
            add_or_remove (str): '+' or '-'
            disease_module (Module): the module causing it
            duration_in_days (int): if given, the symptom goes away after this many days
            date_of_onset (int): if given, a later day (since the start of the sim) on which it begins
        """
        uids = ss.uids(uids)
        uids = uids[self.sim.people.alive.raw[uids]]
        symptoms = [symptom] if isinstance(symptom, str) else list(symptom)
        if date_of_onset is not None and date_of_onset > self.day:
            self.pending.append((date_of_onset, '+', uids, symptoms, disease_module, duration_in_days))
            return
        bit = self.bit(disease_module)
        for s in symptoms:
            arr = self.state(s)
            if add_or_remove == '+':
                arr[uids] = arr[uids] | bit
            else:
                arr[uids] = arr[uids] & ~bit
        if add_or_remove == '+':
            self.newly_onset.append(uids)
            if duration_in_days is not None:
                self.pending.append((self.day + int(duration_in_days), '-', uids, symptoms, disease_module, None))
        return

    def has(self, uids, symptom):
        """ Whether each person has a symptom, from any cause """
        return self.state(symptom)[ss.uids(uids)] != 0

    def who_has(self, symptoms):
        """ The people alive with all these symptoms """
        alive = self.sim.people.alive.uids
        ok = np.ones(len(alive), dtype=bool)
        for s in [symptoms] if isinstance(symptoms, str) else symptoms:
            ok &= self.has(alive, s)
        return alive[ok]

    def who_not_have(self, symptom):
        alive = self.sim.people.alive.uids
        return alive[~self.has(alive, symptom)]

    def caused_by(self, uids, symptom, module):
        """ Whether a module is causing a symptom in each person """
        return (self.state(symptom)[ss.uids(uids)] & self.bit(module)) != 0

    def clear_symptoms(self, uids, disease_module):
        """ Remove every symptom a module causes in these people """
        self.change_symptom(uids, list(self.symptoms), '-', disease_module)

    def get_newly_onset(self):
        """ The people alive whose symptoms began since the last call (and forget them) """
        if not self.newly_onset:
            return ss.uids()
        uids = ss.uids(np.unique(np.concatenate(self.newly_onset)))
        self.newly_onset = []
        return uids[self.sim.people.alive.raw[uids]]

    def step(self):
        due = [p for p in self.pending if p[0] <= self.day]
        if due:
            self.pending = [p for p in self.pending if p[0] > self.day]
            for _, sign, uids, symptoms, mod, duration in due:
                self.change_symptom(uids, symptoms, sign, mod, duration_in_days=duration)
        if self.spurious_symptoms:
            self.spurious_onset()
        return

    def spurious_onset(self):
        """ Generic symptoms that arise by chance each day, by age group (TLO's `SymptomManager_SpuriousSymptomOnset`) """
        alive = self.sim.people.alive.uids
        adult = self.sim.demography.age_years[alive] >= 15
        for s, g in self.generic.iterrows():
            p = np.where(adult, g.prob_spurious_occurrence_in_adults_per_day, g.prob_spurious_occurrence_in_children_per_day)
            dur = np.where(adult, g.duration_in_days_of_spurious_occurrence_in_adults, g.duration_in_days_of_spurious_occurrence_in_children)
            new = ~self.has(alive, s) & (self.rng_spurious.rvs(alive) < p)
            for d in np.unique(dur[new]):
                self.change_symptom(alive[new & (dur == d)], s, '+', self, duration_in_days=int(d))
        return
