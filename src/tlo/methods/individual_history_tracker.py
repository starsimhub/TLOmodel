"""A log of every change in each person's properties, and what made it."""

import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.core import Module, read_pars, resources
from tlo.lm import DateArr, props_df, props_of

__all__ = ['IndividualHistoryTracker']

logger = logging.getLogger('tlo.methods.individual_history_tracker')

IGNORE = {'SimplifiedBirthsPoll': 'SimplifiedBirths.poll', 'DirectBirth': 'Contraception.direct_birth', 'LifestyleEvent': 'Lifestyle.poll',
          'RTIPollingEvent': 'RTI.poll'} # TLO's names of events that can be ignored -> names here


class IndividualHistoryTracker(Module):
    """
    Logs, for each person with `iht_track_history` (everyone, by default), their properties at the start or at birth, each
    change in them afterwards, each HSI they have, and their monthly disability

    Changes are found by comparing everyone's properties before and after each regular event ('<module>.<method>'), each
    module's other work each day ('<module>.step'), and each HSI (by its class name).

    Args:
        modules_of_interest (list): the modules whose events are logged, by class name, or ['*'] for all (default: the resource file's value)
        events_to_ignore (list): events that are not logged, by name (default: the resource file's value)
    """
    INIT_DEPENDENCIES = {'Demography'}

    def __init__(self, name='individualhistorytracker', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_IndividualHistoryTracker' / 'parameter_values.csv'))
        self.update_pars(**{k: v for k, v in kwargs.items() if v is not None})
        self.define_states(ss.BoolArr('iht_track_history', default=True))
        self.event_id = 1 # The first event is the start of the simulation
        self.calls = {} # The consumables requested in the current HSI, by person

    def start_step(self):
        """ Everyone's properties, at the start """
        super().start_step()
        if self.sim.ti == 0:
            self.ignored = {IGNORE.get(e, e) for e in self.pars.events_to_ignore}
            for person, row in props_df(self.sim).iterrows():
                self.log(person, 'StartOfSimulation', 0, row)

    def log(self, person, event, tag, changes):
        for attribute, value in changes.items():
            logger.info(key='individual_histories', description='Links forming chains of events for simulated individuals',
                        data={'entity': person, 'attribute': attribute, 'value': str(value), 'event_name': event, 'event_tag': tag})

    def of_interest(self, module, event):
        mods = self.pars.modules_of_interest
        return (mods == ['*'] or type(module).__name__ in mods) and event not in self.ignored

    # --- Changes

    def tables(self):
        """ Every property, and everything known about pregnancies, as arrays over everyone, by name """
        arrs = {k: v for k, v in props_of(self.sim).items() if hasattr(v, 'raw') and v.raw.ndim == 1 and not k.startswith('ti_') and k != 'age_exact_years'}
        ps = self.other('pregnancysupervisor')
        mni = {} if ps is None else {k: getattr(ps.mother_and_newborn_info, k) for k in ps.mother_and_newborn_info.defaults}
        return arrs, mni

    def snapshot(self):
        n = self.sim.people.uid.len_used
        arrs, mni = self.tables()
        return dict(n=n, props={k: v.raw[:n].copy() for k, v in arrs.items()}, mni={k: v[:n].copy() for k, v in mni.items()})

    def value(self, arr, name, person):
        """ A property of a person, as text for categories and as a date for dates """
        if isinstance(arr, ss.CatArr):
            return arr.labels(ss.uids([person]))[0]
        x = arr.raw[person]
        if isinstance(arr, ss.FloatArr) and (isinstance(arr, DateArr) or 'date' in name):
            return pd.NaT if np.isnan(x) else self.sim.start_date + pd.Timedelta(days=float(x))
        return x

    def changes(self, before):
        """ What has changed since a snapshot, as {person: {property: new value}}, for those tracked before or after """
        n = before['n']
        arrs, mni = self.tables()
        tracked = before['props']['iht_track_history'] | self.iht_track_history.raw[:n]
        out = {}
        for old, new, value in [(before['props'], {k: v.raw for k, v in arrs.items()}, lambda k, i: self.value(arrs[k], k, i)),
                                (before['mni'], mni, lambda k, i: mni[k][i])]:
            for k, x in old.items():
                y = new[k][:n]
                differ = (x != y) & ~(pd.isna(x) & pd.isna(y))
                for i in np.flatnonzero(differ & tracked):
                    out.setdefault(int(i), {})[k] = value(k, i)
        return out

    def observe(self, module, fn):
        """ Run part of a module's day, and log the changes """
        name = f'{type(module).__name__}.{"step" if fn.__name__ == "_day" else fn.__name__}'
        if type(module).__name__ in ('HealthSystem', 'AgeUpdate') or not self.of_interest(module, name): # The health system's are logged by HSI
            return fn()
        self.event_id += 1
        before = self.snapshot()
        out = fn()
        for person, changes in self.changes(before).items():
            self.log(person, name, self.event_id, changes)
        return out

    def on_birth(self, mothers, children):
        self.born = children

    def finish_step(self):
        """ The properties of those born today """
        super().finish_step()
        born = getattr(self, 'born', None)
        if born is not None:
            df = props_df(self.sim)
            for person in born:
                self.log(int(person), 'Birth', self.event_id, df.loc[int(person)])
            self.born = None

    # --- HSIs, consumables and disability

    def start_hsi(self, hsi):
        self.event_id += 1
        self.calls = {}
        return self.snapshot() if self.of_interest(hsi.module, type(hsi).__name__) else None

    def consumables(self, hsi, uids, items, avail, ok):
        for i, u in enumerate(uids):
            yes = {k: v for k, v in items.items() if avail[k][i]}
            calls = self.calls.setdefault(int(u), {})
            calls[f'ConsCall{len(calls)}'] = {'Item_Available': str(yes), 'Item_NotAvailable': str({k: v for k, v in items.items() if k not in yes}),
                                              'Item_Used': str(yes if ok[i] else {})}

    def end_hsi(self, before, hsi, uids, footprints, level, equipment):
        """ Log an HSI for each person it ran for, and the changes it made """
        changes = self.changes(before)
        beds = self.sim.healthsystem.beds.types
        for i, u in enumerate(uids):
            u = int(u)
            own = changes.pop(u, {})
            if before['props']['iht_track_history'][u] or self.iht_track_history.raw[u]:
                info = {'footprint': footprints[i], 'level': level, 'treatment_ID': hsi.TREATMENT_ID, 'equipment': set(equipment) | hsi._equipment.get(u, set()),
                        'bed_days': {t: int(d) for t, d in zip(beds, hsi.beds[i]) if d}}
                self.log(u, type(hsi).__name__, self.event_id, {**info, **own, **self.calls.get(u, {})})
        for person, more in changes.items(): # E.g. children, or mothers
            self.log(person, type(hsi).__name__, self.event_id, more)

    def dalys(self, alive, weights):
        for cause, w in weights.items():
            for u, x in zip(alive, np.asarray(w, dtype=float)):
                if x:
                    self.log(int(u), 'monthly_daly_report', -1, {cause: x})
