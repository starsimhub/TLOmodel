"""
The base class for modules, causes of death and disability, and reading parameters from resource files.

Each module is an `ss.Module` that steps daily, its properties are Starsim states (one array per property),
regular events are `self.regular(fn, months=...)`, registered in `init_post()`, and events scheduled for
individuals are times stored per person (e.g. the day someone will die), checked each day in `step()`.
"""
import json
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ['resources', 'DAYS_IN_YEAR', 'DAYS_IN_MONTH', 'AGE_RANGES', 'Cause', 'cause_mappers', 'read_pars', 'DateArr', 'Module']

resources = Path(__file__).resolve().parents[2] / 'resources' # The TLO resource files, at the root of the repo
DAYS_IN_YEAR = 365.25
DAYS_IN_MONTH = DAYS_IN_YEAR / 12
AGE_RANGES = [f'{a}-{a+4}' for a in range(0, 100, 5)] + ['100+'] # As TLO's Demography.AGE_RANGE_CATEGORIES


class Cause:
    """ A cause of death or disability, with the label it is reported under and the GBD causes it represents (as in TLO) """
    def __init__(self, label, gbd_causes=None):
        self.label = label
        self.gbd_causes = {gbd_causes} if isinstance(gbd_causes, str) else set(gbd_causes or [])

    def __repr__(self):
        return f'Cause({self.label!r}, {sorted(self.gbd_causes)})'


def cause_mappers(causes):
    """ From each TLO cause, and from each GBD cause, to its label (TLO's `create_mappers_from_causes_to_label()`) """
    from_tlo = {name: c.label for name, c in sorted(causes.items())}
    from_gbd = {g: c.label for c in causes.values() for g in sorted(c.gbd_causes)}
    return from_tlo, dict(sorted(from_gbd.items()))


def parse_value(value):
    """ Read one value from a TLO parameter file: JSON lists, booleans, numbers, or strings """
    if not isinstance(value, str):
        return value
    v = value.strip()
    if v[:1] in '[{':
        return json.loads(v)
    if v in ('True', 'TRUE', 'true'):
        return True
    if v in ('False', 'FALSE', 'false'):
        return False
    for kind in (int, float):
        try:
            return kind(v)
        except ValueError:
            pass
    return v


PARAM_LABELS = {} # The label of each parameter read from a resource file (e.g. 'local', 'universal'), by name


def read_pars(source, sheet=None):
    """
    Read a TLO parameter file (columns `parameter_name` and `value`) as a dict

    Args:
        source (str/Path/DataFrame): a CSV file, a folder of CSV files (TLO's `read_csv_files()`), or a dataframe
        sheet (str): for a folder, the file (without `.csv`) to read
    """
    if isinstance(source, pd.DataFrame):
        df = source
    else:
        path = Path(source)
        if sheet is not None:
            path = path / f'{sheet}.csv'
        df = pd.read_csv(path, encoding='utf-8-sig') # Some of TLO's files start with a byte-order mark
    df = df[df.parameter_name.notnull()]
    if 'param_label' in df:
        PARAM_LABELS.update(zip(df.parameter_name, df.param_label))
    return {name: parse_value(value) for name, value in zip(df.parameter_name, df.value)}


class DateArr(ss.FloatArr):
    """ A date, as days since the start of the sim (NaN for none); the logs write it as a date """
    pass


class Parameters(MutableMapping):
    """ A module's parameters, by name; those changed before the simulation is initialised are used to make the module again (see `Module.with_overrides()`) """
    def __init__(self, module):
        self.module = module

    def __getitem__(self, key):
        return self.module.pars[key]

    def __setitem__(self, key, value):
        if key not in self.module.pars:
            raise KeyError(f'{type(self.module).__name__} has no parameter "{key}"')
        self.module.pars[key] = value
        if not self.module.initialized:
            self.module._overrides[key] = value
        else:
            self.module.parameters_changed()

    def __delitem__(self, key):
        raise TypeError('Parameters cannot be deleted')

    def __iter__(self):
        return iter(self.module.pars)

    def __len__(self):
        return len(self.module.pars)


class Module(ss.Module):
    """
    The base class for TLO modules on Starsim

    A module declares its states (TLO's PROPERTIES) and parameters in `__init__()`, reads its resource files there,
    does what TLO's `initialise_population()` and `initialise_simulation()` did in `init_post()` (registering its
    regular events with `regular()`), and what its events for individuals did in `step()`, which runs every day.
    TLO's `on_birth()` is kept (vectorized over mothers and children), and `on_death(uids, causes)` lets a module see
    the deaths of each day once each has one cause.

    Each day's regular events and steps run in the order TLO's events would (see `Simulation.run_day()`), so a module's
    `step()` is kept as `_day()`, and the first module's `step()` runs everyone's.
    """
    INIT_DEPENDENCIES = frozenset() # As TLO: the modules this one needs initialized first, and others it reads if present
    OPTIONAL_INIT_DEPENDENCIES = frozenset()
    ADDITIONAL_DEPENDENCIES = frozenset()
    ALTERNATIVE_TO = frozenset()
    CAUSES_OF_DEATH = {}
    CAUSES_OF_DISABILITY = {}
    PINNED = None # A position at the end of the day, for modules TLO runs there by priority (see Simulation.run_day())

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if 'step' in cls.__dict__: # The module's own step runs in TLO's order, from run_day()
            cls._day = cls.__dict__['step']
            cls.step = Module.step

    def __new__(cls, *args, **kwargs):
        self = super().__new__(cls)
        object.__setattr__(self, '_made_with', (args, kwargs)) # For with_overrides()
        object.__setattr__(self, '_overrides', {})
        return self

    def __init__(self, name=None, pars=None, **kwargs):
        super().__init__(name=name or type(self).__name__.lower())
        return

    @property
    def parameters(self):
        """ The parameters by name, which can be changed until the simulation is initialised (e.g. `sim.modules['Hiv'].parameters['beta'] = 0.1`) """
        return Parameters(self)

    def with_overrides(self):
        """ This module, made again if its parameters were changed, so that what it works out from them when it is made uses the new values """
        if not self._overrides:
            return self
        args, kwargs = self._made_with
        new = type(self)(*args, **(kwargs | self._overrides))
        object.__setattr__(new, '_made_with', self._made_with) # The arguments it was given (an override can share a name)
        return new

    def before_initialise(self, sim):
        """ Called before the simulation is made, e.g. to change the parameters of its other modules """
        pass

    def parameters_changed(self):
        """ Called when a parameter is changed during the simulation, to update anything the module keeps from its parameters """
        pass

    def other(self, name):
        """ Another module of the sim, by name (e.g. `self.other('healthsystem')`), or None if it isn't in the sim """
        return self.sim.custom.get(name)

    @property
    def date(self):
        """ Today's date, as a pandas Timestamp """
        return self.now

    @property
    def day(self):
        """ Today, as days since the start of the sim (the unit of every per-person time) """
        return self.sim.ti

    def regular(self, fn, months=0, days=0, years=0, start=None):
        """
        A regular event, as TLO's `RegularEvent`: `fn()` runs on its first date and then every `months`, `days` or
        `years`, in its own place in the day's queue (see `Simulation.run_day()`). Register a module's events in its
        `init_post()`, in the order TLO's `initialise_simulation()` schedules them.

        Args:
            fn (callable): what happens (no arguments)
            months, days, years (int): how often, as calendar offsets as in TLO
            start (date/DateOffset): the date of the first, or an offset from the start of the sim (default: the start)
        """
        first = self.sim.t.start.to_pandas()
        if isinstance(start, pd.DateOffset):
            first += start
        elif start is not None:
            first = pd.Timestamp(start)
        event = sc.objdict(module=self, fn=fn, offset=pd.DateOffset(months=months, days=days, years=years), next=first,
                           counter=self.sim.next_in_queue())
        self.sim.__dict__.setdefault('regular_events', []).append(event)
        return event

    def run_queued(self, before):
        """
        Run this module's events for individuals that are due today and that TLO would have queued before a place in
        the queue (`sim.next_in_queue()`): `Simulation.run_day()` calls it before each of the module's regular events, so
        that a module that keeps its own queue (with each event's place) runs its events in TLO's order among them.
        The rest of today's run in `step()`.
        """
        pass

    def days_from_now(self, months=0, days=0, years=0):
        """ A calendar offset from today (e.g. `months=3`), in days since the start of the sim """
        today = self.now.to_pandas()
        return self.day + ((today + pd.DateOffset(months=months, days=days, years=years)) - today).days

    def death_causes(self, uids):
        """ The cause of each of today's deaths, by name, for `on_death(uids)` (Starsim's hook, as TLO's deaths are reported to the modules) """
        ppl = self.sim.people
        return np.array(ppl.causes, dtype=object)[ppl.cause_of_death[uids]]

    def count_by_sex_and_age(self, has):
        """ How many people alive have something (a boolean array over `sim.people.alive.uids`), as {sex: {age range: number}} """
        d = self.sim.demography
        uids = self.sim.people.alive.uids[has]
        counts = np.zeros((len(d.sex.categories), len(AGE_RANGES)), dtype=int)
        np.add.at(counts, (d.sex[uids], d.age_range[uids]), 1)
        return {sex: dict(zip(AGE_RANGES, row.tolist())) for sex, row in zip(d.sex.categories, counts)}

    def step(self):
        """ Run every module's day, once a day, from whichever module Starsim steps first """
        sim = self.sim
        if sim.__dict__.get('_day_run') != sim.ti:
            sim._day_run = sim.ti
            sim.run_day()

    def _day(self):
        pass
