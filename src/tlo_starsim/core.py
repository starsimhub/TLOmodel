"""
The engine of TLO on Starsim: the base class for modules, categorical states, causes of death and disability, and the sim.

TLO's framework (the event queue, the population dataframe, module registration and dependencies) is replaced by
Starsim's: each module is an `ss.Module` that steps daily, its PROPERTIES are Starsim states (one array per property),
TLO's regular events are `self.regular(fn, months=...)`, registered in `init_post()`, and events scheduled for
individuals are times stored per person (e.g. the day someone will die), checked each day in `step()`.
"""
import datetime
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from tlo import logging

__all__ = ['resources', 'DAYS_IN_YEAR', 'DAYS_IN_MONTH', 'AGE_RANGES', 'Cause', 'cause_mappers', 'read_pars', 'DateArr', 'Module', 'Sim']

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
    return {name: parse_value(value) for name, value in zip(df.parameter_name, df.value)}


class DateArr(ss.FloatArr):
    """ A date, as days since the start of the sim (NaN for none); the logs write it as a date """
    pass


class Module(ss.Module):
    """
    The base class for TLO modules on Starsim

    A module declares its states (TLO's PROPERTIES) and parameters in `__init__()`, reads its resource files there,
    does what TLO's `initialise_population()` and `initialise_simulation()` did in `init_post()` (registering its
    regular events with `regular()`), and what its events for individuals did in `step()`, which runs every day.
    TLO's `on_birth()` is kept (vectorized over mothers and children), and `on_death(uids, causes)` lets a module see
    the deaths of each day once each has one cause.

    Each day's regular events and steps run in the order TLO's events would (see `Sim.run_day()`), so a module's
    `step()` is kept as `_day()`, and the first module's `step()` runs everyone's.
    """
    INIT_DEPENDENCIES = frozenset() # As TLO: the modules this one needs initialized first, and others it reads if present
    OPTIONAL_INIT_DEPENDENCIES = frozenset()
    ADDITIONAL_DEPENDENCIES = frozenset()
    ALTERNATIVE_TO = frozenset()
    CAUSES_OF_DEATH = {}
    CAUSES_OF_DISABILITY = {}
    PINNED = None # A position at the end of the day, for modules TLO runs there by priority (see Sim.run_day())

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if 'step' in cls.__dict__: # The module's own step runs in TLO's order, from run_day()
            cls._day = cls.__dict__['step']
            cls.step = Module.step

    def __init__(self, name=None, pars=None, **kwargs):
        super().__init__(name=name or type(self).__name__.lower())
        return

    def other(self, name):
        """ Another module of the sim, by name (e.g. `self.other('healthsystem')`), or None if it isn't in the sim """
        return self.sim.custom.get(name)

    @property
    def date(self):
        """ Today's date, as a pandas Timestamp """
        return self.now

    @property
    def day(self):
        """ Today, as days since the start of the sim (the unit of every per-person time in the port) """
        return max(self.sim.ti - 1, 0) # 0 also while initializing

    def regular(self, fn, months=0, days=0, years=0, start=None):
        """
        A regular event, as TLO's `RegularEvent`: `fn()` runs on its first date and then every `months`, `days` or
        `years`, in its own place in the day's queue (see `Sim.run_day()`). Register a module's events in its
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
        the queue (`sim.next_in_queue()`): `Sim.run_day()` calls it before each of the module's regular events, so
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

    def step(self):
        """ Run every module's day, once a day, from whichever module Starsim steps first """
        sim = self.sim
        if sim.__dict__.get('_day_run') != sim.ti:
            sim._day_run = sim.ti
            sim.run_day()

    def _day(self):
        pass


class Sim(ss.Sim):
    """
    A TLO simulation on Starsim: a daily step, the given modules in order, and TLO's resource files

    Args:
        modules (list): the TLO modules, in the order TLO would register them
        n (int): the size of the initial population
        start, stop (date): the dates of the start and end (stop is exclusive, as TLO's `end_date`)
        seed (int): the random seed
        log_config (dict): as TLO's `Simulation`: `filename` (a prefix; the file is `<directory>/<filename>__<time>.log`),
            `directory` (default './outputs'), `custom_levels` (e.g. `{'*': logging.WARNING}`), `suppress_stdout`
    """
    def __init__(self, modules, n=20_000, start='2010-01-01', stop='2015-01-01', seed=1, log_config=None, **kwargs):
        modules = self.with_age_update(self.sort_modules(modules))
        # The last daily step runs from stop - 1 day to stop, so the last day simulated is the day before stop, as in TLO
        super().__init__(n_agents=n, start=start, stop=stop, dt=ss.days(1), modules=modules, rand_seed=seed,
                         use_aging=False, verbose=0, **kwargs)
        self.log_filepath = self.configure_logging(**(log_config or {}))
        return

    def next_in_queue(self):
        """
        The next place in TLO's queue, which orders the events due on the same day by when they were queued. Every
        module queues its first events while the sim is initialized, before any event runs, so those come first.
        """
        key = '_queue_counter' if self.initialized else '_initial_counter'
        n = self.__dict__.get(key, 0) + 1
        setattr(self, key, n)
        return n if self.initialized else n - 1e9

    def run_day(self):
        """
        The day's events, in the order of TLO's queue: the regular events due today in the order they were queued (so
        an event with a longer period comes first, and events queued on the same day in the order they ran then), each
        after the module's events for individuals queued before it (`run_queued()`); then each module's daily work (its
        events for individuals), then that of the modules TLO runs at the end of the day by priority (the age update,
        care seeking, the health system)
        """
        mods = [m for m in self.custom.values() if isinstance(m, Module)]
        today = mods[0].now.to_pandas()
        times = self.__dict__.setdefault('day_times', {}) # Seconds in each module's day, for profiling

        def timed(m, *fns):
            T = time.perf_counter()
            for fn in fns:
                fn()
            times[m.name] = times.get(m.name, 0.0) + time.perf_counter() - T

        due = sorted((e for e in self.__dict__.get('regular_events', []) if today >= e.next), key=lambda e: e.counter)
        for e in due:
            timed(e.module, lambda: e.module.run_queued(before=e.counter), e.fn) # The module's events for individuals queued before it, then it
            e.next = today + e.offset
            e.counter = self.next_in_queue() # Queued again after it has run, as TLO's post_apply_hook()
        for m in sorted(mods, key=lambda m: (m.PINNED is not None, m.PINNED or 0)): # Stable: otherwise in the modules' order
            timed(m, m._day)
        return

    @staticmethod
    def sort_modules(modules):
        """ The modules in the order TLO initializes them: each after those it depends on (TLO's own topological sort) """
        from tlo.dependencies import topologically_sort_modules
        tlo_mods = [m for m in modules if isinstance(m, Module) and type(m).__name__ != 'AgeUpdate']
        others = [m for m in modules if m not in tlo_mods]
        return list(topologically_sort_modules(tlo_mods)) + others

    @staticmethod
    def with_age_update(modules):
        """
        The modules, with TLO's daily age update (which runs, as care seeking and the health system, at a fixed place at
        the end of each day: see `run_day()`)
        """
        from .demography import AgeUpdate
        modules = [m for m in modules if not isinstance(m, AgeUpdate)]
        if not any(type(m).__name__ == 'Demography' for m in modules):
            return modules
        return modules + [AgeUpdate(name='ageupdate')]

    def configure_logging(self, filename=None, directory='./outputs', custom_levels=None, suppress_stdout=False):
        """ Write TLO's logs, as TLO's `Simulation._configure_logging()`; returns the path of the log file, if any """
        logging.initialise(add_stdout_handler=not suppress_stdout, simulation_date_getter=self.log_date)
        if custom_levels:
            logging.set_logging_levels(custom_levels)
        self._log_file = None
        if filename and directory:
            path = Path(directory) / f'{filename}__{datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = logging.set_output_file(path)
            return path
        return None

    def log_date(self):
        """ Today's date, as TLO's logs write it (the end date once the run is over, as TLO's `on_simulation_end()`) """
        t = self.__dict__.get('t')
        if self.__dict__.get('_finishing') or t is None or not getattr(t, 'initialized', True):
            return pd.Timestamp(self.pars.stop if self.__dict__.get('_finishing') else self.pars.start).isoformat()
        return t.timevec[max(t.ti - 1, 0)].to_pandas().isoformat()

    def finalize(self, *args, **kwargs):
        """ Finish the run, then close the log file (as TLO's `Simulation.finalise()`) """
        self._finishing = True
        out = super().finalize(*args, **kwargs)
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()
            self._log_file = None
        return out

    def do_births(self, mothers):
        """ Make one child per mother today, as TLO's `sim.do_birth()`, and let every module set their properties """
        mothers = ss.uids(mothers)
        if not len(mothers):
            return ss.uids()
        children = self.people.grow(len(mothers), parent=mothers, age=0.0)
        self.people.born(children) # Each module's on_birth(mothers, children)
        return children
