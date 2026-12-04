"""The simulation: a Starsim sim that steps daily, running each day's events in the order of their dates of scheduling."""
import datetime
from collections import Counter
import time
from pathlib import Path
from types import SimpleNamespace

import dill
import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.core import PARAM_LABELS, Module, resources
from tlo.lm import props_df
from tlo.dependencies import check_dependencies_present, initialise_missing_dependencies, topologically_sort_modules

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Modules(list):
    """ The modules of a simulation, in order, which can also be looked up by class name (e.g. `sim.modules['Hiv']`) """
    def __getitem__(self, key):
        if isinstance(key, str):
            for m in self:
                if type(m).__name__ == key:
                    return m
            raise KeyError(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        return key in self.keys() if isinstance(key, str) else super().__contains__(key)

    def keys(self):
        return [type(m).__name__ for m in self]

    def values(self):
        return list(self)

    def items(self):
        return list(zip(self.keys(), self))


class Simulation(ss.Sim):
    """
    A simulation: register modules, make the initial population, then simulate

    The Starsim sim is made by `initialise()`, once the modules, population size and end date are all known.

    Args:
        start_date (Date): the first day
        seed (int): the random seed (default: a random one)
        log_config (dict): `filename` (a prefix; the file is `<directory>/<filename>__<time>.log`; default no file),
            `directory` (default './outputs'), `custom_levels` (e.g. `{'*': logging.WARNING}`), `suppress_stdout`
        show_progress_bar (bool): show the run's progress instead of the logs
        resourcefilepath (Path): the resource files, which must be those in the repository (for others, give `path=` to each module)

    Example::

        sim = Simulation(start_date=Date(2010, 1, 1), seed=1)
        sim.register(*fullmodel())
        sim.make_initial_population(n=10_000)
        sim.simulate(end_date=Date(2015, 1, 1))
    """
    def __init__(self, *, start_date, seed=None, log_config=None, show_progress_bar=False, resourcefilepath=None):
        if resourcefilepath is not None and Path(resourcefilepath).resolve() != resources:
            raise ValueError(f'Modules read their resource files from {resources}, not {resourcefilepath}: to use others, give path= to each module')
        self.start_date = pd.Timestamp(start_date)
        self.resourcefilepath = resources
        self.end_date = None
        self.seed = np.random.randint(2**31 - 1) if seed is None else int(seed) % 2**32 # As NumPy needs; TLO's seeds can be larger
        self.show_progress_bar = show_progress_bar
        self.registered = [] # The modules, until initialise()
        self.pop_size = None
        self.initialized = False
        self.log_filepath = self.configure_logging(**(log_config or {}))

    @property
    def modules(self):
        return Modules(super().modules if 'custom' in self.__dict__ else self.registered)

    def register(self, *modules, sort_modules=True, check_all_dependencies=True, auto_register_dependencies=False):
        """
        Add modules to the simulation

        Args:
            modules (Module): the modules
            sort_modules (bool): put each after those it depends on
            check_all_dependencies (bool): raise an error if any module's dependencies are missing
            auto_register_dependencies (bool): add any missing dependencies, with their default settings
        """
        if auto_register_dependencies:
            modules = [*modules, *initialise_missing_dependencies(modules)]
        if sort_modules:
            modules = list(topologically_sort_modules(modules))
        if check_all_dependencies:
            check_dependencies_present(modules)
        for m in modules:
            assert type(m).__name__ not in self.modules, f'A module named {type(m).__name__} has already been registered'
            self.registered.append(m)
        if self._custom_levels: # Once the modules, and so their loggers, are known
            logging.set_logging_levels(self._custom_levels)

    def make_initial_population(self, *, n):
        """ Set the size of the initial population (made by `initialise()`) """
        self.pop_size = n

    def initialise(self, *, end_date):
        """ Make the sim and its population, to run up to but not including `end_date` """
        from tlo.methods.demography import AgeUpdate
        if self.initialized:
            raise RuntimeError('The simulation is already initialised')
        if self.pop_size is None:
            raise RuntimeError('Call make_initial_population() before initialise() or simulate()')
        self.end_date = pd.Timestamp(end_date)
        for m in self.registered:
            m.before_initialise(self)
        modules = [m.with_overrides() for m in self.registered] # With any parameters changed since they were made
        if 'Demography' in self.modules:
            modules.append(AgeUpdate(name='ageupdate')) # See run_day()
        self.registered = [] # They belong to the sim from here
        # Starsim takes a step from its stop date too, so that is the last day simulated, the day before end_date
        stop = max(self.end_date - pd.Timedelta(days=1), self.start_date)
        super().__init__(modules=modules, n_agents=self.pop_size, start=self.start_date, stop=stop, dt=ss.days(1), rand_seed=self.seed,
                         aging=False, verbose=0.1 if self.show_progress_bar else 0, copy_inputs=False)
        self.init()

    def run_simulation_to(self, *, to_date):
        """ Run up to but not including a date (the end date finishes the run) """
        if not self.initialized:
            raise RuntimeError('Call initialise() before run_simulation_to()')
        to_date = pd.Timestamp(to_date)
        if to_date > self.end_date:
            raise ValueError(f'{to_date} is after the end date, {self.end_date}')
        if self.end_date <= self.start_date: # Nothing to run (Starsim's run would take the first step)
            self.finalize()
        elif to_date == self.end_date:
            self.run()
        elif to_date > self.start_date:
            self.run(until=ss.date(to_date - pd.Timedelta(days=1)))

    def simulate(self, *, end_date):
        """ Initialise, then run up to but not including `end_date` """
        start = time.time()
        self.initialise(end_date=end_date)
        self.run_simulation_to(to_date=end_date)
        logger.debug(key='info', data=f'simulate() {time.time() - start} s')

    @property
    def date(self):
        """ Today (the end date once the run is over) """
        if self.__dict__.get('_finishing'):
            return self.end_date
        t = self.__dict__.get('t')
        if t is None or not t.initialized:
            return self.start_date
        return t.timevec[t.ti].to_pandas()

    @property
    def population(self):
        """ The population: `sim.population.props` is a dataframe of every property of everyone ever (a copy, made each time) """
        return SimpleNamespace(props=props_df(self))

    def next_in_queue(self):
        """
        The next place in the queue, which orders the events due on the same day by when they were queued. Every module
        queues its first events while the sim is initialized, before any event runs, so those come first.
        """
        key = '_queue_counter' if self.initialized else '_initial_counter'
        n = self.__dict__.get(key, 0) + 1
        setattr(self, key, n)
        return n if self.initialized else n - 1e9

    def run_day(self):
        """
        The day's events: the regular events due today in the order they were queued (so an event with a longer period
        comes first, and events queued on the same day in the order they ran then), each after the module's events for
        individuals queued before it (`run_queued()`); then each module's daily work (its events for individuals), then
        that of the modules that run at the end of the day (the age update, care seeking, the health system)
        """
        mods = [m for m in self.custom.values() if isinstance(m, Module)]
        today = mods[0].now.to_pandas()
        due = sorted((e for e in self.__dict__.get('regular_events', []) if today >= e.next), key=lambda e: e.counter)
        for e in due:
            e.module.run_queued(before=e.counter) # The module's events for individuals queued before it, then it
            self.observe(e.module, e.fn)
            e.next = today + e.offset
            e.counter = self.next_in_queue() # Queued again after it has run
        for m in sorted(mods, key=lambda m: (m.PINNED is not None, m.PINNED or 0)): # Stable: otherwise in the modules' order
            self.observe(m, m._day)

    def observe(self, module, fn):
        """ Run part of a module's day, with the changes it makes recorded by the history tracker, if there is one """
        tracker = self.custom.get('individualhistorytracker')
        return fn() if tracker is None else tracker.observe(module, fn)

    def do_births(self, mothers):
        """ Make one child per mother today, and let every module set their properties """
        mothers = ss.uids(mothers)
        if not len(mothers):
            return ss.uids()
        children = self.people.grow(len(mothers), parent=mothers, age=0.0)
        self.people.born(children) # Each module's on_birth(mothers, children)
        return children

    def configure_logging(self, filename=None, directory='./outputs', custom_levels=None, suppress_stdout=False):
        """ Set up the logs; returns the path of the log file, if any """
        logging.initialise(add_stdout_handler=not (suppress_stdout or self.show_progress_bar), simulation_date_getter=lambda: self.date.isoformat())
        self._custom_levels = custom_levels
        if custom_levels and self.modules:
            logging.set_logging_levels(custom_levels)
        self._log_file = None
        if filename and directory:
            path = Path(directory) / f'{filename}__{datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = logging.set_output_file(path)
            return path
        return None

    def close_output_file(self):
        """ Close the log file, if open """
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()
            self._log_file = None

    def finalize(self):
        """ Finish the run, log how many parameters of each module have each label, then close the log file """
        self._finishing = True
        super().finalize()
        for name, mod in self.modules.items():
            labels = Counter(PARAM_LABELS.get(k, 'not_init_via_load_param') for k in mod.pars)
            for label, count in labels.items():
                logger.info(key='parameter_stats', data={'module': name, 'label': label, 'count': count})
        self.close_output_file()

    def save_to_pickle(self, pickle_path):
        """ Save the simulation, to resume later with `load_from_pickle()`; close the log file first """
        with open(pickle_path, 'wb') as f:
            dill.dump(self, f)

    @staticmethod
    def load_from_pickle(pickle_path, log_config=None):
        """ Load a simulation saved with `save_to_pickle()`, with a new log configuration """
        with open(pickle_path, 'rb') as f:
            sim = dill.load(f)
        sim.log_filepath = sim.configure_logging(**(log_config or {}))
        return sim
