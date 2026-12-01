"""
Run the original TLO or the Starsim port for any list of modules, and summarize both the same way, so any module
group can be compared with compare.py without code of its own: every property by name (each year and at the end), and,
from each model's own log file, read the same way for both, every numeric column of every log key (`summarize_logs()`).

Usage (from the repo root; TLO needs pandas 2, e.g. the tb env, and the port the v4 env):
    PYTHONPATH=src <python> starsim_port/harness.py tlo  --modules Demography,SimplifiedBirths,Lifestyle,...,Copd --tag ncd --seed 1
    PYTHONPATH=src <python> starsim_port/harness.py port --modules Demography,SimplifiedBirths,Lifestyle,...,Copd --tag ncd --seed 1
    python starsim_port/compare.py --tlo starsim_port/out/ncd/tlo_s*.json --port starsim_port/out/ncd/port_s*.json --md starsim_port/out/ncd/compare.md

Modules are named by their TLO class names, in TLO's order of registration; `--modules full` is TLO's `fullmodel()`
with SimplifiedBirths, and `full_maternal` with the maternal modules. Outputs go to out/<tag>/<model>_s<seed>.json.
"""
import argparse
import ast
import importlib
import json
import pkgutil
import shutil
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parent

# TLO's fullmodel() registration order (TLO, and tlo_starsim.Sim, then sort them by their dependencies)
CORE = ['Demography', 'Lifestyle', 'HealthBurden', 'HealthSeekingBehaviour', 'SymptomManager', 'Epi', 'HealthSystem']
MATERNAL = ['Contraception', 'PregnancySupervisor', 'CareOfWomenDuringPregnancy', 'Labour', 'NewbornOutcomes', 'PostnatalSupervisor']
DISEASES = ['Alri', 'Diarrhoea', 'Stunting', 'Wasting', 'Hiv', 'Malaria', 'Measles', 'Schisto', 'Tb', 'BladderCancer', 'BreastCancer',
            'CervicalCancer', 'OesophagealCancer', 'OtherAdultCancer', 'ProstateCancer', 'CardioMetabolicDisorders', 'RTI', 'Copd',
            'Depression', 'Epilepsy']
SETS = dict(mvp=['Demography', 'SimplifiedBirths', 'Lifestyle', 'HealthSystem', 'SymptomManager', 'HealthSeekingBehaviour', 'HealthBurden', 'Epilepsy'],
            full=CORE + ['SimplifiedBirths'] + DISEASES, full_maternal=CORE + MATERNAL + DISEASES)


SKIP = {('tlo.methods.demography', 'death'), ('tlo.methods.demography', 'on_birth'), # Per-person lists: counted instead
        ('tlo.methods.healthsystem.summary', 'hsi_event_counts'), # Keyed by ids given in order of first use, which differ
        ('tlo.methods.healthsystem.summary', 'never_ran_hsi_event_counts')} # between runs (HSI_Event has the same by name)
MAX_COLUMNS = 60 # A key with more columns than this is summarized by the margins of its column names (or in total)


def read_log(path):
    """ A TLO log file, parsed with TLO's own reader as its analysis scripts do: {logger: {key: dataframe}}; then deleted """
    from tlo import logging
    from tlo.logging.reader import LogData
    log = LogData()
    with open(path) as f:
        for line in f:
            if line.startswith('{'):
                log.parse_log_line(line, logging.INFO)
    shutil.rmtree(Path(path).parent)
    return log.get_log_dataframes()


def flat_columns(df):
    """ The numeric columns of a log, with dict-valued columns flattened to `column.subkey` (nested dicts too) """
    out = {}
    for col in df.columns:
        x = df[col]
        if col in ('date', 'year'):
            continue
        if x.dtype == object and len(x) and isinstance(x.iloc[0], dict):
            sub = flat_columns(pd.DataFrame(list(x.values), index=df.index))
            out.update({f'{col}.{k}': v for k, v in sub.items()})
        elif pd.api.types.is_numeric_dtype(x.dtype): # Including booleans
            out[str(col)] = x.astype(float)
    return out


def margins(name):
    """
    The parts a column name stands for, to sum over the rest: 'a=x|b=y' (TLO's flattened multi-indexes) gives
    ['a=x', 'b=y'], a tuple "('M', 3)" gives ['0=M', '1=3'], and a nested 'py.M.3' gives ['py.M']
    """
    head, _, last = name.rpartition('.')
    prefix = head + '.' if head else ''
    if '=' in last:
        return [prefix + part for part in last.split('|')]
    if last.startswith('('):
        try:
            return [f'{prefix}{i}={v}' for i, v in enumerate(ast.literal_eval(last))]
        except (ValueError, SyntaxError):
            pass
    return [head or name]


def summarize_logs(log):
    """
    Every (logger, key) of a parsed log: each numeric column summed by year (the `year` column if there is one, else
    the year of the entry's date); a key with more than MAX_COLUMNS columns is summed by the margins of its column
    names (`margins()`), or in total if that still gives too many. The deaths and births, logged one per person, are
    counted by year, and the deaths by cause and label.
    """
    out = {}
    for logger, keys in log.items():
        if logger == '_metadata':
            continue
        for key, df in keys.items():
            if (logger, key) in SKIP or not len(df):
                continue
            year = df['year'] if 'year' in df else pd.to_datetime(df['date']).dt.year
            cols = flat_columns(df)
            if len(cols) > MAX_COLUMNS:
                merged = {}
                for name, x in cols.items():
                    for m in margins(name):
                        merged[m] = merged[m] + x if m in merged else x
                cols = merged if len(merged) <= MAX_COLUMNS else {'total': sum(cols.values())}
            if cols:
                out.setdefault(logger, {})[key] = {c: x.groupby(year.values).sum().to_dict() for c, x in cols.items()}
    dem = log.get('tlo.methods.demography', {})
    counts = {}
    if 'death' in dem:
        d = dem['death']
        counts['deaths_by_year'] = d.groupby(pd.to_datetime(d.date).dt.year).size().to_dict()
        counts['deaths_by_label'] = d.groupby('label').size().to_dict()
        counts['deaths_by_cause'] = d.groupby('cause').size().to_dict()
    if 'on_birth' in dem:
        b = dem['on_birth']
        counts['births_by_year'] = b.groupby(pd.to_datetime(b.date).dt.year).size().to_dict()
    hs = log.get('tlo.methods.healthsystem.summary', {})
    for key, name in [('HSI_Event', 'hsi_by_treatment'), ('Never_ran_HSI_Event', 'never_ran_by_treatment')]:
        if key in hs:
            counts[name] = dict(sum((Counter(row) for row in hs[key].TREATMENT_ID), Counter()))
    if 'HSI_Event' in hs:
        counts['appts'] = dict(sum((Counter(row) for row in hs['HSI_Event'].Number_By_Appt_Type_Code), Counter()))
    return counts, out


LEVELS = {'*': 20, 'tlo.methods.demography.detail': 30} # INFO for everything but TLO's per-death property dump (not compared)
LEVELS_IN_USE = LEVELS # Set by --levels
SCENARIO_LEVELS = {'*': 30, 'tlo.methods.demography': 20, 'tlo.methods.demography.detail': 20, 'tlo.methods.healthburden': 20, 'tlo.methods.healthsystem.summary': 20} # As TLO's scenario files usually log, for timing


def classes(package):
    """ Every module class in a package (tlo.methods or tlo_starsim), by class name """
    base = importlib.import_module('tlo').Module if package == 'tlo.methods' else importlib.import_module('tlo_starsim.core').Module
    pkg = importlib.import_module(package)
    out = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        try:
            mod = importlib.import_module(f'{package}.{info.name}')
        except Exception as e: # E.g. a module being ported, mid-edit
            print(f'Skipping {package}.{info.name}: {e!r}')
            continue
        for name, obj in vars(mod).items():
            if isinstance(obj, type) and issubclass(obj, base) and obj is not base and obj.__module__ == mod.__name__:
                out[name] = obj
    return out


def summarize_props(props, alive):
    """
    The distribution of each property over the people alive: a share for booleans and symptoms (any cause), a mean
    for numbers (and the share set, for numbers and dates that can be unset), and shares by category for categories

    Args:
        props (dict): name -> (values over everyone, categories or None, kind), kind one of 'bool', 'num', 'date', 'cat'
        alive (array): which of everyone is alive
    """
    out = {}
    for name, (x, cats, kind) in props.items():
        x = x[alive]
        if not len(x):
            continue
        if name.startswith('sy_'):
            out[name] = dict(any=float((x != 0).mean()))
        elif kind == 'bool':
            out[name] = dict(share=float(np.mean(x)))
        elif kind == 'cat':
            vals, counts = np.unique(x[x >= 0], return_counts=True) # Codes; -1 is unset
            out[name] = {str(cats[v]): c / len(x) for v, c in zip(vals, counts)}
        elif kind == 'date':
            out[name] = dict(set=float(np.mean(~np.isnan(x))))
        else:
            ok = ~np.isnan(x)
            out[name] = dict(set=float(ok.mean()), mean=float(x[ok].mean()) if ok.any() else 0.0)
    return out


def tlo_props(df):
    """ TLO's population dataframe as summarize_props() wants it """
    props = {}
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            props[col] = (s.cat.codes.values, [str(c) for c in s.cat.categories], 'cat')
        elif s.dtype == bool:
            props[col] = (s.values, None, 'bool')
        elif np.issubdtype(s.dtype, np.datetime64):
            props[col] = (np.where(s.isna(), np.nan, 0.0), None, 'date')
        elif np.issubdtype(s.dtype, np.number):
            props[col] = (s.values.astype(float), None, 'num')
    return props, df.is_alive.values


def port_props(sim):
    """ The port's states as summarize_props() wants them """
    import starsim as ss
    from tlo_starsim.core import CatArr
    from tlo_starsim.lm import props_of
    n = sim.people.uid.len_used
    props = {}
    for name, arr in props_of(sim).items():
        if not hasattr(arr, 'raw') or name in ('is_alive', 'age_exact_years'):
            continue
        raw = arr.raw[:n]
        if raw.ndim != 1:
            continue
        if isinstance(arr, CatArr):
            props[name] = (raw, [str(c) for c in arr.categories], 'cat')
        elif isinstance(arr, ss.BoolArr):
            props[name] = (raw, None, 'bool')
        elif np.issubdtype(raw.dtype, np.number):
            props[name] = (raw.astype(float), None, 'num')
    props['age_exact_years'] = (sim.people.age.raw[:n].astype(float), None, 'num')
    return props, sim.people.alive.raw[:n]


def run_tlo(names, n, years, seed):
    """ Run the original TLO, with a snapshot of every property at the start of each year """
    sys.modules.setdefault('squarify', types.ModuleType('squarify')) # Only used by TLO's treemap plots, imported at module level
    from tlo import Date, Simulation
    cls = classes('tlo.methods')
    logdir = Path(tempfile.mkdtemp(prefix='tlo_harness_'))
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, resourcefilepath=root / 'resources',
                     log_config=dict(filename='h', directory=logdir, custom_levels=LEVELS_IN_USE, suppress_stdout=True))
    sim.register(*[cls[name]() for name in names])
    T = time.perf_counter()
    sim.make_initial_population(n=n)
    sim.initialise(end_date=Date(2010 + years, 1, 1))
    t_init = time.perf_counter() - T
    snaps = {}
    for year in range(2010, 2010 + years):
        snaps[year] = summarize_props(*tlo_props(sim.population.props))
        sim.run_simulation_to(to_date=Date(year + 1, 1, 1))
    snaps['end'] = summarize_props(*tlo_props(sim.population.props))
    sim.finalise()
    t_run = time.perf_counter() - T - t_init

    counts, logs = summarize_logs(read_log(sim.log_filepath))
    out = dict(props=snaps, **counts, logs=logs)
    out['missing_in_port'] = [] # Filled in by compare: TLO properties the port doesn't have
    out['timing'] = dict(init=t_init, run=t_run)
    return out


def run_port(names, n, years, seed):
    """ Run the port, with the same snapshots """
    import tlo_starsim as tlo
    cls = classes('tlo_starsim')
    order = names # In TLO's registration order: tlo_starsim.Sim sorts them by their dependencies, as TLO
    missing = [m for m in order if m not in cls]
    if missing:
        raise ValueError(f'Not ported yet: {missing}')
    snaps = {}

    class Snapshots(tlo.Module):
        """ Every property at the start of each year, before that day's events (as TLO's run_simulation_to()): in start_step(), before any module's step """
        def start_step(self):
            super().start_step()
            d = self.now.to_pandas()
            if d.month == 1 and d.day == 1 and d.year not in snaps:
                snaps[d.year] = summarize_props(*port_props(self.sim))

    logdir = Path(tempfile.mkdtemp(prefix='port_harness_'))
    sim = tlo.Sim([Snapshots(name='snapshots')] + [cls[m]() for m in order], n=n, stop=f'{2010 + years}-01-01', seed=seed,
                  log_config=dict(filename='h', directory=logdir, custom_levels=LEVELS_IN_USE, suppress_stdout=True))
    T = time.perf_counter()
    sim.init()
    t_init = time.perf_counter() - T
    sim.run()
    t_run = time.perf_counter() - T - t_init
    snaps['end'] = summarize_props(*port_props(sim))

    counts, logs = summarize_logs(read_log(sim.log_filepath))
    out = dict(props=snaps, **counts, logs=logs)
    out['timing'] = dict(init=t_init, run=t_run)
    return out


def convert(o):
    """ Make numpy scalars and keys JSON-friendly """
    if isinstance(o, dict):
        return {str(k): convert(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [convert(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['tlo', 'port'])
    parser.add_argument('--modules', default='mvp', help='comma-separated TLO class names, or mvp, full, full_maternal')
    parser.add_argument('--tag', required=True, help='the output folder, out/<tag>/')
    parser.add_argument('--n', type=int, default=20000)
    parser.add_argument('--years', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--levels', default='all', help="'all' (INFO everywhere, for comparing) or 'scenario' (as TLO's scenario files, for timing)")
    args = parser.parse_args()
    LEVELS_IN_USE = SCENARIO_LEVELS if args.levels == 'scenario' else LEVELS
    names = SETS.get(args.modules, args.modules.split(','))
    out = (run_tlo if args.model == 'tlo' else run_port)(names, args.n, args.years, args.seed)
    fn = here / 'out' / args.tag / f'{args.model}_s{args.seed}.json'
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(convert(out), indent=1))
    t = out['timing']
    print(f'Saved {fn}; init {t["init"]:.1f} s, run {t["run"]:.1f} s')
