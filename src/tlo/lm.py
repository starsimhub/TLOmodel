"""
TLO's LinearModel on Starsim states: the same `Predictor(...).when(...).otherwise(...)` spelling, evaluated with NumPy
on the people given (a `ss.uids`), rather than with `pandas.eval()` on a dataframe.
"""
import re
from enum import Enum, auto

import numpy as np
import pandas as pd
import starsim as ss

from tlo.core import DateArr, parse_value

__all__ = ['LinearModelType', 'Predictor', 'LinearModel']


class LinearModelType(Enum):
    """ How the effects of the predictors combine (as in TLO) """
    ADDITIVE = auto()
    LOGISTIC = auto() # Multiply odds, then convert to a probability
    MULTIPLICATIVE = auto()
    CUSTOM = auto()


_between = re.compile(r'^\.between\((.+)\)$')


class Predictor:
    """
    A predictor of a linear model: a property of people (or an external value) and the effect of each condition on it

    Args:
        property_name (str): the property, or, if None, conditions are expressions over several properties
        external (bool): whether the value is given to `predict()` as a keyword argument rather than read from people
        conditions_are_mutually_exclusive (bool): if so, every matching condition applies (as TLO assumes then)
        conditions_are_exhaustive (bool): accepted for compatibility with TLO; makes no difference here
    """
    def __init__(self, property_name=None, external=False, conditions_are_mutually_exclusive=None, conditions_are_exhaustive=False):
        self.property_name = property_name
        self.external = external
        self.exclusive = conditions_are_mutually_exclusive
        self.conditions = [] # (condition, value); a condition of None is "otherwise"
        self.callback = None

    def when(self, condition, value):
        self.conditions.append((condition, value))
        return self

    def otherwise(self, value):
        self.conditions.append((None, value))
        return self

    def apply(self, callback):
        self.callback = callback
        return self

    def names(self):
        """ The properties this predictor reads """
        if self.external:
            return set()
        if self.property_name is not None:
            return {self.property_name}
        return {name for cond, _ in self.conditions if isinstance(cond, str) for name in re.findall(r'[A-Za-z_]\w*', cond)}

    def test(self, cond, x, arr):
        """ Whether each value `x` (of the state `arr`) meets a condition written as in TLO """
        if isinstance(arr, ss.CatArr): # Compare categories by their codes
            if not isinstance(cond, str): # A category itself, e.g. 2 for wealth level 2
                return x == arr.code(cond)
            if isinstance(cond, str) and cond[:1] not in '!=<>~(.':
                return x == _category_code(arr, cond)
            if isinstance(cond, str) and cond.startswith('.isin('):
                cats = eval(cond[len('.isin('):-1])
                return np.isin(x, [_category_code(arr, c) for c in cats])
            if isinstance(cond, str): # E.g. '== "M"'
                m = re.match(r'^\s*(==|!=)\s*["\']?([^"\']+)["\']?\s*$', cond)
                if m:
                    eq = x == _category_code(arr, m.group(2))
                    return eq if m.group(1) == '==' else ~eq
        if isinstance(cond, bool):
            return x == cond
        if isinstance(cond, (int, float, np.number)):
            return x == cond
        m = _between.match(cond)
        if m:
            args = eval(f'(lambda a, b, inclusive="both": (a, b, inclusive))({m.group(1)})')
            a, b, inclusive = args
            lo = x >= a if inclusive in ('both', 'left') else x > a
            hi = x <= b if inclusive in ('both', 'right') else x < b
            return lo & hi
        if cond[:1] in '!=<>':
            return eval(f'x {cond}', {'x': x})
        if cond.isnumeric():
            return x == float(cond)
        return x == cond

    def evaluate(self, values, null):
        """ The effect of this predictor for each person, given a dict of the values it reads """
        if self.callback is not None:
            x, arr, uids = values[self.property_name]
            if isinstance(arr, ss.CatArr):
                x = arr.labels(uids)
            return np.array([self.callback(v) for v in x], dtype=float)

        if self.property_name is None: # Free-form conditions over several properties: evaluated by pandas, as in TLO
            frame = {name: _as_series(*values[name]) for name in values}
            tests = [None if c is None else np.asarray(pd.eval(c, resolvers=(frame,), engine='python'), dtype=bool) for c, _ in self.conditions]
        else:
            x, arr, _ = values[self.property_name]
            tests = [None if c is None else np.asarray(self.test(c, x, arr), dtype=bool) for c, _ in self.conditions]

        n = len(next(iter(values.values()))[0]) if values else 0
        out = np.full(n, float(null))
        unmatched = np.ones(n, dtype=bool)
        for test, (_, value) in zip(tests, self.conditions):
            if test is None: # Otherwise
                out[unmatched] = value
                break
            hit = test if self.exclusive else test & unmatched
            out[hit] = value
            unmatched &= ~test
        return out


def _category_code(arr, cond):
    """ The code of a category given as text (e.g. '1' for a category that is the number 1) """
    if cond in arr.codes:
        return arr.codes[cond]
    return arr.codes[parse_value(cond)]


def _as_series(x, arr, uids):
    """ Values as a pandas Series, with categories as categories, for a free-form condition """
    if isinstance(arr, ss.CatArr):
        return pd.Series(pd.Categorical.from_codes(arr.index(uids), categories=arr.categories))
    return pd.Series(x)


class LinearModel:
    """
    A linear model: an intercept times (or plus) the effects of its predictors, as in TLO

    `predict(uids, rng=None, **external)` reads the predictors' properties for those people; with `rng` (a Starsim
    distribution such as `ss.random()`), it returns whether each person has the outcome rather than its probability.
    """
    def __init__(self, lm_type, intercept, *predictors):
        self.lm_type = lm_type
        self.intercept = intercept
        self.predictors = predictors
        self.props = None # Found at the first prediction: see find_props()

    @staticmethod
    def multiplicative(*predictors):
        return LinearModel(LinearModelType.MULTIPLICATIVE, 1.0, *predictors)

    @staticmethod
    def custom(predict_function, **kwargs):
        """ A model whose predict function is given, as `predict_function(self, uids, rng=None, **kwargs)` """
        model = LinearModel(LinearModelType.CUSTOM, 0)
        model.predict = predict_function.__get__(model, LinearModel)
        for k, v in kwargs.items():
            setattr(model, k, v)
        return model

    def predict(self, uids, rng=None, sim=None, **external):
        uids = ss.uids(uids)
        null = 0.0 if self.lm_type == LinearModelType.ADDITIVE else 1.0
        result = np.full(len(uids), float(self.intercept))
        props = props_of(sim)
        for p in self.predictors:
            if p.external:
                val = external[p.property_name]
                values = {p.property_name: (np.broadcast_to(np.asarray(val), len(uids)), None, uids)}
            else:
                values = {name: (props[name][uids], props[name], uids) for name in p.names() if name in props}
            effect = p.evaluate(values, null) if len(uids) else np.zeros(0)
            if self.lm_type == LinearModelType.ADDITIVE:
                result += effect
            else:
                result *= effect
        if self.lm_type == LinearModelType.LOGISTIC:
            result = result / (1 + result) # Odds to probability (also for odds of 0)
        if rng is not None:
            return rng.rvs(uids) < result
        return result


def props_df(sim, uids=None):
    """ Every property of everyone ever (or of these people), as a dataframe by person: categories as categoricals, and dates as dates """
    everyone = ss.uids(np.arange(sim.people.uid.len_used)) if uids is None else ss.uids(uids)
    start = pd.Timestamp(sim.start_date)
    cols = {}
    for name, arr in props_of(sim).items():
        if not hasattr(arr, 'raw') or arr.raw.ndim != 1 or name.startswith('ti_'): # Not day counters
            continue
        if isinstance(arr, ss.CatArr):
            vals = pd.Categorical(arr.labels(everyone), categories=arr.categories)
        elif name == 'cause_of_death': # Categories fixed by the causes registered, as TLO
            vals = pd.Categorical(arr.raw[everyone], categories=list(sim.demography.causes_of_death))
        else:
            vals = arr.raw[everyone]
        if isinstance(arr, ss.FloatArr) and (isinstance(arr, DateArr) or 'date' in name): # Days since the start
            vals = start + pd.to_timedelta(vals, unit='D')
        cols[name] = vals
    return pd.DataFrame(cols, index=pd.Index(np.asarray(everyone), name='person'))


def props_of(sim=None, uids=None):
    """ All the states of the people, by name (the module states, plus `age_exact_years` and `is_alive`), as TLO's dataframe columns """
    if getattr(sim, '_props', None) is None:
        props = {}
        for mod in sim.modules:
            for state in getattr(mod, 'state_list', []):
                props[state.name] = state
        props['age_exact_years'] = sim.people.age
        props['is_alive'] = sim.people.alive
        sim._props = props
    return sim._props
