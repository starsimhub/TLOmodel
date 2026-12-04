"""
Diagnostic tests (as TLO's `tlo.methods.dxmanager`): a test reads a person's property with some error, if the
consumables it needs are available; a named test can be a tuple of tests, each tried in turn until one can be done.
"""
import numpy as np
import starsim as ss


__all__ = ['DxTest', 'DxManager']


class DxTest:
    """
    A diagnostic test of one property (as TLO's `DxTest`)

    A boolean property is detected with the sensitivity and specificity; a number is read with normal error of
    `measure_error_stdev` (and compared with `threshold`, if given); a category is detected as one of
    `target_categories`, with the sensitivity and specificity; anything else is read exactly.
    """
    def __init__(self, property, item_codes=None, optional_item_codes=None, sensitivity=None, specificity=None,
                 measure_error_stdev=None, threshold=None, target_categories=None):
        self.property = property
        self.item_codes = item_codes
        self.optional_item_codes = optional_item_codes
        self.sensitivity = 1.0 if sensitivity is None else sensitivity
        self.specificity = 1.0 if specificity is None else specificity
        self.measure_error_stdev = 0.0 if measure_error_stdev is None else measure_error_stdev
        self.threshold = threshold
        self.target_categories = target_categories

    def key(self):
        return (str(self.item_codes), self.property, self.sensitivity, self.specificity, self.measure_error_stdev)

    def apply(self, uids, hsi, dx):
        """ The result for each person, and whether the test could be done (its consumables were available) """
        done = np.ones(len(uids), dtype=bool)
        if self.item_codes is not None:
            done = hsi.get_consumables(uids, self.item_codes, optional_item_codes=self.optional_item_codes)
        arr = dx.props[self.property]
        true = arr[uids]
        u = dx.rng.rvs(uids)
        if isinstance(arr, ss.BoolArr):
            result = np.where(true, u < self.sensitivity, ~(u < self.specificity))
        elif isinstance(arr, ss.FloatArr):
            reading = true + dx.rng_normal.rvs(uids) * self.measure_error_stdev
            result = reading if self.threshold is None else reading >= self.threshold
        elif self.target_categories is not None:
            match = np.isin(true, [arr.code(c) for c in self.target_categories]) if isinstance(arr, ss.CatArr) else np.isin(true, self.target_categories)
            result = np.where(match, u < self.sensitivity, ~(u < self.specificity))
        else:
            result = true
        return result, done


class DxManager:
    """ The named diagnostic tests (as TLO's `DxManager`, owned by the health system) """
    def __init__(self, hs):
        self.hs = hs
        self.dx_tests = {}
        self.rng = ss.random(name='dx_tests')
        self.rng_normal = ss.normal(name='dx_test_errors')

    @property
    def props(self):
        from tlo.lm import props_of
        return props_of(self.hs.sim)

    def register_dx_test(self, **tests):
        for name, test in tests.items():
            test = test if isinstance(test, tuple) else (test,)
            if name in self.dx_tests and [t.key() for t in self.dx_tests[name]] != [t.key() for t in test]:
                raise ValueError(f'A different DxTest is already registered as {name}')
            self.dx_tests[name] = test

    def run_dx_test(self, names, uids, hsi, use_dict_for_single=False, report_dxtest_tried=False):
        """
        Run named tests for some people (TLO's `run_dx_test()`, for many at once)

        Returns, for one name, an array of results (False, or NaN for a reading, where no test could be done), or a dict
        of them for a list of names; with `report_dxtest_tried`, also a dict of whether each test in each tuple was done.
        """
        uids = ss.uids(uids)
        single = isinstance(names, str)
        results, tried = {}, {}
        for name in [names] if single else names:
            out = None
            todo = np.ones(len(uids), dtype=bool)
            for i, test in enumerate(self.dx_tests[name]):
                result, done = test.apply(uids, hsi, self)
                if out is None:
                    out = np.full(len(uids), np.nan) if result.dtype.kind == 'f' else np.zeros(len(uids), dtype=result.dtype)
                use = todo & done
                out[use] = result[use]
                tried[f'{name}_{i}'] = use
                todo &= ~done
            results[name] = out
        result = results[names] if single and not use_dict_for_single else results
        return (result, tried) if report_dxtest_tried else result
