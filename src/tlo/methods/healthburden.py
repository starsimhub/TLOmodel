"""
HealthBurden: years lived with disability (YLD), years of life lost (YLL), and their sum, disability-adjusted life
years (DALYs), by cause, sex, age range, wealth, urban/rural, region and year (as TLO's `tlo.methods.healthburden`).
"""
import numpy as np
import pandas as pd
from tlo import logging

from tlo.core import AGE_RANGES, DAYS_IN_YEAR, Cause, Module, cause_mappers, resources

__all__ = ['HealthBurden']

logger = logging.getLogger('tlo.methods.healthburden')
logger.setLevel(logging.INFO)

# TLO's logs of the results: key -> (the totals, as an attribute name or a version of YLL, the strata, whether DALYs)
TABLES = {
    'yld_by_causes_of_disability': ('yld', ('sex', 'age_range'), False),
    'yll_by_causes_of_death': ('', ('sex', 'age_range'), False),
    'yll_by_causes_of_death_stacked': ('stacked', ('sex', 'age_range'), False),
    'yll_by_causes_of_death_stacked_by_age_and_time': ('stacked_by_age_and_time', ('sex', 'age_range'), False),
    'dalys': ('', ('sex', 'age_range'), True),
    'dalys_stacked': ('stacked', ('sex', 'age_range'), True),
    'dalys_stacked_by_age_and_time': ('stacked_by_age_and_time', ('sex', 'age_range'), True),
    'dalys_by_wealth_stacked_by_age_and_time': ('stacked_by_age_and_time', ('li_wealth',), True),
    'dalys_by_wealth_urban_region_stacked_by_age_and_time':
        ('stacked_by_age_and_time', ('sex', 'li_wealth', 'li_urban', 'region_of_residence'), True),
}


def merge_causes(*dicts):
    """ Causes under the same label merged into the first cause with it, as TLO's `merge_dicts_of_causes()` """
    out, first = {}, {}
    for d in dicts:
        for name, c in d.items():
            if c.label in first:
                out[first[c.label]].gbd_causes |= c.gbd_causes
            else:
                first[c.label] = name
                out[name] = Cause(c.label, c.gbd_causes)
    return out


class HealthBurden(Module):
    """
    The burden of disease: YLD reported monthly by the disease modules, and YLL from every death

    Every month, each module with a `report_daly_values()` method and some `CAUSES_OF_DISABILITY` reports the
    disability weight of every person alive, as one array over `sim.people.alive.uids` (if it declares one cause of
    disability) or a dict `{cause: array}` (one array per declared cause). Weights are added up by cause, scaled so
    that no one's total is above 1, and 1/12 of them accrues to the person's sex, age range, wealth, urban/rural,
    region, and the year.

    Each death gives the years of life the person would have lived up to age 90 (TLO's `Age_Limit_For_YLL`), in three
    versions: not stacked (each year lost goes to the age and year it would have been lived, up to the end of the
    sim), stacked by time (all go to the year of death, each still at the age it would have been lived), and stacked
    by age and time (all go to the age range and year of death).

    Each year's results are written to TLO's logs (`TABLES`) at the end of its last day, and the last year's at the end
    of the sim, as TLO's `write_to_log()`.

    Needs Demography's `sex`, `age_range`, `region_of_residence`, and Lifestyle's `li_wealth` (categories 1-5) and
    `li_urban`.
    """
    INIT_DEPENDENCIES = {'Demography'}
    ADDITIONAL_DEPENDENCIES = {'Lifestyle'}
    def __init__(self, name='healthburden', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(Age_Limit_For_YLL=90.0) # Frontier life expectancy at birth (WHO GHE 2019)
        self.update_pars(**kwargs)
        self.daly_weights = pd.read_csv(path / 'ResourceFile_DALY_Weights.csv')
        self.gbd_causes_of_disability = set(pd.read_csv(path / 'gbd' / 'ResourceFile_CausesOfDALYS_GBD2019.csv', header=None)[0])
        return

    def init_post(self):
        super().init_post()
        dem = self.other('demography')
        ls = self.other('lifestyle')
        start = self.sim.t.start.to_pandas()
        self.end_date = self.sim.end_date # TLO's end_date: the day after the last one simulated
        self.end_day = (self.end_date - start).days
        self.years = list(range(start.year, self.end_date.year + 1))
        horizon = self.end_day + int(self.pars.Age_Limit_For_YLL * 366) + 1 # Every day someone could lose
        self.year_of_day = pd.date_range(start, periods=horizon).year.values - start.year # Year index, by day number

        # The strata of results, and their labels
        self.dims = dict(sex=['M', 'F'], age_range=AGE_RANGES, li_wealth=list(ls.li_wealth.categories),
                         li_urban=[False, True], region_of_residence=list(dem.region_of_residence.categories),
                         year=self.years)
        self.shape = tuple(len(v) for v in self.dims.values())

        # Causes, as TLO's `process_causes_of_disability()` and `process_causes_of_dalys()`
        self.causes_of_disability = {}
        for mod in self.sim.custom.values():
            for name, cause in getattr(mod, 'CAUSES_OF_DISABILITY', {}).items():
                assert cause.gbd_causes <= self.gbd_causes_of_disability, f'{name}: unknown GBD causes of disability'
                self.causes_of_disability[name] = cause
        represented = set().union(*[c.gbd_causes for c in self.causes_of_disability.values()])
        self.causes_of_disability['Other'] = Cause('Other', self.gbd_causes_of_disability - represented)
        self.causes_of_death = dem.causes_of_death # Including 'Other'
        from_disease = lambda attr: {k: c for m in self.sim.custom.values() for k, c in getattr(m, attr, {}).items()}
        dalys = merge_causes(from_disease('CAUSES_OF_DEATH'), from_disease('CAUSES_OF_DISABILITY'))
        all_gbd = self.gbd_causes_of_disability | set().union(*[c.gbd_causes for c in self.causes_of_death.values()])
        dalys['Other'] = Cause('Other', all_gbd - set().union(*[c.gbd_causes for c in dalys.values()]))
        self.labels = sorted({c.label for c in dalys.values()})
        for kind, causes in [('disability', self.causes_of_disability), ('daly', dalys)]:
            from_tlo, from_gbd = cause_mappers(causes)
            logger.info(key=f'{kind}_mapper_from_tlo_cause_to_common_label', data=from_tlo)
            logger.info(key=f'{kind}_mapper_from_gbd_cause_to_common_label', data=from_gbd)
        self.reporters = [m for m in self.sim.custom.values()
                          if callable(getattr(m, 'report_daly_values', None)) and m.CAUSES_OF_DISABILITY]

        # The running totals, by cause then by the strata above
        self.yld = {c: np.zeros(self.shape) for c in self.causes_of_disability}
        self.yll = {kind: {c: np.zeros(self.shape) for c in self.causes_of_death}
                    for kind in ['', 'stacked', 'stacked_by_age_and_time']} # The three versions of YLL
        self.years_written = set()
        self.regular(self.get_current_dalys, months=1, start=pd.DateOffset(months=1))
        return

    def get_daly_weight(self, sequlae_code):
        """ The disability weight of a sequela, by its code in ResourceFile_DALY_Weights.csv (as TLO) """
        w = self.daly_weights
        daly_wt = w.loc[w.TLO_Sequela_Code == sequlae_code, 'disability weight'].values[0]
        assert 0 <= daly_wt <= 1, f'Bad DALY weight for sequela {sequlae_code}'
        return daly_wt

    def strata(self, uids):
        """ The index of each person's sex, age range, wealth, urban/rural and region in the results """
        dem, ls = self.other('demography'), self.other('lifestyle')
        return (dem.sex[uids], dem.age_range[uids], ls.li_wealth.index(uids), ls.li_urban[uids].astype(int),
                dem.region_of_residence[uids])

    def finish_step(self):
        """ On the last day of a year, its results, after the day's deaths (TLO's `Healthburden_WriteToLog`, at the end of the day) """
        super().finish_step()
        if self.date.month == 12 and self.date.day == 31:
            self.write_to_log(self.date.year)
        return

    def finalize(self):
        """ Write the last year's results, as TLO's `on_simulation_end()` (the year of `end_date`) """
        self.write_to_log(self.end_date.year)
        super().finalize()
        return

    def get_current_dalys(self):
        """ Accrue a month of disability, as TLO's `Get_Current_DALYS` """
        if not self.reporters:
            return
        alive = self.sim.people.alive.uids
        weights = {}
        for mod in self.reporters:
            reported = mod.report_daly_values()
            if not isinstance(reported, dict):
                assert len(mod.CAUSES_OF_DISABILITY) == 1, f'{mod.name} declares several causes of disability'
                reported = {next(iter(mod.CAUSES_OF_DISABILITY)): reported}
            assert set(reported) == set(mod.CAUSES_OF_DISABILITY), f'{mod.name} must report each cause it declares'
            for cause, w in reported.items():
                weights[cause] = weights.get(cause, 0) + np.asarray(w, dtype=float)
        tracker = self.other('individualhistorytracker')
        if tracker is not None:
            tracker.dalys(alive, weights)
        scale = 1 / np.maximum(sum(weights.values()), 1) # So that no one's total is above 1
        # TLO bug (kept to match TLO): a month's disability goes to the year of the day it is reported, so December's
        # goes to the next year (fix: the year of the day before)
        year = self.date.year - self.years[0]
        shape = self.shape[:-1]
        flat = np.ravel_multi_index(self.strata(alive), shape)
        for cause, w in weights.items():
            self.yld[cause][..., year] += np.bincount(flat, weights=w * scale / 12, minlength=np.prod(shape)).reshape(shape)
        return

    def on_death(self, uids):
        """ Record the years of life lost by each of today's deaths, as TLO's `report_live_years_lost()` """
        causes = self.death_causes(uids)
        dem = self.other('demography')
        start = self.sim.t.start.to_pandas()
        dob = dem.date_of_birth[uids]
        turns_90 = start + pd.to_timedelta(dob, unit='D') + pd.DateOffset(years=int(self.pars.Age_Limit_For_YLL))
        limit = (turns_90 - start).days.values # The day each would have reached the age limit
        year = self.date.year - self.years[0]
        for (sex, age_range, wealth, urban, region), b, lim, cause in zip(zip(*self.strata(uids)), dob, limit, causes):
            s = (sex, slice(None), wealth, urban, region) # Indexing by age range, then year
            # TLO bug (kept to match TLO): not stacked counts end_date itself, a day not simulated, and the day the
            # person turns 90 (fix: stop the day before each)
            yrs, ages, py = self.decompose_yll_by_age_and_time(self.day, min(self.end_day, lim), b)
            np.add.at(self.yll[''][cause][s], (ages, yrs), py)
            _, ages, py = self.decompose_yll_by_age_and_time(self.day, lim - 1, b)
            np.add.at(self.yll['stacked'][cause][s], (ages, year), py)
            self.yll['stacked_by_age_and_time'][cause][sex, age_range, wealth, urban, region, year] += py.sum()
        return

    def decompose_yll_by_age_and_time(self, first, last, dob):
        """ The years someone born on day `dob` would spend in each (year, age range) from day `first` to `last` inclusive """
        n_ages = len(AGE_RANGES)
        days = np.arange(first, last + 1)
        age_range = np.minimum(((days - dob) / DAYS_IN_YEAR).astype(int) // 5, n_ages - 1)
        counts = np.bincount(self.year_of_day[days] * n_ages + age_range) # Days in each (year, age range), without sorting
        keys = np.flatnonzero(counts)
        return keys // n_ages, keys % n_ages, np.clip(counts[keys] / 365, 0, 1)

    def table(self, totals, year, by):
        """ The rows of a year by the strata in `by`, one column per cause (or label) in `totals`, as TLO logs them """
        dims = list(self.dims)[:-1]
        drop = tuple(i for i, d in enumerate(dims) if d not in by)
        index = pd.MultiIndex.from_product([self.dims[d] for d in dims if d in by], names=[d for d in dims if d in by])
        df = pd.DataFrame({c: arr[..., year - self.years[0]].sum(axis=drop).ravel() for c, arr in totals.items()}, index=index)
        df = df.reset_index().sort_values(list(by)).assign(year=year)
        return df[sorted(df.columns)]

    def dalys(self, yll):
        """ The DALYs, YLD plus YLL (of one version), under the labels of their causes, as TLO's `get_dalys()` """
        totals = {label: np.zeros(self.shape) for label in self.labels}
        for causes, arrays in [(self.causes_of_disability, self.yld), (self.causes_of_death, yll)]:
            for c, arr in arrays.items():
                totals[causes[c].label] += arr
        return totals

    def write_to_log(self, year):
        """ Log the YLD, YLL and DALYs of a year, one entry per row of each table in `TABLES` (TLO's `write_to_log()`) """
        if year in self.years_written:
            return
        self.years_written.add(year)
        for key, (totals, by, dalys) in TABLES.items():
            totals = self.yld if totals == 'yld' else self.yll[totals]
            for row in self.table(self.dalys(totals) if dalys else totals, year, by).to_dict('records'):
                logger.info(key=key, data=row)
        return
