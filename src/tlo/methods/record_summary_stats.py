"""Summary statistics of each disease, logged each day, month or year."""
import numpy as np

from tlo import logging
from tlo.core import Module, read_pars, resources

__all__ = ['RecordSummaryStats']

logger = logging.getLogger('tlo.methods.record_summary_stats')


class RecordSummaryStats(Module):
    """
    Logs what each module's `report_summary_stats()` returns (a dict of numbers, text, or such dicts), and the population by age and sex

    Args:
        logging_frequency (str): 'day', 'month' or 'year' (default: the resource file's value)
        do_checks (bool): check that the statistics can be logged (default: the resource file's value)
    """
    INIT_DEPENDENCIES = {'Demography'}

    def __init__(self, name='recordsummarystats', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_RecordSummaryStats.csv'))
        self.update_pars(**kwargs)
        if self.pars.logging_frequency not in ('day', 'month', 'year'):
            raise ValueError(f'Invalid logging frequency: {self.pars.logging_frequency}')

    def init_post(self):
        super().init_post()
        self.reporters = [m for m in self.sim.custom.values() if hasattr(m, 'report_summary_stats')]
        if not self.reporters:
            logger.warning(key='warning', data='DiseasenumbersLogger registered but no disease modules report numbers')

    def finish_step(self):
        """ At the end of the day, on the first of each period (counted from the start of the simulation) """
        super().finish_step()
        freq, today, start = self.pars.logging_frequency, self.date, self.sim.start_date
        due = freq == 'day' or (today.day == start.day and (freq == 'month' or today.month == start.month))
        if due and self.reporters:
            self.collect()

    def check(self, value, where='the statistics'):
        """ Raise an error if a value can't be logged """
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError(f'All keys must be strings, not {k!r} (in {where})')
                self.check(v, where=f'{where}.{k}')
        elif not isinstance(value, (int, float, str, bool, np.generic)):
            raise TypeError(f'Invalid value type {type(value).__name__} in {where}')

    def collect(self):
        """ Log every module's statistics """
        alive = self.sim.people.alive.uids
        stats = {'Population': {'total': len(alive), 'by_age_and_sex': self.count_by_sex_and_age(np.ones(len(alive), dtype=bool))}}
        for m in self.reporters:
            name = type(m).__name__
            try:
                stats[name] = m.report_summary_stats()
                if self.pars.do_checks:
                    self.check(stats[name])
            except Exception as e:
                logger.warning(key='error', data=f'Error collecting numbers from {name}: {e}')
        for name, data in stats.items():
            logger.info(key=name, description=f'Summary statistics from module {name}', data=data)
