"""A weighted deviance between the model and data on HIV, AIDS and TB, at the end of a simulation."""
from collections import Counter

import numpy as np
import pandas as pd

from tlo import logging
from tlo.core import Module, resources

__all__ = ['Deviance']

logger = logging.getLogger('tlo.methods.hiv_tb_calibration')

MODEL_WEIGHT = 0.5 # Of data that are themselves modelled estimates
YEARS = range(12) # 2010 to 2021


class Deviance(Module):
    """
    Compares the model's HIV prevalence and incidence, TB incidence, and deaths with the data (if it runs until 2020 or later)

    In the original TLO this stopped with an error, as Hiv didn't record the outputs it reads.
    """
    INIT_DEPENDENCIES = {'Demography', 'Hiv', 'Tb'}

    def __init__(self, name='deviance', path=resources, **kwargs):
        super().__init__(name=name)
        read = lambda folder, f: pd.read_csv(path / folder / f'{f}.csv', encoding='utf-8-sig')
        hiv = lambda f: read('ResourceFile_HIV', f)
        prev, inc, dhs, tb = hiv('MPHIA_prevalence_art2020'), hiv('MPHIA_incidence2020'), hiv('DHS_prevalence'), read('ResourceFile_TB', 'WHO_activeTB2023')
        dhs = dhs.set_index('Year')['HIV prevalence among general population 15-49']
        tb = tb[tb.year >= 2010]
        self.data = dict(prev_2010=dhs[2010], prev_2015=dhs[2015],
                         mphia_prev_adult=prev.loc[prev.age == 'Total 15-49', 'total percent hiv positive'].values[0],
                         mphia_prev_child=prev.loc[prev.age == 'Total 0-14', 'total percent hiv positive'].values[0],
                         mphia_inc_adult=inc.loc[inc.age == '15-49', 'total_percent_annual_incidence'].values[0],
                         aids_deaths=hiv('unaids_mortality_dalys2023')['AIDS_mortality_per_100k'].values,
                         tb_inc=tb.incidence_per_100k.values, tb_deaths=tb.mortality_tb_excl_hiv_per_100k.values)
        self.deaths = Counter() # (cause, year) -> deaths

    def on_death(self, uids):
        ages = self.sim.demography.age_years[uids]
        for cause, age in zip(self.death_causes(uids), ages):
            if cause == 'TB':
                self.deaths['TB', self.date.year] += 1
            elif cause in ('AIDS_TB', 'AIDS_non_TB') and age >= 15:
                self.deaths['AIDS', self.date.year] += 1

    def deviance(self):
        """ The weighted mean deviance """
        d = self.data
        hiv = pd.DataFrame(self.sim.hiv.hiv_outputs).set_index('date') # By year
        tb = pd.DataFrame(self.sim.tb.tb_outputs).set_index('date')
        years = hiv.index.values
        dev = lambda data, model: abs(data - np.nan_to_num(model)) / data
        per_100k = lambda counts: np.array([counts(y) / hiv.population[y] * 1e5 for y in years])
        mean = lambda data, model, use=YEARS: np.mean([dev(data[i], model[i]) for i in use])
        pct = lambda col, i: hiv[col].values[i] * 100
        prev_adult = np.mean([dev(d['prev_2010'], pct('hiv_prev_adult_1549', 0)), dev(d['prev_2015'], pct('hiv_prev_adult_1549', 6)),
                              dev(d['mphia_prev_adult'], pct('hiv_prev_adult_1549', 6))])
        # TLO bug (kept to match TLO): the eighth year of TB deaths is left out, but the sum is still divided by 12; fix: include it
        tb_deaths = mean(d['tb_deaths'], per_100k(lambda y: self.deaths['TB', y]), [i for i in YEARS if i != 7]) * 11 / 12
        return (prev_adult + dev(d['mphia_prev_child'], pct('hiv_prev_child', 6)) + dev(d['mphia_inc_adult'], pct('hiv_adult_inc_1549', 6))
                + MODEL_WEIGHT * (mean(d['tb_inc'], per_100k(lambda y: tb.num_new_active_tb[y])) + tb_deaths
                                  + mean(d['aids_deaths'], per_100k(lambda y: self.deaths['AIDS', y]))))

    def finalize(self):
        super().finalize()
        if self.sim.date.year >= 2020:
            logger.info(key='deviance_measure', description='Deviance measure for HIV and TB',
                        data={'deviance_measure': self.deviance(), 'hiv_transmission_rate': self.sim.hiv.pars.beta, 'tb_scaling_factor_WHO': self.sim.tb.pars.scaling_factor_WHO})
