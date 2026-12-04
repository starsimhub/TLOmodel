import os
from pathlib import Path

import numpy as np
import pandas as pd
import starsim as ss

from tlo import Date, DateOffset, Module, Simulation
from tlo.analysis.utils import parse_log_file
from tlo.core import Cause
from tlo.methods import demography, enhanced_lifestyle, healthburden
from tlo.methods.fullmodel import fullmodel

resourcefilepath = Path(os.path.dirname(__file__)) / '../resources'

start_date = Date(2010, 1, 1)
end_date = Date(2011, 12, 31)

popsize = 1_000


# ---------------------------------------------------
# Even simpler Dummy Disease - only infection. For checking logging
# ---------------------------------------------------
class DummyDisease(Module):
    """This is a dummy disease"""

    INIT_DEPENDENCIES = {'Demography'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}

    CAUSES_OF_DISABILITY = {
        'Dummy': Cause(label='Dummy')
    }

    def __init__(self, name='dummydisease'):
        super().__init__(name=name)
        self.define_pars(average_prevalence=0.5)
        self.define_states(ss.BoolArr('dm_is_infected', default=False, label='Current status of DummyDisease'))
        self.rng = ss.random(name='dummy_disease')
        self.stored_prevalence = {}
        self.stored_number_infected = {}

    def init_post(self):
        super().init_post()
        # randomly selected some individuals as infected
        self.infect()
        # the infection process, then its summary, each month
        self.regular(self.infect, months=1, start=DateOffset(months=1))
        self.regular(self.store_and_record_current_prevalence, months=1, start=DateOffset(months=1))
        self.store_and_record_current_prevalence()

    def infect(self):
        """ Randomly select some individuals to be infected (the DummyDiseaseEvent) """
        alive = self.sim.people.alive.uids
        self.dm_is_infected[alive] = self.rng.rvs(alive) < self.pars.average_prevalence

    def report_daly_values(self):
        return np.where(self.dm_is_infected[self.sim.people.alive.uids], 0.8, 0.0)

    def store_and_record_current_prevalence(self):
        alive = self.sim.people.alive.uids
        infected_total = int(self.dm_is_infected[alive].sum())
        proportion_infected = infected_total / len(alive)
        self.stored_prevalence[self.date.to_pandas()] = proportion_infected
        self.stored_number_infected[self.date.to_pandas()] = infected_total

    def report_summary_stats(self):
        """Return disease statistics for DiseaseNumbers module."""
        alive = self.sim.people.alive.uids
        infected_total = int(self.dm_is_infected[alive].sum())
        proportion_infected = infected_total / len(alive)

        return {
            'number_infected': infected_total,
            'proportion_infected': proportion_infected,
        }


def test_basic_mechanics_with_dummy_disease(tmpdir, seed):
    """Test that DummyDisease works with both HealthBurden and DiseaseNumbers modules"""
    from tlo.methods.record_summary_stats import RecordSummaryStats

    sim = Simulation(start_date=start_date,
                     seed=0,
                     resourcefilepath=resourcefilepath,
                     log_config={'filename': 'tmp', 'directory': tmpdir})
    sim.register(
        demography.Demography(),
        healthburden.HealthBurden(),
        dummydisease := DummyDisease(),
        RecordSummaryStats(),
        enhanced_lifestyle.Lifestyle(),
        sort_modules=False,
        check_all_dependencies=False
    )

    sim.make_initial_population(n=popsize)
    sim.modules['RecordSummaryStats'].parameters['logging_frequency'] = 'month'
    sim.modules['RecordSummaryStats'].parameters['do_checks'] = True
    sim.simulate(end_date=end_date)
    output = parse_log_file(sim.log_filepath)

    # Get results from the DiseaseNumbers logger
    summary_stats_logger = output['tlo.methods.record_summary_stats']['DummyDisease'].set_index('date')
    prev_in_diseasenumbers_in_summary_stats_logger = summary_stats_logger['proportion_infected']

    # Get results from the actual module
    prevalence_from_actual_module = pd.Series(dummydisease.stored_prevalence)

    # Confirm they all give the same result (up to a death that day: the summary is logged at the end of the day, after
    # the day's deaths, while the module's monthly event may come before them)
    pd.testing.assert_series_equal(prev_in_diseasenumbers_in_summary_stats_logger,
                                   prevalence_from_actual_module,
                                   check_names=False, check_index_type=False, check_exact=False, atol=2 / popsize)


def test_run_with_real_diseases(tmpdir, seed):
    """Check that everything runs when using the full model and daily logging cadence."""
    from tlo.methods.record_summary_stats import RecordSummaryStats

    sim = Simulation(start_date=start_date,
                     seed=seed,
                     resourcefilepath=resourcefilepath,
                     log_config={'filename': 'test_log', 'directory': tmpdir}
                     )
    sim.register(*fullmodel(use_simplified_births=False), RecordSummaryStats())
    sim.make_initial_population(n=popsize)
    sim.modules['RecordSummaryStats'].parameters['logging_frequency'] = 'day'
    sim.modules['RecordSummaryStats'].parameters['do_checks'] = True
    sim.simulate(end_date=end_date)
    output = parse_log_file(sim.log_filepath)

    # Also check DiseaseNumbers logger
    for module in sim.modules['RecordSummaryStats'].reporters:
        stats_from_this_module_in_logger = output['tlo.methods.record_summary_stats'][type(module).__name__].set_index('date')
        assert isinstance(stats_from_this_module_in_logger, pd.DataFrame)
