"""
Quick tests of the whole model: every module runs, in both of the full configurations and in health system mode 2, and
the logs it writes read back.
"""
import tempfile

import numpy as np
import pytest

from tlo import Date, Simulation, logging
from tlo.logging.reader import LogData
from tlo.methods.demography import Demography
from tlo.methods.enhanced_lifestyle import Lifestyle
from tlo.methods.epi import Epi
from tlo.methods.epilepsy import Epilepsy
from tlo.methods.fullmodel import fullmodel
from tlo.methods.healthburden import HealthBurden
from tlo.methods.healthseekingbehaviour import HealthSeekingBehaviour
from tlo.methods.healthsystem import HealthSystem
from tlo.methods.simplified_births import SimplifiedBirths
from tlo.methods.symptommanager import SymptomManager

pytestmark = pytest.mark.filterwarnings('ignore::tlo.logging.core.InconsistentLoggedColumnsWarning') # Dates and NaT in the per-death dump


def core_modules(**hs_kwargs):
    return [Demography(), SimplifiedBirths(), Lifestyle(), HealthSystem(**hs_kwargs), SymptomManager(), HealthSeekingBehaviour(), HealthBurden()]


def run(modules, n=2000, end_date=Date(2011, 1, 1), seed=1):
    """ A short run with every log written at INFO, and its logs read back """
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, log_config=dict(filename='test', directory=tempfile.mkdtemp(),
                     custom_levels={'*': logging.INFO}, suppress_stdout=True))
    sim.register(*modules)
    sim.make_initial_population(n=n)
    sim.simulate(end_date=end_date)
    log = LogData()
    with open(sim.log_filepath) as f:
        for line in f:
            if line.startswith('{'):
                log.parse_log_line(line, logging.INFO)
    return sim, log.get_log_dataframes()


@pytest.mark.parametrize('use_simplified_births', [True, False])
def test_full_model(use_simplified_births):
    """ The full model runs, with its modules in order of their dependencies, and logs what users read most """
    sim, logs = run(fullmodel(use_simplified_births=use_simplified_births))
    names = sim.modules.keys()
    assert names.index('Hiv') < names.index('Alri')
    dem = logs['tlo.methods.demography']
    assert len(dem['population']) == 1 and dem['population'].total.iloc[0] == 2000
    assert len(dem['death']) > 0
    assert 'dalys_stacked' in logs['tlo.methods.healthburden']
    hsi = logs['tlo.methods.healthsystem.summary']['HSI_Event']
    assert sum(hsi.TREATMENT_ID.iloc[0].values()) > 1000
    assert len(sim.people.alive.uids) > 1900


def test_mode_2():
    """ With little staff time (mode 2), fewer HSIs run and some never do """
    end_date = Date(2011, 7, 1) # Long enough for the births, and so EPI's vaccinations
    sim1, _ = run(core_modules() + [Epi()], end_date=end_date)
    sim2, _ = run(core_modules(mode_appt_constraints=2, capabilities_coefficient=2000 / 14.5e6 * 0.01) + [Epi()], end_date=end_date)
    ran = lambda sim: sum(sum(c.values()) for c in sim.healthsystem.counts.values())
    never = lambda sim: sum(sum(c.values()) for c in sim.healthsystem.never_ran_counts.values())
    assert ran(sim2) < ran(sim1)
    assert never(sim2) > never(sim1)


def test_same_seed_same_results():
    """ A run is reproducible from its seed """
    a, _ = run(core_modules() + [Epilepsy()], end_date=Date(2010, 7, 1))
    b, _ = run(core_modules() + [Epilepsy()], end_date=Date(2010, 7, 1))
    assert a.healthsystem.counts == b.healthsystem.counts
    assert np.array_equal(a.people.alive.uids, b.people.alive.uids)


def test_linear_model():
    """ A LinearModel gives the predictions it should """
    from tlo.lm import LinearModel, LinearModelType, Predictor
    sim, _ = run([Demography(), Lifestyle()], n=500, end_date=Date(2010, 1, 2))
    uids = sim.people.alive.uids
    model = LinearModel(LinearModelType.MULTIPLICATIVE, 0.1,
                        Predictor('age_years').when('<15', 2.0).when('.between(15, 49)', 3.0).otherwise(1.0),
                        Predictor('sex').when('F', 1.5),
                        Predictor('li_urban').when(True, 0.5))
    d, ls = sim.demography, sim.lifestyle
    age = d.age_years[uids]
    expected = (0.1 * np.select([age < 15, age <= 49], [2.0, 3.0], 1.0) * np.where(d.sex[uids] == d.sex.code('F'), 1.5, 1)
                * np.where(ls.li_urban[uids], 0.5, 1))
    assert np.allclose(model.predict(uids, sim=sim), expected)


def test_parameter_override():
    """ A parameter changed before the simulation is made is used, including in what the module works out from it """
    sim = Simulation(start_date=Date(2010, 1, 1), seed=1, log_config=dict(suppress_stdout=True))
    sim.register(*core_modules())
    sim.modules['HealthSystem'].parameters['cons_availability'] = 'all'
    sim.make_initial_population(n=500)
    sim.initialise(end_date=Date(2010, 2, 1))
    assert sim.modules['HealthSystem'].cons_availability == 'all'
