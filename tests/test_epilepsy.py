import pytest

from tlo import Date, Simulation
from tlo.methods import (
    demography,
    enhanced_lifestyle,
    epilepsy,
    healthburden,
    healthseekingbehaviour,
    healthsystem,
    symptommanager,
)

start_date = Date(2010, 1, 1)
end_date = Date(2011, 1, 1)
popsize = 2000


@pytest.fixture
def simulation(seed):
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(mode_appt_constraints=1),
        healthburden.HealthBurden(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        symptommanager.SymptomManager(),
        epilepsy.Epilepsy()
    )
    return sim


def test_epilepsy_treatment(simulation):
    """Run simulation in which HSI occur, due to high risk of onset of epilepsy with frequent seizures."""
    params = simulation.modules['Epilepsy'].parameters
    params['base_3m_prob_epilepsy'] = 0.10
    params['prop_inc_epilepsy_seiz_freq'] = 1.00
    simulation.make_initial_population(n=popsize)
    simulation.simulate(end_date=end_date)

    # Treatment was started and followed up, and those with frequent seizures exist
    counts = {k: v for year in simulation.healthsystem.counts.values() for k, v in year.items()}
    assert counts.get('Epilepsy_Treatment_Start', 0) > 0
    assert counts.get('Epilepsy_Treatment_Followup', 0) > 0
    df = simulation.population.props
    assert (df.loc[df.is_alive, 'ep_seiz_stat'] == '3').any()
    assert df.loc[df.is_alive, 'ep_antiep'].any()
