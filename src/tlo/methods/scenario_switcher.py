"""Switching the performance of the health system, and of people's seeking of care, on 1 January of a year."""
import warnings

import pandas as pd

from tlo.core import Module, resources

__all__ = ['ImprovedHealthSystemAndCareSeekingScenarioSwitcher']


class ImprovedHealthSystemAndCareSeekingScenarioSwitcher(Module):
    """
    Sets many parameters of other modules, from a resource file, to those of an ideal health system or of ideal care seeking

    It does so before the other modules are made, and again in the year of the switch. Parameters that a module only
    reads when it starts (e.g. those of the diagnostic tests it registers) can't be changed by the switch.

    Args:
        max_healthsystem_function (list): whether health system function is ideal [before, from] the year of the switch
        max_healthcare_seeking (list): whether care seeking is ideal [before, from] the year of the switch
        year_of_switch (int): the year of the switch, on 1 January
    """
    def __init__(self, name='scenarioswitcher', path=resources, **kwargs):
        super().__init__(name=name)
        self.path = path
        self.define_pars(max_healthsystem_function=[False, False], max_healthcare_seeking=[False, False], year_of_switch=2100)
        self.update_pars(**kwargs)

    def before_initialise(self, sim):
        self.update_parameters(sim.modules, phase=0 if sim.start_date.year < self.pars.year_of_switch else 1)

    def init_post(self):
        super().init_post()
        self.regular(lambda: self.update_parameters(self.sim.modules, phase=1), years=1000, start=pd.Timestamp(int(self.pars.year_of_switch), 1, 1))

    def update_parameters(self, modules, phase):
        """ Set the parameters of the other modules for the first (0) or second (1) phase """
        from tlo.analysis.utils import get_parameters_for_improved_healthsystem_and_healthcare_seeking # Its plotting libraries aren't needed otherwise
        changes = get_parameters_for_improved_healthsystem_and_healthcare_seeking(
            resourcefilepath=self.path, max_healthsystem_function=self.pars.max_healthsystem_function[phase],
            max_healthcare_seeking=self.pars.max_healthcare_seeking[phase])
        for module, params in changes.items():
            for name, value in params.items():
                try:
                    modules[module].parameters[name] = value
                except KeyError:
                    warnings.warn(f'A parameter could not be updated by the scenario switcher: module={module}, name={name}')
