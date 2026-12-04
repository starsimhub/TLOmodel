"""
A template for a disease module: copy it and fill it in.
"""
import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.healthsystem import HSI

__all__ = ['Skeleton']

logger = logging.getLogger('tlo.methods.skeleton')


class Skeleton(Module):
    """ One line on the disease """
    INIT_DEPENDENCIES = {'Demography'} # Modules that must be in the simulation, and are initialised before this one
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'} # Initialised before this one if they are in the simulation
    ADDITIONAL_DEPENDENCIES = {'HealthSystem'} # Modules that must be in the simulation, in any order
    CAUSES_OF_DEATH = {'name_of_a_cause_of_death': Cause(label='category_of_the_cause', gbd_causes={'GBD causes it represents'})}
    CAUSES_OF_DISABILITY = {'name_of_a_cause_of_disability': Cause(label='category_of_the_cause', gbd_causes={'GBD causes it represents'})}
    SYMPTOMS = [] # `Symptom`s that aren't generic

    def __init__(self, name='skeleton', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(parameter_a=0.1) # Or `**read_pars(path / 'ResourceFile_Skeleton', sheet='parameter_values')`
        self.update_pars(**kwargs)
        self.define_states(ss.BoolArr('sk_property_a', label='Description of the property')) # Each with a two-letter prefix for the module
        self.rng = ss.random(name='skeleton') # Random numbers come from distributions like this, drawn for people: `self.rng.rvs(uids)`
        self.example_hsi = HSI_Skeleton_Example_Interaction(self)

    def init_post(self):
        """ The initial values of the properties, and the regular events """
        super().init_post()
        self.regular(self.poll, months=1, start=pd.DateOffset(months=1))
        self.regular(self.log, months=12, start=pd.DateOffset(years=1))

    def poll(self):
        """ A regular event: what happens to everyone each month """
        raise NotImplementedError

    def step(self):
        """ What happens to individuals each day, e.g. those due to recover today """

    def on_birth(self, mothers, children):
        """ The properties of newborns (or leave this out, for the defaults) """

    def report_daly_values(self):
        """ The disability weight, over the past month, of everyone alive (or a dict of them, by cause of disability) """
        return np.zeros(len(self.sim.people.alive.uids))

    def report_summary_stats(self):
        """ Statistics for `RecordSummaryStats` """
        return {'number_with_property_a': self.count_by_sex_and_age(self.sk_property_a[self.sim.people.alive.uids])}

    def do_at_generic_first_appt(self, uids, hsi):
        """ What the module does for the people seen at a first appointment (and likewise `do_at_generic_first_appt_emergency()`) """

    def log(self):
        logger.info(key='summary_12m', data={'Metric_One': 1.0, 'Metric_Two': 2.0})


class HSI_Skeleton_Example_Interaction(HSI):
    """ A health system interaction; its name must begin HSI_<module name>_ """
    TREATMENT_ID = 'Skeleton_Example_Interaction' # Must begin with the module's name
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{'Over5OPD': 1}] # The appointments it may use

    def apply(self, uids, info):
        """ What happens for everyone seen today; e.g. `self.get_consumables(uids, item_codes)`, and `self.beds` for the bed-days given """

    def did_not_run(self, uids, info):
        """ Called each day for those due who can't be seen; may return a mask of those to keep waiting """

    def never_ran(self, uids, info):
        """ Called for those never seen by their closing day """
