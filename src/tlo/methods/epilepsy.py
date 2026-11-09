from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

import numpy as np
import pandas as pd

from tlo import DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.methods import Metadata
from tlo.methods.causes import Cause
from tlo.methods.demography import InstantaneousDeath
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import read_csv_files

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Epilepsy(Module, GenericFirstAppointmentsMixin):
    def __init__(self, name=None):
        super().__init__(name)
        self.item_codes = dict()

    INIT_DEPENDENCIES = {'Demography', 'HealthBurden', 'HealthSystem', 'SymptomManager'}

    # Declare Metadata
    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death and Disability
    CAUSES_OF_DEATH = {'Epilepsy': Cause(gbd_causes='Idiopathic epilepsy', label='Epilepsy')}
    CAUSES_OF_DISABILITY = {'Epilepsy': Cause(gbd_causes='Idiopathic epilepsy', label='Epilepsy')}

    # Module parameters
    PARAMETERS = {
        'init_epil_seiz_status': Parameter(Types.LIST, 'Proportions in each seizure status category at baseline'),
        **{f'init_prop_antiepileptic_seiz_stat_{i}': Parameter(
            Types.REAL, f'initial proportions on antiepileptic by if seizure status = {i}') for i in (1, 2, 3)},
        'base_3m_prob_epilepsy': Parameter(
            Types.REAL, 'base probability of epilepsy per 3 month period if age below threshold'),
        'rr_epilepsy_above_threshold_age': Parameter(
            Types.REAL, 'relative rate of epilepsy if age above threshold age'),
        'prop_inc_epilepsy_seiz_freq': Parameter(
            Types.REAL, 'proportion of incident epilepsy cases with frequent seizures'),
        'base_prob_3m_seiz_stat_freq_infreq': Parameter(
            Types.REAL, 'base probability per 3 months of seizure status frequent if current infrequent'),
        'rr_effectiveness_antiepileptics': Parameter(
            Types.REAL, 'relative rate of seizure status frequent if current infrequent if on antiepileptic'),
        'base_prob_3m_seiz_stat_infreq_freq': Parameter(
            Types.REAL, 'base probability per 3 months of seizure status infrequent if current frequent'),
        'base_prob_3m_seiz_stat_infreq_none': Parameter(
            Types.REAL, 'base probability per 3 months of seizure status infrequent if current nonenow'),
        'base_prob_3m_seiz_stat_none_freq': Parameter(
            Types.REAL, 'base probability per 3 months of seizure status nonenow if current frequent'),
        'base_prob_3m_seiz_stat_none_infreq': Parameter(
            Types.REAL, 'base probability per 3 months of seizure status nonenow if current infrequent'),
        'base_prob_3m_stop_antiepileptic': Parameter(
            Types.REAL, 'base probability per 3 months of stopping antiepileptic, if nonenow seizures'),
        'rr_stop_antiepileptic_seiz_infreq_or_freq': Parameter(
            Types.REAL, 'relative rate of stopping antiepileptic if infrequent or frequent seizures'),
        'base_prob_3m_epi_death': Parameter(Types.REAL, 'base probability per 3 months of epilepsy death'),
        # these definitions for disability weights are the ones in the global burden of disease list (Salomon)
        'daly_wt_epilepsy_severe': Parameter(
            Types.REAL, 'disability weight for severe epilepsy' 'controlled phase - code 860'),
        'daly_wt_epilepsy_less_severe': Parameter(
            Types.REAL, 'disability weight for less severe epilepsy' 'controlled phase - code 861'),
        'daly_wt_epilepsy_seizure_free': Parameter(
            Types.REAL, 'disability weight for less severe epilepsy' 'controlled phase - code 862'),
        'prob_start_anti_epilep_when_seizures_detected_in_generic_first_appt': Parameter(
            Types.REAL, 'probability that someone who has had a seizure is started on anti-epileptics. This is '
                        'calibrated to induce the correct proportion of persons with epilepsy currently receiving '
                        'anti-epileptics.'),
        'max_num_of_failed_attempts_before_defaulting': Parameter(
            Types.INT, 'maximum number of time an HSI can be repeated if the relevant essential consumables are not '
                       'available.'),
        'main_polling_event_frequency_months': Parameter(
            Types.INT, 'frequency in months for the main polling event that checks epilepsy status changes'),
        'main_polling_event_initial_delay_months': Parameter(
            Types.INT, 'delay in months for the initial main polling event'),
        'age_threshold_epilepsy_transition': Parameter(
            Types.REAL, 'age threshold in years at which probability of developing epilepsy changes'),
        'incidence_calculation_annualization_factor': Parameter(
            Types.REAL, 'factor to annualize incidence calculations (quarters to year conversion)'),
        'incidence_calculation_per_population_factor': Parameter(
            Types.REAL, 'factor for case incidence calculation per population'),
        'death_calculation_per_population_factor': Parameter(
            Types.REAL, 'factor for death incidence calculation per population'),
        'pediatric_age_threshold': Parameter(
            Types.REAL, 'age threshold in years below which patients are considered pediatric'),
        'medicine_follow_up_frequency_months': Parameter(
            Types.REAL, 'frequency in months for follow-up appointments when on anti-epileptic medication'),
        'unavailable_medicine_retry_months': Parameter(
            Types.REAL, 'frequency in months to retry when medicine is unavailable'),
        'unavailable_appt_retry_months': Parameter(Types.REAL, 'frequency in months to retry when appt is unavailable'),
        'severe_follow_up_frequency_months': Parameter(
            Types.REAL, 'frequency in months for follow-up appointments for severe epilepsy cases'),
        'standard_follow_up_frequency_months': Parameter(
            Types.REAL, 'frequency in months for follow-up appointments for standard epilepsy cases'),
    }

    """
    860,Severe epilepsy,'Epilepsy, seizures >= once a month','has sudden seizures one or more times
    each month, with violent muscle contractions and stiffness, loss of consciousness, and loss of
    urine or bowel control. Between seizures the person has memory loss and difficulty concentrating.
    ',0.552,0.375,0.71

    861,Less severe epilepsy,'Epilepsy, seizures 1-11 per year','has sudden seizures two to five times
    a year, with violent muscle contractions and stiffness, loss of consciousness, and loss of urine
    or bowel control.',0.263,0.173,0.367

    862,'Seizure-free, treated epilepsy',Generic uncomplicated disease: worry and daily medication,
    has a chronic disease that requires medication every day and causes some worry but minimal
    interference with daily activities.,0.049,0.031,0.072
    """

    # Properties of individuals 'owned' by this module
    PROPERTIES = {
        'ep_seiz_stat': Property(
            Types.CATEGORICAL,
            '(0 = never epilepsy, 1 = previous seizures none now, 2 = infrequent seizures, 3 = frequent seizures)',
            categories=['0', '1', '2', '3'],
        ),
        'ep_antiep': Property(Types.BOOL, 'on antiepileptic'),
        'ep_epi_death': Property(Types.BOOL, 'epilepsy death this 3 month period'),
        'ep_unified_symptom_code': Property(Types.CATEGORICAL, '', categories=['0', '1', '2', '3']),
        'ep_disability': Property(Types.REAL, 'disability weight for current 3 month period'),
    }

    # Declaration of how we will refer to any treatments that are related to this disease.
    TREATMENT_ID = 'antiepileptic'

    # Initial values of properties (for the initial population and newborns)
    _DEFAULT_PROPERTY_VALUES = (('ep_seiz_stat', '0'), ('ep_antiep', False), ('ep_epi_death', False),
                                ('ep_disability', 0))

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Read parameter values from file and get the DALY weights."""
        self.load_parameters_from_dataframe(
            read_csv_files(resourcefilepath / 'epilepsy' / 'ResourceFile_Epilepsy', files='parameter_values'))

        if 'HealthBurden' in self.sim.modules.keys():
            # get the DALY weight - 860-862 are the sequale codes for epilepsy
            for name, code in (('severe', 860), ('less_severe', 861), ('seizure_free', 862)):
                self.parameters[f'daly_wt_epilepsy_{name}'] = \
                    self.sim.modules['HealthBurden'].get_daly_weight(sequlae_code=code)

        # Register Symptom that this module will use
        self.sim.modules['SymptomManager'].register_symptom(Symptom.emergency("seizures"))

    def initialise_population(self, population):
        """Set our property values for the initial population."""
        df = population.props
        p = self.parameters
        for col, val in self._DEFAULT_PROPERTY_VALUES:
            df.loc[df.is_alive, col] = val

        # allocate initial ep_seiz_stat
        alive_idx = df.index[df.is_alive]
        df.loc[alive_idx, 'ep_seiz_stat'] = self.rng.choice(['0', '1', '2', '3'], size=len(alive_idx),
                                                            p=p['init_epil_seiz_status'])
        # Assign those with epilepsy seizure status 2 and 3 the seizure symptom at the start of the simulation
        self.sim.modules['SymptomManager'].change_symptom(
            person_id=df.index[df.is_alive & df.ep_seiz_stat.isin(['2', '3'])].to_list(),
            symptom_string='seizures', add_or_remove='+', disease_module=self)

        # allocate initial on antiepileptic seiz status 1, 2 and 3
        for status in ('1', '2', '3'):
            mask = df.is_alive & (df.ep_seiz_stat == status)
            df.loc[mask, 'ep_antiep'] = (self.rng.random_sample(size=mask.sum())
                                         < p[f'init_prop_antiepileptic_seiz_stat_{status}'])

    def initialise_simulation(self, sim):
        """Schedule the polling and logging events and look up the item codes of the medicines."""
        p = self.parameters
        sim.schedule_event(EpilepsyEvent(self), sim.date + DateOffset(months=p['main_polling_event_frequency_months']))
        sim.schedule_event(EpilepsyLoggingEvent(self),
                           sim.date + DateOffset(months=p['main_polling_event_initial_delay_months']))

        # Get item_codes for the consumables used in the HSI (in order of preference)
        hs = self.sim.modules['HealthSystem']
        self.item_codes = {name: hs.get_item_code_from_item_name(item) for name, item in (
            ('phenobarbitone', "Phenobarbital, 100 mg"),
            ('carbamazepine', 'Carbamazepine 200mg_1000_CMST'),
            ('phenytoin', 'Phenytoin sodium 100mg_1000_CMST'))}

    def on_birth(self, mother_id, child_id):
        """Initialise our properties for a newborn individual."""
        df = self.sim.population.props
        for col, val in self._DEFAULT_PROPERTY_VALUES:
            df.at[child_id, col] = val

    def report_daly_values(self):
        df = self.sim.population.props  # shortcut to population properties dataframe
        return df.loc[df.is_alive, 'ep_disability']

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of epilepsy for all individuals
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, 'ep_seiz_stat', (2, 3))
        return {'number_with_current_seizures': number_by_age_group_sex}

    def transition_seizure_stat(self):
        """
        This function handles all transitions in epilepsy seizure status, for those on and off anti epileptics. The
        function determines the current seizure status of those with epilepsy and based on their original status,
        and whether they are on anti epileptics determines a new seizure status
        """
        p = self.parameters
        rr = p['rr_effectiveness_antiepileptics']
        df = self.sim.population.props
        # For each current status, the possible transitions in the order in which random numbers are drawn:
        # (new status, base probability, whether anti epileptics multiply (improvement) or divide (worsening) it)
        transitions = (
            ('1', [('2', p['base_prob_3m_seiz_stat_infreq_none'], False)]),
            ('2', [('1', p['base_prob_3m_seiz_stat_none_infreq'], True),
                   ('3', p['base_prob_3m_seiz_stat_freq_infreq'], False)]),
            ('3', [('1', p['base_prob_3m_seiz_stat_none_freq'], False),
                   ('2', p['base_prob_3m_seiz_stat_infreq_freq'], True)]),
        )
        # get the population with each seizure status (before any status is updated)
        pops = {status: df.index[df.is_alive & (df.ep_seiz_stat == status)] for status, _ in transitions}
        for status, targets in transitions:
            pop = pops[status]
            on_antiep = df.loc[pop, 'ep_antiep'].to_numpy()
            changing = []
            for _, prob, improves in targets:
                random_draw = self.rng.random_sample(size=len(pop))
                eff_prob = np.where(on_antiep, prob * rr if improves else prob / rr, prob)
                changing.append(pop[eff_prob > random_draw])
            if len(targets) == 2:
                # If someone has been selected for both transitions, choose one based on the likelihood of each
                both = changing[0].intersection(changing[1])
                probs = [prob for _, prob, _ in targets]
                for person in both:
                    df.loc[person, 'ep_seiz_stat'] = self.rng.choice([t[0] for t in targets],
                                                                     p=np.divide(probs, sum(probs)))
                changing = [c.drop(both) for c in changing]
            for (new_status, _, _), idx in zip(targets, changing):
                df.loc[idx, 'ep_seiz_stat'] = new_status

    def stop_antiep(self, indices, probability):
        """stop individuals on antiep with given probability"""
        df = self.sim.population.props
        df.loc[indices, 'ep_antiep'] = probability < self.rng.random_sample(size=len(indices))

    def get_best_available_medicine(self, hsi_event) -> Union[None, str]:
        """Returns the best available medicine (as string), or None if none are available"""
        # Check what drugs are available. (`to_log` is set to false in order to not actually request the consumables
        # from the health system before we know what is available)
        available = {name: hsi_event.get_consumables(code, to_log=False) for name, code in self.item_codes.items()}
        # Return the most preferable medicine that is available
        return next((name for name, avail in available.items() if avail), None)

    def do_at_generic_first_appt_emergency(
        self,
        person_id: int,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        # Determine if treatment will start - depends on probability of prescribing, which is calibrated to
        # induce the right proportion of persons with epilepsy receiving treatment.
        if "seizures" in symptoms and self.rng.random_sample() < self.parameters[
                'prob_start_anti_epilep_when_seizures_detected_in_generic_first_appt']:
            schedule_hsi_event(HSI_Epilepsy_Start_Anti_Epileptic(person_id=person_id, module=self),
                               priority=0, topen=self.sim.date)


class EpilepsyEvent(RegularEvent, PopulationScopeEventMixin):
    """The regular event that actually changes individuals' epilepsy status"""

    def __init__(self, module):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(months=int(p['main_polling_event_frequency_months'])))
        for name in ('base_3m_prob_epilepsy', 'rr_epilepsy_above_threshold_age', 'prop_inc_epilepsy_seiz_freq',
                     'base_prob_3m_stop_antiepileptic', 'rr_stop_antiepileptic_seiz_infreq_or_freq',
                     'base_prob_3m_epi_death', 'daly_wt_epilepsy_severe', 'daly_wt_epilepsy_less_severe',
                     'daly_wt_epilepsy_seizure_free'):
            setattr(self, name, p[name])

    def apply(self, population):
        ep = self.module
        p = self.module.parameters
        rng = self.module.rng
        df = population.props

        # set ep_epi_death back to False after death
        df.loc[~df.is_alive & df.ep_epi_death, 'ep_epi_death'] = False
        df.loc[df.is_alive, 'ep_disability'] = 0

        # Onset of epilepsy among those who do not have epilepsy, with higher risk at/above the age threshold
        no_epilepsy = df.is_alive & (df.ep_seiz_stat == '0')
        alive_seiz_stat_0_idx = df.index[no_epilepsy]
        eff_prob_epilepsy = pd.Series(self.base_3m_prob_epilepsy, index=alive_seiz_stat_0_idx)
        eff_prob_epilepsy.loc[df.index[no_epilepsy & (df.age_years >= p['age_threshold_epilepsy_transition'])]] *= \
            self.rr_epilepsy_above_threshold_age
        epi_now = eff_prob_epilepsy > rng.random_sample(size=len(alive_seiz_stat_0_idx))
        # For those who have developed epilepsy, determine whether seizures are frequent (3) or infrequent (2)
        random_draw_02 = rng.random_sample(size=len(alive_seiz_stat_0_idx))
        df.loc[alive_seiz_stat_0_idx[epi_now & (self.prop_inc_epilepsy_seiz_freq > random_draw_02)],
               'ep_seiz_stat'] = '3'
        df.loc[alive_seiz_stat_0_idx[epi_now & (self.prop_inc_epilepsy_seiz_freq <= random_draw_02)],
               'ep_seiz_stat'] = '2'
        # Calculate & log the incidence of epilepsy
        n_incident_epilepsy = epi_now.sum()
        n_alive = df.is_alive.sum()
        incidence_epilepsy = (n_incident_epilepsy * p['incidence_calculation_annualization_factor'] *
                              p['incidence_calculation_per_population_factor']) / n_alive if n_alive > 0 else 0
        logger.info(key='inc_epilepsy', data={'incidence_epilepsy': incidence_epilepsy,
                                              'n_incident_epilepsy': n_incident_epilepsy, 'n_alive': n_alive})

        ep.transition_seizure_stat()

        # stop antiepileptics: at the base rate if ep_seiz_stat = 1, and at a relative rate if ep_seiz_stat = 2 or 3
        alive_seiz_stat_1_antiep_idx = df.index[df.is_alive & (df.ep_seiz_stat == '1') & df.ep_antiep]
        alive_seiz_stat_2_or_3_antiep_idx = df.index[df.is_alive & (df.ep_seiz_stat.isin(['2', '3'])) & df.ep_antiep]
        ep.stop_antiep(alive_seiz_stat_1_antiep_idx, self.base_prob_3m_stop_antiepileptic)
        ep.stop_antiep(alive_seiz_stat_2_or_3_antiep_idx,
                       self.base_prob_3m_stop_antiepileptic * self.rr_stop_antiepileptic_seiz_infreq_or_freq)

        # disability: note disability weights from gbd do not map fully onto epilepsy states in model - could
        # re-visit this proposed mapping
        for status, daly_wt in (('1', self.daly_wt_epilepsy_seizure_free), ('2', self.daly_wt_epilepsy_less_severe),
                                ('3', self.daly_wt_epilepsy_severe)):
            df.loc[df.is_alive & (df.ep_seiz_stat == status), 'ep_disability'] = daly_wt

        # determine if those having seizures will die as a result of epilepsy, and schedule any deaths
        alive_seiz_stat_2_or_3_idx = df.index[df.is_alive & (df.ep_seiz_stat.isin(['2', '3']))]
        chosen = self.base_prob_3m_epi_death > rng.random_sample(size=len(alive_seiz_stat_2_or_3_idx))
        df.loc[alive_seiz_stat_2_or_3_idx, 'ep_epi_death'] = chosen
        for individual_id in alive_seiz_stat_2_or_3_idx[chosen]:
            self.sim.schedule_event(InstantaneousDeath(self.module, individual_id, 'Epilepsy'), self.sim.date)

        # -------------------- UPDATING OF SYMPTOM OF seizures OVER TIME --------------------------------
        for add_or_remove, statuses in (('+', ['2', '3']), ('-', ['0', '1'])):
            self.sim.modules['SymptomManager'].change_symptom(
                person_id=df.index[df.is_alive & df.ep_seiz_stat.isin(statuses)].to_list(),
                symptom_string='seizures', add_or_remove=add_or_remove, disease_module=self.module)


class EpilepsyLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        # run this event every 3 month
        self.repeat = 3
        super().__init__(module, frequency=DateOffset(months=self.repeat))

    def apply(self, population):
        """Get some summary statistics and log them"""
        df = population.props
        p = self.module.parameters

        status_groups = df[["ep_seiz_stat", "is_alive", "ep_antiep"]].groupby('ep_seiz_stat').sum()
        n_seiz_stat_1_3 = sum(status_groups.iloc[1:].is_alive)
        n_seiz_stat_2_3 = sum(status_groups.iloc[2:].is_alive)
        n_antiep = int((df.is_alive & df.ep_antiep).sum())
        n_epi_death = int(df.ep_epi_death.sum())

        status_groups['prop_seiz_stats'] = status_groups.is_alive / sum(status_groups.is_alive)
        status_groups['prop_seiz_stat_on_anti_ep'] = status_groups['ep_antiep'] / status_groups.is_alive
        status_groups['prop_seiz_stat_on_anti_ep'] = status_groups['prop_seiz_stat_on_anti_ep'].fillna(0)
        epi_death_rate = \
            (n_epi_death * p['incidence_calculation_annualization_factor'] *
             p['death_calculation_per_population_factor']) / n_seiz_stat_2_3 if n_seiz_stat_2_3 > 0 else 0.0

        # Proportion of those with infrequent or frequent seizures currently on anti-epileptics
        prop_freq_or_infreq_seiz_on_antiep = status_groups[2:].ep_antiep.sum() / status_groups[2:].is_alive.sum() \
            if status_groups[2:].is_alive.sum() > 0 else 0

        logger.info(key='epilepsy_logging',
                    data={
                        **{f'prop_seiz_stat_{i}': status_groups['prop_seiz_stats'].iloc[i] for i in range(4)},
                        'prop_freq_or_infreq_seiz_on_antiep': prop_freq_or_infreq_seiz_on_antiep,
                        **{f'prop_antiepilep_seiz_stat_{i}': status_groups['prop_seiz_stat_on_anti_ep'].iloc[i]
                           for i in range(4)},
                        'n_epi_death': n_epi_death,
                        'cum_deaths': (~df.is_alive).sum(),
                        'epi_death_rate': epi_death_rate,
                        'n_seiz_stat_1_3': n_seiz_stat_1_3,
                        'n_seiz_stat_2_3': n_seiz_stat_2_3,
                        'n_antiep': n_antiep
                    })


# Equipment for children with severe epilepsy
_PAEDIATRIC_EQUIPMENT = ('Paediatric Corner sit', 'Paediatric CP Chair', 'Paediatric mat', 'Paediatric rollator',
                         'Paediatric Standing frame')

# Doses of each medicine, by duration of the prescription in months
_DOSES = {'phenobarbitone': {3: 9131, 12: 36_525},  # 100mg per day - 3/12 months
          'carbamazepine': {3: 91_311, 12: 365_250},  # 1000mg per day - 3/12 months
          'phenytoin': {3: 27_393, 12: 109_575}}  # 300mg per day - 3/12 months


class HSI_Epilepsy_Start_Anti_Epileptic(HSI_Event, IndividualScopeEventMixin):
    """
    This is a Health System Interaction Event.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        self.TREATMENT_ID = 'Epilepsy_Treatment_Start'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1b'
        self._MAX_NUMBER_OF_FAILED_ATTEMPTS_BEFORE_DEFAULTING = module.parameters[
            "max_num_of_failed_attempts_before_defaulting"]
        self._counter_of_failed_attempts_due_to_unavailable_medicines = 0

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        p = self.module.parameters

        # Add assessment and mobility equipment for severe epilepsy cases (frequent seizures), and pediatric equipment
        # for children with severe epilepsy
        if df.at[person_id, 'ep_seiz_stat'] == '3':
            self.add_equipment({'Wheelchair'})
            if df.at[person_id, 'age_years'] < p['pediatric_age_threshold']:
                self.add_equipment(set(_PAEDIATRIC_EQUIPMENT))

        # Check what drugs are available
        best_available_medicine = self.module.get_best_available_medicine(self)

        if best_available_medicine is not None:
            # Request the medicine (for 3 months) and show that this person is currently on medication
            self.get_consumables({self.module.item_codes[best_available_medicine]:
                                  _DOSES[best_available_medicine][3]})
            df.at[person_id, 'ep_antiep'] = True
            # Schedule a follow-up:
            hs.schedule_hsi_event(
                hsi_event=HSI_Epilepsy_Follow_Up(module=self.module, person_id=person_id),
                topen=self.sim.date + DateOffset(months=int(p['medicine_follow_up_frequency_months'])),
                tclose=None,
                priority=0
            )

        elif (
            self._counter_of_failed_attempts_due_to_unavailable_medicines
            < self._MAX_NUMBER_OF_FAILED_ATTEMPTS_BEFORE_DEFAULTING
        ):
            # If no medicine is available, run this HSI again after retry period
            self._counter_of_failed_attempts_due_to_unavailable_medicines += 1
            hs.schedule_hsi_event(
                hsi_event=self,
                topen=self.sim.date + pd.DateOffset(months=int(p['unavailable_medicine_retry_months'])),
                tclose=None,
                priority=0)


class HSI_Epilepsy_Follow_Up(HSI_Event, IndividualScopeEventMixin):

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        self._MAX_NUMBER_OF_FAILED_ATTEMPTS_BEFORE_DEFAULTING = module.parameters[
            "max_num_of_failed_attempts_before_defaulting"]
        self._DEFAULT_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})
        self._REPEATED_APPT_FOOTPRINT = self.make_appt_footprint({'PharmDispensing': 1})
        self.TREATMENT_ID = "Epilepsy_Treatment_Followup"
        self.EXPECTED_APPT_FOOTPRINT = self._DEFAULT_APPT_FOOTPRINT
        self.ACCEPTED_FACILITY_LEVEL = '1b'
        self._counter_of_failed_attempts_due_to_unavailable_medicines = 0

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        p = self.module.parameters

        # If the person is dead or does not remain on anti-epileptics, do nothing:
        if not df.at[person_id, 'is_alive'] or not df.at[person_id, 'ep_antiep']:
            return hs.get_blank_appt_footprint()

        # Add equipment for severe epilepsy (frequent seizures) rehabilitation and support at follow-up visits, and
        # pediatric equipment for children with severe epilepsy
        if df.at[person_id, 'ep_seiz_stat'] == '3':
            self.add_equipment({
                'Adaptive communication switches (Infrared switches)', 'Speech therapy kit', 'Bobath bed',
                'Box and Block Test', 'Built Up (adapted) Utensils', 'Goniometer', 'Grasp Dynamometer',
                'Hand function kits', 'Hot Pack Therapy Units', 'Interferential therapy machine', 'Muscle stimulator',
                'TENs Unit', 'Transcutaneous electrical neuromuscular stimulation', 'Exercise Mats', 'Gym mat',
                'Parallel Bars', 'Pulley System', 'Suspension Slings', 'Rehabilitation wall bars', 'Rollators',
                'Walking Frame', 'Walking Cane', 'Overhead pulley', 'Training stairs', 'Stress Ball', 'Wheelchair',
                'Ordinary balls', 'Medicinal Balls (Sets of 0.5kgs, 1kg, 2kgs, 3kgs, 4kgs, 5kgs)', 'Exercise ball'
            })
            if df.at[person_id, 'age_years'] < p['pediatric_age_threshold']:
                self.add_equipment(set(_PAEDIATRIC_EQUIPMENT))

        # Request the medicine
        best_available_medicine = self.module.get_best_available_medicine(self)
        if best_available_medicine is not None:
            # Schedule a reoccurrence of this follow-up based on seizure severity (more frequent if ep_seiz_stat == '3')
            fu_mnths = p['severe_follow_up_frequency_months'] if df.at[person_id, 'ep_seiz_stat'] == '3' \
                else p['standard_follow_up_frequency_months']

            # The medicine is available, so request it
            self.get_consumables({self.module.item_codes[best_available_medicine]:
                                  _DOSES[best_available_medicine][int(fu_mnths)]})

            # Reset counter of "failed attempts" and put the appointment for the next occurrence to the usual
            self._counter_of_failed_attempts_due_to_unavailable_medicines = 0
            self.EXPECTED_APPT_FOOTPRINT = self._DEFAULT_APPT_FOOTPRINT
            next_appt_months = fu_mnths
        elif (
            self._counter_of_failed_attempts_due_to_unavailable_medicines
            < self._MAX_NUMBER_OF_FAILED_ATTEMPTS_BEFORE_DEFAULTING
        ):
            # Nothing is available currently: schedule a recurrence of this appointment, with a modified
            # footprint. (This will repeat a certain number of time before the person defaults to being off
            # anti-epileptics: see next clause.)
            self._counter_of_failed_attempts_due_to_unavailable_medicines += 1
            self.EXPECTED_APPT_FOOTPRINT = self._REPEATED_APPT_FOOTPRINT
            next_appt_months = p['unavailable_appt_retry_months']
        else:
            # No medicine is available and the maximum number of repeats has been reached: The person will default
            # to being off the anti-epileptics and no further follow-ups are scheduled.
            df.at[person_id, 'ep_antiep'] = False
            return
        hs.schedule_hsi_event(hsi_event=self, topen=self.sim.date + DateOffset(months=int(next_appt_months)),
                              tclose=None, priority=0)
