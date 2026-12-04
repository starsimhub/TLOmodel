"""
Epilepsy: seizure status, anti-epileptic treatment, and deaths (as TLO's `tlo.methods.epilepsy`)
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.healthsystem import HSI
from tlo.methods.symptommanager import Symptom

__all__ = ['Epilepsy']

logger = logging.getLogger('tlo.methods.epilepsy')
logger.setLevel(logging.INFO)


def tlo_rows(sim):
    """
    The rows in TLO's population dataframe: everyone so far, plus the empty rows it adds ahead of births, 2% of the
    starting population at a time (TLO's `Population.do_birth()`)
    """
    n0 = sim.pars.n_agents
    step = int(np.ceil(0.02 * n0))
    return n0 + int(np.ceil((sim.people.uid.len_used - n0) / step)) * step


class Epilepsy(Module):
    """
    Epilepsy: seizure status ('0' never, '1' none now, '2' infrequent, '3' frequent seizures), changing every
    3 months, with treatment that makes seizures less likely, started at an emergency first appointment
    """
    INIT_DEPENDENCIES = {'Demography', 'HealthBurden', 'HealthSystem', 'SymptomManager'}
    CAUSES_OF_DEATH = {'Epilepsy': Cause('Epilepsy', 'Idiopathic epilepsy')}
    CAUSES_OF_DISABILITY = {'Epilepsy': Cause('Epilepsy', 'Idiopathic epilepsy')}
    SYMPTOMS = [Symptom.emergency('seizures')]
    MEDICINES = {'phenobarbitone': 'Phenobarbital, 100 mg', 'carbamazepine': 'Carbamazepine 200mg_1000_CMST',
                 'phenytoin': 'Phenytoin sodium 100mg_1000_CMST'} # In order of preference
    DOSES = {3: [9131, 91_311, 27_393], 12: [36_525, 365_250, 109_575]} # Of each medicine, for 3 or 12 months
    # Equipment for severe epilepsy (seizure status '3'): at the start, at follow-ups, and for children at both
    START_EQUIPMENT = {'Wheelchair'}
    FOLLOW_UP_EQUIPMENT = {
        'Adaptive communication switches (Infrared switches)', 'Speech therapy kit', 'Bobath bed', 'Box and Block Test',
        'Built Up (adapted) Utensils', 'Goniometer', 'Grasp Dynamometer', 'Hand function kits', 'Hot Pack Therapy Units',
        'Interferential therapy machine', 'Muscle stimulator', 'TENs Unit', 'Transcutaneous electrical neuromuscular stimulation',
        'Exercise Mats', 'Gym mat', 'Parallel Bars', 'Pulley System', 'Suspension Slings', 'Rehabilitation wall bars',
        'Rollators', 'Walking Frame', 'Walking Cane', 'Overhead pulley', 'Training stairs', 'Stress Ball', 'Wheelchair',
        'Ordinary balls', 'Medicinal Balls (Sets of 0.5kgs, 1kg, 2kgs, 3kgs, 4kgs, 5kgs)', 'Exercise ball'}
    CHILD_EQUIPMENT = {'Paediatric Corner sit', 'Paediatric CP Chair', 'Paediatric mat', 'Paediatric rollator', 'Paediatric Standing frame'}

    def __init__(self, name='epilepsy', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'epilepsy' / 'ResourceFile_Epilepsy', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.CatArr('ep_seiz_stat', ['0', '1', '2', '3'], default='0'),
            ss.BoolArr('ep_antiep', label='On anti-epileptics'),
            ss.BoolArr('ep_epi_death', label='Died of epilepsy in this 3-month period'),
            ss.FloatArr('ep_disability', default=0.0, label='Disability weight for the current 3-month period'),
            ss.CatArr('ep_unified_symptom_code', ['0', '1', '2', '3']), # Declared but never set in TLO, so always unset
        )
        self.rng = ss.random(name='epilepsy')
        self.rng_init = ss.choice(a=4, p=self.pars.init_epil_seiz_status, name='init_seiz_stat')
        self.start_hsi = HSI_Epilepsy_Start_Anti_Epileptic(self)
        self.follow_up_hsi = HSI_Epilepsy_Follow_Up(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        hb = self.sim.custom.get('healthburden')
        if hb is not None:
            p.daly_wt_epilepsy_severe = hb.get_daly_weight(860)
            p.daly_wt_epilepsy_less_severe = hb.get_daly_weight(861)
            p.daly_wt_epilepsy_seizure_free = hb.get_daly_weight(862)
        hs = self.sim.healthsystem
        self.item_codes = {med: hs.get_item_code_from_item_name(item) for med, item in self.MEDICINES.items()}

        uids = self.sim.people.alive.uids
        self.ep_seiz_stat[uids] = self.rng_init.rvs(uids)
        self.sim.symptommanager.change_symptom(uids[self.ep_seiz_stat[uids] >= 2], 'seizures', '+', self)
        for status in ['1', '2', '3']:
            these = (self.ep_seiz_stat == status).uids
            self.ep_antiep[these] = self.rng.rvs(these) < p[f'init_prop_antiepileptic_seiz_stat_{status}']
        months = int(p.main_polling_event_frequency_months)
        self.regular(self.poll, months=months, start=pd.DateOffset(months=months))
        self.regular(self.record, months=3, start=pd.DateOffset(months=int(p.main_polling_event_initial_delay_months)))
        return

    def poll(self):
        """ TLO's `EpilepsyEvent`: new cases, changes in seizure status and treatment, disability, and deaths """
        p = self.pars
        ppl = self.sim.people
        self.ep_epi_death[ppl.dead.uids] = False # Only matters for the dead: the alive are reset below
        alive = ppl.alive.uids
        self.ep_disability[alive] = 0.0

        never = alive[self.ep_seiz_stat[alive] == self.ep_seiz_stat.code('0')]
        prob = np.where(self.sim.demography.age_years[never] >= p.age_threshold_epilepsy_transition,
                        p.base_3m_prob_epilepsy * p.rr_epilepsy_above_threshold_age, p.base_3m_prob_epilepsy)
        new = prob > self.rng.rvs(never)
        frequent = p.prop_inc_epilepsy_seiz_freq > self.rng.rvs(never)
        self.ep_seiz_stat[never[new & frequent]] = '3'
        self.ep_seiz_stat[never[new & ~frequent]] = '2'
        n_new, n_alive = int(new.sum()), len(alive)
        rate = n_new * p.incidence_calculation_annualization_factor * p.incidence_calculation_per_population_factor / n_alive if n_alive else 0
        logger.info(key='inc_epilepsy', data=dict(incidence_epilepsy=rate, n_incident_epilepsy=n_new, n_alive=n_alive))

        self.transition_seizure_stat(alive)
        stat = self.ep_seiz_stat[alive]
        on = self.ep_antiep[alive]
        none_now = alive[(stat == 1) & on]
        seizures = alive[(stat >= 2) & on]
        self.ep_antiep[none_now] = p.base_prob_3m_stop_antiepileptic < self.rng.rvs(none_now)
        self.ep_antiep[seizures] = p.base_prob_3m_stop_antiepileptic * p.rr_stop_antiepileptic_seiz_infreq_or_freq < self.rng.rvs(seizures)

        weights = np.array([0.0, p.daly_wt_epilepsy_seizure_free, p.daly_wt_epilepsy_less_severe, p.daly_wt_epilepsy_severe])
        stat = self.ep_seiz_stat[alive]
        self.ep_disability[alive] = weights[stat]

        at_risk = alive[stat >= 2]
        dies = p.base_prob_3m_epi_death > self.rng.rvs(at_risk)
        self.ep_epi_death[at_risk] = dies
        self.sim.demography.do_death(at_risk[dies], 'Epilepsy')

        sm = self.sim.symptommanager
        sm.change_symptom(alive[stat >= 2], 'seizures', '+', self)
        sm.change_symptom(alive[stat <= 1], 'seizures', '-', self)
        return

    def transition_seizure_stat(self, alive):
        """ Changes between seizure statuses 1, 2 and 3, made less likely to worsen by treatment (TLO's `transition_seizure_stat()`) """
        p = self.pars
        rr = p.rr_effectiveness_antiepileptics
        stat = self.ep_seiz_stat[alive]
        on = self.ep_antiep[alive]
        p12, p21, p23 = p.base_prob_3m_seiz_stat_infreq_none, p.base_prob_3m_seiz_stat_none_infreq, p.base_prob_3m_seiz_stat_freq_infreq
        p31, p32 = p.base_prob_3m_seiz_stat_none_freq, p.base_prob_3m_seiz_stat_infreq_freq
        new = stat.copy()

        s1 = alive[stat == 1]
        new[stat == 1] = np.where(np.where(on[stat == 1], p12 / rr, p12) > self.rng.rvs(s1), 2, 1)

        def two_ways(rows, prob_a, prob_b, to_a, to_b, base_a, base_b):
            """ Two independent chances to move; someone who gets both goes one way, in proportion to the base chances """
            uids = alive[rows]
            a = prob_a > self.rng.rvs(uids)
            b = prob_b > self.rng.rvs(uids)
            both = a & b
            pick_a = self.rng.rvs(uids) < base_a / (base_a + base_b)
            out = stat[rows].copy()
            out[a & ~b] = to_a
            out[b & ~a] = to_b
            out[both] = np.where(pick_a[both], to_a, to_b)
            return out

        s2 = stat == 2
        new[s2] = two_ways(s2, np.where(on[s2], p21 * rr, p21), np.where(on[s2], p23 / rr, p23), 1, 3, p21, p23)
        s3 = stat == 3
        new[s3] = two_ways(s3, np.where(on[s3], p31 / rr, p31), np.where(on[s3], p32 * rr, p32), 1, 2, p31, p32)
        self.ep_seiz_stat[alive] = new
        return

    def record(self):
        """ TLO's `EpilepsyLoggingEvent`: who has which seizure status, and on treatment (the 'epilepsy_logging' log) """
        p = self.pars
        ppl = self.sim.people
        alive = ppl.alive.uids
        stat = self.ep_seiz_stat[alive]
        on = self.ep_antiep[alive]
        n = np.bincount(stat, minlength=4)
        everyone = slice(0, ppl.uid.len_used)
        stat_all, on_all = self.ep_seiz_stat.raw[everyone], self.ep_antiep.raw[everyone]
        n_on = np.bincount(stat_all[on_all & (stat_all >= 0)], minlength=4) # TLO bug (kept to match TLO): counts the dead still marked as on treatment, over the living; fix: n_on = np.bincount(stat[on], minlength=4)
        n_epi_death = int(self.ep_epi_death.raw[:ppl.uid.len_used].sum())
        n_23 = n[2:].sum()
        row = {f'prop_seiz_stat_{i}': n[i] / n.sum() for i in range(4)}
        row['prop_freq_or_infreq_seiz_on_antiep'] = n_on[2:].sum() / n_23 if n_23 else 0
        row.update({f'prop_antiepilep_seiz_stat_{i}': n_on[i] / n[i] if n[i] else 0.0 for i in range(4)})
        # TLO bug (kept to match TLO): cum_deaths counts the empty rows of TLO's dataframe, besides the dead (fix: n_dead)
        row.update(n_epi_death=n_epi_death, cum_deaths=tlo_rows(self.sim) - len(alive),
                   epi_death_rate=n_epi_death * p.incidence_calculation_annualization_factor * p.death_calculation_per_population_factor / n_23 if n_23 else 0.0,
                   n_seiz_stat_1_3=int(n[1:].sum()), n_seiz_stat_2_3=int(n_23), n_antiep=int(on.sum()))
        logger.info(key='epilepsy_logging', data=row)
        return

    def report_daly_values(self):
        return self.ep_disability[self.sim.people.alive.uids]

    def best_medicine(self, uids, hsi):
        """ The first medicine available to each person, in order of preference (index into MEDICINES, or -1 for none), checked without logging as TLO """
        best = np.full(len(uids), -1)
        for i, med in enumerate(self.MEDICINES):
            avail = hsi.get_consumables(uids, self.item_codes[med], to_log=False)
            best[(best < 0) & avail] = i
        return best

    def request_medicine(self, uids, best, hsi, months):
        """ Request each person's best medicine (as `best_medicine()`), `months`' worth, logged as TLO """
        for i, med in enumerate(self.MEDICINES):
            for m in np.unique(months):
                these = (best == i) & (months == m)
                if these.any():
                    hsi.get_consumables(uids[these], {self.item_codes[med]: self.DOSES[int(m)][i]})
        return

    def add_equipment(self, uids, hsi, items):
        """ The equipment TLO records for those with frequent seizures (and more for children) """
        severe = uids[self.ep_seiz_stat[uids] == self.ep_seiz_stat.code('3')]
        hsi.add_equipment(severe, items)
        hsi.add_equipment(severe[self.sim.demography.age_years[severe] < self.pars.pediatric_age_threshold], self.CHILD_EQUIPMENT)
        return

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ Someone seen for seizures may be started on anti-epileptics """
        seizures = uids[self.sim.symptommanager.has(uids, 'seizures')]
        start = seizures[self.rng.rvs(seizures) < self.pars.prob_start_anti_epilep_when_seizures_detected_in_generic_first_appt]
        self.sim.healthsystem.schedule(self.start_hsi, start, topen=self.day)

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_with_current_seizures': self.count_by_sex_and_age(np.isin(self.ep_seiz_stat[alive], [2, 3]))}


class HSI_Epilepsy_Start_Anti_Epileptic(HSI):
    """ Start anti-epileptics if a medicine is available, or try again (up to a limit) a month later """
    TREATMENT_ID = 'Epilepsy_Treatment_Start'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        ep = self.module
        p = ep.pars
        hs = self.hs
        ep.add_equipment(uids, self, ep.START_EQUIPMENT)
        best = ep.best_medicine(uids, self)
        got = best >= 0
        ep.request_medicine(uids, best, self, np.full(len(uids), 3))
        ep.ep_antiep[uids[got]] = True
        hs.schedule(ep.follow_up_hsi, uids[got], topen=ep.days_from_now(months=int(p.medicine_follow_up_frequency_months)))
        retry = ~got & (info < p.max_num_of_failed_attempts_before_defaulting)
        hs.schedule(self, uids[retry], topen=ep.days_from_now(months=int(p.unavailable_medicine_retry_months)), info=info[retry] + 1)
        return


class HSI_Epilepsy_Follow_Up(HSI):
    """ A follow-up for someone on anti-epileptics: more medicine, or a pharmacy visit a month later if none was available """
    TREATMENT_ID = 'Epilepsy_Treatment_Followup'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}, {'PharmDispensing': 1}] # The first visit; a repeat visit after medicine was unavailable

    def apply(self, uids, info):
        ep = self.module
        p = ep.pars
        hs = self.hs
        on = ep.ep_antiep[uids]
        ep.add_equipment(uids[on], self, ep.FOLLOW_UP_EQUIPMENT)
        best = np.full(len(uids), -1)
        best[on] = ep.best_medicine(uids[on], self)
        got = best >= 0
        severe = ep.ep_seiz_stat[uids] == ep.ep_seiz_stat.code('3')
        months = np.where(severe, int(p.severe_follow_up_frequency_months), int(p.standard_follow_up_frequency_months))
        ep.request_medicine(uids, best, self, months)
        for m in np.unique(months[got]):
            these = got & (months == m)
            hs.schedule(self, uids[these], topen=ep.days_from_now(months=int(m)))
        retry = on & ~got & (info < p.max_num_of_failed_attempts_before_defaulting)
        hs.schedule(self, uids[retry], topen=ep.days_from_now(months=int(p.unavailable_appt_retry_months)), footprint=1, info=info[retry] + 1)
        ep.ep_antiep[uids[on & ~got & ~retry]] = False
        return ~on # No appointment for someone no longer on treatment
