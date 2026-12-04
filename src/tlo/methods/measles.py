"""
Measles (as TLO's `tlo.methods.measles`): a seasonal monthly chance of infection, reduced by vaccination (EPI),
symptoms by age, death or recovery, and treatment that makes death less likely.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import AGE_RANGES, Cause, Module, read_pars, resources
from tlo.methods.healthsystem import HSI
from tlo.methods.symptommanager import Symptom

__all__ = ['Measles']

logger = logging.getLogger('tlo.methods.measles')

SYMPTOMS = ['rash', 'fever', 'diarrhoea', 'encephalitis', 'otitis_media', 'respiratory_symptoms', 'eye_complaint']
DALY_CODES = dict(rash=205, fever=205, diarrhoea=205, encephalitis=206, otitis_media=205, respiratory_symptoms=206, eye_complaint=205)


class Measles(Module):
    """ Measles infection: onset some days after infection, then death or recovery (sooner with treatment) """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {'Measles': Cause('Measles', 'Measles')}
    CAUSES_OF_DISABILITY = {'Measles': Cause('Measles', 'Measles')}

    def __init__(self, name='measles', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_Measles'
        self.define_pars(**read_pars(d / 'parameters.csv'))
        self.update_pars(**kwargs)
        p = self.pars
        probs = pd.read_csv(d / 'symptoms.csv').pivot(index='age', columns='symptom', values='probability')
        self.symptom_probs = probs.reindex(range(int(p.age_min_symptoms_constant_rate) + 1))[SYMPTOMS].fillna(0).values # [age, symptom]
        self.cfr = pd.read_csv(d / 'cfr.csv').set_index('age').probability.reindex(range(int(p.age_min_symptoms_constant_rate) + 1)).values
        self.SYMPTOMS = [Symptom('rash', odds_ratio_health_seeking_in_children=p.odds_ratio_health_seeking_in_children_rash, odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_in_adults_rash),
                         Symptom('otitis_media', odds_ratio_health_seeking_in_children=p.odds_ratio_health_seeking_in_children_otitis_media, odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_in_adults_otitis_media),
                         Symptom.emergency('encephalitis')]
        self.define_states(
            ss.BoolArr('me_has_measles'),
            ss.FloatArr('me_date_measles', label='Day of onset of measles'),
            ss.BoolArr('me_on_treatment'),
            ss.FloatArr('ti_onset', label='Day of a scheduled onset'),
            ss.FloatArr('ti_death', label='Day of a scheduled death'),
            ss.FloatArr('ti_resolve', label='Day of a scheduled recovery'),
        )
        self.rng = ss.random(name='measles')
        self.rng_onset = ss.random(name='measles_onset_day')
        self.rng_symptoms = ss.randint(p.symptom_onset_min_days, p.symptom_onset_max_days, name='measles_symptom_delay')
        self.rng_death_day = ss.randint(p.death_timing_min_days, p.death_timing_max_days, name='measles_death_delay')
        self.rng_resolve_day = ss.randint(p.natural_resolution_min_days, p.natural_resolution_max_days, name='measles_resolve_delay')
        self.treatment = HSI_Measles_Treatment(self)
        return

    def init_post(self):
        super().init_post()
        hb = self.sim.custom.get('healthburden')
        self.daly_wts = {s: hb.get_daly_weight(c) for s, c in DALY_CODES.items()} if hb else {}
        code = self.sim.healthsystem.get_item_code_from_item_name
        self.items = dict(vit_A=code('Vitamin A, caplet, 100,000 IU'), severe_diarrhoea=code('ORS, sachet'),
                          severe_pneumonia=code('Oxygen, 1000 liters, primarily with oxygen cylinders'))
        self.regular(self.infect, months=int(self.pars.main_polling_event_frequency_months))
        self.regular(self.log_month, months=1)
        self.regular(self.log_fortnight, days=14)
        self.regular(self.log_year, years=1)
        return

    def report_daly_values(self):
        """ The disability of each symptom (from any cause, as TLO), summed """
        sm = self.sim.symptommanager
        alive = self.sim.people.alive.uids
        out = np.zeros(len(alive))
        for s, w in self.daly_wts.items():
            out += sm.has(alive, s) * w # TLO bug (kept to match TLO): counts the symptom whatever causes it (e.g. spurious fever); fix: sm.caused_by(alive, s, self)
        return out

    def step(self):
        self.onsets()
        self.deaths_and_recoveries()
        return

    def infect(self):
        """ TLO's `MeaslesEvent`: new infections this month (seasonal), each with an onset on a random day in the period """
        p = self.pars
        months = int(p.main_polling_event_frequency_months)
        alive = self.sim.people.alive.uids
        beta = p.beta_baseline * (1 + p.beta_scale * np.cos(2 * np.pi * (self.date.month - p.phase_shift) / p.period))
        protect = np.ones(len(alive))
        epi = self.sim.custom.get('epi')
        if epi is not None:
            doses = epi.va_measles[alive]
            protect[doses == 1] *= 1 - p.vaccine_efficacy_1
            protect[doses > 1] *= 1 - p.vaccine_efficacy_2
        new = alive[~self.me_has_measles[alive] & (self.sim.people.age[alive] >= p.maternal_immunity_age_threshold) & (self.rng.rvs(alive) < beta * protect)]
        n_days = self.days_from_now(months=months) - self.day
        day = self.day + (self.rng_onset.rvs(new) * n_days).astype(int) # TLO's random_date(): a day in [today, today + the period)
        self.ti_onset[new] = np.fmin(self.ti_onset[new], day) # TLO can schedule two onsets for one person; only the first is kept here
        return

    def onsets(self):
        """ TLO's `MeaslesOnsetEvent`: symptoms by age some days later, then death or recovery """
        p = self.pars
        uids = (self.ti_onset == self.day).uids
        if not len(uids):
            return
        self.ti_onset[uids] = np.nan
        age = np.minimum(self.sim.demography.age_years[uids], int(p.age_min_symptoms_constant_rate))
        self.me_has_measles[uids] = True
        self.me_date_measles[uids] = self.day
        self.me_on_treatment[uids] = False
        onset = self.day + self.rng_symptoms.rvs(uids)
        sm = self.sim.symptommanager
        for j, s in enumerate(SYMPTOMS):
            has = self.rng.rvs(uids) < self.symptom_probs[age, j]
            for d in np.unique(onset[has]):
                sm.change_symptom(uids[has & (onset == d)], s, '+', self, date_of_onset=d)
        dies = self.rng.rvs(uids) < self.cfr[age]
        self.ti_death[uids[dies]] = onset[dies] + self.rng_death_day.rvs(uids[dies])
        self.ti_resolve[uids[~dies]] = onset[~dies] + self.rng_resolve_day.rvs(uids[~dies])

    def deaths_and_recoveries(self):
        """ TLO's `MeaslesDeathEvent` (fewer deaths if treated) and `MeaslesSymptomResolveEvent` """
        p = self.pars
        dying = (self.ti_death == self.day).uids
        if len(dying):
            self.ti_death[dying] = np.nan
            dying = dying[self.me_has_measles[dying]]
            treated = self.me_on_treatment[dying]
            dies = ~treated | (self.rng.rvs(dying) < 1.0 - p.reduction_in_death_risk_measle_treated)
            self.sim.demography.do_death(dying[dies], 'Measles')
        resolve = (self.ti_resolve == self.day).uids
        if len(resolve):
            self.ti_resolve[resolve] = np.nan
            resolve = resolve[self.me_has_measles[resolve]]
            self.sim.symptommanager.clear_symptoms(resolve, self)
            self.me_has_measles[resolve] = False
            self.me_on_treatment[resolve] = False

    def do_at_generic_first_appt(self, uids, hsi):
        rash = uids[self.sim.symptommanager.has(uids, 'rash')]
        under5 = self.sim.demography.age_years[rash] < 5
        self.sim.healthsystem.schedule(self.treatment, rash, topen=self.day, priority=0, footprint=np.where(under5, 0, 1))

    def recent_cases(self, months):
        """ Everyone (alive or not, as TLO) whose measles began in the past months """
        n = self.sim.people.uid.len_used
        since = self.day - (self.date.to_pandas() - (self.date.to_pandas() - pd.DateOffset(months=months))).days
        return ss.uids(np.flatnonzero(self.me_date_measles.raw[:n] > since))

    def log_month(self):
        cases = len(self.recent_cases(1))
        pop = len(self.sim.people.alive.uids)
        logger.info(key='incidence', data={'number_new_cases': cases, 'population': pop, 'inc_1000people': cases / pop * 1000},
                    description='summary of measles incidence per 1000 people per month')

    def log_fortnight(self):
        sm = self.sim.symptommanager
        alive = self.sim.people.alive.uids
        n = int((self.me_has_measles[alive] & sm.has(alive, 'rash')).sum())
        out = {'Key': set(SYMPTOMS)}
        for s in SYMPTOMS:
            out[s] = len(sm.who_has(s)) / n if n else 0.0
        logger.info(key='measles_symptoms', data=out, description='summary of measles symptoms each month')

    def log_year(self):
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        counts = np.bincount(d.age_range[alive], minlength=len(AGE_RANGES))
        logger.info(key='pop_age_range', data=dict(zip(AGE_RANGES, counts)), description='population sizes by age range')
        cases = self.recent_cases(1) # TLO bug (kept to match TLO): the yearly log counts only the past month's cases; fix: recent_cases(12)
        by_age = pd.Series(np.bincount(d.age_range.raw[cases], minlength=len(AGE_RANGES)), index=AGE_RANGES)
        by_age = by_age / len(cases) if len(cases) else by_age.astype(float)
        logger.info(key='measles_incidence_age_range', data=by_age.to_dict(), description='measles incidence by age group')

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_with_measles': self.count_by_sex_and_age(self.me_has_measles[alive])}


class HSI_Measles_Treatment(HSI):
    """ Vitamin A, plus ORS for diarrhoea and oxygen for respiratory symptoms: if all are there, treatment, and recovery a week later """
    TREATMENT_ID = 'Measles_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}, {'Over5OPD': 1}] # By age when scheduled

    def apply(self, uids, info):
        m = self.module
        sm = self.sim.symptommanager
        ok = self.get_consumables(uids, {m.items['vit_A']: 2})
        diarrhoea, resp = sm.has(uids, 'diarrhoea'), sm.has(uids, 'respiratory_symptoms')
        if diarrhoea.any():
            ok[diarrhoea] &= self.get_consumables(uids[diarrhoea], {m.items['severe_diarrhoea']: 1})
        if resp.any():
            ok[resp] &= self.get_consumables(uids[resp], {m.items['severe_pneumonia']: 23040})
        self.add_equipment(uids[ok & resp], {'Oxygen concentrator', 'Oxygen cylinder, with regulator'})
        treated = uids[ok]
        m.me_on_treatment[treated] = True
        m.ti_resolve[treated] = np.fmin(m.ti_resolve[treated], self.module.day + m.pars.sympt_resolution_after_treatment) # TLO schedules a second recovery; the first to come counts
        return
