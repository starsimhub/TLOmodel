"""
Malaria (as TLO's `tlo.methods.malaria`): each month, new asymptomatic, clinical and severe infections at the rates
of each district (by month, bed-net and indoor-spraying coverage, and age, from the ICL model's tables); symptoms a
week after infection; death from severe malaria unless treated; recovery; rapid diagnostic tests (RDTs) in the
community, after symptoms and at first appointments; treatment; and IPTp for pregnant women.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.schisto import first_of_each
from tlo.methods.symptommanager import Symptom

__all__ = ['Malaria']

logger = logging.getLogger('tlo.methods.malaria')
logger.setLevel(logging.INFO)

INF_TYPES = ['none', 'asym', 'clinical', 'severe']
INCIDENCE = {'inf': 'InfInc', 'clin': 'ClinInc', 'sev': 'SevInc'} # The ICL model's monthly chances, by resource file
MALARIA_SYMPTOMS = {'fever', 'headache', 'stomachache', 'diarrhoea', 'vomiting'} # That lead to an RDT at a first appointment
LEVELS = ['0', '1a', '1b', '2'] # Of the first appointments (as HealthSeekingBehaviour's prob_non_emergency_care_seeking_by_level)


class Malaria(Module):
    """
    Malaria: the type of infection ('none', 'asym', 'clinical', 'severe'), its dates, treatment, and IPTp

    TLO's events for individuals are kept in a queue of the module's own, in TLO's order (see `run_queued()`).
    """
    INIT_DEPENDENCIES = {'Contraception', 'Demography', 'HealthSystem', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}
    CAUSES_OF_DEATH = {'Malaria': Cause('Malaria', 'Malaria')}
    CAUSES_OF_DISABILITY = {'Malaria': Cause('Malaria', 'Malaria')}
    SYMPTOMS = [Symptom('severe_anaemia'), Symptom.emergency('severe_malaria')]

    def __init__(self, name='malaria', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'malaria'
        wb = d / 'ResourceFile_malaria'
        read = lambda f: pd.read_csv(wb / f'{f}.csv', encoding='utf-8-sig')
        self.define_pars(**read_pars(wb / 'parameters.csv'), itn_district=read('MAP_ITNrates'), irs_district=read('MAP_IRSrates'),
                         rdt_testing_rates=read('WHO_TestData2023').drop(columns=['param_label'], errors='ignore'),
                         highrisk_districts=read('highrisk_districts'), scaleup_parameters=read('scaleup_parameters'))
        self.update_pars(**kwargs)
        p = self.pars
        p.itn = round(p.itn, 1)
        assert p.itn <= p.temp_max_itn_coverage
        self.incidence_files = {k: pd.read_csv(d / f'ResourceFile_malaria_{f}_expanded.csv', usecols=['admin', 'llin', 'irs', 'month', 'age', f'monthly_prob_{k}'])
                                for k, f in INCIDENCE.items()}
        self.define_states(
            ss.BoolArr('ma_is_infected', label='Infected with malaria parasitaemia'),
            ss.FloatArr('ma_date_infected', label='Day of the latest infection'),
            ss.FloatArr('ma_date_symptoms', label='Day symptoms start, for a clinical infection'),
            ss.FloatArr('ma_date_death', label='Day of death from malaria'),
            ss.CatArr('ma_tx', ['none', 'uncomplicated', 'complicated'], default='none', label='Anti-malarial treatment'),
            ss.FloatArr('ma_date_tx', label='Day treatment started for the latest episode'),
            ss.CatArr('ma_inf_type', INF_TYPES, default='none'),
            ss.FloatArr('ma_age_edited', default=0.0, label='Age as in the incidence tables'),
            ss.IntArr('ma_clinical_counter', default=0, label='Clinical episodes this year'),
            ss.IntArr('ma_dx_counter', default=0, label='Diagnoses this year'),
            ss.IntArr('ma_tx_counter', default=0, label='Treatments this year'),
            ss.IntArr('ma_clinical_preg_counter', default=0, label='Clinical episodes in pregnancy this year'),
            ss.BoolArr('ma_iptp', label='Has IPTp in the current pregnancy'),
        )
        self.rng = ss.random(name='malaria')
        self.rng_infection_day = ss.randint(1, 30, name='malaria_infection_day')
        self.rng_death_delay = ss.randint(p.death_delay_min_days, p.death_delay_max_days, name='malaria_death_delay')
        self.rng_test_day = ss.randint(0, 30, name='malaria_community_rdt_day')
        self.rng_rdt_delay = ss.randint(0, p.rdt_scheduling_max_delay_days - p.rdt_scheduling_retry_days, name='malaria_rdt_delay')
        self.pending = [] # Events TLO schedules for individuals: (day, place in TLO's queue, kind, uids)
        self.rdt = {lvl: HSI_Malaria_rdt(self, lvl) for lvl in ['1a', '1b']}
        self.first_rdt = {lvl: HSI_Malaria_FirstAppointment_rdt(self, lvl) for lvl in LEVELS}
        self.community_rdt = HSI_Malaria_rdt_community(self)
        self.treatment = HSI_Malaria_Treatment(self)
        self.treatment_complicated = HSI_Malaria_Treatment_Complicated(self)
        self.iptp_hsi = HSI_MalariaIPTp(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        districts = self.sim.demography.districts # By district number
        num = {name: i for i, name in enumerate(districts)}
        coverage = {}
        for kind, df in [('itn', p.itn_district), ('irs', p.irs_district)]:
            rate = df['value'].round(1)
            if kind == 'itn':
                rate[rate > p.temp_max_itn_coverage] = p.temp_max_itn_coverage
            else:
                rate = np.where(rate > p.irs_rates_boundary, p.irs_rates_upper, p.irs_rates_lower)
            for year, district, r in zip(df.Year, df.District, rate):
                coverage.setdefault(int(year), np.full((2, len(districts)), np.nan))[0 if kind == 'itn' else 1, num[district]] = r
        self.coverage = coverage # Year -> [itn, irs] by district

        # The incidence tables as arrays: [month, district, bed-net coverage, spraying coverage, age]
        first = self.incidence_files['inf']
        self.llin, self.irs = np.sort(first.llin.unique()), np.sort(first.irs.unique())
        self.ages = np.sort(first.age.unique()) # 0, 0.5, 1, 2, ..., 79
        shape = (12, len(districts), len(self.llin), len(self.irs), len(self.ages))
        self.incidence = {}
        for k, df in self.incidence_files.items():
            arr = np.full(shape, np.nan)
            idx = (df.month.values - 1, df.admin.map(num).values, np.searchsorted(self.llin, df.llin.values), np.searchsorted(self.irs, df.irs.values), np.searchsorted(self.ages, df.age.values))
            arr[idx] = df[f'monthly_prob_{k}'].values
            self.incidence[k] = arr
        del self.incidence_files

        hb = self.sim.custom.get('healthburden')
        if hb is not None:
            p.daly_wt_clinical = hb.get_daly_weight(218)
            p.daly_wt_severe = hb.get_daly_weight(213)
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        self.rdt_item = code('Malaria test kit (RDT)')
        hs.dx_manager.register_dx_test(malaria_rdt=DxTest(property='ma_is_infected', item_codes=self.rdt_item, sensitivity=p.sensitivity_rdt))
        act = code('Lumefantrine 120mg/Artemether 20mg,  30x18_540_CMST')
        self.items = dict(malaria_rdt=self.rdt_item, malaria_uncomplicated_young_children=act, malaria_uncomplicated_older_children=act,
                          malaria_uncomplicated_adult=act, paracetamol_syrup=code('Paracetamol syrup 120mg/5ml_0.0119047619047619_CMST'),
                          paracetamol=code('Paracetamol 500mg_1000_CMST'), malaria_complicated_artesunate=code('Injectable artesunate'),
                          malaria_complicated_optional_items=[self.rdt_item, code('Cannula iv  (winged with injection pot) 18_each_CMST'),
                                                              code('Disposables gloves, powder free, 100 pieces per box'),
                                                              code('Gauze, absorbent 90cm x 40m_each_CMST'), code('Water for injection, 10ml_Each_CMST')],
                          malaria_iptp=code('Fansidar (sulphadoxine / pyrimethamine tab)'))
        self.item_codes_for_consumables_required = self.items # TLO's name, used by other modules
        self.hiv = self.sim.custom.get('hiv')

        self.regular(self.poll, months=int(p.MalariaPollingEventDistrict_frequency_months), start=pd.DateOffset(days=int(p.MalariaPollingEventDistrict_delay_days)))
        self.regular(self.update, days=int(p.MalariaUpdateEvent_frequency_days), start=pd.DateOffset(days=int(p.MalariaUpdateEvent_delay_days)))
        # TLO's DateOffset(days=30.5) is 30 days
        self.regular(self.clearance, days=int(p.MalariaParasiteClearanceEvent_frequency_days), start=pd.DateOffset(months=int(p.MalariaParasiteClearanceEvent_delay_months)))
        if self.other('careofwomenduringpregnancy') is None:
            self.regular(self.iptp, months=int(p.MalariaIPTp_frequency_months), start=pd.DateOffset(days=int(p.MalariaIPTp_delay_days)))
        self.regular(self.logging, months=12, start=pd.DateOffset(years=1))
        self.regular(self.tx_logging, months=12, start=pd.DateOffset(years=1))
        self.regular(self.prev_district, months=1, start=pd.DateOffset(months=1))
        if p.type_of_scaleup != 'none':
            self.regular(self.scaleup, years=1000, start=pd.Timestamp(int(p.scaleup_start_year), 1, 1)) # Once
        return

    def relative_risk(self, uids, kind):
        """ TLO's linear models `rr_of_clinical_malaria` and `rr_of_severe_malaria`: IPTp, and HIV and its treatment if Hiv is in the sim """
        p = self.pars
        rr = np.where(self.ma_iptp[uids], p[f'rr_{kind}_malaria_iptp'], 1.0)
        if self.hiv is not None:
            hiv, age, preg = self.hiv.hv_inf[uids], self.sim.demography.age_years[uids], self.is_pregnant(uids)
            rr *= np.select([hiv & (age <= 5) & ~preg, hiv & (age > 5) & ~preg, hiv & preg],
                            [p[f'rr_{kind}_malaria_hiv_under5'], p[f'rr_{kind}_malaria_hiv_over5'], p[f'rr_{kind}_malaria_hiv_pregnant']], 1.0)
            if kind == 'clinical':
                rr *= np.where(self.hiv.hv_art[uids] == self.hiv.hv_art.code('on_VL_suppressed'), p.rr_clinical_malaria_art, 1.0)
                rr *= np.where(self.hiv.hv_on_cotrimoxazole[uids], p.rr_clinical_malaria_cotrimoxazole, 1.0)
        return rr

    def is_pregnant(self, uids):
        return props_of(self.sim)['is_pregnant'][uids] # From SimplifiedBirths or Contraception

    def on_birth(self, mothers, children):
        self.ma_iptp[mothers] = False # Mother's IPTp ends with the pregnancy

    def report_daly_values(self):
        return self.daly_values(self.sim.people.alive.uids)

    def daly_values(self, uids):
        return np.array([0, 0, self.pars.daly_wt_clinical, self.pars.daly_wt_severe])[self.ma_inf_type[uids]]

    def schedule_event(self, day, kind, uids):
        """ An event for some people on a later day (TLO's `schedule_event()`), with its place in TLO's queue """
        self.pending.append((day, self.sim.next_in_queue(), kind, ss.uids(uids)))

    # --- Events

    def run_queued(self, before=np.inf):
        """ The events for individuals due today that TLO queued before a place in its queue (default: all), in the order queued """
        due = [e for e in self.pending if e[0] <= self.day and e[1] < before]
        if due:
            self.pending = [e for e in self.pending if not (e[0] <= self.day and e[1] < before)]
            for _, _, kind, uids in sorted(due, key=lambda e: e[1]):
                getattr(self, kind)(uids)
        return

    def step(self):
        self.run_queued()
        return

    def poll(self):
        """ TLO's `MalariaPollingEventDistrict`: new infections, then RDTs in the community """
        self.new_infections()
        self.general_population_rdt_scheduler()

    def new_infections(self):
        """ TLO's `malaria_poll2()`: infection, then clinical, then severe malaria, at the rates of each district, month and age """
        p = self.pars
        dem = self.sim.demography
        year = min(self.date.year, int(p.data_end))
        itn, irs = self.coverage[year]
        if self.date.year > p.data_end:
            itn = np.full_like(itn, p.itn)
        li, ii = np.searchsorted(self.llin, np.round(itn, 1)), np.searchsorted(self.irs, np.round(irs, 1))
        alive = self.sim.people.alive.uids
        alive = alive[dem.age_years[alive] < p.max_age_incidence_data] # No incidence data for the oldest
        exact = self.sim.people.age[alive]
        self.ma_age_edited[alive] = np.where(exact >= 1, dem.age_years[alive].astype(float), np.where(exact >= 0.5, 0.5, 0.0))

        def draw(kind, uids):
            dist = dem.district_of_residence[uids]
            prob = self.incidence[kind][self.date.month - 1, dist, li[dist], ii[dist], np.searchsorted(self.ages, self.ma_age_edited[uids])]
            if kind != 'inf':
                prob = prob * self.relative_risk(uids, 'clinical' if kind == 'clin' else 'severe')
            return uids[self.rng.rvs(uids) < prob]

        inf = self.ma_inf_type
        infected = draw('inf', alive[inf[alive] <= inf.code('asym')])
        inf[infected] = 'asym'
        clinical = draw('clin', alive[inf[alive] == inf.code('asym')]) # Including some infected before
        inf[clinical] = 'clinical'
        severe = draw('sev', alive[inf[alive] == inf.code('clinical')]) # Including some clinical since before
        inf[severe] = 'severe'

        new = ss.uids(np.unique(np.concatenate([infected, clinical, severe])))
        self.ma_date_infected[new] = self.day + self.rng_infection_day.rvs(new)
        symptomatic = ss.uids(np.union1d(clinical, severe))
        self.ma_date_symptoms[symptomatic] = self.ma_date_infected[symptomatic] + p.symptom_onset_delay_days
        dies = severe[self.rng.rvs(severe) < p.cfr_severe_malaria * p.mortality_adjust]
        days = self.ma_date_symptoms[dies] + self.rng_death_delay.rvs(dies)
        for d in np.unique(days):
            self.schedule_event(d, 'death', dies[days == d])
        return

    def general_population_rdt_scheduler(self):
        """ RDTs by community health workers for people not on treatment, at the rate reported (adjusted for availability) """
        p = self.pars
        year = min(self.date.year, int(p.max_year_rdt_data))
        rates = p.rdt_testing_rates.set_index('Year')['Rate_rdt_testing'].dropna()
        rate = rates.loc[min(rates.index.max(), year)] / 12 * p.scaling_factor_for_rdt_availability
        alive = self.sim.people.alive.uids
        test = alive[(self.ma_tx[alive] == self.ma_tx.code('none')) & (self.rng.rvs(alive) < rate)]
        day = self.day + self.rng_test_day.rvs(test)
        self.sim.healthsystem.schedule(self.community_rdt, test, topen=day, tclose=day + p.rdt_followup_days, priority=1)
        return

    def update(self):
        """ TLO's `MalariaUpdateEvent` (daily): symptoms and RDTs on the day of onset, cure by treatment, and self-cure """
        p = self.pars
        sm = self.sim.symptommanager
        alive = self.sim.people.alive.uids
        inf = self.ma_inf_type[alive]
        onset = self.ma_date_symptoms[alive] == self.day
        clinical, severe = alive[onset & (inf == 2)], alive[onset & (inf == 3)]
        sm.change_symptom(clinical, ['fever', 'headache', 'vomiting', 'stomachache'], '+', self)
        sm.change_symptom(alive[onset & (inf >= 2) & self.is_pregnant(alive)], 'severe_anaemia', '+', self)
        sm.change_symptom(severe, 'severe_malaria', '+', self)
        new = ss.uids(np.union1d(clinical, severe))
        self.ma_clinical_counter[new] = self.ma_clinical_counter[new] + 1
        # TLO bug (kept to match TLO): only symptomatic infections count as infected (for RDTs and prevalence); fix: also set this for new asymptomatic infections
        self.ma_is_infected[new] = True

        eligible = alive[onset]
        tested = eligible[self.rng.rvs(eligible) < p.prob_malaria_case_tests]
        day = self.day + p.rdt_scheduling_retry_days + self.rng_rdt_delay.rvs(tested) # TLO's random_date(): from 1 to 3 days on
        self.schedule_rdt(self.rdt['1a'], tested, topen=day, priority=1)

        # TLO bug (kept to match TLO): ma_date_tx isn't reset at cure, so anyone treated before is cured of any later episode at once; fix: reset it at cure
        success = self.rng.rvs(alive) < p.prob_of_treatment_success
        date_tx = self.ma_date_tx[alive]
        cured = alive[success & (((inf == 2) & (date_tx < self.day - p.clinical_treatment_duration_days)) |
                                 ((inf == 3) & (date_tx < self.day - p.severe_clinical_treatment_duration_days)))]
        sm.clear_symptoms(cured, self)
        self.ma_tx[cured] = 'none'
        self.ma_is_infected[cured] = False
        self.ma_inf_type[cured] = 'none'

        inf = self.ma_inf_type[alive]
        self_cured = alive[(inf == 2) & (self.ma_date_symptoms[alive] < self.day - p.self_cure_duration_days)] # Parasites remain
        sm.clear_symptoms(self_cured, self)
        self.ma_inf_type[self_cured] = 'asym'
        return

    def clearance(self):
        """ TLO's `MalariaParasiteClearanceEvent`: asymptomatic infections end after a while """
        alive = self.sim.people.alive.uids
        gone = alive[(self.ma_inf_type[alive] == self.ma_inf_type.code('asym')) & (self.ma_date_infected[alive] < self.day - self.pars.dur_asym)]
        self.ma_inf_type[gone] = 'none'
        self.ma_is_infected[gone] = False

    def iptp(self):
        """ TLO's `MalariaIPTp` (without CareOfWomenDuringPregnancy): IPTp for pregnant women without it, uninfected and not on cotrimoxazole """
        alive = self.sim.people.alive.uids
        ok = self.is_pregnant(alive) & ~self.ma_is_infected[alive] & ~self.ma_iptp[alive]
        if self.hiv is not None:
            ok &= ~self.hiv.hv_on_cotrimoxazole[alive]
        self.sim.healthsystem.schedule(self.iptp_hsi, alive[ok], topen=self.day, priority=1)

    def end_iptp(self, uids):
        """ TLO's `MalariaEndIPTpProtection` """
        uids = uids[self.sim.people.alive[uids]]
        self.ma_iptp[uids] = False

    def death(self, uids):
        """ TLO's `MalariaDeathEvent`: death from severe malaria, half as likely if treated (else cured) """
        p = self.pars
        uids = ss.uids(np.unique(uids))
        uids = uids[self.sim.people.alive[uids] & (self.ma_inf_type[uids] != self.ma_inf_type.code('none'))]
        treated = self.ma_tx[uids] == self.ma_tx.code('complicated')
        dies = ~treated | (self.rng.rvs(uids) < p.treatment_adjustment)
        self.sim.demography.do_death(uids[dies], 'Malaria')
        self.ma_date_death[uids[dies]] = self.day
        cured = uids[~dies]
        self.ma_tx[cured] = 'none'
        self.ma_inf_type[cured] = 'none'
        self.ma_is_infected[cured] = False
        self.sim.symptommanager.clear_symptoms(cured, self)

    def scaleup(self):
        """ TLO's `MalariaScaleUpEvent`: the program's parameters at a target or their maximum """
        p = self.pars
        scaled = p.scaleup_parameters.set_index('parameter_name')['value' if p.type_of_scaleup == 'target' else 'prior_max'].to_dict()
        p.prob_malaria_case_tests = scaled['prob_malaria_case_tests']
        p.rdt_testing_rates['Rate_rdt_testing'] = scaled['rdt_testing_rates']
        p.prob_of_treatment_success = scaled['prob_of_treatment_success']
        for cov in self.coverage.values():
            cov[1, p.highrisk_districts.district_num.values] = scaled['irs_district']
            cov[0, :] = scaled['itn_district']
        p.itn = scaled['itn']

    # --- Testing and treatment

    def schedule_rdt(self, hsi, uids, **kwargs):
        """ An RDT HSI, with an appointment by age now """
        self.sim.healthsystem.schedule(hsi, uids, footprint=(self.sim.demography.age_years[uids] >= 5).astype(int), **kwargs)

    def run_rdt(self, hsi, uids):
        """ The RDT's result for each person, or None if it couldn't be done (no test kit) """
        result, tried = hsi.run_dx_test('malaria_rdt', uids, report_dxtest_tried=True)
        return np.where(tried['malaria_rdt_0'], result.astype(bool), None)

    def log_rdt(self, uids, fever, result, level, treatment_id):
        """ TLO's 'rdt_log', one entry per test """
        if logger.isEnabledFor(logging.INFO):
            age = self.sim.demography.age_years[uids]
            for i, uid in enumerate(uids):
                logger.info(key='rdt_log', data={'person_id': int(uid), 'age': int(age[i]), 'fever_present': bool(fever[i]),
                                                 'rdt_result': pd.array([result[i]], dtype='boolean'), 'facility_level': level, 'called_by': treatment_id})

    def check_if_fever_is_caused_by_malaria(self, uids, hsi, fever, treatment_id):
        """ An RDT (logged); returns the diagnosis: 'severe_malaria' for any severe infection, 'clinical_malaria' if positive, else 'negative_malaria_test' """
        result = self.run_rdt(hsi, uids)
        self.log_rdt(uids, fever, result, hsi.FACILITY_LEVEL, treatment_id)
        inf = self.ma_inf_type[uids]
        return np.where(inf == 3, 'severe_malaria', np.where((result == True) & ((inf == 1) | (inf == 2)), 'clinical_malaria', 'negative_malaria_test')) # noqa: E712 (None is not True)

    def treat(self, uids, diagnosis):
        """ Treatment for those diagnosed """
        hs = self.sim.healthsystem
        diagnosed = uids[diagnosis != 'negative_malaria_test']
        np.add.at(self.ma_dx_counter.raw, diagnosed, 1)
        hs.schedule(self.treatment_complicated, uids[diagnosis == 'severe_malaria'], topen=self.day, priority=0, footprint=self.footprint(uids[diagnosis == 'severe_malaria']))
        return uids[diagnosis == 'clinical_malaria']

    def footprint(self, uids):
        return (self.sim.demography.age_years[uids] >= 5).astype(int) # Under5OPD or Over5OPD

    def do_at_generic_first_appt(self, uids, hsi):
        """ An RDT for people with symptoms of malaria not on treatment, at the same facility level """
        sm = self.sim.symptommanager
        has = np.zeros(len(uids), dtype=bool)
        for s in MALARIA_SYMPTOMS:
            has |= sm.has(uids, s)
        uids = uids[has & (self.ma_tx[uids] == self.ma_tx.code('none'))]
        self.sim.healthsystem.schedule(self.first_rdt[hsi.level], uids, topen=self.day, priority=0, info=sm.has(uids, 'fever').astype(int))

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ For severe malaria: an RDT, and treatment for complicated malaria if malaria """
        sm = self.sim.symptommanager
        uids = uids[sm.has(uids, 'severe_malaria') & (self.ma_tx[uids] == self.ma_tx.code('none'))]
        if len(uids):
            diagnosis = self.check_if_fever_is_caused_by_malaria(uids, hsi, sm.has(uids, 'fever'), hsi.TREATMENT_ID)
            np.add.at(self.ma_dx_counter.raw, uids[diagnosis != 'negative_malaria_test'], 1)
            these = uids[diagnosis != 'negative_malaria_test']
            self.sim.healthsystem.schedule(self.treatment_complicated, these, topen=self.day, priority=0, footprint=self.footprint(these))

    # --- Logging

    def logging(self):
        """ TLO's `MalariaLoggingEvent`: yearly incidence, counts and prevalence """
        n = self.sim.people.uid.len_used
        ppl = self.sim.people
        alive = ppl.alive.raw[:n]
        age = self.sim.demography.age_years.raw[:n]
        recent = self.ma_date_symptoms.raw[:n] > self.days_from_now(months=-12) # Of anyone (the dead too)
        child = (age >= 2) & (age <= 10)
        pop, pop2_10 = alive.sum(), (alive & child).sum()
        tmp, tmp2 = recent.sum(), (child & recent).sum()
        clin = self.ma_clinical_counter.raw[:n].sum()
        logger.info(key='incidence', description='Summary of incident malaria cases', data={
            'number_new_cases': tmp, 'population': pop, 'inc_1000py': tmp / pop * 1000 if pop else 0, 'inc_1000py_hiv': 0,
            'new_cases_2_10': tmp2, 'population2_10': pop2_10, 'inc_1000py_2_10': tmp2 / pop2_10 * 1000 if pop2_10 else 0,
            'inc_clin_counter': clin / pop * 1000,
            'clinical_preg_counter': self.ma_clinical_preg_counter.raw[:n].sum()}) # TLO bug (kept to match TLO): this counter is never incremented; fix: count pregnant women's episodes in update()
        inf = self.ma_inf_type.raw[:n]
        counts = np.bincount(inf[alive], minlength=4)
        logger.info(key='status_counts', data=dict(zip(INF_TYPES, counts)), description='Running counts of incident malaria cases')
        infected_child = (alive & (inf != 0) & child).sum()
        logger.info(key='prevalence', description='Prevalence malaria cases',
                    data={'child2_10_prev': infected_child / pop2_10 if pop2_10 else 0, 'clinical_prev': (alive & (inf >= 2)).sum() / pop})
        if self.hiv is not None:
            hiv = self.hiv.hv_inf.raw[:n] & alive
            co = (hiv & (inf != 0)).sum()
            n_mal = (alive & (inf != 0)).sum()
            logger.info(key='coinfection_prevalence', description='Co-infection prevalence', data={
                'coinfection_num': co, 'prev_malaria_in_hiv_population': co / hiv.sum() if hiv.sum() else 0, 'prop_malaria_cases_with_hiv': co / n_mal if n_mal else 0})

    def tx_logging(self):
        """ TLO's `MalariaTxLoggingEvent`: the year's diagnoses and treatments, then the counters are reset """
        n = self.sim.people.uid.len_used
        dx, tx, clin = [self[k].raw[:n].sum() for k in ['ma_dx_counter', 'ma_tx_counter', 'ma_clinical_counter']]
        logger.info(key='tx_coverage', description='Treatment of malaria cases', data={
            'number_diagnosed': dx, 'number_treated': tx, 'number_clinical episodes': clin,
            'proportion_diagnosed': dx / clin if clin else 0, 'treatment_coverage': tx / clin if clin else 0})
        for k in ['ma_clinical_counter', 'ma_tx_counter', 'ma_dx_counter', 'ma_clinical_preg_counter']:
            self[k].raw[:] = 0

    def prev_district(self):
        """ TLO's `MalariaPrevDistrictLoggingEvent`: monthly prevalence of infection by district """
        alive = self.sim.people.alive.uids
        dist = self.sim.demography.district_of_residence[alive]
        n_d = len(self.sim.demography.districts)
        pop = np.bincount(dist, minlength=n_d)
        infected = np.bincount(dist[self.ma_is_infected[alive]], minlength=n_d)
        prev = np.divide(infected, pop, out=np.zeros(n_d), where=pop > 0)
        logger.info(key='prev_district', data=dict(enumerate(prev)), description='District estimates of malaria prevalence')
        logger.info(key='pop_district', data=dict(enumerate(pop)), description='District population sizes')

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_with_malaria_inf_by_type': self.count_by_sex_and_age(np.isin(self.ma_inf_type[alive], self.ma_inf_type.code(['clinical', 'severe'])))}


class HSI_Malaria_FirstAppointment_rdt(HSI):
    """ An RDT after a first appointment for symptoms, at the same facility level; `info` is whether the person had a fever then """
    TREATMENT_ID = 'Malaria_Test'
    FOOTPRINTS = [{}]

    def __init__(self, module, level):
        super().__init__(module)
        self.FACILITY_LEVEL = level

    def apply(self, uids, info):
        m = self.module
        for rnd in first_of_each(uids):
            u, fever = uids[rnd], info[rnd]
            ok = m.ma_tx[u] == m.ma_tx.code('none')
            u = u[ok]
            diagnosis = m.check_if_fever_is_caused_by_malaria(u, self, fever[ok].astype(bool), self.TREATMENT_ID)
            clinical = m.treat(u, diagnosis)
            self.hs.schedule(m.treatment, clinical, topen=m.day, priority=1, footprint=m.footprint(clinical))
        return


class HSI_Malaria_rdt(HSI):
    """ An RDT at level 1a (or 1b, when trying again a day after no test kit was available), then treatment if positive """
    TREATMENT_ID = 'Malaria_Test'
    FOOTPRINTS = [{'Under5OPD': 1}, {'Over5OPD': 1}] # By age when scheduled

    def __init__(self, module, level):
        super().__init__(module)
        self.FACILITY_LEVEL = level

    def apply(self, uids, info):
        m = self.module
        sm = self.sim.symptommanager
        blank = np.zeros(len(uids), dtype=bool)
        for rnd in first_of_each(uids):
            rows = np.flatnonzero(rnd)
            u = uids[rows]
            ok = m.ma_tx[u] == m.ma_tx.code('none')
            blank[rows[~ok]] = True
            rows, u = rows[ok], u[ok]
            result = m.run_rdt(self, u)
            m.log_rdt(u, sm.has(u, 'fever'), result, self.FACILITY_LEVEL, self.TREATMENT_ID)
            positive = u[result == True] # noqa: E712 (None is not True)
            np.add.at(m.ma_dx_counter.raw, positive, 1)
            severe = m.ma_inf_type[positive] == m.ma_inf_type.code('severe')
            self.hs.schedule(m.treatment_complicated, positive[severe], topen=m.day, priority=0, footprint=m.footprint(positive[severe]))
            self.hs.schedule(m.treatment, positive[~severe], topen=m.day, priority=1, footprint=m.footprint(positive[~severe]))
            no_test = result == None # noqa: E711
            m.schedule_rdt(m.rdt['1b'], u[no_test], topen=m.day + m.pars.rdt_scheduling_retry_days, priority=0)
            blank[rows[no_test]] = True
        return blank


class HSI_Malaria_rdt_community(HSI):
    """ An RDT in the community by a DCSA; if positive, a confirmatory RDT at level 1a """
    TREATMENT_ID = 'Malaria_Test'
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{'ConWithDCSA': 1}]

    def apply(self, uids, info):
        m = self.module
        sm = self.sim.symptommanager
        blank = np.zeros(len(uids), dtype=bool)
        for rnd in first_of_each(uids):
            rows = np.flatnonzero(rnd)
            u = uids[rows]
            ok = m.ma_tx[u] == m.ma_tx.code('none')
            blank[rows[~ok]] = True
            u = u[ok]
            result = m.run_rdt(self, u)
            m.log_rdt(u, sm.has(u, 'fever'), result, self.FACILITY_LEVEL, self.TREATMENT_ID)
            positive = u[result == True] # noqa: E712
            m.schedule_rdt(m.rdt['1a'], positive, topen=m.day, tclose=m.day + m.pars.rdt_scheduling_retry_days, priority=1)
        return blank


class HSI_Malaria_Treatment(HSI):
    """ Anti-malarials (with an RDT, logged) for uncomplicated malaria, by age """
    TREATMENT_ID = 'Malaria_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}, {'Over5OPD': 1}] # By age when scheduled

    def apply(self, uids, info):
        m = self.module
        it = m.items
        sm = self.sim.symptommanager
        for rnd in first_of_each(uids):
            u = uids[rnd]
            u = u[m.ma_tx[u] == m.ma_tx.code('none')]
            age = self.sim.demography.age_years[u]
            for rows, drug, n, para, n_para in [(age < 5, 'malaria_uncomplicated_young_children', 6, 'paracetamol_syrup', 120),
                                                ((age >= 5) & (age <= 15), 'malaria_uncomplicated_older_children', 24, 'paracetamol_syrup', 180),
                                                (age > 15, 'malaria_uncomplicated_adult', 24, 'paracetamol', 12_000)]:
                these = u[rows]
                if not len(these):
                    continue
                got = these[self.get_consumables(these, {it[drug]: n}, {it[para]: n_para, it['malaria_rdt']: 1})]
                m.ma_tx[got] = 'uncomplicated'
                m.ma_date_tx[got] = m.day
                m.ma_tx_counter[got] = m.ma_tx_counter[got] + 1
                m.log_rdt(got, sm.has(got, 'fever'), np.full(len(got), True), self.FACILITY_LEVEL, self.TREATMENT_ID)
        return


class HSI_Malaria_Treatment_Complicated(HSI):
    """ Injectable artesunate for complicated malaria, as an in-patient, then anti-malarials """
    TREATMENT_ID = 'Malaria_Treatment_Complicated'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Under5OPD': 1}, {'Over5OPD': 1}] # By age when scheduled
    BEDDAYS_FOOTPRINT = {'general_bed': 5}

    def apply(self, uids, info):
        m = self.module
        sm = self.sim.symptommanager
        for rnd in first_of_each(uids):
            u = uids[rnd]
            u = u[m.ma_tx[u] == m.ma_tx.code('none')]
            got = u[self.get_consumables(u, {m.items['malaria_complicated_artesunate']: 3}, m.items['malaria_complicated_optional_items'])]
            m.ma_tx[got] = 'complicated'
            m.ma_date_tx[got] = m.day
            m.ma_tx_counter[got] = m.ma_tx_counter[got] + 1
            self.add_equipment(got, {'Drip stand', 'Haemoglobinometer', 'Analyser, Combined Chemistry and Electrolytes'})
            m.log_rdt(got, sm.has(got, 'fever'), np.full(len(got), True), self.FACILITY_LEVEL, self.TREATMENT_ID)
            self.hs.schedule(m.treatment, got, topen=m.day, priority=1, footprint=m.footprint(got))
        return


class HSI_MalariaIPTp(HSI):
    """ IPTp for a pregnant woman: protection for some weeks, and any infection cleared """
    TREATMENT_ID = 'Malaria_Prevention_Iptp'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        for rnd in first_of_each(uids):
            u = uids[rnd]
            ok = m.ma_tx[u] == m.ma_tx.code('none')
            if m.hiv is not None:
                ok &= ~m.hiv.hv_on_cotrimoxazole[u]
            u = u[ok]
            got = u[self.get_consumables(u, m.items['malaria_iptp'])]
            m.ma_iptp[got] = True
            m.ma_is_infected[got] = False
            m.ma_inf_type[got] = 'none'
            self.sim.symptommanager.clear_symptoms(got, m)
            m.schedule_event(m.day + 7 * int(m.pars.duration_iptp_protection_weeks), 'end_iptp', got)
        return
