"""
HIV: infection, AIDS and AIDS deaths, testing, antiretroviral treatment (ART), prevention (PrEP, circumcision,
behaviour change, infant prophylaxis) and mother-to-child transmission (as TLO's `tlo.methods.hiv`).

Also the helpers that HIV and TB share: per-person events (`Events`), HSIs whose entries carry their own state and
footprint (`StatefulHSI`), calendar months (`add_months()`), and diagnostic tests with their consumables (`run_test()`).
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import AGE_RANGES, DAYS_IN_YEAR, Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.symptommanager import Symptom

__all__ = ['Hiv', 'DummyHivModule', 'Events', 'StatefulHSI', 'OnePassHSI', 'add_months', 'run_test', 'alive_now', 'ages_ever']

logger = logging.getLogger('tlo.methods.hiv')
logger.setLevel(logging.INFO)

ART = ['not', 'on_VL_suppressed', 'on_not_VL_suppressed']
NOT, SUPP, UNSUPP = range(3)
NON_TB, TB = 0, 1 # The causes of AIDS onset and death events
REFERRED_FROM = ['initialise_simulation', 'ANC_routine', 'Infant_testing', 'HIV_poll', 'hsi_generic_first_appt',
                 'selftest', 'Tb', 'newborn_outcomes', 'labour', 'care_of_women_during_pregnancy']


# --- Helpers shared with TB

def add_months(sim, days, months):
    """ Days (since the start) plus whole calendar months, as TLO's `date + DateOffset(months=m)` (clipped to the month's end) """
    days, months = np.broadcast_arrays(np.asarray(days, dtype=float), np.asarray(months))
    nan = np.isnan(days) | np.isnan(months.astype(float))
    days = np.where(nan, 0.0, days)
    months = np.where(nan, 0, months)
    whole = np.floor(days)
    start = np.datetime64(sim.t.start.to_pandas().date(), 'D')
    dates = start + whole.astype('timedelta64[D]')
    month = dates.astype('datetime64[M]')
    dom = (dates - month.astype('datetime64[D]')).astype(int)
    target = month + np.asarray(months).astype(int).astype('timedelta64[M]')
    length = ((target + np.timedelta64(1, 'M')).astype('datetime64[D]') - target.astype('datetime64[D]')).astype(int)
    new = target.astype('datetime64[D]') + np.minimum(dom, length - 1).astype('timedelta64[D]')
    return np.where(nan, np.nan, (new - start).astype(float) + (days - whole))


def alive_now(sim, uids):
    """ Whether each person is alive and not dying today (TLO's deaths are immediate; Starsim's at the end of the day) """
    ppl = sim.people
    return ppl.alive[uids] & ~(ppl.ti_dead[uids] <= sim.ti)


def ages_ever(sim):
    """ Everyone's age in whole years, the dead at their deaths (as TLO's dataframe keeps them), and whether alive """
    n = sim.people.uid.len_used
    dem = sim.demography
    alive = sim.people.alive.raw[:n]
    days = np.where(alive, dem.day, dem.date_of_death.raw[:n]) - dem.date_of_birth.raw[:n]
    return (days / DAYS_IN_YEAR).astype(np.int64), alive


def passes(uids):
    """ Index arrays splitting a batch into passes with each person at most once, in order (TLO runs HSIs one by one) """
    if len(uids) == len(np.unique(uids)):
        yield np.arange(len(uids))
        return
    order = np.argsort(uids, kind='stable')
    s = np.asarray(uids)[order]
    first = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    rank = np.empty(len(uids), dtype=int)
    rank[order] = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
    for k in range(rank.max() + 1):
        yield np.flatnonzero(rank == k)


def run_test(hsi, tests, name, uids):
    """
    A diagnostic test, with its essential and optional consumables requested (and logged) together, as TLO's DxTest
    does; returns each person's result, and whether the test could be done (TLO's None where it couldn't)
    """
    items, optional = tests[name]
    done = hsi.get_consumables(uids, items, optional) if items is not None else np.ones(len(uids), dtype=bool)
    result = np.zeros(len(uids), dtype=bool)
    if done.any():
        result[done] = hsi.run_dx_test(name, uids[done])
    return result, done


class Events:
    """
    Events scheduled for people on given days (TLO's individual-scope events): any number per person, each with an
    integer of data; an event on a fractional day (TLO's dates can have times) runs on the next whole day
    """
    def __init__(self):
        self.q = {}

    def add(self, kind, uids, days, data=0):
        uids = np.asarray(uids, dtype=np.int64)
        n = len(uids)
        if not n:
            return
        new = (uids, np.broadcast_to(np.asarray(days, dtype=float), n), np.broadcast_to(np.asarray(data, dtype=np.int64), n))
        old = self.q.get(kind)
        self.q[kind] = new if old is None else tuple(np.concatenate([a, b]) for a, b in zip(old, new))

    def pop(self, kind, today):
        """ The people and data of the events of this kind due by today, in the order they were scheduled """
        q = self.q.get(kind)
        if q is None or not len(q[0]):
            return ss.uids(), np.zeros(0, dtype=np.int64)
        due = q[1] <= today
        if not due.any():
            return ss.uids(), np.zeros(0, dtype=np.int64)
        self.q[kind] = tuple(a[~due] for a in q)
        return ss.uids(q[0][due]), q[2][due]

    def due(self, today):
        return any(len(q[0]) and (q[1] <= today).any() for q in self.q.values())


class OnePassHSI(HSI):
    """ An HSI run for each person at most once per pass (TLO runs one at a time, so a second visit sees the first's effects) """
    def apply(self, uids, info):
        blank = np.zeros(len(uids), dtype=bool)
        for idx in passes(uids):
            b = self.run(ss.uids(uids[idx]), info[idx])
            if b is not None:
                blank[idx] = b
        return blank

    def run(self, uids, info):
        raise NotImplementedError

    def schedule(self, uids, topen, tclose=None, **kwargs):
        """ Schedule for these people: `topen` and `tclose` can be fractional days (TLO's dates with times), opening on the next whole day """
        uids = ss.uids(uids)
        if len(uids):
            topen = np.ceil(np.broadcast_to(np.asarray(topen, dtype=float), len(uids))).astype(np.int64)
            tclose = None if tclose is None else np.floor(np.broadcast_to(np.asarray(tclose, dtype=float), len(uids))).astype(np.int64)
            self.hs.schedule(self, uids, topen=topen, tclose=tclose, **kwargs)


class StatefulHSI(OnePassHSI):
    """
    An HSI whose entries each have their own state and footprint, as TLO's HSI objects do (e.g. how many times one
    was tried, where it was referred from), and whose footprint depends on what happens (TLO's `apply()` returning
    one). Each entry is a row of this HSI's table, and is both the entry's `info` and its `footprint`, so `run()`
    reads and sets the row's fields, including `fp`, the index in APPTS of the footprint the health system logs.
    Re-scheduling a row (TLO re-scheduling `self`) keeps its state.
    """
    APPTS = [{}]
    FIELDS = {}

    def __init__(self, module):
        super().__init__(module)
        self.FOOTPRINTS = self # The health system looks up each entry's footprint here (see __getitem__)
        self.n = 0
        self.t = {f: np.zeros(1024, dtype=np.int64) for f in ['fp', *self.FIELDS]}

    def __getitem__(self, key):
        return self.APPTS[self.t['fp'][key]]

    def new(self, n, **values):
        """ New rows, with these values (or the defaults) """
        if self.n + n > len(self.t['fp']):
            size = max(2 * len(self.t['fp']), self.n + n)
            self.t = {f: np.concatenate([a, np.zeros(size - len(a), dtype=np.int64)]) for f, a in self.t.items()}
        keys = np.arange(self.n, self.n + n)
        for f, default in [('fp', 0), *self.FIELDS.items()]:
            self.t[f][keys] = values.get(f, default)
        self.n += n
        return keys

    def schedule(self, uids, topen, tclose=None, keys=None, **kwargs):
        """ Schedule new rows (with the fields given) or, with `keys`, the same rows again """
        uids = ss.uids(uids)
        fields = {k: kwargs.pop(k) for k in list(kwargs) if k in self.t}
        if keys is None:
            keys = self.new(len(uids), **fields)
        super().schedule(uids, topen, tclose, footprint=keys, info=keys, **kwargs)


# --- The module

class Hiv(Module):
    """
    HIV: infection by sex (yearly, with a chance by risk factors), AIDS after a time drawn by age at infection, and
    death from AIDS some months later, unless virally suppressed on ART. Testing (yearly by chance, at births, with
    AIDS symptoms, referred by TB) leads to ART for the HIV-positive, and to behaviour change, circumcision or PrEP for
    the HIV-negative. ART continues by appointments every 1-6 months, each with a chance of stopping.
    """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    ADDITIONAL_DEPENDENCIES = {'NewbornOutcomes', 'Tb'}
    CAUSES_OF_DEATH = {'AIDS_non_TB': Cause('AIDS', 'HIV/AIDS'), 'AIDS_TB': Cause('AIDS', 'HIV/AIDS')}
    CAUSES_OF_DISABILITY = {'HIV': Cause('AIDS', 'HIV/AIDS')}

    def __init__(self, name='hiv', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_HIV'
        read = lambda f: (lambda df: df.drop(columns=df.filter(like='Unnamed').columns))(pd.read_csv(d / f'{f}.csv', encoding='utf-8-sig'))
        self.define_pars(**read_pars(d / 'parameters.csv'), hiv_testing_rates=read('MoH_numbers_tests'), prob_start_art_or_vs=read('spectrum_treatment_cascade'))
        self.update_pars(**kwargs)
        p = self.pars
        self.hiv_prev = read('hiv_prevalence')
        self.time_inf = read('time_since_infection_at_baselin')
        self.art_coverage = read('art_coverage')
        self.treatment_cascade = read('spectrum_treatment_cascade')
        self.dispensation_period_months = read('arv_dispensation_schedule')
        self.scaleup_parameters = read('scaleup_parameters')
        if 'prob_start_art_or_vs' in kwargs: # A table given is used as it is
            self.parameters_changed()
        else:
            self.adjust_viral_load_suppression_rates()
        self.SYMPTOMS = [Symptom('aids_symptoms', odds_ratio_health_seeking_in_adults=p.odds_ratio_health_seeking_aids_symptoms_adults,
                                 odds_ratio_health_seeking_in_children=p.odds_ratio_health_seeking_aids_symptoms_children)]
        self.define_states(
            ss.BoolArr('hv_inf', label='Infected with HIV'),
            ss.CatArr('hv_art', ART, default='not', label='On ART, and virally suppressed or not'),
            ss.BoolArr('hv_on_cotrimoxazole'),
            ss.BoolArr('hv_is_on_prep_oral'),
            ss.BoolArr('hv_is_on_prep_inj'),
            ss.BoolArr('hv_behaviour_change'),
            ss.BoolArr('hv_diagnosed', label='Knows they are HIV-positive'),
            ss.IntArr('hv_number_tests', default=0),
            ss.FloatArr('hv_arv_dispensing_interval', label='Months of ARVs in the current prescription'),
            ss.FloatArr('hv_last_test_date'),
            ss.FloatArr('hv_date_inf'),
            ss.FloatArr('hv_date_treated'),
            ss.FloatArr('hv_date_last_ART'),
            ss.BoolArr('hv_VMMC_in_last_year'),
            ss.IntArr('hv_days_on_oral_prep_AGYW', default=0),
            ss.IntArr('hv_days_on_oral_prep_FSW', default=0),
            ss.IntArr('hv_days_on_inj_prep_AGYW', default=0),
            ss.IntArr('hv_days_on_inj_prep_FSW', default=0),
        )
        self.rng = ss.random(name='hiv')
        self.rng_years_inf = ss.choice(a=self.time_inf.year.values, p=self.time_inf.scaled_prob.values, name='hiv_years_infected')
        self.events = Events()
        self.pending_births = [] # (mothers, children) born since the last step: see breastfeeding()
        self.stored_test_numbers = []
        self.stored_tdf_numbers = 0
        self.stored_selftest_numbers = 0
        self.hiv_outputs = {}
        self.test_hsi = HSI_Hiv_TestAndRefer(self)
        self.selftest_hsi = HSI_Hiv_SelfTest(self)
        self.circ_hsi = HSI_Hiv_Circ(self)
        self.infant_prep_hsi = HSI_Hiv_StartInfantProphylaxis(self)
        self.prep_hsi = HSI_Hiv_StartOrContinueOnPrep(self)
        self.art_hsi = HSI_Hiv_StartOrContinueTreatment(self)
        self.eol_hsi = HSI_Hiv_EndOfLifeCare(self)
        return

    @property
    def hiv_testing_rates(self):
        return self.pars.hiv_testing_rates

    @property
    def prob_start_art_or_vs(self):
        return self.pars.prob_start_art_or_vs

    def adjust_viral_load_suppression_rates(self):
        """ The chance of viral suppression on ART, raised for the effect of viral-load testing (TLO's method of the same name) """
        p = self.pars
        f_benefit = min(1.0, 12.0 / p.interval_for_viral_load_measurement_months) * p.prob_receive_viral_load_test_result
        base = self.prob_start_art_or_vs.overall_adjusted_viral_suppression_on_art
        self.prob_start_art_or_vs['adjusted_viral_suppression_on_art'] = (base + f_benefit * (1 - base) * p.prob_of_viral_suppression_following_VL_test).clip(0, 1)
        self.parameters_changed()

    def parameters_changed(self):
        c = self.prob_start_art_or_vs
        self.cascade = {(y, a): (vs, art) for y, a, vs, art in zip(c.year, c.age, c.adjusted_viral_suppression_on_art, c.prob_art_if_dx_updated)} # (year, age group) -> (viral suppression, ART start)

    # --- Initialisation

    def init_post(self):
        super().init_post()
        p = self.pars
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = dict(hiv_infection_but_not_aids=hb.get_daly_weight(17), hiv_infection_on_ART=hb.get_daly_weight(20), aids=hb.get_daly_weight(19))
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        self.items = {
            'hiv_rapid_test': code('Test, HIV EIA Elisa'), 'blood_tube': code('Blood collecting tube, 5 ml'),
            'gloves': code('Disposables gloves, powder free, 100 pieces per box'), 'vl_measurement': hs.get_item_codes_from_package_name('Viral Load'),
            'circ': hs.get_item_codes_from_package_name('Male circumcision '), 'prep': code('Tenofovir (TDF)/Emtricitabine (FTC), tablet, 300/200 mg'),
            'infant_prep': code('Nevirapine, oral solution, 10 mg/ml'),
            'art': [code('First line ART regimen: young child'), code('First line ART regimen: older child'), code('First-line ART regimen: adult')],
            'cotrim': [code('Sulfamethoxazole + trimethropin, oral suspension, 240 mg, 100 ml')] * 2 + [code('Cotrimoxizole, 960mg pppy')],
        }
        optional = [self.items['blood_tube'], self.items['gloves']]
        self.tests = {'hiv_rapid_test': (self.items['hiv_rapid_test'], optional), 'hiv_early_infant_test': (self.items['hiv_rapid_test'], optional)}
        hs.dx_manager.register_dx_test(hiv_rapid_test=DxTest('hv_inf'), # Consumables requested by run_test(), with the optional ones, as TLO
                                       hiv_early_infant_test=DxTest('hv_inf', sensitivity=p.hiv_early_infant_test_sensitivity, specificity=p.hiv_early_infant_test_specificity))
        uids = self.sim.people.alive.uids
        self.init_prevalence(uids)
        self.init_art(uids)
        self.init_tested(uids)
        self.regular(self.poll, months=int(p.hiv_regular_polling_event_frequency_months), start=pd.DateOffset(days=int(p.regular_polling_event_initialisation_delay_days)))
        self.regular(self.log, years=1, start=pd.DateOffset(years=1))
        if p.type_of_scaleup != 'none':
            self.regular(self.update_parameters_for_program_change, years=1000, start=pd.Timestamp(int(p.scaleup_start_year), 1, 1)) # Once
        self.init_aids(uids)
        return

    def group_mean(self, uids, x):
        """ The mean of x within each person's single year of age and sex """
        d = self.sim.demography
        key = d.age_years[uids] * 2 + d.sex[uids]
        sums, counts = np.bincount(key, weights=x), np.bincount(key)
        return sums[key] / counts[key]

    def by_age_sex(self, table, uids, age_col, value_col):
        """ A value from a table by single year of age and sex, NaN for ages not in it (TLO's left merge) """
        d = self.sim.demography
        lookup = {(a, s): v for a, s, v in zip(table[age_col], table.sex, table[value_col])}
        ages, sexes = d.age_years[uids], d.sex.labels(uids)
        return np.array([lookup.get((a, s), np.nan) for a, s in zip(ages, sexes)])

    def init_prevalence(self, uids):
        """ TLO's `initialise_baseline_prevalence()`: infection by age and sex, scaled by risk factors, and the time since infection """
        p = self.pars
        ls = self.sim.lifestyle
        prev = self.hiv_prev[self.hiv_prev.year == p.baseline_year]
        prob = self.by_age_sex(prev, uids, 'age_from', 'prop_hiv_mw2021_v14')
        rel = np.where(ls.li_is_sexworker[uids], p.rr_fsw, 1.0) * np.where(ls.li_is_circ[uids], p.rr_circumcision, 1.0) * self.rr_place_wealth_education(uids)
        overall = rel / self.group_mean(uids, rel) * prob * p.unaids_prevalence_adjustment_factor
        infected = self.rng.rvs(uids, repeats=True) < overall
        years_ago = self.rng_years_inf.rvs(uids)
        self.hv_inf[uids[infected]] = True
        date_inf = np.maximum(-years_ago * DAYS_IN_YEAR, self.sim.demography.date_of_birth[uids])
        self.hv_date_inf[uids[infected]] = date_inf[infected]

    def rr_place_wealth_education(self, uids):
        """ The relative risks of infection of rural life, wealth and education """
        p = self.pars
        ls = self.sim.lifestyle
        rr = np.where(ls.li_urban[uids], 1.0, p.rr_rural)
        rr *= np.array([1.0, p.rr_windex_poorer, p.rr_windex_middle, p.rr_windex_richer, p.rr_windex_richest, 1.0])[ls.li_wealth.index(uids)]
        rr *= np.array([1.0, p.rr_edlevel_primary, p.rr_edlevel_secondary, 1.0])[ls.li_ed_lev.index(uids)]
        return rr

    def init_art(self, uids):
        """ TLO's `initialise_baseline_art()`: ART by age and sex (more likely after 10 years infected), viral suppression, and the next decision to continue """
        p = self.pars
        d = self.sim.demography
        cov = self.art_coverage[self.art_coverage.year == p.baseline_year - 1]
        prob = self.by_age_sex(cov, uids, 'single_age', 'prop_coverage_reduced')
        long_ago = self.hv_date_inf[uids] < self.days_from_now(years=-int(p.years_since_infection_threshold_for_higher_art_probability))
        rr = np.where(long_ago, p.rel_probability_art_baseline_aids, 1.0)
        overall = rr / self.group_mean(uids, rr) * prob
        art = uids[(self.rng.rvs(uids, repeats=True) < overall) & self.hv_inf[uids]]
        adult = d.age_years[art] >= p.age_threshold_child_adult_distinction
        female = d.sex[art] == d.sex.code('F')
        prob_adult = self.prob_viral_suppression(self.date.year, p.age_default_adult)
        prob_child = self.prob_viral_suppression(self.date.year, p.age_default_children)
        for group, prob_vs in [(adult & female, prob_adult), (adult & ~female, prob_adult), (~adult, prob_child)]:
            these = art[group]
            self.hv_art[these] = np.where(self.rng.rvs(these, repeats=True) < prob_vs, SUPP, UNSUPP)
        self.hv_last_test_date[art] = self.days_from_now(years=-int(p.years_offset_for_dummy_test_date_at_baseline))
        self.hv_diagnosed[art] = True
        months = p.initial_dispensation_period_months
        lo = int(p.dispensation_min_days)
        days = lo + (self.rng.rvs(art, repeats=True) * (int(months * 30.5) - lo)).astype(int) # TLO's randint(1, 91.5): 1 to 90
        self.hv_date_treated[art] = -(months * 30.5 - days)
        self.hv_date_last_ART[art] = -(months * 30.5 - days)
        self.hv_arv_dispensing_interval[art] = months
        self.events.add('continue_art', art, days)

    def init_tested(self, uids):
        """ TLO's `initialise_baseline_tested()`: enough of the undiagnosed diagnosed to match the share who know their status """
        p = self.pars
        cascade = self.treatment_cascade
        rows = cascade[cascade.year == p.baseline_year]
        adult = self.sim.demography.age_years[uids] >= p.age_threshold_child_adult_distinction
        tested = []
        for group, who in [('adults', adult), ('children', ~adult)]:
            know = rows.loc[rows.age == group, 'know_status'].values[0] / 100
            infected = who & self.hv_inf[uids]
            n_inf = infected.sum()
            share = (who & self.hv_diagnosed[uids]).sum() / n_inf if n_inf else 0
            if know - share > 0:
                undiagnosed = uids[infected & ~self.hv_diagnosed[uids]]
                tested.append(undiagnosed[np.argsort(self.rng.rvs(undiagnosed, repeats=True))[:int((know - share) * n_inf)]])
        tested = ss.uids(np.concatenate(tested)) if tested else ss.uids()
        self.hv_diagnosed[tested] = True
        self.hv_last_test_date[tested] = self.days_from_now(years=-int(p.years_offset_for_dummy_test_date_at_baseline))

    def init_aids(self, uids):
        """ TLO's `initialise_simulation()`: AIDS now for those infected over 10 years and not suppressed, else AIDS onset in the future """
        p = self.pars
        inf = uids[self.hv_inf[uids]]
        art = self.hv_art[inf]
        since = -self.hv_date_inf[inf] # Days since infection
        has_aids = (np.floor(since) > p.hiv_infection_to_aids_untreated_threshold_years * 365) & (art != SUPP)
        before = ~has_aids & (art != SUPP)
        self.sim.symptommanager.change_symptom(inf[has_aids], 'aids_symptoms', '+', self)

        b = inf[before]
        days_to_aids = self.days_to_aids(b)
        redo = since[before] >= days_to_aids
        while redo.any(): # Until AIDS is in the future
            days_to_aids[redo] = self.days_to_aids(b[redo])
            redo = since[before] >= days_to_aids
        self.events.add('aids_onset', b, days_to_aids - since[before], NON_TB)

        a = inf[has_aids]
        self.test_hsi.schedule(a, topen=self.randint(0, p.hiv_testing_initial_window_for_individuals_with_aids_at_init_days, a),
                               tclose=self.days_from_now(days=int(p.hiv_testing_close_window_for_individuals_with_aids_at_init_days)), priority=1, ref=0)
        death = add_months(self.sim, 0, self.randint(p.min_months_between_aids_and_death, p.mean_months_between_aids_and_death, a))
        self.events.add('aids_death', a, death, NON_TB) # TLO draws a cause (TB or not) that doesn't matter: the death event decides
        later = death > self.day # TLO's deaths today come before its health system runs, so their stays never start
        self.end_of_life_care(a[later], death[later], tclose=False)

    # --- Linear models and other helpers

    def randint(self, low, high, uids):
        """ Integers from low to high - 1 (numpy's randint) """
        return int(low) + np.floor(self.rng.rvs(uids, repeats=True) * (int(high) - int(low))).astype(int)

    def exponential(self, mean, uids):
        return -mean * np.log(1 - self.rng.rvs(uids, repeats=True))

    def weibull(self, shape, uids):
        return (-np.log(1 - self.rng.rvs(uids, repeats=True))) ** (1 / np.asarray(shape, dtype=float))

    def rr_of_infection(self, uids):
        """ TLO's `rr_of_infection` linear model """
        p = self.pars
        d = self.sim.demography
        ls = self.sim.lifestyle
        age = d.age_years[uids]
        female = d.sex[uids] == d.sex.code('F')
        rr = np.where((age >= 15) & (age < 49), 1.0, 0.0)
        rr *= np.where(female, p.rr_sex_f, 1.0)
        rr *= np.where(ls.li_is_circ[uids], p.rr_circumcision, 1.0)
        rr *= np.where(self.hv_is_on_prep_oral[uids], 1 - p.proportion_reduction_in_risk_of_hiv_aq_if_on_oral_prep, 1.0)
        rr *= np.where(self.hv_is_on_prep_inj[uids], 1 - p.proportion_reduction_in_risk_of_hiv_aq_if_on_inj_prep, 1.0)
        rr *= self.rr_place_wealth_education(uids)
        rr *= np.where(self.hv_behaviour_change[uids], p.rr_behaviour_change, 1.0)
        # TLO bug (kept to match TLO): rr_schisto is for women with ss_sh_infection_status == "High-infection", which isn't one of its categories, so it never applies; fix: rr *= np.where((schisto.ss_sh_infection_status[uids] == 'Heavy-infection') & female, p.rr_schisto, 1.0)
        return rr

    def days_to_aids(self, uids):
        """ Days from infection to AIDS by age at infection: a Weibull time to death less the mean time from AIDS to death, in whole months of 30.5 days """
        p = self.pars
        age = self.sim.demography.age_years[uids]
        groups = [(0, 0), (1, 4), (5, 19), (20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 999)]
        keys = ['1519', '1519', '1519', '2024', '2529', '3034', '3539', '4044', '4549', '4549']
        scale, shape = np.zeros(len(uids)), np.zeros(len(uids))
        for (lo, hi), key in zip(groups, keys):
            rows = (age >= lo) & (age <= hi)
            scale[rows] = p[f'infection_to_death_weibull_scale_{key}']
            shape[rows] = p[f'infection_to_death_weibull_shape_{key}']
        scale[age == 0], shape[age == 0] = p.mean_survival_for_infants_infected_prior_to_birth, 1
        infant = (age >= 1) & (age <= 4)
        scale[infant], shape[infant] = p.infection_to_death_infant_infection_after_birth_weibull_scale, p.infection_to_death_infant_infection_after_birth_weibull_shape
        offset = np.where(age < 5, p.mean_months_between_aids_and_death_infant, p.mean_months_between_aids_and_death)
        months = np.round(self.weibull(shape, uids) * scale * 12 - offset).clip(0).astype(int)
        return months * 30.5

    def months_aids_to_death(self, uids):
        """ TLO's `get_time_from_aids_to_death()`: whole months, exponential, plus one """
        return np.round(self.exponential(self.pars.mean_months_between_aids_and_death, uids)).astype(int) + 1

    def months_to_aids_after_art(self, uids):
        return np.floor(self.exponential(self.pars.art_default_to_aids_mean_years, uids) * 12.0).astype(int)

    def prob_art_start_after_test(self, year):
        p = self.pars
        return self.cascade[(min(year, p.end_year_treatment_data), 'adults')][1]

    def young_adult_share_on_art(self):
        """ The share aged 15-29 of the adults on ART (TLO counts the dead too, as they keep their ART status) """
        p = self.pars
        age, _ = ages_ever(self.sim)
        on = (age >= p.age_threshold_child_adult_distinction) & (self.hv_art.raw[:len(age)] != NOT)
        if on.sum():
            return ((age[on] >= p.age_threshold_child_adult_distinction) & (age[on] <= 29)).mean()
        return p.proportion_young_adult_on_art

    def prob_viral_suppression(self, year, age, w=None):
        """ TLO's `prob_viral_suppression()`: by year and age, lower for young adults with the average of adults kept (for an array of ages) """
        p = self.pars
        year = min(year, p.end_year_treatment_data)
        rate = lambda group: self.cascade[(year, group)][0]
        age = np.asarray(age)
        adult, child = rate('adults'), rate('children')
        w = self.young_adult_share_on_art() if w is None else w
        gap = max(0.0, min(p.young_adult_vls_factor, adult, ((1.0 - w) * (1.0 - adult)) / w))
        out = np.clip(np.where(age < 15, child, np.where(age <= 29, adult - gap, adult + w / (1.0 - w) * gap)), 0, 1)
        return out if out.ndim else float(out)

    def breastfed(self):
        """ Whether each person (alive or dead) is being breastfed, and so the mothers of those who are """
        bf = props_of(self.sim).get('nb_breastfeeding_status')
        n = self.sim.people.uid.len_used
        if bf is None:
            return np.zeros(n, dtype=bool)
        return bf.raw[:n] != bf.code('none')

    def breastfeeding_mothers(self):
        """ The mothers of children being breastfed (alive or dead, as TLO) """
        bf = self.breastfed()
        return self.sim.demography.mother_id.raw[:len(bf)][bf]

    def stops_treatment(self, uids):
        """ Off ART and cotrimoxazole; for those who were suppressed, a new AIDS onset (TLO's `stops_treatment()`) """
        uids = ss.uids(uids)
        sup = uids[self.hv_art[uids] == SUPP]
        self.events.add('aids_onset', sup, add_months(self.sim, self.day, self.months_to_aids_after_art(sup)), NON_TB)
        self.hv_art[uids] = NOT
        self.hv_on_cotrimoxazole[uids] = False

    def do_new_infection(self, uids):
        """ Infected today, with AIDS onset scheduled """
        uids = ss.uids(uids)
        self.hv_inf[uids] = True
        self.hv_date_inf[uids] = self.day
        self.events.add('aids_onset', uids, self.day + self.days_to_aids(uids), NON_TB)

    def do_when_hiv_diagnosed(self, uids):
        """ Newly diagnosed: children (15 or under) start ART, adults with a chance by year """
        p = self.pars
        uids = ss.uids(uids)
        child = self.sim.demography.age_years[uids] <= p.age_threshold_child_adult_distinction
        starts = child | (self.rng.rvs(uids, repeats=True) < self.prob_art_start_after_test(self.date.year))
        self.art_hsi.schedule(uids[starts], topen=self.day, priority=0, level='1a')

    def end_of_life_care(self, uids, death, tclose=True):
        """ A hospital stay of 14-19 days before an AIDS death (TLO's `HSI_Hiv_EndOfLifeCare`) """
        p = self.pars
        beddays = self.randint(p.length_of_inpatient_stay_if_terminal[0], p.length_of_inpatient_stay_if_terminal[1], uids)
        topen = np.maximum(death - beddays, self.day)
        self.eol_hsi.schedule(uids, topen=topen, tclose=death if tclose else None, priority=0, info=beddays)

    def mtct_during_breastfeeding(self, mothers, children):
        """ Infection of breastfed children: a time drawn with the mother's monthly chance, ignored if breastfeeding has stopped by then """
        p = self.pars
        prob = np.where(self.hv_art[mothers] == SUPP, p.monthly_prob_mtct_bf_treated, p.monthly_prob_mtct_bf_untreated)
        risk = prob > 0
        months = (self.exponential(1 / prob[risk], children[risk])).astype(int)
        self.events.add('bf_infection', children[risk], add_months(self.sim, self.day, months))

    def type_of_prep(self, uids):
        """ Oral PrEP, or injectable with a chance if allowed (from 2025) """
        p = self.pars
        if p.injectable_prep_allowed and self.date.year >= 2025:
            return (self.rng.rvs(uids, repeats=True) < p.prob_injectable_prep_vs_oral).astype(int) # 1: injectable
        return np.zeros(len(uids), dtype=int)

    def update_parameters_for_program_change(self):
        """ TLO's `HivScaleUpEvent`: the parameters of a 'target' or 'max' scale-up """
        p = self.pars
        sp = self.scaleup_parameters.set_index('parameter_name')['value' if p.type_of_scaleup == 'target' else 'prior_max'].astype(float).to_dict()
        p.beta = p.beta * sp['reduction_in_hiv_beta']
        for k in ['prob_prep_for_fsw_after_hiv_test', 'prob_prep_for_agyw', 'probability_of_being_retained_on_prep_every_3_months',
                  'probability_of_being_retained_on_art_every_3_months', 'prob_circ_after_hiv_test', 'prob_hiv_test_at_anc_or_delivery',
                  'prob_hiv_test_for_newborn_infant']:
            p[k] = sp[k]
        self.hiv_testing_rates['annual_testing_rate_adults'] = sp['annual_testing_rate_adults']
        self.prob_start_art_or_vs['virally_suppressed_on_art'] = sp['virally_suppressed_on_art']
        self.adjust_viral_load_suppression_rates()

    # --- Each day

    def step(self):
        self.breastfeeding()
        self.do_events()
        return

    def do_events(self):
        """ The individual events due today, in turn until none are left (an event may schedule another for today) """
        today = self.day
        while self.events.due(today):
            for kind in ['infection', 'bf_infection', 'aids_onset', 'aids_death', 'aids_tb_death', 'continue_prep', 'continue_art', 'adherence']:
                uids, data = self.events.pop(kind, today)
                if len(uids):
                    keep = alive_now(self.sim, uids)
                    getattr(self, f'on_{kind}')(uids[keep], data[keep])

    def on_infection(self, uids, data):
        """ TLO's `HivInfectionEvent`: infection, and the chance of passing it to a breastfed child """
        self.do_new_infection(uids)
        bf = self.breastfed()
        mother = self.sim.demography.mother_id.raw[:len(bf)]
        children = np.flatnonzero(bf & np.isin(mother, uids))
        if len(children):
            self.mtct_during_breastfeeding(ss.uids(mother[children]), ss.uids(children))

    def on_bf_infection(self, uids, data):
        """ TLO's `HivInfectionDuringBreastFeedingEvent`: if still breastfed and not on prophylaxis """
        bf = self.breastfed()
        self.do_new_infection(uids[bf[uids] & ~self.hv_is_on_prep_oral[uids]])

    def on_aids_onset(self, uids, cause):
        """ TLO's `HivAidsOnsetEvent`: AIDS (unless suppressed, or not yet), then death some months later """
        p = self.pars
        ok = self.hv_inf[uids] & ((self.hv_art[uids] != SUPP) | (cause == TB))
        uids, cause = uids[ok], cause[ok]
        delay = (cause == NON_TB) & (self.rng.rvs(uids, repeats=True) < p.prop_delayed_aids_onset) # Delayed, to make room for AIDS-TB
        d = uids[delay]
        self.events.add('aids_onset', d, add_months(self.sim, self.day, self.months_to_aids_after_art(d)), NON_TB)
        uids, cause = uids[~delay], cause[~delay]
        self.sim.symptommanager.change_symptom(uids, 'aids_symptoms', '+', self)
        death = add_months(self.sim, self.day, self.months_aids_to_death(uids))
        self.events.add('aids_death', uids[cause == NON_TB], death[cause == NON_TB], NON_TB)
        self.events.add('aids_tb_death', uids[cause == TB], death[cause == TB], TB)
        self.end_of_life_care(uids, death)

    def tb_active(self, uids):
        tb_inf = props_of(self.sim).get('tb_inf')
        return np.zeros(len(uids), dtype=bool) if tb_inf is None else tb_inf[uids] == tb_inf.code('active')

    def on_aids_death(self, uids, data):
        """ TLO's `HivAidsDeathEvent`: death from AIDS unless suppressed; with active TB, the AIDS-TB death event instead """
        active = self.tb_active(uids)
        self.sim.demography.do_death(uids[~active & (self.hv_art[uids] != SUPP)], 'AIDS_non_TB')
        self.on_aids_tb_death(uids[active], data[active])

    def on_aids_tb_death(self, uids, data):
        """ TLO's `HivAidsTbDeathEvent`: death from AIDS-TB, less likely on TB treatment; survivors on treatment get a new AIDS death """
        p = self.pars
        tb = self.other('tb')
        treated = tb.tb_on_treatment[uids] if tb is not None else np.zeros(len(uids), dtype=bool)
        risk = np.where(treated, p.aids_tb_death_rate_with_tb_treatment, p.aids_tb_death_rate_no_tb_treatment)
        cmd = self.other('cardiometabolicdisorders')
        if cmd is not None:
            risk = np.where(treated & cmd.nc_diabetes[uids], risk * tb.pars.rr_death_diabetes, risk)
        dies = self.rng.rvs(uids, repeats=True) < risk
        self.sim.demography.do_death(uids[dies], 'AIDS_TB')
        again = uids[treated & ~dies]
        death = add_months(self.sim, self.day, self.months_aids_to_death(again))
        self.events.add('aids_death', again, death, NON_TB)
        self.end_of_life_care(again, death)

    def on_continue_prep(self, uids, kind):
        """ TLO's `Hiv_DecisionToContinueOnPrEP`: a refill if still eligible and retained, else off PrEP """
        p = self.pars
        ok = ~self.hv_diagnosed[uids]
        uids, kind = uids[ok], kind[ok]
        eligible = (self.sim.demography.age_years[uids] < p.age_max_prep) | self.sim.lifestyle.li_is_sexworker[uids]
        uids, kind = uids[eligible], kind[eligible] # TLO: those no longer eligible stay on PrEP (with no more refills)
        retained = self.rng.rvs(uids, repeats=True) < p.probability_of_being_retained_on_prep_every_3_months
        self.prep_hsi.schedule(uids[retained], topen=self.day, tclose=self.day + int(p.hiv_prep_refill_appointment_window_days), priority=0, type=kind[retained])
        for k, col in enumerate([self.hv_is_on_prep_oral, self.hv_is_on_prep_inj]):
            col[uids[~retained & (kind == k)]] = False

    def on_continue_art(self, uids, data):
        """ TLO's `Hiv_DecisionToContinueTreatment`: the next appointment if retained, else off ART, mostly back in 3 months """
        p = self.pars
        prob = p.probability_of_being_retained_on_art_every_3_months ** (self.hv_arv_dispensing_interval[uids] / 3)
        retained = self.rng.rvs(uids, repeats=True) < prob
        self.art_hsi.schedule(uids[retained], topen=self.day, tclose=self.day + int(p.art_continuation_appointment_window_days), priority=0, level='1a')
        stop = uids[~retained]
        self.stops_treatment(stop)
        back = stop[self.rng.rvs(stop, repeats=True) < p.proportion_on_treatment_not_lost_to_follow_up]
        self.art_hsi.schedule(back, topen=add_months(self.sim, self.day, 3), priority=0, level='1a')

    def on_adherence(self, uids, data):
        """ TLO's `Hiv_AdherenceCounselling`: suppressed with a chance """
        # TLO bug (kept to match TLO): sets an ART status even for those who have since stopped ART; fix: only for those on ART
        self.hv_art[uids] = np.where(self.rng.rvs(uids, repeats=True) < self.pars.prob_of_viral_suppression_following_VL_test, SUPP, UNSUPP)

    def breastfeeding(self):
        """
        TLO's `on_birth()` check of transmission during breastfeeding, for yesterday's births: TLO does it at birth,
        after SimplifiedBirths has set the child's breastfeeding, which births do after this module's
        `on_birth()`
        """
        bf = self.breastfed()
        for mothers, children in self.pending_births:
            ok = alive_now(self.sim, children)
            mothers, children = mothers[ok], children[ok]
            these = bf[children] & self.hv_inf[mothers]
            self.mtct_during_breastfeeding(mothers[these], children[these])
        self.pending_births = []

    def poll(self):
        """ TLO's `HivRegularPollingEvent`: new infections, testing, self-testing, PrEP, and circumcision of boys """
        p = self.pars
        d = self.sim.demography
        ls = self.sim.lifestyle
        alive = self.sim.people.alive.uids
        age = d.age_years[alive]
        female = d.sex[alive] == d.sex.code('F')
        year = self.date.year
        beta = p.beta * p.hiv_regular_polling_event_frequency_months / 12
        window = int(365 * p.hiv_regular_polling_event_frequency_months / 12)
        adult = (age >= p.age_threshold_child_adult_distinction) & (age <= p.age_max_adult)
        inf = self.hv_inf[alive]
        on_prep = self.hv_is_on_prep_oral[alive] | self.hv_is_on_prep_inj[alive]

        for to_f in [True, False]: # Male to female, then female to male
            n_infectious = (adult & inf & (self.hv_art[alive] != SUPP) & (female != to_f)).sum()
            if not n_infectious:
                continue
            susc = alive[~inf & adult & (female == to_f)]
            force = beta * n_infectious / (n_infectious + len(susc))
            new = [susc[self.rng.rvs(susc, repeats=True) < self.rr_of_infection(susc) * force]]
            if to_f: # Female sex workers: a second chance
                fsw = alive[~inf & ls.li_is_sexworker[alive] & ~on_prep & adult]
                new.append(fsw[self.rng.rvs(fsw, repeats=True) < p.rr_fsw * force])
            new = np.concatenate(new)
            self.events.add('infection', new, self.day + self.randint(0, window, new))

        # Testing at the year's rate (the data's last year after it), more likely for the HIV-positive, never for those on ART
        rates = self.hiv_testing_rates
        rate = rates.loc[rates.year == min(year, p.end_year_testing_data), 'annual_testing_rate_adults'].values[0] * p.hiv_testing_rate_adjustment
        adults = alive[age >= p.age_threshold_child_adult_distinction]
        test = adults[self.rng.rvs(adults, repeats=True) < self.scaled_test_prob(adults, rate)]
        topen = self.day + self.randint(0, window, test)
        self.test_hsi.schedule(test, topen=topen, tclose=add_months(self.sim, topen, int(p.hiv_regular_polling_event_frequency_months)), priority=1, ref=REFERRED_FROM.index('HIV_poll'))

        if p.selftest_available and year >= p.selftest_start_year:
            adults = alive[age >= 15]
            test = adults[self.rng.rvs(adults, repeats=True) < self.scaled_test_prob(adults, p.annual_rate_selftest)]
            topen = self.day + self.randint(0, window, test)
            self.selftest_hsi.schedule(test, topen=topen, tclose=add_months(self.sim, topen, int(p.hiv_regular_polling_event_frequency_months)), priority=1)

        if year >= p.prep_start_year:
            self.prep_for_agyw(alive, window)
            fsw = alive[~self.hv_diagnosed[alive] & ls.li_is_sexworker[alive] & ~on_prep]
            fsw = fsw[self.rng.rvs(fsw, repeats=True) < p.prob_prep_for_fsw_after_hiv_test]
            self.schedule_prep(fsw, window)

        boys = alive[~female & (age < p.age_threshold_child_adult_distinction) & ~ls.li_is_circ[alive]]
        prob = p.prob_circ_for_child_before_2020 if year < 2020 else p.prob_circ_for_child_from_2020
        self.circ_hsi.schedule(boys[self.rng.rvs(boys, repeats=True) < prob], topen=self.day, priority=0, info=0)

    def scaled_test_prob(self, uids, rate):
        """ TLO's `lm_spontaneous_test_12m`, scaled so the mean is the rate: 1.1 times more likely if HIV-positive, never if on ART """
        rr = np.where(self.hv_inf[uids], self.pars.rr_test_hiv_positive, 1.0) * (self.hv_art[uids] == NOT)
        return rr * rate / (rr * rate).mean() * rate

    def schedule_prep(self, uids, window):
        topen = self.day + self.randint(0, window, uids)
        self.prep_hsi.schedule(uids, topen=topen, tclose=add_months(self.sim, topen, int(self.pars.hiv_regular_polling_event_frequency_months)), priority=1, type=self.type_of_prep(uids))

    def prep_for_agyw(self, alive, window):
        """ PrEP for adolescent girls and young women (15-30) and pregnant women: as many as the model's chance gives, from the riskier half """
        p = self.pars
        d = self.sim.demography
        age = d.age_years[alive]
        common = ~self.hv_diagnosed[alive] & (d.sex[alive] == d.sex.code('F')) & ~self.hv_is_on_prep_oral[alive] & ~self.hv_is_on_prep_inj[alive]
        preg = props_of(self.sim).get('is_pregnant')
        pregnant = preg[alive] if preg is not None else np.zeros(len(alive), dtype=bool)
        eligible = alive[common & (((age >= p.age_min_agyw) & (age <= p.age_max_agyw)) | pregnant)]
        if not len(eligible):
            return
        rr = self.rr_of_infection(eligible)
        scaled = rr / rr.mean()
        age_e = d.age_years[eligible]
        prob = p.prob_prep_for_agyw * ~self.hv_inf[eligible] * ((age_e >= 15) & (age_e <= 25)) * (self.date.year >= 2021)
        expected = int(round(prob.mean() * len(eligible)))
        high = scaled >= np.percentile(scaled, 50)
        uids, probs = eligible[high], prob[high]
        if not len(uids):
            return
        probs = np.minimum(probs * (expected / probs.sum()) if expected > 0 and probs.sum() > 0 else 0 * probs, 1.0)
        self.schedule_prep(uids[self.rng.rvs(uids, repeats=True) < probs], window)

    def on_birth(self, mothers, children):
        """ Infection at birth from the mother, testing of the mother and of the children of diagnosed mothers, and infant prophylaxis """
        p = self.pars
        preg = props_of(self.sim).get('date_of_last_pregnancy')
        inf = self.hv_inf[mothers]
        date_inf, date_preg = self.hv_date_inf[mothers], preg[mothers] if preg is not None else np.full(len(mothers), np.nan)
        prior, during = inf & (date_inf <= date_preg), inf & (date_inf > date_preg)
        prob = np.where(prior, np.where(self.hv_art[mothers] == SUPP, p.prob_mtct_treated, p.prob_mtct_untreated), np.where(during, p.prob_mtct_incident_preg, 0.0))
        infected = self.rng.rvs(children, repeats=True) < prob
        self.do_new_infection(children[infected])
        self.pending_births.append((mothers[~infected & inf], children[~infected & inf]))

        diagnosed = self.hv_diagnosed[mothers]
        if self.other('careofwomenduringpregnancy') is None:
            m = mothers[~diagnosed & alive_now(self.sim, mothers)]
            self.test_hsi.schedule(m[self.rng.rvs(m, repeats=True) < p.prob_hiv_test_at_anc_or_delivery], topen=self.day, priority=1, ref=REFERRED_FROM.index('ANC_routine'))
        c = children[diagnosed]
        self.infant_prep_hsi.schedule(c, topen=self.day, priority=1, info=0)
        tested = REFERRED_FROM.index('Infant_testing')
        if self.other('newbornoutcomes') is None:
            first = c[self.rng.rvs(c, repeats=True) < p.prob_hiv_test_for_newborn_infant]
            self.test_hsi.schedule(first, topen=self.day + 7 * int(p.infant_hiv_test_first_weeks), priority=1, ref=tested)
        later = c[self.rng.rvs(c, repeats=True) < p.prob_hiv_test_for_newborn_infant]
        for months in [p.infant_hiv_test_second_months, p.infant_hiv_test_third_months]:
            self.test_hsi.schedule(later, topen=add_months(self.sim, self.day, int(months)), priority=1, ref=tested)

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        inf, art = self.hv_inf[alive], self.hv_art[alive]
        w = np.zeros(len(alive))
        w[inf & (art == NOT)] = self.daly_wts['hiv_infection_but_not_aids'] # TLO: none for those on ART but not suppressed, without AIDS
        w[inf & (art == SUPP)] = self.daly_wts['hiv_infection_on_ART']
        w[self.sim.symptommanager.has(alive, 'aids_symptoms')] = self.daly_wts['aids']
        return w

    def do_at_generic_first_appt(self, uids, hsi):
        """ A test (with no footprint of its own, and no referrals if negative) for everyone with AIDS symptoms """
        aids = uids[self.sim.symptommanager.has(uids, 'aids_symptoms')]
        self.test_hsi.schedule(aids, topen=self.day, priority=0, ref=REFERRED_FROM.index('hsi_generic_first_appt'), suppress=1, no_refer=1)

    def refer_if_negative(self, uids):
        """ After a negative test: behaviour change counselling, circumcision for men, PrEP for female sex workers (each with a chance) """
        p = self.pars
        d = self.sim.demography
        ls = self.sim.lifestyle
        neg = ~self.hv_inf[uids]
        self.hv_behaviour_change[uids[(self.rng.rvs(uids, repeats=True) < p.prob_behav_chg_after_hiv_test) & neg]] = True
        male = d.sex[uids] == d.sex.code('M')
        men = uids[male & ~ls.li_is_circ[uids]]
        prob = p.prob_circ_after_hiv_test * ~self.hv_inf[men] * (1 if self.date.year < 2019 else p.increase_in_prob_circ_2019)
        self.circ_hsi.schedule(men[self.rng.rvs(men, repeats=True) < prob], topen=self.day, priority=0, info=0)
        if self.date.year >= p.prep_start_year:
            fsw = uids[~male & ls.li_is_sexworker[uids] & ~self.hv_is_on_prep_oral[uids] & ~self.hv_is_on_prep_inj[uids]]
            fsw = fsw[self.rng.rvs(fsw, repeats=True) < p.prob_prep_for_fsw_after_hiv_test * ~self.hv_inf[fsw]]
            self.prep_hsi.schedule(fsw, topen=self.day, priority=0, type=self.type_of_prep(fsw))

    def year_vl_testing(self):
        return self.date.year >= self.pars.viral_load_testing_start_year

    def art_dispensation_length(self, uids):
        """ Months of ARVs by group and year (from 2021), drawn from the data (TLO's `get_art_dispensation_length()`) """
        d = self.sim.demography
        year = min(self.date.year, 2025)
        age = d.age_years[uids]
        female = d.sex[uids] == d.sex.code('F')
        preg = props_of(self.sim).get('is_pregnant')
        pregnant = preg[uids] if preg is not None else np.zeros(len(uids), dtype=bool)
        bf = np.isin(uids, self.breastfeeding_mothers())
        group = np.where(age < 15, 'child', np.where(female, np.where(pregnant, 'pregnant', np.where(bf, 'breastfeeding', 'adult_female')), 'adult_male'))
        out = np.zeros(len(uids))
        u = self.rng.rvs(uids, repeats=True)
        table = self.dispensation_period_months
        for g in np.unique(group):
            rows = group == g
            sub = table[(table.sub_group == g) & (table.year == year)]
            if not len(sub):
                raise ValueError(f'No ART dispensation data for sub_group={g} and year={year}')
            cum = np.cumsum(sub.probability.values)
            out[rows] = sub.length_of_dispensation_months.values[np.minimum(np.searchsorted(cum / cum[-1], u[rows], side='right'), len(cum) - 1)]
        return out

    def decide_whether_hiv_test_for_mother(self, uids, referred_from):
        """ For the maternal modules: a test for undiagnosed mothers, with a chance; returns whether each is tested """
        uids = ss.uids(uids)
        test = ~self.hv_diagnosed[uids] & (self.rng.rvs(uids, repeats=True) < self.pars.prob_hiv_test_at_anc_or_delivery)
        self.test_hsi.schedule(uids[test], topen=self.day, priority=0, ref=REFERRED_FROM.index(referred_from))
        return test

    def decide_whether_hiv_test_for_infant(self, mothers, children):
        """ For NewbornOutcomes' first postnatal check: a test, after some weeks and with a chance, for undiagnosed babies of diagnosed mothers """
        mothers, children = ss.uids(mothers), ss.uids(children)
        test = ~self.hv_diagnosed[children] & self.hv_diagnosed[mothers] & (self.rng.rvs(children, repeats=True) < self.pars.prob_hiv_test_for_newborn_infant)
        self.test_hsi.schedule(children[test], topen=self.day + 7 * int(self.pars.infant_hiv_test_first_weeks), priority=0, ref=REFERRED_FROM.index('newborn_outcomes'))
        return

    # --- Logging

    def per_capita_testing_rate(self):
        """ Tests in the past year per person alive """
        # TLO bug (kept to match TLO): stores the tests of each period and takes the last from the cumulative total, so
        # every other year's count is too high; fix: store the cumulative total
        previous = self.stored_test_numbers[-1] if self.stored_test_numbers else 0
        new = int(self.hv_number_tests.raw[:self.sim.people.uid.len_used].sum()) - previous
        self.stored_test_numbers.append(new)
        return new / len(self.sim.people.alive.uids)

    def log(self):
        """ TLO's `HivLoggingEvent` """
        sim = self.sim
        d = sim.demography
        ls = sim.lifestyle
        n = sim.people.uid.len_used
        age, alive = ages_ever(sim)
        raw = lambda arr: arr.raw[:n]
        sex = raw(d.sex)
        male, female = sex == d.sex.code('M'), sex == d.sex.code('F')
        inf, art, sw, circ = raw(self.hv_inf), raw(self.hv_art), raw(ls.li_is_sexworker), raw(ls.li_is_circ)
        year_ago = self.days_from_now(months=-12)
        new_inf = raw(self.hv_date_inf) >= year_ago
        a15, a1549, child = alive & (age >= 15), alive & (age >= 15) & (age <= 49), alive & (age < 15)
        frac = lambda num, den: num.sum() / den.sum() if den.sum() else 0
        fsw = alive & sw & female & (age >= 15) & (age <= 49)
        for k, v in dict(date=self.date.year, population=int(alive.sum()), hiv_prev_adult_1549=frac(inf & a1549, a1549),
                         hiv_adult_inc_1549=frac(new_inf & a1549, a1549), hiv_prev_child=frac(inf & child, child)).items():
            self.hiv_outputs.setdefault(k, []).append(v) # For calibration
        logger.info(key='summary_inc_and_prev_for_adults_and_children_and_fsw',
                    description='Summary of HIV among adult (15+ and 15-49) and children (0-14s) and female sex workers (15-49)',
                    data={'pop_male_15plus': int((a15 & male).sum()), 'pop_female_15plus': int((a15 & female).sum()), 'pop_child': int(child.sum()),
                          'pop_total': int(alive.sum()), 'male_plhiv_15plus': int((inf & a15 & male).sum()), 'female_plhiv_15plus': int((inf & a15 & female).sum()),
                          'child_plhiv': int((inf & child).sum()), 'total_plhiv': int((inf & alive).sum()), 'hiv_prev_adult_15plus': frac(inf & a15, a15),
                          'hiv_prev_adult_1549': frac(inf & a1549, a1549), 'hiv_prev_child': frac(inf & child, child), 'hiv_adult_inc_15plus': frac(new_inf & a15, a15),
                          'n_new_infections_adult_1549': int((new_inf & a1549).sum()), 'hiv_adult_inc_1549': frac(new_inf & a1549, a1549),
                          'hiv_child_inc': frac(new_inf & child, child), 'hiv_prev_fsw': frac(inf & fsw, fsw)})

        # TLO bug (kept to match TLO): prevalence by age and sex counts the dead (as HIV-positive or not); fix: only the alive
        ranges = np.minimum(age // 5, len(AGE_RANGES) - 1)
        prev = {}
        for s, rows in [('F', female), ('M', male)]:
            num, den = np.bincount(ranges[rows & inf], minlength=len(AGE_RANGES)), np.bincount(ranges[rows], minlength=len(AGE_RANGES))
            with np.errstate(invalid='ignore', divide='ignore'):
                prev[s] = dict(zip(AGE_RANGES, num / den))
        logger.info(key='prev_by_age_and_sex', data=prev, description='Prevalence of HIV split by age and sex')
        band = lambda lo, hi, rows: alive & (age >= lo) & (age <= hi) & rows
        logger.info(key='infections_by_2age_groups_and_sex', description='HIV infections split by 2 age-groups age and sex',
                    data={'male_prev_1524': frac(inf & band(15, 24, male), band(15, 24, male)), 'male_prev_2549': frac(inf & band(25, 49, male), band(25, 49, male)),
                          'female_prev_1524': frac(inf & band(15, 24, female), band(15, 24, female)), 'female_prev_2549': frac(inf & band(25, 49, female), band(25, 49, female)),
                          'total_prev': (inf & alive).sum() / alive.sum(),
                          'n_new_infections_male_1524': int((new_inf & band(15, 24, male)).sum()), 'n_new_infections_male_2549': int((new_inf & band(25, 49, male)).sum()),
                          'n_new_infections_male_1549': int((new_inf & band(15, 49, male)).sum()), 'n_new_infections_female_1524': int((new_inf & band(15, 24, female)).sum()),
                          'n_new_infections_female_2549': int((new_inf & band(25, 49, female)).sum()),
                          'male_inc_1524': frac(new_inf & band(15, 24, male), band(15, 24, male)), 'male_inc_2549': frac(new_inf & band(25, 49, male), band(25, 49, male)),
                          'female_inc_1524': frac(new_inf & band(15, 24, female), band(15, 24, female)), 'female_inc_2549': frac(new_inf & band(25, 49, female), band(25, 49, female))})
        logger.info(key='prev_by_age_and_sex', data=prev, description='Prevalence of HIV split by age and sex') # Logged twice, as TLO

        tested_recently = (raw(self.hv_number_tests) > 0) & (raw(self.hv_last_test_date) >= year_ago)
        n_tested = int((alive & tested_recently & (age >= 15)).sum())
        # TLO bug (kept to match TLO): the shares tested by sex count the dead, in both parts; fix: & alive
        testing_by_sex = {s: frac(rows & tested_recently & (age >= 15), rows & (age >= 15)) for s, rows in [('F', female), ('M', male)]}
        testing_yield = frac(inf & tested_recently, tested_recently) # TLO counts the dead here too

        def treatment_counts(subset):
            count = subset.sum()
            on = (subset & (art != NOT)).sum()
            return ((subset & raw(self.hv_diagnosed)).sum() / count if count else 0.0, on / count if count else 0.0,
                    (subset & (art == SUPP)).sum() / on if on else 0.0)
        dx_adult, cov_adult, vs_adult = treatment_counts(alive & inf & (age >= 15))
        dx_child, cov_child, vs_child = treatment_counts(alive & inf & (age < 15))
        on_art = alive & (art != NOT)
        sw15 = alive & sw & (age >= 15)
        prep = raw(self.hv_is_on_prep_oral) | raw(self.hv_is_on_prep_inj)
        men = alive & male & (age >= 15)
        py = lambda arr: raw(arr).sum() / 365
        # TLO bug (kept to match TLO): `n_tested` is reused in the loop by sex, so number_adults_tested is the number of
        # men tested (counting the dead); fix: n_tested
        logger.info(key='hiv_program_coverage', description='Coverage of interventions for HIV among adult (15+) and children (0-14s)',
                    data={'number_adults_tested': int((male & tested_recently & (age >= 15)).sum()), 'prop_tested_adult': n_tested / a15.sum() if a15.sum() else 0,
                          'prop_tested_adult_male': testing_by_sex['M'], 'prop_tested_adult_female': testing_by_sex['F'],
                          'per_capita_testing_rate': self.per_capita_testing_rate(), 'testing_yield': testing_yield,
                          'dx_adult': dx_adult, 'dx_childen': dx_child, 'art_coverage_adult': cov_adult, 'art_coverage_adult_VL_suppression': vs_adult,
                          'art_coverage_child': cov_child, 'art_coverage_child_VL_suppression': vs_child,
                          'n_on_art_total': int(on_art.sum()), 'n_on_art_male_15plus': int((on_art & male & (age >= 15)).sum()),
                          'n_on_art_female_15plus': int((on_art & female & (age >= 15)).sum()), 'n_on_art_children': int((on_art & (age < 15)).sum()),
                          'n_tdf_tests_performed': self.stored_tdf_numbers, 'n_selftests_performed': self.stored_selftest_numbers,
                          'prop_adults_exposed_to_behav_intv': frac(a15 & raw(self.hv_behaviour_change), a15),
                          'prop_fsw_on_prep': (0 if not fsw.sum() else (sw15 & prep).sum() / sw15.sum()) if sw15.sum() else 0,
                          'PY_PREP_ORAL_AGYW': py(self.hv_days_on_oral_prep_AGYW), 'PY_PREP_ORAL_FSW': py(self.hv_days_on_oral_prep_FSW),
                          'PY_PREP_INJ_AGYW': py(self.hv_days_on_inj_prep_AGYW), 'PY_PREP_INJ_FSW': py(self.hv_days_on_inj_prep_FSW),
                          'prop_men_circ': frac(men & circ, men), 'N_NewVMMC': int((raw(self.hv_VMMC_in_last_year) & (age >= 15)).sum()), # TLO counts the dead in N_NewVMMC
                          'Total_M_circ': int((men & circ).sum())})
        everyone = slice(0, n)
        self.hv_VMMC_in_last_year.raw[everyone] = False
        # TLO bug (kept to match TLO): resets the AGYW counters twice and never the FSW ones; fix: reset the FSW counters too
        self.hv_days_on_oral_prep_AGYW.raw[everyone] = 0
        self.hv_days_on_inj_prep_AGYW.raw[everyone] = 0
        self.stored_tdf_numbers = 0
        self.stored_selftest_numbers = 0
        self.log_dispensing(alive, age, female, male, inf, art)

    def log_dispensing(self, alive, age, female, male, inf, art):
        """ The share of each group on ART by months of ARVs dispensed (<3, 3-5, 6+) """
        n = len(alive)
        bf_mother = np.isin(np.arange(n), self.breastfeeding_mothers())
        preg = props_of(self.sim).get('is_pregnant')
        pregnant = preg.raw[:n] if preg is not None else np.zeros(n, dtype=bool)
        on = alive & inf & (art != NOT)
        adult_f = on & female & (age >= 15)
        groups = {'child': on & (age < 15), 'pregnant_women': adult_f & pregnant, 'breastfeeding_women': adult_f & bf_mother}
        groups['adult_female'] = adult_f & ~groups['pregnant_women'] & ~groups['breastfeeding_women']
        groups['adult_male'] = on & male & (age >= 15)
        label = np.full(n, -1)
        for i, rows in enumerate(groups.values()): # Later groups overwrite earlier ones, as TLO
            label[rows] = i
        interval = self.hv_arv_dispensing_interval.raw[:n]
        bins = np.where(np.isnan(interval), -1, np.where(interval < 3, 0, np.where(interval < 6, 1, 2)))
        data = {}
        for i, g in enumerate(groups):
            these = bins[(label == i) & (bins >= 0)]
            counts = np.bincount(these, minlength=3)
            for j, lab in enumerate(['<3', '3-5', '6+']):
                data[f'group={g}|interval={lab}'] = counts[j] / counts.sum() if counts.sum() else 0
        logger.info(key='arv_dispensing_intervals', data=data, description='Proportion of people by ARV dispensing interval categories (<3, 3-5, 6+ months)')

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_living_with_hiv': self.count_by_sex_and_age(self.hv_inf[alive])}


# --- HSIs

class HSI_Hiv_TestAndRefer(StatefulHSI):
    """
    An HIV test, then ART if positive, or behaviour change, circumcision or PrEP if negative. Each entry's fields:
    `ref` (where it was referred from, in REFERRED_FROM), `counter` (tests not available so far), `suppress` (no
    footprint), `no_refer` (no referrals if negative)
    """
    TREATMENT_ID = 'Hiv_Test'
    FACILITY_LEVEL = '1a'
    APPTS = [{'VCTNegative': 1}, {'VCTPositive': 1}, {}]
    FIELDS = dict(ref=0, counter=0, suppress=0, no_refer=0)

    def run(self, uids, keys):
        m = self.module
        p = m.pars
        t = self.t
        fp = np.zeros(len(uids), dtype=int)
        skip = (m.hv_diagnosed[uids] & (m.hv_art[uids] != NOT)) | (m.hv_last_test_date[uids] >= m.day - int(p.hv_min_test_interval_days))
        infant = m.sim.demography.age_years[uids] < p.age_max_hiv_early_infant_test_years
        result, done = np.zeros(len(uids), dtype=bool), np.zeros(len(uids), dtype=bool)
        for name, rows in [('hiv_early_infant_test', ~skip & infant), ('hiv_rapid_test', ~skip & ~infant)]:
            if rows.any():
                result[rows], done[rows] = run_test(self, m.tests, name, uids[rows])
        failed = ~skip & ~done # Tried again in a week, up to a limit
        t['counter'][keys[failed]] += 1
        again = failed & (t['counter'][keys] <= p.hiv_healthseekingbehaviour_cap)
        self.schedule(uids[again], topen=m.day + int(p.hv_min_test_interval_days), priority=0, keys=keys[again])
        fp[skip | failed] = 2

        tested = uids[done]
        m.hv_number_tests[tested] = m.hv_number_tests[tested] + 1
        m.hv_last_test_date[tested] = m.day
        if logger.isEnabledFor(logging.INFO):
            for uid, age, inf, dx, ref in zip(tested, m.sim.demography.age_years[tested], m.hv_inf[tested], m.hv_diagnosed[tested], t['ref'][keys[done]]):
                logger.info(key='hiv_test', data={'age': age, 'hiv_status': inf, 'hiv_diagnosed': dx, 'referred_from': REFERRED_FROM[ref], 'person_id': uid})
        pos = done & result
        fp[pos] = 1
        new = uids[pos & m.hv_inf[uids]]
        m.hv_diagnosed[new] = True
        m.do_when_hiv_diagnosed(new)
        m.refer_if_negative(uids[done & ~result & (t['no_refer'][keys] == 0)])
        fp[t['suppress'][keys] == 1] = 2
        t['fp'][keys] = fp


class HSI_Hiv_SelfTest(OnePassHSI):
    """ A self-test (from 2023); the HIV-positive are referred for a test at a facility some days later """
    TREATMENT_ID = 'Hiv_Test_Selftest'
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{'ConWithDCSA': 1}]

    def run(self, uids, info):
        m = self.module
        p = m.pars
        m.stored_selftest_numbers += len(uids)
        # TLO bug (kept to match TLO): the sensitivity and the chance of linking to care are used as true/false, so every
        # HIV-positive self-tester is referred; fix: draw against each
        pos = uids[m.hv_inf[uids]] if (p.selftest_sensitivity and p.linked_to_care_after_selftest) else uids[:0]
        delay = (m.weibull(p.delay_from_selftest_to_facility_weibull_shape, pos) * p.delay_from_selftest_to_facility_weibull_scale).astype(int)
        m.test_hsi.schedule(pos, topen=m.day + delay, priority=0, ref=REFERRED_FROM.index('selftest'))


class HSI_Hiv_Circ(OnePassHSI):
    """ Male circumcision (with an HIV test), then two follow-ups; tried again in a week if the consumables aren't there. `info`: visits so far """
    TREATMENT_ID = 'Hiv_Prevention_Circumcision'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MaleCirc': 1}]
    EQUIPMENT_USED = {'Drip stand', 'Stool, adjustable height', 'Autoclave', 'Bipolar Diathermy Machine', 'Bed, adult', 'Trolley, patient'}

    def run(self, uids, info):
        m = self.module
        p = m.pars
        ls = m.sim.lifestyle
        visits = info + 1
        _, done = run_test(self, m.tests, 'hiv_rapid_test', uids)
        tested = uids[done]
        m.hv_number_tests[tested] = m.hv_number_tests[tested] + 1
        m.hv_last_test_date[tested] = m.day
        todo = ~ls.li_is_circ[uids]
        ok = np.zeros(len(uids), dtype=bool)
        if todo.any():
            ok[todo] = self.get_consumables(uids[todo], m.items['circ'])
        done_now = uids[ok]
        ls.li_is_circ[done_now] = True
        m.hv_VMMC_in_last_year[done_now] = True
        self.add_equipment(done_now, self.EQUIPMENT_USED)
        for days in [p.hiv_circ_procedure_first_followup_days, p.hiv_circ_procedure_second_followup_days]: # TLO re-schedules the same HSI twice
            self.schedule(done_now, topen=m.day + int(days), priority=0, info=visits[ok])
        again = todo & ~ok & (visits <= p.hiv_healthseekingbehaviour_cap)
        self.schedule(uids[again], topen=m.day + 7 * int(p.hiv_circ_cons_notavailable_retry_procedure_weeks), priority=0, info=visits[again])


class HSI_Hiv_StartInfantProphylaxis(OnePassHSI):
    """ Nevirapine for a breastfed infant of a diagnosed mother, every 3 months while breastfed (up to 18 months). `info`: repeat visits """
    TREATMENT_ID = 'Hiv_Prevention_Infant'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Peds': 1, 'VCTNegative': 1}]

    def run(self, uids, info):
        m = self.module
        p = m.pars
        bf = m.breastfed()
        blank = m.hv_diagnosed[uids] | ~bf[uids] | (m.sim.demography.age_years[uids] >= p.age_max_prophylaxis_years)
        ok = np.zeros(len(uids), dtype=bool)
        if (~blank).any():
            ok[~blank] = self.get_consumables(uids[~blank], {m.items['infant_prep']: 63})
        m.hv_is_on_prep_oral[uids[ok]] = True
        self.schedule(uids[ok], topen=add_months(m.sim, m.day, int(p.infant_prophylaxis_followup_months)), priority=1, info=0)
        no = ~blank & ~ok
        m.hv_is_on_prep_oral[uids[no]] = False
        again = no & (info <= p.hiv_healthseekingbehaviour_cap)
        self.schedule(uids[again], topen=m.day + int(p.infant_prophylaxis_cons_notavailable_retry_days), priority=1, info=info[again] + 1)
        return blank

    def never_ran(self, uids, info):
        self.module.hv_is_on_prep_oral[uids] = False


class HSI_Hiv_StartOrContinueOnPrep(StatefulHSI):
    """ PrEP (oral or injectable: field `type`), after a negative test; tried again in a week if not available (field `counter`) """
    TREATMENT_ID = 'Hiv_Prevention_Prep'
    FACILITY_LEVEL = '1a'
    APPTS = [{'PharmDispensing': 1, 'VCTNegative': 1}, {'Over5OPD': 1, 'VCTPositive': 1}]
    FIELDS = dict(type=0, counter=0)

    def run(self, uids, keys):
        m = self.module
        p = m.pars
        t = self.t
        t['fp'][keys] = 0
        ok = ~m.hv_diagnosed[uids]
        uids, keys = uids[ok], keys[ok]
        result, done = run_test(self, m.tests, 'hiv_rapid_test', uids)
        m.hv_number_tests[uids] = m.hv_number_tests[uids] + 1 # As TLO, even if the test couldn't be done
        m.hv_last_test_date[uids] = m.day
        pos = result & done
        m.hv_diagnosed[uids[pos]] = True
        m.do_when_hiv_diagnosed(uids[pos])
        t['fp'][keys[pos]] = 1
        d = m.sim.demography
        for k, (col, kind) in enumerate([(m.hv_is_on_prep_oral, 'oral'), (m.hv_is_on_prep_inj, 'inj')]):
            rows = ~pos & (t['type'][keys] == k)
            if not rows.any():
                continue
            these, tk = uids[rows], keys[rows]
            # TLO bug (kept to match TLO): oral PrEP is given for initial_dispensation_period_months * 90 days (270), not 90; fix: * 30
            days = int(p.initial_dispensation_period_months * 90) if kind == 'oral' else 56
            avail = self.get_consumables(these, {m.items['prep']: days})
            got = these[avail]
            col[got] = True
            sw = m.sim.lifestyle.li_is_sexworker[got]
            age = d.age_years[got]
            agyw = ~sw & (d.sex[got] == d.sex.code('F')) & (age >= p.age_min_agyw) & (age <= p.age_max_agyw)
            fsw_col, agyw_col = getattr(m, f'hv_days_on_{kind}_prep_FSW'), getattr(m, f'hv_days_on_{kind}_prep_AGYW')
            fsw_col[got[sw]] = fsw_col[got[sw]] + days
            agyw_col[got[agyw]] = agyw_col[got[agyw]] + days
            m.events.add('continue_prep', got, m.day + days, k)
            col[these[~avail]] = False
            t['counter'][tk[~avail]] += 1
            again = ~avail & (t['counter'][tk] <= p.hiv_healthseekingbehaviour_cap)
            self.schedule(these[again], topen=m.day + int(p.prep_cons_notavailable_retry_days), priority=1, keys=tk[again])

    def never_ran(self, uids, keys):
        m = self.module
        kind = self.t['type'][keys]
        m.hv_is_on_prep_oral[uids[kind == 0]] = False
        m.hv_is_on_prep_inj[uids[kind == 1]] = False


class HSI_Hiv_StartOrContinueTreatment(StatefulHSI):
    """
    Start ART (a month's supply, with a confirmatory test and a chance of viral suppression) or continue it (3 months,
    or by group from 2021, with viral-load monitoring from 2016); if the drugs aren't there, off ART and back later.
    Field `counter`: times the drugs weren't available. Its level ('1a' or '2') is the entry's.
    """
    TREATMENT_ID = 'Hiv_Treatment'
    FACILITY_LEVEL = '1a'
    APPTS = [{'Peds': 1}, {'NewAdult': 1}, {'EstNonCom': 1}, {}]
    FIELDS = dict(counter=0)

    def expected_footprint(self, uids):
        """ Peds for a child, NewAdult for an adult starting for the first time, else EstNonCom (TLO's EXPECTED_APPT_FOOTPRINT, as before the HSI runs) """
        m = self.module
        child = m.sim.demography.age_years[uids] < m.pars.age_threshold_child_adult_distinction
        new = (m.hv_art[uids] == NOT) & np.isnan(m.hv_date_treated[uids])
        return np.where(child, 0, np.where(new, 1, 2))

    def schedule(self, uids, topen, tclose=None, keys=None, **kwargs):
        uids = ss.uids(uids)
        if keys is None and len(uids):
            keys = self.new(len(uids), fp=self.expected_footprint(uids), **{k: kwargs.pop(k) for k in list(kwargs) if k in self.t})
        super().schedule(uids, topen, tclose, keys=keys, **kwargs)

    def run(self, uids, keys):
        m = self.module
        p = m.pars
        t = self.t
        t['fp'][keys] = self.expected_footprint(uids)
        interval = m.hv_arv_dispensing_interval[uids]
        has = ~np.isnan(interval)
        recent = np.zeros(len(uids), dtype=bool)
        recent[has] = m.hv_date_last_ART[uids[has]] > add_months(m.sim, m.day, -interval[has])
        t['fp'][keys[recent]] = 3
        uids, keys = uids[~recent], keys[~recent]
        start = m.hv_art[uids] == NOT
        art = np.zeros(len(uids), dtype=bool)
        months = np.zeros(len(uids))
        art[start], months[start] = self.do_at_initiation(uids[start])
        art[~start], months[~start] = self.do_at_continuation(uids[~start])

        got = uids[art]
        m.hv_date_last_ART[got] = m.day
        m.events.add('continue_art', got, add_months(m.sim, m.day, months[art]))

        no = ~art
        t['counter'][keys[no]] += 1
        m.stops_treatment(uids[no & ~start])
        later = no & (m.rng.rvs(uids, repeats=True) <= p.probability_of_seeking_further_art_appointment_if_drug_not_available)
        self.schedule(uids[later], topen=add_months(m.sim, m.day, int(p.art_drug_notavailable_default_retry_months)), priority=0, level='1a')
        retry = no & ~later & (t['counter'][keys] <= p.art_level1a_healthseekingbehaviour_cap)
        self.schedule(uids[retry], topen=add_months(m.sim, m.day, int(p.art_level1a_appointment_delay_months)), priority=0, level=self.level, keys=keys[retry])
        refer = no & ~later & ~retry
        self.schedule(uids[refer], topen=m.day + int(p.art_level1b_appointment_delay_days), priority=0, level='2')

        tb = m.other('tb')
        if tb is not None:
            tb.screening_hsi.schedule(uids[~tb.tb_diagnosed[uids]], topen=m.day, priority=0, level='1a', facility=0)

    def get_drugs(self, uids, months):
        """ ART (and optional cotrimoxazole) by age: young children (<1), older children (1-10), adults; returns whether each was available """
        m = self.module
        p = m.pars
        age = m.sim.demography.age_years[uids]
        group = np.where(age < p.ART_age_cutoff_young_child, 0, np.where(age <= p.ART_age_cutoff_older_child, 1, 2))
        art, cotrim = np.zeros(len(uids), dtype=bool), np.zeros(len(uids), dtype=bool)
        units = [(2, 240), (3, 480), (1, 960)] # Per day of ART and of cotrimoxazole, by group
        for g in range(3):
            for mo in np.unique(months[group == g]):
                rows = (group == g) & (months == mo)
                days = 30 * mo
                avail = self.get_consumables(uids[rows], {m.items['art'][g]: days * units[g][0]}, {m.items['cotrim'][g]: days * units[g][1]}, return_individual_results=True)
                art[rows], cotrim[rows] = avail[m.items['art'][g]], avail[m.items['cotrim'][g]]
        return art, cotrim

    def do_at_initiation(self, uids):
        """ The first month of ART, a confirmatory test, and viral suppression with a chance; returns whether ART was given, and the months """
        m = self.module
        months = np.ones(len(uids))
        art, cotrim = self.get_drugs(uids, months)
        got = uids[art]
        _, done = run_test(self, m.tests, 'hiv_rapid_test', got)
        tested = got[done]
        m.hv_number_tests[tested] = m.hv_number_tests[tested] + 1
        m.hv_last_test_date[tested] = m.day
        prob = m.prob_viral_suppression(m.date.year, m.sim.demography.age_years[got])
        sup = m.rng.rvs(got, repeats=True) < prob
        m.hv_art[got] = np.where(sup, SUPP, UNSUPP)
        m.hv_date_treated[got] = m.day
        m.hv_arv_dispensing_interval[got] = 1
        m.sim.symptommanager.clear_symptoms(got[sup], m)
        m.hv_on_cotrimoxazole[uids[cotrim]] = True
        tb = m.other('tb')
        if tb is not None:
            tb.consider_ipt_for_those_initiating_art(uids)
        return art, months

    def do_at_continuation(self, uids):
        """ More ART: 3 months (or by group from 2021), else 1 if that's not there; viral-load monitoring from 2016 """
        m = self.module
        p = m.pars
        sup = m.hv_art[uids] == SUPP
        m.hv_on_cotrimoxazole[uids] = False
        months = np.full(len(uids), float(p.initial_dispensation_period_months))
        if m.date.year >= 2021:
            months = m.art_dispensation_length(uids)
        art, cotrim = self.get_drugs(uids, months)
        months[~art] = 1
        if (~art).any():
            art[~art], cotrim[~art] = self.get_drugs(uids[~art], months[~art])
        m.hv_on_cotrimoxazole[uids[cotrim]] = True
        m.hv_arv_dispensing_interval[uids] = months
        if m.year_vl_testing():
            on = uids[art]
            test_prob = np.clip(months[art] / p.interval_for_viral_load_measurement_months, 0, 1)
            if p.targeted_adherence_monitoring:
                preg = props_of(m.sim).get('is_pregnant')
                keep = (m.sim.demography.age_years[on] < 30) | (preg[on] if preg is not None else False)
                test_prob = np.where(keep, test_prob, 0)
            tested = on[m.rng.rvs(on, repeats=True) < test_prob]
            if p.tdf_test_replace_vl_test:
                s = m.hv_art[tested] == SUPP
                positive = m.rng.rvs(tested, repeats=True) < np.where(s, p.p_tdf_positive_given_suppressed, p.p_tdf_positive_given_not_suppressed)
                m.on_adherence(tested[~positive & (m.hv_art[tested] == UNSUPP)], None) # TLO's counselling event today
                m.stored_tdf_numbers += len(tested)
            else:
                vl = tested[self.get_consumables(tested, m.items['vl_measurement'])]
                unsup = vl[m.hv_art[vl] == UNSUPP]
                acts = unsup[m.rng.rvs(unsup, repeats=True) < p.prob_receive_viral_load_test_result * p.sensitivity_viral_load_test]
                m.events.add('adherence', acts, add_months(m.sim, m.day, m.randint(3, 7, acts)))
                if logger.isEnabledFor(logging.INFO):
                    for uid, age in zip(vl, m.sim.demography.age_years[vl]):
                        logger.info(key='hiv_VLtest', data={'adult': age >= 15, 'person_id': uid})
        return art, months

    def never_ran(self, uids, keys):
        """ Off ART, and mostly another appointment in 2-3 weeks """
        m = self.module
        p = m.pars
        m.stops_treatment(uids)
        again = uids[m.rng.rvs(uids, repeats=True) < p.probability_of_seeking_further_art_appointment_if_appointment_not_available]
        self.schedule(again, topen=m.day + int(p.seek_further_art_appointment_if_appointment_not_available_min_delay_days),
                      tclose=m.day + int(p.seek_further_art_appointment_if_appointment_not_available_max_delay_days), priority=1, level='1a')


class HSI_Hiv_EndOfLifeCare(OnePassHSI):
    """ A hospital stay before an AIDS death, with no effect on it (`info`: the days in a general bed) """
    TREATMENT_ID = 'Hiv_PalliativeCare'
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{}]
    BEDDAYS_FOOTPRINT = {'general_bed': 17} # TLO's default; each stay has its own (see beddays())

    def beddays(self, uids, info):
        out = np.zeros((len(uids), len(self.hs.beds.types)), dtype=int)
        out[:, self.hs.beds.types.index('general_bed')] = info
        return out

    def run(self, uids, info):
        # TLO bug (kept to match TLO): meant to skip those virally suppressed, but compares with a status that doesn't
        # exist ('virally_suppressed'), so no one is skipped; fix: hv_art == 'on_VL_suppressed'
        return None


class DummyHivModule(Module):
    """ HIV infection, ART and diagnosis drawn once for each person, in place of `Hiv` (for tests) """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Hiv'}

    def __init__(self, name='dummyhivmodule', hiv_prev=0.1, art_cov=0.75, **kwargs):
        super().__init__(name=name)
        self.hiv_prev, self.art_cov = hiv_prev, art_cov
        self.define_states(ss.BoolArr('hv_inf'), ss.CatArr('hv_art', ART, default='not'), ss.BoolArr('hv_diagnosed'))
        self.rng = ss.random(name='dummy_hiv')

    def draw(self, uids):
        self.hv_inf[uids] = self.rng.rvs(uids) < self.hiv_prev
        inf = uids[self.hv_inf[uids]]
        self.hv_art[inf] = np.where(self.rng.rvs(inf) < self.art_cov, 'on_VL_suppressed', 'not')
        self.hv_diagnosed[inf] = self.rng.rvs(inf) < 0.5

    def init_post(self):
        super().init_post()
        self.draw(self.sim.people.alive.uids)

    def on_birth(self, mothers, children):
        self.draw(children)
