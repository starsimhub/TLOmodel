"""
Schistosomiasis (as TLO's `tlo.methods.schisto`): worm burdens of two species, S. mansoni and S. haematobium, each
acquired monthly from a district's reservoir (the mean burden, weighted by age-group exposure), maturing a month later
and dying over years; the burden sets the intensity of infection and its symptoms (no deaths). Mass drug
administration (MDA) with praziquantel by district and year, and testing and treatment of people who seek care.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI, flatten_index
from tlo.methods.symptommanager import Symptom

__all__ = ['Schisto']

logger = logging.getLogger('tlo.methods.schisto')
logger.setLevel(logging.INFO)

SPECIES = {'mansoni': 'sm', 'haematobium': 'sh'}
STATUSES = ['Non-infected', 'Low-infection', 'Moderate-infection', 'Heavy-infection']
LEVELS = STATUSES[1:]
AGE_GROUPS = ['Infant', 'PSAC', 'SAC', 'Adults']
SYMPTOMS = ['schisto_low', 'ss_sm_moderate', 'ss_sm_heavy', 'ss_sh_moderate', 'ss_sh_heavy']
SPECIES_PARS = ['R0', 'beta_PSAC', 'beta_SAC', 'beta_Adults', 'worm_lifespan', 'worms_fecundity', 'heavy_intensity_threshold',
                'low_intensity_threshold', 'heavy_intensity_threshold_PSAC', 'PZQ_efficacy', 'baseline_prevalence']
DISTRICT_PARS = dict(mean_worm_burden2010='mean_worm_burden2022', prevalence_2010='mean_prevalence2010', gamma_alpha='gamma_alpha',
                     prop_susceptible='prop_susceptible') # TLO's parameter: the column it is read from


def first_of_each(uids):
    """ The people given, split into rounds in which no one appears twice (so a person's entries run one after another, as in TLO) """
    order = np.argsort(uids, kind='stable')
    s = uids[order]
    rank = np.arange(len(s)) - np.searchsorted(s, s) # How many earlier entries this person has
    out = np.empty(len(uids), dtype=int)
    out[order] = rank
    return [out == r for r in range(out.max() + 1)] if len(uids) else []


class Schisto(Module):
    """
    Schistosomiasis: for each species (prefix 'sm' or 'sh'), each person's susceptibility, harbouring rate (drawn
    from a gamma distribution), juvenile and adult worms, and the intensity of infection their adult worms give
    """
    INIT_DEPENDENCIES = {'Demography', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'HealthSystem'}
    CAUSES_OF_DISABILITY = {'Schistosomiasis': Cause('Schistosomiasis', 'Schistosomiasis')}

    def __init__(self, name='schisto', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_Schisto'
        raw = read_pars(d / 'parameter_values.csv')
        pars = {k: v for k, v in raw.items() if k not in {f'{n}_{s}' for n in SPECIES_PARS for s in SPECIES}}
        mda = pd.read_csv(d / 'ESPEN_MDA.csv', encoding='utf-8-sig').set_index(['District', 'Year'])[['EpiCov_PSAC', 'EpiCov_SAC', 'EpiCov_Adults']]
        pars['MDA_coverage_historical'] = mda.rename(columns=lambda c: c.replace('EpiCov_', '')).astype(float).clip(upper=0.99)
        for spec, pre in SPECIES.items():
            pars.update({f'{pre}_{k}': float(raw[f'{k}_{spec}']) for k in SPECIES_PARS})
            latest = pd.read_csv(d / f'LatestData_{spec}.csv', encoding='utf-8-sig').set_index('District')
            pars.update({f'{pre}_{k}': latest[col] for k, col in DISTRICT_PARS.items()})
        self.define_pars(**pars)
        self.update_pars(**kwargs)
        p = self.pars
        assert p.scaleup_WASH in ['pause', 'continue', 'scaleup']
        assert 0 <= p.prob_referral_for_schisto_testing <= 1 and p.odds_ratio_health_seeking_schisto_heavy >= 0 and p.minimum_days_between_treatment_and_retesting >= 0
        # Low and moderate infections are assumed too mild to prompt care-seeking
        heavy = p.odds_ratio_health_seeking_schisto_heavy
        self.SYMPTOMS = [Symptom(s, odds_ratio_health_seeking_in_children=heavy, odds_ratio_health_seeking_in_adults=heavy) if s.endswith('_heavy')
                         else Symptom(s, no_healthcareseeking_in_children=True, no_healthcareseeking_in_adults=True) for s in SYMPTOMS]
        self.age_groups = {'Infant': (p.infant_min_age, p.infant_max_age), 'PSAC': (p.psac_min_age, p.psac_max_age),
                           'SAC': (p.sac_min_age, p.sac_max_age), 'Adults': (p.adults_min_age, p.adults_max_age)}
        self.age_group_of = np.full(int(p.adults_max_age) + 1, -1) # Age in years -> index into AGE_GROUPS (TLO's age_group_mapper)
        for i, (lo, hi) in enumerate(self.age_groups.values()):
            self.age_group_of[int(lo):int(hi) + 1] = i
        states = [ss.IntArr('ss_MDA_treatment_counter', default=0, label='MDA treatments received since the last yearly log'),
                  ss.BoolArr('ss_diagnostic_pathway_pending', default=False, label='Schisto testing or treatment is pending'),
                  ss.FloatArr('ss_date_last_pzq_treatment', label='Day of the last praziquantel treatment, including MDA')]
        for pre in SPECIES.values():
            states += [ss.CatArr(f'ss_{pre}_infection_status', STATUSES, default='Non-infected'),
                       ss.IntArr(f'ss_{pre}_aggregate_worm_burden', default=0, label='Mature worms'),
                       ss.IntArr(f'ss_{pre}_juvenile_worm_burden', default=0, label='Juvenile worms'),
                       ss.FloatArr(f'ss_{pre}_juvenile_worm_infection_date', label='Day of infection with the juvenile worms'),
                       ss.IntArr(f'ss_{pre}_susceptibility', default=0, label='Whether susceptible (0 or 1)'),
                       ss.FloatArr(f'ss_{pre}_harbouring_rate', label='Rate of harbouring new worms (gamma-distributed)')]
        self.define_states(*states)
        self._alpha = self._lam = None # Per-person parameters for the next draw
        self.rng = ss.random(name='schisto')
        self.rng_gamma = ss.gamma(shape=lambda self, sim, uids: self._alpha, scale=1.0, name='schisto_harbouring')
        self.rng_worms = ss.poisson(mean=lambda self, sim, uids: self._lam, name='schisto_new_worms')
        self.rng_draws = ss.random(name='schisto_initial_worms') # Not per person: one draw per worm
        self.rng_referral = ss.random(name='schisto_referral')
        self.rng_delay = ss.uniform(low=lambda self: self.pars.delay_till_hsi_a_repeated, high=lambda self: self.pars.delay_till_hsi_b_repeated, name='schisto_retest_delay')
        self.test_hsi = HSI_Schisto_TestingFollowingSymptoms(self)
        self.treatment_hsi = HSI_Schisto_TreatmentFollowingDiagnosis(self)
        self.mda_hsi = HSI_Schisto_MDA(self)
        return

    def sp(self, pre, name):
        """ A species' state (e.g. `sp('sm', 'aggregate_worm_burden')` is ss_sm_aggregate_worm_burden) """
        return self[f'ss_{pre}_{name}']

    def by_district(self, pre, name):
        """ A species' district parameter as an array by district code """
        return self.pars[f'{pre}_{name}'].reindex(self.districts).values.astype(float)

    def init_post(self):
        super().init_post()
        p = self.pars
        dem = self.sim.demography
        self.districts = dem.districts
        self.person_days = np.zeros((len(SPECIES), len(AGE_GROUPS), len(LEVELS), len(self.districts)), dtype=np.int64)
        uids = self.sim.people.alive.uids
        if p.single_district: # All in one district, for calibration
            dem.district_of_residence[uids] = p.single_district_calibration_name
            dem.district_num_of_residence[uids] = int(p.single_district_calibration_number)
            dem.region_of_residence[uids] = p.single_district_calibration_region
        for pre in SPECIES.values():
            self.assign_initial_properties(uids, pre)
            self.assign_initial_worm_burden(uids, pre)
            self.update_infection_symptoms(pre)

        self.disability_weights = dict(zip(SYMPTOMS, [p.daly_weight_mild_schistosomiasis, p.daly_weight_moderate_s_mansoni, p.daly_weight_heavy_s_mansoni,
                                                      p.daly_weight_moderate_s_haematobium, p.daly_weight_heavy_s_haematobium]))
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        self.item_code_for_praziquantel = self.item_code_for_praziquantel_MDA = code('Praziquantel 600mg_1000_CMST') # TLO: the donated PZQ isn't in the consumables data
        slide, malachite, iodine, paper = code('Microscope slides-frosted end(Tropical packaging)_50_CMST'), code('Malachite green oxalate'), \
            code('Iodine strong 10% solution_500ml_CMST'), code('Paper filter Whatman no.1 size 10cm_100_CMST')
        tests = {}
        for name, prop, cats, stain in [('KK_schisto_test_lowWB', 'sm', ['Non-infected', 'Low-infection'], malachite), ('KK_schisto_test_moderateWB', 'sm', ['Moderate-infection'], malachite),
                                        ('KK_schisto_test_heavyWB', 'sm', ['Heavy-infection'], malachite), ('UF_schisto_test_noWB', 'sh', ['Non-infected'], paper),
                                        ('UF_schisto_test_lowWB', 'sh', ['Low-infection'], paper), ('UF_schisto_test_moderateWB', 'sh', ['Moderate-infection'], paper),
                                        ('UF_schisto_test_heavyWB', 'sh', ['Heavy-infection'], paper)]:
            kind = 'kato_katz' if prop == 'sm' else 'urine_filtration'
            wb = name.split('_')[-1].replace('noWB', 'noneWB')
            tests[name] = DxTest(property=f'ss_{prop}_infection_status', target_categories=cats, sensitivity=p[f'{kind}_sensitivity_{wb}'],
                                 specificity=p[f'{kind}_specificity_{wb}'], item_codes={slide: 2}, optional_item_codes=[stain, iodine])
        hs.dx_manager.register_dx_test(**tests)

        months = lambda n: pd.DateOffset(months=int(n))
        self.regular(self.mature_juvenile_worms, months=int(p.worm_maturation_period_months), start=months(p.worm_maturation_period_months))
        self.regular(self.worm_death, years=int(p.worm_death_check_frequency_years), start=pd.DateOffset(years=int(p.worm_death_check_frequency_years)))
        for pre in SPECIES.values():
            self.regular(lambda pre=pre: self.infection(pre), months=int(p.main_polling_frequency), start=months(p.main_polling_frequency))
        self.regular(self.log_yearly, months=12, start=pd.DateOffset(years=1))
        self.regular(self.log_person_days, days=1)
        self.mda_events = [] # TLO's SchistoMDAEvents: (day, place in TLO's queue, district, coverage by age group, months between repeats)
        if p.mda_execute:
            for (district, year), cov in p.MDA_coverage_historical.iterrows():
                self.add_mda(pd.Timestamp(int(year), int(p.mda_schedule_month), int(p.mda_schedule_day)), district, cov.to_dict(), None)
            first = int(p.MDA_coverage_historical.reset_index().Year.max()) + 1
            freq = p.mda_frequency_months
            cov = {'PSAC': 0, 'SAC': 0, 'Adults': 0}
            cov.update(dict(PSAC_SAC=dict(PSAC=p.mda_coverage, SAC=p.mda_coverage), SAC=dict(SAC=p.mda_coverage),
                            ALL=dict(PSAC=p.mda_coverage, SAC=p.mda_coverage, Adults=p.mda_coverage)).get(p.mda_target_group, {}))
            for district in self.districts:
                self.add_mda(pd.Timestamp(first, int(p.mda_schedule_month), int(p.mda_schedule_day)), district, cov, freq if freq > 0 else None)
        self.regular(self.wash_scale_up, years=int(p.wash_scaleup_frequency_years), start=pd.DateOffset(years=int(p.wash_scaleup_frequency_years)))
        return

    def add_mda(self, date, district, coverage, repeat):
        """ Queue an MDA (TLO's `SchistoMDAEvent`), at the start (before any event has run) or when the last one runs """
        day = (pd.Timestamp(date) - self.sim.t.start.to_pandas()).days
        self.mda_events.append((day, self.sim.next_in_queue(), district, coverage, repeat))

    def run_queued(self, before=np.inf):
        """ The MDAs due today that TLO queued before a place in its queue (default: all), in the order queued """
        due = sorted((e for e in self.mda_events if e[0] <= self.day and e[1] < before), key=lambda e: e[1])
        if due:
            self.mda_events = [e for e in self.mda_events if not (e[0] <= self.day and e[1] < before)]
            for _, _, district, coverage, repeat in due:
                self.mda(district, coverage)
                if repeat is not None:
                    self.add_mda(self.date.to_pandas() + pd.DateOffset(months=int(repeat)), district, coverage, repeat)
        return

    # --- The starting population

    def assign_initial_properties(self, uids, pre):
        """ A harbouring rate for each person, and susceptibility for a share of each district, first among those without sanitation """
        dist = self.sim.demography.district_of_residence[uids]
        self._alpha = self.by_district(pre, 'gamma_alpha')[dist]
        self.sp(pre, 'harbouring_rate')[uids] = self.rng_gamma.rvs(uids)
        no_sanitation = self.sim.lifestyle.li_unimproved_sanitation[uids]
        prop = self.by_district(pre, 'prop_susceptible')
        u = self.rng.rvs(uids)
        susc = self.sp(pre, 'susceptibility')
        for d in range(len(self.districts)):
            here = dist == d
            n = int(np.ceil(prop[d] * here.sum()))
            for group in [here & no_sanitation, here & ~no_sanitation]: # As many as needed from the first group, the rest from the second
                chosen = uids[group][np.argsort(u[group])[:n]]
                susc[chosen] = 1
                n -= len(chosen)
        return

    def assign_initial_worm_burden(self, uids, pre):
        """ Each district's reservoir of worms, shared among its people in proportion to harbouring rate times exposure """
        p = self.pars
        dist = self.sim.demography.district_of_residence[uids]
        age = self.sim.demography.age_years[uids]
        contact = self.sp(pre, 'susceptibility')[uids].astype(float)
        for group in ['PSAC', 'SAC', 'Adults']: # TLO bug (kept to match TLO): infants (0-1) get no age-group exposure, so a beta of 1 (more than PSAC's); fix: include them with PSAC, as the infection event does
            lo, hi = self.age_groups[group]
            contact[(age >= lo) & (age <= hi)] *= p[f'{pre}_beta_{group}']
        rates = self.sp(pre, 'harbouring_rate')[uids] * contact
        mean_burden = self.by_district(pre, 'mean_worm_burden2010')
        burden = self.sp(pre, 'aggregate_worm_burden')
        for d in range(len(self.districts)):
            here = dist == d
            reservoir = int(here.sum() * mean_burden[d])
            cum = np.cumsum(rates[here])
            if reservoir > 0 and len(cum) and cum[-1] > 0:
                chosen = np.searchsorted(cum, self.rng_draws.rvs(reservoir) * cum[-1], side='right') # A multinomial draw
                burden[uids[here]] = np.bincount(chosen, minlength=len(cum))
        return

    def on_birth(self, mothers, children):
        """ No worms; a harbouring rate and susceptibility by district (less likely with sanitation) """
        p = self.pars
        ls = self.sim.lifestyle
        if p.scaleup_WASH == 'scaleup' and self.date.year >= int(p.scaleup_WASH_start_year):
            for name in ['li_unimproved_sanitation', 'li_no_clean_drinking_water', 'li_no_access_handwashing']:
                ls[name][children] = False
        dist = self.sim.demography.district_of_residence[children]
        no_sanitation = ls.li_unimproved_sanitation[children]
        for pre in SPECIES.values():
            self._alpha = self.by_district(pre, 'gamma_alpha')[dist]
            self.sp(pre, 'harbouring_rate')[children] = self.rng_gamma.rvs(children)
            prob = self.by_district(pre, 'prop_susceptible')[dist] * np.where(no_sanitation, 1.0, p.rr_WASH)
            self.sp(pre, 'susceptibility')[children] = (self.rng.rvs(children) < prob).astype(int)
        return

    # --- Infection status and symptoms

    def infection_status(self, uids, pre):
        """ The intensity of infection given by each person's adult worms and age (TLO's `get_infection_status()`) """
        p = self.pars
        burden = self.sp(pre, 'aggregate_worm_burden')[uids]
        age = self.sim.demography.age_years[uids]
        heavy = ((age <= p.psac_max_age) & (burden >= p[f'{pre}_heavy_intensity_threshold_PSAC'])) | (burden >= p[f'{pre}_heavy_intensity_threshold'])
        status = np.zeros(len(uids), dtype=int)
        status[heavy] = 3
        status[~heavy & (burden >= p[f'{pre}_low_intensity_threshold'])] = 2
        status[(burden < p[f'{pre}_low_intensity_threshold']) & (burden > 0)] = 1 # Last, as TLO: young children with a few haematobium worms are low, not heavy
        return status

    def update_infection_symptoms(self, pre):
        """ Set the infection status of a species from the worms, and change the symptoms of those whose status changed """
        sm = self.sim.symptommanager
        alive = self.sim.people.alive.uids
        new = self.infection_status(alive, pre)
        status = self.sp(pre, 'infection_status')
        old = status[alive]
        # TLO bug (kept to match TLO): 'schisto_low' is shared by both species, and a change in one species removes it (and a cure removes all five symptoms) whatever the other species' status; fix: per-species symptoms
        sm.change_symptom(alive[(new == 0) & (old != 0)], SYMPTOMS, '-', self)
        changed = (new != old) & (new != 0)
        names = {1: 'schisto_low', 2: f'ss_{pre}_moderate', 3: f'ss_{pre}_heavy'}
        for k, s in names.items():
            sm.change_symptom(alive[changed & (old == k)], s, '-', self)
        for k, s in names.items():
            sm.change_symptom(alive[changed & (new == k)], s, '+', self)
        status[alive] = new
        return

    def daly_values(self, uids):
        """ The largest disability weight of the symptoms this module causes in each person """
        sm = self.sim.symptommanager
        out = np.zeros(len(uids))
        for s, w in self.disability_weights.items():
            out = np.maximum(out, sm.caused_by(uids, s, self) * w)
        return out

    def report_daly_values(self):
        return self.daly_values(self.sim.people.alive.uids)

    def do_effect_of_treatment(self, uids, mda=False):
        """ Praziquantel kills a share of each species' adult worms """
        self.ss_date_last_pzq_treatment[uids] = self.day
        if mda:
            np.add.at(self.ss_MDA_treatment_counter.raw, uids, 1)
        for pre in SPECIES.values():
            burden = self.sp(pre, 'aggregate_worm_burden')
            burden[uids] = np.round(np.clip(burden[uids] * (1 - self.pars[f'{pre}_PZQ_efficacy']), 0, None)).astype(int)
            self.update_infection_symptoms(pre)
        return

    # --- Events

    def step(self):
        self.run_queued()
        return

    def infection(self, pre):
        """ TLO's `SchistoInfectionWormBurdenEvent`: new juvenile worms from the district's reservoir, fewer for those with many worms already """
        p = self.pars
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        dist = self.sim.demography.district_of_residence[alive]
        burden = self.sp(pre, 'aggregate_worm_burden')[alive]
        group = np.select([age <= p.psac_max_age, age <= p.sac_max_age, age <= p.adults_max_age], [0, 1, 2], -1) # PSAC (from 0), SAC, Adults
        group[age < 0] = -1
        beta = np.append([p[f'{pre}_beta_PSAC'], p[f'{pre}_beta_SAC'], p[f'{pre}_beta_Adults']], 0.0)[group]
        n = np.bincount(dist, minlength=len(self.districts))
        reservoir = np.divide(np.bincount(dist, weights=burden * beta, minlength=len(self.districts)), n, out=np.zeros(len(n)), where=n > 0)
        prevalence = min(max((burden > 0).mean(), p.prevalence_lower_bound), p.prevalence_upper_bound)
        scale = min(1.0, (prevalence / max(p[f'{pre}_baseline_prevalence'], p.minimum_baseline_prevalence)) ** p.background_gamma)
        reservoir *= 1.0 + p.background_rel * scale
        self._lam = reservoir[dist] * p[f'{pre}_R0'] * self.sp(pre, 'harbouring_rate')[alive] * beta * self.sp(pre, 'susceptibility')[alive]
        worms = self.rng_worms.rvs(alive)
        established = self.rng.rvs(alive) < np.exp(burden * -p[f'{pre}_worms_fecundity'])
        new = alive[(worms > 0) & established]
        self.sp(pre, 'juvenile_worm_burden')[new] = worms[(worms > 0) & established]
        self.sp(pre, 'juvenile_worm_infection_date')[new] = self.day
        return

    def mature_juvenile_worms(self):
        """ TLO's `SchistoMatureJuvenileWormsEvent`: juvenile worms become adults (all of them, if any were infected long enough ago) """
        n = self.sim.people.uid.len_used
        since = self.days_from_now(months=-int(self.pars.worm_maturation_period_months))
        for pre in SPECIES.values():
            date = self.sp(pre, 'juvenile_worm_infection_date').raw
            if (date[:n] <= since).any():
                juvenile, adult = self.sp(pre, 'juvenile_worm_burden').raw, self.sp(pre, 'aggregate_worm_burden').raw
                adult[:n] += juvenile[:n]
                juvenile[:n] = 0
                date[:n] = np.nan
                self.update_infection_symptoms(pre)
        return

    def worm_death(self):
        """ TLO's `SchistoWormDeathEvent`: a share of adult worms dies, by the species' lifespan """
        n = self.sim.people.uid.len_used
        for pre in SPECIES.values():
            adult = self.sp(pre, 'aggregate_worm_burden').raw
            adult[:n] = np.round(np.clip(adult[:n] * (1 - 1 / self.pars[f'{pre}_worm_lifespan']), 0, None)).astype(int)
            self.update_infection_symptoms(pre)
        return

    def wash_scale_up(self):
        """ TLO's `SchistoWashScaleUp`: WASH for everyone (or no more improvement) in the scenarios, and less susceptibility with new sanitation """
        p = self.pars
        ls = self.sim.lifestyle
        n = self.sim.people.uid.len_used
        if p.scaleup_WASH == 'scaleup' and self.date.year == p.scaleup_WASH_start_year:
            for name in ['li_unimproved_sanitation', 'li_no_clean_drinking_water', 'li_no_access_handwashing']:
                ls[name].raw[:n] = False
            for name in ['li_date_acquire_improved_sanitation', 'li_date_acquire_access_handwashing', 'li_date_acquire_clean_drinking_water']:
                ls[name].raw[:n] = self.day
        if p.scaleup_WASH == 'pause' and self.date.year >= p.scaleup_WASH_start_year:
            ls.pars.r_improved_sanitation = ls.pars.r_clean_drinking_water = ls.pars.r_access_handwashing = 0
        everyone = ss.uids(np.arange(n))
        recent = ls.li_date_acquire_improved_sanitation.raw[:n] >= self.days_from_now(years=-int(p.recent_sanitation_window_years))
        for pre in SPECIES.values():
            # TLO bug (kept to match TLO): selects people still without sanitation who recently got it, and Lifestyle never sets the date, so no one; fix: ~li_unimproved_sanitation, and set the date in Lifestyle
            cand = everyone[(self.sp(pre, 'susceptibility').raw[:n] == 1) & ls.li_unimproved_sanitation.raw[:n] & recent]
            k = int(p.rr_WASH * len(cand))
            if k > 0:
                self.sp(pre, 'susceptibility')[cand[np.argsort(self.rng.rvs(cand))[:k]]] = 0
        return

    def mda(self, district, coverage):
        """ TLO's `SchistoMDAEvent`: who in a district gets praziquantel in an MDA, by age-group coverage, all seen in one HSI """
        alive = self.sim.people.alive.uids
        dem = self.sim.demography
        here = alive[dem.district_of_residence[alive] == dem.district_of_residence.code(district)]
        age = dem.age_years[here]
        chosen = []
        for group, cov in coverage.items():
            lo, hi = self.age_groups[group]
            eligible = here[(age >= lo) & (age <= hi)]
            chosen.append(eligible[self.rng.rvs(eligible) < cov])
        chosen = np.concatenate(chosen)
        if len(chosen):
            self.mda_hsi.add_batch(chosen, [g for g, c in coverage.items() if c != 0])
        return

    # --- Care

    def recently_treated(self, uids):
        """ Whether praziquantel given recently (including by MDA) rules out another test """
        return self.day < self.ss_date_last_pzq_treatment[uids] + self.pars.minimum_days_between_treatment_and_retesting # False if never treated (NaN)

    def do_at_generic_first_appt(self, uids, hsi):
        """ Referral for testing, with some probability, of those with heavy-infection symptoms, unless already on the pathway or recently treated """
        sm = self.sim.symptommanager
        has = (sm.has(uids, 'ss_sm_heavy') | sm.has(uids, 'ss_sh_heavy')) & ~self.ss_diagnostic_pathway_pending[uids] & ~self.recently_treated(uids)
        uids = uids[has]
        uids = uids[self.rng_referral.rvs(uids) < self.pars.prob_referral_for_schisto_testing]
        self.ss_diagnostic_pathway_pending[uids] = True
        self.sim.healthsystem.schedule(self.test_hsi, uids, topen=self.day, priority=0)

    def praziquantel_dose(self, uids):
        p = self.pars
        age = self.sim.demography.age_years[uids]
        return np.select([age <= p.psac_max_age, (age >= p.sac_min_age) & (age <= p.sac_max_age)],
                         [20 * p.avg_weight_psac_kg, 40 * p.avg_weight_sac_kg], 40 * p.avg_weight_adult_kg).astype(int)

    # --- Logging

    def log_person_days(self):
        """ TLO's `SchistoPersonDaysLoggingEvent`: the people with each intensity of each species today, by age group and district """
        alive = self.sim.people.alive.uids
        dem = self.sim.demography
        age = dem.age_years[alive]
        group = np.where(age < len(self.age_group_of), self.age_group_of[np.minimum(age, len(self.age_group_of) - 1)], -1)
        dist = dem.district_of_residence[alive]
        n_d = len(self.districts)
        for i, pre in enumerate(SPECIES.values()):
            status = self.sp(pre, 'infection_status')[alive]
            ok = (status > 0) & (group >= 0)
            idx = (group[ok] * len(LEVELS) + status[ok] - 1) * n_d + dist[ok]
            self.person_days[i] += np.bincount(idx, minlength=self.person_days[i].size).reshape(self.person_days[i].shape)
        return

    def frame(self):
        """ The properties TLO's yearly logs group, for everyone ever (TLO's dataframe, without its empty rows) """
        n = self.sim.people.uid.len_used
        dem, ls = self.sim.demography, self.sim.lifestyle
        cat = lambda arr, cats: pd.Categorical.from_codes(arr.raw[:n], categories=cats)
        df = pd.DataFrame({'is_alive': self.sim.people.alive.raw[:n], 'age_years': dem.age_years.raw[:n],
                           'district_of_residence': cat(dem.district_of_residence, self.districts),
                           'ss_MDA_treatment_counter': self.ss_MDA_treatment_counter.raw[:n]})
        for pre in SPECIES.values():
            df[f'ss_{pre}_infection_status'] = cat(self.sp(pre, 'infection_status'), STATUSES)
        for name in ['li_unimproved_sanitation', 'li_no_access_handwashing', 'li_no_clean_drinking_water']:
            df[name] = ls[name].raw[:n]
        return df

    def log_yearly(self):
        """ TLO's `SchistoLoggingEvent`, written with pandas as TLO's (its keys depend on the groups present) """
        df = self.frame()
        mapper = {a: AGE_GROUPS[g] for a, g in enumerate(self.age_group_of) if g >= 0}
        for spec, pre in SPECIES.items():
            age_grp = df.loc[df.is_alive, 'age_years'].map(mapper)
            data = df.query('is_alive').groupby(by=[df[f'ss_{pre}_infection_status'], df['district_of_residence'], age_grp], observed=False).size()
            data.index.rename('infection_status', level=0, inplace=True)
            logger.info(key=f'infection_status_{spec}', data=flatten_index(data), description='Counts of infection status with this species by age-group and district.')
        logger.info(key='schisto_mda_episodes', data={'mda_episodes': df.ss_MDA_treatment_counter.sum()}, description='Counts of mda occurring in timeperiod')
        by_district = df.groupby('district_of_residence', observed=False).agg({'ss_MDA_treatment_counter': 'sum'})
        logger.info(key='schisto_mda_episodes_by_district', data={'mda_episodes_district': by_district.to_dict()}, description='Counts of mda occurring in timeperiod by district')
        self.ss_MDA_treatment_counter.raw[:] = 0
        index = pd.MultiIndex.from_product([list(SPECIES), AGE_GROUPS, LEVELS, self.districts], names=['species', 'age_group', 'infection_level', 'district'])
        days = pd.Series(self.person_days.ravel(), index=index).sort_index()
        logger.info(key='Schisto_person_days_infected', data=flatten_index(days), description='Counts of person-days infected by species')
        self.person_days[:] = 0

        age_grp = df['age_years'].map(mapper)
        alive = df.is_alive
        any_inf = (df.ss_sm_infection_status != 'Non-infected') | (df.ss_sh_infection_status != 'Non-infected')
        heavy = (df.ss_sm_infection_status == 'Heavy-infection') | (df.ss_sh_infection_status == 'Heavy-infection')
        for key, name, mask, desc in [('number_infected_any_species', 'number_infected', alive & any_inf, 'Counts of infection status by age-group and district.'),
                                      ('number_heavy_infected_any_species', 'number_heavy_infected', alive & heavy, 'Counts of heavy infection status by age-group and district.'),
                                      ('number_in_subgroup', 'number_alive', alive, 'Counts of infection status with this species by age-group and district.')]:
            counts = df[mask].groupby(by=['district_of_residence', age_grp], observed=False).size()
            counts.index.rename(['district_of_residence', 'age_group'], inplace=True)
            logger.info(key=key, description=desc, data={name: flatten_index(counts)})

        n_alive = alive.sum()
        wash = {k: (df[f'li_{c}'] & alive).sum() / n_alive if n_alive else 0 for k, c in
                [('unimproved_sanitation', 'unimproved_sanitation'), ('no_access_handwashing', 'no_access_handwashing'), ('no_clean_drinking_water', 'no_clean_drinking_water')]}
        logger.info(key='Schisto_wash_properties', data=wash, description='Proportion of population with each wash-related property')
        n_by_district = alive.groupby(df.district_of_residence, observed=False).sum()
        share = lambda col: ((df[col] & alive).groupby(df.district_of_residence, observed=False).sum() / n_by_district).fillna(0).to_dict()
        logger.info(key='Schisto_wash_properties_by_district', description='Proportion of population with each wash-related property by district',
                    data={f'{k}_district': share(f'li_{k}') for k in ['unimproved_sanitation', 'no_access_handwashing', 'no_clean_drinking_water']})
        return

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        # TLO bug (kept to match TLO): 'High-infection' isn't a category, so only low infection is counted; fix: count every infection
        return {f'number_with_any_infection_with_{species}': self.count_by_sex_and_age(self.sp(pre, 'infection_status')[alive] == self.sp(pre, 'infection_status').code('Low-infection'))
                for species, pre in SPECIES.items()}


class HSI_Schisto_TestingFollowingSymptoms(HSI):
    """ A test (urine filtration if there are haematobium symptoms, else Kato-Katz), then treatment if positive, or one more try if the test wasn't available """
    TREATMENT_ID = 'Schisto_Test'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'LabParasit': 1}]

    def apply(self, uids, info):
        m = self.module
        sm = self.sim.symptommanager
        hs = self.hs
        blank = np.zeros(len(uids), dtype=bool) # No lab appointment if the test didn't happen
        for rnd in first_of_each(uids):
            idx = np.flatnonzero(rnd)
            u, n = uids[rnd], info[rnd]
            m.ss_diagnostic_pathway_pending[u] = False
            recent = m.recently_treated(u) # MDA or another treatment may have happened while this test was queued
            blank[idx[recent]] = True
            idx, u, n = idx[~recent], u[~recent], n[~recent]
            uf = sm.has(u, 'ss_sh_moderate') | sm.has(u, 'ss_sh_heavy')
            sh, smans = m.ss_sh_infection_status[u], m.ss_sm_infection_status[u]
            names = np.where(uf, np.array(['UF_schisto_test_noWB', 'UF_schisto_test_lowWB', 'UF_schisto_test_moderateWB', 'UF_schisto_test_heavyWB'])[sh],
                             np.array(['KK_schisto_test_lowWB', 'KK_schisto_test_lowWB', 'KK_schisto_test_moderateWB', 'KK_schisto_test_heavyWB'])[smans])
            positive, done = np.zeros(len(u), dtype=bool), np.zeros(len(u), dtype=bool)
            for name in np.unique(names):
                rows = names == name
                result, tried = self.run_dx_test(name, u[rows], report_dxtest_tried=True)
                positive[rows], done[rows] = result.astype(bool), tried[f'{name}_0']
            self.add_equipment(u[done], {'Ordinary Microscope'})
            positive &= done
            under5 = m.sim.demography.age_years[u[positive]] <= 5
            m.ss_diagnostic_pathway_pending[u[positive]] = True
            hs.schedule(m.treatment_hsi, u[positive], topen=m.day, priority=0, footprint=np.where(under5, 0, 1))
            blank[idx[~done]] = True
            again = ~done & (n == 0) # Once more, after a delay
            m.ss_diagnostic_pathway_pending[u[again]] = True
            hs.schedule(self, u[again], topen=m.day + m.rng_delay.rvs(u[again]).astype(int), priority=0, info=n[again] + 1)
        return blank

    def never_ran(self, uids, info):
        self.module.ss_diagnostic_pathway_pending[uids] = False


class HSI_Schisto_TreatmentFollowingDiagnosis(HSI):
    """ Praziquantel, at a dose by age (unless given recently, e.g. by MDA while this was queued) """
    TREATMENT_ID = 'Schisto_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}, {'Over5OPD': 1}] # By age (5 or under) when scheduled

    def apply(self, uids, info):
        m = self.module
        blank = np.zeros(len(uids), dtype=bool)
        for rnd in first_of_each(uids):
            u = uids[rnd]
            m.ss_diagnostic_pathway_pending[u] = False
            recent = m.recently_treated(u)
            blank[np.flatnonzero(rnd)[recent]] = True
            u = u[~recent]
            dose = m.praziquantel_dose(u)
            for d in np.unique(dose):
                got = u[dose == d][self.get_consumables(u[dose == d], {m.item_code_for_praziquantel: int(d)})]
                m.do_effect_of_treatment(got, mda=False)
        return blank

    def never_ran(self, uids, info):
        self.module.ss_diagnostic_pathway_pending[uids] = False


class HSI_Schisto_MDA(HSI):
    """
    Praziquantel for everyone reached by an MDA in a district, as one HSI for the first of them (if they die first,
    no one gets it, as in TLO); its footprint is half an appointment per person still alive
    """
    TREATMENT_ID = 'Schisto_MDA'
    FACILITY_LEVEL = '0'

    def __init__(self, module):
        super().__init__(module)
        self.FOOTPRINTS = [] # One per batch, as each has its own size
        self.batches = []

    def add_batch(self, uids, age_groups):
        b = len(self.batches)
        self.batches.append((ss.uids(uids), age_groups))
        self.FOOTPRINTS.append({'ConWithDCSA': len(uids) * 0.5})
        self.hs.schedule(self, uids[:1], topen=self.module.day, tclose=self.module.days_from_now(months=int(self.module.pars.mda_appointment_window_months)),
                         priority=2, footprint=b, info=b)

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        for uid, b in zip(uids, info):
            beneficiaries, groups = self.batches[b]
            alive = beneficiaries[m.sim.people.alive[beneficiaries]]
            weight = p.avg_weight_adult_kg if 'Adults' in groups else p.avg_weight_sac_kg # The average dose for all
            if self.get_consumables(ss.uids([uid]), optional_item_codes={m.item_code_for_praziquantel_MDA: 40 * weight * len(alive)})[0]: # Optional, so always given
                m.do_effect_of_treatment(alive, mda=True)
            self.FOOTPRINTS[b] = {'ConWithDCSA': len(alive) * 0.5}
        return
