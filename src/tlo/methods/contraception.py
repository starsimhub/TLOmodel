"""
Contraception: the methods women use, starting, stopping and switching each month, family planning appointments,
and pregnancy, by failure of a method or without one (as TLO's `tlo.methods.contraception`). A new pregnancy goes on
to Labour (its date of labour) and PregnancySupervisor; for the first nine months, before those pregnancies come to
term, births happen directly at the rates in WPP's data.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import AGE_RANGES, read_pars, resources
from tlo.methods.pregnancy_helper_functions import MaternalHSI, MaternalModule, equipment, pick, randint

__all__ = ['Contraception']

logger = logging.getLogger('tlo.methods.contraception')
logger.setLevel(logging.INFO)

METHODS = sorted({'not_using', 'pill', 'IUD', 'injections', 'implant', 'male_condom', 'female_sterilization', 'other_modern',
                  'periodic_abstinence', 'withdrawal', 'other_traditional'})
WITH_ITEMS = {'pill', 'IUD', 'injections', 'implant', 'female_sterilization'} # Started with the 'co_initiation' items too
SWITCH_TO_HSI = {'male_condom', 'injections', 'other_modern', 'IUD', 'pill', 'female_sterilization', 'implant'} # Need an appointment to start
MAINTAIN_HSI = sorted(SWITCH_TO_HSI - {'female_sterilization'}) # Need appointments to continue (TLO's sorted order)
USING = [m for m in METHODS if m != 'not_using']
NOT_USING = METHODS.index('not_using')


def monthly(p_annual, months=1):
    return 1.0 - (1.0 - p_annual) ** (months / 12.0)


class Contraception(MaternalModule):
    """
    The contraceptive each woman of 15-49 uses, and her pregnancies

    Args:
        use_healthsystem (bool): whether starting, switching or continuing some methods needs a family planning appointment
        run_update_contraceptive (bool): whether methods change at all
    """
    INIT_DEPENDENCIES = {'Demography'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthSystem'}
    ADDITIONAL_DEPENDENCIES = {'Hiv', 'Labour'}
    def __init__(self, name='contraception', path=resources, use_healthsystem=True, run_update_contraceptive=True, **kwargs):
        super().__init__(name=name)
        d = path / 'contraception'
        self.define_pars(**read_pars(d / 'ResourceFile_ContraceptionParams.csv'))
        self.update_pars(**kwargs)
        self.tables = {f: pd.read_csv(d / 'ResourceFile_Contraception' / f'{f}.csv') for f in
                       ['Method_Use_In_2010', 'Pregnancy_NotUsing_In_2010', 'Pregnancy_NotUsing_HIVeffect', 'Failure_ByMethod', 'Initiation_ByAge',
                        'Initiation_ByMethod', 'Interventions_Pop', 'Interventions_PPFP', 'Initiation_AfterBirth', 'Discontinuation_ByMethod',
                        'Discontinuation_ByAge', 'Prob_Switch_From', 'Prob_Switch_From_And_To']}
        self.asfr = pd.read_csv(path / 'demography' / 'ResourceFile_ASFR_WPP.csv')
        self.use_healthsystem = use_healthsystem
        self.run_update_contraceptive = run_update_contraceptive
        self.define_states(
            ss.CatArr('co_contraception', METHODS, default='not_using'),
            ss.BoolArr('is_pregnant'),
            ss.FloatArr('date_of_last_pregnancy', label='Day the latest pregnancy began'),
            ss.BoolArr('co_unintended_preg'),
            ss.FloatArr('co_date_of_last_fp_appt', label='Day of the latest family planning appointment'),
        )
        self.rng = ss.random(name='contraception')
        self.rng2 = ss.random(name='contraception_hsi_dates')
        self.women_ids_sterilized_below30 = set()
        self.direct = False # True while making TLO's direct births (see direct_birth())
        self.fp_hsi = HSI_Contraception_FamilyPlanningAppt(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        self.process_params()
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        age = d.age_years[alive]
        women = alive[self.sim.people.female[alive] & (age >= p.min_age_contraception) & (age <= p.max_age_contraception - 1)]
        method = pick(self.u(women), self.initial_method_use[d.age_years[women] - 15])
        self.co_contraception[women] = method
        needs = women[np.isin(self.co_contraception[women], [self.co_contraception.code(m) for m in MAINTAIN_HSI])]
        gap = np.array(p.days_between_appts_for_maintenance)[[MAINTAIN_HSI.index(m) for m in self.co_contraception.labels(needs)]]
        self.co_date_of_last_fp_appt[needs] = -gap + randint(self.u(needs), 0, gap - 1) # TLO's random_date(today - gap, today - 1 day)

        self.regular(self.logging_event, months=1)
        self.regular(self.poll, months=int(p.polling_frequency_months))
        if self.use_healthsystem:
            self.cons_codes = self.get_item_code_for_each_contraceptive()
        self.schedule_births_for_first_9_months()
        if p.use_interventions:
            self.regular(self.start_interventions, years=1000, start=pd.Timestamp(p.interventions_start_date))
            logger.info(key='interventions_start_date', data={'date_co_interv_implemented': pd.Timestamp(p.interventions_start_date)},
                        description='The date when parameters are updated to enable the FP interventions.')
        return

    def process_params(self):
        """ The monthly probabilities of starting, stopping, switching and pregnancy, by age and method (TLO's `process_params()`) """
        p, t = self.pars, self.tables
        self.code = np.array([METHODS.index(m) for m in USING])
        ages = np.arange(p.min_age_contraception, p.max_age_contraception)
        by_range = lambda values: np.array([dict(zip(p.age_ranges, values))[AGE_RANGES[min(a // 5, 20)]] for a in ages])
        use = t['Method_Use_In_2010'].set_index('age')[METHODS]
        self.initial_method_use = (use.div(use.sum(axis=1), axis=0)).values # [age - 15, method], in METHODS order
        n_f = lambda lo: self.sim.demography.pop_2010.query('Sex == "F" and Age >= @lo and Age <= 49').Count.sum()
        self.ratio_30_49 = n_f(30) / n_f(15)

        def avoid_sterilization_below30(probs, methods=METHODS):
            """ Probabilities over methods: none of sterilization below 30, more above to keep the total """
            below = probs.copy()
            below['female_sterilization'] = 0.0
            plus = probs.copy()
            plus['female_sterilization'] = probs['female_sterilization'] / self.ratio_30_49
            return (below / below.sum())[methods].values, (plus / plus.sum())[methods].values

        below, plus = avoid_sterilization_below30(t['Initiation_ByMethod'].loc[0], USING)
        self.p_start_base = np.where((ages < p.sterilization_age_limit)[:, None], below[None, :], plus[None, :]) # [age - 15, USING]
        self.p_start_base = self.p_start_base * (1.0 + t['Initiation_ByAge'].set_index('age').r_init1_age.loc[ages].values)[:, None]
        self.age_mod = by_range(p.age_modification_factors)
        self.p_stop_base = t['Discontinuation_ByMethod'].loc[0][USING].values[None, :] * (1.0 + t['Discontinuation_ByAge'].set_index('age').r_discont_age.loc[ages].values)[:, None]
        self.p_switch_from = t['Prob_Switch_From'].loc[0][USING].values
        m = t['Prob_Switch_From_And_To'].set_index('switchfrom').transpose() # Rows: the new method; columns: the old
        m = m.reindex(index=USING, columns=USING, fill_value=0.0)
        below = m.copy()
        below.loc['female_sterilization'] = 0.0
        below = below / below.sum(axis=0).replace(0, 1)
        fs = m.loc['female_sterilization'] / self.ratio_30_49
        plus = m.drop('female_sterilization')
        plus = plus / plus.sum(axis=0).replace(0, 1) * (1 - fs)
        plus.loc['female_sterilization'] = fs
        self.p_switch_to = [below.loc[USING].values.T, plus.loc[USING].values.T] # [old, new], below 30 and 30+
        self.p_after_birth = avoid_sterilization_below30(t['Initiation_AfterBirth'].loc[0])
        scale = by_range(p.scaling_factor_on_monthly_risk_of_pregnancy)
        not_using = monthly(t['Pregnancy_NotUsing_In_2010'].set_index('age').AnnualProb.loc[ages].values)
        hiv = not_using * t['Pregnancy_NotUsing_HIVeffect'].set_index('age_').RR_pregnancy.loc[ages].values
        self.p_preg_not_using = np.column_stack([not_using, hiv]) * scale[:, None] # [age - 15, HIV-positive]
        fail = np.tile(t['Failure_ByMethod'].loc[0][USING].values, (len(ages), 1))
        fail[ages < 25] *= p.rr_fail_under25
        self.p_preg_using = fail * scale[:, None] # [age - 15, USING]

    def start_interventions(self):
        """ The start of the family planning interventions, for the population (Pop) and after birth (PPFP) """
        pop, ppfp = [self.tables[f'Interventions_{k}'].loc[0] for k in ('Pop', 'PPFP')]
        self.p_start_base = self.p_start_base * pop[USING].values
        using = [i for i, m in enumerate(METHODS) if m != 'not_using']
        after = []
        for probs in self.p_after_birth:
            new = np.zeros(len(METHODS))
            new[using] = probs[using] * ppfp[[METHODS[i] for i in using]].values
            new[NOT_USING] = 1 - new.sum()
            after.append(new)
        self.p_after_birth = tuple(after)

    def trends(self, year):
        """ The effect of the year on starting and stopping, by age (TLO's `time_age_trend_in_initiation()` and `..._stopping()`) """
        p = self.pars
        pre = min(p.transition_year - p.reference_year, year - p.reference_year)
        post = year - p.transition_year
        start = np.exp(p.initiation_trend_rate_pre_transition * pre) * max(1.0, np.exp(p.initiation_trend_rate_post_transition * post)) / self.age_mod
        stop = np.exp(p.discontinuation_trend_rate_pre_transition * pre) * min(1.0, np.exp(p.discontinuation_trend_rate_post_transition * post)) * self.age_mod
        return start, stop

    def get_item_code_for_each_contraceptive(self):
        code = self.sim.healthsystem.get_item_code_from_item_name
        items = lambda d: {code(k): v for k, v in d.items()}
        gloves = 'Glove disposable powdered latex medium_100_CMST'
        povidone = 'Povidone iodine, solution, 10 %, 5 ml per injection'
        gauze = 'Gauze, swabs 8-ply 10cm x 10cm_100_CMST'
        lido = 'Lidocaine HCl (in dextrose 7.5%), ampoule 2 ml'
        return dict(
            pill=items({'Levonorgestrel 0.15 mg + Ethinyl estradiol 30 mcg (Microgynon), cycle': 21 * 3.75}),
            male_condom=items({'Condom, male': 30}),
            other_modern=items({'Female Condom_Each_CMST': 30}),
            IUD=items({gloves: 2, 'IUD, Copper T-380A': 1}),
            injections=items({'Depot-Medroxyprogesterone Acetate 150 mg - 3 monthly': 1, gloves: 1, 'Water for injection, 10ml_Each_CMST': 1, povidone: 5, gauze: 1}),
            implant=items({gloves: 3, lido: 2, povidone: 1 * 5, 'Syringe, needle + swab': 2, 'Trocar': 1, 'Needle suture intestinal round bodied ½ circle trocar_6_CMST': 1,
                           'Jadelle (implant), box of 2_CMST': 1, gauze: 1}),
            female_sterilization=items({lido: 1, 'Atropine sulphate  600 micrograms/ml, 1ml_each_CMST': 0.5, 'Diazepam, injection, 5 mg/ml, in 2 ml ampoule': 1,
                                        'Syringe, autodestruct, 5ml, disposable, hypoluer with 21g needle_each_CMST': 3, gauze: 2,
                                        'Needle, suture, assorted sizes, round body': 3, 'Suture, catgut, chromic, 0, 150 cm': 3,
                                        'Tape, adhesive, 2.5 cm wide, zinc oxide, 5 m roll': 125, "Glove surgeon's size 7 sterile_2_CMST": 2,
                                        'Paracetamol, tablet, 500 mg': 8 * 500, povidone: 2 * 5, 'Cotton wool, 500g_1_CMST': 100}),
            co_initiation=items({'Pregnancy slide test kit_100_CMST': 1}))

    def schedule_births_for_first_9_months(self):
        """ Births in the first nine months at WPP's age-specific rates, as TLO's DirectBirth (no one is pregnant at the start) """
        asfr = self.asfr[self.asfr.Variant.isin(['WPP_Estimates', 'WPP_Medium variant'])]
        period = asfr.Period.str.split('-', expand=True).astype(int)
        year = self.date.year
        rows = (period[0] <= year) & (year <= period[1])
        risk = dict(zip(asfr.Age_Grp[rows], monthly(asfr.asfr[rows], 9)))
        prob = np.array([risk.get(a, 0.0) for a in AGE_RANGES])
        alive = self.sim.people.alive.uids
        women = alive[self.sim.people.female[alive] & ~self.is_pregnant[alive] & (alive != 0)]
        mothers = women[self.u(women) < prob[self.sim.demography.age_range[women]]]
        span = self.days_from_now(months=9)
        self.schedule(randint(self.u(mothers), 0, span), self.direct_birth, mothers)

    def direct_birth(self, uids):
        """ TLO's DirectBirth: a birth that skips pregnancy (its mother_id is the mother's, negated) """
        self.direct = True
        children = self.sim.do_births(uids)
        self.direct = False

    def on_birth(self, mothers, children):
        if not self.direct:
            self.end_pregnancy(mothers)

    def end_pregnancy(self, uids):
        """ The end of a pregnancy, and perhaps a contraceptive after it """
        self.is_pregnant[uids] = False
        age = self.sim.demography.age_years[uids]
        u = self.u(uids)
        new = np.where(age < 30, pick(u, self.p_after_birth[0]), pick(u, self.p_after_birth[1]))
        self.schedule_batch_of_contraceptive_changes(uids, np.full(len(uids), NOT_USING), new)

    def schedule_batch_of_contraceptive_changes(self, uids, old, new):
        """ Make changes of method now, or by a family planning appointment where the new method needs one (TLO's function of the same name) """
        p = self.pars
        uids, old, new = ss.uids(uids), np.asarray(old), np.asarray(new)
        if not len(uids):
            return
        age = self.sim.demography.age_years[uids]
        self.women_ids_sterilized_below30.update(uids[(new == METHODS.index('female_sterilization')) & (age < 30)].tolist())
        switch = old != new
        to_hsi = np.isin(new, [METHODS.index(m) for m in SWITCH_TO_HSI])
        maintain = np.isin(new, [METHODS.index(m) for m in MAINTAIN_HSI])
        reqs = np.where(switch, to_hsi, maintain)
        gap = np.array(p.days_between_appts_for_maintenance)[[MAINTAIN_HSI.index(METHODS[m]) if METHODS[m] in MAINTAIN_HSI else 0 for m in old]]
        last = self.co_date_of_last_fp_appt[uids]
        due = np.isnan(last) | (self.day - last >= gap)
        appt = self.use_healthsystem & reqs & (switch | due)
        hsi = self.fp_hsi
        a = uids[appt]
        topen = self.day + randint(self.u(a, self.rng2), 0, p.max_days_delay_between_decision_to_change_method_and_hsi_scheduled + 1)
        fp = np.array([hsi.footprint(METHODS[n], METHODS[o], 0) for n, o in zip(new[appt], old[appt])], dtype=int)
        info = new[appt] + 16 * fp # The new method and the footprint expected (see the HSI)
        for lvl in ['1a', '2']:
            at = np.isin(new[appt], [METHODS.index('implant'), METHODS.index('female_sterilization')]) == (lvl == '2')
            self.sim.healthsystem.schedule(hsi, a[at], topen=topen[at], priority=1, level=lvl, footprint=fp[at], info=info[at])
        now = ~appt & switch
        self.do_and_log_individual_contraception_change(uids[now], old[now], new[now])

    def do_and_log_individual_contraception_change(self, uids, old, new):
        self.co_contraception[uids] = new
        if logger.isEnabledFor(logging.INFO):
            age = self.sim.demography.age_years[uids]
            for i, u in enumerate(uids):
                logger.info(key='contraception_change', data={'woman_id': u, 'age_years': age[i], 'switch_from': METHODS[old[i]], 'switch_to': METHODS[new[i]]},
                            description='All changes in contraception use')

    # --- The monthly poll

    def women_15_49(self):
        p = self.pars
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        return alive[self.alive(alive) & self.sim.people.female[alive] & (age >= p.min_age_contraception) & (age <= p.max_age_contraception - 1)]

    def poll(self):
        """ TLO's monthly ContraceptionPoll: pregnancies, then changes of method """
        self.update_pregnancy()
        if self.run_update_contraceptive:
            self.update_contraceptive()

    def update_contraceptive(self):
        p = self.pars
        women = self.women_15_49()
        women = women[~self.is_pregnant[women]]
        method = self.co_contraception[women]
        using = women[(method != self.co_contraception.code('not_using')) & (method != self.co_contraception.code('female_sterilization'))]
        not_using = women[method == self.co_contraception.code('not_using')]
        start_trend, stop_trend = self.trends(self.date.year)
        d = self.sim.demography

        # Starting: not using -> a method
        a = d.age_years[not_using] - 15
        probs = self.p_start_base[a] * start_trend[a][:, None]
        probs = np.where(probs.sum(axis=1, keepdims=True) >= 1, probs / probs.sum(axis=1, keepdims=True), probs) # TLO's sample_outcome()
        idx = pick(self.u(not_using), np.column_stack([probs, 1 - probs.sum(axis=1)]))
        starts = idx < len(USING)
        self.schedule_batch_of_contraceptive_changes(not_using[starts], np.full(starts.sum(), NOT_USING), self.code[idx[starts]])

        # Stopping, switching or continuing
        a = d.age_years[using] - 15
        col = np.searchsorted(self.code, self.co_contraception[using])
        stop = self.p_stop_base[a, col] * stop_trend[a] > self.u(using)
        self.schedule_batch_of_contraceptive_changes(using[stop], self.co_contraception[using[stop]], np.full(stop.sum(), NOT_USING))
        rest, col = using[~stop], col[~stop]
        switch = self.p_switch_from[col] > self.u(rest)
        sw, keep = rest[switch], rest[~switch]
        old = self.co_contraception[sw]
        u = self.u(sw)
        below = d.age_years[sw] < 30
        new = np.empty(len(sw), dtype=int)
        for k, rows in enumerate([below, ~below]):
            new[rows] = self.code[pick(u[rows], self.p_switch_to[k][np.searchsorted(self.code, old[rows])])]
        order = np.r_[np.flatnonzero(below), np.flatnonzero(~below)] # TLO: those under 30 first
        self.schedule_batch_of_contraceptive_changes(sw[order], old[order], new[order])
        current = self.co_contraception[keep]
        self.schedule_batch_of_contraceptive_changes(keep, current, current)

        alive = self.sim.people.alive.uids
        old_women = alive[self.sim.people.female[alive] & (d.age_years[alive] > p.max_age_contraception - 1)]
        self.co_contraception[old_women] = 'not_using'

    def update_pregnancy(self):
        """ Pregnancies: by failure of a method, then for those using none """
        P = self.props
        women = self.women_15_49()
        ectopic = P['ps_ectopic_pregnancy']
        can = ~self.is_pregnant[women] & ~P['la_currently_in_labour'][women] & ~P['la_has_had_hysterectomy'][women] & ~P['la_is_postpartum'][women] \
            & ~np.isin(ectopic[women], ectopic.code(['not_ruptured', 'ruptured']))
        women = women[can]
        method = self.co_contraception[women]
        a = self.sim.demography.age_years[women] - 15
        on = (method != self.co_contraception.code('not_using')) & (method != self.co_contraception.code('female_sterilization'))
        w = women[on]
        fail = w[self.p_preg_using[a[on], np.searchsorted(self.code, method[on])] > self.u(w)]
        self.set_new_pregnancy(fail)
        none = method == self.co_contraception.code('not_using')
        w = women[none]
        hiv = P['hv_inf'][w].astype(int) if 'hv_inf' in P else np.zeros(len(w), dtype=int)
        self.set_new_pregnancy(w[self.p_preg_not_using[a[none], hiv] > self.u(w)])

    def set_new_pregnancy(self, uids):
        """ The start of a pregnancy (unintended if on a method), its date of labour, and the log """
        method = self.co_contraception[uids]
        unintended = method != self.co_contraception.code('not_using')
        self.co_contraception[uids] = 'not_using'
        self.is_pregnant[uids] = True
        self.date_of_last_pregnancy[uids] = self.day
        self.co_unintended_preg[uids] = unintended
        self.sim.labour.set_date_of_labour(uids)
        if logger.isEnabledFor(logging.INFO):
            age = self.sim.demography.age_years[uids]
            for i, u in enumerate(uids):
                logger.info(key='pregnancy', data={'woman_id': u, 'age_years': age[i], 'contraception': METHODS[method[i]], 'unintended': bool(unintended[i])},
                            description='pregnancy following the failure of contraceptive method')

    def logging_event(self):
        """ TLO's monthly ContraceptionLoggingEvent: women 15-49 by method, and by method and age range """
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        women = alive[self.sim.people.female[alive] & (age >= 15) & (age <= 49)]
        method = self.co_contraception[women]
        logger.info(key='contraception_use_summary', data=dict(zip(METHODS, np.bincount(method, minlength=len(METHODS)).tolist())),
                    description='Counts of women on each type of contraceptive at a point in time.')
        ranges = self.sim.demography.age_range[women]
        counts = np.zeros((len(METHODS), len(AGE_RANGES)), dtype=int)
        np.add.at(counts, (method, ranges), 1)
        logger.info(key='contraception_use_summary_by_age',
                    data={f'co_contraception={m}|age_range={r}': int(counts[i, j]) for i, m in enumerate(METHODS) for j, r in enumerate(AGE_RANGES)},
                    description='Counts of women, by age-range, on each type of contraceptive at a point in time.')

    def finalize(self):
        super().finalize()
        if self.women_ids_sterilized_below30:
            logger.info(key='women_ids_sterilized_below30', data={'ids': self.women_ids_sterilized_below30})


class HSI_Contraception_FamilyPlanningAppt(MaternalHSI):
    """
    A family planning appointment to start, continue or switch to a method (`info`: the new method, plus 16 times
    the footprint expected, plus 64 for each time it has been tried again after its consumables were unavailable)
    """
    TREATMENT_ID = 'Contraception_Routine'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'FamPlan': 1}, {'MinorSurg': 1}, {'PharmDispensing': 1}, {}]

    @staticmethod
    def footprint(new, current, runs):
        if runs > 0: # A repeat after consumables were unavailable
            return 3
        if new == 'female_sterilization':
            return 1
        if new != current or new in ('injections', 'IUD', 'implant'):
            return 0
        return 2 if new in ('male_condom', 'other_modern', 'pill') else 3

    def run(self, uids, info):
        m = self.module
        out = np.full(len(uids), -2) # Those dead or pregnant: the footprint scheduled
        go = m.alive(uids) & ~m.is_pregnant[uids]
        uids, info = uids[go], info[go]
        new_code, fp, runs = info % 16, (info // 16) % 4, info // 64
        current = m.co_contraception[uids].copy()
        m.co_date_of_last_fp_appt[uids] = m.day
        self.add_equipment(uids, {'Weighing scale', 'Height Pole (Stadiometer)', 'Blood pressure machine'})
        given = np.zeros(len(uids), dtype=bool)
        for code in np.unique(new_code):
            new = METHODS[code]
            for initiation in (False, True):
                starting = ~np.isin(current, [METHODS.index(x) for x in WITH_ITEMS]) & (new in WITH_ITEMS) # Also the 'co_initiation' items
                rows = (new_code == code) & (starting == initiation)
                if rows.any():
                    given[rows] = self.get_consumables(uids[rows], m.cons_codes[new], m.cons_codes['co_initiation'] if initiation else None)
        fs, iud = new_code == METHODS.index('female_sterilization'), new_code == METHODS.index('IUD')
        speculum = 'Cusco’s/ bivalved Speculum (small, medium, large)'
        self.add_equipment(uids[given & fs], equipment(self.hs, speculum, 'Lamp, Anglepoise', pkgs=['Minor Surgery']))
        self.add_equipment(uids[given & iud], {speculum, 'Sponge Holding Forceps'})
        effective = np.where(given, new_code, NOT_USING)
        change = current != effective
        m.do_and_log_individual_contraception_change(uids[change], current[change], effective[change])
        again = ~given & (runs < m.pars.max_number_of_runs_of_hsi_if_consumable_not_available)
        self.hs.schedule(self, uids[again], topen=m.day + 1, priority=1, level=self.level, footprint=fp[again], info=info[again] + 64)
        out[go] = [-1 if r > 0 else self.footprint(METHODS[n], METHODS[c], 0) for n, c, r in zip(new_code, current, runs)]
        return out

    def expected(self, info):
        return (info // 16) % 4

    def never_ran(self, uids, info):
        m = self.module
        m.do_and_log_individual_contraception_change(uids, m.co_contraception[uids].copy(), np.full(len(uids), NOT_USING))


class SimplifiedPregnancyAndLabour(MaternalModule):
    """ In place of Labour and the other maternal modules, to test or calibrate Contraception: each pregnancy ends after about nine months, with a live birth or not """
    INIT_DEPENDENCIES = {'Contraception'}
    ALTERNATIVE_TO = {'Labour'}

    def __init__(self, name='labour', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'contraception' / 'ResourceFile_Contraception', sheet='simplified_labour_parameters'))
        self.update_pars(**kwargs)
        self.define_states(ss.BoolArr('la_currently_in_labour'), ss.BoolArr('la_has_had_hysterectomy'), ss.BoolArr('la_is_postpartum'),
                           ss.CatArr('ps_ectopic_pregnancy', ['none', 'not_ruptured', 'ruptured']))
        self.rng = ss.random(name='simplified_labour')

    def set_date_of_labour(self, uids):
        """ The end of these pregnancies, within two weeks of nine months from now """
        live = self.chance(uids, self.pars.prob_live_birth)
        day = self.days_from_now(months=9) - 14 + randint(self.u(uids), 0, 28)
        self.schedule(day[live], self.sim.do_births, uids[live])
        self.schedule(day[~live], self.sim.contraception.end_pregnancy, uids[~live])


def get_medium_variant_asfr_from_wpp_resourcefile(dat, months_exposure):
    """ The chance of a birth in some months, as {year: {age range: probability}}, from WPP's table of age-specific fertility rates """
    dat = dat[dat.Variant.isin(['WPP_Estimates', 'WPP_Medium variant'])]
    start, end = [dat.Period.str.split('-').str[i].astype(int) for i in (0, 1)]
    prob = 1 - (1 - dat.asfr) ** (months_exposure / 12)
    return {year: dict(zip(dat.Age_Grp[rows], prob[rows])) for year in range(start.min(), end.max() + 1) for rows in [(start <= year) & (year <= end)]}
