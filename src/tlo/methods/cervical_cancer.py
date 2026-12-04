"""
Cervical cancer (as TLO's `tlo.methods.cervical_cancer`): persistent HPV, CIN1-3, then stages 1-4, with screening
(VIA, or Xpert from 2024), removal of CIN (cryotherapy, or thermoablation from 2024), vaginal bleeding leading to a
biopsy, treatment that can cure, and palliative care in stage 4.

HPV vaccination comes from EPI (`va_hpv`); HIV raises the risks and changes screening. HIV isn't ported yet, so
without an `hiv` module everyone is taken to be HIV-negative (as TLO with `DummyHivModule(hiv_prev=0)`).
"""
import numpy as np
import starsim as ss
from tlo import DAYS_IN_YEAR, logging

from tlo.methods.cancers import Cancer, CancerHSI, PalliativeCare
from tlo.lm import props_of
from tlo.core import Cause, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.epilepsy import tlo_rows
from tlo.methods.symptommanager import Symptom

__all__ = ['CervicalCancer']

logger = logging.getLogger('tlo.methods.cervical_cancer')
logger.setLevel(logging.INFO)

STAGES = ['none', 'hpv', 'cin1', 'cin2', 'cin3', 'stage1', 'stage2a', 'stage2b', 'stage3', 'stage4']
HPV_CIN = [1, 2, 3, 4] # Codes of hpv, cin1-3 (TLO's hpv_cin_options)
CANCER = [5, 6, 7, 8, 9] # Codes of stages 1-4 (TLO's hpv_stage_options)
RATES = dict(cin2='r_cin2_cin1', cin3='r_cin3_cin2', stage1='r_stage1_cin3', stage2a='r_stage2a_stage1', stage2b='r_stage2b_stage2a',
             stage3='r_stage3_stage2b', stage4='r_stage4_stage3')
SPECULUM = 'Cusco’s/ bivalved Speculum (small, medium, large)'


class CervicalCancer(Cancer):
    """ HPV and cervical cancer in women, polled every month """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Hiv', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'HealthSeekingBehaviour'}
    CAUSES_OF_DEATH = {'CervicalCancer': Cause('Cancer (Cervix)', 'Cervical cancer')}
    CAUSES_OF_DISABILITY = {'CervicalCancer': Cause('Cancer (Cervix)', 'Cervical cancer')}
    PREFIX = 'ce'
    STATUS = 'hpv_cc_status'
    STAGES = STAGES
    RESOURCE = 'ResourceFile_Cervical_Cancer'
    HAS_DATE_DEATH = False
    DALY_STAGES = ['stage1', 'stage2a', 'stage2b', 'stage3']
    DALY_CODES = ('stage_1_3_daly_wt', 'stage_1_3_treated_daly_wt', 'stage4_daly_wt')
    CAUSE = 'CervicalCancer'
    LOGGER = logger

    def __init__(self, name='cervicalcancer', path=resources, **kwargs):
        super().__init__(name, path, **kwargs)
        self.define_states(
            ss.CatArr('ce_stage_at_diagnosis', ['none', 'stage1', 'stage2a', 'stage2b', 'stage3', 'stage4'], default='none'),
            *[ss.FloatArr(f'ce_{x}') for x in ['date_cin_removal', 'cured_date_cc', 'date_last_screened', 'date_thermoabl', 'date_cryotherapy', 'date_via', 'date_xpert']],
            *[ss.BoolArr(f'ce_{x}') for x in ['ever_screened', 'ever_treated', 'cc_ever', 'ever_diagnosed', 'xpert_hpv_ever_pos', 'via_cin_ever_detected',
                                              'current_cc_diagnosed', 'biopsy']],
            ss.FloatArr('ti_death', label='Day of a scheduled death in stage 4'),
        )
        self.SYMPTOMS = [Symptom('vaginal_bleeding')]
        self.rng_death_day = ss.randint(0, int(self.pars.death_timing_spread_days), name='cervical_death_day')
        self.hsis = {cls.__name__: cls(self) for cls in [
            HSI_CervicalCancer_Screening_VIA, HSI_CervicalCancer_Screening_Xpert, HSI_CervicalCancer_Presentation_WithVaginalBleeding,
            HSI_CervicalCancer_CINRemoval_Cryotherapy, HSI_CervicalCancer_CINRemoval_Thermoablation, HSI_CervicalCancer_Biopsy,
            HSI_CervicalCancer_Treatment_Start, HSI_CervicalCancer_Treatment_PostTreatmentCheck, HSI_CervicalCancer_PalliativeCare]}
        self.palliative_care = self.hsis['HSI_CervicalCancer_PalliativeCare']
        self.selected_for_screening_last_month = {}
        return

    def hiv(self, prop, uids):
        """ An HIV property (False for everyone without the HIV module) """
        arr = props_of(self.sim).get(prop) # From Hiv, or its dummy
        return arr[uids] if arr is not None else np.zeros(len(uids), dtype=bool)

    def hiv_unsuppressed(self, uids):
        """ HIV that isn't virally suppressed (TLO: hv_art 'not', or 'on_not_vl_suppressed') """
        props = props_of(self.sim)
        if 'hv_art' not in props:
            return np.zeros(len(uids), dtype=bool)
        art = props['hv_art']
        # TLO bug (kept to match TLO): HIV's category is 'on_not_VL_suppressed', so 'on_not_vl_suppressed' matches nobody; fix: that spelling
        return props['hv_inf'][uids] & (art[uids] == art.code('not'))

    def va_hpv(self, uids):
        epi = self.sim.custom.get('epi')
        return epi.va_hpv[uids] if epi is not None else np.zeros(len(uids), dtype=int)

    def register_dx_tests(self, dx):
        p = self.pars
        dx.register_dx_test(
            biopsy_for_cervical_cancer=DxTest(property='ce_hpv_cc_status', sensitivity=p.sensitivity_of_biopsy_for_cervical_cancer, target_categories=STAGES[5:]),
            screening_with_xpert_for_cin_and_cervical_cancer=DxTest(property='ce_hpv_cc_status', sensitivity=p.sensitivity_of_xpert_for_hpv_cin_cc, target_categories=STAGES[1:]),
            screening_with_via_for_cin_and_cervical_cancer=DxTest(property='ce_hpv_cc_status', sensitivity=p.sensitivity_of_via_for_cin_cc, target_categories=STAGES[2:]))

    def init_population(self):
        """ Women over 15 start in a stage drawn by HIV status; no one starts with symptoms, diagnosed or treated """
        p = self.pars
        alive = self.sim.people.alive.uids
        age, female, hiv = self.sim.demography.age_years[alive], self.is_female(alive), self.hiv('hv_inf', alive)
        for women, probs in [(alive[(age > 15) & female & ~hiv], p.init_prev_cin_hpv_cc_stage_nhiv), (alive[(age >= 15) & female & hiv], p.init_prev_cin_hpv_cc_stage_hiv)]:
            self.status[women] = self.choose(women, probs)
        return

    def register_events(self):
        """ TLO's main polling event, then its logging event """
        self.regular(self.poll, months=int(self.pars.main_polling_frequency_months))
        self.regular(self.log_summary, months=1)

    def step(self):
        """ The deaths due today """
        dying = (self.ti_death == self.day).uids
        if len(dying):
            self.ti_death[dying] = np.nan
            self.sim.demography.do_death(dying[self.status[dying] == self.last_stage], 'CervicalCancer') # Only if still in stage 4 (and alive)
        return

    def poll(self):
        """ TLO's `CervicalCancerMainPollingEvent`: progression, reversion from CIN1, screening, vaginal bleeding, and deaths """
        p = self.pars
        alive = self.sim.people.alive.uids
        st = self.status
        female = self.is_female(alive)
        hiv_rr = np.where(self.hiv_unsuppressed(alive), p.rr_progress_cc_hiv, 1.0)
        age = self.sim.demography.age_years[alive]
        for i in reversed(range(1, len(STAGES))): # In reverse, so no one moves on more than one stage a poll
            stage = STAGES[i]
            prior = st[alive] == i - 1
            if stage == 'hpv':
                prob = (p.r_hpv * np.where(np.isin(self.va_hpv(alive), [1, 2]), p.rr_hpv_vaccinated, 1.0) * female
                        * np.where(age <= 15, 0.0, np.where(age > 50, p.rr_hpv_age50plus, 1.0)))
            elif stage == 'cin1':
                prob = p.r_cin1_hpv * ~self.ce_ever_treated[alive] # No progression for anyone ever treated
            else:
                prob = p[RATES[stage]]
            st[alive[self.rng.rvs(alive) < prob * prior * hiv_rr]] = i

        cin1 = alive[female & (st[alive] == 2)]
        st[cin1[self.rng.rvs(cin1) < p.prob_revert_from_cin1]] = 'none'
        never = alive[~self.ce_cc_ever[alive]]
        self.ce_cc_ever[never] = np.isin(st[never], CANCER) | self.ce_ever_treated[never]

        self.screen(alive[female])

        sm = self.sim.symptommanager
        without = alive[~sm.has(alive, 'vaginal_bleeding')]
        r, v = p.r_vaginal_bleeding_cc_stage1, p.p_vaginal_bleeding_if_no_cc
        # TLO bug (kept to match TLO, probably): 'hpv' isn't among the exhaustive conditions, so women with HPV alone never bleed; fix: v for 'hpv'
        prob = self.is_female(without) * self.by_stage(without, [v, 0.0, v, v, v, r, p.rr_vaginal_bleeding_cc_stage2a * r, p.rr_vaginal_bleeding_cc_stage2b * r,
                                                                  p.rr_vaginal_bleeding_cc_stage3 * r, p.rr_vaginal_bleeding_cc_stage4 * r])
        sm.change_symptom(without[self.rng.rvs(without) < prob], 'vaginal_bleeding', '+', self)

        last = alive[st[alive] == self.last_stage]
        dies = last[self.rng.rvs(last) < p.r_death_cervical_cancer]
        self.ti_death[dies] = np.fmin(self.ti_death[dies], self.day + self.rng_death_day.rvs(dies)) # TLO schedules each; the first to come counts
        return

    def screen(self, women):
        """ Women of screening age, due a screen, chosen at random, by VIA (or Xpert from the transition year) """
        p = self.pars
        diag = self.hiv('hv_diagnosed', women)
        age = self.sim.demography.age_years[women]
        lo = np.where(diag, p.screening_min_age_hv_pos, p.screening_min_age_hv_neg)
        hi = np.where(diag, p.screening_max_age_hv_pos, p.screening_max_age_hv_neg)
        interval = (np.where(diag, p.yrs_between_screen_hv_pos, p.yrs_between_screen_hv_neg) * DAYS_IN_YEAR).astype(int)
        last = self.ce_date_last_screened[women]
        since = self.day - last
        cin_treated = ~np.isnan(self.ce_date_cryotherapy[women]) | ~np.isnan(self.ce_date_thermoabl[women])
        due = np.isnan(last) | (since > interval) | (cin_treated & (since > p.min_yrs_between_screening_if_cin_treated * DAYS_IN_YEAR))
        eligible = women[~self.ce_current_cc_diagnosed[women] & (age >= lo) & (age < hi) & due]
        method = 'VIA' if self.date.year < p.transition_screening_method_year else 'Xpert'
        chosen = eligible[self.rng.rvs(eligible) < p[f'prob_{method.lower()}_screen']]
        self.sim.healthsystem.schedule(self.hsis[f'HSI_CervicalCancer_Screening_{method}'], chosen, topen=self.day)
        self.selected_for_screening_last_month = {method: len(chosen)}
        return

    def choose_cin_procedure_and_schedule_it(self, uids):
        """ Thermoablation from the transition year, else cryotherapy """
        method = 'Thermoablation' if self.date.year >= self.pars.transition_to_thermo_year else 'Cryotherapy'
        self.sim.healthsystem.schedule(self.hsis[f'HSI_CervicalCancer_CINRemoval_{method}'], uids, topen=self.day)

    def schedule(self, name, uids, **kwargs):
        self.sim.healthsystem.schedule(self.hsis[name], uids, topen=kwargs.pop('topen', self.day), **kwargs)

    def do_at_generic_first_appt(self, uids, hsi):
        self.schedule('HSI_CervicalCancer_Presentation_WithVaginalBleeding', uids[self.sim.symptommanager.has(uids, 'vaginal_bleeding')])

    def log_summary(self):
        """ TLO's `CervicalCancerLoggingEvent`: the 'deaths' and 'all' logs """
        p = self.pars
        ppl = self.sim.people
        d = self.sim.demography
        n = ppl.uid.len_used
        everyone = ss.uids(np.arange(n))
        alive = ppl.alive.raw[:n]
        female = d.sex.raw[:n] == d.sex.code('F')
        age = d.age_years.raw[:n]
        hiv = self.hiv('hv_inf', everyone)
        hiv_diag = self.hiv('hv_diagnosed', everyone)
        st = self.everyone('ce_hpv_cc_status')
        between = lambda name, since, until=None: (lambda x: (x >= since) & (x <= (self.day if until is None else until)))(self.everyone(name))
        year_ago = self.days_ago(years=1)

        out = {}
        women = alive & female & (age > 15)
        for prefix, mask in [('total', women), ('total_hivneg', women & ~hiv), ('total_hivpos', women & hiv)]:
            counts = np.bincount(st[mask], minlength=len(STAGES))
            out.update({f'{prefix}_{s}': int(counts[i]) for i, s in enumerate(STAGES)})
        rows = tlo_rows(self.sim)
        out.update(total_males=int((alive & ~female).sum()), total_dead=rows - int(alive.sum()), total_overall=rows)
        today = self.date.to_pandas()
        died = (d.date_of_death.raw[:n] >= year_ago) & (d.date_of_death.raw[:n] <= self.day) & (d.cause_of_death.raw[:n] == 'CervicalCancer')
        cc = int((alive & np.isin(st, CANCER)).sum())
        cc_hiv = int((alive & hiv & np.isin(st, CANCER)).sum())
        diagnosed = between('ce_date_diagnosis', year_ago)
        at_diag = self.everyone('ce_stage_at_diagnosis')
        n_women = int((alive & female).sum())
        ever_diag = ~np.isnan(self.everyone('ce_date_diagnosis'))
        bleeding = alive & (self.sim.symptommanager.state('vaginal_bleeding').raw[:n] == 2) # As TLO: caused by the module with the second bit only
        diag_1y = between('ce_date_diagnosis', self.days_ago(days=456), self.days_ago(days=274))
        screened = self.selected_for_screening_last_month
        out.update({
            'rounded_decimal_year': round(today.year + (today.day_of_year - 1) / 365.25, 2),
            'n_deaths_past_year': int(died.sum()), 'n_deaths_cc_hivneg_past_year': int((died & ~hiv).sum()),
            'n_deaths_cc_hivpos_past_year': int((died & hiv).sum()),
            'n_treated_past_year': int(between('ce_date_treatment', year_ago).sum()), 'n_cured_past_year': int(between('ce_cured_date_cc', year_ago).sum()),
            'prop_cc_hiv': cc_hiv / cc if cc > 0 else np.nan,
            **{f'n_diagnosed_past_year_{s}': int((diagnosed & (at_diag == i)).sum()) for i, s in enumerate(['stage1', 'stage2a', 'stage2b', 'stage3', 'stage4'], 1)},
            'n_ever_diagnosed': int((alive & self.everyone('ce_ever_diagnosed')).sum()),
            'n_screened_xpert_this_month': screened.get('Xpert', 0), 'n_screened_via_this_month': screened.get('VIA', 0),
            'n_women_alive': n_women, 'n_women_alive_1549': int((alive & female & (age >= 15) & (age < 50)).sum()),
            # TLO bug (kept to match TLO): the second age group is also for those without diagnosed HIV; fix: & hiv_diag
            'n_ever_screened': int((alive & self.everyone('ce_ever_screened') & (((age > p.screening_min_age_hv_neg) & (age < p.screening_max_age_hv_neg) & ~hiv_diag)
                                                                                | ((age > p.screening_min_age_hv_pos) & (age < p.screening_max_age_hv_pos) & ~hiv_diag))).sum()),
            # TLO bug (kept to match TLO): `& df['va_hpv']` is a bitwise and with the number of doses, so only odd numbers count; fix: & (va_hpv > 0)
            'n_women_vaccinated': int((alive & female & (age >= 15) & ((self.va_hpv(everyone) & 1) != 0)).sum()),
            **{f'n_vaginal_bleeding_{s}': int((bleeding & (st == STAGES.index(s))).sum()) for s in ['stage1', 'stage2a', 'stage2b', 'stage3', 'stage4']},
            'n_diagnosed_past_year': int(diagnosed.sum()),
            'rate_diagnosed_cc': int(diagnosed.sum()) / n_women,
            'cc': cc,
            # TLO bug (kept to match TLO): 'living with' counts the dead too; fix: & alive
            'n_women_living_with_diagnosed_cc': int(ever_diag.sum()), 'n_women_living_with_diagnosed_cc_age_lt_30': int((ever_diag & (age < 30)).sum()),
            'n_women_living_with_diagnosed_cc_age_3050': int((ever_diag & (age > 29) & (age < 50)).sum()),
            'n_women_living_with_diagnosed_cc_age_gt_50': int((ever_diag & (age > 49)).sum()),
            'n_diagnosed_1_year_ago': int(diag_1y.sum()), 'n_diagnosed_1_year_ago_died': int((diag_1y & ~alive).sum()),
            'n_women_hiv_unsuppressed': int((alive & female & (age >= 15) & self.hiv_unsuppressed(everyone)).sum()),
            'n_women_hivneg': int((women & ~hiv).sum()), 'n_women_hivpos': int((women & hiv).sum()),
            'n_thermoabl_past_year': int(between('ce_date_thermoabl', year_ago).sum()), 'n_cryotherapy_past_year': int(between('ce_date_cryotherapy', year_ago).sum()),
            'n_via_past_year': int(between('ce_date_via', year_ago).sum()), 'n_xpert_past_year': int(between('ce_date_xpert', year_ago).sum()),
            'n_via_cin_ever_detected': int((alive & self.everyone('ce_via_cin_ever_detected')).sum()),
        })
        logger.info(key='deaths', data={'population': rows, 'n_deaths_past_year': out['n_deaths_past_year'], 'n_women_alive': n_women,
                                        'n_women_living_with_diagnosed_cc': out['n_women_living_with_diagnosed_cc']}, description='summary of deaths')
        logger.info(key='all', data=out, description='all_data')
        return

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_at_any_stage': self.count_by_sex_and_age(np.isin(self.ce_hpv_cc_status[alive], self.ce_hpv_cc_status.code(['cin1', 'cin2', 'cin3', 'stage1', 'stage2a', 'stage2b', 'stage3', 'stage4'])))}


class HSI_CervicalCancer_Screening_VIA(CancerHSI):
    """ VIA screening: CIN2-3 seen is removed; a cancer seen gets a biopsy """
    TREATMENT_ID = 'CervicalCancer_Screening_VIA'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]
    EQUIPMENT = {SPECULUM}
    METHOD = 'via'

    def apply(self, uids, info):
        m = self.module
        x = self.METHOD
        go = uids[self.get_consumables(uids, m.item_codes[f'cervical_cancer_screening_{x}'], optional_item_codes=m.item_codes[f'cervical_cancer_screening_{x}_optional'])]
        positive = self.run_dx_test(f'screening_with_{x}_for_cin_and_cervical_cancer', go)
        m.ce_date_last_screened[go] = m.day
        m[f'ce_date_{x}'][go] = m.day
        m.ce_ever_screened[go] = True
        self.found(go[positive])
        return

    def found(self, uids):
        m = self.module
        m.ce_via_cin_ever_detected[uids] = True
        st = m.status[uids]
        m.choose_cin_procedure_and_schedule_it(uids[np.isin(st, [3, 4])])
        m.schedule('HSI_CervicalCancer_Biopsy', uids[np.isin(st, CANCER)])


class HSI_CervicalCancer_Screening_Xpert(HSI_CervicalCancer_Screening_VIA):
    """ Xpert screening: VIA to confirm for those without diagnosed HIV; CIN removal for those with """
    TREATMENT_ID = 'CervicalCancer_Screening_Xpert'
    EQUIPMENT = {SPECULUM, 'Conventional PCR Equipment set'}
    METHOD = 'xpert'

    def found(self, uids):
        m = self.module
        m.ce_xpert_hpv_ever_pos[uids] = True
        diag = m.hiv('hv_diagnosed', uids)
        m.schedule('HSI_CervicalCancer_Screening_VIA', uids[~diag & (m.status[uids] != 0)])
        m.choose_cin_procedure_and_schedule_it(uids[diag])


class HSI_CervicalCancer_Presentation_WithVaginalBleeding(CancerHSI):
    """ Referral for a biopsy, with a chance """
    TREATMENT_ID = 'CervicalCancer_Presentation'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        m.schedule('HSI_CervicalCancer_Biopsy', uids[m.rng.rvs(uids) <= m.pars.prob_referral_biopsy_given_vaginal_bleeding])


class HSI_CervicalCancer_CINRemoval_Cryotherapy(CancerHSI):
    """ Removal of HPV/CIN, which may succeed; for a cancer, a biopsy if there hasn't been one """
    TREATMENT_ID = 'CervicalCancer_CINRemoval_Cryotherapy'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]
    EQUIPMENT = {'Cryotherapy unit'}
    METHOD = 'cryotherapy'

    def consumables(self, uids):
        m = self.module
        return self.get_consumables(uids, m.item_codes['cervical_cancer_cryotherapy'], optional_item_codes=m.item_codes['cervical_cancer_cryotherapy_optional'])

    def apply(self, uids, info):
        m = self.module
        go = uids[self.consumables(uids)]
        m[f'ce_date_{self.METHOD}'][go] = m.day
        st = m.status[go]
        cin = go[np.isin(st, HPV_CIN)]
        cured = cin[m.rng.rvs(cin) <= m.pars[f'prob_{self.METHOD}_successful']]
        m.ce_date_cin_removal[cured] = m.day
        m.status[cured] = 'none'
        m.schedule('HSI_CervicalCancer_Biopsy', go[np.isin(st, CANCER) & ~m.ce_biopsy[go]])


class HSI_CervicalCancer_CINRemoval_Thermoablation(HSI_CervicalCancer_CINRemoval_Cryotherapy):
    TREATMENT_ID = 'CervicalCancer_CINRemoval_Thermoablation'
    EQUIPMENT = {'LLETZ Machines', SPECULUM}
    METHOD = 'thermoabl'

    def consumables(self, uids):
        return self.get_consumables(uids, optional_item_codes=self.module.item_codes['cervical_cancer_thermoablation_optional'])


class HSI_CervicalCancer_Biopsy(CancerHSI):
    """ A biopsy: CIN found is removed; a cancer is diagnosed, then treated, or palliative care in stage 4 """
    TREATMENT_ID = 'CervicalCancer_Biopsy'
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'Over5OPD': 1}]
    EQUIPMENT = {'Ultrasound scanning machine', 'Ordinary Microscope', SPECULUM}

    def apply(self, uids, info):
        m = self.module
        go = uids[self.get_consumables(uids, m.item_codes['screening_biopsy_core'], optional_item_codes=m.item_codes['screening_biopsy_endoscopy_cystoscopy_optional'])]
        positive = self.run_dx_test('biopsy_for_cervical_cancer', go)
        m.ce_biopsy[go] = True
        st = m.status[go]
        m.choose_cin_procedure_and_schedule_it(go[~positive & np.isin(st, HPV_CIN)])
        found = go[positive & np.isin(st, CANCER)]
        m.ce_date_diagnosis[found] = m.day
        m.ce_stage_at_diagnosis[found] = m.status[found] - 4
        m.ce_current_cc_diagnosed[found] = True
        m.ce_ever_diagnosed[found] = True
        last = m.status[found] == m.last_stage
        m.schedule('HSI_CervicalCancer_Treatment_Start', found[~last])
        m.schedule('HSI_CervicalCancer_PalliativeCare', found[last])


class HSI_CervicalCancer_Treatment_Start(CancerHSI):
    """ Surgery and chemotherapy (cisplatin, else fluorouracil), which cures with a chance by stage, then a check later """
    TREATMENT_ID = 'CervicalCancer_Treatment_Start'
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'MajorSurg': 1}]
    BEDDAYS_FOOTPRINT = {'general_bed': 5}

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        codes = m.item_codes
        self.add_equipment(uids, self.hs.equipment.from_pkg_names('Major Surgery'))
        last = m.status[uids] == m.last_stage
        m.schedule('HSI_CervicalCancer_PalliativeCare', uids[last])
        go = uids[~last]
        for _ in range(int(np.isnan(m.ce_date_diagnosis[go]).sum())):
            logger.warning(key='warning', data='Person treated for cervical cancer does not have diagnosis date')
        go = go[self.get_consumables(go, codes['treatment_surgery_core'], optional_item_codes=codes['treatment_surgery_optional'])]
        chemo = self.get_consumables(go, codes['cervical_cancer_treatment_chemotherapy_cisplatin'], optional_item_codes=codes['iv_drug_cons'])
        if (~chemo).any():
            chemo[~chemo] = self.get_consumables(go[~chemo], codes['cervical_cancer_treatment_chemotherapy_fluorouracil'], optional_item_codes=codes['iv_drug_cons'])
        go = go[chemo] # No treatment without either
        m.ce_date_treatment[go] = m.day
        m.ce_ever_treated[go] = True
        m.treatment_stage[go] = m.status[go]
        self.sim.symptommanager.change_symptom(go, 'vaginal_bleeding', '-', m)
        cure = np.ones(len(STAGES))
        cure[5:9] = [p.prob_cure_stage1, p.prob_cure_stage2a, p.prob_cure_stage2b, p.prob_cure_stage3]
        cured = go[m.rng.rvs(go) <= cure[m.status[go]]]
        m.status[cured] = 'hpv' # From which there is no progression (see poll())
        m.ce_current_cc_diagnosed[cured] = False
        m.ce_cured_date_cc[cured] = m.day
        m.schedule('HSI_CervicalCancer_Treatment_PostTreatmentCheck', go, topen=m.days_from_now(months=int(p.initial_post_treatment_check_months)))
        return last # No appointment for those sent to palliative care


class HSI_CervicalCancer_Treatment_PostTreatmentCheck(CancerHSI):
    """ Palliative care if now in stage 4; else checks, less often the longer since treatment, for 5 years """
    TREATMENT_ID = 'CervicalCancer_Treatment_PostTreatmentCheck'
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        last = m.status[uids] == m.last_stage
        m.schedule('HSI_CervicalCancer_PalliativeCare', uids[last])
        rest = uids[~last]
        months = (m.day - m.ce_date_treatment[rest]) // 30
        gap = np.select([months < 12, months < 36, months < 60], [p.months_to_next_appt_treated_less_than_12_mo_ago, p.months_to_next_appt_treated_12_to_36_mo_ago,
                                                                  p.months_to_next_appt_treated_36_to_60_mo_ago], 0)
        for g in np.unique(gap[gap > 0]):
            m.schedule('HSI_CervicalCancer_Treatment_PostTreatmentCheck', rest[gap == g], topen=m.days_from_now(months=int(g)))
        return


class HSI_CervicalCancer_PalliativeCare(PalliativeCare):
    TREATMENT_ID = 'CervicalCancer_PalliativeCare'
    USED_EQUIPMENT = {'Infusion pump', 'Drip stand'}

    def apply(self, uids, info):
        for _ in range(int((self.module.status[uids] != self.module.last_stage).sum())):
            logger.warning(key='warning', data='Person with palliative care not in stage 4.')
        return super().apply(uids, info)
