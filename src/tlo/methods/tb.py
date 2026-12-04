"""
Tuberculosis: active disease (drug-susceptible or multi-drug resistant) by a yearly chance, self-cure, relapse,
screening and testing (sputum, Xpert, x-ray, clinical), treatment and its follow-up, isoniazid preventive therapy
(IPT), and deaths (as TLO's `tlo.methods.tb`). TB in people with HIV leads to AIDS, and AIDS-TB deaths, in Hiv.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.hiv import REFERRED_FROM, SUPP, TB, Events, OnePassHSI, StatefulHSI, add_months, ages_ever, alive_now, run_test
from tlo.methods.symptommanager import Symptom

__all__ = ['Tb', 'DummyTbModule']

logger = logging.getLogger('tlo.methods.tb')
logger.setLevel(logging.INFO)

TB_INF = ['uninfected', 'latent', 'active']
STRAINS = ['none', 'ds', 'mdr']
REGIMENS = ['none', 'tb_tx_adult', 'tb_tx_child', 'tb_retx_adult', 'tb_retx_child', 'tb_mdrtx']
SYMPTOM_LIST = ['fever', 'respiratory_symptoms', 'fatigue', 'night_sweats'] # Those of active TB
ACTIVE, LATENT = TB_INF.index('active'), TB_INF.index('latent')


class Tb(Module):
    """
    TB: each year, people at risk (by age, HIV, AIDS, ART, IPT, BCG, lifestyle) get active TB on a day in the next
    year, drug-susceptible or MDR; it is then cured (by treatment or by itself, back to latent), relapses, or kills
    (through AIDS for people with HIV). Screening (by chance, when active, at ART, after a failed treatment) leads to
    tests and treatment, with monthly follow-ups, and IPT for children in contact and people starting ART.
    """
    INIT_DEPENDENCIES = {'Demography', 'Epi', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}
    CAUSES_OF_DEATH = {'TB': Cause('TB (non-AIDS)', 'Tuberculosis'), 'AIDS_TB': Cause('AIDS', 'HIV/AIDS')}
    CAUSES_OF_DISABILITY = {'TB': Cause('TB (non-AIDS)', 'Tuberculosis')}

    def __init__(self, name='tb', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_TB'
        read = lambda f: (lambda df: df.drop(columns=df.filter(like='Unnamed').columns))(pd.read_csv(d / f'{f}.csv', encoding='utf-8-sig'))
        self.define_pars(**read_pars(d / 'parameters.csv'), rate_testing_active_tb=read('NTP2019'), ipt_coverage=read('ipt_coverage'))
        self.update_pars(**kwargs)
        p = self.pars
        self.who_incidence_estimates = read('WHO_activeTB2023')
        self.followup_times = read('followup')
        self.tb_high_risk_distr = read('all_districts')
        self.scaleup_parameters = read('scaleup_parameters')
        self.SYMPTOMS = [Symptom(s, odds_ratio_health_seeking_in_adults=p[f'odds_ratio_health_seeking_adults_{s}'],
                                 odds_ratio_health_seeking_in_children=p[f'odds_ratio_health_seeking_children_{s}']) for s in ['fatigue', 'night_sweats']]
        self.define_states(
            ss.CatArr('tb_inf', TB_INF, default='uninfected'),
            ss.CatArr('tb_strain', STRAINS, default='none'),
            ss.FloatArr('tb_date_latent'),
            ss.FloatArr('tb_scheduled_date_active'),
            ss.FloatArr('tb_date_active'),
            ss.BoolArr('tb_smear'),
            ss.FloatArr('tb_date_tested'),
            ss.BoolArr('tb_diagnosed'),
            ss.FloatArr('tb_date_diagnosed'),
            ss.BoolArr('tb_diagnosed_mdr'),
            ss.BoolArr('tb_on_treatment'),
            ss.FloatArr('tb_date_treated'),
            ss.CatArr('tb_treatment_regimen', REGIMENS, default='none'),
            ss.BoolArr('tb_ever_treated'),
            ss.BoolArr('tb_treatment_failure'),
            ss.BoolArr('tb_treated_mdr'),
            ss.FloatArr('tb_date_treated_mdr'),
            ss.BoolArr('tb_on_ipt'),
            ss.FloatArr('tb_date_ipt'),
        )
        self.rng = ss.random(name='tb')
        self.events = Events()
        self.tb_outputs = {}
        self.screening_hsi = HSI_Tb_ScreeningAndRefer(self)
        self.clinical_hsi = HSI_Tb_ClinicalDiagnosis(self)
        self.culture_hsi = HSI_Tb_Culture(self)
        self.xray_1b_hsi = HSI_Tb_Xray_level1b(self)
        self.xray_2_hsi = HSI_Tb_Xray_level2(self)
        self.treatment_hsi = HSI_Tb_StartTreatment(self)
        self.followup_hsi = HSI_Tb_FollowUp(self)
        self.ipt_hsi = HSI_Tb_Start_or_Continue_Ipt(self)
        self.eol_hsi = HSI_Tb_EndOfLifeCare(self)
        return

    @property
    def rate_testing_active_tb(self):
        return self.pars.rate_testing_active_tb

    @property
    def ipt_coverage(self):
        return self.pars.ipt_coverage

    def parameters_changed(self):
        self.ipt_plhiv = dict(zip(self.ipt_coverage.year, self.ipt_coverage.coverage_plhiv))

    def init_post(self):
        super().init_post()
        p = self.pars
        self.hiv = self.other('hiv')
        assert self.hiv is not None, 'Tb needs Hiv (TLO fails without it once anyone is cured)'
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = dict(daly_tb=hb.get_daly_weight(0), daly_mdr_tb=hb.get_daly_weight(1), daly_tb_hiv=hb.get_daly_weight(7), daly_mdr_tb_hiv=hb.get_daly_weight(9))
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        names = dict(sputum_test='ZN Stain', sputum_container='Sputum container', slides='Microscope slides, lime-soda-glass, pack of 50',
                     gloves='Disposables gloves, powder free, 100 pieces per box', xpert_test='Xpert', chest_xray='X-ray',
                     lead_apron='Lead rubber x-ray protective aprons up to 150kVp 0.50mm_each_CMST', culture_test='MGIT960 Culture and DST',
                     tb_tx_adult='Cat. I & III Patient Kit A', tb_tx_child='Cat. I & III Patient Kit B', tb_retx_adult='Cat. II Patient Kit A1',
                     tb_retx_child='Cat. II Patient Kit A2', tb_mdrtx='Treatment: second-line drugs', tb_ipt='Isoniazid/Pyridoxine, tablet 300 mg',
                     tb_3HP='Isoniazid/Rifapentine')
        self.items = {k: code(v) for k, v in names.items()}
        it = self.items
        sputum_extras = [it['sputum_container'], it['slides'], it['gloves']]
        tests = dict( # Name: (property sensitivity, specificity, essential items, optional items)
            tb_sputum_test_smear_positive=('sens_sputum_smear_positive', 'spec_sputum_smear_positive', it['sputum_test'], sputum_extras),
            tb_sputum_test_smear_negative=('sensitivity_sputum_test_smear_negative', 'specificity_sputum_test_smear_negative', it['sputum_test'], sputum_extras),
            tb_xpert_test_smear_positive=('sens_xpert_smear_positive', 'spec_xpert_smear_positive', it['xpert_test'], sputum_extras),
            tb_xpert_test_smear_negative=('sens_xpert_smear_negative', 'spec_xpert_smear_negative', it['xpert_test'], sputum_extras),
            tb_xray_smear_positive=('sens_xray_smear_positive', 'spec_xray_smear_positive', it['chest_xray'], it['lead_apron']),
            tb_xray_smear_negative=('sens_xray_smear_negative', 'spec_xray_smear_negative', it['chest_xray'], it['lead_apron']),
            tb_clinical=('sens_clinical', 'spec_clinical', None, None), # TLO: no items (it logs an empty request)
            tb_culture_test=('sensitivity_culture_test', 'specificity_culture_test', it['culture_test'], None),
        )
        self.tests = {k: (items, optional) for k, (_, _, items, optional) in tests.items()}
        hs.dx_manager.register_dx_test(**{k: DxTest('tb_inf', target_categories=['active'], sensitivity=p[sens], specificity=p[spec])
                                          for k, (sens, spec, _, _) in tests.items()}) # Consumables requested by run_test(), as TLO
        self.districts_at_high_risk = set(self.tb_high_risk_distr.district_name)
        self.ipt_plhiv = dict(zip(self.ipt_coverage.year, self.ipt_coverage.coverage_plhiv))

        # TLO's initialise_population(), which comes before Hiv imposes the AIDS symptoms
        incidence = self.incidence(self.date.year) * p.scaling_factor_WHO
        self.assign_active_tb('ds', incidence, aids=False)
        self.assign_active_tb('mdr', incidence * p.prop_mdr2010, aids=False)
        self.send_for_screening_general()
        n_years = int(p.TbActiveCasePoll_frequency_years)
        self.regular(self.become_active, days=int(p.TbActiveEvent_frequency_days))
        self.regular(self.regular_events, months=int(p.TbRegularEvents_frequency_months))
        self.regular(self.self_cure, months=int(p.TbSelfCureEvent_frequency_months))
        self.regular(self.active_case_poll, years=n_years, start=pd.DateOffset(years=n_years))
        if p.type_of_scaleup != 'none':
            self.regular(self.update_parameters_for_program_scaleup, years=1000, start=pd.Timestamp(int(p.scaleup_start_year), 1, 1)) # Once
        self.regular(self.log, months=12, start=pd.DateOffset(years=1))
        return

    # --- Linear models and helpers

    def randint(self, low, high, uids):
        return int(low) + np.floor(self.rng.rvs(uids, repeats=True) * (int(high) - int(low))).astype(int)

    def incidence(self, year):
        inc = self.who_incidence_estimates
        return inc.loc[inc.year == year, 'incidence_per_100k'].values[0] / 100_000

    def has_diabetes(self, uids):
        cmd = self.other('cardiometabolicdisorders')
        return cmd.nc_diabetes[uids] if cmd is not None else np.zeros(len(uids), dtype=bool)

    def active_tb_risk(self, uids, aids=True):
        """ TLO's `active_tb` linear model (without the AIDS term when `aids` is False) """
        p = self.pars
        h = self.hiv
        ls = self.sim.lifestyle
        age = self.sim.demography.age_years[uids]
        child = age <= 15
        inf = h.hv_inf[uids]
        ipt = self.tb_on_ipt[uids]
        sup = h.hv_art[uids] == SUPP
        epi = self.other('epi')
        bcg = epi.va_bcg_all_doses[uids] if epi is not None else np.zeros(len(uids), dtype=bool)
        rr = np.where(child, p.rr_tb_child, 1.0)
        rr *= np.where(bcg & ~inf & (age < 10), p.rr_tb_bcg, 1.0)
        rr *= np.where(ls.li_bmi[uids] >= ls.li_bmi.code(4), p.rr_tb_obese, 1.0)
        rr *= np.where(ls.li_ex_alc[uids], p.rr_tb_alcohol, 1.0)
        rr *= np.where(ls.li_tob[uids], p.rr_tb_smoking, 1.0)
        rr *= np.where(~inf & ipt, np.where(child, p.rr_ipt_child, p.rr_ipt_adult), 1.0)
        rr *= np.where(inf, p.rr_tb_hiv, 1.0)
        if aids:
            rr *= np.where(self.sim.symptommanager.has(uids, 'aids_symptoms'), p.rr_tb_aids, 1.0)
        rr *= np.where(inf & sup & ~ipt, np.where(child, p.rr_tb_art_child, p.rr_tb_art_adult), 1.0)
        rr *= np.where(inf & sup & ipt, np.where(child, p.rr_tb_art_child * p.rr_ipt_art_child, p.rr_tb_art_adult * p.rr_ipt_art_adult), 1.0)
        rr *= np.where(inf & ~sup & ipt, np.where(child, p.rr_ipt_child_hiv, p.rr_ipt_adult_hiv), 1.0)
        rr *= np.where(self.has_diabetes(uids), p.rr_tb_diabetes, 1.0)
        return rr

    def relapse_risk(self, uids, early):
        """ TLO's `risk_relapse_early` (under 2 years since treatment) and `risk_relapse_late` linear models """
        p = self.pars
        child = self.sim.demography.age_years[uids] <= 15
        ipt = self.tb_on_ipt[uids]
        rr = np.where(self.hiv.hv_inf[uids], p.rr_relapse_hiv, 1.0) * np.where(ipt, np.where(child, p.rr_ipt_child, p.rr_ipt_adult), 1.0)
        if not early:
            return p.monthly_prob_relapse_2yrs * rr
        rr *= np.where(self.tb_treatment_failure[uids], p.monthly_prob_relapse_tx_incomplete / p.monthly_prob_relapse_tx_complete, 1.0)
        rr *= np.where(self.has_diabetes(uids), p.rr_relapse_diabetes, 1.0)
        return p.monthly_prob_relapse_tx_complete * rr

    def death_rate(self, uids):
        """ TLO's `death_rate` linear model """
        p = self.pars
        age = self.sim.demography.age_years[uids]
        tx, smear = self.tb_on_treatment[uids], self.tb_smear[uids]
        # TLO bug (kept to match TLO): the rates for treated children are separate predictors, so both apply to those
        # aged 0-4 (0.05 * 0.06); fix: one predictor with .when(age <= 4).when(age <= 14)
        r = np.where(tx & (age <= 4), p.death_rate_child0_4_treated, 1.0) * np.where(tx & (age <= 14), p.death_rate_child5_14_treated, 1.0)
        r *= np.where(tx & (age >= 15), p.death_rate_adult_treated, 1.0)
        r *= np.where(~tx, np.where(smear, p.death_rate_smear_pos_untreated, p.death_rate_smear_neg_untreated), 1.0)
        return r * np.where(self.has_diabetes(uids), p.rr_death_diabetes, 1.0)

    def symptoms(self, uids):
        """ Which of TB's symptoms each person has (any cause), [person, symptom], and whether they have any other """
        sm = self.sim.symptommanager
        tb = np.column_stack([sm.has(uids, s) for s in SYMPTOM_LIST])
        other = np.zeros(len(uids), dtype=bool)
        for s in sm.symptoms:
            if s not in SYMPTOM_LIST:
                other |= sm.has(uids, s)
        return tb, other

    def refer_for_hiv_test(self, uids):
        """ An HIV test for those not diagnosed with HIV, or tested in the past week """
        # TLO bug (kept to match TLO): meant to skip those diagnosed or tested in the past week, it tests those tested
        # in the past week; fix: ~hv_diagnosed & ~(hv_last_test_date >= today - 7)
        h = self.hiv
        refer = ~h.hv_diagnosed[uids] | (h.hv_last_test_date[uids] >= self.day - int(self.pars.hv_min_days_between_tests))
        h.test_hsi.schedule(uids[refer], topen=self.day, priority=1, ref=REFERRED_FROM.index('Tb'))

    # --- Each day

    def step(self):
        self.do_events()
        return

    def regular_events(self):
        """ TLO's `TbRegularEvents`: background screening, the end of treatment, and relapse """
        self.send_for_screening_general()
        self.end_treatment()
        self.relapse()

    def do_events(self):
        today = self.day
        while self.events.due(today):
            for kind in ['decide_death', 'tb_death', 'continue_ipt']:
                uids, data = self.events.pop(kind, today)
                if len(uids):
                    keep = alive_now(self.sim, uids)
                    getattr(self, f'on_{kind}')(uids[keep], data[keep])

    def assign_active_tb(self, strain, incidence, aids=True):
        """ Active TB, with a chance by risk, on a day in the next year (TLO's `assign_active_tb()`) """
        alive = self.sim.people.alive.uids
        eligible = alive[self.tb_inf[alive] != ACTIVE]
        new = eligible[self.rng.rvs(eligible, repeats=True) < self.active_tb_risk(eligible, aids=aids) * incidence]
        self.tb_strain[new] = strain
        self.tb_scheduled_date_active[new] = self.day + self.randint(0, 365, new)

    def untreated_share(self, strain):
        """ The share of active cases of a strain not on (the right) treatment """
        alive = self.sim.people.alive.uids
        active = alive[(self.tb_inf[alive] == ACTIVE) & (self.tb_strain[alive] == self.tb_strain.code(strain))]
        treated = self.tb_on_treatment[active]
        if strain == 'mdr':
            treated &= self.tb_treatment_regimen[active] == self.tb_treatment_regimen.code('tb_mdrtx')
        return 1 - treated.sum() / len(active) if len(active) else 1

    def active_case_poll(self):
        """ TLO's `TbActiveCasePoll`: the year's new active cases, by WHO's incidence scaled by the share untreated """
        p = self.pars
        incidence = self.incidence(min(self.date.year, p.data_end)) * p.scaling_factor_WHO
        ds, mdr = self.untreated_share('ds'), self.untreated_share('mdr')
        self.assign_active_tb('ds', incidence * ds)
        self.assign_active_tb('mdr', incidence * p.prop_mdr2010 * mdr)

    def send_for_screening_general(self):
        """ Screening, by chance, of those not diagnosed or on treatment, on a day in the next month """
        p = self.pars
        alive = self.sim.people.alive.uids
        these = alive[~self.tb_diagnosed[alive] & ~self.tb_on_treatment[alive] & (self.rng.rvs(alive, repeats=True) < p.rate_testing_general_pop)]
        n_days = self.days_from_now(months=int(p.screening_scheduling_window_months)) - self.day
        self.screening_hsi.schedule(these, topen=self.day + self.randint(0, n_days, these), priority=0, level='1a', facility=0)

    def end_treatment(self):
        """ The end of treatment courses: failure (back to screening) or cure (latent) """
        p = self.pars
        alive = self.sim.people.alive.uids
        on = alive[self.tb_on_treatment[alive]]
        regimen = self.tb_treatment_regimen[on]
        R = self.tb_treatment_regimen.code
        ds = (regimen == R('tb_tx_adult')) | (regimen == R('tb_tx_child'))
        retx = (regimen == R('tb_retx_adult')) | (regimen == R('tb_retx_child'))
        mdr = regimen == R('tb_mdrtx')
        months = np.where(ds, p.ds_treatment_length, np.where(retx, p.ds_retreatment_length, p.mdr_treatment_length))
        ends = (ds | retx | mdr) & (self.day > add_months(self.sim, self.tb_date_treated[on], months))
        u = self.rng.rvs(on, repeats=True)
        age = self.sim.demography.age_years[on]
        strain_mdr = self.tb_strain[on] == self.tb_strain.code('mdr')
        fail_ds = np.where(age < p.age_threshold_infant_years, 1 - p.prob_tx_success_0_4,
                           np.where(age < p.age_threshold_adult_years, 1 - p.prob_tx_success_5_14, 1 - p.prob_tx_success_ds))
        failure = ends & ((ds & ((u < fail_ds) | strain_mdr)) | (mdr & strain_mdr & (u < 1 - p.prob_tx_success_mdr))) # Retreatment always cures
        fail = on[failure]
        self.tb_treatment_failure[fail] = True
        self.tb_ever_treated[fail] = True
        self.screening_hsi.schedule(fail, topen=self.day, priority=0, level='1a', facility=0)
        cure = on[ends & ~failure]
        end = on[ends]
        self.tb_diagnosed[end] = False
        self.tb_on_treatment[end] = False
        self.tb_treated_mdr[end] = False
        self.tb_ever_treated[end] = True
        self.tb_inf[cure] = 'latent'
        self.tb_date_latent[cure] = self.day
        self.tb_smear[cure] = False
        self.sim.symptommanager.clear_symptoms(cure, self)
        h = self.hiv
        self.sim.symptommanager.clear_symptoms(cure[h.hv_inf[cure] & (h.hv_art[cure] == SUPP)], h)

    def relapse(self):
        """ TLO's `relapse_event()`: active again (today) with a monthly chance after treatment, higher in the first 2 years """
        p = self.pars
        alive = self.sim.people.alive.uids
        prior = alive[self.tb_ever_treated[alive] & (self.tb_inf[alive] == LATENT)]
        early = self.day < add_months(self.sim, self.tb_date_treated[prior], 12 * int(p.relapse_early_late_cutoff_years))
        relapse = np.zeros(len(prior), dtype=bool)
        for rows, is_early in [(early, True), (~early, False)]:
            relapse[rows] = self.rng.rvs(prior[rows], repeats=True) < self.relapse_risk(prior[rows], is_early)
        self.tb_scheduled_date_active[prior[relapse]] = self.day

    def self_cure(self):
        """ TLO's `TbSelfCureEvent`: a third of active cases a year (not just started) cure themselves, unless HIV-positive and not suppressed """
        p = self.pars
        h = self.hiv
        alive = self.sim.people.alive.uids
        u = self.rng.rvs(alive, repeats=True)
        can = (self.tb_inf[alive] == ACTIVE) & (self.tb_date_active[alive] < self.day) & (u < 1 / p.duration_active_disease_years)
        inf = h.hv_inf[alive]
        art = alive[can & inf & (h.hv_art[alive] == SUPP)]
        cured = alive[can & (~inf | (h.hv_art[alive] == SUPP))]
        self.tb_inf[cured] = 'latent' # TLO leaves tb_date_latent, and any treatment, as they were
        self.tb_diagnosed[cured] = False
        self.tb_smear[cured] = False
        self.sim.symptommanager.clear_symptoms(cured, self)
        self.sim.symptommanager.clear_symptoms(art, h)

    def become_active(self):
        """ TLO's `TbActiveEvent`: active TB for those scheduled today (unless on IPT or treatment), with symptoms, death or AIDS, and testing """
        p = self.pars
        h = self.hiv
        alive = self.sim.people.alive.uids
        when = self.tb_scheduled_date_active[alive]
        new = alive[(when >= self.day) & (when < self.day + int(p.TbActiveEvent_frequency_days)) & ~self.tb_on_ipt[alive] & ~self.tb_on_treatment[alive]]
        if not len(new):
            return
        self.tb_inf[new] = 'active'
        self.tb_date_active[new] = self.day
        self.tb_smear[new] = False
        self.sim.symptommanager.change_symptom(new, SYMPTOM_LIST, '+', self)
        inf = h.hv_inf[new]
        hiv_pos, hiv_neg = new[inf], new[~inf]
        self.tb_smear[hiv_pos[self.rng.rvs(hiv_pos, repeats=True) < p.prop_smear_positive_hiv]] = True
        self.tb_smear[hiv_neg[self.rng.rvs(hiv_neg, repeats=True) < p.prop_smear_positive]] = True
        months = self.randint(p.death_timing_hiv_negative_min_months, p.death_timing_hiv_negative_max_months, hiv_neg) # TLO: int(uniform(1, 6))
        self.events.add('decide_death', hiv_neg, add_months(self.sim, self.day, months))
        year = min(2019, max(2011, self.date.year))
        rates = self.rate_testing_active_tb
        rate = rates.loc[rates.year == year, 'treatment_coverage'].values[0] / 100 / p.prob_treatment_availability
        screen = new[self.rng.rvs(new, repeats=True) < rate]
        self.screening_hsi.schedule(screen, topen=self.day + int(p.min_days_symptomatic_required_for_screening), priority=0, level='1a', facility=0)
        hiv_pos = hiv_pos[alive_now(self.sim, hiv_pos)]
        if hasattr(h, 'on_aids_onset'):
            h.on_aids_onset(hiv_pos, np.full(len(hiv_pos), TB)) # TLO's HivAidsOnsetEvent, today
        else: # Without Hiv (e.g. with its dummy), the same as those without HIV
            months = self.randint(p.death_timing_hiv_positive_min_months, p.death_timing_hiv_positive_max_months, hiv_pos)
            self.events.add('decide_death', hiv_pos, add_months(self.sim, self.day, months))

    def on_decide_death(self, uids, data):
        """ TLO's `TbDecideDeathEvent`: if still active, death with a chance, after 5-9 days in hospital """
        p = self.pars
        uids = uids[self.tb_inf[uids] == ACTIVE]
        dies = uids[self.rng.rvs(uids, repeats=True) < self.death_rate(uids)]
        beddays = self.randint(p.length_of_inpatient_stay_if_terminal[0], p.length_of_inpatient_stay_if_terminal[1], dies)
        self.eol_hsi.schedule(dies, topen=self.day, priority=0, info=beddays)
        self.events.add('tb_death', dies, self.day + beddays)

    def on_tb_death(self, uids, data):
        """ TLO's `TbDeathEvent` (if still active) """
        self.sim.demography.do_death(uids[self.tb_inf[uids] == ACTIVE], 'TB')

    def on_continue_ipt(self, uids, data):
        """ TLO's `Tb_DecisionToContinueIPT`: off IPT, with more for some people with HIV """
        p = self.pars
        h = self.hiv
        self.tb_on_ipt[uids] = False
        # TLO bug (kept to match TLO): continues only those who started IPT over 36 months ago, which none who just
        # finished 6 months have; fix: tb_date_ipt > today - 36 months
        maybe = uids[h.hv_diagnosed[uids] & ~self.tb_diagnosed[uids] & (self.tb_date_ipt[uids] < self.day - int(p.max_duration_ipt_continued_treatment_months * 30.5))]
        cont = maybe[self.rng.rvs(maybe, repeats=True) < p.prob_retained_ipt_6_months]
        self.ipt_hsi.schedule(cont, topen=self.day, tclose=self.day + int(p.ipt_appointment_window_days), priority=0, info=0)

    def consider_ipt_for_those_initiating_art(self, uids):
        """ IPT, with the year's coverage, for people starting ART without active TB (called by Hiv) """
        year = min(self.date.year, 2050)
        coverage = self.ipt_plhiv[year]
        u = self.rng.rvs(uids, repeats=True)
        ipt = uids[(self.tb_inf[uids] != ACTIVE) & (u < coverage)]
        self.ipt_hsi.schedule(ipt, topen=self.day, priority=1, info=0)

    def ipt_for_contacts(self, uids):
        """ IPT for the five children (5 or under) at highest risk in the district of each newly diagnosed person, with the year's coverage """
        p = self.pars
        d = self.sim.demography
        cov = self.ipt_coverage
        year = self.date.year if self.date.year < 2020 else 2019
        coverage = cov.loc[cov.year == year, 'coverage_paediatric'].values[0] / 100
        alive = self.sim.people.alive.uids
        for uid in uids:
            district = d.district_of_residence.labels(ss.uids([uid]))[0]
            if not ((district in self.districts_at_high_risk) & (self.rng.rvs(1)[0] < coverage)):
                continue
            eligible = alive[(d.age_years[alive] <= p.age_eligibility_for_ipt) & ~self.tb_diagnosed[alive] & (d.district_of_residence[alive] == d.district_of_residence[ss.uids([uid])][0])]
            if len(eligible):
                top = eligible[np.argsort(-self.active_tb_risk(eligible), kind='stable')[:int(p.number_high_risk_contacts)]]
                self.ipt_hsi.schedule(top, topen=self.day, priority=1, info=0)

    def diagnosed(self, uids):
        """ Diagnosed with active TB today, and referred to start treatment """
        self.tb_diagnosed[uids] = True
        self.tb_date_diagnosed[uids] = self.day
        self.treatment_hsi.schedule(uids, topen=self.day, priority=0, level='1a', info=0)

    def update_parameters_for_program_scaleup(self):
        """ TLO's `TbScaleUpEvent`: the parameters of a 'target' or 'max' scale-up """
        from tlo.util import parse_csv_values_for_columns_with_mixed_datatypes
        p = self.pars
        table = self.scaleup_parameters.copy()
        for col in table.columns:
            table[col] = table[col].apply(parse_csv_values_for_columns_with_mixed_datatypes)
        sp = table.set_index('parameter_name')['value' if p.type_of_scaleup == 'target' else 'prior_max'].to_dict()
        self.rate_testing_active_tb['treatment_coverage'] = sp['tb_treatment_coverage']
        for k in ['prob_tx_success_ds', 'prob_tx_success_mdr', 'prob_tx_success_0_4', 'prob_tx_success_5_14']:
            p[k] = sp[f'tb_{k}']
        p.first_line_test, p.second_line_test = sp['first_line_test'], sp['second_line_test']
        self.ipt_coverage['coverage_plhiv'] = sp['ipt_coverage_plhiv']
        self.ipt_plhiv = dict(zip(self.ipt_coverage.year, self.ipt_coverage.coverage_plhiv))
        self.ipt_coverage['coverage_paediatric'] = sp['ipt_coverage_paediatric']

    def scaled_up(self):
        p = self.pars
        return p.type_of_scaleup != 'none' and self.date.year >= p.scaleup_start_year

    def on_birth(self, mothers, children):
        """ IPT for the children of mothers diagnosed with TB (from 2014) """
        p = self.pars
        if self.date.year >= p.ipt_start_date:
            these = children[self.tb_diagnosed[mothers]]
            self.ipt_hsi.schedule(these, topen=self.day, tclose=self.day + int(p.ipt_scheduling_window_child_of_tb_mother_days), priority=1, info=0)

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        active = self.tb_inf[alive] == ACTIVE
        mdr = self.tb_strain[alive] == self.tb_strain.code('mdr')
        ds = self.tb_strain[alive] == self.tb_strain.code('ds')
        inf = self.hiv.hv_inf[alive]
        w = np.zeros(len(alive))
        # TLO bug (kept to match TLO): MDR-TB without HIV gets the weight of drug-susceptible TB; fix: daly_mdr_tb
        w[active & (ds | mdr) & ~inf] = self.daly_wts['daly_tb']
        w[active & ds & inf] = self.daly_wts['daly_tb_hiv']
        w[active & mdr & inf] = self.daly_wts['daly_mdr_tb_hiv']
        return w

    # --- Logging

    def log(self):
        """ TLO's `TbLoggingEvent` (it counts the dead too, where it doesn't say alive) """
        n = self.sim.people.uid.len_used
        age, alive = ages_ever(self.sim)
        raw = lambda arr: arr.raw[:n]
        year_ago = self.days_from_now(months=-12)
        new_active = raw(self.tb_date_active) >= year_ago
        inf = raw(self.hiv.hv_inf)
        tb = raw(self.tb_inf)
        n_new = int(new_active.sum())
        n_hiv = int((new_active & inf).sum())
        for k, v in dict(date=self.date.year, num_new_active_tb=n_new).items():
            self.tb_outputs.setdefault(k, []).append(v) # For calibration
        logger.info(key='tb_incidence', description='Number new active and latent TB cases, total and in PLHIV',
                    data={'num_new_active_tb': n_new, 'num_new_latent_tb': int((raw(self.tb_date_latent) >= year_ago).sum()),
                          'num_new_active_tb_in_hiv': n_hiv, 'prop_active_tb_in_plhiv': n_hiv / n_new if n_new else 0.0})
        frac = lambda num, den: num.sum() / den.sum() if den.sum() else 0.0
        adult, child = alive & (age >= 15), alive & (age < 15)
        active, latent = tb == ACTIVE, tb == LATENT
        logger.info(key='tb_prevalence', description='Prevalence of active and latent TB cases, total and in PLHIV',
                    data={'tbPrevActive': (active & alive).sum() / alive.sum(), 'tbPrevActiveAdult': frac(active & adult, adult),
                          'tbPrevActiveChild': frac(active & child, child), 'tbPrevLatent': (latent & alive).sum() / alive.sum(),
                          'tbPrevLatentAdult': frac(latent & adult, adult), 'tbPrevLatentChild': frac(latent & child, child)})
        new_mdr = int(((raw(self.tb_strain) == self.tb_strain.code('mdr')) & new_active).sum())
        logger.info(key='tb_mdr', description='Incidence of new active MDR cases and the proportion of TB cases that are MDR',
                    data={'tbNewActiveMdrCases': new_mdr, 'tbPropActiveCasesMdr': new_mdr / n_new if new_mdr else 0.0})
        treated = raw(self.tb_date_treated) >= year_ago
        new_dx = int((new_active & (raw(self.tb_date_diagnosed) >= year_ago)).sum())
        new_ipt = int((raw(self.tb_date_ipt) >= year_ago).sum())
        logger.info(key='tb_treatment', description='TB treatment coverage',
                    data={'tbNewDiagnosis': new_dx, 'tbPropDiagnosed': new_dx / n_new if new_dx else 0.0,
                          'tbTreatmentCoverage': (new_active & treated).sum() / n_new if n_new else 0.0,
                          'tbIptCoverage': new_ipt / alive.sum() if new_ipt else 0.0})
        delays = raw(self.tb_date_treated) - raw(self.tb_date_active)
        logger.info(key='tb_treatment_delays', description='TB time from onset to treatment',
                    data={'tbTreatmentDelayAdults': delays[(age >= 16) & treated].tolist(), 'tbTreatmentDelayChildren': delays[(age < 16) & treated].tolist()})
        false_pos = ~(raw(self.tb_date_active) >= self.days_from_now(months=-36)) & treated
        fp_a, fp_c = int((false_pos & (age >= 16)).sum()), int((false_pos & (age < 16)).sum())
        tx_a, tx_c = int((treated & (age >= 16)).sum()), int((treated & (age < 16)).sum())
        logger.info(key='tb_false_positive', description='TB numbers on treatment without disease',
                    data={'tbNumFalsePositiveAdults': fp_a, 'tbNumFalsePositiveChildren': fp_c,
                          'tbPropFalsePositiveAdults': fp_a / tx_a if fp_a else 0.0, 'tbPropFalsePositiveChildren': fp_c / tx_c if fp_c else 0.0})

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_with_active_tb': self.count_by_sex_and_age(self.tb_inf[alive] == self.tb_inf.code('active'))}


# --- HSIs

class HSI_Tb_ScreeningAndRefer(StatefulHSI):
    """
    Screening for TB symptoms, then a test: x-ray for children under 5; sputum smear (then clinical) or Xpert (at level
    1b/2, referring there from 1a) for others; sputum smear then clinical diagnosis if those aren't available. Field
    `facility`: 0 at level 1a, 1 referred to 1b (TLO's level '2', as 1b and 2 are merged).
    """
    TREATMENT_ID = 'Tb_Test_Screening'
    FACILITY_LEVEL = '1a'
    APPTS = [{'Over5OPD': 1}, {}, {'Under5OPD': 1}, {'Over5OPD': 1, 'LabTBMicro': 1}, {'Over5OPD': 2, 'LabTBMicro': 1}]
    FIELDS = dict(facility=0)

    def run(self, uids, keys):
        m = self.module
        p = m.pars
        t = self.t
        today = m.day
        fp = np.zeros(len(uids), dtype=int)
        skip = m.tb_diagnosed[uids] | (m.tb_on_treatment[uids] & ~m.tb_treatment_failure[uids]) | (m.tb_date_tested[uids] >= today - int(p.tb_min_days_between_tests))
        tb_sym, other_sym = m.symptoms(uids)
        has_all = tb_sym.all(axis=1)
        skip |= ~tb_sym.any(axis=1) # No symptoms of TB: no tests (and no footprint)
        fp[skip] = 1
        go = ~skip
        smear = m.tb_smear[uids]
        result, done = np.zeros(len(uids), dtype=bool), np.zeros(len(uids), dtype=bool)
        test = lambda name, rows: run_test(self, m.tests, name, uids[rows]) if rows.any() else (np.zeros(0, bool), np.zeros(0, bool))

        def by_smear(kind, rows):
            for s, name in [(True, f'tb_{kind}_smear_positive'), (False, f'tb_{kind}_smear_negative')]:
                these = rows & (smear == s)
                result[these], done[these] = test(name, these)

        child = go & (m.sim.demography.age_years[uids] < p.age_threshold_infant_years)
        fp[child] = 2
        m.xray_1b_hsi.schedule(uids[child], topen=today, priority=0, info=0)
        done[child] = True # TLO's result False, which counts as a test (so no other test follows)
        h = m.hiv
        xpert = go & ~child & (m.tb_ever_treated[uids] | h.hv_diagnosed[uids] | (p.first_line_test == 'xpert'))
        sputum = go & ~child & ~xpert
        fp[sputum] = 3
        by_smear('sputum_test', sputum)
        # TLO bug (kept to match TLO): meant for those with all the symptoms of TB, the clinical diagnosis after a
        # negative smear is for those with no symptoms but TB's; fix: has_all
        clinical = sputum & ~smear & ~other_sym
        result[clinical], done[clinical] = test('tb_clinical', clinical)
        self.add_equipment(uids[sputum & done], {'Sputum Collection box', 'Ordinary Microscope', 'Centrifuge'}) # After the clinical diagnosis, as TLO
        refer = xpert & (t['facility'][keys] == 0) # Xpert is at level 1b/2: referred there tomorrow
        self.schedule(uids[refer], topen=today + int(p.xpert_appointment_delay_days), priority=0, level='2', facility=1)
        fp[refer] = 0
        xpert &= ~refer
        by_smear('xpert_test', xpert)
        self.add_equipment(uids[xpert & done], {'Sputum Collection box', 'Gene Expert (16 Module)'})
        again = (sputum | xpert) & ~done # Neither available: sputum smear, needing another appointment
        fp[again] = 4
        by_smear('sputum_test', again)
        self.add_equipment(uids[again & done], {'Sputum Collection box', 'Ordinary Microscope'})
        last = (sputum | xpert) & ~done
        result[last], done[last] = test('tb_clinical', last)

        m.tb_diagnosed_mdr[uids[result & xpert & (m.tb_strain[uids] == m.tb_strain.code('mdr'))]] = True
        m.tb_date_tested[uids[done & (sputum | xpert | child)]] = today
        pos = uids[result & (sputum | xpert)]
        m.diagnosed(pos)
        m.ipt_for_contacts(pos)
        if m.scaled_up(): # Culture for those still negative with all the symptoms of TB
            m.culture_hsi.schedule(uids[(sputum | xpert | child) & ~result & has_all], topen=today, priority=0, info=0)
        t['fp'][keys] = fp


class HSI_Tb_ClinicalDiagnosis(OnePassHSI):
    """ A clinical diagnosis, for those with all the symptoms of TB (children whose x-rays weren't available) """
    TREATMENT_ID = 'Tb_Test_Clinical'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 0.5}]

    def run(self, uids, info):
        m = self.module
        blank = m.tb_diagnosed[uids]
        tb_sym, _ = m.symptoms(uids)
        blank |= ~tb_sym.any(axis=1)
        test = ~blank & tb_sym.all(axis=1)
        result = np.zeros(len(uids), dtype=bool)
        if test.any():
            result[test], _ = run_test(self, m.tests, 'tb_clinical', uids[test])
        pos = uids[result]
        m.tb_diagnosed[pos] = True
        m.tb_date_diagnosed[pos] = m.day
        m.treatment_hsi.schedule(pos, topen=m.day, priority=0, level='1a', info=0)
        if m.scaled_up():
            m.culture_hsi.schedule(uids[~blank & ~result & tb_sym.all(axis=1)], topen=m.day, priority=0, info=0)
        return blank


class HSI_Tb_Culture(OnePassHSI):
    """ A culture test (used under a scale-up) """
    TREATMENT_ID = 'Tb_Test_Culture'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'LabTBMicro': 1}]
    EQUIPMENT_USED = {'Autoclave', 'Blood culture incubator', 'Vortex mixer', 'Dispensing pumps for culture media preparation',
                      'Biosafety Cabinet (Class II)', 'Centrifuge'}

    def run(self, uids, info):
        m = self.module
        blank = m.tb_diagnosed[uids]
        result, done = np.zeros(len(uids), dtype=bool), np.zeros(len(uids), dtype=bool)
        if (~blank).any():
            result[~blank], done[~blank] = run_test(self, m.tests, 'tb_culture_test', uids[~blank])
        self.add_equipment(uids[done], self.EQUIPMENT_USED)
        pos = uids[result]
        m.tb_diagnosed[pos] = True
        m.tb_date_diagnosed[pos] = m.day
        m.treatment_hsi.schedule(pos, topen=m.day, priority=0, level='1a', info=0)
        return blank


class HSI_Tb_Xray_level1b(OnePassHSI):
    """ A chest x-ray (mostly for children); if not available, at level 2 a week later """
    TREATMENT_ID = 'Tb_Test_Xray'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'DiagRadio': 1}]

    def run(self, uids, info):
        m = self.module
        blank = m.tb_diagnosed[uids]
        smear = m.tb_smear[uids]
        result, done = np.zeros(len(uids), dtype=bool), np.zeros(len(uids), dtype=bool)
        for s, name in [(True, 'tb_xray_smear_positive'), (False, 'tb_xray_smear_negative')]:
            rows = ~blank & (smear == s)
            if rows.any():
                result[rows], done[rows] = run_test(self, m.tests, name, uids[rows])
        self.add_equipment(uids[done], self.hs.equipment.from_pkg_names('X-ray'))
        none = ~blank & ~done
        self.not_available(uids[none])
        pos = uids[result]
        m.tb_diagnosed[pos] = True
        m.tb_date_diagnosed[pos] = m.day
        m.treatment_hsi.schedule(pos, topen=m.day, priority=0, level='1a', info=0)
        return blank | none

    def not_available(self, uids):
        m = self.module
        m.xray_2_hsi.schedule(uids, topen=m.day + 7 * int(m.pars.xray_scheduling_weeks_level2), priority=0, info=0)


class HSI_Tb_Xray_level2(HSI_Tb_Xray_level1b):
    """ A chest x-ray at level 2; if not available, a clinical diagnosis """
    FACILITY_LEVEL = '2'

    def not_available(self, uids):
        m = self.module
        m.clinical_hsi.schedule(uids, topen=m.day, priority=0, info=0)


class HSI_Tb_StartTreatment(OnePassHSI):
    """
    The start of treatment, with an HIV test: the regimen by MDR diagnosis, previous treatment and age (MDR treatment
    only at level 2); tried again in a week if not available. `info`: the times tried so far (a retry's footprint is
    PharmDispensing); its level ('1a' or '2') is the entry's.
    """
    TREATMENT_ID = 'Tb_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'TBNew': 1}, {'PharmDispensing': 1}]

    def run(self, uids, info):
        m = self.module
        p = m.pars
        occurrences = info + 1
        blank = m.tb_on_treatment[uids] | ~m.tb_diagnosed[uids]
        go = uids[~blank]
        occurrences = occurrences[~blank]
        m.refer_for_hiv_test(go)
        adult = m.sim.demography.age_years[go] >= p.age_threshold_adult_years
        regimen = np.where(m.tb_diagnosed_mdr[go], 'tb_mdrtx', np.where(~m.tb_ever_treated[go], np.where(adult, 'tb_tx_adult', 'tb_tx_child'),
                                                                     np.where(adult, 'tb_retx_adult', 'tb_retx_child')))
        avail = np.zeros(len(go), dtype=bool)
        for r in np.unique(regimen):
            rows = regimen == r
            avail[rows] = self.get_consumables(go[rows], {m.items[r]: 1})
        refer = (regimen == 'tb_mdrtx') & (self.level != '2')
        self.schedule(go[refer], topen=m.day + int(p.mdr_level2_appt_delay_days), priority=0, level='2', info=0)
        blank[np.flatnonzero(~blank)[refer]] = True
        start = avail & ~refer
        s = go[start]
        m.tb_on_treatment[s] = True
        m.tb_date_treated[s] = m.day
        m.tb_treatment_regimen[s] = regimen[start]
        mdr = s[m.tb_diagnosed_mdr[s]]
        m.tb_treated_mdr[mdr] = True
        m.tb_date_treated_mdr[mdr] = m.day
        m.followup_hsi.schedule(s, topen=add_months(m.sim, m.day, int(p.follow_up_interval_months)), priority=0)
        again = ~avail & ~refer & (occurrences <= p.tb_healthseekingbehaviour_cap)
        self.schedule(go[again], topen=m.day + 7 * int(p.treatment_retry_weeks), priority=0, level=self.level, footprint=1, info=occurrences[again])
        return blank


class HSI_Tb_FollowUp(StatefulHSI):
    """ Monthly monitoring during treatment, with sputum tests in some months, and Xpert if positive (finding MDR-TB) """
    TREATMENT_ID = 'Tb_Test_FollowUp'
    FACILITY_LEVEL = '1a'
    APPTS = [{'TBFollowUp': 1}, {'TBFollowUp': 1, 'LabTBMicro': 1}, {'TBFollowUp': 1, 'LabTBMicro': 1, 'LabMolec': 1}]

    def run(self, uids, keys):
        m = self.module
        p = m.pars
        t = self.t
        today = m.day
        fp = np.zeros(len(uids), dtype=int)
        on = m.tb_on_treatment[uids]
        months = (np.nan_to_num(today - m.tb_date_treated[uids]) / 30.5).astype(int) # Of treatment so far
        regimen = m.tb_treatment_regimen[uids]
        R = m.tb_treatment_regimen.code
        retx = (regimen == R('tb_retx_adult')) | (regimen == R('tb_retx_child'))
        mdrtx = regimen == R('tb_mdrtx')
        ft = m.followup_times
        # TLO bug (kept to match TLO): `months in series` tests the series' index, not its values, so the sputum tests
        # are in months 0-2 (0-11 for MDR), not those listed; fix: months in series.values
        months_with_test = lambda col: set(ft[col].dropna().index)
        sched = {'ds_sputum': months_with_test('ds_sputum'), 'ds_retreatment_sputum': months_with_test('ds_retreatment_sputum'), 'mdr_sputum': months_with_test('mdr_sputum')}
        col = np.where(retx, 'ds_retreatment_sputum', np.where(mdrtx, 'mdr_sputum', 'ds_sputum'))
        length = np.where(retx, p.ds_retreatment_length, np.where(mdrtx, p.mdr_treatment_length, p.ds_treatment_length))
        sputum = on & np.array([mo in sched[c] for mo, c in zip(months, col)], dtype=bool)
        fp[sputum] = 1
        smear = m.tb_smear[uids]
        result = np.zeros(len(uids), dtype=bool)
        xresult = np.zeros(len(uids), dtype=bool)
        for kind, rows_fn, res, eq in [('sputum_test', lambda: sputum, result, {'Sputum Collection box', 'Ordinary Microscope'}),
                                       ('xpert_test', lambda: sputum & result & ~m.tb_diagnosed_mdr[uids], xresult, {'Sputum Collection box', 'Gene Expert (16 Module)'})]:
            rows = rows_fn()
            if kind == 'xpert_test':
                fp[rows] = 2
            done = np.zeros(len(uids), dtype=bool)
            for s in [True, False]:
                these = rows & (smear == s)
                if these.any():
                    res[these], done[these] = run_test(self, m.tests, f'tb_{kind}_smear_{"positive" if s else "negative"}', uids[these])
            self.add_equipment(uids[done], eq)
        mdr = xresult & (m.tb_strain[uids] == m.tb_strain.code('mdr'))
        m.tb_diagnosed_mdr[uids[mdr]] = True
        m.tb_treatment_failure[uids[mdr]] = True
        # TLO bug (kept to match TLO): the new MDR regimen never starts, as the person is still on treatment (so the
        # start HSI does nothing); fix: end the current treatment first
        m.treatment_hsi.schedule(uids[mdr], topen=today, priority=0, level='1a', info=0)
        nxt = on & ~mdr & (months < length)
        self.schedule(uids[nxt], topen=add_months(m.sim, today, int(p.follow_up_interval_months)), priority=0)
        t['fp'][keys] = fp


class HSI_Tb_Start_or_Continue_Ipt(OnePassHSI):
    """ Preventive therapy (IPT, or 3HP for adults from 2019), with an HIV test; screening instead for those with symptoms. `info`: times tried so far """
    TREATMENT_ID = 'Tb_Prevention_Ipt'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def run(self, uids, info):
        m = self.module
        p = m.pars
        occurrences = info + 1
        ok = ~m.tb_on_ipt[uids] & ~m.tb_diagnosed[uids]
        uids, occurrences = uids[ok], occurrences[ok]
        m.refer_for_hiv_test(uids)
        tb_sym, _ = m.symptoms(uids)
        sym = tb_sym.any(axis=1)
        m.screening_hsi.schedule(uids[sym], topen=m.day, tclose=m.day + int(p.screening_appointment_window_days), priority=0, level='1a', facility=0)
        hp3 = ~sym & (m.date.year >= 2019) & (m.sim.demography.age_years[uids] >= p.age_threshold_adult_years)
        avail = np.zeros(len(uids), dtype=bool)
        days = np.where(hp3, p.number_doses_3hp_per_dispensation * 7, p.number_doses_ipt_per_dispensation)
        for rows, item, doses in [(hp3, 'tb_3HP', p.number_doses_3hp_per_dispensation), (~sym & ~hp3, 'tb_ipt', p.number_doses_ipt_per_dispensation)]:
            if rows.any():
                avail[rows] = self.get_consumables(uids[rows], {m.items[item]: doses})
        got = uids[avail]
        m.tb_on_ipt[got] = True
        m.tb_date_ipt[got] = m.day
        m.events.add('continue_ipt', got, m.day + days[avail])
        again = ~sym & ~avail & (occurrences <= p.tb_healthseekingbehaviour_cap)
        self.schedule(uids[again], topen=m.day + int(p.ipt_scheduling_delay_days_min), tclose=m.day + int(p.ipt_scheduling_delay_days_max), priority=0, info=occurrences[again])


class HSI_Tb_EndOfLifeCare(OnePassHSI):
    """ A hospital stay before a TB death, with no effect on it (`info`: the days in a general bed) """
    TREATMENT_ID = 'Tb_PalliativeCare'
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{}]
    BEDDAYS_FOOTPRINT = {'general_bed': 7.5} # TLO's default; each stay has its own (see beddays())

    def beddays(self, uids, info):
        out = np.zeros((len(uids), len(self.hs.beds.types)), dtype=int)
        out[:, self.hs.beds.types.index('general_bed')] = info
        return out

    def run(self, uids, info):
        return None


class DummyTbModule(Module):
    """ TLO's stand-in for Tb in tests: only `tb_inf`, active with a chance at the start and at birth """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Tb'}
    def __init__(self, name='dummytbmodule', active_tb_prev=0.001, **kwargs):
        super().__init__(name=name)
        self.active_tb_prev = active_tb_prev
        self.define_states(ss.CatArr('tb_inf', TB_INF, default='uninfected'))
        self.rng = ss.random(name='dummy_tb')

    def init_post(self):
        super().init_post()
        uids = self.sim.people.alive.uids
        self.tb_inf[uids[self.rng.rvs(uids, repeats=True) < self.active_tb_prev]] = 'active'

    def on_birth(self, mothers, children):
        self.tb_inf[children[self.rng.rvs(children, repeats=True) < self.active_tb_prev]] = 'active'
