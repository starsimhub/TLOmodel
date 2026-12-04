"""
Depression: onset and resolution, self-harm and suicide, diagnosis, talking therapy and anti-depressants (as TLO's
`tlo.methods.depression`)
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.symptommanager import Symptom

__all__ = ['Depression']

logger = logging.getLogger('tlo.methods.depression')
logger.setLevel(logging.INFO)


class Depression(Module):
    """
    Depression, changing every 3 months: onset depends on age, sex, wealth, pregnancy, past episodes and treatment;
    each episode has its own chance of resolving. The depressed may harm themselves (an emergency) or die by suicide.
    Assessment at first appointments (and, for women never diagnosed, at antenatal and postnatal care) leads to
    talking therapy and anti-depressants, refilled monthly.
    """
    INIT_DEPENDENCIES = {'Contraception', 'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}
    CAUSES_OF_DEATH = {'Suicide': Cause('Depression / Self-harm', 'Self-harm')}
    CAUSES_OF_DISABILITY = {'SevereDepression': Cause('Depression / Self-harm', 'Depressive disorders')}
    SYMPTOMS = [Symptom.emergency('Injuries_From_Self_Harm', which='adults')]

    def __init__(self, name='depression', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_Depression', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('de_depr'),
            ss.BoolArr('de_ever_depr'),
            ss.FloatArr('de_date_init_most_rec_depr'),
            ss.FloatArr('de_date_depr_resolved'),
            ss.FloatArr('de_intrinsic_3mo_risk_of_depr_resolution'),
            ss.BoolArr('de_ever_diagnosed_depression'),
            ss.BoolArr('de_on_antidepr'),
            ss.BoolArr('de_ever_talk_ther'),
            ss.BoolArr('de_ever_non_fatal_self_harm_event'),
            ss.BoolArr('de_cc'), # Never set in TLO, so always False
            ss.BoolArr('de_recently_pregnant'),
            ss.FloatArr('ti_self_harm'), # Days of the events TLO schedules for individuals
            ss.FloatArr('ti_suicide'),
        )
        self.rng = ss.random(name='depression')
        self.rng_resolution = ss.choice(a=np.array(self.pars.depr_resolution_rates), name='depr_resolution_rate')
        self.events_tracker = {'SelfHarmEvents': 0, 'SuicideEvents': 0}
        self.talking_therapy_hsi = HSI_Depression_TalkingTherapy(self)
        self.start_hsi = HSI_Depression_Start_Antidepressant(self)
        self.refill_hsi = HSI_Depression_Refill_Antidepressant(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wt = 0.33 * hb.get_daly_weight(932) + 0.66 * hb.get_daly_weight(933) # Severe and moderate episodes
        self.sim.healthsystem.dx_manager.register_dx_test(assess_depression=DxTest('de_depr', sensitivity=p.sensitivity_of_assessment_of_depression))

        uids = self.sim.people.alive.uids
        self.update_recently_pregnant(uids)
        d = self.sim.demography
        age, female, rec = d.age_years[uids], d.sex[uids] == d.sex.code('F'), self.de_recently_pregnant[uids]
        prob = (p.init_pr_depr_m_age1519_no_cc_wealth123 * np.where(self.de_cc[uids], p.init_rp_depr_cc, 1)
                * np.where(self.wealth45(uids), p.init_rp_depr_wealth45, 1)
                * np.where(female & rec, p.init_rp_depr_f_rec_preg, 1) * np.where(female & ~rec, p.init_rp_depr_f_not_rec_preg, 1)
                * np.select([age <= 14, age <= 19, age <= 59], [0, 1.0, p.init_rp_depr_age2059], p.init_rp_depr_agege60) * self.hiv_rr(uids))
        depr = uids[self.rng.rvs(uids) < prob]
        self.start_episode(depr)
        per_year = np.where(female, p.init_rp_ever_depr_per_year_older_f, p.init_rp_ever_depr_per_year_older_m)
        self.de_ever_depr[uids] = self.rng.rvs(uids) < np.where(age > p.age_threshold_depression, age, 0) * per_year
        self.de_ever_depr[depr] = True
        past = uids[self.de_ever_depr[uids] & ~self.de_depr[uids]]
        self.de_date_depr_resolved[past] = -1 # The day before the start
        ever = self.de_ever_depr[uids]
        self.de_ever_diagnosed_depression[uids] = self.rng.rvs(uids) < np.where(ever, p.init_pr_ever_diagnosed_depression, 0)
        diagnosed = self.de_ever_diagnosed_depression[uids]
        self.de_ever_talk_ther[uids] = self.rng.rvs(uids) < p.init_pr_ever_talking_therapy_if_diagnosed * diagnosed
        self.de_ever_non_fatal_self_harm_event[uids] = self.rng.rvs(uids) < p.init_pr_ever_self_harmed_if_ever_depr * ever
        both = depr[self.de_ever_diagnosed_depression[depr]]
        self.de_on_antidepr[both] = self.rng.rvs(both) < p.init_pr_antidepr_curr_depr
        self.regular(self.poll, months=int(p.depression_polling_frequency_months))
        self.regular(self.record, months=3)
        on = self.de_on_antidepr.uids # The refills of those on anti-depressants, over the first month
        topen = np.floor(self.rng.rvs(on) * int(p.antidepr_refill_interval_months) * 30)
        self.sim.healthsystem.schedule(self.refill_hsi, on, topen=topen, tclose=topen + int(p.antidepr_refill_window_days), priority=1)
        return

    def hiv_rr(self, uids):
        """ The relative risk of depression with diagnosed HIV, if Hiv is in the sim (as TLO) """
        hiv = self.sim.custom.get('hiv')
        return np.where(hiv.hv_inf[uids] & hiv.hv_diagnosed[uids], self.pars.rr_depr_hiv, 1) if hiv is not None else 1

    def wealth45(self, uids):
        return self.sim.lifestyle.li_wealth[uids] >= self.sim.lifestyle.li_wealth.code(4)

    def update_recently_pregnant(self, uids):
        """ Pregnant, or pregnant within the last year """
        props = props_of(self.sim)
        today = self.date.to_pandas()
        year_ago = self.day - (today - (today - pd.DateOffset(years=int(self.pars.recently_pregnant_threshold_years)))).days
        self.de_recently_pregnant[uids] = props['is_pregnant'][uids] | (props['date_of_last_pregnancy'][uids] > year_ago)

    def start_episode(self, uids):
        self.de_depr[uids] = True
        self.de_ever_depr[uids] = True
        self.de_date_init_most_rec_depr[uids] = self.day
        self.de_date_depr_resolved[uids] = np.nan
        self.de_intrinsic_3mo_risk_of_depr_resolution[uids] = self.rng_resolution.rvs(uids)

    def step(self):
        self.do_events()
        return

    def poll(self):
        """ TLO's `DepressionPollingEvent`: onset, resolution, stopping anti-depressants, and self-harm and suicide to come """
        p = self.pars
        alive = self.sim.people.alive.uids
        self.update_recently_pregnant(alive)
        d = self.sim.demography
        el = alive[~self.de_depr[alive]]
        age = d.age_years[el]
        prob = (p.base_3m_prob_depr * np.where(self.de_cc[el], p.rr_depr_cc, 1)
                * np.select([age <= 14, age <= 19, age >= 60], [0, p.rr_depr_age1519, p.rr_depr_agege60], 1)
                * np.where(self.wealth45(el), p.rr_depr_wealth45, 1) * np.where(d.sex[el] == d.sex.code('F'), p.rr_depr_female, 1)
                * np.where(self.de_recently_pregnant[el], p.rr_depr_pregnancy, 1) * np.where(self.de_ever_depr[el], p.rr_depr_prev_epis, 1)
                * np.where(self.de_on_antidepr[el], p.rr_depr_on_antidepr, 1) * self.hiv_rr(el))
        onset = el[self.rng.rvs(el) < prob]
        el = alive[self.de_depr[alive]] # Those depressed before this poll
        self.start_episode(onset)

        prob = (self.de_intrinsic_3mo_risk_of_depr_resolution[el] * np.where(self.de_cc[el], p.rr_resol_depr_cc, 1)
                * np.where(self.de_on_antidepr[el], p.rr_resol_depr_on_antidepr, 1) * np.where(self.de_ever_talk_ther[el], p.rr_resol_depr_current_talk_ther, 1))
        resolved = el[self.rng.rvs(el) < prob]
        self.de_depr[resolved] = False
        self.de_date_depr_resolved[resolved] = self.day
        self.de_intrinsic_3mo_risk_of_depr_resolution[resolved] = np.nan

        on = alive[self.de_on_antidepr[alive]]
        self.de_on_antidepr[on[self.rng.rvs(on) < np.where(self.de_depr[on], p.prob_3m_default_antidepr, p.prob_3m_stop_antidepr)]] = False

        depr = alive[self.de_depr[alive]]
        max_days = int(p.selfharm_suicide_event_max_days)
        harm = depr[self.rng.rvs(depr) < p.prob_3m_selfharm_depr]
        self.ti_self_harm[harm] = self.day + np.floor(self.rng.rvs(harm) * max_days)
        prob = p.prob_3m_suicide_depr_m * np.where(d.sex[depr] == d.sex.code('F'), p.rr_suicide_depr_f, 1)
        suicide = depr[self.rng.rvs(depr) < prob]
        self.ti_suicide[suicide] = self.day + np.floor(self.rng.rvs(suicide) * max_days)
        return

    def do_events(self):
        """ Self-harm (TLO's `DepressionSelfHarmEvent`) and suicide (`DepressionSuicideEvent`) due today """
        harm = (self.ti_self_harm == self.day).uids
        if len(harm):
            self.ti_self_harm[harm] = np.nan
            self.events_tracker['SelfHarmEvents'] += len(harm)
            self.de_ever_non_fatal_self_harm_event[harm] = True
            # TLO bug (kept to match TLO): the symptom is never removed, so anyone who has self-harmed seeks emergency care at the onset of any later symptom; fix: give it a duration
            self.sim.symptommanager.change_symptom(harm, 'Injuries_From_Self_Harm', '+', self)
        suicide = (self.ti_suicide == self.day).uids
        if len(suicide):
            self.ti_suicide[suicide] = np.nan
            self.events_tracker['SuicideEvents'] += len(suicide)
            self.sim.demography.do_death(suicide, 'Suicide')
        return

    def record(self):
        """ TLO's `DepressionLoggingEvent`: the 'summary_stats' and 'event_counts' logs """
        alive = self.sim.people.alive.uids
        d = self.sim.demography
        age = d.age_years[alive]
        ge15, male = age >= 15, d.sex[alive] == d.sex.code('M')
        depr, ever = self.de_depr[alive], self.de_ever_depr[alive]
        on, diagnosed = self.de_on_antidepr[alive], self.de_ever_diagnosed_depression[alive]
        n = lambda x: int(np.sum(x))
        div = lambda x, y: float(x / y) if y > 0 else 0.0
        n_ge15, n_ge15_depr, n_ever = n(ge15), n(ge15 & depr), n(ever & ge15)
        logger.info(key='summary_stats', data={
            'prop_ge15_depr': div(n_ge15_depr, n_ge15),
            'prop_ge15_m_depr': div(n(ge15 & male & depr), n(ge15 & male)),
            'prop_ge15_f_depr': div(n(ge15 & ~male & depr), n(ge15 & ~male)),
            'prop_ever_depr': div(n_ever, n_ge15),
            'prop_age_50_ever_depr': div(n((age == 50) & ever), n(age == 50)),
            'p_ever_diagnosed_depression_if_ever_depressed': div(n(diagnosed & ge15), n_ever),
            'prop_antidepr_if_curr_depr': div(n(on & depr & ge15), n_ge15_depr),
            'prop_antidepr_if_ever_depr': div(n(on & ever & ge15), n_ever),
            'prop_ever_talk_ther_if_ever_depr': div(n(self.de_ever_talk_ther[alive] & depr), n_ever),
            'prop_ever_self_harmed': div(n(self.de_ever_non_fatal_self_harm_event[alive]), n_ever),
        })
        logger.info(key='event_counts', data=dict(self.events_tracker))
        self.events_tracker = {'SelfHarmEvents': 0, 'SuicideEvents': 0}

    def schedule_refill(self, uids):
        """ A refill in a month, within a week (TLO's scheduling of `HSI_Depression_Refill_Antidepressant`) """
        p = self.pars
        topen = self.days_from_now(months=int(p.antidepr_refill_interval_months))
        self.sim.healthsystem.schedule(self.refill_hsi, uids, topen=topen, tclose=topen + int(p.antidepr_refill_window_days), priority=1)

    def report_daly_values(self):
        """ The weight of an episode, times the share of the last month spent depressed """
        alive = self.sim.people.alive.uids
        today = self.date.to_pandas()
        month = (today - (today - pd.DateOffset(months=1))).days
        start, end = self.de_date_init_most_rec_depr[alive], self.de_date_depr_resolved[alive]
        any_depr = (start <= self.day) & (np.isnan(end) | (end >= self.day - month))
        days = np.clip(np.fmin(end, self.day) - np.maximum(start, self.day - month), 0, None)
        return np.where(any_depr, days / month * self.daly_wt, 0.0)

    def suspected(self, uids, hsi):
        """ Assessment for depression; those found depressed are diagnosed, and start talking therapy and anti-depressants """
        found = uids[hsi.run_dx_test('assess_depression', uids)]
        self.de_ever_diagnosed_depression[found] = True
        hs = self.sim.healthsystem
        hs.schedule(self.talking_therapy_hsi, found)
        hs.schedule(self.start_hsi, found)

    def do_at_generic_first_appt(self, uids, hsi):
        uids = uids[self.sim.demography.age_years[uids] > self.pars.age_threshold_adult_care]
        self.suspected(uids[self.rng.rvs(uids) < self.pars.pr_assessed_for_depression_in_generic_appt_level1], hsi)

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        self.suspected(uids[self.sim.symptommanager.has(uids, 'Injuries_From_Self_Harm')], hsi)

    def do_on_presentation_to_care(self, uids, hsi):
        """ Assessment at antenatal or postnatal care, with a chance, of women never diagnosed (TLO's function of the same name) """
        if hsi.TREATMENT_ID not in ('AntenatalCare_Outpatient', 'PostnatalCare_Maternal'):
            raise NotImplementedError(hsi.TREATMENT_ID)
        uids = uids[~self.de_ever_diagnosed_depression[uids]]
        self.suspected(uids[self.rng.rvs(uids) < self.pars.pr_assessed_for_depression_for_perinatal_female], hsi)

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        began, resolved = self.de_date_init_most_rec_depr[alive], self.de_date_depr_resolved[alive]
        recent = (began <= self.day) & (np.isnan(resolved) | (resolved >= self.days_from_now(months=-1)))
        return {'number_with_depressive_episode_in_past_month': self.count_by_sex_and_age(recent)}


class HSI_Depression_TalkingTherapy(HSI):
    """ A session of talking therapy, one of a course of up to 5 every 6 months; `info` is the sessions had before """
    TREATMENT_ID = 'Depression_TalkingTherapy'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MentOPD': 1}]

    def apply(self, uids, info):
        m = self.module
        m.de_ever_talk_ther[uids] = True
        more = info + 1 < m.pars.max_talking_therapy_sessions
        self.hs.schedule(self, uids[more], topen=m.days_from_now(months=int(m.pars.talking_therapy_interval_months)), priority=1, info=info[more] + 1)


class HSI_Depression_Start_Antidepressant(HSI):
    """ Start anti-depressants, if available """
    TREATMENT_ID = 'Depression_Treatment'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MentOPD': 1}]

    def apply(self, uids, info):
        m = self.module
        already = m.de_on_antidepr[uids]
        new = uids[~already]
        got = new[self.get_consumables(new, {int(m.pars.anti_depressant_medication_item_code): 761})] # A month at 25 mg a day
        m.de_on_antidepr[got] = True
        m.schedule_refill(got)
        return already # No appointment for someone already on them


class HSI_Depression_Refill_Antidepressant(HSI):
    """ A month's refill of anti-depressants; someone not given them stops taking them """
    TREATMENT_ID = 'Depression_Treatment'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def did_not_run(self, uids, info):
        self.module.de_on_antidepr[uids] = False

    def apply(self, uids, info):
        m = self.module
        off = ~m.de_on_antidepr[uids]
        on = uids[~off]
        got = self.get_consumables(on, {int(m.pars.anti_depressant_medication_item_code): 761})
        m.schedule_refill(on[got])
        m.de_on_antidepr[on[~got]] = False
        return off


def compute_key_outputs_for_last_3_years(parsed_output):
    """

    Helper function that computes the key outputs for the Depression Module. These are computed as averages for the
    last 3 years of the simulation.

    :param parsed_output: The parsed_output returned from `parse_log_file`
    :return: dict containting the key outputs

    """

    depr = parsed_output['tlo.methods.depression']['summary_stats']
    depr.date = (pd.to_datetime(depr['date']))

    # define the period of interest for averages to be the last 3 years of the simulation
    period = (max(depr.date) - pd.DateOffset(years=3)) < depr['date']

    result = dict()

    # Overall prevalence of current moderate/severe depression in people aged 15+
    # (Note that only severe depressions are modelled)

    result['Current prevalence of depression, aged 15+'] = depr.loc[period, 'prop_ge15_depr'].mean()

    result['Current prevalence of depression, aged 15+ males'] = depr.loc[period, 'prop_ge15_m_depr'].mean()

    result['Current prevalence of depression, aged 15+ females'] = depr.loc[period, 'prop_ge15_f_depr'].mean()

    # Ever depression in people age 50:
    result['Ever depression, aged 50y'] = depr.loc[period, 'prop_age_50_ever_depr'].mean()

    # Prevalence of antidepressant use amongst age 15+ year olds ever depressed
    result['Proportion of 15+ ever depressed using anti-depressants, aged 15+y'] = depr.loc[
        period, 'prop_antidepr_if_ever_depr'].mean()

    # Prevalence of antidepressant use amongst people currently depressed
    result['Proportion of 15+ currently depressed using anti-depressants, aged 15+y'] = depr.loc[
        period, 'prop_antidepr_if_curr_depr'].mean()

    # Proportion of those persons ever depressed that have ever been diagnosed
    result['Proportion of those persons ever depressed that have ever been diagnosed'] = \
        depr.loc[period, 'p_ever_diagnosed_depression_if_ever_depressed'].mean()

    # Process the event outputs from the model
    depr_events = parsed_output['tlo.methods.depression']['event_counts']
    depr_events['year'] = pd.to_datetime(depr_events['date']).dt.year
    depr_events = depr_events.groupby(by='year')[['SelfHarmEvents', 'SuicideEvents']].sum()

    # Get population sizes for the
    def get_15plus_pop_by_year(df):
        df = df.copy()
        df['year'] = pd.to_datetime(df['date']).dt.year
        df.drop(columns='date', inplace=True)
        df.set_index('year', drop=True, inplace=True)
        cols_for_15plus = [int(x[0]) >= 15 for x in df.columns.str.strip('+').str.split('-')]
        return df[df.columns[cols_for_15plus]].sum(axis=1)

    tot_pop = \
        get_15plus_pop_by_year(
            parsed_output['tlo.methods.demography']['age_range_m']
        ) + \
        get_15plus_pop_by_year(
            parsed_output['tlo.methods.demography']['age_range_f']
        )

    depr_event_rate = depr_events.div(tot_pop, axis=0)

    # Rate of serious non fatal self harm incidents per 100,000 adults age 15+ per year
    result['Rate of non-fatal self-harm incidence per 100k persons aged 15+'] = 1e5 * depr_event_rate[
        'SelfHarmEvents'].mean()

    # Rate of suicide per 100,000 adults age 15+ per year
    result['Rate of suicide incidence per 100k persons aged 15+'] = 1e5 * depr_event_rate[
        'SuicideEvents'].mean()

    return result
