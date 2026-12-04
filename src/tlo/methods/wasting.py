"""
Wasting: acute malnutrition in children under 5, its detection at growth monitoring and first appointments, and its
treatment (as TLO's `tlo.methods.wasting`)

A child's weight-for-height (WHZ) category, mid-upper arm circumference (MUAC) category and nutritional oedema give
their state: severe acute malnutrition (SAM), moderate (MAM) or well. Each month some well children become moderately
wasted; moderate wasting progresses to severe or recovers naturally, severe wasting recovers to MAM or (untreated SAM)
kills. Treatment (supplementary feeding for MAM, outpatient or in-patient care for SAM) replaces the natural course.
"""
import numpy as np
import pandas as pd
import starsim as ss
from scipy.stats import norm
from tlo import logging

from tlo.core import DAYS_IN_YEAR, Cause, Module, read_pars, resources
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.symptommanager import Symptom

__all__ = ['Wasting']

logger = logging.getLogger('tlo.methods.wasting')
logger.setLevel(logging.INFO)

WHZ = ['WHZ<-3', '-3<=WHZ<-2', 'WHZ>=-2']
AM = ['SAM', 'MAM', 'well']
MUAC = ['<115mm', '[115-125)mm', '>=125mm']
TREATMENTS = ['standard_RUTF', 'soy_RUSF', 'CSB++', 'inpatient_care', 'none', 'not_applicable']
AGE_GROUPS = ['0y', '1y', '2y', '3y', '4y', '5+y']
RECOVERY_OPTIONS = ['mod_MAM_nat_full_recov', 'mod_SAM_nat_recov_to_MAM', 'sev_SAM_nat_recov_to_MAM', 'mod_MAM_tx_full_recov',
                    'mod_SAM_tx_full_recov', 'mod_SAM_tx_recov_to_MAM', 'sev_SAM_tx_full_recov', 'sev_SAM_tx_recov_to_MAM',
                    'mod_not_yet_recovered', 'sev_not_yet_recovered']
AGE_EDGES = np.array([0, 0.5, 1, 2, 3, 4, 5]) # The age groups of the models: <0.5, 0.5-1, 1-2, 2-3, 3-4, 4-5 years
PREVALENCE_GROUPS = [(0, 5), (6, 11), (12, 23), (24, 35), (36, 47), (48, 59)] # In months, for the prevalence log
GM_EQUIPMENT = {'Height Pole (Stadiometer)', 'Weighing scale', 'MUAC tape', 'Development milestone charts'}


def by_age_group(age, values, beyond=0.0):
    """ The value for each person's age group (AGE_EDGES), or `beyond` from age 5 """
    i = np.searchsorted(AGE_EDGES, age, side='right') - 1
    return np.append(np.asarray(values, dtype=float), beyond)[np.clip(i, 0, len(AGE_EDGES) - 1)]


def preterm_and_size_rr(props, uids, sga_term, sga_preterm, aga_preterm):
    """ The relative risk by size for gestational age and prematurity (used by Wasting and Stunting) """
    size = props['nb_size_for_gestational_age']
    sga, aga = size[uids] == size.code('small_for_gestational_age'), size[uids] == size.code('average_for_gestational_age')
    preterm = props['nb_late_preterm'][uids] | props['nb_early_preterm'][uids]
    return np.where(sga & ~preterm, sga_term, 1.0) * np.where(sga & preterm, sga_preterm, 1.0) * np.where(aga & preterm, aga_preterm, 1.0)


class Wasting(Module):
    """ Acute malnutrition (wasting) in children under 5: incidence, progression, recovery, death, detection and treatment """
    INIT_DEPENDENCIES = {'Demography', 'HealthBurden', 'NewbornOutcomes', 'SymptomManager'}
    CAUSES_OF_DEATH = {'Severe Acute Malnutrition': Cause('Childhood Undernutrition', 'Protein-energy malnutrition')}
    CAUSES_OF_DISABILITY = {'Severe Acute Malnutrition': Cause('Childhood Undernutrition', 'Protein-energy malnutrition')}

    def __init__(self, name='wasting', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_Wasting', sheet='parameter_values'))
        self.update_pars(**kwargs)
        p = self.pars
        self.SYMPTOMS = [Symptom('weight_loss', odds_ratio_health_seeking_in_children=p.odds_ratio_health_seeking_wasting_children)]
        self.define_states(
            ss.BoolArr('un_ever_wasted'),
            ss.CatArr('un_WHZ_category', WHZ, default='WHZ>=-2'),
            ss.FloatArr('un_last_wasting_date_of_onset'),
            ss.CatArr('un_clinical_acute_malnutrition', AM, default='well'),
            ss.BoolArr('un_am_nutritional_oedema'),
            ss.CatArr('un_am_MUAC_category', MUAC, default='>=125mm'),
            ss.BoolArr('un_sam_with_complications'),
            ss.FloatArr('un_sam_death_date'), # The dates of TLO's scheduled events, which happen if they are still this date
            ss.FloatArr('un_am_recovery_date'),
            ss.FloatArr('un_am_tx_start_date'),
            ss.CatArr('un_am_treatment_type', TREATMENTS, default='not_applicable'),
            ss.FloatArr('un_am_discharge_date'),
            ss.FloatArr('un_recov_to_mam_date'),
            ss.FloatArr('un_full_recov_date'),
            ss.FloatArr('un_progression_date'),
            ss.FloatArr('un_last_nonemergency_appt_date'),
            ss.FloatArr('un_last_growth_monitoring_appt_date'),
        )
        self.rng = ss.random(name='wasting')
        self.rng_draw = ss.random(name='wasting_draws') # Choices among several outcomes, and days
        self.reset_trackers()
        self.growth_monitoring = HSI_Wasting_GrowthMonitoring(self)
        self.sfp = HSI_Wasting_SupplementaryFeedingProgramme_MAM(self)
        self.otp = HSI_Wasting_OutpatientTherapeuticProgramme_SAM(self)
        self.itc = HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM(self)
        return

    def reset_trackers(self):
        self.incidence = np.zeros((len(AGE_GROUPS), len(WHZ)), dtype=int) # New cases by age group and WHZ category
        self.lengths = np.zeros((2, len(AGE_GROUPS), len(RECOVERY_OPTIONS))) # Sum and number of the lengths of episodes at recovery

    def init_post(self):
        super().init_post()
        p = self.pars
        self.props = props_of(self.sim)
        # The monthly progression to severe wasting, adjusted to the duration of untreated moderate wasting (as TLO)
        p.progression_severe_wasting_by_agegp = [s / 30.4375 * p.duration_of_untreated_mod_wasting for s in p.progression_severe_wasting_monthly_by_agegp]
        hb = self.other('healthburden')
        self.daly_wts = {k: hb.get_daly_weight(c) for k, c in [('mod_wasting_with_oedema', 461), ('sev_wasting_w/o_oedema', 462), ('sev_wasting_with_oedema', 463)]}
        code = self.sim.healthsystem.get_item_code_from_item_name
        spread, sam = code('Therapeutic spread, sachet 92g/CAR-150'), code('SAM medicines')
        self.cons = dict(SFP={code('Corn Soya Blend (or Supercereal - CSB++)'): 3000 * 3}, OTP={spread: 20 * 7}, OTP_opt={sam: 1},
                         ITC={code('F-75 therapeutic milk, 102.5 g'): 102.5 * 24, spread: 3 * 4}, ITC_opt={spread: 20 * 7, sam: 1})

        ppl = self.sim.people
        uids = ppl.alive.uids
        under5 = uids[ppl.age[uids] < 5]
        # The incidence model is scaled so that the mean among well children under 6 months is the base rate (all well at this point, as in TLO)
        ref = under5[ppl.age[under5] < 0.5]
        mean = self.incidence_rr(ref).mean() if len(ref) else np.nan
        self.incidence_intercept = p.base_overall_inc_rate_wasting / mean if mean > 0 else p.base_overall_inc_rate_wasting

        age = ppl.age[under5]
        wasted = under5[self.rng.rvs(under5) < by_age_group(age, p.prev_init_any_by_agegp)]
        frac = np.array(p.prev_init_sev_by_agegp) / np.array(p.prev_init_any_by_agegp)
        severe = self.rng.rvs(wasted) < by_age_group(ppl.age[wasted], frac)
        self.un_WHZ_category[wasted] = np.where(severe, 0, 1)
        mod_days, sev_days = self.untreated_days('-3<=WHZ<-2'), self.untreated_days('WHZ<-3')
        u = self.rng_draw.rvs(wasted)
        ago = np.where(severe, mod_days + np.floor(u * (sev_days - 1)), np.floor(u * (mod_days - 1))) # TLO's randint(min, max - 1)
        self.un_last_wasting_date_of_onset[wasted] = self.day - ago
        self.un_ever_wasted[wasted] = True
        # TLO bug (kept to match TLO): the starting cases get no natural progression or recovery (only a death, for some SAM), so they last until treated, dead or 5; fix: schedule them as the poll does
        self.clinical_signs(under5)
        months = int(p.wasting_incidence_polling_freq_months)
        self.regular(self.log, years=1)
        self.regular(self.poll, months=months, start=pd.DateOffset(months=months))

        # Growth monitoring for every child under 5, on a random day within the interval for their age
        freq = self.monitoring_interval(age)
        days = np.floor(self.rng_draw.rvs(under5) * np.maximum(0, freq - 2)).astype(int)
        go = age + days / DAYS_IN_YEAR < p.max_age_child_wasting
        self.schedule_growth_monitoring(under5[go], self.day + days[go], age[go])
        return

    def untreated_days(self, whz):
        """ The duration of an untreated episode of moderate or severe wasting (TLO's `length_of_untreated_wasting()`) """
        p = self.pars
        return int(max(p.min_days_duration_of_wasting, p.duration_of_untreated_mod_wasting if whz == '-3<=WHZ<-2' else p.duration_of_untreated_sev_wasting))

    def monitoring_interval(self, age):
        """ The days between growth-monitoring visits, by age """
        f = self.pars.growth_monitoring_frequency_days_agecat
        return np.where(age < 1, f[0], np.where(age < 2, f[1], f[2]))

    def schedule_growth_monitoring(self, uids, days, age):
        """ Growth monitoring on these days; whether the child will attend is drawn now, by their current age (as TLO), and kept as the entry's info """
        if not len(uids):
            return
        probs = self.pars.growth_monitoring_attendance_prob_agecat
        attends = self.rng.rvs(uids) < np.where(age < 1, probs[0], np.where(age < 2, probs[1], probs[2]))
        hs = self.sim.healthsystem
        for d in np.unique(days):
            rows = days == d
            hs.schedule(self.growth_monitoring, uids[rows], topen=int(d), priority=2, info=attends[rows].astype(int))

    def incidence_rr(self, uids):
        """ The relative chance of becoming wasted (TLO's unscaled `wasting_incidence_lm`) """
        p, props = self.pars, self.props
        rr = by_age_group(self.sim.people.age[uids], p.rr_inc_rate_wasting_by_agegp, beyond=1.0)
        rr *= preterm_and_size_rr(props, uids, p.rr_wasting_SGA_and_term, p.rr_wasting_SGA_and_preterm, p.rr_wasting_AGA_and_preterm)
        wealth = props['li_wealth'][uids]
        return rr * np.where(wealth == 1, 1.0, (wealth - 1) ** p.rr_wasting_wealth_level)

    def clinical_signs(self, uids):
        """
        After a change of WHZ: MUAC (for those aged 6-59 months), oedema, and the resulting state (TLO's
        `clinical_signs_acute_malnutrition()`); for SAM, complications and perhaps a death
        """
        p = self.pars
        uids = ss.uids(uids)
        age = self.sim.people.age[uids]
        whz = self.un_WHZ_category[uids]
        older = (age >= 0.5) & (age < 5)
        well_muac = norm(loc=p['MUAC_distribution_WHZ>=-2'][0], scale=p['MUAC_distribution_WHZ>=-2'][1])
        over115, over125 = well_muac.sf(11.5), well_muac.sf(12.5)
        muac_probs = {0: [p['proportion_WHZ<-3_with_MUAC<115mm'], 1 - p['proportion_WHZ<-3_with_MUAC<115mm'], 0.0],
                      1: [p['proportion_-3<=WHZ<-2_with_MUAC<115mm'], p['proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm'],
                          1 - p['proportion_-3<=WHZ<-2_with_MUAC<115mm'] - p['proportion_-3<=WHZ<-2_with_MUAC_[115-125)mm']],
                      2: [1 - over115, over115 - over125, over125]}
        u = self.rng_draw.rvs(uids)
        for w, probs in muac_probs.items():
            rows = older & (whz == w)
            self.un_am_MUAC_category[uids[rows]] = np.searchsorted(np.cumsum(probs)[:-1], u[rows], side='right')
        wasted = whz != 2
        p_oedema = np.where(wasted, p['proportion_WHZ<-2_with_oedema'], p.prevalence_nutritional_oedema * (1 - p['proportion_oedema_with_WHZ<-2']) / p.proportion_normal_whz)
        oedema = self.rng.rvs(uids) < p_oedema
        self.un_am_nutritional_oedema[uids] = oedema

        muac = self.un_am_MUAC_category[uids]
        well = (whz == 2) & (muac == 2) & ~oedema
        sam = ~well & ((muac == 0) | (whz == 0) | oedema)
        self.un_clinical_acute_malnutrition[uids] = np.where(well, 2, np.where(sam, 0, 1))
        self.un_am_treatment_type[uids[~well]] = 'none'
        self.un_am_recovery_date[uids[~well]] = np.nan
        sm = self.sim.symptommanager
        sam_uids = uids[sam]
        sm.change_symptom(sam_uids, 'weight_loss', '+', self)
        self.un_sam_with_complications[sam_uids] = self.rng.rvs(sam_uids) < p.prob_complications_in_SAM
        dies = sam_uids[self.rng.rvs(sam_uids) < p.base_death_rate_untreated_SAM * by_age_group(age[sam], p.rr_death_rate_by_agegp, beyond=1.0)]
        self.un_sam_death_date[dies] = self.day + int(min(p.duration_of_untreated_mod_wasting - 1, p.duration_of_untreated_sev_wasting - 1, p.duration_sam_to_death))
        self.un_progression_date[dies] = np.nan
        rest = uids[~sam]
        self.un_sam_with_complications[rest] = False
        sm.clear_symptoms(rest, self)
        return

    def step(self):
        """ The events TLO schedules for individuals, due today """
        self.deaths()
        self.progressions()
        self.recoveries_to_mam()
        self.full_recoveries()
        return

    def poll(self):
        """ TLO's `Wasting_IncidencePoll`: new moderate wasting, onset some day in the past month, and its natural course """
        p = self.pars
        ppl = self.sim.people
        today = self.date.to_pandas()
        days_in_month = (today - pd.DateOffset(days=1)).days_in_month
        alive = ppl.alive.uids
        recov = self.un_am_recovery_date[alive]
        ok = (ppl.age[alive] < p.max_age_child_wasting) & (self.un_clinical_acute_malnutrition[alive] == 2) & np.isnan(self.un_am_tx_start_date[alive])
        ok &= np.isnan(recov) | (recov < self.day - (p.min_days_to_relapse + days_in_month))
        elig = alive[ok]
        new = elig[self.rng.rvs(elig) < self.incidence_intercept * self.incidence_rr(elig)]
        self.un_ever_wasted[new] = True
        self.un_last_wasting_date_of_onset[new] = self.day - (1 + np.floor(self.rng_draw.rvs(new) * (days_in_month - 1)))
        self.un_WHZ_category[new] = '-3<=WHZ<-2'
        np.add.at(self.incidence, (np.minimum(self.sim.demography.age_years[new], 5), 1), 1)
        self.clinical_signs(new)
        progresses = self.rng.rvs(new) < by_age_group(ppl.age[new], p.progression_severe_wasting_by_agegp)
        outcome = self.un_last_wasting_date_of_onset[new] + self.untreated_days('-3<=WHZ<-2')
        self.un_progression_date[new[progresses]] = outcome[progresses]
        mam = self.un_clinical_acute_malnutrition[new] == 1
        self.un_full_recov_date[new[~progresses & mam]] = outcome[~progresses & mam]
        self.un_recov_to_mam_date[new[~progresses & ~mam]] = outcome[~progresses & ~mam]
        return

    def being_treated(self, uids):
        """ Whether each person's current episode is being treated (TLO: onset < treatment start < today) """
        onset, tx = self.un_last_wasting_date_of_onset[uids], self.un_am_tx_start_date[uids]
        return (onset < tx) & (tx < self.day)

    def deaths(self):
        """ TLO's `Wasting_SevereAcuteMalnutritionDeath_Event`: death, unless recovered or discharged since """
        due = (self.un_sam_death_date == self.day).uids
        dies = due[np.isnan(self.un_am_recovery_date[due]) & ~(self.un_am_discharge_date[due] > self.un_am_tx_start_date[due])]
        self.sim.demography.do_death(dies, 'Severe Acute Malnutrition')

    def progressions(self):
        """ TLO's `Wasting_ProgressionToSevere_Event`: moderate to severe wasting, unless treated or changed since """
        p = self.pars
        due = (self.un_progression_date == self.day).uids
        due = due[(self.sim.people.age[due] < p.max_age_child_wasting) & (self.un_WHZ_category[due] == 1) & ~self.being_treated(due)]
        if not len(due):
            return
        self.un_progression_date[due] = np.nan
        self.un_WHZ_category[due] = 'WHZ<-3'
        self.clinical_signs(due)
        np.add.at(self.incidence, (np.minimum(self.sim.demography.age_years[due], 5), 0), 1)
        recover = due[np.isnan(self.un_sam_death_date[due])]
        self.un_recov_to_mam_date[recover] = self.day + self.untreated_days('WHZ<-3')

    def track_length(self, uids, options):
        """ Add the lengths of these episodes, so far, to the tracker of lengths at recovery """
        rows = np.minimum(self.sim.demography.age_years[uids], 5)
        days = self.day - self.un_last_wasting_date_of_onset[uids]
        for opt in np.unique(options):
            if opt in RECOVERY_OPTIONS: # TLO would fail on an option it doesn't track (none arises)
                these = options == opt
                np.add.at(self.lengths, (0, rows[these], RECOVERY_OPTIONS.index(opt)), days[these])
                np.add.at(self.lengths, (1, rows[these], RECOVERY_OPTIONS.index(opt)), 1)

    def full_recoveries(self):
        """ TLO's `Wasting_FullRecovery_Event`: back to well """
        due = (self.un_full_recov_date == self.day).uids
        if not len(due):
            return
        how = np.where(np.isnan(self.un_am_tx_start_date[due]), 'nat', 'tx')
        whz = self.un_WHZ_category[due]
        wasted = whz != 2
        options = np.char.add(np.char.add(np.char.add(np.where(whz == 1, 'mod_', 'sev_'), self.un_clinical_acute_malnutrition.labels(due).astype(str)), '_'), np.char.add(how, '_full_recov'))
        self.track_length(due[wasted], options[wasted])
        self.un_am_recovery_date[due] = self.day
        self.un_WHZ_category[due] = 'WHZ>=-2'
        self.un_clinical_acute_malnutrition[due] = 'well'
        self.un_am_nutritional_oedema[due] = False
        self.un_am_MUAC_category[due] = '>=125mm'
        self.un_sam_with_complications[due] = False
        for arr in [self.un_full_recov_date, self.un_sam_death_date, self.un_am_tx_start_date]:
            arr[due] = np.nan
        self.un_am_treatment_type[due] = 'not_applicable'
        self.sim.symptommanager.clear_symptoms(due, self)

    def recoveries_to_mam(self):
        """ TLO's `Wasting_RecoveryToMAM_Event`: from SAM to MAM (by MUAC, WHZ or both), then the natural course of MAM """
        p = self.pars
        due = (self.un_recov_to_mam_date == self.day).uids
        due = due[self.un_clinical_acute_malnutrition[due] == 0]
        if not len(due):
            return
        how = np.where(np.isnan(self.un_am_tx_start_date[due]), 'nat', 'tx')
        whz = self.un_WHZ_category[due]
        normal = whz == 2
        self.un_am_MUAC_category[due[normal]] = '[115-125)mm' # MAM by MUAC only
        probs = np.cumsum([p['proportion_mam_with_MUAC_[115-125)mm_and_normal_whz'], p['proportion_mam_with_MUAC_[115-125)mm_and_-3<=WHZ<-2']])
        kind = np.searchsorted(probs, self.rng_draw.rvs(due), side='right') # 0: by MUAC only, 1: by MUAC and WHZ, 2: by WHZ only
        by_muac = ~normal & (kind == 0)
        options = np.char.add(np.char.add(np.where(whz == 1, 'mod_SAM_', 'sev_SAM_'), how), '_recov_to_MAM')
        self.track_length(due[by_muac], options[by_muac])
        self.un_WHZ_category[due[by_muac]] = 'WHZ>=-2'
        self.un_WHZ_category[due[~normal & (kind > 0)]] = '-3<=WHZ<-2'
        self.un_am_MUAC_category[due[~normal & (kind < 2)]] = '[115-125)mm'
        self.un_am_MUAC_category[due[~normal & (kind == 2)]] = '>=125mm'
        self.un_clinical_acute_malnutrition[due] = 'MAM'
        self.un_am_nutritional_oedema[due] = False
        self.un_sam_with_complications[due] = False
        for arr in [self.un_recov_to_mam_date, self.un_sam_death_date, self.un_am_tx_start_date]:
            arr[due] = np.nan
        self.un_am_treatment_type[due] = 'none'
        self.sim.symptommanager.clear_symptoms(due, self)
        outcome = self.day + self.untreated_days('-3<=WHZ<-2')
        progresses = (self.rng.rvs(due) < by_age_group(self.sim.people.age[due], p.progression_severe_wasting_by_agegp)) & (self.un_WHZ_category[due] == 1)
        self.un_progression_date[due[progresses]] = outcome
        self.un_full_recov_date[due[~progresses]] = outcome

    def do_when_am_treatment(self, uids, treatment):
        """ Treatment replaces the natural course: its outcome on discharge, and follow-up feeding (TLO's `do_when_am_treatment()`) """
        p = self.pars
        hs = self.sim.healthsystem
        for arr in [self.un_recov_to_mam_date, self.un_full_recov_date, self.un_progression_date, self.un_sam_death_date, self.un_am_discharge_date]:
            arr[uids] = np.nan
        self.un_am_tx_start_date[uids] = self.day
        weeks = dict(SFP=p.tx_length_weeks_SuppFeedingMAM, OTP=p.tx_length_weeks_OutpatientSAM, ITC=p.tx_length_weeks_InpatientSAM)[treatment]
        outcome = self.day + int(weeks * 7)
        kind = self.un_am_treatment_type[uids]
        if treatment == 'SFP':
            rate = np.where(kind == self.un_am_treatment_type.code('soy_RUSF'), p.recovery_rate_with_soy_RUSF, p['recovery_rate_with_CSB++'])
            recover = (self.un_clinical_acute_malnutrition[uids] == 2) | (self.rng.rvs(uids) < rate)
        else:
            rate = np.where(kind == self.un_am_treatment_type.code('standard_RUTF'), p.recovery_rate_with_standard_RUTF, p.recovery_rate_with_inpatient_care)
            recover = self.rng.rvs(uids) < rate
        self.un_am_discharge_date[uids[recover]] = outcome
        self.un_full_recov_date[uids[recover]] = outcome
        if treatment == 'SFP':
            hs.schedule(self.sfp, uids[~recover], topen=outcome, priority=0) # Still MAM: another round of feeding
            return
        hs.schedule(self.sfp, uids[recover], topen=outcome, priority=0)
        rest = uids[~recover]
        dies = self.rng.rvs(rest) < p.prob_death_after_SAMcare
        self.un_sam_death_date[rest[dies]] = outcome
        to_mam = rest[~dies]
        self.un_am_discharge_date[to_mam] = outcome
        self.un_recov_to_mam_date[to_mam] = outcome
        hs.schedule(self.sfp, to_mam, topen=outcome, priority=0)

    def treat_by_diagnosis(self, uids):
        """ Feeding for MAM, outpatient care for uncomplicated SAM, in-patient care for complicated SAM (diagnosis is perfect, as TLO) """
        state = self.un_clinical_acute_malnutrition[uids]
        compl = self.un_sam_with_complications[uids]
        hs = self.sim.healthsystem
        hs.schedule(self.sfp, uids[state == 1], priority=0)
        hs.schedule(self.otp, uids[(state == 0) & ~compl], priority=0)
        hs.schedule(self.itc, uids[(state == 0) & compl], priority=0)

    def do_at_generic_first_appt(self, uids, hsi):
        """ Assess a child under 5 for acute malnutrition, unless treated or assessed already today """
        p = self.pars
        uids = uids[(self.sim.demography.age_years[uids] < p.max_age_child_wasting) & ~self.being_treated(uids)
                    & (self.un_last_nonemergency_appt_date[uids] != self.day) & (self.un_last_growth_monitoring_appt_date[uids] != self.day)]
        self.un_last_nonemergency_appt_date[uids] = self.day
        self.treat_by_diagnosis(uids)

    def report_daly_values(self):
        """ The disability of severe wasting, and of moderate wasting with oedema, for everyone alive """
        alive = self.sim.people.alive.uids
        whz, oedema = self.un_WHZ_category[alive], self.un_am_nutritional_oedema[alive]
        w = self.daly_wts
        out = np.where((whz == 0) & oedema, w['sev_wasting_with_oedema'], np.where(whz == 0, w['sev_wasting_w/o_oedema'], 0.0))
        out[(whz == 1) & oedema] = w['mod_wasting_with_oedema']
        return out

    def log(self):
        """ TLO's `Wasting_LoggingEvent`: incidence and lengths since the last log (not at the start), and prevalence """
        ppl = self.sim.people
        alive = ppl.alive.uids
        age = ppl.age[alive]
        years = self.sim.demography.age_years[alive]
        whz = self.un_WHZ_category[alive]
        under5 = age < 5
        if self.day > 0:
            logger.info(key='wasting_incidence_count', data={s: dict(zip(AGE_GROUPS, self.incidence[:, j].tolist())) for j, s in enumerate(WHZ)},
                        description='Moderate wasting incidence cases are logged for the previous month, while severe wasting incidence cases are logged for the current month.')
            total, n = self.lengths
            avg = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
            length = self.day - self.un_last_wasting_date_of_onset[alive]
            for j, w in [(RECOVERY_OPTIONS.index('mod_not_yet_recovered'), 1), (RECOVERY_OPTIONS.index('sev_not_yet_recovered'), 0)]:
                for a in range(6):
                    rows = (whz == w) & ((under5 & (years == a)) if a < 5 else ~under5)
                    avg[a, j] = length[rows].mean() if rows.any() else 0
            logger.info(key='wasting_length_avg', data={opt: dict(zip(AGE_GROUPS, avg[:, j].tolist())) for j, opt in enumerate(RECOVERY_OPTIONS)})
            self.reset_trackers()

        prev, sizes = {}, {}
        for lo, hi in PREVALENCE_GROUPS:
            rows = under5 & (age >= lo / 12) & (age < (1 + hi) / 12)
            n, n_mod, n_sev = int(rows.sum()), int((rows & (whz == 1)).sum()), int((rows & (whz == 0)).sum())
            sizes[f'total__{lo}_{hi}mo'] = n
            prev[f'mod__{lo}_{hi}mo'] = n_mod / n if n else 0
            prev[f'sev__{lo}_{hi}mo'] = n_sev / n if n else 0
            sizes[f'mod__{lo}_{hi}mo'], sizes[f'sev__{lo}_{hi}mo'] = n_mod, n_sev
        n5, n_mod5, n_sev5 = int((~under5).sum()), int((~under5 & (whz == 1)).sum()), int((~under5 & (whz == 0)).sum())
        prev['mod__5y+'], prev['sev__5y+'] = n_mod5 / n5, n_sev5 / n5
        sizes.update({'mod__5y+': n_mod5, 'sev__5y+': n_sev5, 'total__5y+': n5})
        nu, n_mod, n_sev = int(under5.sum()), int((under5 & (whz == 1)).sum()), int((under5 & (whz == 0)).sum())
        prev['total_mod_under5_prop'], prev['total_sev_under5_prop'] = n_mod / nu, n_sev / nu
        sizes.update({'mod__under5': n_mod, 'sev__under5': n_sev, 'total__under5': nu})
        logger.info(key='wasting_prevalence_props', data=prev)
        logger.info(key='pop sizes', data=sizes)

    def on_birth(self, mothers, children):
        """ The first growth monitoring, at 6 weeks """
        self.schedule_growth_monitoring(children, np.full(len(children), self.day + int(self.pars.growth_monitoring_first)), np.zeros(len(children)))

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        under5 = self.sim.people.age[alive] < self.pars.max_age_child_wasting
        if not under5.any():
            return {'number_moderate': 0.0, 'number_severe': 0.0}
        whz = self.un_WHZ_category
        count = lambda c: self.count_by_sex_and_age(under5 & (whz[alive] == whz.code(c)))
        return {'number_under_5_with_wasting_by_category': {'mod_wasted': count('-3<=WHZ<-2'), 'sev_wasted': count('WHZ<-3')}}


class HSI_Wasting_GrowthMonitoring(HSI):
    """ Growth monitoring: the next visit is booked; if the child attends (`info`), they are measured and sent for treatment if malnourished """
    TREATMENT_ID = 'Undernutrition_GrowthMonitoring'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        age = self.sim.people.age[uids]
        blank = age >= p.max_age_child_wasting
        nxt = ~blank
        freq = m.monitoring_interval(age)
        nxt &= age + freq / DAYS_IN_YEAR < p.max_age_child_wasting
        m.schedule_growth_monitoring(uids[nxt], m.day + freq[nxt], age[nxt])
        blank |= info == 0 # Didn't come
        go = ~blank & ~m.being_treated(uids) & (m.un_last_nonemergency_appt_date[uids] != m.day)
        assess = uids[go]
        m.un_last_growth_monitoring_appt_date[assess] = m.day
        self.add_equipment(assess, GM_EQUIPMENT)
        m.treat_by_diagnosis(assess)
        return blank


class HSI_Wasting_SupplementaryFeedingProgramme_MAM(HSI):
    """ Supplementary feeding for MAM, if the food is available """
    TREATMENT_ID = 'Undernutrition_Feeding_Supplementary'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Under5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        ok = uids[self.get_consumables(uids, m.cons['SFP'])]
        self.add_equipment(ok, GM_EQUIPMENT | {'Measuring Cup', 'Mixing Bowls'})
        m.un_am_treatment_type[ok] = 'CSB++'
        m.do_when_am_treatment(ok, 'SFP')


class HSI_Wasting_OutpatientTherapeuticProgramme_SAM(HSI):
    """ Outpatient care (therapeutic food) for uncomplicated SAM, if available """
    TREATMENT_ID = 'Undernutrition_Feeding_Outpatient'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'U5Malnutr': 1}]
    TREATMENT, TYPE, CONS = 'OTP', 'standard_RUTF', 'OTP'

    def apply(self, uids, info):
        m = self.module
        ok = uids[self.get_consumables(uids, m.cons[self.CONS], optional_item_codes=m.cons[f'{self.CONS}_opt'])]
        self.add_equipment(ok, GM_EQUIPMENT)
        m.un_am_treatment_type[ok] = self.TYPE
        m.do_when_am_treatment(ok, self.TREATMENT)


class HSI_Wasting_InpatientTherapeuticCare_ComplicatedSAM(HSI_Wasting_OutpatientTherapeuticProgramme_SAM):
    """ In-patient care for complicated SAM, if available """
    TREATMENT_ID = 'Undernutrition_Feeding_Inpatient'
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{'U5Malnutr': 1}]
    BEDDAYS_FOOTPRINT = {'general_bed': 7}
    TREATMENT, TYPE, CONS = 'ITC', 'inpatient_care', 'ITC'
