"""
Acute lower respiratory infections in children (as TLO's `tlo.methods.alri`): pneumonia or other ALRI caused by one of
16 pathogens (perhaps with a bacterial co-infection), with complications (pulmonary, sepsis, hypoxaemia) that make death
possible, and treatment at any facility level, by IMCI classification (from symptoms, or pulse oximetry when there is
oxygen for it), with antibiotics and oxygen, referral upwards or to in-patient care when something is missing.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import DAYS_IN_YEAR, Cause, DateArr, Module, read_pars, resources
from tlo.methods.diarrhoea import first_outcome, one_by_one
from tlo.methods.healthsystem import HSI
from tlo.lm import props_of
from tlo.methods.symptommanager import Symptom

__all__ = ['Alri']

logger = logging.getLogger('tlo.methods.alri')
logger.setLevel(logging.INFO)

VIRAL = ['RSV', 'Rhinovirus', 'HMPV', 'Parainfluenza', 'Influenza', 'other_viral_pathogens']
BACTERIAL = ['Strep_pneumoniae_PCV13', 'Strep_pneumoniae_non_PCV13', 'Hib', 'H.influenzae_non_type_b', 'Staph_aureus',
             'Enterobacteriaceae', 'other_Strepto_Enterococci', 'other_bacterial_pathogens']
PATHOGENS = sorted(VIRAL + BACTERIAL + ['P.jirovecii', 'other_pathogens_NoS'])
DISEASE_TYPES = ['other_alri', 'pneumonia']
COMPLICATIONS = sorted(['pneumothorax', 'pleural_effusion', 'empyema', 'lung_abscess', 'sepsis', 'hypoxaemia'])
PULMONARY = ['pneumothorax', 'pleural_effusion', 'lung_abscess', 'empyema']
SYMPTOMS = ['cough', 'difficult_breathing', 'cyanosis', 'fever', 'tachypnoea', 'chest_indrawing', 'danger_signs']
SPO2 = ['<90%', '90-92%', '>=93%']
LEVELS = ['0', '1a', '1b', '2'] # The facility levels at which care is given
AGE_GROUPS = ['0', '1', '2-4', '5+'] # Of the trackers, by age in years
TRACKERS = ['incident_cases', 'recovered_cases', 'cured_cases', 'deaths', 'deaths_among_persons_with_SpO2<90%', 'seeking_care', 'treated',
            'pulmonary_complication_cases', 'systemic_complication_cases', 'hypoxaemic_cases']
BY_AGE_AND_PATHOGEN = ['incident_cases', 'recovered_cases', 'cured_cases', 'deaths']
IV_ANTIBIOTICS = ('1st_line_IV_antibiotics', 'Benzylpenicillin_gentamicin_therapy_for_severe_pneumonia')
to_odds = lambda pr: pr / (1.0 - pr)
to_prob = lambda odds: odds / (1.0 + odds)


def imci_classification(young, has):
    """ The true IMCI classification from symptoms (TLO's `get_imci_classification_based_on_symptoms()`), for one child; `has(s)` tells their symptoms """
    if young: # Under 2 months
        return 'danger_signs_pneumonia' if has('chest_indrawing') or has('danger_signs') else 'fast_breathing_pneumonia' if has('tachypnoea') else 'cough_or_cold'
    return ('danger_signs_pneumonia' if has('danger_signs') else 'chest_indrawing_pneumonia' if has('chest_indrawing')
            else 'fast_breathing_pneumonia' if has('tachypnoea') else 'cough_or_cold')


class Alri(Module):
    """ ALRI in children under 5: infection by pathogen, the disease and its complications, recovery, death, and treatment """
    INIT_DEPENDENCIES = {'Demography', 'Epi', 'Hiv', 'Lifestyle', 'NewbornOutcomes', 'SymptomManager', 'Wasting'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}
    CAUSES_OF_DEATH = {f'ALRI_{path}': Cause('Lower respiratory infections', 'Lower respiratory infections') for path in PATHOGENS}
    CAUSES_OF_DISABILITY = {f'ALRI_{path}': Cause('Lower respiratory infections', 'Lower respiratory infections') for path in PATHOGENS}

    def __init__(self, name='alri', path=resources, log_indivdual=None, **kwargs):
        super().__init__(name=name)
        self.log_indivdual = log_indivdual # A person whose properties are logged each day
        self.define_pars(**read_pars(path / 'ResourceFile_Alri', sheet='parameter_values'))
        self.update_pars(**kwargs)
        p = self.pars
        # Fever is a generic symptom, so isn't declared here (as TLO)
        self.SYMPTOMS = [Symptom.emergency('danger_signs', which='children') if s == 'danger_signs' else
                         Symptom(s, odds_ratio_health_seeking_in_children=p.or_care_seeking_perceived_severe_illness) if s == 'chest_indrawing' else
                         Symptom(s) for s in sorted(SYMPTOMS) if s != 'fever']
        self.define_states(
            ss.BoolArr('ri_current_infection_status'),
            ss.CatArr('ri_primary_pathogen', PATHOGENS),
            ss.CatArr('ri_secondary_bacterial_pathogen', BACTERIAL),
            ss.CatArr('ri_disease_type', DISEASE_TYPES),
            ss.CatArr('ri_SpO2_level', SPO2, default='>=93%'),
            ss.BoolArr('ri_on_treatment'),
            *[ss.BoolArr(f'ri_complication_{c}') for c in COMPLICATIONS],
            DateArr('ri_start_of_current_episode'), # Dates, as days since the start
            ss.FloatArr('ri_scheduled_recovery_date'),
            ss.FloatArr('ri_scheduled_death_date'),
            DateArr('ri_end_of_current_episode'),
            ss.FloatArr('ti_onset', label='Day of a scheduled onset (TLO: AlriIncidentCase)'),
            ss.IntArr('ti_onset_pathogen', default=-1, label='The pathogen of the scheduled onset'),
            ss.FloatArr('ti_cure', label='Day of a scheduled cure (TLO: AlriCureEvent)'),
        )
        self.rng = ss.random(name='alri')
        self.rng_draw = ss.random(name='alri_draws') # Pathogens, days and durations
        self.reset_trackers()
        self.outpatient = HSI_Alri_Treatment(self)
        self.inpatient = HSI_Alri_Treatment(self, inpatient=True)
        self.followup = HSI_Alri_Treatment(self, inpatient=True, followup=True)
        return

    def reset_trackers(self):
        self.trackers = {k: np.zeros((len(AGE_GROUPS), len(PATHOGENS)), dtype=int) if k in BY_AGE_AND_PATHOGEN else 0 for k in TRACKERS}

    def track(self, key, uids):
        """ Count events for these people, by their age group and pathogen """
        years = self.sim.demography.age_years[uids]
        np.add.at(self.trackers[key], (np.where(years >= 5, 3, np.minimum(years, 2)), self.ri_primary_pathogen[uids]), 1)

    def init_post(self):
        super().init_post()
        p = self.pars
        self.props = props_of(self.sim)
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_wts = dict(non_severe=hb.get_daly_weight(47), severe=hb.get_daly_weight(46))
        self.look_up_consumables()
        if p.pulse_oximeter_and_oxygen_is_available in ('Yes', 'No'):
            prob = 1.0 if p.pulse_oximeter_and_oxygen_is_available == 'Yes' else 0.0
            items = {*self.cons['Pulse_oximetry'], *self.cons['Oxygen_Therapy']}
            self.sim.healthsystem.override_availability_of_consumables({i: prob for i in items})
        if self.log_indivdual is not None:
            self.regular(self.log_individual, days=1)

        # The incidence of each pathogen: an effect by age (0-4 years), scaled so that the mean among children of that age at the start is the base rate (TLO's `Models`)
        alive = self.sim.people.alive.uids
        under5 = alive[self.sim.demography.age_years[alive] < 5]
        years = self.sim.demography.age_years[under5]
        rr = self.incidence_rr(under5)
        mean = np.array([rr[years == a].mean() if (years == a).any() else np.nan for a in range(5)])
        target = np.array([[p[f'base_inc_rate_ALRI_by_{path}'][min(a, 2)] for a in range(5)] for path in PATHOGENS]) # [pathogen, age]
        self.age_effects = np.nan_to_num(target / mean[None, :], nan=1.0)
        self.regular(self.poll, months=int(p.main_polling_frequency))
        self.regular(self.log, months=12, start=pd.DateOffset(days=364))
        return

    def look_up_consumables(self):
        """ The item codes and amounts of each group of consumables (TLO's `look_up_consumables()`) """
        code = self.sim.healthsystem.get_item_code_from_item_name
        amox, amox_susp = code('Amoxycillin 250mg_1000_CMST'), code('Amoxycillin 125mg/5ml suspension, PFR_0.025_CMST')
        gent, cannula, syringe = code('Gentamicin Sulphate 40mg/ml, 2ml_each_CMST'), code('Cannula iv  (winged with injection pot) 16_each_CMST'), code('Syringe, Autodisable SoloShot IX ')
        amp = code('Ampicillin injection 500mg, PFR_each_CMST')
        oxygen = code('Oxygen, 1000 liters, primarily with oxygen cylinders')
        self.cons = {
            'Amoxicillin_tablet_or_suspension_5days': {amox: 4800, amox_susp: 192},
            'Amoxicillin_tablet_or_suspension_3days': {amox: 2880, amox_susp: 115},
            'Amoxicillin_tablet_or_suspension_7days': {amox: 6720, amox_susp: 269},
            '1st_line_IV_antibiotics': {amp: 24, gent: 6, cannula: 1, syringe: 1},
            'Benzylpenicillin_gentamicin_therapy_for_severe_pneumonia': {code('Benzylpenicillin 3g (5MU), PFR_each_CMST'): 8, gent: 6, cannula: 1, syringe: 1},
            'Ceftriaxone_therapy_for_severe_pneumonia': {code('Ceftriaxone 1g, PFR_each_CMST'): 1, cannula: 1, syringe: 1},
            '2nd_line_Antibiotic_therapy_for_severe_staph_pneumonia': {code('Flucloxacillin 250mg, vial, PFR_each_CMST'): 16_800, gent: 6, cannula: 1, syringe: 1,
                                                                       code('Flucloxacillin 250mg_100_CMST'): 16_800},
            'First_dose_oral_amoxicillin_for_referral': {amox: 250},
            'First_dose_IM_antibiotics_for_referral': {amp: 2, gent: 2, cannula: 1, syringe: 1},
            'Oxygen_Therapy': {oxygen: 21_600},
            'Pulse_oximetry': {oxygen: 1},
            'X_ray_scan': {code('X-ray'): 1},
            'Paracetamol_tablet': {code('Paracetamol, tablet, 100 mg'): 240},
            'Fluid_Maintenance': {code('Tube, nasogastric CH 8_each_CMST'): 1},
            'Inhaled_Brochodilator': {code('Salbutamol sulphate 1mg/ml, 5ml_each_CMST'): 2},
        }

    def untreated_hiv(self, uids):
        props = self.props
        return props['hv_inf'][uids] & (props['hv_art'][uids] != props['hv_art'].code('on_VL_suppressed'))

    def incidence_rr(self, uids):
        """ The effect of everything but age and vaccines on the incidence of every pathogen (TLO's linear model, without age) """
        p, props = self.pars, self.props
        bf = props['nb_breastfeeding_status']
        # TLO bug (kept to match TLO): the risk of indoor air pollution applies to those *without* a wood-burning stove; fix: .when(True, ...)
        rr = np.where(~props['li_wood_burn_stove'][uids], p.rr_ALRI_indoor_air_pollution, 1.0)
        rr *= np.where(~props['va_measles_all_doses'][uids] & (self.sim.demography.age_years[uids] >= 1), p.rr_ALRI_incomplete_measles_immunisation, 1.0)
        rr *= np.where(self.untreated_hiv(uids), p['rr_ALRI_HIV/AIDS'], 1.0)
        rr *= np.where((bf[uids] != bf.code('exclusive')) & (self.sim.people.age[uids] < 1 / 6), p.rr_ALRI_non_exclusive_breastfeeding, 1.0)
        return rr

    def sam(self, uids):
        am = self.props['un_clinical_acute_malnutrition']
        return am[uids] == am.code('SAM')

    def step(self):
        self.onsets()
        self.ends()
        return

    def poll(self):
        """ TLO's `AlriPollingEvent`: who will be infected with which pathogen in the next 2 months, onset on a random day """
        p = self.pars
        props = self.props
        alive = self.sim.people.alive.uids
        end = self.ri_end_of_current_episode[alive]
        years = self.sim.demography.age_years[alive]
        uids = alive[(years < p.child_age_threshold) & ~self.ri_current_infection_status[alive] & ((end < self.day) | np.isnan(end))]
        years = self.sim.demography.age_years[uids]
        inc = np.where(years[:, None] >= 5, 0.0, self.age_effects[:, np.minimum(years, 4)].T) * self.incidence_rr(uids)[:, None]
        pneumo, hib = props['va_pneumo_all_doses'][uids], props['va_hib_all_doses'][uids]
        i = PATHOGENS.index('Strep_pneumoniae_PCV13')
        inc[:, i] *= np.where(pneumo & (years < 2), p['rr_Strep_pneum_VT_ALRI_with_PCV13_age<2y'], np.where(pneumo & (years >= 2) & (years <= 5), p.rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y, 1.0))
        inc[:, PATHOGENS.index('Hib')] *= np.where(hib, p.rr_Hib_ALRI_with_Hib_vaccine, 1.0)
        n_days = self.days_from_now(months=int(p.main_polling_frequency)) - self.day
        which = first_outcome(1 - np.exp(-inc * n_days / DAYS_IN_YEAR), self.rng.rvs(uids))
        new = uids[which >= 0]
        self.ti_onset_pathogen[new] = which[which >= 0]
        self.ti_onset[new] = self.day + np.floor(self.rng_draw.rvs(new) * (n_days - 1)) # TLO's random_date(), to the day before the next poll

    def onsets(self):
        """ TLO's `AlriIncidentCase`: the disease, co-infection, symptoms, complications, oxygen saturation and outcome of each new case """
        p = self.pars
        uids = (self.ti_onset == self.day).uids
        if not len(uids):
            return
        path = self.ti_onset_pathogen[uids]
        self.ti_onset[uids] = np.nan
        props = self.props
        n = len(uids)
        rng = lambda: self.rng.rvs(uids)
        age = self.sim.people.age[uids]
        names = np.array(PATHOGENS)[path]

        pneumonia = rng() < np.array([p[f'proportion_pneumonia_in_{x}_ALRI'][0 if a < 1.0 else 1] for x, a in zip(names, age)])
        coinfected = np.isin(names, VIRAL) & pneumonia & (rng() < p.prob_viral_pneumonia_bacterial_coinfection)
        probs = np.tile(np.array(p.proportion_bacterial_coinfection_pathogen, dtype=float), (n, 1)) # The pathogen of a co-infection, or none
        probs[:, 0] *= np.where(props['va_pneumo_all_doses'][uids], p.rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y, 1.0)
        probs[:, 2] *= np.where(props['va_hib_all_doses'][uids], p.rr_Hib_ALRI_with_Hib_vaccine, 1.0)
        secondary = np.where(coinfected, first_outcome(probs, self.rng_draw.rvs(uids)), -1)
        duration = 1 + np.floor(self.rng_draw.rvs(uids) * (p.max_alri_duration_in_days_without_treatment - 1)).astype(int)
        outcome = self.day + duration

        disease = np.where(pneumonia, 'pneumonia', 'other_alri')
        symptoms = {s: rng() < np.where(pneumonia, p[f'prob_{s}_in_pneumonia'], p[f'prob_{s}_in_other_alri']) for s in SYMPTOMS}
        pulmonary = pneumonia & (rng() < p.prob_pulmonary_complications_in_pneumonia)
        comp = {c: pulmonary & (rng() < p[f'prob_{c}_in_pulmonary_complicated_pneumonia']) for c in PULMONARY}
        bacterial = np.isin(names, BACTERIAL) | (secondary >= 0)
        comp['sepsis'] = pneumonia & bacterial & (rng() < p.prob_bacteraemia_in_pneumonia * p.prob_progression_to_sepsis_with_bacteraemia)
        comp['hypoxaemia'] = rng() < np.where(pneumonia, p.prob_hypoxaemia_in_pneumonia, p.prob_hypoxaemia_in_other_alri)
        spo2 = np.where(comp['hypoxaemia'], np.where(rng() < p['proportion_hypoxaemia_with_SpO2<90%'], 0, 1), 2)
        low, mid = spo2 == 0, spo2 == 1
        symptoms['danger_signs'] |= (low & (rng() < p['prob_danger_signs_in_SpO2<90%'])) | (mid & (rng() < p['prob_danger_signs_in_SpO2_90-92%']))
        symptoms['chest_indrawing'] |= (low & (rng() < p['prob_chest_indrawing_in_SpO2<90%'])) | (mid & (rng() < p['prob_chest_indrawing_in_SpO2_90-92%']))
        symptoms['cyanosis'] |= low & (rng() < p['prob_cyanosis_in_SpO2<90%'])
        symptoms['danger_signs'] |= comp['sepsis'] & (rng() < p.prob_danger_signs_in_sepsis)
        any_comp = np.any([comp[c] for c in COMPLICATIONS], axis=0)
        dies = rng() < self.prob_die(age, self.props['sex'][uids] == self.props['sex'].code('F'), path, spo2, comp, any_comp, symptoms['danger_signs'], self.sam(uids))

        self.ri_current_infection_status[uids] = True
        self.ri_primary_pathogen[uids] = path
        self.ri_secondary_bacterial_pathogen[uids] = secondary
        self.ri_disease_type[uids] = disease
        self.ri_SpO2_level[uids] = spo2
        self.ri_on_treatment[uids] = False
        self.ri_start_of_current_episode[uids] = self.day
        self.ri_end_of_current_episode[uids] = outcome + int(p.days_between_treatment_and_cure)
        for c in COMPLICATIONS:
            getattr(self, f'ri_complication_{c}')[uids[comp[c]]] = True
        sm = self.sim.symptommanager
        for s in SYMPTOMS:
            sm.change_symptom(uids[symptoms[s]], s, '+', self)
        self.ri_scheduled_death_date[uids] = np.where(dies, outcome, np.nan)
        self.ri_scheduled_recovery_date[uids] = np.where(dies, np.nan, outcome)
        self.track('incident_cases', uids)
        self.trackers['pulmonary_complication_cases'] += int(np.any([comp[c] for c in PULMONARY], axis=0).sum())
        self.trackers['systemic_complication_cases'] += int(comp['sepsis'].sum())
        self.trackers['hypoxaemic_cases'] += int(comp['hypoxaemia'].sum())

    def prob_die(self, age, female, path, spo2, comp, any_comp, danger, sam):
        """ The chance a case is lethal if untreated (TLO's `prob_die_of_alri()`), for arrays of each argument; none without complications """
        p = self.pars
        months = np.floor(age * 12.0).astype(int)
        young = months < 2
        par = lambda name: np.where(young, p[name.format(age='age<2mo')], p[name.format(age='age2_59mo')])
        odds = par('base_odds_death_ALRI_{age}') * par('or_death_ALRI_{age}_by_month_increase_in_age') ** np.where(young, months, months - 2)
        odds *= np.where(danger, par('or_death_ALRI_{age}_very_severe_pneumonia'), 1.0)
        odds *= np.where(path == PATHOGENS.index('P.jirovecii'), par('or_death_ALRI_{age}_P.jirovecii'), 1.0)
        odds *= np.where(~young & female, p.or_death_ALRI_age2_59mo_female, 1.0) * np.where(~young & sam, p.or_death_ALRI_age2_59mo_SAM, 1.0)
        odds *= np.where(spo2 == 0, p['or_death_ALRI_SpO2<90%'], np.where(spo2 == 1, p['or_death_ALRI_SpO2_90_92%'], 1.0))
        odds *= np.where(comp['sepsis'], p.or_death_ALRI_sepsis, 1.0) * np.where(comp['pneumothorax'], p.or_death_ALRI_pneumothorax, 1.0)
        return np.where(any_comp, np.minimum(1.0, p.scaler_on_risk_of_death * to_prob(odds)), 0.0)

    def ends(self):
        """ TLO's `AlriCureEvent`, `AlriNaturalRecoveryEvent` and `AlriDeathEvent` due today """
        cured = (self.ti_cure == self.day).uids
        self.ti_cure[cured] = np.nan
        cured = cured[self.ri_current_infection_status[cured]]
        self.track('cured_cases', cured)
        self.end_episode(cured)
        recover = (self.ri_scheduled_recovery_date == self.day).uids
        recover = recover[self.ri_current_infection_status[recover] & np.isnan(self.ri_scheduled_death_date[recover])]
        self.track('recovered_cases', recover)
        self.end_episode(recover)
        dies = (self.ri_scheduled_death_date == self.day).uids
        dies = dies[self.ri_current_infection_status[dies] & np.isnan(self.ri_scheduled_recovery_date[dies])]
        path = self.ri_primary_pathogen[dies]
        for i in np.unique(path):
            self.sim.demography.do_death(dies[path == i], f'ALRI_{PATHOGENS[i]}')
        self.track('deaths', dies)
        self.trackers['deaths_among_persons_with_SpO2<90%'] += int((self.ri_SpO2_level[dies] == 0).sum())

    def end_episode(self, uids):
        """ No more infection, complications or symptoms; `ri_end_of_current_episode` is kept, so no new infection begins before then """
        self.ri_current_infection_status[uids] = False
        for arr in [self.ri_primary_pathogen, self.ri_secondary_bacterial_pathogen, self.ri_disease_type]:
            arr[uids] = -1
        self.ri_SpO2_level[uids] = '>=93%'
        self.ri_on_treatment[uids] = False
        for arr in [self.ri_start_of_current_episode, self.ri_scheduled_recovery_date, self.ri_scheduled_death_date]:
            arr[uids] = np.nan
        for c in COMPLICATIONS:
            getattr(self, f'ri_complication_{c}')[uids] = False
        self.sim.symptommanager.clear_symptoms(uids, self)

    def report_daly_values(self):
        """ Severe (danger signs, with cough or difficult breathing) or non-severe (fast breathing or chest indrawing) pneumonia, from any cause, by pathogen """
        alive = self.sim.people.alive.uids
        sm = self.sim.symptommanager
        has = lambda s: sm.has(alive, s)
        severe = has('danger_signs') & (has('cough') | has('difficult_breathing'))
        non_severe = (has('tachypnoea') | has('chest_indrawing')) & ~severe
        w = np.where(severe, self.daly_wts['severe'], np.where(non_severe, self.daly_wts['non_severe'], 0.0))
        path = self.ri_primary_pathogen[alive]
        return {f'ALRI_{name}': np.where(path == i, w, 0.0) for i, name in enumerate(PATHOGENS)}

    def log(self):
        """ TLO's `AlriLoggingEvent`: the year's cases by age and pathogen, and the totals of every tracker """
        cases = self.trackers['incident_cases']
        logger.info(key='incidence_count_by_age_and_pathogen', data={a: dict(zip(PATHOGENS, cases[i].tolist())) for i, a in enumerate(AGE_GROUPS)},
                    description='Pathogens incident case counts since last logging event')
        logger.info(key='event_counts', data={k: int(np.sum(v)) for k, v in self.trackers.items()}, description='Counts of trackers since last logging event')
        self.reset_trackers()

    # --- Treatment

    def do_effects_of_treatment(self, uids, antibiotic, oxygen):
        """
        The effect of a treatment (TLO's `do_effects_of_treatment_and_return_outcome()`): the infected are now on
        treatment, and if it doesn't fail, death is prevented and a cure comes later. Returns whether it failed.
        """
        p = self.pars
        failed = np.zeros(len(uids), dtype=bool)
        rows = np.flatnonzero(self.ri_current_infection_status[uids])
        uids, antibiotic, oxygen = uids[rows], antibiotic[rows], oxygen[rows]
        if not len(uids):
            return failed
        self.ri_on_treatment[uids] = True
        self.trackers['treated'] += len(uids)
        sm = self.sim.symptommanager
        symptoms = {s: sm.has(uids, s) for s in SYMPTOMS}
        age = self.sim.people.age[uids]
        spo2 = self.ri_SpO2_level[uids]
        pneumonia = self.ri_disease_type[uids] == 1
        any_comp = np.any([getattr(self, f'ri_complication_{c}')[uids] for c in COMPLICATIONS], axis=0)
        hiv = self.untreated_hiv(uids)
        am = self.props['un_clinical_acute_malnutrition'].labels(uids)
        prob = np.array([self.prob_treatment_fails(imci_classification(age[i] < 2 / 12, lambda s: symptoms[s][i]), spo2[i] == 0, pneumonia[i], any_comp[i],
                                                   symptoms['cyanosis'][i], hiv[i], am[i], antibiotic[i], oxygen[i]) for i in range(len(uids))])
        fails = prob > self.rng.rvs(uids)
        ok = uids[~fails]
        self.ri_scheduled_death_date[ok] = np.nan
        cure = self.day + int(p.days_between_treatment_and_cure)
        self.ri_scheduled_recovery_date[ok] = cure
        self.ti_cure[ok] = cure
        failed[rows] = fails
        return failed

    def prob_treatment_fails(self, imci, needs_oxygen, pneumonia, any_comp, cyanosis, hiv, am, antibiotic, oxygen):
        """ The chance a treatment fails, by the true classification, the need for oxygen, and the treatment given (TLO's `_prob_treatment_fails()`) """
        p = self.pars
        antibiotics = ['1st_line_IV_antibiotics', 'Amoxicillin_tablet_or_suspension_3days', 'Amoxicillin_tablet_or_suspension_5days', 'Amoxicillin_tablet_or_suspension_7days']
        assert antibiotic in antibiotics + [''], f'Not recognised: {antibiotic}'
        no_oxygen = lambda risk: to_prob(to_odds(risk) / p.or_mortality_improved_oxygen_systems) # The effect of needing but not getting oxygen
        oral_low_spo2 = p['tf_oral_amoxicillin_only_for_non_severe_pneumonia_with_SpO2<90%']
        if imci == 'danger_signs_pneumonia':
            if antibiotic == '':
                return 1.0
            if antibiotic == '1st_line_IV_antibiotics':
                risk = p.tf_1st_line_antibiotic_for_severe_pneumonia
                risk *= p.rr_tf_1st_line_antibiotics_if_cyanosis if cyanosis else 1.0
                risk *= p['rr_tf_1st_line_antibiotics_if_SpO2<90%'] if needs_oxygen else 1.0
                risk *= p.rr_tf_1st_line_antibiotics_if_abnormal_CXR if pneumonia else 1.0
                risk *= p['rr_tf_1st_line_antibiotics_if_HIV/AIDS'] if hiv else 1.0
                risk *= p.rr_tf_1st_line_antibiotics_if_MAM if am == 'MAM' else p.rr_tf_1st_line_antibiotics_if_SAM if am == 'SAM' else 1.0
                return min(1.0, no_oxygen(risk) if needs_oxygen and not oxygen else risk)
            if needs_oxygen:
                risk = p['tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2<90%']
                return min(1.0, risk if oxygen else no_oxygen(risk))
            return min(1.0, p['tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2>=90%'])
        if imci in ('fast_breathing_pneumonia', 'chest_indrawing_pneumonia'):
            if antibiotic == '':
                return 1.0
            if needs_oxygen:
                return min(1.0, oral_low_spo2 if oxygen else no_oxygen(oral_low_spo2))
            if imci == 'fast_breathing_pneumonia':
                three, seven = p['tf_3day_amoxicillin_for_fast_breathing_with_SpO2>=90%'], p.tf_7day_amoxicillin_for_fast_breathing_pneumonia_in_young_infants
                return min(1.0, {'Amoxicillin_tablet_or_suspension_3days': three, 'Amoxicillin_tablet_or_suspension_7days': seven}.get(antibiotic, min(three, seven)))
            five, three = p['tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%'], p['tf_3day_amoxicillin_for_chest_indrawing_with_SpO2>=90%']
            return min(1.0, {'Amoxicillin_tablet_or_suspension_5days': five, 'Amoxicillin_tablet_or_suspension_3days': three}.get(antibiotic, min(five, three)))
        # Cough or cold
        if not needs_oxygen:
            return min(1.0, p['tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%']) if any_comp else 0.0
        return min(1.0, oral_low_spo2 if oxygen else no_oxygen(oral_low_spo2))

    def schedule_treatment(self, hsi, uids, level, topen=None, tclose=None, priority=0):
        """
        Schedule a treatment HSI at a level (kept as the entry's info), with the outpatient footprint for that level. As
        TLO's `HSI_Event.initialise()`, level 1b becomes 2 when scheduled, so an HSI at 1b runs as at level 2 (it refers
        no further up, and classifies with level 2's accuracy)
        """
        level = '2' if level == '1b' else level
        topen = self.day if topen is None else topen
        tclose = topen + int(self.pars.treatment_window_days) if tclose is None else tclose
        fp = 0 if (hsi is not self.outpatient or level == '0') else 1
        self.sim.healthsystem.schedule(hsi, uids, topen=topen, tclose=tclose, priority=priority, level=level, footprint=fp, info=LEVELS.index(level))

    def do_at_generic_first_appt(self, uids, hsi):
        """ A child with cough or difficult breathing has a treatment appointment, as an outpatient, at the level they came to """
        sm = self.sim.symptommanager
        uids = uids[(self.sim.demography.age_years[uids] <= self.pars.child_age_threshold) & (sm.has(uids, 'cough') | sm.has(uids, 'difficult_breathing'))]
        self.trackers['seeking_care'] += len(uids)
        self.schedule_treatment(self.outpatient, uids, hsi.level, priority=1)

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        self.do_at_generic_first_appt(uids, hsi)

    def log_individual(self):
        person = ss.uids([self.log_indivdual])
        value = lambda s: s.labels(person)[0] if isinstance(s, ss.CatArr) else s[person][0]
        logger.info(key='log_individual', data={s.name: value(s) for s in self.state_list if not s.name.startswith('ti_')},
                    description='Properties for one person (the first under-five-year-old in the dataframe), each day.')

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_current_ri': self.count_by_sex_and_age(self.ri_current_infection_status[alive])}


class HSI_Alri_Treatment(HSI):
    """
    Assessment and treatment of ALRI at any level, as an outpatient, an in-patient, or an in-patient follow-up after a
    failed treatment (one HSI in TLO, with its treatment ID and footprint set by these): one instance for each. The
    entry's `info` is the index of its facility level in LEVELS.
    """
    TREATMENT_ID = 'Alri_Pneumonia_Treatment_Outpatient' # The default, as TLO
    FACILITY_LEVEL = '0'
    FOOTPRINTS = [{'ConWithDCSA': 1}, {'Under5OPD': 1}] # At level 0, and above

    def __init__(self, module, inpatient=False, followup=False):
        super().__init__(module)
        self.inpatient, self.followup = inpatient, followup
        if inpatient:
            self.TREATMENT_ID = 'Alri_Pneumonia_Treatment_Inpatient' + ('_Followup' if followup else '')
            self.FOOTPRINTS = [{}]
            self.BEDDAYS_FOOTPRINT = {'general_bed': int(module.pars.inpatient_bed_days)}

    def get_cons(self, uids, group):
        return self.get_consumables(uids, self.module.cons[group])

    def refer_up(self, uids, level=None):
        """ The same HSI (as an in-patient if this is one), today, at the next level up, if there is one """
        level = level or self.level
        m = self.module
        if level != LEVELS[-1]:
            m.schedule_treatment(m.inpatient if self.inpatient else m.outpatient, uids, LEVELS[LEVELS.index(level) + 1])

    def never_ran(self, uids, info):
        for i in np.unique(info):
            self.refer_up(uids[info == i], LEVELS[i])

    def apply(self, uids, info):
        if self.followup:
            return self.follow_up(uids)
        return one_by_one(uids, lambda u, rows: self.assess(u))

    def assess(self, uids):
        """ TLO's `apply()`: nothing for those without cough or difficult breathing, or already on treatment; otherwise assess and treat """
        m = self.module
        inf = m.ri_current_infection_status[uids]
        start, end = m.ri_start_of_current_episode[uids], m.ri_end_of_current_episode[uids]
        # TLO bug (kept to match TLO): meant to do nothing for those not infected, but they have no episode dates, so it never applies; fix: ~inf
        nothing = ~inf & (start <= m.day) & (m.day <= end)
        sm = self.sim.symptommanager
        blank = ~nothing & (~(sm.has(uids, 'cough') | sm.has(uids, 'difficult_breathing')) | m.ri_on_treatment[uids])
        go = uids[~nothing & ~blank]
        if self.level == '0':
            self.refer_up(go[self.sim.people.age[go] < 2 / 12])
        self.assess_and_treat(go)
        return blank

    def assess_and_treat(self, uids):
        """ Classify (by the health worker, or by pulse oximetry if there is oxygen for it) and act on it; in-patients are treated as danger-signs pneumonia """
        m = self.module
        if self.inpatient:
            return self.do_action(uids, np.full(len(uids), 'danger_signs_pneumonia'))
        oximeter = self.get_cons(uids, 'Pulse_oximetry')
        self.add_equipment(uids[oximeter], {'Pulse oximeter'})
        sm = self.sim.symptommanager
        symptoms = {s: sm.has(uids, s) for s in SYMPTOMS}
        age = self.sim.people.age[uids]
        imci = np.array([imci_classification(age[i] < 2 / 12, lambda s: symptoms[s][i]) for i in range(len(uids))], dtype=object)
        hw = self.health_worker_classification(uids, imci)
        # Bronchodilators for wheeze aren't ported: no module causes the symptom 'wheeze', so TLO never gives them
        low = m.ri_SpO2_level[uids] == 0
        self.do_action(uids, np.where(oximeter & low, 'danger_signs_pneumonia', hw))

    def health_worker_classification(self, uids, imci):
        """ The classification a health worker gives at this level, which may be wrong (TLO's `_get_classification_given_by_health_worker()`) """
        p = self.module.pars
        u1, u2 = self.module.rng.rvs(uids), self.module.rng.rvs(uids)
        out = imci.copy()
        if self.level == '0':
            severe = np.isin(imci, ['chest_indrawing_pneumonia', 'danger_signs_pneumonia'])
            wrong = severe & (u1 >= p.sensitivity_of_classification_of_danger_signs_pneumonia_facility_level0)
            out[wrong] = np.where(u2[wrong] < p.prob_iCCM_severe_pneumonia_treated_as_fast_breathing_pneumonia, 'fast_breathing_pneumonia', 'cough_or_cold')
            out[(imci == 'fast_breathing_pneumonia') & (u1 >= p.sensitivity_of_classification_of_fast_breathing_pneumonia_facility_level0)] = 'cough_or_cold'
        else:
            n = 2 if self.level == '2' else 1
            wrong = (imci == 'danger_signs_pneumonia') & (u1 >= p[f'sensitivity_of_classification_of_severe_pneumonia_facility_level{n}'])
            out[wrong] = np.where(u2[wrong] < p.prob_IMCI_severe_pneumonia_treated_as_non_severe_pneumonia, 'chest_indrawing_pneumonia', 'cough_or_cold')
            out[np.isin(imci, ['fast_breathing_pneumonia', 'chest_indrawing_pneumonia']) & (u1 >= p[f'sensitivity_of_classification_of_non_severe_pneumonia_facility_level{n}'])] = 'cough_or_cold'
        return out

    def do_action(self, uids, classification):
        """ What to do for each classification at this level: treat, or refer up or to in-patient care (TLO's `_do_action_given_classification()`) """
        m = self.module
        young = self.sim.people.age[uids] < 2 / 12
        fast = classification == 'fast_breathing_pneumonia'
        self.try_treatment(uids[fast & young], 'Amoxicillin_tablet_or_suspension_7days')
        self.try_treatment(uids[fast & ~young], 'Amoxicillin_tablet_or_suspension_3days')
        refer = np.isin(classification, ['chest_indrawing_pneumonia', 'danger_signs_pneumonia']) & (self.level == '0')
        self.get_cons(uids[refer], 'First_dose_oral_amoxicillin_for_referral')
        self.refer_up(uids[refer])
        self.try_treatment(uids[(classification == 'chest_indrawing_pneumonia') & ~refer], 'Amoxicillin_tablet_or_suspension_5days')
        danger = uids[(classification == 'danger_signs_pneumonia') & ~refer]
        if self.inpatient:
            self.try_treatment(danger, *IV_ANTIBIOTICS, oxygen=True)
        else:
            self.get_cons(danger, 'First_dose_IM_antibiotics_for_referral')
            m.schedule_treatment(m.inpatient, danger, '1b' if self.level in ('0', '1a', '1b') else '2', tclose=m.day + 1)
        self.try_treatment(uids[classification == 'cough_or_cold'], '')

    def try_treatment(self, uids, antibiotic, backup=None, oxygen=False):
        """ Give the antibiotic (or its backup) and oxygen indicated, or refer up if something needed is missing (except at the top level, where what there is is given) """
        m = self.module
        if not len(uids):
            return
        if antibiotic:
            available = self.get_cons(uids, antibiotic)
            if backup:
                available[~available] = self.get_cons(uids[~available], backup)
            given = np.where(available, antibiotic, '')
        else:
            available, given = np.ones(len(uids), bool), np.full(len(uids), '')
        has_oxygen = self.get_cons(uids, 'Oxygen_Therapy')
        oxygen_given = has_oxygen & oxygen
        self.add_equipment(uids[oxygen_given], {'Oxygen cylinder, with regulator', 'Nasal Prongs'})
        if antibiotic in IV_ANTIBIOTICS:
            self.add_equipment(uids[available], {'Infusion pump', 'Drip stand'})
        refer = ~(available & (has_oxygen | (not oxygen))) & (self.level != '2')
        self.refer_up(uids[refer])
        treat = ~refer
        failed = m.do_effects_of_treatment(uids[treat], given[treat], oxygen_given[treat])
        treated = uids[treat]
        follow = treated[failed & (m.rng.rvs(treated) < m.pars.prob_for_followup_if_treatment_failure)]
        start = m.day + int(m.pars.follow_up_appointment_days)
        m.schedule_treatment(m.followup, follow, self.level if self.level != '0' else '1a', topen=start, tclose=start + 7)

    def follow_up(self, uids):
        """ A further antibiotic after a failed treatment (with no effect on the outcome) """
        m = self.module
        staph = PATHOGENS.index('Staph_aureus')
        has_staph = (m.ri_primary_pathogen[uids] == staph) | (m.ri_secondary_bacterial_pathogen[uids] == BACTERIAL.index('Staph_aureus'))
        for group, rows in [('2nd_line_Antibiotic_therapy_for_severe_staph_pneumonia', has_staph), ('Ceftriaxone_therapy_for_severe_pneumonia', ~has_staph)]:
            these = uids[rows]
            self.add_equipment(these[self.get_cons(these, group)], {'Infusion pump', 'Drip stand'})


class AlriPropertiesOfOtherModules(Module):
    """ The properties of other modules that this one reads, with fixed values, in their place (for tests) """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Hiv', 'Epi', 'Wasting'}

    def __init__(self, name='alripropertiesofothermodules', **kwargs):
        super().__init__(name=name)
        self.define_states(
            ss.BoolArr('hv_inf'), ss.CatArr('hv_art', ['not', 'on_VL_suppressed', 'on_not_VL_suppressed'], default='not'),
            ss.CatArr('nb_low_birth_weight_status', ['extremely_low_birth_weight', 'very_low_birth_weight', 'low_birth_weight', 'normal_birth_weight'], default='normal_birth_weight'),
            ss.CatArr('nb_breastfeeding_status', ['none', 'non_exclusive', 'exclusive'], default='non_exclusive'),
            ss.BoolArr('va_pneumo_all_doses'), ss.BoolArr('va_hib_all_doses'), ss.BoolArr('va_measles_all_doses'),
            ss.CatArr('un_clinical_acute_malnutrition', ['MAM', 'SAM', 'well'], default='well'),
        )


# --- Changes to parameters, for analyses

def _make_hw_diagnosis_perfect(alri_module):
    """ Make every step of diagnosis perfectly sensitive """
    p = alri_module.parameters
    for name in [f'{k}_facility_level{lvl}' for lvl in (1, 2) for k in ('sensitivity_of_classification_of_non_severe_pneumonia', 'sensitivity_of_classification_of_severe_pneumonia')]:
        p[name] = 1.0
    p['sensitivity_of_classification_of_fast_breathing_pneumonia_facility_level0'] = 1.0
    p['sensitivity_of_classification_of_danger_signs_pneumonia_facility_level0'] = 1.0


def _set_treatment_failure(alri_module, prob):
    for name in alri_module.parameters:
        if name.startswith('tf_'):
            alri_module.parameters[name] = prob


def _make_treatment_perfect(alri_module):
    """ Make treatment always work """
    _set_treatment_failure(alri_module, 0.0)


def _make_treatment_ineffective(alri_module):
    """ Make treatment never work """
    _set_treatment_failure(alri_module, 1.0)


def _make_treatment_and_diagnosis_perfect(alri_module):
    _make_hw_diagnosis_perfect(alri_module)
    _make_treatment_perfect(alri_module)


def _make_high_risk_of_death(alri_module):
    for age in ['age<2mo', 'age2_59mo']:
        alri_module.parameters[f'base_odds_death_ALRI_{age}'] *= 5.0
