"""
Cardio-metabolic disorders: diabetes, hypertension, chronic kidney disease, chronic lower back pain and chronic
ischaemic heart disease, and strokes and heart attacks, with testing, medication, weight loss and emergency care (as
TLO's `tlo.methods.cardio_metabolic_disorders`)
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

__all__ = ['CardioMetabolicDisorders']

logger = logging.getLogger('tlo.methods.cardio_metabolic_disorders')
logger.setLevel(logging.INFO)

CONDITIONS = ['diabetes', 'hypertension', 'chronic_kidney_disease', 'chronic_lower_back_pain', 'chronic_ischemic_hd']
EVENTS = ['ever_stroke', 'ever_heart_attack']
ALL = CONDITIONS + EVENTS # The index of each is the `info` of the HSIs for one condition or event
HEART = {'Ischemic heart disease', 'Hypertensive heart disease'}

# The predictors of every linear model: (property, parameter) for booleans, (property, parameter prefix, categories) for categories
BOOL_RR = [('li_urban', 'rr_urban'), ('li_low_ex', 'rr_low_exercise'), ('li_high_salt', 'rr_high_salt'), ('li_high_sugar', 'rr_high_sugar'),
           ('li_tob', 'rr_tobacco'), ('li_ex_alc', 'rr_alcohol'), ('li_in_ed', 'rr_in_education'), ('li_unimproved_sanitation', 'rr_unimproved_sanitation'),
           ('li_no_access_handwashing', 'rr_no_access_handwashing'), ('li_no_clean_drinking_water', 'rr_no_clean_drinking_water'),
           ('li_wood_burn_stove', 'rr_wood_burning_stove'), ('nc_diabetes', 'rr_diabetes'), ('nc_hypertension', 'rr_hypertension'),
           ('de_depr', 'rr_depression'), ('nc_chronic_kidney_disease', 'rr_chronic_kidney_disease'),
           ('nc_chronic_lower_back_pain', 'rr_chronic_lower_back_pain'), ('nc_chronic_ischemic_hd', 'rr_chronic_ischemic_heart_disease'),
           ('nc_ever_stroke', 'rr_ever_stroke'), ('nc_ever_heart_attack', 'rr_ever_heart_attack'),
           ('nc_diabetes_on_medication', 'rr_diabetes_on_medication'), ('nc_hypertension_on_medication', 'rr_hypertension_on_medication'),
           ('nc_chronic_lower_back_pain_on_medication', 'rr_chronic_lower_back_pain_on_medication'),
           ('nc_chronic_kidney_disease_on_medication', 'rr_chronic_kidney_disease_on_medication'),
           ('nc_chronic_ischemic_hd_on_medication', 'rr_chronic_ischemic_heart_disease_on_medication'),
           ('nc_ever_stroke_on_medication', 'rr_stroke_on_medication'), ('nc_ever_heart_attack_on_medication', 'rr_heart_attack_on_medication')]
CAT_RR = [('li_wealth', 'rr_wealth', 5), ('li_bmi', 'rr_bmi', 5), ('li_mar_stat', 'rr_marital_status', 3), ('li_ed_lev', 'rr_current_education_level', 3)]
AGE_RR = [f'rr_{a}_{a + 4}' for a in range(0, 100, 5)] + ['rr_100']
START_DOSE = {'diabetes': 30_500, 'hypertension': 610, 'chronic_kidney_disease': 12, 'chronic_lower_back_pain': 73_200,
              'chronic_ischemic_hd': 2288, 'ever_stroke': 2288, 'ever_heart_attack': 2288} # A month's medication
REFILL_DOSE = {**START_DOSE, 'chronic_kidney_disease': 8}
ANALYSERS = {'Analyser, Haematology', 'Analyser, Combined Chemistry and Electrolytes'}


def read_folder(folder, default):
    """ Each file of a folder of TLO parameters as a dict, with missing values as `default` (TLO's `get_values()`) """
    out = {}
    for f in sorted(folder.glob('*.csv')):
        df = pd.read_csv(f)
        out[f.stem] = dict(zip(df.parameter_name, df.value.replace(np.nan, default).astype(float)))
    return out


def symptom(c):
    return f'{c}_symptoms'


class CardioMetabolicDisorders(Module):
    """
    Five chronic conditions, each gained and lost every 3 months with risks from age, sex, lifestyle and the other
    conditions; and strokes and heart attacks. Each can kill. Those diagnosed (at first appointments, community testing
    for hypertension, or emergency care) start medication, refilled monthly, and may be advised to lose weight.

    TLO's `do_log_df` and `do_condition_combos` logs (off by default) are left out.
    """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager'}
    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Hiv'}
    ADDITIONAL_DEPENDENCIES = {'Depression'}
    CAUSES_OF_DEATH = {'diabetes': Cause('Diabetes', 'Diabetes mellitus'), 'chronic_ischemic_hd': Cause('Heart Disease', HEART),
                       'ever_heart_attack': Cause('Heart Disease', HEART), 'ever_stroke': Cause('Stroke', 'Stroke'),
                       'chronic_kidney_disease': Cause('Kidney Disease', 'Chronic kidney disease')}
    CAUSES_OF_DISABILITY = {'diabetes': Cause('Diabetes', 'Diabetes mellitus'), 'chronic_ischemic_hd': Cause('Heart Disease', HEART),
                            'heart_attack': Cause('Heart Disease', HEART), 'stroke': Cause('Stroke', 'Stroke'),
                            'chronic_kidney_disease': Cause('Kidney Disease', 'Chronic kidney disease'), 'lower_back_pain': Cause('Lower Back Pain', 'Low back pain')}
    SYMPTOMS = ([Symptom(symptom(c), no_healthcareseeking_in_adults=c == 'chronic_lower_back_pain') for c in CONDITIONS if c != 'hypertension']
                + [Symptom.emergency(f'{e}_damage', which='adults') for e in EVENTS])

    def __init__(self, name='cardiometabolicdisorders', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'cmd'
        pars = read_pars(d / 'parameter_values.csv')
        for kind, folder, default in [('onset', 'condition_onset', 1), ('removal', 'condition_removal', 1), ('death', 'condition_death', 1),
                                      ('initial_prev', 'condition_prevalence', 0), ('symptoms', 'condition_symptoms', 1), ('hsi', 'condition_hsi', 1),
                                      ('testing', 'condition_testing', 1), ('onset', 'events', 1), ('death', 'events_death', 1),
                                      ('symptoms', 'events_symptoms', 1), ('hsi', 'events_hsi', 1)]:
            pars.update({f'{c}_{kind}': v for c, v in read_folder(d / f'ResourceFile_cmd_{folder}', default).items()})
        self.define_pars(**pars)
        self.update_pars(**kwargs)
        states = []
        for c in CONDITIONS:
            states += [ss.BoolArr(f'nc_{c}'), ss.BoolArr(f'nc_{c}_ever_diagnosed'), ss.FloatArr(f'nc_{c}_date_diagnosis'),
                       ss.FloatArr(f'nc_{c}_date_last_test'), ss.BoolArr(f'nc_{c}_on_medication'), ss.BoolArr(f'nc_{c}_medication_prevents_death'),
                       ss.FloatArr(f'ti_death_{c}')] # The day of a death TLO schedules as an event
        for e in EVENTS:
            states += [ss.BoolArr(f'nc_{e}'), ss.FloatArr(f'nc_{e}_date_last_event'), ss.BoolArr(f'nc_{e}_ever_diagnosed'),
                       ss.FloatArr(f'nc_{e}_date_diagnosis'), ss.BoolArr(f'nc_{e}_on_medication'), ss.FloatArr(f'nc_{e}_scheduled_date_death'),
                       ss.BoolArr(f'nc_{e}_medication_prevents_death'), ss.FloatArr(f'ti_{e}')] # The day of an event TLO schedules
        self.define_states(*states, ss.BoolArr('nc_ever_weight_loss_treatment'), ss.BoolArr('nc_weight_loss_worked'),
                           ss.IntArr('nc_risk_score', default=0), ss.IntArr('nc_ckd_total_dialysis_sessions', default=0))
        self.rng = ss.random(name='cmd')
        self.rng_date = ss.random(name='cmd_symptom_date')
        self.weight_loss = {} # Day -> the groups of people whose weight-loss event (TLO's `CardioMetabolicDisordersWeightLossEvent`) is then
        self.reset_trackers()
        self.testing_hsi = HSI_CardioMetabolicDisorders_CommunityTestingForHypertension(self)
        self.investigations_hsi = HSI_CardioMetabolicDisorders_Investigations(self)
        self.start_hsi = HSI_CardioMetabolicDisorders_StartWeightLossAndMedication(self)
        self.refill_hsi = HSI_CardioMetabolicDisorders_Refill_Medication(self)
        self.dialysis_hsi = HSI_CardioMetabolicDisorders_Dialysis_Refill(self)
        self.emergency_hsi = HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment(self)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        hb = self.other('healthburden')
        if hb is not None:
            w = {k: hb.get_daly_weight(code) for k, code in dict(uncomplicated=971, complicated=970, ckd=978, cihd=697, lbp=1180, stroke=701, ha12=689, ha328=693).items()}
            w['heart_attack'] = 2 / 28 * w['ha12'] + 26 / 28 * w['ha328'] # Days 1-2 and 3-28
            self.daly_wts = w
        dx = self.sim.healthsystem.dx_manager
        for c in ALL:
            item = int(p[f'{c}_hsi']['test_item_code']) if c in ('diabetes', 'chronic_kidney_disease') else None
            dx.register_dx_test(**{f'assess_{c}': DxTest(f'nc_{c}', item_codes=item)})

        uids = self.sim.people.alive.uids
        d = self.sim.demography
        sex, ages = d.sex[uids], d.age_range[uids]
        sm = self.sim.symptommanager
        for c in CONDITIONS:
            prev = p[f'{c}_initial_prev']
            table = np.array([[prev[f'{s.lower()}_{a}'] for a in AGE_RANGES] for s in d.sex.categories])
            self.nc(c)[uids] = self.rng.rvs(uids) < table[sex, ages]
            have = uids[self.nc(c)[uids]]
            diagnosed = have[self.rng.rvs(have) < p[f'{c}_hsi']['pr_diagnosed']]
            self.nc(f'{c}_ever_diagnosed')[diagnosed] = True
            self.nc(f'{c}_date_diagnosis')[diagnosed] = self.day
            self.nc(f'{c}_date_last_test')[diagnosed] = self.day
            self.nc(f'{c}_on_medication')[diagnosed] = True
            self.nc(f'{c}_medication_prevents_death')[diagnosed] = self.rng.rvs(diagnosed) < p[f'{c}_hsi']['pr_treatment_works']
            for s, prob in p[f'{c}_symptoms'].items():
                sm.change_symptom(have[self.rng.rvs(have) < prob], s, '+', self)
        self.update_risk_score()
        self.regular(self.poll, months=int(p.interval_between_polls))
        self.regular(self.record, months=12)
        return

    def nc(self, key):
        """ A state by its name without 'nc_' (e.g. `self.nc('diabetes_on_medication')`) """
        return getattr(self, f'nc_{key}')

    def reset_trackers(self):
        zeros = lambda keys: {k: {a: 0.0 for a in AGE_RANGES} for k in keys}
        self.trackers = dict(onset_condition=zeros(CONDITIONS), incident_event=zeros(EVENTS), prevalent_event=zeros(EVENTS))

    def track(self, tracker, key, uids):
        counts = np.bincount(self.sim.demography.age_range[uids], minlength=len(AGE_RANGES))
        for a, n in zip(AGE_RANGES, counts):
            self.trackers[tracker][key][a] += n

    def risk(self, uids, c, kind):
        """ The chance of onset, removal, death or testing for a condition or event (TLO's `build_linear_model()`) """
        p = self.pars[f'{c}_{kind}']
        base = p['baseline_annual_probability']
        if not (c.startswith('ever_') and kind == 'death'): # Annual rates over the polling interval, except deaths from events
            base = 1 - np.exp(-self.pars.interval_between_polls / 12 * base)
        props = props_of(self.sim)
        d = self.sim.demography
        r = np.full(len(uids), float(base))
        r *= np.where(d.sex[uids] == d.sex.code('M'), p['rr_male'], 1)
        r *= np.array([p[k] for k in AGE_RR])[np.minimum(d.age_years[uids] // 5, len(AGE_RR) - 1)]
        for name, key in BOOL_RR:
            r *= np.where(props[name][uids], p[key], 1)
        for name, key, n in CAT_RR:
            r *= np.array([p[f'{key}_{i}'] for i in range(1, n + 1)] + [1.0])[props[name].index(uids)] # Unset (index -1): no effect
        hiv = self.sim.custom.get('hiv')
        if hiv is not None: # HIV without viral suppression, if Hiv is in the sim (as TLO)
            r *= np.where(hiv.hv_inf[uids] & (hiv.hv_art[uids] != hiv.hv_art.code('on_VL_suppressed')), p['rr_hiv'], 1)
        return r

    def draw(self, uids, c, kind):
        """ The people given who have the outcome """
        return uids[self.rng.rvs(uids) < self.risk(uids, c, kind)]

    def random_days(self, uids, n_days):
        """ Days from today, each from 0 to n_days - 1 (TLO's `random_date()`) """
        return self.day + np.floor(self.rng.rvs(uids) * n_days)

    def step(self):
        self.do_events()
        return

    def poll(self):
        """ TLO's `CardioMetabolicDisorders_MainPollingEvent` """
        p = self.pars
        alive = self.sim.people.alive.uids
        sm = self.sim.symptommanager
        today = self.date.to_pandas()
        n_days = ((today + pd.DateOffset(months=int(p.interval_between_polls))) - today).days # Until the next poll

        tested = self.draw(alive[~self.nc_hypertension_ever_diagnosed[alive]], 'hypertension', 'testing')
        topen = self.random_days(tested, n_days - int(p.community_testing_schedule_buffer_days))
        self.sim.healthsystem.schedule(self.testing_hsi, tested, topen=topen, tclose=self.day + n_days - int(p.community_testing_deadline_buffer_days), priority=1)

        for c in CONDITIONS:
            new = self.draw(alive[~self.nc(c)[alive]], c, 'onset')
            self.nc(c)[new] = True
            self.track('onset_condition', c, new)
            has = alive[self.nc(c)[alive]]
            removable = has
            if p[f'{c}_symptoms']:
                el = has[~sm.has(has, symptom(c))]
                onset = el[self.rng.rvs(el) < 1 - np.exp(-p.interval_between_polls / 12 * p[f'{c}_symptoms'][symptom(c)])]
                if len(onset):
                    for s in p[f'{c}_symptoms']:
                        day = self.day + int(self.rng_date.rvs(1)[0] * (n_days - int(p.symptom_onset_buffer_days))) # One day for everyone, as TLO
                        sm.change_symptom(onset, s, '+', self, date_of_onset=day)
                # TLO bug (kept to match TLO): `eligible &= ~symptom_onset` aligns on the index of those drawn for symptoms, so those who
                # already had the symptom can never lose the condition; fix: eligible &= ~df.index.isin(idx_symptom_onset)
                removable = np.setdiff1d(el, onset)
            removable = ss.uids(removable)
            lost = self.draw(removable, c, 'removal')
            self.nc(c)[lost] = False
            self.nc(f'{c}_on_medication')[lost] = False
            if c != 'hypertension':
                sm.change_symptom(lost, symptom(c), '-', self)
            has = alive[self.nc(c)[alive]]
            dies = self.draw(has, c, 'death')
            getattr(self, f'ti_death_{c}')[dies] = self.random_days(dies, n_days - 1)

        for e in EVENTS:
            has = self.draw(alive, e, 'onset')
            getattr(self, f'ti_{e}')[has] = self.random_days(has, n_days - int(p.event_buffer_days))
            before = self.nc(e)[has]
            self.track('prevalent_event', e, has[before])
            self.track('incident_event', e, has[~before])
        return

    def can_die(self, uids, c):
        """ Those not saved by medication """
        return uids[~self.nc(f'{c}_on_medication')[uids] | ~self.nc(f'{c}_medication_prevents_death')[uids]]

    def do_events(self):
        """ The deaths (TLO's `CardioMetabolicDisordersDeathEvent`), events (`CardioMetabolicDisordersEvent`) and weight loss due today """
        p = self.pars
        dem = self.sim.demography
        for c in CONDITIONS:
            ti = getattr(self, f'ti_death_{c}')
            due = (ti == self.day).uids
            if len(due):
                ti[due] = np.nan
                dem.do_death(self.can_die(due[self.nc(c)[due]], c), c)
        for e in EVENTS:
            ti = getattr(self, f'ti_{e}')
            due = (ti == self.day).uids
            if len(due):
                ti[due] = np.nan
                self.nc(e)[due] = True
                self.nc(f'{e}_date_last_event')[due] = self.day
                self.sim.symptommanager.change_symptom(due, f'{e}_damage', '+', self)
                dies = self.draw(due, e, 'death')
                self.nc(f'{e}_scheduled_date_death')[dies] = self.day + int(p.death_outcome_delay_days)
            due = (self.nc(f'{e}_scheduled_date_death') == self.day).uids # Unless treatment has cancelled it
            dem.do_death(self.can_die(due[self.nc(e)[due]], e), e)
        alive = self.sim.people.alive.raw
        lifestyle = self.sim.lifestyle
        for uids in self.weight_loss.pop(self.day, []):
            uids = uids[alive[uids]]
            lose = uids[self.rng.rvs(uids) < p.pr_bmi_reduction]
            bmi = lifestyle.li_bmi[lose]
            lifestyle.li_bmi[lose] = np.where(bmi <= 1, lifestyle.li_bmi.nan, bmi - 1) # BMI category 1 becomes unset
            self.nc_weight_loss_worked[lose] = True
        return

    def schedule_weight_loss(self, uids):
        """ A chance to lose weight, 6-12 months from now """
        p = self.pars
        lo = self.days_from_now(months=int(p.weight_loss_min_wait_months))
        hi = self.days_from_now(months=int(p.weight_loss_max_wait_months))
        days = lo + np.floor(self.rng.rvs(uids) * (hi - lo))
        for day in np.unique(days):
            self.weight_loss.setdefault(int(day), []).append(uids[days == day])

    def update_risk_score(self):
        """ The number of risk factors: low exercise, high salt, high sugar, tobacco, alcohol, and BMI category 3+ """
        ls = self.sim.lifestyle
        alive = self.sim.people.alive.uids
        self.nc_risk_score[alive] = sum(getattr(ls, k)[alive].astype(int) for k in ['li_low_ex', 'li_high_salt', 'li_high_sugar', 'li_tob', 'li_ex_alc'])
        # TLO bug (kept to match TLO): the point for BMI is added to the dead too, every year; fix: restrict it to the living
        n = self.sim.people.uid.len_used
        high = np.flatnonzero(ls.li_bmi.raw[:n] >= ls.li_bmi.code(int(self.pars.bmi_threshold_for_risk_score)))
        self.nc_risk_score.raw[high] += 1

    def person_years(self, uids):
        """ Person-years lived in the past year, by sex and age range, by these people alive now (TLO's `calc_py_lived_in_last_year()` with a mask) """
        d = self.sim.demography
        today = self.date.to_pandas()
        year_ago = self.day - (today - (today - pd.DateOffset(years=1))).days
        dob = d.date_of_birth[uids]
        end, y_end = self.sim.people.age[uids], d.age_years[uids]
        start = (year_ago - dob) / DAYS_IN_YEAR
        y_start = np.floor(start).astype(int)
        in_start, in_end = y_end - start, end - y_end
        same = y_end == y_start
        in_start[same], in_end[same] = (end - start)[same], 0
        born = start < 0
        in_start[born], y_start[born] = 0, 0
        out = {}
        for s in d.sex.categories:
            m = d.sex[uids] == d.sex.code(s)
            total = np.zeros(len(AGE_RANGES))
            for y, x in [(y_start, in_start), (y_end, in_end)]:
                total += np.bincount(np.minimum(y[m] // 5, len(AGE_RANGES) - 1), weights=x[m], minlength=len(AGE_RANGES))
            out[s] = dict(zip(AGE_RANGES, total))
        return out

    def record(self):
        """ TLO's `CardioMetabolicDisorders_LoggingEvent`: the trackers, person-years and prevalence """
        for key, tracker in [('incidence_count_by_condition', 'onset_condition'), ('incidence_count_by_incident_event', 'incident_event'),
                             ('incidence_count_by_prevalent_event', 'prevalent_event')]:
            logger.info(key=key, data=self.trackers[tracker], description=f'count of {tracker} between each successive poll of logging event every 12 months')
        self.reset_trackers()
        alive = self.sim.people.alive.uids
        for c in ALL:
            logger.info(key=f'person_years_{c}', data=self.person_years(alive[~self.nc(c)[alive]]))

        # Prevalence by sex and age, over everyone ever, the dead at their age at death (as TLO's dataframe)
        d = self.sim.demography
        n = self.sim.people.uid.len_used
        is_alive = self.sim.people.alive.raw[:n]
        age_at_death = np.nan_to_num((d.date_of_death.raw[:n] - d.date_of_birth.raw[:n]) / DAYS_IN_YEAR).astype(int)
        age_range = np.where(is_alive, d.age_range.raw[:n], np.minimum(age_at_death // 5, len(AGE_RANGES) - 1))
        group = d.sex.raw[:n] * len(AGE_RANGES) + age_range
        n_group = np.bincount(group, minlength=2 * len(AGE_RANGES))
        adults = alive[d.age_years[alive] >= 20]
        for c in ALL:
            has = np.bincount(group, weights=self.nc(c).raw[:n], minlength=2 * len(AGE_RANGES))
            with np.errstate(invalid='ignore', divide='ignore'):
                prev = has / n_group
            data = {f'sex={s}__age_range={a}': prev[i * len(AGE_RANGES) + j] for i, s in enumerate(d.sex.categories) for j, a in enumerate(AGE_RANGES)}
            logger.info(key=f'{c}_prevalence_by_age_and_sex', description='current fraction of the population classified as having condition, by sex and age', data={'data': data})
            n_has = int(self.nc(c)[adults].sum())
            logger.info(key=f'{c}_prevalence', description='current fraction of the adult population classified as having condition', data={'prevalence': n_has / len(adults)})
            if c in CONDITIONS:
                for kind in ['diagnosis', 'medication']:
                    state = self.nc(f'{c}_ever_diagnosed' if kind == 'diagnosis' else f'{c}_on_medication')
                    value = int(state[adults].sum()) / n_has if n_has else float('nan')
                    logger.info(key=f'{c}_{kind}_prevalence', description=f'current fraction of the adult population with the condition: {kind}', data={f'{c}_{kind}_prevalence': value})
        self.update_risk_score()

    def report_daly_values(self):
        """ Disability by cause, for the last month """
        alive = self.sim.people.alive.uids
        sm = self.sim.symptommanager
        w = self.daly_wts
        dw = {k: np.zeros(len(alive)) for k in self.CAUSES_OF_DISABILITY}
        dw['diabetes'][self.nc_diabetes_ever_diagnosed[alive] | self.nc_diabetes_on_medication[alive]] = w['uncomplicated']
        dw['diabetes'][sm.has(alive, symptom('diabetes'))] = w['complicated']
        dw['lower_back_pain'][sm.has(alive, symptom('chronic_lower_back_pain'))] = w['lbp']
        dw['chronic_kidney_disease'][sm.has(alive, symptom('chronic_kidney_disease'))] = w['ckd']
        dw['stroke'][self.nc_ever_stroke[alive]] = w['stroke']
        dw['chronic_ischemic_hd'][sm.has(alive, symptom('chronic_ischemic_hd'))] = w['cihd']
        today = self.date.to_pandas()
        month = (today - (today - pd.DateOffset(months=1))).days
        start = np.maximum(self.nc_ever_heart_attack_date_last_event[alive], self.day - month)
        dw['heart_attack'] = np.nan_to_num(np.clip(self.day - start, 0, month)) / month * w['heart_attack']
        return dw

    def level(self, c):
        return '3' if c == 'chronic_kidney_disease' else '1b'

    def do_at_generic_first_appt(self, uids, hsi):
        """ Investigations for the conditions someone has symptoms of, or is due a routine check for (bits of `info`; bit 5: any symptom) """
        p = self.pars
        uids = uids[self.sim.demography.age_years[uids] > p.min_age_for_assessment_years]
        sm = self.sim.symptommanager
        info = np.zeros(len(uids), dtype=int)
        for i, c in enumerate(CONDITIONS):
            new = ~self.nc(f'{c}_ever_diagnosed')[uids]
            has = sm.has(uids, symptom(c)) if c != 'hypertension' else np.zeros(len(uids), dtype=bool)
            last = self.nc(f'{c}_date_last_test')[uids]
            due = np.isnan(last) | (self.day - last > DAYS_IN_YEAR / p.tests_per_year)
            check = due & (self.rng.rvs(uids) < p[f'{c}_hsi']['pr_assessed_other_symptoms'])
            info |= (new & (has | check)).astype(int) << i
            info |= (new & has).astype(int) << 5
        go = (info & 31) > 0
        self.sim.healthsystem.schedule(self.investigations_hsi, uids[go], info=info[go])

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ Emergency care for a stroke or heart attack in the last 3 days (bits of `info`) """
        sm = self.sim.symptommanager
        info = np.zeros(len(uids), dtype=int)
        for i, e in enumerate(EVENTS):
            info |= (sm.has(uids, f'{e}_damage') & (self.day - self.nc(f'{e}_date_last_event')[uids] <= self.pars.emergency_care_symptom_max_days)).astype(int) << i
        self.sim.healthsystem.schedule(self.emergency_hsi, uids[info > 0], priority=1, info=info[info > 0])

    def test(self, hsi, uids, c):
        """ A test for a condition; those found to have it are diagnosed and start medication (returned) """
        found = uids[hsi.run_dx_test(f'assess_{c}', uids)]
        if c in CONDITIONS:
            self.nc(f'{c}_date_last_test')[uids] = self.day
        self.nc(f'{c}_date_diagnosis')[found] = self.day
        self.nc(f'{c}_ever_diagnosed')[found] = True
        return found

    def start_medication(self, uids, c):
        self.sim.healthsystem.schedule(self.start_hsi, uids, level=self.level(c), info=ALL.index(c))

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {f'number with {c}': self.count_by_sex_and_age(self.nc(c)[alive]) for c in CONDITIONS}


class HSI_CardioMetabolicDisorders_CommunityTestingForHypertension(HSI):
    """ A blood pressure measurement in the community """
    TREATMENT_ID = 'CardioMetabolicDisorders_Prevention_CommunityTestingForHypertension'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        self.add_equipment(uids, {'Blood pressure machine'})
        m.start_medication(m.test(self, uids, 'hypertension'), 'hypertension')


class HSI_CardioMetabolicDisorders_Investigations(HSI):
    """ Tests for the conditions in `info` (bits; bit 5: has a symptom); weight loss if nothing is found and there are 2+ risk factors """
    TREATMENT_ID = 'CardioMetabolicDisorders_Investigation'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        bits = lambda cs: np.bitwise_or.reduce([1 << CONDITIONS.index(c) for c in cs])
        self.add_equipment(uids[(info & bits(['diabetes', 'chronic_kidney_disease', 'chronic_ischemic_hd'])) > 0], ANALYSERS)
        found_any = np.zeros(len(uids), dtype=bool)
        for i, c in enumerate(CONDITIONS):
            # TLO bug (kept to match TLO): the ECG and stethoscope are for 'chronic_ischemic_heart_disease', which isn't a condition, so are never used; fix: 'chronic_ischemic_hd'
            rows = ((info >> i) & 1).astype(bool) & ~m.nc(f'{c}_ever_diagnosed')[uids]
            found = m.test(self, uids[rows], c)
            m.start_medication(found, c)
            found_any |= np.isin(uids, found)
        advise = ~found_any & (m.nc_risk_score[uids] >= p.min_risk_factors_for_scheduled_weight_loss) & ~m.nc_ever_weight_loss_treatment[uids]
        m.nc_ever_weight_loss_treatment[uids[advise]] = True
        m.schedule_weight_loss(uids[advise])
        bp = (info & (1 << 5)) > 0
        bp &= ~((info >> CONDITIONS.index('hypertension')) & 1).astype(bool)
        bp &= m.rng.rvs(uids) < p.hypertension_hsi['pr_assessed_other_symptoms']
        self.add_equipment(uids[bp], {'Blood pressure machine'})
        m.start_medication(m.test(self, uids[bp], 'hypertension'), 'hypertension')


class HSI_CardioMetabolicDisorders_StartWeightLossAndMedication(HSI):
    """ Weight-loss advice (if overweight, except for CKD), and medication for the condition or event `ALL[info]`, if available """
    TREATMENT_ID = 'CardioMetabolicDisorders_Prevention_WeightLoss'
    FACILITY_LEVEL = '1b' # '3' for chronic kidney disease
    FOOTPRINTS = [{'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        lifestyle = self.sim.lifestyle
        blank = np.zeros(len(uids), dtype=bool)
        for k in np.unique(info):
            c = ALL[k]
            rows = info == k
            these = uids[rows]
            on = m.nc(f'{c}_on_medication')[these]
            if c != 'chronic_kidney_disease':
                advise = these[lifestyle.li_bmi[these] > lifestyle.li_bmi.code(int(p.bmi_threshold_weight_loss_advice))]
                self.add_equipment(advise, {'Weighing scale'})
                m.nc_ever_weight_loss_treatment[advise] = True
                m.schedule_weight_loss(advise)
            blank[rows] = on
            new = these[~on]
            hsi_pars = p[f'{c}_hsi']
            got = self.get_consumables(new, {int(hsi_pars['medication_item_code']): START_DOSE[c]}, level=m.level(c))
            started = new[got]
            m.nc(f'{c}_on_medication')[started] = True
            m.nc(f'{c}_medication_prevents_death')[started] = m.rng.rvs(started) < hsi_pars['pr_treatment_works']
            topen = m.days_from_now(months=int(p.medication_refill_interval_months))
            self.hs.schedule(m.refill_hsi, started, topen=topen, tclose=topen + int(p.medication_refill_deadline_window_days), priority=1, level=m.level(c), info=k)
            if c == 'chronic_kidney_disease':
                dialysis = started[m.rng.rvs(started) < p.prob_ckd_patient_gets_dialysis]
                self.hs.schedule(m.dialysis_hsi, dialysis, tclose=m.day + 1, priority=1)
            missed = new[~got]
            again = missed[m.rng.rvs(missed) < hsi_pars.get('pr_seeking_further_appt_if_drug_not_available', 0)]
            self.hs.schedule(self, again, topen=m.day + int(p.retry_appointment_start_delay_days), tclose=m.day + int(p.retry_appointment_deadline_days),
                             priority=1, level=m.level(c), info=k)
        return blank


class HSI_CardioMetabolicDisorders_Refill_Medication(HSI):
    """ A month's medication for the condition `ALL[info]`; someone not given it stops taking it """
    TREATMENT_ID = 'CardioMetabolicDisorders_Treatment'
    FACILITY_LEVEL = '1b' # '3' for chronic kidney disease
    FOOTPRINTS = [{'Over5OPD': 1}]

    def did_not_run(self, uids, info):
        for k in np.unique(info):
            self.module[f'nc_{ALL[k]}_on_medication'][uids[info == k]] = False

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        blank = np.zeros(len(uids), dtype=bool)
        for k in np.unique(info):
            c = ALL[k]
            rows = info == k
            these = uids[rows]
            gone = ~m.nc(c)[these]
            m.nc(f'{c}_on_medication')[these[gone]] = False
            off = gone | ~m.nc(f'{c}_on_medication')[these]
            blank[rows] = off
            on = these[~off]
            got = self.get_consumables(on, {int(p[f'{c}_hsi']['medication_item_code']): REFILL_DOSE[c]}, level=m.level(c))
            topen = m.days_from_now(months=1)
            self.hs.schedule(self, on[got], topen=topen, tclose=topen + 7, priority=1, level=m.level(c), info=k)
            missed = on[~got]
            m.nc(f'{c}_on_medication')[missed] = False
            again = missed[m.rng.rvs(missed) < p[f'{c}_hsi'].get('pr_seeking_further_appt_if_drug_not_available', 0)]
            self.hs.schedule(self, again, topen=m.day + int(p.retry_appointment_start_delay_days), tclose=m.day + int(p.retry_appointment_deadline_days),
                             priority=1, level=m.level(c), info=k)
        return blank


class HSI_CardioMetabolicDisorders_Dialysis_Refill(HSI):
    """ A dialysis session, every 3 days for as long as the person has chronic kidney disease """
    TREATMENT_ID = 'CardioMetabolicDisorders_Treatment_Haemodialysis'
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'Over5OPD': 1}]
    EQUIPMENT_USED = {'Chair', 'Dialysis Machine', 'Dialyser (Artificial Kidney)', 'Bloodlines', 'Dialysate solution', 'Dialysis water treatment system'}

    def apply(self, uids, info):
        m = self.module
        ckd = m.nc_chronic_kidney_disease[uids]
        these = uids[ckd]
        m.nc_ckd_total_dialysis_sessions[these] = m.nc_ckd_total_dialysis_sessions[these] + 1
        self.add_equipment(these, self.EQUIPMENT_USED)
        self.next_session(these)
        return ~ckd

    def never_ran(self, uids, info):
        self.next_session(uids)

    def next_session(self, uids):
        day = self.module.day + 3
        self.hs.schedule(self, uids, topen=day, tclose=day + 1, priority=1)


class HSI_CardioMetabolicDisorders_SeeksEmergencyCareAndGetsTreatment(HSI):
    """ Emergency care for the events in `info` (bits): diagnosis, and treatment that may prevent death; and maybe a blood pressure test """
    TREATMENT_ID = 'CardioMetabolicDisorders_Treatment'
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{'AccidentsandEmerg': 1}]
    EVENT_EQUIPMENT = {'ever_stroke': {'Computed Tomography (CT machine)', 'CT scanner accessories', 'Analyser, Blood Gas', 'Knee continuous passive motion machine',
                                       'Knee continuous range of motion machine', 'Dual ergometer', 'Patellar reflex hammer'},
                       'ever_heart_attack': {'Electrocardiogram', 'Analyser, Blood Gas'}}

    def apply(self, uids, info):
        m = self.module
        p = m.pars
        eq = self.hs.equipment
        self.add_equipment(uids, eq.from_pkg_names('ICU'))
        for i, e in enumerate(EVENTS):
            these = uids[((info >> i) & 1).astype(bool)]
            self.add_equipment(these, self.EVENT_EQUIPMENT[e] | eq.from_pkg_names('Emergency'))
            found = m.test(self, these, e)
            cared = found[p.prob_care_provided_given_seek_emergency_care > m.rng.rvs(found)]
            treated = cared[self.get_consumables(cared, {int(p[f'{e}_hsi']['emergency_medication_item_code']): 20 if e == 'ever_stroke' else 40})]
            m.nc(f'{e}_on_medication')[treated] = True
            m.nc(f'{e}_medication_prevents_death')[treated] = m.rng.rvs(treated) < p[f'{e}_hsi']['pr_treatment_works']
            saved = treated[m.nc(f'{e}_medication_prevents_death')[treated]]
            m.nc(f'{e}_scheduled_date_death')[saved] = np.nan
            self.sim.symptommanager.change_symptom(saved, f'{e}_damage', '-', m)
            m.start_medication(saved, e)
        bp = uids[m.rng.rvs(uids) < p.hypertension_hsi['pr_assessed_other_symptoms']]
        m.start_medication(m.test(self, bp, 'hypertension'), 'hypertension')
