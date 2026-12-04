"""
PregnancySupervisor: the antenatal period, from conception to the end of pregnancy (as TLO's
`tlo.methods.pregnancy_supervisor`): early pregnancy loss (ectopic pregnancy, spontaneous and induced abortion),
complications by gestational age (anaemia, hypertensive disorders, gestational diabetes, placental abruption,
antepartum haemorrhage, premature rupture of membranes and chorioamnionitis, syphilis), preterm labour, antenatal
stillbirth and maternal death, care seeking for emergencies and for antenatal care, and the disability of all the
maternal modules.

It also keeps what the maternal modules share: TLO's `mother_and_newborn_info` (`mni`, a Table), the outcome counter
and its yearly logs, and the queue of the modules' events (see pregnancy_helper_functions.py).
"""
import functools

import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.methods import pregnancy_supervisor_lm as lm
from tlo.core import DAYS_IN_MONTH, DAYS_IN_YEAR, Cause, read_pars, resources
from tlo.methods.healthseekingbehaviour import HSI_GenericEmergencyFirstAppt
from tlo.methods.pregnancy_helper_functions import (MaternalModule, Table, check_for_risk_of_death_from_cause_maternal,
                                         generate_mnh_outcome_counter, log_mni_for_maternal_death, pick, randint,
                                         scale_linear_model_at_initialisation, scaled_odds)

__all__ = ['PregnancySupervisor']

logger = logging.getLogger('tlo.methods.pregnancy_supervisor')
logger.setLevel(logging.INFO)

HTN = ['none', 'gest_htn', 'severe_gest_htn', 'mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia']
HTN_STATES = HTN[1:] # Those of the progression matrices
ABORTION_COMPLICATIONS = dict(sepsis=1, haemorrhage=2, injury=4, other=8) # Bits of ps_abortion_complications

DATES = ['abortion_onset', 'abortion_haem_onset', 'abortion_sep_onset', 'eclampsia_onset', 'mild_mod_aph_onset', 'severe_aph_onset',
         'chorio_onset', 'ectopic_onset', 'ectopic_rupture_onset', 'gest_diab_onset', 'gest_diab_diagnosed_onset', 'gest_diab_resolution',
         *[f'{s}_anaemia{pp}_{x}' for pp in ['', '_pp'] for s in ['none', 'mild', 'moderate', 'severe'] for x in ['onset', 'resolution']],
         'hypertension_onset', 'hypertension_resolution', 'obstructed_labour_onset', 'sepsis_onset', 'uterine_rupture_onset',
         'mild_mod_pph_onset', 'severe_pph_onset', 'secondary_pph_onset', *[f'{f}_fistula_{x}' for f in ['vesicovaginal', 'rectovaginal'] for x in ['onset', 'resolution']],
         'pred_syph_infect']
LABOUR_DEFAULTS = dict( # TLO's default_labour_values, reset by Labour at the onset of labour
    labour_state=None, birth_weight='normal_birth_weight', birth_size='average_for_gestational_age', delivery_setting=None, twins=None,
    twin_count=0, twin_one_comps=False, pnc_twin_one='none', bf_status_twin_one='none', eibf_status_twin_one=False, an_placental_abruption=None,
    corticosteroids_given=False, clean_birth_practices=False, abx_for_prom_given=False, abx_for_pprom_given=False, endo_pp=False,
    retained_placenta=False, uterine_atony=False, amtsl_given=False, cpd=False, mode_of_delivery='vaginal_delivery',
    neo_will_receive_resus_if_needed=False, hsi_cant_run=False, sought_care_for_complication=False, sought_care_labour_phase='none',
    referred_for_cs=False, referred_for_blood=False, received_blood_transfusion=False, referred_for_surgery=False, death_in_labour=False,
    single_twin_still_birth=False, will_receive_pnc='none', passed_through_week_one=False)
MNI_DEFAULTS = dict(delete_mni=False, didnt_seek_care=False, chorio_in_preg=False, cons_not_avail=False, comp_not_avail=False, hcw_not_avail=False, ga_anc_one=0.0,
                    **{d: np.nan for d in DATES}, test_run=False, new_onset_spe=False, cs_indication='none', **LABOUR_DEFAULTS)
ACUTE = ['abortion', 'abortion_haem', 'abortion_sep', 'ectopic', 'ectopic_rupture', 'mild_mod_aph', 'severe_aph', 'chorio', 'eclampsia',
         'obstructed_labour', 'sepsis', 'uterine_rupture', 'mild_mod_pph', 'severe_pph', 'secondary_pph']
CHRONIC = ['hypertension', 'gest_diab', 'mild_anaemia', 'moderate_anaemia', 'severe_anaemia', 'mild_anaemia_pp', 'moderate_anaemia_pp',
           'severe_anaemia_pp', 'vesicovaginal_fistula', 'rectovaginal_fistula']
DALY_CODES = dict(abortion=352, abortion_haem=339, abortion_sep=340, ectopic=351, ectopic_rupture=338, mild_mod_aph=339, severe_aph=338,
                  chorio=340, mild_anaemia=476, mild_anaemia_pp=476, moderate_anaemia=480, moderate_anaemia_pp=478, severe_anaemia=478,
                  severe_anaemia_pp=478, eclampsia=861, hypertension=343, gest_diab=971, obstructed_labour=348, uterine_rupture=338, sepsis=340,
                  mild_mod_pph=339, severe_pph=338, secondary_pph=339, vesicovaginal_fistula=349, rectovaginal_fistula=350)


MATERNAL = Cause('Maternal Disorders', 'Maternal disorders')


class PregnancySupervisor(MaternalModule):
    """ Pregnancy, week by week, from conception until birth or pregnancy loss """
    INIT_DEPENDENCIES = {'Demography'}
    OPTIONAL_INIT_DEPENDENCIES = {'CardioMetabolicDisorders', 'HealthBurden', 'Hiv', 'Malaria'}
    ADDITIONAL_DEPENDENCIES = {'CareOfWomenDuringPregnancy', 'Contraception', 'HealthSystem', 'Labour', 'Lifestyle'}
    CAUSES_OF_DEATH = {c: MATERNAL for c in ['ectopic_pregnancy', 'spontaneous_abortion', 'induced_abortion', 'antepartum_haemorrhage',
                                             'severe_gestational_hypertension', 'severe_pre_eclampsia', 'eclampsia', 'antenatal_sepsis']}
    CAUSES_OF_DISABILITY = {'maternal': MATERNAL}

    def __init__(self, name='pregnancysupervisor', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_PregnancySupervisor' / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.FloatArr('ps_gestational_age_in_weeks', default=0.0),
            ss.FloatArr('ps_date_of_anc1', label='Day the first ANC visit is scheduled for'),
            ss.CatArr('ps_ectopic_pregnancy', ['none', 'not_ruptured', 'ruptured'], default='none'),
            ss.BoolArr('ps_multiple_pregnancy'),
            ss.BoolArr('ps_placenta_praevia'),
            ss.BoolArr('ps_syphilis'),
            ss.CatArr('ps_anaemia_in_pregnancy', ['none', 'mild', 'moderate', 'severe'], default='none'),
            ss.BoolArr('ps_anc4'),
            ss.IntArr('ps_abortion_complications', default=0, label='Bitset of the complications of abortion'),
            ss.BoolArr('ps_prev_spont_abortion'),
            ss.BoolArr('ps_prev_stillbirth'),
            ss.CatArr('ps_htn_disorders', HTN, default='none'),
            ss.BoolArr('ps_prev_pre_eclamp'),
            ss.CatArr('ps_gest_diab', ['none', 'uncontrolled', 'controlled'], default='none'),
            ss.BoolArr('ps_prev_gest_diab'),
            ss.BoolArr('ps_placental_abruption'),
            ss.CatArr('ps_antepartum_haemorrhage', ['none', 'mild_moderate', 'severe'], default='none'),
            ss.BoolArr('ps_premature_rupture_of_membranes'),
            ss.BoolArr('ps_chorioamnionitis'),
            ss.BoolArr('ps_emergency_event'),
        )
        self.rng = ss.random(name='pregnancy_supervisor')
        self.mother_and_newborn_info = Table(**MNI_DEFAULTS) # The mni, as TLO
        self.anc_ints = set() # TLO bug (kept to match TLO): every woman's mni shares one 'anc_ints' list (a shallow copy of the defaults), so an intervention given once in two at ANC is never given again to anyone; fix: a list per woman
        self.mnh_outcome_counter = generate_mnh_outcome_counter()['counter']
        self.started = False
        self.ps_linear_models = dict(early_initiation_anc4=lm.early_initiation_anc4, ectopic_pregnancy_death=lm.ectopic_pregnancy_death,
                                     spontaneous_abortion=lm.spontaneous_abortion, spontaneous_abortion_death=lm.spontaneous_abortion_death,
                                     induced_abortion_death=lm.induced_abortion_death, maternal_anaemia=lm.maternal_anaemia,
                                     early_onset_labour=lm.preterm_labour, placenta_praevia=lm.placenta_praevia,
                                     placental_abruption=lm.placental_abruption, antepartum_haem=lm.antepartum_haem, gest_diab=lm.gest_diab,
                                     gest_htn=lm.gest_htn, pre_eclampsia=lm.pre_eclampsia, antenatal_stillbirth=lm.antenatal_stillbirth)
        self.emergency_hsi = HSI_GenericEmergencyFirstAppt(self)
        return

    def init_post(self):
        super().init_post()
        self.mni.grow(self.sim.people.uid.len_used)
        self.update_current_parameter_dictionary(list_position=0)
        p = self.cp
        hb = self.other('healthburden')
        if hb is not None:
            self.daly_weights = {k: hb.get_daly_weight(code) for k, code in DALY_CODES.items()}

        # Women of reproductive age who have had a miscarriage before
        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_years[alive]
        women = alive[self.sim.people.female[alive] & (age > p['min_age_reproductive']) & (age < p['max_age_reproductive'])]
        self.ps_prev_spont_abortion[women[self.chance(women, p['prob_previous_miscarriage_at_baseline'])]] = True

        self.regular(self.pregnancy_supervisor_event, days=7 * int(p['main_polling_frequency_weeks']))
        self.regular(self.logging_event, years=1, start=pd.DateOffset(years=1))
        year = int(p['parameter_update_year'])
        update = pd.Timestamp(year if self.date.year < year else self.date.year, 1, 1)
        self.schedule((update - self.sim.t.start.to_pandas()).days, self.parameter_update_event)
        if self.date.year <= p['analysis_year']:
            self.schedule((pd.Timestamp(int(p['analysis_year']), 1, 1) - self.sim.t.start.to_pandas()).days, self.analysis_event)
        return

    def scale_all_models(self):
        """ The scaling of the linear models, which TLO does once every module has its starting population: before the first maternal event """
        if not self.started:
            self.started = True
            self.scale_models()
            self.sim.labour.scale_models()

    def scale_models(self):
        mod = self.ps_linear_models
        for name, key in [('placenta_praevia', 'prob_placenta_praevia'), ('maternal_anaemia', 'baseline_prob_anaemia_per_month'),
                          ('gest_diab', 'prob_gest_diab_per_month'), ('gest_htn', 'prob_gest_htn_per_month'),
                          ('pre_eclampsia', 'prob_pre_eclampsia_per_month'), ('placental_abruption', 'prob_placental_abruption_per_month'),
                          ('antenatal_stillbirth', 'prob_still_birth_per_month'), ('early_initiation_anc4', 'odds_early_init_anc4'),
                          ('spontaneous_abortion', 'prob_spontaneous_abortion_per_month'), ('early_onset_labour', 'baseline_prob_early_labour_onset')]:
            scale_linear_model_at_initialisation(self, mod[name], key)

    def on_birth(self, mothers, children):
        self.mni.grow(self.sim.people.uid.len_used)

    def further_on_birth_pregnancy_supervisor(self, mothers):
        """ At a birth (or an intrapartum stillbirth): the end of pregnancy for the mothers alive (TLO's function of the same name) """
        mothers = mothers[self.alive(mothers)]
        self.ps_gestational_age_in_weeks[mothers] = 0
        self.ps_date_of_anc1[mothers] = np.nan
        anaemia = self.ps_anaemia_in_pregnancy[mothers]
        for code, level in enumerate(['none', 'mild', 'moderate', 'severe']):
            if code:
                self.counter[f'an_anaemia_{level}'] += int((anaemia == code).sum())
        gdm = mothers[self.ps_gest_diab[mothers] != self.ps_gest_diab.code('none')]
        self.ps_gest_diab[gdm] = 'none'
        self.mni.store(gdm[~np.isnan(self.mni.gest_diab_onset[gdm])], 'gest_diab_resolution', self.day)

    def pregnancy_supervisor_property_reset(self, uids):
        for name in ['ps_multiple_pregnancy', 'ps_placenta_praevia', 'ps_syphilis', 'ps_anc4', 'ps_placental_abruption',
                     'ps_premature_rupture_of_membranes', 'ps_chorioamnionitis', 'ps_emergency_event']:
            self[name][uids] = False
        self.ps_gestational_age_in_weeks[uids] = 0
        self.ps_date_of_anc1[uids] = np.nan
        for name in ['ps_anaemia_in_pregnancy', 'ps_htn_disorders', 'ps_gest_diab', 'ps_antepartum_haemorrhage']:
            self[name][uids] = 'none'

    def apply_linear_model(self, model, uids):
        return self.rng.rvs(uids) < self.ps_linear_models[model](self, uids, year=self.date.year)

    # --- Disability

    def report_daly_values(self):
        """ A month's disability from the maternal complications of every module, from the dates of onset and resolution in the mni """
        mni, p = self.mni, self.daly_weights
        alive = self.sim.people.alive.uids
        uids = alive[mni.has[alive]]
        today, month_ago = self.day, self.days_from_now(months=-1)
        daly = np.zeros(len(uids))
        for comp in ACUTE: # A month's weight for an onset in the last month
            onset = getattr(mni, f'{comp}_onset')
            o = onset[uids]
            recent = (o >= month_ago) & (o <= today)
            daly[recent] += p[comp]
            onset[uids[recent]] = np.nan
        for comp in CHRONIC: # Weight for the days with the complication
            onset, resolution = getattr(mni, f'{comp}_onset'), getattr(mni, f'{comp}_resolution')
            o, r = onset[uids], resolution[uids]
            daily = p[comp] / DAYS_IN_YEAR
            ongoing = ~np.isnan(o) & np.isnan(r)
            daly[ongoing & (o < month_ago)] += p[comp] / DAYS_IN_YEAR * (DAYS_IN_YEAR / 12)
            new = ongoing & (o >= month_ago) & (o <= today)
            daly[new] += (today - o[new]) * daily
            ended = ~np.isnan(o) & ~np.isnan(r)
            again = ended & (r < o) # Resolved, then a new onset
            skip = again & (r == month_ago) & (o == today)
            calc = again & ~skip
            daly[calc] += daily * (DAYS_IN_MONTH - (o[calc] - r[calc]))
            resolution[uids[calc]] = np.nan
            done = ended & (r >= o)
            daly[done] += (r[done] - month_ago) * daily
            onset[uids[done]] = np.nan
            resolution[uids[done]] = np.nan
        daly = np.minimum(daly, 1)
        # Entries of women no longer pregnant or postnatal are deleted after their last month of disability
        keep = self.props['is_pregnant'][uids] | self.props['la_is_postpartum'][uids] | (self.ps_ectopic_pregnancy[uids] != self.ps_ectopic_pregnancy.code('none'))
        dele = mni.delete_mni[uids]
        mni.delete_mni[uids[dele & keep]] = False
        mni.has[uids[dele & ~keep]] = False
        out = np.zeros(len(alive))
        out[np.searchsorted(alive, uids)] = daly
        return out

    # --- Care seeking and the risk of death

    def schedule_anc_one(self, uids, months):
        """ The first ANC visit, on a day in the month of pregnancy given for each woman (TLO's `schedule_anc_one()`) """
        p = self.cp
        week = int(p['week_length_minus_one'])
        lo = np.array([p[f'anc_month_{m}_min_week'] if 2 < m < 10 else 0 for m in range(11)])
        hi = np.array([p[f'anc_month_{m}_max_week'] if 2 < m < 10 else 1 for m in range(11)])
        earliest = months == p['earliest_anc_care_seeking_month']
        weeks = randint(self.u(uids), lo[months], hi[months]) - p['week_anc_care_seeking_applied']
        days = np.where(earliest, randint(self.u(uids), 0, week), weeks * 7 + randint(self.u(uids), 0, week))
        first = self.day + days
        self.ps_date_of_anc1[uids] = first
        self.sim.healthsystem.schedule(self.sim.careofwomenduringpregnancy.anc_contacts[1], uids, topen=first, tclose=first + p['hsi_event_window_days'], priority=0)

    def care_seeking_pregnancy_loss_complications(self, uids, cause):
        """ Whether each woman seeks emergency care after a pregnancy loss or ectopic pregnancy; those who do are seen at a first appointment """
        p = self.cp
        prob = p['prob_care_seeking_ectopic_pre_rupture'] if cause == 'ectopic_pre_rupture' else p['prob_seek_care_pregnancy_loss']
        seek = self.chance(uids, prob)
        self.sim.healthsystem.schedule(self.emergency_hsi, uids[seek], topen=self.day, tclose=self.day + p['hsi_event_window_days'], priority=0)
        self.mni.didnt_seek_care[uids[~seek]] = True
        return seek

    def apply_risk_of_death_from_monthly_complications(self, uids):
        """ Death of the women with complications who aren't treated; the survivors' complications ease """
        mni = self.mni
        causes = check_for_risk_of_death_from_cause_maternal(self, uids, timing='antenatal')
        dead = causes != None # noqa: E711
        self.maternal_deaths(uids[dead], causes[dead])
        s = uids[~dead]
        mni.didnt_seek_care[s] = False
        htn = self.ps_htn_disorders[s]
        mni.new_onset_spe[s[(htn == self.ps_htn_disorders.code('severe_pre_eclamp')) & mni.new_onset_spe[s]]] = False
        self.ps_htn_disorders[s[htn == self.ps_htn_disorders.code('eclampsia')]] = 'severe_pre_eclamp'
        self.ps_chorioamnionitis[s] = False

    def maternal_deaths(self, uids, causes, delete=True):
        """ Deaths of women from maternal causes, logged as TLO, and their mni deleted """
        log_mni_for_maternal_death(self, uids)
        self.counter['direct_mat_death'] += len(uids)
        for c in np.unique(causes):
            self.sim.demography.do_death(uids[causes == c], c)
        if delete:
            self.mni.has[uids] = False

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        """ Treatment for ectopic pregnancy, or for the complications of abortion """
        p = self.cp
        hs = self.sim.healthsystem
        cow = self.sim.careofwomenduringpregnancy
        kw = dict(topen=self.day, tclose=self.day + p['hsi_event_window_days'], priority=0)
        hs.schedule(cow.ectopic_hsi, uids[self.ps_ectopic_pregnancy[uids] != self.ps_ectopic_pregnancy.code('none')], **kw)
        hs.schedule(cow.pac_hsi, uids[self.ps_abortion_complications[uids] != 0], **kw)

    # --- The weekly event

    def pregnant_at(self, weeks=None, ectopic=True, labour=False, admitted=False, emergency=False):
        """ Women alive and pregnant (at these gestational ages, if given), optionally not ectopic, not in labour, not admitted for delivery, without an emergency """
        alive = self.sim.people.alive.uids
        uids = alive[self.alive(alive) & self.props['is_pregnant'][alive]]
        keep = np.ones(len(uids), dtype=bool) if weeks is None else np.isin(self.ps_gestational_age_in_weeks[uids], weeks)
        if ectopic:
            keep &= self.ps_ectopic_pregnancy[uids] == self.ps_ectopic_pregnancy.code('none')
        if labour:
            keep &= ~self.props['la_currently_in_labour'][uids]
        if admitted:
            adm = self.props['ac_admitted_for_immediate_delivery']
            keep &= adm[uids] == adm.code('none')
        if emergency:
            keep &= ~self.ps_emergency_event[uids]
        return uids[keep]

    def pregnancy_supervisor_event(self):
        """ TLO's weekly `PregnancySupervisorEvent`: gestational age, then risks of complications by gestational age, care seeking, and stillbirth """
        p = self.cp
        mni = self.mni
        alive = self.sim.people.alive.uids
        preg = alive[self.alive(alive) & self.props['is_pregnant'][alive]]
        self.ps_gestational_age_in_weeks[preg] = np.ceil((self.day - self.props['date_of_last_pregnancy'][preg]) / 7) + 2
        mni.reset(preg[self.ps_gestational_age_in_weeks[preg] == 3]) # A new entry for each newly pregnant woman

        # At three weeks: ectopic pregnancy, twins, placenta praevia and syphilis
        first = p['gestation_week_for_first_risk_application']
        new = self.pregnant_at([first], ectopic=False)
        ectopic = new[self.chance(new, p['prob_ectopic_pregnancy'])]
        self.ps_ectopic_pregnancy[ectopic] = 'not_ruptured'
        self.counter['ectopic_unruptured'] += len(ectopic)
        self.schedule(self.day + randint(self.u(ectopic), p['ectopic_event_min_weeks'] * 7, p['ectopic_event_max_weeks'] * 7), self.ectopic_pregnancy_event, ectopic)
        new = self.pregnant_at([first])
        twins = new[self.chance(new, p['prob_multiples'])]
        self.ps_multiple_pregnancy[twins] = True
        self.counter['multiple_pregnancy'] += len(twins)
        praevia = new[self.apply_linear_model('placenta_praevia', new)]
        self.ps_placenta_praevia[praevia] = True
        self.counter['placenta_praevia'] += len(praevia)
        syph = new[self.chance(new, p['prob_syphilis_during_pregnancy'])]
        onset = self.day + randint(self.u(syph), 0, p['pregnancy_max_days'])
        mni.pred_syph_infect[syph] = onset
        self.schedule(onset, self.syphilis_in_pregnancy_event, syph)

        # Then risks by gestational age, in TLO's order
        self.apply_risk_of_abortion(self.pregnant_at([4, 8, 13, 17, 22]), 'spontaneous_abortion')
        self.apply_risk_of_abortion(self.pregnant_at([8, 13, 17, 22]), 'induced_abortion')
        if not p['ps_analysis_in_progress']:
            self.schedule_first_anc_contact_for_new_pregnancy(self.pregnant_at([8]))
        self.apply_risk_of_anaemia(self.pregnant_at([4, 8, 13, 17, 22, 27, 31, 35, 40]))
        later = [22, 27, 31, 35, 40]
        self.apply_risk_of_hypertensive_disorders(later)
        self.apply_risk_of_gestational_diabetes(self.pregnant_at(later))
        self.apply_risk_of_placental_abruption(later)
        self.apply_risk_of_antepartum_haemorrhage(later)
        self.apply_risk_of_premature_rupture_of_membranes_and_chorioamnionitis(self.pregnant_at(later, labour=True))
        self.apply_risk_of_progression_of_hypertension([27, 31, 35, 40])
        self.apply_risk_of_death_from_hypertension(self.pregnant_at([27, 31, 35, 40], labour=True))
        self.apply_risk_of_preterm_labour(self.pregnant_at([22, 27, 31, 35], labour=True, admitted=True))

        # Care seeking for emergencies, or the risk of death without care
        cand = self.pregnant_at(labour=True)
        cand = cand[self.ps_emergency_event[cand] & (self.props['la_due_date_current_pregnancy'][cand] != self.day)]
        seek = self.chance(cand, p['prob_seek_care_pregnancy_complication'])
        inpatient = self.sim.healthsystem.hs_is_inpatient[cand]
        self.sim.healthsystem.schedule(self.sim.careofwomenduringpregnancy.antenatal_ward_hsi, cand[seek & ~inpatient], topen=self.day,
                                       tclose=self.day + p['hsi_event_window_days'], priority=0)
        for group in [cand[seek & inpatient], cand[~seek]]:
            self.ps_emergency_event[group] = False
            mni.didnt_seek_care[group] = True
            self.apply_risk_of_death_from_monthly_complications(group)

        # Stillbirth, and induction or stillbirth after term
        sb = self.pregnant_at([27, 31, 35, 40], labour=True, admitted=True, emergency=True)
        self.still_birth(sb[self.apply_linear_model('antenatal_stillbirth', sb)])
        self.induction_care_seeking_and_still_birth_risk(self.pregnant_at([41, 42, 43, 44, 45], labour=True, admitted=True, emergency=True))
        self.ps_emergency_event[cand] = False

    def apply_risk_of_abortion(self, uids, kind):
        p = self.cp
        if kind == 'spontaneous_abortion':
            lost = uids[self.apply_linear_model('spontaneous_abortion', uids)]
        else:
            lost = uids[self.chance(uids, p['prob_induced_abortion_per_month'])]
        self.counter[kind] += len(lost)
        self.sim.contraception.end_pregnancy(lost)
        self.mni.delete_mni[lost] = True
        self.end_of_pregnancy(lost)
        if kind == 'spontaneous_abortion':
            self.ps_prev_spont_abortion[lost] = True
        comp = lost[self.chance(lost, p['prob_complicated_sa' if kind == 'spontaneous_abortion' else 'prob_complicated_ia'])]
        self.counter[f'complicated_{kind}'] += len(comp)
        self.apply_risk_of_abortion_complications(comp, kind)

    def end_of_pregnancy(self, uids):
        """ The properties of a pregnancy, reset in each module after a loss """
        self.sim.labour.reset_due_date(uids, np.nan)
        self.pregnancy_supervisor_property_reset(uids)
        self.sim.careofwomenduringpregnancy.care_of_women_in_pregnancy_property_reset(uids)

    def apply_risk_of_abortion_complications(self, uids, cause):
        p, mni = self.cp, self.mni
        bits = self.ps_abortion_complications
        if cause == 'induced_abortion':
            inj = uids[self.chance(uids, p['prob_injury_post_abortion'])]
            bits[inj] = bits[inj] | ABORTION_COMPLICATIONS['injury']
            self.counter[f'{cause}_injury'] += len(inj)
        for comp, key, onset in [('haemorrhage', 'prob_haemorrhage_post_abortion', 'abortion_haem_onset'), ('sepsis', 'prob_sepsis_post_abortion', 'abortion_sep_onset')]:
            these = uids[self.chance(uids, p[key])]
            bits[these] = bits[these] | ABORTION_COMPLICATIONS[comp]
            mni.store(these, onset, self.day)
            self.counter[f'{cause}_{comp}'] += len(these)
        other = uids[(bits[uids] & 7) == 0]
        bits[other] = bits[other] | ABORTION_COMPLICATIONS['other']
        self.counter[f'{cause}_other_comp'] += len(other)
        mni.store(uids, 'abortion_onset', self.day)
        self.care_seeking_pregnancy_loss_complications(uids, cause='abortion')
        self.schedule(self.day + p['death_delay_days_after_abortion'], self.loss_death_events[cause], uids)

    @functools.cached_property
    def loss_death_events(self):
        """ TLO's EarlyPregnancyLossDeathEvent for each cause (one function each, so a day's batch of one cause runs together) """
        return {c: functools.partial(self.early_pregnancy_loss_death_event, cause=c) for c in ['spontaneous_abortion', 'induced_abortion', 'ectopic_pregnancy']}

    def apply_risk_of_anaemia(self, uids):
        p = self.cp
        uids = uids[self.ps_anaemia_in_pregnancy[uids] == self.ps_anaemia_in_pregnancy.code('none')]
        new = uids[self.apply_linear_model('maternal_anaemia', uids)]
        sev = pick(self.u(new), p['prob_mild_mod_sev_anaemia']) + 1
        self.ps_anaemia_in_pregnancy[new] = sev
        for i, s in enumerate(['mild', 'moderate', 'severe']):
            self.mni.store(new[sev == i + 1], f'{s}_anaemia_onset', self.day)

    def apply_risk_of_gestational_diabetes(self, uids):
        uids = uids[self.ps_gest_diab[uids] == self.ps_gest_diab.code('none')]
        new = uids[self.apply_linear_model('gest_diab', uids)]
        self.ps_gest_diab[new] = 'uncontrolled'
        self.ps_prev_gest_diab[new] = True
        self.counter['gest_diab'] += len(new)

    def apply_risk_of_hypertensive_disorders(self, weeks):
        """ Mild pre-eclampsia, or else gestational hypertension, for those without either """
        none = lambda: (lambda u: u[self.ps_htn_disorders[u] == self.ps_htn_disorders.code('none')])(self.pregnant_at(weeks))
        uids = none()
        pe = uids[self.apply_linear_model('pre_eclampsia', uids)]
        self.ps_prev_pre_eclamp[pe] = True
        self.ps_htn_disorders[pe] = 'mild_pre_eclamp'
        self.counter['mild_pre_eclamp'] += len(pe)
        uids = none()
        gh = uids[self.apply_linear_model('gest_htn', uids)]
        self.ps_htn_disorders[gh] = 'gest_htn'
        self.counter['mild_gest_htn'] += len(gh)

    def htn_transition(self, uids, prop, matrices, risk_mild_to_severe):
        """
        Move women between hypertensive disorders by TLO's matrices (columns from, rows to: gest_htn, severe_gest_htn,
        mild_pre_eclamp, severe_pre_eclamp, eclampsia), with the risk from gest_htn to severe_gest_htn given; returns the old and new codes
        """
        arr = self.props[prop]
        old = arr[uids].copy()
        cols = {s: matrices[i] for i, s in enumerate(HTN_STATES)}
        mgh = cols['gest_htn']
        cols['gest_htn'] = [1.0 - (risk_mild_to_severe + mgh[2]), risk_mild_to_severe, mgh[2], 0.0, 0.0]
        u = self.u(uids)
        new = old.copy()
        for s in HTN_STATES:
            rows = old == arr.code(s)
            new[rows] = np.array([arr.code(t) for t in HTN_STATES])[pick(u[rows], cols[s])]
        arr[uids] = new
        return old, new

    def apply_risk_of_progression_of_hypertension(self, weeks):
        p, mni = self.cp, self.mni
        alive = self.sim.people.alive.uids
        uids = alive[self.alive(alive) & self.props['is_pregnant'][alive] & np.isin(self.ps_gestational_age_in_weeks[alive], weeks)]
        htn = self.ps_htn_disorders[uids]
        uids = uids[np.isin(htn, self.ps_htn_disorders.code(['gest_htn', 'severe_gest_htn', 'mild_pre_eclamp', 'severe_pre_eclamp'])) & ~self.props['la_currently_in_labour'][uids]]
        mats = [p[f'probs_for_{k}_matrix'] for k in ['mgh', 'sgh', 'mpe', 'spe', 'ec']]
        treated = self.props['ac_gest_htn_on_treatment'][uids]
        risk = p['probs_for_mgh_matrix'][1]
        for group, r in [(uids[~treated], risk), (uids[treated], risk * p['treatment_effect_anti_htns_progression'])]:
            old, new = self.htn_transition(group, 'ps_htn_disorders', mats, r)
            for disease in ['mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia', 'severe_gest_htn']:
                c = self.ps_htn_disorders.code(disease)
                onset = group[(old != c) & (new == c)]
                if disease in ('severe_pre_eclamp', 'eclampsia'):
                    self.ps_emergency_event[onset] = True
                if disease == 'eclampsia':
                    mni.store(onset, 'eclampsia_onset', self.day)
                self.counter[disease] += len(onset)
                if disease == 'severe_pre_eclamp':
                    mni.new_onset_spe[onset] = True

    def apply_risk_of_death_from_hypertension(self, uids):
        uids = uids[self.ps_htn_disorders[uids] == self.ps_htn_disorders.code('severe_gest_htn')]
        dead = uids[self.chance(uids, self.cp['prob_monthly_death_severe_htn'])]
        self.counter['severe_gestational_hypertension_m_death'] += len(dead)
        self.counter['direct_mat_death'] += len(dead)
        self.sim.demography.do_death(dead, 'severe_gestational_hypertension')
        self.mni.has[dead] = False

    def apply_risk_of_placental_abruption(self, weeks):
        uids = self.pregnant_at(weeks, labour=True)
        uids = uids[~self.ps_placental_abruption[uids]]
        new = uids[self.apply_linear_model('placental_abruption', uids)]
        self.ps_placental_abruption[new] = True
        self.counter['placental_abruption'] += len(new)

    def apply_risk_of_antepartum_haemorrhage(self, weeks):
        uids = self.pregnant_at(weeks, labour=True)
        uids = uids[self.ps_antepartum_haemorrhage[uids] == self.ps_antepartum_haemorrhage.code('none')]
        new = uids[self.apply_linear_model('antepartum_haem', uids)]
        severe = pick(self.u(new), self.cp['prob_mod_sev_aph']) == 1
        self.ps_antepartum_haemorrhage[new] = np.where(severe, 2, 1)
        self.ps_emergency_event[new] = True
        self.mni.store(new[severe], 'severe_aph_onset', self.day)
        self.counter['severe_antepartum_haemorrhage'] += int(severe.sum())
        self.mni.store(new[~severe], 'mild_mod_aph_onset', self.day)
        self.counter['mild_mod_antepartum_haemorrhage'] += int((~severe).sum())

    def apply_risk_of_premature_rupture_of_membranes_and_chorioamnionitis(self, uids):
        p = self.cp
        prom = uids[self.chance(uids, p['prob_prom_per_month'])]
        self.ps_premature_rupture_of_membranes[prom] = True
        self.ps_emergency_event[prom] = True
        self.counter['PROM'] += len(prom)
        inf = prom[self.chance(prom, p['prob_chorioamnionitis'])]
        self.ps_chorioamnionitis[inf] = True
        self.mni.store(inf, 'chorio_onset', self.day)
        self.mni.chorio_in_preg[inf] = True
        self.counter['clinical_chorioamnionitis'] += len(inf)

    def apply_risk_of_preterm_labour(self, uids):
        """ Early labour, on a day spread over the weeks until the next month of gestation """
        p = self.cp
        new = uids[self.apply_linear_model('early_onset_labour', uids)]
        ga = self.ps_gestational_age_in_weeks[new]
        lo = np.where(ga == 22, (p['preterm_labour_min_weeks'] - ga) * 7, 0)
        top = {22: p['preterm_labour_gestation_22_max'], 27: p['preterm_labour_gestation_27_max'], 31: p['preterm_labour_gestation_31_max'], 35: p['preterm_labour_gestation_35_max']}
        hi = (np.array([top[int(g)] for g in ga]) - ga) * 7
        due = self.day + randint(self.u(new), lo, hi)
        self.sim.labour.reset_due_date(new, due)
        self.schedule(due, self.sim.labour.labour_onset_event, new)

    def still_birth(self, uids):
        """ TLO's `update_variables_post_still_birth_for_data_frame()` (and `_for_individual()`) """
        self.ps_prev_stillbirth[uids] = True
        self.sim.contraception.end_pregnancy(uids)
        self.mni.delete_mni[uids] = True
        self.counter['antenatal_stillbirth'] += len(uids)
        self.end_of_pregnancy(uids)

    def induction_care_seeking_and_still_birth_risk(self, uids):
        p = self.cp
        seek = self.chance(uids, p['prob_seek_care_induction'])
        self.sim.healthsystem.schedule(self.sim.careofwomenduringpregnancy.induction_hsi, uids[seek], topen=self.day,
                                       tclose=self.day + p['hsi_event_window_days'], priority=0)
        rest = uids[~seek]
        weekly = self.ps_linear_models['antenatal_stillbirth'](self, rest) / ((DAYS_IN_YEAR / 12) / 7)
        self.still_birth(rest[self.chance(rest, weekly)])

    def schedule_first_anc_contact_for_new_pregnancy(self, uids):
        """ At eight weeks: whether (and when) each woman will attend her first ANC visit, and whether she will attend four or more """
        p = self.cp
        if p['ps_analysis_in_progress'] and p['sens_analysis_min']: # No ANC
            return
        if p['ps_analysis_in_progress'] and p['sens_analysis_max']: # ANC for everyone
            self.ps_anc4[uids] = True
            self.schedule_anc_one(uids, np.full(len(uids), 2))
            return
        early4 = self.apply_linear_model('early_initiation_anc4', uids)
        late4 = np.zeros(len(uids), dtype=bool)
        late4[~early4] = self.chance(uids[~early4], p['prob_late_initiation_anc4'])
        self.ps_anc4[uids[early4 | late4]] = True
        below = ~self.ps_anc4[uids]
        early_below = np.zeros(len(uids), dtype=bool)
        early_below[below] = self.chance(uids[below], p['prob_early_initiation_anc_below4'])
        early = uids[early4 | early_below]
        self.schedule_anc_one(early, np.array([2, 3, 4])[pick(self.u(early), p['prob_anc1_months_2_to_4'])])
        late = uids[late4 | (below & ~early_below)]
        month = np.array([5, 6, 7, 8, 9, 10])[pick(self.u(late), p['prob_anc1_months_5_to_9'])]
        self.schedule_anc_one(late[month != 10], month[month != 10]) # Month 10: never

    # --- Events for individuals

    def ectopic_pregnancy_event(self, uids):
        """ TLO's `EctopicPregnancyEvent`: the end of the pregnancy, and care seeking, or rupture weeks later """
        p = self.cp
        ok = self.alive(uids) & self.props['is_pregnant'][uids] & (self.ps_ectopic_pregnancy[uids] == self.ps_ectopic_pregnancy.code('not_ruptured')) \
            & (self.ps_gestational_age_in_weeks[uids] < p['gestation_week_ectopic_limit'])
        uids = uids[ok]
        self.sim.contraception.end_pregnancy(uids)
        self.mni.store(uids, 'ectopic_onset', self.day)
        self.sim.labour.reset_due_date(uids, np.nan)
        self.pregnancy_supervisor_property_reset(uids)
        seek = self.care_seeking_pregnancy_loss_complications(uids, cause='ectopic_pre_rupture')
        rest = uids[~seek]
        self.schedule(self.day + randint(self.u(rest), p['ectopic_rupture_min_weeks'] * 7, p['ectopic_rupture_max_weeks'] * 7), self.ectopic_pregnancy_rupture_event, rest)

    def ectopic_pregnancy_rupture_event(self, uids):
        uids = uids[self.alive(uids) & (self.ps_ectopic_pregnancy[uids] == self.ps_ectopic_pregnancy.code('not_ruptured'))]
        self.counter['ectopic_ruptured'] += len(uids)
        self.ps_ectopic_pregnancy[uids] = 'ruptured'
        self.mni.store(uids, 'ectopic_rupture_onset', self.day)
        self.care_seeking_pregnancy_loss_complications(uids, cause='ectopic_ruptured')
        self.schedule(self.day + self.cp['death_delay_days_after_ectopic_rupture'], self.loss_death_events['ectopic_pregnancy'], uids)

    def early_pregnancy_loss_death_event(self, uids, cause):
        """ TLO's `EarlyPregnancyLossDeathEvent`: death after an abortion or a ruptured ectopic pregnancy, less likely with treatment """
        mni = self.mni
        uids = uids[self.alive(uids)]
        dies = self.chance(uids, self.ps_linear_models[f'{cause}_death'](self, uids))
        dead = uids[dies]
        log_mni_for_maternal_death(self, dead[mni.has[dead]])
        mni.delete_mni[dead[mni.has[dead]]] = True
        self.counter[f'{cause}_m_death'] += len(dead)
        self.counter['direct_mat_death'] += len(dead)
        self.sim.demography.do_death(dead, cause)
        s = uids[~dies]
        if cause == 'ectopic_pregnancy':
            self.ps_ectopic_pregnancy[s] = 'none'
        else:
            self.ps_abortion_complications[s] = 0
            self.props['ac_received_post_abortion_care'][s] = False
        mni.delete_mni[s[mni.has[s]]] = True

    def gestational_diabetes_glycaemic_control_event(self, uids):
        """ TLO's `GestationalDiabetesGlycaemicControlEvent`: whether a woman's treatment controls her blood sugar """
        p = self.cp
        tx = self.props['ac_gest_diab_on_treatment']
        ok = self.alive(uids) & self.props['is_pregnant'][uids] & (self.ps_gestational_age_in_weeks[uids] >= p['gestation_week_min_for_glycemic_diabetes']) \
            & ~((self.ps_gest_diab[uids] == self.ps_gest_diab.code('none')) & (tx[uids] == tx.code('none')))
        uids = uids[ok]
        prob = np.array([p.get(f'prob_glycaemic_control_{t}', np.nan) for t in tx.categories])[tx[uids]]
        self.ps_gest_diab[uids[self.u(uids) > prob]] = 'uncontrolled'

    def syphilis_in_pregnancy_event(self, uids):
        mni = self.mni
        uids = uids[self.alive(uids) & self.props['is_pregnant'][uids] & mni.has[uids]]
        uids = uids[mni.pred_syph_infect[uids] == self.day]
        self.ps_syphilis[uids] = True
        self.counter['syphilis'] += len(uids)

    # --- Parameters for 2015 on, and the yearly logs

    def parameter_update_event(self):
        """ TLO's `ParameterUpdateEvent`: the parameters of 2015 on for every maternal module, and the models scaled again """
        for name in ['pregnancysupervisor', 'careofwomenduringpregnancy', 'labour', 'newbornoutcomes', 'postnatalsupervisor']:
            self.sim.custom[name].update_current_parameter_dictionary(list_position=1)
        self.scale_models()
        self.sim.labour.scale_models()

    def analysis_event(self):
        """ TLO's `PregnancyAnalysisEvent`: changes to the coverage or quality of antenatal care, if an analysis is set """
        p = self.cp
        if not any(p[k] for k in ['alternative_anc_coverage', 'alternative_anc_quality', 'alternative_ip_anc_quality', 'sens_analysis_max', 'sens_analysis_min',
                                  'interventions_analysis']):
            return
        p['ps_analysis_in_progress'] = True
        if p['alternative_anc_coverage']:
            alive = self.sim.people.alive.uids
            age = self.sim.demography.age_years[alive]
            women = alive[self.sim.people.female[alive] & (age > p['min_age_reproductive']) & (age < p['max_age_reproductive'])]
            p['odds_early_init_anc4'] = 1
            p['odds_early_init_anc4'] = scaled_odds(self, self.ps_linear_models['early_initiation_anc4'], women, p['anc_availability_odds'], year=self.date.year)
            p['prob_anc1_months_2_to_4'] = [1.0, 0, 0]
            p['prob_late_initiation_anc4'] = 0
        malaria = self.other('malaria')
        if (p['alternative_anc_quality'] or p['sens_analysis_max']) and malaria is not None:
            self.sim.healthsystem.override_availability_of_consumables({malaria.items['malaria_iptp']: p['anc_availability_probability']})
        if p['sens_analysis_max']:
            anc = self.sim.careofwomenduringpregnancy.cp
            for k in ['prob_seek_anc5', 'prob_seek_anc6', 'prob_seek_anc7', 'prob_seek_anc8', 'prob_adherent_ifa']:
                anc[k] = 1.0
            p['prob_seek_care_pregnancy_complication'] = 1.0
        if p['sens_analysis_min']:
            p['prob_seek_care_pregnancy_complication'] = 0.0

    def logging_event(self):
        """ TLO's yearly `PregnancyLoggingEvent`: rates of complications, deaths and stillbirths, and the coverage of services, last year """
        c = self.mnh_outcome_counter
        d = self.sim.demography
        n = self.sim.people.uid.len_used
        start = self.sim.t.start.to_pandas()
        year = self.date.year - 1
        first, last = (pd.Timestamp(year, 1, 1) - start).days, (pd.Timestamp(year + 1, 1, 1) - start).days
        in_year = lambda days: (days >= first) & (days < last)
        dob, dod = d.date_of_birth.raw[:n], d.date_of_death.raw[:n]
        live_births = int((in_year(dob) & (d.mother_id.raw[:n] >= 0)).sum())
        pregnancies = int(in_year(self.props['date_of_last_pregnancy'].raw[:n]).sum())
        comp_pregnancies = c['ectopic_unruptured'] + c['spontaneous_abortion'] + c['induced_abortion'] + c['antenatal_stillbirth'] + c['intrapartum_stillbirth'] + live_births
        deliveries = live_births - c['twin_birth']
        total_births = live_births + c['antenatal_stillbirth'] + c['intrapartum_stillbirth']
        total_preterm_birth = c['early_preterm_labour'] + c['late_preterm_labour']
        if 0 in [live_births, pregnancies, comp_pregnancies, deliveries, total_births, total_preterm_birth]:
            return
        logger.info(key='yearly_mnh_counter_dict', data=c)
        rate = lambda count, denom, mult: count / denom * mult
        total = lambda *keys: sum(c[k] for k in keys)
        logger.info(key='mat_comp_incidence', data={
            'an_anaemia': rate(total('an_anaemia_mild', 'an_anaemia_moderate', 'an_anaemia_severe'), live_births, 100),
            'ectopic_unruptured': rate(c['ectopic_unruptured'], pregnancies, 1000),
            'induced_abortion': rate(c['induced_abortion'], comp_pregnancies, 1000),
            'spontaneous_abortion': rate(c['spontaneous_abortion'], comp_pregnancies, 1000),
            'placenta_praevia': rate(c['placenta_praevia'], pregnancies, 1000),
            'gest_diab': rate(c['gest_diab'], comp_pregnancies, 1000),
            'PROM': rate(c['PROM'], comp_pregnancies, 1000),
            'preterm_birth': rate(total_preterm_birth, live_births, 100),
            'antepartum_haem': rate(total('mild_mod_antepartum_haemorrhage', 'severe_antepartum_haemorrhage'), live_births, 1000),
            'obstructed_labour': rate(c['obstructed_labour'], live_births, 1000),
            'uterine_rupture': rate(c['uterine_rupture'], live_births, 1000),
            'sepsis': rate(total('clinical_chorioamnionitis', 'sepsis_intrapartum', 'sepsis_postnatal'), live_births, 1000),
            'mild_pre_eclamp': rate(c['mild_pre_eclamp'], live_births, 1000),
            'mild_gest_htn': rate(c['mild_gest_htn'], live_births, 1000),
            'severe_pre_eclamp': rate(c['severe_pre_eclamp'], live_births, 1000),
            'severe_gest_htn': rate(c['severe_gest_htn'], live_births, 1000),
            'eclampsia': rate(c['eclampsia'], live_births, 1000),
            'postpartum_haem': rate(total('primary_postpartum_haemorrhage', 'secondary_postpartum_haemorrhage'), live_births, 1000),
            'fistula': rate(total('vesicovaginal_fistula', 'rectovaginal_fistula'), live_births, 1000),
            'pn_anaemia': rate(total('pn_anaemia_mild', 'pn_anaemia_moderate', 'pn_anaemia_severe'), c['six_week_survivors'], 100)})
        enceph = total('mild_enceph', 'moderate_enceph', 'severe_enceph')
        logger.info(key='nb_comp_incidence', data={
            'twin_birth': rate(c['twin_birth'], deliveries, 100),
            'nb_sepsis': rate(total('early_onset_sepsis', 'late_onset_sepsis'), live_births, 1000),
            'nb_enceph': rate(enceph, live_births, 1000),
            'nb_resp_diff': rate(c['respiratory_distress_syndrome'] + c['not_breathing_at_birth'] + enceph, live_births, 100),
            'nb_cba': rate(total('congenital_heart_anomaly', 'limb_or_musculoskeletal_anomaly', 'urogenital_anomaly', 'digestive_anomaly', 'other_anomaly'), live_births, 1000),
            'nb_rds': rate(c['respiratory_distress_syndrome'], total_preterm_birth, 1000),
            'nb_lbw': rate(c['low_birth_weight'], live_births, 100),
            'nb_macrosomia': rate(c['macrosomia'], live_births, 100),
            'nb_sga': rate(c['small_for_gestational_age'], live_births, 100)})
        # TLO's age_days is frozen at death, at its last daily update
        neonatal_deaths = int((in_year(dod) & (np.maximum(dod - dob - 1, 0) <= 28)).sum())
        stillbirths = c['antenatal_stillbirth'] + c['intrapartum_stillbirth']
        data = {'antenatal_sbr': rate(c['antenatal_stillbirth'], total_births, 1000), 'intrapartum_sbr': rate(c['intrapartum_stillbirth'], total_births, 1000),
                'total_stillbirths': stillbirths, 'sbr': rate(stillbirths, total_births, 1000), 'neonatal_deaths': neonatal_deaths,
                'nmr': rate(neonatal_deaths, live_births, 1000), 'direct_maternal_deaths': c['direct_mat_death'],
                'direct_mmr': rate(c['direct_mat_death'], live_births, 100_000)}
        data.update({k: rate(c[k], total_births, 100_000) for k in c if 'm_death' in k})
        data.update({k: rate(c[k], total_births, 1000) for k in c if 'n_death' in k})
        logger.info(key='deaths_and_stillbirths', data=data)
        anc1 = sum(c[f'anc{i}'] for i in range(1, 9)) + c['anc8+']
        m_pnc1 = sum(c[f'm_pnc{i}'] for i in range(1, 3)) + c['m_pnc3+']
        logger.info(key='service_coverage', data={
            'anc1+': rate(anc1, total_births, 100), 'anc4+': rate(sum(c[f'anc{i}'] for i in range(4, 9)) + c['anc8+'], total_births, 100),
            'anc8+': rate(c['anc8'] + c['anc8+'], total_births, 100),
            'fd_rate': rate(anc1, total_births, 100), # TLO bug (kept to match TLO): the facility delivery rate is ANC1+; fix: hc + hp deliveries
            'hb_rate': rate(c['home_birth_delivery'], total_births, 100), 'hc_rate': rate(c['health_centre_delivery'], total_births, 100),
            'hp_rate': rate(c['hospital_delivery'], total_births, 100), 'm_pnc1+': rate(m_pnc1, total_births, 100),
            'n_pnc1+': rate(m_pnc1, total_births, 100)}) # TLO bug (kept to match TLO): newborn PNC1+ counts maternal visits; fix: the n_pnc counts
        self.mnh_outcome_counter = generate_mnh_outcome_counter()['counter']
