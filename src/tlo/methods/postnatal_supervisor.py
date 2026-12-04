"""
PostnatalSupervisor: mothers for six weeks after birth and newborns for four (as TLO's
`tlo.methods.postnatal_supervisor`): obstetric fistula, late postpartum sepsis, secondary haemorrhage, anaemia and
hypertensive disorders for mothers, and neonatal sepsis for newborns, with care seeking (postnatal checks in Labour
and NewbornOutcomes), death, and the end of the postnatal period.
"""
import numpy as np
import starsim as ss
from tlo import logging

from tlo.methods import postnatal_supervisor_lm as lm
from tlo.core import read_pars, resources
from tlo.methods.newborn_outcomes import NEONATAL
from tlo.methods.pregnancy_helper_functions import MaternalHSI, MaternalModule, check_for_risk_of_death_from_cause_maternal, equipment, pick, randint
from tlo.methods.pregnancy_supervisor import HTN_STATES, MATERNAL

__all__ = ['PostnatalSupervisor']

logger = logging.getLogger('tlo.methods.postnatal_supervisor')
logger.setLevel(logging.INFO)

ANAEMIA = ['none', 'mild', 'moderate', 'severe']


class PostnatalSupervisor(MaternalModule):
    """ The postnatal period: complications week by week, and its end """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem'}
    ADDITIONAL_DEPENDENCIES = {'Labour', 'Lifestyle', 'NewbornOutcomes', 'PregnancySupervisor'}
    CAUSES_OF_DEATH = {**{c: MATERNAL for c in ['secondary_postpartum_haemorrhage', 'postpartum_sepsis', 'severe_pre_eclampsia', 'eclampsia', 'severe_gestational_hypertension']},
                       'early_onset_sepsis': NEONATAL, 'late_onset_sepsis': NEONATAL}
    CAUSES_OF_DISABILITY = {'maternal': MATERNAL}

    def __init__(self, name='postnatalsupervisor', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_PostnatalSupervisor' / 'parameter_values.csv'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.FloatArr('pn_postnatal_period_in_weeks', default=0.0),
            ss.CatArr('pn_htn_disorders', ['none', 'resolved', 'gest_htn', 'severe_gest_htn', 'mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia'], default='none'),
            ss.BoolArr('pn_postpartum_haem_secondary'),
            ss.BoolArr('pn_sepsis_late_postpartum'),
            ss.CatArr('pn_obstetric_fistula', ['none', 'vesicovaginal', 'rectovaginal'], default='none'),
            ss.BoolArr('pn_sepsis_early_neonatal'),
            ss.BoolArr('pn_sepsis_late_neonatal'),
            ss.CatArr('pn_anaemia_following_pregnancy', ANAEMIA, default='none'),
            ss.BoolArr('pn_emergency_event_mother'),
        )
        self.rng = ss.random(name='postnatal_supervisor')
        self.pn_linear_models = dict(obstetric_fistula=lm.predict_obstetric_fistula, secondary_postpartum_haem=lm.predict_secondary_postpartum_haem,
                                     sepsis_endometritis_late_postpartum=lm.predict_sepsis_endometritis_late_postpartum,
                                     sepsis_sst_late_postpartum=lm.predict_sepsis_sst_late_postpartum, gest_htn_pn=lm.predict_gest_htn_pn,
                                     pre_eclampsia_pn=lm.predict_pre_eclampsia_pn, anaemia_after_pregnancy=lm.predict_anaemia_after_pregnancy,
                                     early_onset_neonatal_sepsis_week_1=lm.predict_early_onset_neonatal_sepsis_week_1,
                                     late_onset_neonatal_sepsis=lm.predict_late_onset_neonatal_sepsis,
                                     care_seeking_for_fistula_repair=lm.predict_care_seeking_for_fistula_repair)
        self.fistula_hsi = HSI_PostnatalSupervisor_TreatmentForObstetricFistula(self)
        return

    def init_post(self):
        super().init_post()
        self.update_current_parameter_dictionary(list_position=0)
        self.regular(self.postnatal_supervisor_event, days=7 * int(self.pars.main_polling_event_frequency_weeks))
        return

    def report_daly_values(self):
        return np.zeros(len(self.sim.people.alive.uids)) # PregnancySupervisor reports the disability of all the maternal modules

    def further_on_birth_postnatal_supervisor(self, mothers):
        """ At a birth (or intrapartum stillbirth): obstetric fistula, and the complications of pregnancy that continue after it """
        p, P, mni = self.cp, self.props, self.mni
        mothers = mothers[self.alive(mothers)]
        new = mothers[self.chance(mothers, lm.predict_obstetric_fistula(self, mothers))]
        kind = pick(self.u(new), p['prevalence_type_of_fistula']) + 1
        self.pn_obstetric_fistula[new] = kind
        for k, name in [(1, 'vesicovaginal'), (2, 'rectovaginal')]:
            mni.store(new[kind == k], f'{name}_fistula_onset', self.day)
            self.counter[f'{name}_fistula'] += int((kind == k).sum())
        # TLO bug (kept to match TLO): 'if probability:' is always true, so every woman with a fistula seeks repair; fix: a draw against it
        day = self.day + randint(self.u(new), p['fistula_repair_min_days'], p['fistula_repair_max_days'])
        self.sim.healthsystem.schedule(self.fistula_hsi, new, topen=day, tclose=day + p['fistula_repair_appointment_window_days'], priority=0)
        ps_htn = P['ps_htn_disorders']
        htn = mothers[ps_htn[mothers] != 0]
        self.pn_htn_disorders[htn] = list(ps_htn.labels(htn))
        an = P['ps_anaemia_in_pregnancy']
        anaemic = mothers[an[mothers] != 0]
        self.pn_anaemia_following_pregnancy[anaemic] = an[anaemic]

    def mni_ext(self, uids):
        mni = self.mni
        return dict(mode_of_delivery=mni.mode_of_delivery[uids], endometritis=mni.endo_pp[uids])

    def apply(self, model, uids):
        return self.chance(uids, self.pn_linear_models[model](self, uids, **self.mni_ext(uids)))

    def htn_states(self, uids):
        return np.isin(self.pn_htn_disorders[uids], self.pn_htn_disorders.code(HTN_STATES))

    def log_progression(self, uids, old, new, emergency):
        for disease in ['mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia', 'severe_gest_htn']:
            c = self.pn_htn_disorders.code(disease)
            onset = uids[(old != c) & (new == c)]
            if emergency and disease in ('severe_pre_eclamp', 'eclampsia'):
                self.pn_emergency_event_mother[onset] = True
            if disease == 'eclampsia':
                self.mni.store(onset, 'eclampsia_onset', self.day)
            self.counter[disease] += len(onset)
            if disease == 'severe_pre_eclamp':
                self.mni.new_onset_spe[onset] = True

    def new_htn(self, uids):
        """ New pre-eclampsia, or else gestational hypertension, for those with neither """
        uids = uids[self.pn_htn_disorders[uids] == 0]
        pe = uids[self.apply('pre_eclampsia_pn', uids)]
        self.props['ps_prev_pre_eclamp'][pe] = True
        self.pn_htn_disorders[pe] = 'mild_pre_eclamp'
        self.counter['mild_pre_eclamp'] += len(pe)
        rest = uids[self.pn_htn_disorders[uids] == 0]
        gh = rest[self.apply('gest_htn_pn', rest)]
        self.pn_htn_disorders[gh] = 'gest_htn'
        self.counter['mild_gest_htn'] += len(gh)
        return pe

    # --- The weekly event

    def postpartum_women(self, weeks=None):
        alive = self.sim.people.alive.uids
        uids = alive[self.alive(alive) & self.props['la_is_postpartum'][alive]]
        return uids if weeks is None else uids[np.isin(self.pn_postnatal_period_in_weeks[uids], weeks)]

    def postnatal_supervisor_event(self):
        """ TLO's weekly PostnatalSupervisorEvent: complications for mothers in weeks 2-6 and newborns in weeks 2-4, then the end of the postnatal period """
        p, P, mni = self.cp, self.props, self.mni
        women = self.postpartum_women()
        self.pn_postnatal_period_in_weeks[women] = np.ceil((self.day - P['la_date_most_recent_delivery'][women]) / 7)
        self.set_postnatal_complications_mothers([2, 3, 4, 5, 6])
        self.set_postnatal_complications_neonates()

        pars = self.pars
        reset = self.postpartum_women([pars.postnatal_reset_week])
        htn = reset[self.htn_states(reset)]
        mni.store(htn[~np.isnan(mni.hypertension_onset[htn])], 'hypertension_resolution', self.day)
        an = self.pn_anaemia_following_pregnancy[reset]
        for code, level in enumerate(ANAEMIA):
            if code:
                mni.store(reset[an == code], f'{level}_anaemia_pp_resolution', self.day)
                self.counter[f'pn_anaemia_{level}'] += int((an == code).sum())
        mni.delete_mni[reset[mni.has[reset]]] = True
        self.counter['six_week_survivors'] += len(reset)
        checks = P['la_pn_checks_maternal'][reset]
        for n in checks:
            self.counter['m_pnc3+' if n >= 3 else f'm_pnc{n}'] += 1
        if logger.isEnabledFor(logging.INFO):
            for u, n, a in zip(reset, checks, self.pn_anaemia_following_pregnancy.labels(reset)):
                logger.info(key='total_mat_pnc_visits', data={'mother': u, 'visits': n, 'anaemia': a})
        self.pn_postnatal_period_in_weeks[reset] = 0
        P['la_is_postpartum'][reset] = False
        P['la_pn_checks_maternal'][reset] = 0
        self.pn_sepsis_late_postpartum[reset] = False
        self.pn_postpartum_haem_secondary[reset] = False
        self.pn_htn_disorders[reset] = 'none'
        self.pn_anaemia_following_pregnancy[reset] = 'none'

        alive = self.sim.people.alive.uids
        age = self.sim.demography.age_days[alive]
        end = pars.neonatal_period_end_days
        babies = alive[self.alive(alive) & (age > end) & (age <= end + 7) & (self.sim.demography.date_of_birth[alive] > 0)]
        checks = P['nb_pnc_check'][babies]
        for n in checks:
            self.counter['n_pnc3+' if n >= 3 else f'n_pnc{n}'] += 1
        self.sim.newbornoutcomes.set_disability_status(babies)
        if logger.isEnabledFor(logging.INFO):
            for u, n in zip(babies, checks):
                logger.info(key='total_neo_pnc_visits', data={'child': u, 'visits': n})
        self.pn_sepsis_early_neonatal[babies] = False
        self.pn_sepsis_late_neonatal[babies] = False

    def set_postnatal_complications_mothers(self, weeks):
        p, mni = self.cp, self.mni
        hs = self.sim.healthsystem
        not_in = lambda u: u[~hs.hs_is_inpatient[u]]
        base = not_in(self.postpartum_women(weeks))
        endo = base[self.apply('sepsis_endometritis_late_postpartum', base)]
        sst = base[self.apply('sepsis_sst_late_postpartum', base)]
        ut = base[self.chance(base, p['prob_late_sepsis_urinary_tract'])]
        for group in [endo, sst, ut]:
            self.pn_sepsis_late_postpartum[group] = True
            self.pn_emergency_event_mother[group] = True
        mni.endo_pp[endo] = True
        septic = base[self.pn_sepsis_late_postpartum[base]] # TLO counts everyone with sepsis now, new or not
        mni.store(septic, 'sepsis_onset', self.day)
        self.counter['sepsis_postnatal'] += len(septic)
        pph = base[self.apply('secondary_postpartum_haem', base)]
        self.pn_postpartum_haem_secondary[pph] = True
        self.pn_emergency_event_mother[pph] = True
        mni.store(pph, 'secondary_pph_onset', self.day)
        self.counter['secondary_postpartum_haemorrhage'] += len(pph)
        an = base[self.apply('anaemia_after_pregnancy', base)]
        sev = pick(self.u(an), p['prob_type_of_anaemia_pn']) + 1
        self.pn_anaemia_following_pregnancy[an] = sev
        for code, level in enumerate(ANAEMIA):
            mni.store(an[sev == code], f'{level}_anaemia_pp_onset', self.day)

        htn = base[self.htn_states(base)]
        res = htn[self.chance(htn, p['prob_htn_resolves'])]
        mni.store(res[~np.isnan(mni.hypertension_onset[res])], 'hypertension_resolution', self.day)
        self.pn_htn_disorders[res] = 'resolved'
        prog = not_in(self.postpartum_women(weeks))
        prog = prog[self.htn_states(prog)]
        treated = self.props['la_gest_htn_on_treatment'][prog]
        mats = [p[f'probs_for_{k}_matrix_pn'] for k in ['mgh', 'sgh', 'mpe', 'spe', 'ec']]
        risk = p['probs_for_mgh_matrix_pn'][1]
        for group, r in [(prog[~treated], risk), (prog[treated], risk * p['treatment_effect_anti_htns_progression_pn'])]:
            old, new = self.ps.htn_transition(group, 'pn_htn_disorders', mats, r)
            self.log_progression(group, old, new, emergency=True)
        self.new_htn(self.postpartum_women(weeks))

        sgh = self.postpartum_women(weeks)
        sgh = sgh[self.pn_htn_disorders[sgh] == self.pn_htn_disorders.code('severe_gest_htn')]
        dead = sgh[self.chance(sgh, p['weekly_prob_death_severe_gest_htn'])]
        self.counter['severe_gestational_hypertension_m_death'] += len(dead)
        self.counter['direct_mat_death'] += len(dead)
        self.sim.demography.do_death(dead, 'severe_gestational_hypertension')
        mni.has[dead] = False

        can = not_in(self.postpartum_women(weeks))
        can = can[self.pn_emergency_event_mother[can]]
        seek = self.chance(can, p['prob_care_seeking_postnatal_emergency'])
        self.pn_emergency_event_mother[can] = False
        self.sim.labour.schedule_pnc(can[seek], self.day, self.day + p['emergency_postnatal_care_appointment_window_days'])
        self.apply_risk_of_maternal_death_postnatal(can[~seek])

        last = self.postpartum_women([p['final_week_postnatal_period']])
        self.ps.pregnancy_supervisor_property_reset(last)
        self.sim.careofwomenduringpregnancy.care_of_women_in_pregnancy_property_reset(last)

    def set_postnatal_complications_neonates(self):
        """ Late-onset sepsis in weeks 2-4 of life, with care seeking or the risk of death """
        p = self.cp
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        age = d.age_days[alive]
        babies = alive[self.alive(alive) & (d.mother_id[alive] >= 0) & ~self.props['nb_death_after_birth'][alive] & (age > 7) & (age < 29)
                       & (d.date_of_birth[alive] > 0) & ~self.sim.healthsystem.hs_is_inpatient[alive]]
        sick = babies[self.chance(babies, lm.predict_late_onset_neonatal_sepsis(self, babies))]
        self.pn_sepsis_late_neonatal[sick] = True
        nci = self.sim.newbornoutcomes.nci
        nci.sepsis_postnatal[sick[nci.has[sick]]] = True
        self.counter['late_onset_sepsis'] += len(sick)
        seek = self.chance(sick, p['prob_care_seeking_postnatal_emergency_neonate'])
        self.sim.newbornoutcomes.schedule_pnc_check(sick[seek], self.day, self.day + p['postnatal_check_sepsis_appt_window_days'])
        self.apply_risk_of_neonatal_death_postnatal(sick[~seek])

    def apply_risk_of_maternal_death_postnatal(self, uids):
        mni = self.mni
        causes = check_for_risk_of_death_from_cause_maternal(self, uids, timing='postnatal')
        dead = causes != None # noqa: E711
        mni.didnt_seek_care[uids[dead]] = True
        self.ps.maternal_deaths(uids[dead], causes[dead])
        s = uids[~dead]
        self.pn_postpartum_haem_secondary[s] = False
        self.pn_sepsis_late_postpartum[s] = False
        htn = self.pn_htn_disorders
        htn[s[htn[s] == htn.code('eclampsia')]] = 'severe_pre_eclamp'
        mni.new_onset_spe[s[(htn[s] == htn.code('severe_pre_eclamp')) & mni.new_onset_spe[s]]] = False

    def apply_risk_of_neonatal_death_postnatal(self, uids):
        p = self.cp
        early, late = self.pn_sepsis_early_neonatal[uids], self.pn_sepsis_late_neonatal[uids]
        uids, early, late = uids[early | late], early[early | late], late[early | late]
        risk = np.where(early, p['cfr_early_onset_neonatal_sepsis'], p['cfr_late_neonatal_sepsis'])
        dies = self.chance(uids, risk)
        for cause, rows in [('late_onset_sepsis', dies & late), ('early_onset_sepsis', dies & ~late)]:
            self.counter[f'{cause}_n_death'] += int(rows.sum())
            self.sim.demography.do_death(uids[rows], cause)
        self.pn_sepsis_late_neonatal[uids[~dies]] = False
        self.pn_sepsis_early_neonatal[uids[~dies]] = False

    # --- The first week

    def postnatal_week_one_maternal_event(self, uids):
        """ TLO's PostnatalWeekOneMaternalEvent: complications in the first week after birth, then a postnatal check or the risk of death """
        p, P, mni = self.cp, self.props, self.mni
        uids = uids[self.alive(uids)]
        ok = P['la_is_postpartum'][uids] & (self.day - P['la_date_most_recent_delivery'][uids] < 7) & ~mni.passed_through_week_one[uids]
        uids = uids[ok]
        mni.passed_through_week_one[uids] = True
        self.sim.labour.women_in_labour.has[uids] = False
        ext = self.mni_ext(uids)
        endo = self.chance(uids, lm.predict_sepsis_endometritis_late_postpartum(self, uids, **ext))
        ut = self.chance(uids, p['prob_late_sepsis_urinary_tract'])
        sst = self.chance(uids, lm.predict_sepsis_sst_late_postpartum(self, uids, **ext))
        sep = uids[endo | ut | sst]
        self.pn_sepsis_late_postpartum[sep] = True
        mni.store(sep, 'sepsis_onset', self.day)
        self.counter['sepsis_postnatal'] += len(sep)
        mni.endo_pp[uids[endo]] = True
        pph = uids[self.apply('secondary_postpartum_haem', uids)]
        self.pn_postpartum_haem_secondary[pph] = True
        mni.store(pph, 'secondary_pph_onset', self.day)
        self.counter['secondary_postpartum_haemorrhage'] += len(pph)
        none = uids[self.pn_anaemia_following_pregnancy[uids] == 0]
        an = none[self.apply('anaemia_after_pregnancy', none)]
        sev = pick(self.u(an), p['prob_type_of_anaemia_pn']) + 1
        self.pn_anaemia_following_pregnancy[an] = sev
        for code, level in enumerate(ANAEMIA):
            mni.store(an[sev == code], f'{level}_anaemia_pp_onset', self.day)

        htn = uids[self.htn_states(uids)]
        res = self.chance(htn, p['prob_htn_resolves'])
        # TLO bug (kept to match TLO): hypertension resolves only for those who knew they had it; fix: for all who draw it
        r = htn[res & ~np.isnan(mni.hypertension_onset[htn])]
        mni.store(r, 'hypertension_resolution', self.day)
        self.pn_htn_disorders[r] = 'resolved'
        prog = htn[~res]
        treated = P['la_gest_htn_on_treatment'][prog]
        mats = [p[f'probs_for_{k}_matrix_pn'] for k in ['mgh', 'sgh', 'mpe', 'spe', 'ec']]
        risk = p['probs_for_mgh_matrix_pn'][1]
        for group, rr in [(prog[~treated], risk), (prog[treated], risk * p['treatment_effect_anti_htns_progression_pn'])]:
            old, new = self.ps.htn_transition(group, 'pn_htn_disorders', mats, rr)
            self.log_progression(group, old, new, emergency=False)
        self.new_htn(uids)

        htn = self.pn_htn_disorders
        comp = self.pn_sepsis_late_postpartum[uids] | self.pn_postpartum_haem_secondary[uids] \
            | ((htn[uids] == htn.code('severe_pre_eclamp')) & mni.new_onset_spe[uids]) | (htn[uids] == htn.code('eclampsia'))
        late = mni.will_receive_pnc[uids] == 'late'
        seek = comp & (late | self.chance(uids, p['prob_care_seeking_postnatal_emergency']))
        window = p['pnc_one_maternal_appt_window_days']
        lab = self.sim.labour
        lab.schedule_pnc(uids[seek], self.day, self.day + window)
        self.apply_risk_of_maternal_death_postnatal(uids[comp & ~seek])
        later = uids[~comp & late]
        day = self.day + randint(self.u(later), 0, p['pnc_one_maternal_appt_max_days_without_complications'])
        lab.schedule_pnc(later, day, day + window)

    def postnatal_week_one_neonatal_event(self, uids):
        """ TLO's PostnatalWeekOneNeonatalEvent: early-onset sepsis in the first week, then a postnatal check or the risk of death """
        p, P, mni = self.cp, self.props, self.mni
        nb = self.sim.newbornoutcomes
        nci = nb.nci
        uids = uids[self.alive(uids)]
        uids = uids[(self.sim.demography.age_days[uids] < 7) & nci.has[uids] & ~nci.passed_through_week_one[uids]]
        nci.passed_through_week_one[uids] = True
        mothers = nb.mother(uids)
        risk = lm.predict_early_onset_neonatal_sepsis_week_1(self, uids, received_abx_for_prom=nci.abx_for_prom_given[uids],
                                                             maternal_chorioamnionitis=mni.has[mothers] & mni.chorio_in_preg[mothers],
                                                             maternal_prom=P['ps_premature_rupture_of_membranes'][mothers])
        sick = uids[self.chance(uids, risk)]
        self.pn_sepsis_early_neonatal[sick] = True
        nci.sepsis_postnatal[sick] = True
        self.counter['early_onset_sepsis'] += len(sick)
        late = nci.will_receive_pnc[uids] == 'late'
        septic = self.pn_sepsis_early_neonatal[uids]
        seek = septic & (late | self.chance(uids, p['prob_care_seeking_postnatal_emergency_neonate']))
        nb.schedule_pnc_check(uids[seek], self.day, self.day + p['pnc_one_neonatal_sepsis_appt_window_days'])
        self.apply_risk_of_neonatal_death_postnatal(uids[septic & ~seek])
        later = uids[~septic & late]
        nb.schedule_pnc_check(later, self.day + randint(self.u(later), 0, 7 - self.sim.demography.age_days[later]))


class HSI_PostnatalSupervisor_TreatmentForObstetricFistula(MaternalHSI):
    TREATMENT_ID = 'PostnatalCare_TreatmentForObstetricFistula'
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'MajorSurg': 1}]
    ITEMS = {'Scalpel blade size 22 (individually wrapped)_100_CMST': 1, 'Halothane (fluothane)_250ml_CMST': 100, 'Ceftriaxone 1g, PFR_each_CMST': 2,
             'Metronidazole 200mg_1000_CMST': 6000, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Paracetamol, tablet, 500 mg': 8000,
             'Declofenac injection_each_CMST': 1, 'Foley catheter': 1, 'Bag, urine, collecting, 2000 ml': 1, "ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 2000,
             'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1, 'Chlorhexidine 1.5% solution_5_CMST': 50}

    def beddays(self, uids, info):
        return self.hs.beds.footprint_array({'general_bed': self.module.pars.obstetric_fistula_repair_beddays})

    def run(self, uids, info):
        m = self.module
        uids = uids[m.alive(uids)]
        code = self.hs.get_item_code_from_item_name
        self.get_consumables(uids, {code(k): v for k, v in self.ITEMS.items()})
        self.add_equipment(uids, equipment(self.hs, 'VVF and RVF set', pkgs=['Major Surgery']))
        f = m.pn_obstetric_fistula
        for code_, name in [(1, 'vesicovaginal'), (2, 'rectovaginal')]:
            m.mni.store(uids[f[uids] == code_], f'{name}_fistula_resolution', m.day)
        f[uids] = 'none'
