"""
What TLO's cancer modules share (bladder, breast, oesophageal, other adult and prostate cancer, and parts of cervical
cancer): a status that moves through stages, symptoms that bring people to a first appointment, an investigation
there with a diagnostic test, then curative treatment with post-treatment checks, or palliative care in the last
stage, each with bed-days; deaths in the last stage; disability by stage; and a summary log.

Each module keeps its own TLO names (properties, parameters, HSI classes and treatment IDs) and says what differs:
its risks of onset and symptoms, its schedules, and its logs. TLO's `tlo.methods.cancer_consumables` is
`cancer_item_codes()` here.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Module, read_pars, resources
from tlo.methods.healthsystem import HSI

__all__ = ['Cancer', 'cancer_item_codes', 'Investigation', 'StartTreatment', 'PostTreatmentCheck', 'PalliativeCare']

OPTIONAL = {'Specimen container': 1, 'Lidocaine HCl (in dextrose 7.5%), ampoule 2 ml': 1, 'Gauze, absorbent 90cm x 40m_each_CMST': 30,
            'Disposables gloves, powder free, 100 pieces per box': 1, 'Syringe, needle + swab': 1}
GLOVES_GAUZE = {'Disposables gloves, powder free, 100 pieces per box': 1, 'Gauze, swabs 8-ply 10cm x 10cm_100_CMST': 1}
CONSUMABLES = dict( # TLO's get_consumable_item_codes_cancers(), by item name
    screening_biopsy_endoscopy_cystoscopy_optional=OPTIONAL,
    screening_biopsy_core={'Biopsy needle': 1},
    treatment_surgery_core={'Halothane (fluothane)_250ml_CMST': 100},
    treatment_surgery_optional={'Scalpel blade size 22 (individually wrapped)_100_CMST': 1, 'Sodium chloride, injectable solution, 0,9 %, 500 ml': 2000,
                                'Paracetamol, tablet, 500 mg': 8000, 'Pethidine, 50 mg/ml, 2 ml ampoule': 6, 'Suture pack': 1,
                                'Gauze, absorbent 90cm x 40m_each_CMST': 30, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1},
    palliation={'morphine sulphate 10 mg/ml, 1 ml, injection (nt)_10_IDA': 1, 'Diazepam, injection, 5 mg/ml, in 2 ml ampoule': 3, 'Syringe, needle + swab': 4},
    treatment_chemotherapy={'Cyclophosphamide, 1 g': 16800},
    iv_drug_cons={'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
                  'Disposables gloves, powder free, 100 pieces per box': 1, 'Gauze, swabs 8-ply 10cm x 10cm_100_CMST': 84},
)
SPECIFIC = dict(
    prostatecancer=dict(screening_psa_test_core={'Prostate specific antigen test': 1},
                        screening_psa_test_optional={'Blood collecting tube, 5 ml': 1, **GLOVES_GAUZE}),
    bladdercancer=dict(screening_cystoscopy_core={'Cystoscope': 1}),
    cervicalcancer=dict(cervical_cancer_screening_via={'Acetic acid, 5% dilute, 5 ml': 5}, cervical_cancer_screening_via_optional=GLOVES_GAUZE,
                        cervical_cancer_screening_xpert={'Xpert': 1}, cervical_cancer_screening_xpert_optional={'Specimen container': 1, **GLOVES_GAUZE},
                        cervical_cancer_thermoablation_optional=GLOVES_GAUZE,
                        cervical_cancer_cryotherapy={'Cryotherapy unit with cryotips, use for one patient': 1, 'Compressed gas, 25 kg cylinder': 1},
                        cervical_cancer_cryotherapy_optional=GLOVES_GAUZE,
                        cervical_cancer_treatment_chemotherapy_cisplatin={'Cisplatin 50mg Injection': 50},
                        cervical_cancer_treatment_chemotherapy_fluorouracil={'5-Fluorouracil 500mg injection': 500}),
    oesophagealcancer=dict(screening_endoscopy_core={'Endoscope': 1}),
)


def cancer_item_codes(module):
    """ The item codes (and quantities) of the consumables a cancer module uses (TLO's `get_consumable_item_codes_cancers()`) """
    code = module.sim.healthsystem.get_item_code_from_item_name
    return {key: {code(name): n for name, n in items.items()} for key, items in {**CONSUMABLES, **SPECIFIC.get(module.name, {})}.items()}


class Cancer(Module):
    """
    A cancer: a status (`<PREFIX>_status`) that starts as 'none' and moves one stage at a time to the last, which can
    kill, with diagnosis, treatment and palliative care as dates

    A module sets the class attributes below, and defines `onset_prob(alive)` (the chance of the first stage, for
    those without cancer), `init_prob(alive)` (of having cancer at the start) and `symptom_probs(alive)`.
    """
    PREFIX = '' # Of the property names, e.g. 'oc'
    STAGES = [] # The categories of the status, starting with 'none'
    RESOURCE = '' # The folder of the parameter file
    STATUS = 'status' # The name of the status property, after the prefix
    TREATMENT_STAGE = 'stage_at_which_treatment_given' # The name of the property, after the prefix
    HAS_DATE_DEATH = True # Whether the module has a `<PREFIX>_date_death` property
    SYMPTOM_NAMES = [] # The symptoms it causes, as in TLO's register_symptom() calls
    NEW_STAGE_FLAG = None # A property set for those who moved on a stage in this poll, who then can't move on again (breast cancer)
    PROGRESSION = {} # Stage -> (parameter of the chance of reaching it from the stage before, its rate ratio if treated in that stage)
    INIT = dict(stages=None, symptoms={}, diagnosed=None, treated=None, treated_stage=None) # Parameters for the starting population
    DALY_STAGES = [] # The stages before the last with disability
    DALY_CODES = (550, 547, 549) # The sequelae of the disability weights untreated, treated and in the last stage (or parameters of them)
    PALLIATIVE_WEIGHT = 'untreated' # The disability weight in the last stage with palliative care: that of the earlier stages untreated, or treated
    POLL = dict(every=None, start=0) # Months between polls and to the first, as parameter names or numbers
    LOG = dict(every=dict(days=30), since=dict(days=29), groups=['total', 'undiagnosed', 'diagnosed', 'treatment', 'palliative'])
    DEATH_LABEL = '' # In the name of the logged count of deaths
    DEATH = '' # The parameter of the chance of death each poll in the last stage
    CAUSE = '' # The cause of death and disability
    LOGGER = None # The module's TLO logger
    MIN_AGE = 'min_age_investigation' # Of the investigation at a first appointment: older than this (a parameter, or a number)
    INITIAL_PALLIATIVE = ('initial_polling_start_months_palliative_care', 'initial_polling_start_delay_weeks_palliative_care') # Months, and weeks of window

    def __init__(self, name, path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / self.RESOURCE, sheet='parameter_values'))
        self.update_pars(**kwargs)
        x = self.PREFIX
        self.define_states(
            ss.CatArr(f'{x}_{self.STATUS}', self.STAGES, default='none'),
            ss.FloatArr(f'{x}_date_diagnosis', label='Day of diagnosis'),
            ss.FloatArr(f'{x}_date_treatment', label='Day of the start of curative treatment'),
            ss.CatArr(f'{x}_{self.TREATMENT_STAGE}', self.STAGES, default='none'),
            ss.FloatArr(f'{x}_date_palliative_care', label='Day of the start of palliative care'),
            *([ss.FloatArr(f'{x}_date_death', label='Day of death from this cancer')] if self.HAS_DATE_DEATH else []),
        )
        self.rng = ss.random(name=name)
        self.daly_wts = {}
        return

    # The properties every cancer has, by their meaning
    status = property(lambda self: self[f'{self.PREFIX}_{self.STATUS}'])
    date_diagnosis = property(lambda self: self[f'{self.PREFIX}_date_diagnosis'])
    date_treatment = property(lambda self: self[f'{self.PREFIX}_date_treatment'])
    treatment_stage = property(lambda self: self[f'{self.PREFIX}_{self.TREATMENT_STAGE}'])
    date_palliative_care = property(lambda self: self[f'{self.PREFIX}_date_palliative_care'])

    @property
    def last_stage(self):
        """ The code of the last stage """
        return len(self.STAGES) - 1

    def par(self, x):
        """ A parameter by name, or a number given as is """
        return self.pars[x] if isinstance(x, str) else x

    def by_stage(self, uids, values):
        """ A value for each person by their stage (TLO's exhaustive Predictor on the status) """
        return np.asarray(values, dtype=float)[self.status[uids]]

    def choose(self, uids, probs):
        """ One of len(probs) options for each person, with these chances (TLO's `rng.choice(..., p=probs)`) """
        cum = np.cumsum(probs) / np.sum(probs)
        return np.minimum(np.searchsorted(cum, self.rng.rvs(uids), side='right'), len(probs) - 1)

    def init_post(self):
        """ The starting population (TLO's `initialise_population()`) and what `initialise_simulation()` sets up """
        super().init_post()
        self.item_codes = cancer_item_codes(self)
        hb = self.sim.custom.get('healthburden')
        if hb is not None:
            self.daly_wts = dict(zip(['untreated', 'treated', 'last'], [hb.get_daly_weight(self.par(c)) for c in self.DALY_CODES]))
        self.register_dx_tests(self.sim.healthsystem.dx_manager)
        self.init_population()
        self.register_events()
        return

    def register_events(self):
        """ TLO's logging event, then its main polling event """
        self.regular(self.log_summary, **self.LOG['every'])
        self.regular(self.poll, months=int(self.par(self.POLL['every'])), start=pd.DateOffset(months=int(self.par(self.POLL['start']))))

    def init_population(self):
        """ TLO's `initialise_population()`: who has cancer at the start, at which stage, with which symptoms, diagnosed and treated """
        p = self.pars
        alive = self.sim.people.alive.uids
        init = self.INIT
        has = alive[self.rng.rvs(alive) < self.init_prob(alive)]
        self.status[has] = 1 + self.choose(has, p[init['stages']])
        sm = self.sim.symptommanager
        symptoms = {}
        for s, par in init['symptoms'].items():
            symptoms[s] = self.rng.rvs(alive) < self.by_stage(alive, [0.0] + list(p[par]))
            sm.change_symptom(alive[symptoms[s]], s, '+', self)
        self.init_diagnosis(alive, symptoms)
        diagnosed = ~np.isnan(self.date_diagnosis[alive])
        treated = alive[(self.rng.rvs(alive) < self.by_stage(alive, self.init_treatment_probs())) & diagnosed]
        if init['treated_stage'] is None:
            self.treatment_stage[treated] = self.status[treated]
        else: # TLO bug (kept to match TLO): everyone treated at the start is given this stage of treatment, whatever their stage; fix: their status
            self.treatment_stage[treated] = init['treated_stage']
        self.date_treatment[treated] = self.date_diagnosis[treated]
        last = alive[(self.status[alive] == self.last_stage) & diagnosed]
        care = last[self.rng.rvs(last) < p.init_prob_palliative_care]
        self.date_palliative_care[care] = self.date_diagnosis[care]
        months, weeks = (self.par(x) for x in self.INITIAL_PALLIATIVE) # TLO's initialise_simulation(): their palliative care
        topen = self.days_from_start(months=int(months))
        self.sim.healthsystem.schedule(self.palliative_care, care, topen=topen, tclose=topen + 7 * int(weeks))
        return

    def init_diagnosis(self, alive, symptoms):
        """ Who was diagnosed before the start: by stage, among those with the (first) symptom """
        s, par = self.INIT['diagnosed']
        diagnosed = (self.rng.rvs(alive) < self.by_stage(alive, [0.0] + list(self.pars[par]))) & symptoms[s]
        self.date_diagnosis[alive[diagnosed]] = 0
        return

    def init_treatment_probs(self):
        """ The chance of having been treated before the start, by stage, for those diagnosed """
        return [0.0] + list(self.pars[self.INIT['treated']])

    def age_bands(self, uids, bands):
        """ A factor by age: the value of the band (lo, hi inclusive, value) someone is in, else 1 (TLO's `.between()` conditions) """
        age = self.sim.demography.age_years[uids]
        out = np.ones(len(uids))
        for lo, hi, value in bands:
            out[(age >= lo) & (age <= hi)] = value
        return out

    def is_female(self, uids):
        return self.sim.demography.sex[uids] == self.sim.demography.sex.code('F')

    def register_dx_tests(self, dx):
        pass

    def days_from_start(self, **offset):
        """ A calendar offset from the start of the sim, in days """
        start = self.sim.t.start.to_pandas()
        return ((start + pd.DateOffset(**offset)) - start).days

    def days_ago(self, **offset):
        """ The day a calendar offset before today """
        today = self.date.to_pandas()
        return self.day - (today - (today - pd.DateOffset(**offset))).days

    def had_treatment_during_this_stage(self, uids):
        return ~np.isnan(self.date_treatment[uids]) & (self.status[uids] == self.treatment_stage[uids])

    def poll(self):
        """ TLO's main polling event: onset and progression, new symptoms, and deaths in the last stage """
        p = self.pars
        alive = self.sim.people.alive.uids
        self.progress(alive)
        sm = self.sim.symptommanager
        for s, prob in self.symptom_probs(alive).items():
            sm.change_symptom(alive[self.rng.rvs(alive) < prob], s, '+', self)
        last = alive[self.status[alive] == self.last_stage]
        dies = last[self.rng.rvs(last) < p[self.DEATH]]
        self.sim.demography.do_death(dies, self.CAUSE)
        if self.HAS_DATE_DEATH:
            self[f'{self.PREFIX}_date_death'][dies] = self.day
        return

    def progress(self, alive):
        """ Each stage in turn, from the stage before (so someone can move on more than one stage in a poll, as TLO) """
        p = self.pars
        treated = self.had_treatment_during_this_stage(alive) # Before any moves, as TLO
        flag = self[self.NEW_STAGE_FLAG] if self.NEW_STAGE_FLAG else None
        if flag is not None:
            flag.raw[:self.sim.people.uid.len_used] = False # For everyone, as TLO
        for i, stage in enumerate(self.STAGES[1:], 1):
            if i == 1:
                prob = self.onset_prob(alive) * (self.status[alive] == 0)
            else:
                rate, rr = self.PROGRESSION[stage]
                prob = p[rate] * np.where(treated, p[rr], 1.0) * (self.status[alive] == i - 1)
            if flag is not None and i > 1:
                prob = prob * ~flag[alive]
            new = alive[self.rng.rvs(alive) < prob]
            self.status[new] = i
            if flag is not None:
                flag[new] = True
        return

    def report_daly_values(self):
        alive = self.sim.people.alive.uids
        w = self.daly_wts
        stage = self.status[alive]
        out = np.zeros(len(alive))
        early = np.isin(stage, [self.status.code(s) for s in self.DALY_STAGES])
        out[early] = w['untreated']
        out[early & self.had_treatment_during_this_stage(alive)] = w['treated']
        palliative = ~np.isnan(self.date_palliative_care[alive])
        out[(stage == self.last_stage) & ~palliative] = w['last']
        out[(stage == self.last_stage) & palliative] = w[self.PALLIATIVE_WEIGHT]
        return out

    def do_at_generic_first_appt(self, uids, hsi):
        """ An investigation for each of the module's symptoms someone has, if old enough """
        sm = self.sim.symptommanager
        uids = uids[self.sim.demography.age_years[uids] > self.par(self.MIN_AGE)]
        for inv in self.investigations:
            self.sim.healthsystem.schedule(inv, uids[sm.has(uids, inv.SYMPTOM)], topen=self.day)
        return

    def diagnose(self, uids):
        """ Record a diagnosis, and start treatment, or palliative care for those in the last stage (as TLO's investigations) """
        self.date_diagnosis[uids] = self.day
        last = self.status[uids] == self.last_stage
        hs = self.sim.healthsystem
        hs.schedule(self.start_treatment, uids[~last], topen=self.day)
        hs.schedule(self.palliative_care, uids[last], topen=self.day)
        return

    # --- Logging

    def counts_by_stage(self, groups):
        """ The living in each stage, for each group: {'<group>_<stage>': n}, as TLO's value_counts() of the status """
        alive = self.sim.people.alive.uids
        stage = self.status[alive]
        undiagnosed = np.isnan(self.date_diagnosis[alive])
        masks = dict(total=np.ones(len(alive), bool), undiagnosed=undiagnosed, diagnosed=~undiagnosed,
                     treatment=~np.isnan(self.date_treatment[alive]) & np.isnan(self.date_palliative_care[alive]),
                     palliative=~np.isnan(self.date_palliative_care[alive]))
        out = {}
        for g in groups:
            n = np.bincount(stage[masks[g]], minlength=len(self.STAGES))
            out.update({f'{g}_{s}': int(n[i]) for i, s in enumerate(self.STAGES)})
        return out

    def everyone(self, name):
        """ A property for everyone ever (alive or not), as TLO's dataframe columns """
        return self[name].raw[:self.sim.people.uid.len_used]

    def between(self, name, since):
        """ For everyone ever, whether a date is between a day and today, inclusive (TLO's `Series.between()`) """
        x = self.everyone(name)
        return (x >= since) & (x <= self.day)

    def since_last_log(self):
        """ The counts of diagnoses, treatments, palliative care (and deaths) since the last log, for everyone ever """
        since = self.days_ago(**self.LOG['since'])
        x = self.PREFIX
        out = {f'{what}_since_last_log': int(self.between(f'{x}_date_{d}', since).sum())
               for what, d in [('diagnosed', 'diagnosis'), ('treated', 'treatment'), ('palliative', 'palliative_care')]}
        if self.HAS_DATE_DEATH:
            out[f'death_{self.DEATH_LABEL}_since_last_log'] = int(self.between(f'{x}_date_death', since).sum())
        return out

    def log_summary(self):
        """ TLO's logging event: the 'summary_stats' log """
        out = self.counts_by_stage(self.LOG['groups'])
        out.update(self.since_last_log())
        out.update(self.extra_summary())
        self.LOGGER.info(key='summary_stats', data=out, **({'description': self.LOG['description']} if 'description' in self.LOG else {}))
        return

    def extra_summary(self):
        return {}


class CancerHSI(HSI):
    """ An HSI of a cancer module, recording the equipment TLO's `apply()` adds for those it treats """
    USED_EQUIPMENT = set()


class Investigation(CancerHSI):
    """
    An investigation of a symptom: for those not yet diagnosed, if the consumables are there, a diagnostic test, and
    for those found to have cancer, a diagnosis, then treatment or palliative care (TLO's `HSI_<Cancer>_Investigation_*`)
    """
    FACILITY_LEVEL = '1b'
    FOOTPRINTS = [{'Over5OPD': 1}]
    SYMPTOM = ''
    DX_TEST = ''
    CONSUMABLES = ('', 'screening_biopsy_endoscopy_cystoscopy_optional') # Essential and optional, as keys of cancer_item_codes()

    def apply(self, uids, info):
        m = self.module
        new = np.isnan(m.date_diagnosis[uids])
        todo = uids[new]
        self.before_test(todo)
        core, optional = self.CONSUMABLES
        todo = todo[self.get_consumables(todo, m.item_codes[core], optional_item_codes=m.item_codes[optional])]
        self.add_equipment(todo, self.USED_EQUIPMENT)
        m.diagnose(todo[self.run_dx_test(self.DX_TEST, todo)])
        return ~new # No appointment for those already diagnosed

    def before_test(self, uids):
        pass


class StartTreatment(CancerHSI):
    """
    Curative treatment (surgery) if the consumables are there, and a post-treatment check later; palliative care
    instead for anyone now in the last stage (TLO's `HSI_<Cancer>_StartTreatment`)
    """
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'MajorSurg': 1}]
    BEDDAYS = 'treatment_bed_days' # General beds: a parameter, or a number
    CHEMOTHERAPY = False # Whether TLO also requests (and logs) chemotherapy for those treated
    FIRST_CHECK = ('months', '') # The time to the first post-treatment check, as a calendar unit and a parameter

    def __init__(self, module):
        super().__init__(module)
        self.BEDDAYS_FOOTPRINT = {'general_bed': int(module.par(self.BEDDAYS))}

    def apply(self, uids, info):
        m = self.module
        last = m.status[uids] == m.last_stage
        if last.any():
            if m.LOGGER.isEnabledFor(logging.WARNING):
                for _ in range(last.sum()):
                    m.LOGGER.warning(key='warning', data=self.LAST_STAGE_WARNING)
            self.hs.schedule(m.palliative_care, uids[last], topen=m.day)
        go = uids[~last]
        go = go[self.get_consumables(go, m.item_codes['treatment_surgery_core'], optional_item_codes=m.item_codes['treatment_surgery_optional'])]
        self.add_equipment(go, self.hs.equipment.from_pkg_names('Major Surgery') | self.hs.equipment.parse(self.USED_EQUIPMENT))
        if self.CHEMOTHERAPY:
            self.get_consumables(go, m.item_codes['treatment_chemotherapy'], optional_item_codes=m.item_codes['iv_drug_cons'])
        m.date_treatment[go] = m.day
        m.treatment_stage[go] = m.status[go]
        unit, par = self.FIRST_CHECK
        self.hs.schedule(m.post_treatment_check, go, topen=m.days_from_now(**{unit: int(m.par(par))}))
        return last # No appointment for those sent to palliative care


class PostTreatmentCheck(CancerHSI):
    """ A check after treatment: palliative care for anyone now in the last stage, else another check later (TLO's `HSI_<Cancer>_PostTreatmentCheck`) """
    FACILITY_LEVEL = '3'
    FOOTPRINTS = [{'Over5OPD': 1}]
    NEXT_CHECK = ('months', '')

    def apply(self, uids, info):
        m = self.module
        self.add_equipment(uids, self.USED_EQUIPMENT)
        last = m.status[uids] == m.last_stage
        self.hs.schedule(m.palliative_care, uids[last], topen=m.day)
        unit, par = self.NEXT_CHECK
        self.hs.schedule(self, uids[~last], topen=m.days_from_now(**{unit: int(m.par(par))}))
        return


class PalliativeCare(CancerHSI):
    """ Palliative care in the last stage, if the consumables are there, again every so often (TLO's `HSI_<Cancer>_PalliativeCare`) """
    FACILITY_LEVEL = '2'
    FOOTPRINTS = [{}]
    BEDDAYS = 'palliative_care_bed_days'
    INTERVAL = 'palliative_care_interval_months'

    def __init__(self, module):
        super().__init__(module)
        self.BEDDAYS_FOOTPRINT = {'general_bed': int(module.par(self.BEDDAYS))}

    def apply(self, uids, info):
        m = self.module
        got = uids[self.get_consumables(uids, m.item_codes['palliation'])]
        self.add_equipment(got, self.USED_EQUIPMENT)
        first = got[np.isnan(m.date_palliative_care[got])]
        m.date_palliative_care[first] = m.day
        self.hs.schedule(self, got, topen=m.days_from_now(months=int(m.par(self.INTERVAL))))
        return
