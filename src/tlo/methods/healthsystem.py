"""
The health system: facilities, staff time, consumables, beds, equipment, diagnostic tests, and health system
interactions (HSIs), as TLO's `tlo.methods.healthsystem` in its default mode (mode 1: every HSI that is due runs, if
the staff it needs exist at its facility).

The main difference from TLO is that an HSI is a type, not one object per appointment: modules schedule an HSI for
many people at once (`hs.schedule(hsi, uids, topen=...)`), the queue is a set of arrays, and each day every HSI type
runs once, for everyone due, with `apply(uids, info)`.
"""
import itertools
import warnings
from collections import Counter, defaultdict
from typing import NamedTuple, Optional, Tuple

import numba as nb
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from tlo import logging

from tlo.methods.bed_days import IN_PATIENT_ADMISSION, IN_PATIENT_DAY_FIRST_DAY, BedDays
from tlo.core import Module, read_pars, resources
from tlo.methods.dxmanager import DxManager
from tlo.methods.equipment import Equipment

__all__ = ['HSI', 'HealthSystem', 'HSIEventDetails']

logger = logging.getLogger('tlo.methods.healthsystem')
logger_summary = logging.getLogger('tlo.methods.healthsystem.summary')

LEVELS = ['0', '1a', '1b', '2', '3', '4']
MERGED_LEVEL = '2' # TLO merges levels 1b and 2, under the label '2'
CONS_LEVELS_FOR_MERGED = ['1b'] # The levels whose consumables the merged level has (TLO: those of 1b, the more numerous)
CLINIC = 'GenericClinic' # The clinic of every treatment not mapped to another


class HSIEventDetails(NamedTuple):
    """ What identifies a kind of HSI in the logs """
    event_name: str
    module_name: str
    treatment_id: str
    facility_level: Optional[str]
    appt_footprint: Tuple[Tuple[str, int]]
    beddays_footprint: Tuple[Tuple[str, int]]
    equipment: Tuple[str]


def merged(level):
    return MERGED_LEVEL if level in ('1b', '2') else level


def flatten_index(series):
    """ A series with a multi-index as a dict with keys 'a=1|b=2' (TLO's `flatten_multi_index_series_into_dict_for_logging()`) """
    return {'|'.join(f'{n}={v}' for n, v in zip(series.index.names, k)): x for k, x in series.items()}


class HSI:
    """
    A type of health system interaction: what it is, what it needs, and what it does for the people it is run for

    A subclass sets `TREATMENT_ID`, `FACILITY_LEVEL` and `FOOTPRINTS` (a list of appointment footprints, e.g.
    `[{'Over5OPD': 1}]`; each entry in the queue says which one it uses, the first by default), optionally
    `BEDDAYS_FOOTPRINT` (e.g. `{'general_bed': 5}`, or a `beddays()` method for footprints that differ by person)
    and `EQUIPMENT` (items needed before it can run), and defines `apply(uids, info)`, which may return the footprint
    each person actually used (as TLO's `apply()` may return another): a mask of those who used none, or for each
    person an index into `FOOTPRINTS` (-1 for none). `info` is an integer kept with each entry in the queue (e.g. the
    number of failed attempts so far). During `apply()`, `self.beds` holds the bed-days each person was given, by
    bed type, and `self.level` the entries' facility level.
    """
    TREATMENT_ID = ''
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{}]
    BEDDAYS_FOOTPRINT = {}
    EQUIPMENT = set()

    def __init__(self, module):
        self.module = module
        self._equipment = {} # Items added for people during apply(), by person
        self.level = self.FACILITY_LEVEL # During apply(), the level of the entries being run (an entry can have its own)

    @property
    def sim(self):
        return self.module.sim

    @property
    def hs(self):
        return self.module.sim.healthsystem

    def apply(self, uids, info):
        raise NotImplementedError

    def never_ran(self, uids, info):
        """ Called for the people whose HSI passed its closing date without running """
        pass

    def did_not_run(self, uids, info):
        """ Called each day for the people whose HSI was due but could not run; may return a mask of those to keep waiting (default: everyone) """
        pass

    def beddays(self, uids, info):
        """ The bed-days footprint for each person, by bed type (default: `BEDDAYS_FOOTPRINT` for everyone) """
        return self.hs.beds.footprint_array(self.BEDDAYS_FOOTPRINT)

    def get_consumables(self, uids, item_codes=None, optional_item_codes=None, to_log=True, return_individual_results=False, level=None):
        """ Whether each person's facility has all the items today (TLO's `HSI_Event.get_consumables()`) """
        return self.hs.request_consumables(self, uids, item_codes, optional_item_codes, to_log, return_individual_results, level or self.level)

    def add_equipment(self, uids, items):
        """ Record that these people's HSI used these items (TLO's `HSI_Event.add_equipment()`) """
        codes = self.hs.equipment.parse(items)
        for uid in ss.uids(uids):
            self._equipment.setdefault(int(uid), set()).update(codes)

    def run_dx_test(self, names, uids, **kwargs):
        return self.hs.dx_manager.run_dx_test(names, uids, self, **kwargs)

    def __repr__(self):
        return f'{type(self).__name__}({self.TREATMENT_ID})'


class InpatientCare(HSI):
    """ The appointments of the people in beds, each day (logged by TLO as an HSI called Inpatient_Care) """
    TREATMENT_ID = 'Inpatient_Care'


@nb.njit(cache=True)
def select_by_capacity(order, eligible, rows, needs, need_idx, remaining):
    """
    TLO's mode 2: in queue order, an HSI runs if every officer it needs still has time left at its facility (the last
    may take more than is left); its minutes are then used up. Returns which ran; `remaining` is updated.
    """
    ran = np.zeros(len(order), dtype=np.bool_)
    for i in order:
        if not eligible[i]:
            continue
        r, v = rows[i], needs[need_idx[i]]
        ok = True
        for j in range(len(v)):
            if v[j] > 0 and remaining[r, j] <= 0:
                ok = False
                break
        if ok:
            for j in range(len(v)):
                remaining[r, j] -= v[j]
            ran[i] = True
    return ran


class HealthSystem(Module):
    """
    The health system: in TLO's mode 1, HSIs run on the day they are due if the staff they need exist at the facility;
    in mode 2, they run in order of priority until the staff's time runs out, and the rest wait (until their closing day)

    Args:
        service_availability (list): the treatment IDs allowed, with wildcards (default ['*']: all)
        cons_availability, beds_availability, equip_availability (str): 'default' (from the data), 'all' or 'none'
        capabilities_coefficient (float): multiplies the staff time (default: the model's share of the real population)
        hsi_event_count_log_period (str): 'day', 'month', 'year', 'simulation' or None, as TLO
        mode_appt_constraints (int): 1 or 2 (default: the resource file's value), switching to `mode_appt_constraints_postSwitch` in `year_mode_switch`
        policy_name (str): the priority policy (default: the resource file's value), used in mode 2
        randomise_queue (bool): break ties in the queue at random (as TLO), rather than in the order scheduled
        use_funded_or_actual_staffing (str): the staff: 'actual', 'funded' or 'funded_plus' (default: the resource file's value)
        ignore_priority (bool): ignore the priorities of HSIs (always so in mode 1)
        disable (bool): run every HSI on the day it opens, with no constraints and no logs
        disable_and_reject_all (bool): run no HSIs: each never runs, on its closing day
    """
    INIT_DEPENDENCIES = {'Demography'}
    KEEP_TCLOSE = {'CareOfWomenDuringPregnancy', 'Labour', 'PostnatalSupervisor', 'NewbornOutcomes'} # Their closing days are clinical, so are never overwritten
    PINNED = 3 # TLO's scheduler runs last each day (priority END_OF_DAY)
    def __init__(self, name='healthsystem', path=resources, service_availability=None, cons_availability=None,
                 beds_availability=None, equip_availability=None, capabilities_coefficient=None, hsi_event_count_log_period='month',
                 mode_appt_constraints=None, policy_name=None, randomise_queue=True,
                 use_funded_or_actual_staffing=None, ignore_priority=False, disable=False, disable_and_reject_all=False, **kwargs):
        super().__init__(name=name)
        d = path / 'healthsystem'
        self.define_pars(**read_pars(d / 'ResourceFile_HealthSystem_parameters.csv'))
        self.update_pars(use_funded_or_actual_staffing=use_funded_or_actual_staffing or self.pars.use_funded_or_actual_staffing, **kwargs)
        p = self.pars
        assert not (disable and disable_and_reject_all), 'Cannot have both disable and disable_and_reject_all'
        assert not (ignore_priority and policy_name is not None), 'Cannot adopt a priority policy if priorities are ignored'
        self.disable, self.disable_and_reject_all = disable, disable_and_reject_all
        self.ignore_priority = ignore_priority
        self.mode = int(mode_appt_constraints or p.mode_appt_constraints)
        self.policy_name = p.policy_name if policy_name is None else policy_name
        self.randomise_queue = randomise_queue
        self.service_availability = p.Service_Availability if service_availability is None else service_availability
        self.cons_availability = cons_availability or p.cons_availability
        self.beds_availability = 'all' if disable else beds_availability or p.beds_availability
        self.equip_availability = equip_availability or p.equip_availability
        self.capabilities_coefficient = capabilities_coefficient
        self.count_period = hsi_event_count_log_period
        hr = d / 'human_resources'
        self.policies = d / 'priority_policies' / 'ResourceFile_PriorityRanking_ALLPOLICIES'
        self.facilities = pd.read_csv(d / 'organisation' / 'ResourceFile_Master_Facilities_List.csv')
        clinics = [pd.read_csv(hr / 'clinics' / f'ResourceFile_Clinic{k}' / f'{p.clinic_configuration_name}.csv') for k in ['Configurations', 'Mappings']]
        self.clinic_shares = clinics[0].set_index(['Facility_ID', 'Officer_Type_Code'])
        self.clinics = sorted(self.clinic_shares.columns) # Staff time is kept by clinic and facility
        self.clinic_of = dict(zip(clinics[1].Treatment[::-1], clinics[1].Clinic[::-1])) # By treatment ID (the first, if several)
        assert np.allclose(self.clinic_shares.sum(axis=1), 1), 'The shares of staff time of the clinics must sum to 1'
        assert set(self.clinic_of.values()) <= set(self.clinics), 'A clinic in the mapping is not in the configuration'
        self.officers = sorted(pd.read_csv(hr / 'definitions' / 'ResourceFile_Officer_Types_Table.csv').Officer_Category.unique())
        self.appt_times = pd.read_csv(hr / 'definitions' / 'ResourceFile_Appt_Time_Table.csv')
        self.all_capabilities = {k: pd.read_csv(hr / k / 'ResourceFile_Daily_Capabilities.csv') for k in ['actual', 'funded', 'funded_plus']}
        self.capabilities = self.all_capabilities[p.use_funded_or_actual_staffing]
        self.hr_scaling_by_level = pd.read_csv(hr / 'scaling_capabilities' / 'ResourceFile_HR_scaling_by_level_and_officer_type' / f'{p.HR_scaling_by_level_and_officer_type_mode}.csv').set_index('Officer_Category')
        self.hr_scaling = pd.read_csv(hr / 'scaling_capabilities' / 'ResourceFile_dynamic_HR_scaling' / f'{p.yearly_HR_scaling_mode}.csv').set_index('year')
        self.items = pd.read_csv(d / 'consumables' / 'ResourceFile_Consumables_Items_and_Packages.csv')
        files = {'original': '_original', 'updated': ''}
        self.availability = pd.read_csv(d / 'consumables' / f'ResourceFile_Consumables_availability_small{files[p.data_source_for_cons_availability_estimates]}.csv')
        self.designations = pd.read_csv(d / 'consumables' / 'ResourceFile_Consumables_Item_Designations.csv').set_index('Item_Code')
        for a in [self.cons_availability, p.cons_availability_postSwitch]:
            assert a in self.cons_options, f'Consumables availability "{a}" is not one of {self.cons_options}'
        self.cons_override_treatment_ids = list(p.cons_override_treatment_ids)
        self.cons_override_prob = float(p.cons_override_treatment_ids_prob_avail)
        self.rng_cons_override = ss.random(name='cons_override')
        eq = d / 'infrastructure_and_equipment'
        self.beds = BedDays(self, pd.read_csv(eq / 'ResourceFile_Bed_Capacity.csv'), self.beds_availability)
        self.equipment = Equipment(pd.read_csv(eq / 'ResourceFile_EquipmentCatalogue.csv'), pd.read_csv(eq / 'ResourceFile_Equipment_Availability_Estimates.csv'),
                                   self.facilities, self.equip_availability)
        self.dx_manager = DxManager(self)
        self.define_states(ss.BoolArr('hs_is_inpatient'), *self.beds.states())
        self.queue = Queue()
        self.rng_queue = ss.random(name='hsi_queue')
        self.inpatient_care = InpatientCare(self)
        self.never_ran_counts = defaultdict(Counter) # Year -> HSIs that never ran, by treatment ID (also in the logs)
        self.counts = defaultdict(Counter) # Year -> HSIs run, by treatment ID
        self.appts = defaultdict(Counter) # Year -> appointments, by type
        self.reset_summary()
        self.details, self.never_ran_details = {}, {} # HSI details -> integer key, as TLO's `hsi_event_details`
        self.period_counts, self.period_never_ran = Counter(), Counter()
        self.cumulative_counts, self.cumulative_never_ran = Counter(), Counter()
        return

    def init_pre(self, sim, **kwargs):
        """ The organisation of the health system, so other modules can schedule HSIs in their own init_post() """
        out = super().init_pre(sim, **kwargs)
        self.setup_facilities(sim.demography)
        self.setup_officers()
        self.setup_consumables()
        self.load_priority_policy(self.policy_name)
        self._cons_day = None
        return out

    def init_post(self):
        super().init_post()
        demog = self.sim.demography
        for kind, value in [('Service', self.service_availability), ('Consumables', self.cons_availability),
                            ('Beds', self.beds_availability), ('Equipment', self.equip_availability)]:
            logger.info(key='message', data=f'Running Health System With the Following {kind} Availability: {value}')
        ratio = 1 / demog.scaling_factor # The model's population as a share of the real one
        if self.capabilities_coefficient is None:
            self.capabilities_coefficient = ratio
        self.beds.init(self.sim, ratio)
        self.in_patient_equipment = self.equipment.from_pkg_names('In-patient')
        self.last_pop = len(self.sim.people.alive.uids)
        p = self.pars # TLO's daily HealthSystemScheduler is step(), at the end of the day
        self.regular(lambda: self.switch_mode(int(p.mode_appt_constraints_postSwitch)), years=100, start=pd.Timestamp(int(p.year_mode_switch), 1, 1)) # TLO's HealthSystemChangeMode
        once = lambda fn, year: self.regular(fn, years=1000, start=pd.Timestamp(int(year), 1, 1))
        once(lambda: self.set_cons_availability(p.cons_availability_postSwitch), p.year_cons_availability_switch) # TLO's HealthSystemChangeParameters
        once(lambda: setattr(self.equipment, 'availability', p.equip_availability_postSwitch), p.year_equip_availability_switch)
        once(lambda: self.set_staffing(p.use_funded_or_actual_staffing_postSwitch), p.year_use_funded_or_actual_staffing_switch)
        once(self.rescale_by_level, p.year_HR_scaling_by_level_and_officer_type) # TLO's ConstantRescalingHRCapabilities
        # TLO bug (kept to match TLO): RescaleHRCapabilities_ByDistrict never finds a district (it looks in {'Factor': {...}}), so it
        # has no effect; fix: multiply the minutes of each facility by its district's factor
        self.regular(self.rescale_capabilities, years=1)
        self.regular(self.log_staff, years=1, start=pd.Timestamp(self.sim.t.start.to_pandas().year, 1, 1))
        return

    # --- Organisation: facilities, staff and appointments

    def setup_facilities(self, demog):
        """ The facility of each level serving each district (TLO's `process_healthsystem_organisation_files()`) """
        table = np.full((len(LEVELS), len(demog.districts)), -1)
        for row in self.facilities.itertuples():
            if row.Facility_Level not in LEVELS:
                continue
            li = LEVELS.index(row.Facility_Level)
            if pd.notnull(row.District):
                table[li, demog.districts.index(row.District)] = row.Facility_ID
            elif pd.notnull(row.Region):
                table[li, demog.region_of_district == demog.regions.index(row.Region)] = row.Facility_ID
            else:
                table[li, :] = row.Facility_ID
        assert (table >= 0).all(), 'There is not one facility of each level for each district'
        self.facility_of = table # [level, district] -> facility ID
        self.fac_ids = np.sort(self.facilities.Facility_ID.values)
        self.fac_level = dict(zip(self.facilities.Facility_ID, self.facilities.Facility_Level))
        return

    def facility_ids(self, uids, level):
        """ The facility each person goes to, for a facility level (levels 1b and 2 merged, as TLO) """
        return self.facility_of[LEVELS.index(merged(level)), self.sim.demography.district_of_residence[uids]]

    def setup_officers(self):
        """ Staff minutes and counts by facility and officer type, with levels 1b and 2 pooled into 2 (as TLO) """
        cap = self.capabilities.assign(Facility_Level=self.capabilities.Facility_Level.astype(str), Facility_ID=self.capabilities.Facility_ID.astype(int))
        key = ['District', 'Officer_Category']
        pool = cap.Facility_Level.isin(['1b', '2'])
        is2 = cap.Facility_Level == MERGED_LEVEL
        self.minutes = np.zeros((len(self.clinics) * len(self.fac_ids), len(self.officers))) # [clinic and facility, officer] per day, before scaling
        self.staff = np.zeros_like(self.minutes)
        rows, cols = np.searchsorted(self.fac_ids, cap.Facility_ID.values), np.searchsorted(self.officers, cap.Officer_Category.values)
        shares = self.clinic_shares.reindex(pd.MultiIndex.from_frame(cap[['Facility_ID', 'Officer_Category']]))
        for c, clinic in enumerate(self.clinics):
            share = shares[clinic].fillna(float(clinic == CLINIC)).values # All of the staff not in the configuration
            for col, arr in [('Total_Mins_Per_Day', self.minutes), ('Staff_Count', self.staff)]:
                own = cap[col] * share
                vals = own.where(~pool, 0.0) # Level 1b pools into level 2, so has none of its own
                vals[is2] = own[pool].groupby([cap.loc[pool, k] for k in key]).sum().reindex(pd.MultiIndex.from_frame(cap.loc[is2, key])).fillna(0.0).values
                np.add.at(arr, (c * len(self.fac_ids) + rows, cols), vals.values)
        self.minutes_per_staff = np.divide(self.minutes, self.staff, out=np.zeros_like(self.minutes), where=self.staff > 0)
        times = self.appt_times.assign(Facility_Level=self.appt_times.Facility_Level.astype(str))
        self.appt_minutes = {}
        for (lvl, appt), g in times.groupby(['Facility_Level', 'Appt_Type_Code']):
            vec = np.zeros(len(self.officers))
            np.add.at(vec, np.searchsorted(self.officers, g.Officer_Category.values), g.Time_Taken_Mins.values)
            self.appt_minutes[(lvl, appt)] = vec
        self._fp_minutes = {}
        self.used = np.zeros_like(self.minutes)
        return

    def set_staffing(self, staffing):
        """ Change the staff to another set of estimates (which undoes any rescaling, as TLO) """
        self.capabilities = self.all_capabilities[staffing]
        self.setup_officers()

    def rescale_by_level(self):
        """ Multiply the staff time by a factor for each officer type and facility level """
        factor = np.array([[self.hr_scaling_by_level.at[o, f'L{self.fac_level[f]}_factor'] for o in self.officers] for f in self.fac_ids])
        self.minutes *= np.tile(factor, (len(self.clinics), 1))

    def rescale_to_effective_capabilities(self):
        """ Raise the staff time to what was used, on average, in the past year, where that was more (TLO's `_rescale_capabilities_to_capture_effective_capability()`) """
        factor = self.summary['frac_by_fac_officer'] / max(self.summary['days'], 1)
        factor = np.where((factor > 1) & np.isfinite(factor), factor, 1.0)
        self.minutes *= factor
        self.minutes_per_staff *= factor

    def footprint_minutes(self, footprint, level):
        """ The staff minutes an appointment footprint takes, by officer type, at a level """
        key = (tuple(sorted(footprint.items())), merged(level))
        if key not in self._fp_minutes:
            vec = np.zeros(len(self.officers))
            for appt, n in footprint.items():
                vec += self.appt_minutes.get((key[1], appt), 0) # None if not offered there, as TLO's defaultdict # TLO bug (kept to match TLO): the number of each appointment is ignored (0.5 or 2 count as 1); fix: n * ...
            self._fp_minutes[key] = vec
        return self._fp_minutes[key]

    def capabilities_today(self):
        """ Staff minutes available today, by facility and officer type (TLO's `capabilities_today`) """
        return self.minutes * self.capabilities_coefficient

    def rows(self, facility_ids, treatment_id=None):
        """ The rows of the tables of staff time for these facilities, in the clinic a treatment is given at """
        return self.clinics.index(self.clinic_of.get(treatment_id, CLINIC)) * len(self.fac_ids) + np.searchsorted(self.fac_ids, facility_ids)

    def can_run(self, footprint, level, facility_ids, treatment_id=None):
        """ Whether every officer the footprint needs has time at each facility (TLO's check in mode 1) """
        need = self.footprint_minutes(footprint, level) > 0
        if not need.any():
            return np.ones(len(facility_ids), dtype=bool)
        cap = self.capabilities_today()[self.rows(facility_ids, treatment_id)]
        return (cap[:, need] > 0).all(axis=1)

    def use_time(self, footprint, level, facility_ids, n, treatment_id=None):
        """ Add the minutes of n appointments at each facility to today's use """
        np.add.at(self.used, self.rows(facility_ids, treatment_id), np.outer(n, self.footprint_minutes(footprint, level)))

    # --- Consumables

    cons_designations = {'all_diagnostics_available': ['is_diagnostic'], 'all_medicines_available': ['is_medicine'],
                         'all_medicines_and_other_available': ['is_medicine', 'is_other'], 'all_vital_available': ['is_vital'],
                         'all_drug_or_vaccine_available': ['is_drug_or_vaccine']} # The items each option makes always available
    cons_options = ['none', 'default', 'all'] + [f'scenario{i}' for i in range(1, 16)] + list(cons_designations)

    def set_cons_availability(self, availability):
        """ Change the availability of consumables (undoing any `override_availability_of_consumables()`, as TLO) """
        assert availability in self.cons_options, f'Consumables availability "{availability}" is not one of {self.cons_options}'
        self.cons_availability = availability
        self.setup_cons_prob()
        self._cons_day = None

    def override_availability_of_consumables(self, item_codes):
        """ Set the chance that items are available, at all facilities and in all months, as {item code: probability} """
        assert set(item_codes) <= set(self.item_codes.tolist()), 'Some item codes are not recognised'
        assert all(0 <= p <= 1 for p in item_codes.values()), 'Probabilities must be between 0 and 1'
        for code, prob in item_codes.items():
            self.cons_prob[:, :, np.searchsorted(self.item_codes, code)] = prob
        self.cons_overridden = True
        self._cons_day = None

    def override_cons_availability_for_treatment_ids(self, treatment_ids=None, prob_available=None):
        """ Set the chance that any item is available, for some treatment IDs """
        assert not treatment_ids or prob_available is not None, 'If treatment_ids is given, prob_available must be too'
        self.cons_override_treatment_ids = list(treatment_ids or [])
        self.cons_override_prob = prob_available or 0.0

    def setup_consumables(self):
        self.setup_cons_prob()
        self.cons_summary = {k: defaultdict(float) for k in ['Available', 'NotAvailable', 'Used']}
        self.not_recognised = {} # Treatment ID -> item codes requested that aren't in the data

    def setup_cons_prob(self):
        """ The chance each item is available at each facility in each month, with levels 1b and 2 merged (as TLO: see CONS_LEVELS_FOR_MERGED) """
        col = f'available_prop_{self.cons_availability}' if self.cons_availability.startswith('scenario') else 'available_prop'
        av = self.availability[['Facility_ID', 'month', 'item_code']].assign(available_prop=self.availability[col]).merge(self.facilities[['Facility_ID', 'District', 'Facility_Level']], on='Facility_ID', how='left')
        mean = av[av.Facility_Level.isin(CONS_LEVELS_FOR_MERGED)].groupby(['District', 'month', 'item_code']).available_prop.mean().rename('merged').reset_index()
        level2 = self.facilities[self.facilities.Facility_Level == MERGED_LEVEL][['Facility_ID', 'District']]
        mean = mean.merge(level2, on='District')[['Facility_ID', 'month', 'item_code', 'merged']]
        av = av.merge(mean, on=['Facility_ID', 'month', 'item_code'], how='left')
        av['available_prop'] = av.merged.fillna(av.available_prop)
        self.item_codes = np.sort(av.item_code.unique())
        self.cons_fac_ids = np.sort(av.Facility_ID.unique())
        prob = np.zeros((12, len(self.cons_fac_ids), len(self.item_codes)))
        prob[av.month.values - 1, np.searchsorted(self.cons_fac_ids, av.Facility_ID.values), np.searchsorted(self.item_codes, av.item_code.values)] = av.available_prop.values
        if self.cons_availability in self.cons_designations:
            kinds = self.designations[self.cons_designations[self.cons_availability]].any(axis=1)
            prob[:, :, np.isin(self.item_codes, kinds.index[kinds])] = 1.0
        if self.cons_availability in ('all', 'none'):
            prob[:] = float(self.cons_availability == 'all')
        self.cons_prob = prob # [month, facility, item]
        self.cons_overridden = False # Overrides don't persist when the availability changes, as TLO
        return

    def get_item_code_from_item_name(self, name):
        return int(self.items.loc[self.items.Items == name, 'Item_Code'].iloc[0])

    def get_item_codes_from_package_name(self, package):
        ser = self.items.loc[self.items.Intervention_Pkg == package].set_index('Item_Code').Expected_Units_Per_Case.astype(float)
        return ser.groupby(level=0).sum().to_dict()

    @staticmethod
    def as_item_dict(item_codes):
        """ Item codes as {code: quantity}, from a code, a list, or a dict (as TLO) """
        if item_codes is None:
            return {}
        if isinstance(item_codes, dict):
            return {int(k): float(v) for k, v in item_codes.items()}
        return {int(i): 1 for i in sc.tolist(item_codes)}

    def item_available(self, uids, code, level):
        """ Whether each person's facility has an item today: each item at each facility is available or not, each day, with the chance in the data for that month """
        if self.disable: # As TLO, which doesn't know the facility then
            return np.full(len(uids), self.cons_availability in ('all', 'default'))
        if self.cons_availability in ('all', 'none') and not self.cons_overridden:
            return np.full(len(uids), self.cons_availability == 'all')
        if self._cons_day != self.day: # Draw today's table the first time it is needed
            month = self.date.month - 1
            self._avail = np.random.default_rng([self.sim.pars.rand_seed, self.day]).random(self.cons_prob.shape[1:]) < self.cons_prob[month]
            self._avail_unknown = np.random.default_rng([self.sim.pars.rand_seed, self.day, 1]).random(len(self.cons_fac_ids)) < self.cons_prob[month].mean(axis=1)
            self._cons_day = self.day
        facs = np.searchsorted(self.cons_fac_ids, self.facility_ids(uids, level))
        i = np.searchsorted(self.item_codes, code)
        if i < len(self.item_codes) and self.item_codes[i] == code:
            return self._avail[facs, i]
        return self._avail_unknown[facs] # An item not in the data: available with the facility's average chance

    def request_consumables(self, hsi, uids, item_codes, optional_item_codes, to_log, individual, level):
        """ TLO's `Consumables._request_consumables()`, for many people at once """
        uids = ss.uids(uids)
        essential, optional = self.as_item_dict(item_codes), self.as_item_dict(optional_item_codes)
        everything = {**essential, **optional}
        unknown = set(everything) - set(self.item_codes.tolist())
        if unknown and len(uids): # TLO only asks for someone
            self.not_recognised.setdefault(hsi.TREATMENT_ID, set()).update(unknown)
        if hsi.TREATMENT_ID in self.cons_override_treatment_ids and not self.disable:
            avail = {code: self.rng_cons_override.rvs(uids) < self.cons_override_prob for code in everything}
        else:
            avail = {code: self.item_available(uids, code, level) for code in everything}
        ok = np.ones(len(uids), dtype=bool)
        for code in essential:
            ok &= avail[code]
        tracker = self.other('individualhistorytracker')
        if tracker is not None:
            tracker.consumables(hsi, uids, everything, avail, ok)
        if to_log and everything and not self.disable:
            self.log_consumables(hsi, everything, avail, ok)
        return avail if individual else ok

    def log_consumables(self, hsi, items, avail, ok):
        """ One 'Consumables' entry per person, as TLO, and the yearly counts """
        for code, qty in items.items(): # Only items someone had, lacked or used, as TLO's counter
            for kind, n in [('Available', avail[code].sum()), ('NotAvailable', (~avail[code]).sum()), ('Used', (avail[code] & ok).sum())]:
                if n:
                    self.cons_summary[kind][code] += qty * n
        if logger.isEnabledFor(logging.INFO):
            for i in range(len(ok)):
                yes = {k: v for k, v in items.items() if avail[k][i]}
                logger.info(key='Consumables', data={'TREATMENT_ID': hsi.TREATMENT_ID, 'Item_Available': str(yes),
                                                     'Item_NotAvailable': str({k: v for k, v in items.items() if not avail[k][i]}),
                                                     'Item_Used': str(yes if ok[i] else {})},
                            description='Record of requested and used consumable items.')

    # --- Scheduling and running HSIs

    @staticmethod
    def is_treatment_id_allowed(treatment_id, service_availability):
        """ As TLO: [] allows nothing and ['*'] everything; otherwise FirstAttendance_* is allowed, as is an exact
        match, and 'A_B_*' allows whatever starts with the parts A and B (including 'A_B' itself) """
        if not service_availability:
            return False
        if service_availability == ['*'] or treatment_id in service_availability or treatment_id.startswith('FirstAttendance_'):
            return True
        def matches(s):
            parts = s.split('_')
            return all(a == b or b == '*' for a, b in itertools.zip_longest(treatment_id.split('_', len(parts) - 1), parts))
        return any(matches(s) for s in service_availability if s.endswith('*'))

    def load_priority_policy(self, name):
        """ The priority of each treatment ID under a policy, with its fast-tracking, and the lowest priority run (TLO's `load_priority_policy()`) """
        self.lowest_priority_considered = 2
        self.priority_rank = None
        if name:
            df = pd.read_csv(self.policies / f'{name}.csv').set_index('Treatment')
            self.lowest_priority_considered = int(df.loc['lowest_priority_considered', 'Priority'])
            self.priority_rank = df.drop('lowest_priority_considered')
        self.fasttrack = None # Found when first needed: see priorities()
        return

    def priorities(self, hsi, uids, priority):
        """ The priority of each entry: 0 in mode 1 (as TLO, which ignores them there), else from the policy, with fast-tracking (TLO's `enforce_priority_policy()`) """
        if self.mode == 1 or self.ignore_priority:
            return np.zeros(len(uids), dtype=int)
        if self.priority_rank is None:
            return np.broadcast_to(priority, len(uids))
        if hsi.TREATMENT_ID not in self.priority_rank.index: # TLO warns, and gives the lowest priority considered
            return np.full(len(uids), self.lowest_priority_considered)
        rank = self.priority_rank.loc[hsi.TREATMENT_ID]
        out = np.full(len(uids), int(rank.Priority))
        done = np.zeros(len(uids), dtype=bool)
        from tlo.lm import props_of
        props = props_of(self.sim)
        if self.fasttrack is None: # As TLO, only the routes for the modules in the sim
            routes = [('age_exact_years', 'FT_if_5orUnder'), ('is_pregnant', 'FT_if_pregnant'), ('hv_diagnosed', 'FT_if_Hivdiagnosed'), ('tb_diagnosed', 'FT_if_tbdiagnosed')]
            self.fasttrack = [(attr, col) for attr, col in routes if attr in props]
        for attr, col in self.fasttrack: # The first fast-track route that applies
            if rank[col] > -1:
                vals = props[attr][uids]
                fast = (vals <= 5) if attr == 'age_exact_years' else vals.astype(bool)
                out[fast & ~done] = int(rank[col])
                done |= fast
        return out

    def schedule(self, hsi, uids, topen=None, tclose=None, priority=0, level=None, footprint=0, info=0):
        """
        Schedule an HSI for some people (TLO's `schedule_hsi_event()`, for many at once)

        Args:
            hsi (HSI): the HSI
            uids (array): the people
            topen (int/array): the first day it can run (days since the start; default: today)
            tclose (int/array): the last day it can run (default: a week after `topen`, as TLO)
            priority (int): used in mode 2 if there is no priority policy (as TLO; the default policy gives every treatment ID its own)
            level (str): the facility level, if not the HSI's own
            footprint (int/array): which of the HSI's `FOOTPRINTS` it uses
            info (int/array): an integer kept with each entry (e.g. the number of attempts)
        """
        uids = ss.uids(uids)
        if not len(uids):
            return
        topen = np.broadcast_to(self.day if topen is None else topen, len(uids))
        overwrite = int(self.pars.tclose_overwrite) == 1 and type(hsi.module).__name__ not in self.KEEP_TCLOSE
        if overwrite:
            tclose = topen + int(self.pars.tclose_days_offset_overwrite)
        else:
            tclose = topen + 7 if tclose is None else np.broadcast_to(tclose, len(uids))
        if self.disable_and_reject_all: # Waits for its closing day, when it never runs
            topen = np.maximum(topen, tclose + 1)
        if not self.is_treatment_id_allowed(hsi.TREATMENT_ID, self.service_availability): # TLO calls never_ran() on tclose; here, at once
            hsi.never_ran(uids, np.broadcast_to(info, len(uids)))
            return
        level = level or hsi.FACILITY_LEVEL
        prio = self.priorities(hsi, uids, priority)
        rand = self.rng_queue.rvs(uids) if self.randomise_queue else self.queue.counter + np.arange(len(uids)) # Else in the order scheduled
        self.queue.add(hsi, uids, topen, tclose, self.facility_ids(uids, level), level, footprint, info, prio, rand)
        return

    def full_footprint(self, hsi, fp, beds):
        """ The footprint an HSI expects, with the appointments of an admission if it uses beds (as TLO's `initialise()`) """
        footprint = hsi.FOOTPRINTS[fp]
        return {**footprint, **IN_PATIENT_ADMISSION, **IN_PATIENT_DAY_FIRST_DAY} if beds else footprint

    def step(self):
        """ Run every HSI due today, including those scheduled for today by the HSIs run today (TLO's `HealthSystemScheduler`) """
        self.used[:] = 0
        self.remaining = self.capabilities_today() # Mode 2: the staff time left today
        if self.disable or self.disable_and_reject_all:
            return self.step_disabled()
        for f, appts in self.beds.start_of_day().items(): # The in-patients' days, one entry per facility (as TLO)
            n = appts['InpatientDays']
            self.use_time({'InpatientDays': 1}, self.fac_level[f], [f], n=[1]) # TLO bug (kept to match TLO): one appointment's time per facility, whatever the number of in-patients; fix: n=[n]
            self.record(self.inpatient_care, self.fac_level[f], {'InpatientDays': n}, 1, equipment=())
            self.log_hsi(self.inpatient_care, [-1], self.fac_level[f], [f], [appts], True, [-1], clinic='None')

        q = self.queue
        alive = self.sim.people.alive
        held = [] # HSIs that could not run today, back in the queue at the end of the day
        while True:
            q.flush()
            expired = q.pop(q.tclose < self.day)
            for hsi, e in q.by_hsi(expired):
                keep = alive.raw[e.uids]
                self.record_never_ran(hsi, e, keep)
                hsi.never_ran(e.uids[keep], e.info[keep])
            dying = self.sim.people.ti_dead.raw == self.sim.ti # TLO's deaths are at once, so their HSIs don't run either
            q.flush().drop(~alive.raw[q.uids] | dying[q.uids]) # TLO drops the HSIs of people who have died (expired ones may have scheduled more)
            due = q.pop(q.topen <= self.day)
            if not len(due.uids):
                break
            groups = list(q.by_hsi(due))
            ran = self.select_mode_2(groups) if self.mode == 2 else [None] * len(groups)
            for (hsi, e), ok in zip(groups, ran):
                self.run_hsi(hsi, e, held, ok)
        q.flush()
        for e, mask in held:
            q.put_back(e, mask)
        self.end_of_day()
        return

    def step_disabled(self):
        """ The day when the health system is disabled: every HSI due runs with no constraints or logs, or (if all are rejected) never runs, on its closing day """
        q = self.queue
        alive = self.sim.people.alive
        while True:
            dying = self.sim.people.ti_dead.raw == self.sim.ti
            q.flush().drop(~alive.raw[q.uids] | dying[q.uids])
            due = q.pop((q.tclose if self.disable_and_reject_all else q.topen) <= self.day)
            if not len(due.uids):
                return
            for hsi, e in q.by_hsi(due):
                if self.disable_and_reject_all:
                    self.record_never_ran(hsi, e, np.ones(len(e.uids), dtype=bool))
                    hsi.never_ran(e.uids, e.info)
                else:
                    hsi.beds = np.broadcast_to(hsi.beddays(e.uids, e.info), (len(e.uids), len(self.beds.types)))
                    hsi._equipment = {}
                    hsi.level = e.level
                    hsi.apply(e.uids, e.info)
                    hsi.level = hsi.FACILITY_LEVEL

    def prepare(self, hsi, e):
        """ An HSI type's due entries: their bed-days, and whether their declared equipment is there (else never_ran(), as TLO) """
        if 'beds' not in e:
            e.beds = np.broadcast_to(hsi.beddays(e.uids, e.info), (len(e.uids), len(self.beds.types)))
            e.has_beds = e.beds.sum(axis=1) > 0
            e.equip_ok = self.equipment.all_available(e.uids, e.facility, self.equipment.parse(hsi.EQUIPMENT))
            if not e.equip_ok.all():
                self.record_never_ran(hsi, e, ~e.equip_ok)
                hsi.never_ran(e.uids[~e.equip_ok], e.info[~e.equip_ok])
        return e

    def select_mode_2(self, groups):
        """ Which of today's due entries run in mode 2: in order of priority, opening day and a random draw, while the staff they need have time """
        needs, keys, parts = [], {}, []
        for hsi, e in groups:
            self.prepare(hsi, e)
            idx = np.zeros(len(e.uids), dtype=np.int64)
            for fp in np.unique(e.footprint):
                for b in (False, True):
                    rows = (e.footprint == fp) & (e.has_beds == b)
                    if rows.any():
                        vec = self.footprint_minutes(self.full_footprint(hsi, fp, b), e.level)
                        key = vec.tobytes()
                        if key not in keys:
                            keys[key] = len(needs)
                            needs.append(vec)
                        idx[rows] = keys[key]
            parts.append((idx, e))
        idx = np.concatenate([i for i, _ in parts])
        cat = lambda f: np.concatenate([getattr(e, f) for _, e in parts])
        eligible = cat('equip_ok') & (cat('priority') <= self.lowest_priority_considered)
        order = np.lexsort((cat('rand'), cat('topen'), cat('priority')))
        rows = np.concatenate([self.rows(e.facility, hsi.TREATMENT_ID) for hsi, e in groups])
        ran = select_by_capacity(order, eligible, rows, np.array(needs), idx, self.remaining)
        return np.split(ran, np.cumsum([len(e.uids) for _, e in parts])[:-1])

    def switch_mode(self, mode):
        """ TLO's `HealthSystemChangeMode`: from mode 1 to 2, the waiting HSIs get their priorities under the policy """
        if self.mode == 1 and mode == 2:
            self.mode = 2
            self.ignore_priority = False
            q = self.queue.flush()
            for code, (hsi, level) in enumerate(q.hsis):
                rows = q.hsi == code
                if rows.any():
                    q.priority[rows] = self.priorities(hsi, ss.uids(q.uids[rows]), q.priority[rows])
        self.mode = mode
        logger.info(key='message', data=f'Switched mode at sim date: {self.date.to_pandas()}Now using mode: {self.mode}')

    def run_hsi(self, hsi, e, held, ran=None):
        """ Run one HSI type for everyone due today who can be seen (in mode 2, those `ran` says) """
        self.prepare(hsi, e)
        beds, has_beds, equip_ok = e.beds, e.has_beds, e.equip_ok
        declared = self.equipment.parse(hsi.EQUIPMENT)
        if ran is not None:
            ok = ran & equip_ok
        else:
            ok = equip_ok.copy()
            for fp in np.unique(e.footprint):
                for b in (False, True):
                    rows = (e.footprint == fp) & (has_beds == b) & equip_ok
                    if rows.any():
                        ok[rows] = self.can_run(self.full_footprint(hsi, fp, b), e.level, e.facility[rows], hsi.TREATMENT_ID)
        if self.mode == 2: # Never run: below the lowest priority considered (TLO calls never_ran() on their closing day: see step())
            ok &= e.priority <= self.lowest_priority_considered
        cant = equip_ok & ~ok
        if cant.any(): # Held over until their closing date, as TLO, unless did_not_run() says not to
            considered = cant & (e.priority <= self.lowest_priority_considered) if self.mode == 2 else cant
            keep = hsi.did_not_run(e.uids[considered], e.info[considered]) if considered.any() else None
            if keep is not None:
                dropped = np.zeros(len(cant), dtype=bool)
                dropped[np.flatnonzero(considered)[~np.asarray(keep, dtype=bool)]] = True
                cant &= ~dropped
                if self.mode == 2: # Not rescheduled, so they will never run: logged as such (as TLO)
                    self.record_never_ran(hsi, e, dropped)
            held.append((e, cant))
            self.log_hsi(hsi, e.uids[cant], e.level, e.facility[cant], [hsi.FOOTPRINTS[f] for f in e.footprint[cant]], False, e.priority[cant])
        uids, info = e.uids[ok], e.info[ok]
        if not len(uids):
            return
        fps, has_beds, facs, beds = e.footprint[ok], has_beds[ok], e.facility[ok], beds[ok]
        hsi.beds = self.beds.issue(uids, beds) if has_beds.any() else beds
        hsi._equipment = {}
        hsi.level = e.level
        tracker = self.other('individualhistorytracker')
        before = tracker.start_hsi(hsi) if tracker is not None else None
        blank = hsi.apply(uids, info)
        hsi.level = hsi.FACILITY_LEVEL
        if has_beds.any():
            self.beds.impose(uids, hsi.beds)
        replaced = np.zeros(len(uids), dtype=bool) # A footprint returned by apply() stands as it is (TLO's replaces the expected one)
        if blank is not None and np.asarray(blank).dtype.kind in 'iu': # The footprint each used (an index into FOOTPRINTS, or -1 for none)
            returned = np.asarray(blank)
            replaced = (returned >= 0) & (returned != fps)
            fps = np.where(returned >= 0, returned, fps)
            blank = returned < 0
        blank = np.zeros(len(uids), dtype=bool) if blank is None else np.asarray(blank, dtype=bool)
        if before is not None:
            tracker.end_hsi(before, hsi, uids, [{} if b else hsi.FOOTPRINTS[f] for b, f in zip(blank, fps)], e.level, declared)
        for fp in np.unique(fps):
            for b in (False, True):
                for nb, rp in [(False, False), (False, True), (True, False)]:
                    rows = (fps == fp) & (has_beds == b) & (blank == nb) & (replaced == rp)
                    if not rows.any():
                        continue
                    footprint = {} if nb else hsi.FOOTPRINTS[fp] if rp else self.full_footprint(hsi, fp, b)
                    equipment = declared | (self.in_patient_equipment if b else set())
                    self.log_hsi(hsi, uids[rows], e.level, facs[rows], [footprint] * int(rows.sum()), True, e.priority[ok][rows],
                                 equipment=[equipment | hsi._equipment.get(int(u), set()) for u in uids[rows]])
                    if footprint: # Staff time, at every facility at once
                        fac, n_fac = np.unique(facs[rows], return_counts=True)
                        self.use_time(footprint, e.level, fac, n=n_fac, treatment_id=hsi.TREATMENT_ID)
                    if hsi._equipment: # Some people used extra items: group them by what they used
                        extra = np.array([frozenset(hsi._equipment.get(int(u), ())) for u in uids[rows]], dtype=object)
                        groups = Counter(extra)
                    else:
                        extra, groups = None, {frozenset(): int(rows.sum())}
                    for eq, n in groups.items():
                        items = tuple(sorted(equipment | eq))
                        if items:
                            self.equipment.record(np.unique(facs[rows] if extra is None else facs[rows][extra == eq]), items)
                        self.record(hsi, e.level, footprint, n, equipment=items)
        return

    # --- Logging

    def log_hsi(self, hsi, uids, level, facs, footprints, did_run, priorities, equipment=None, clinic=None):
        """ TLO's detailed (DEBUG) log of each HSI for each person, run or not """
        if not len(uids) or not logger.isEnabledFor(logging.DEBUG):
            return
        clinic = clinic or self.clinic_of.get(hsi.TREATMENT_ID, CLINIC)
        for i, uid in enumerate(uids):
            logger.debug(key='HSI_Event', description='record of each HSI event', data={
                'Event_Name': type(hsi).__name__ if hsi is not self.inpatient_care else 'Inpatient_Care', 'TREATMENT_ID': hsi.TREATMENT_ID,
                'Number_By_Appt_Type_Code': dict(footprints[i]), 'Person_ID': int(uid), 'Squeeze_Factor': 0.0,
                'priority': int(priorities[i]), 'did_run': did_run, 'Facility_Level': level, 'Facility_ID': int(facs[i]),
                'Equipment': sorted(equipment[i]) if equipment is not None else sorted(self.equipment.parse(hsi.EQUIPMENT)), 'Clinic': clinic})
        return

    @property
    def hsi_event_counts(self):
        """ The number of HSIs run so far, of each kind (`HSIEventDetails`) """
        return self.counts_by_details(self.cumulative_counts + self.period_counts, self.details)

    @property
    def never_ran_hsi_event_counts(self):
        return self.counts_by_details(self.cumulative_never_ran + self.period_never_ran, self.never_ran_details)

    @staticmethod
    def counts_by_details(counts, details):
        by_key = {k: d for d, k in details.items()}
        return Counter({HSIEventDetails(*by_key[k]): n for k, n in counts.items()})

    def details_of(self, hsi, level, footprint, equipment, table):
        """ The integer key of an HSI's details, as TLO's `HSIEventDetails` """
        module = 'HealthSystem' if hsi.module is self else type(hsi.module).__name__
        d = (type(hsi).__name__, module, hsi.TREATMENT_ID, level, tuple(sorted(footprint.items())),
             tuple(sorted((k, v) for k, v in hsi.BEDDAYS_FOOTPRINT.items() if v > 0)), tuple(equipment))
        return table.setdefault(d, len(table))

    def record(self, hsi, level, footprint, n, equipment):
        """ Count n runs of an HSI with this footprint, for the logs """
        year = self.date.year
        tid = hsi.TREATMENT_ID
        lvl = merged(level)
        s = self.summary
        s['TREATMENT_ID'][tid] += n
        self.counts[year][tid] += n
        for appt, k in footprint.items():
            s['Number_By_Appt_Type_Code'][appt] += k * n
            s['by_level'][lvl][appt] += k * n
            self.appts[year][appt] += k * n
        if footprint:
            s['nb_TREATMENT_ID'][tid] += n
            for appt, k in footprint.items():
                s['nb_appts'][appt] += k * n
                s['nb_by_level'][lvl][appt] += k * n
        self.period_counts[self.details_of(hsi, lvl, footprint, equipment, self.details)] += n

    def record_never_ran(self, hsi, e, mask):
        n = int(mask.sum())
        if not n:
            return
        tid = hsi.TREATMENT_ID
        lvl = merged(e.level)
        self.never_ran_counts[self.date.year][tid] += n
        s = self.summary
        s['nr_TREATMENT_ID'][tid] += n
        for fp in np.unique(e.footprint[mask]):
            k_fp = int(((e.footprint == fp) & mask).sum())
            for appt, k in hsi.FOOTPRINTS[fp].items():
                s['nr_appts'][appt] += k * k_fp
                s['nr_by_level'][lvl][appt] += k * k_fp
            equipment = tuple(sorted(self.equipment.parse(hsi.EQUIPMENT)))
            self.period_never_ran[self.details_of(hsi, lvl, hsi.FOOTPRINTS[fp], equipment, self.never_ran_details)] += k_fp

    def reset_summary(self):
        levels = lambda: {lvl: defaultdict(int) for lvl in LEVELS}
        self.summary = dict(TREATMENT_ID=defaultdict(int), Number_By_Appt_Type_Code=defaultdict(int), by_level=levels(),
                            nb_TREATMENT_ID=defaultdict(int), nb_appts=defaultdict(int), nb_by_level=levels(),
                            nr_TREATMENT_ID=defaultdict(int), nr_appts=defaultdict(int), nr_by_level=levels(),
                            frac_overall={c: [] for c in self.clinics}, frac_by_fac_officer=0.0, days=0)

    def capacity_tables(self):
        """ Today's staff minutes, and its totals by facility and by officer type and level, cached until the minutes change (each year) """
        key = (id(self.minutes), self.minutes.sum(), self.capabilities_coefficient)
        if getattr(self, '_cap_key', None) != key:
            cap = self.capabilities_today()
            levels = np.array([merged(self.fac_level[f]) for f in self.fac_ids])
            self.cap_levels = sorted(set(levels))
            self.level_matrix = np.array([levels == lvl for lvl in self.cap_levels], dtype=float) # [level, facility]
            self.inv_cap = np.divide(1.0, cap, out=np.zeros_like(cap), where=cap > 0)
            self._cap_key = key
        return

    def end_of_day(self):
        """ TLO's end-of-day work: the use of staff time, beds, and the periodic logs """
        self.capacity_tables()
        s = self.summary
        s['days'] += 1
        s['frac_by_fac_officer'] = s['frac_by_fac_officer'] + self.used * self.inv_cap
        ratio = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        caps = self.capabilities_today()
        for clinic, used, cap in zip(self.clinics, np.split(self.used, len(self.clinics)), np.split(caps, len(self.clinics))):
            frac = used.sum() / cap.sum() if cap.sum() > 0 else 0.0
            s['frac_overall'][clinic].append(frac)
            if logger.isEnabledFor(logging.INFO):
                by_fac = ratio(used.sum(axis=1), cap.sum(axis=1))
                by_officer = ratio(self.level_matrix @ used, self.level_matrix @ cap)
                logger.info(key='Capacity', data={'Clinic': clinic, 'Frac_Time_Used_Overall': frac,
                                                  'Frac_Time_Used_By_Facility_ID': dict(zip([str(f) for f in self.fac_ids], by_fac)),
                                                  'Frac_Time_Used_By_OfficerType': {f'Officer_Type={o}|Facility_Level={lvl}': by_officer[k, j] for j, o in enumerate(self.officers) for k, lvl in enumerate(self.cap_levels)}},
                            description='daily summary of utilisation and capacity of health system resources')
        self.beds.end_of_day()
        last_of_month = self.date.day == self.date.days_in_month
        last_of_year = last_of_month and self.date.month == 12
        if self.count_period == 'day' or (self.count_period == 'month' and last_of_month) or (self.count_period == 'year' and last_of_year):
            self.write_counts()
        if last_of_year:
            if self.date.year == int(self.pars.year_mode_switch) - 1 and self.pars.scale_to_effective_capabilities:
                self.rescale_to_effective_capabilities()
            self.end_of_year()
        return

    def write_counts(self):
        p = self.count_period
        logger_summary.info(key='hsi_event_counts', description=f'Counts of the HSI events that have run in this {p} with keys corresponding to integer keys recorded in dictionary in hsi_event_details log entry.',
                            data={'hsi_event_key_to_counts': dict(self.period_counts)})
        logger_summary.info(key='never_ran_hsi_event_counts', description=f'Counts of the HSI events that never ran in this {p} with keys corresponding to integer keys recorded in dictionary in hsi_event_details log entry.',
                            data={'never_ran_hsi_event_key_to_counts': dict(self.period_never_ran)})
        self.cumulative_counts += self.period_counts
        self.cumulative_never_ran += self.period_never_ran
        self.period_counts, self.period_never_ran = Counter(), Counter()

    def end_of_year(self):
        """ TLO's yearly summary logs (`HealthSystemSummaryCounter.write_to_log_and_reset_counters()`, and those of consumables and beds) """
        s = self.summary
        by_level = lambda key: {k: dict(v) for k, v in s[key].items()}
        logger_summary.info(key='HSI_Event', description="Counts of the HSI_Events that have occurred in this calendar year by TREATMENT_ID, and counts of the 'Appt_Type's that have occurred in this calendar year.Squeeze factors are always assumed to be 0.",
                            data={'TREATMENT_ID': dict(s['TREATMENT_ID']), 'Number_By_Appt_Type_Code': dict(s['Number_By_Appt_Type_Code']),
                                  'Number_By_Appt_Type_Code_And_Level': by_level('by_level'), 'squeeze_factor': {t: 0.0 for t in s['TREATMENT_ID']}})
        logger_summary.info(key='HSI_Event_non_blank_appt_footprint', description="Same as for key 'HSI_Event' but limited to HSI_Event that have non-blank footprints",
                            data={'TREATMENT_ID': dict(s['nb_TREATMENT_ID']), 'Number_By_Appt_Type_Code': dict(s['nb_appts']), 'Number_By_Appt_Type_Code_And_Level': by_level('nb_by_level')})
        logger_summary.info(key='Never_ran_HSI_Event', description="Counts of the HSI_Events that never ran in this calendar year by TREATMENT_ID, and the respective 'Appt_Type's that have not occurred in this calendar year.",
                            data={'TREATMENT_ID': dict(s['nr_TREATMENT_ID']), 'Number_By_Appt_Type_Code': dict(s['nr_appts']), 'Number_By_Appt_Type_Code_And_Level': by_level('nr_by_level')})
        logger_summary.info(key='Capacity', description='The fraction of all the healthcare worker time that is used each day, averaged over this calendar year.',
                            data={'average_Frac_Time_Used_Overall': {c: float(np.mean(x)) for c, x in s['frac_overall'].items()}})
        means = np.split(s['frac_by_fac_officer'] / max(s['days'], 1), len(self.clinics))
        for clinic, mean in zip(self.clinics, means):
            logger_summary.info(key='Capacity_By_FacID_and_Officer', description='The fraction of healthcare worker time that is used each day, averaged over this calendar year, for each officer type at each facility.',
                                data={f'clinic={clinic}|facID_and_officer=FacilityID_{f}_Officer_{o}': mean[i, j] for i, f in enumerate(self.fac_ids) for j, o in enumerate(self.officers)})
        logger_summary.info(key='Consumables', description='Counts of the items that were requested in this calendar year, which were available andnot available.',
                            data={'Item_Available': dict(self.cons_summary['Available']), 'Item_NotAvailable': dict(self.cons_summary['NotAvailable']), 'Item_Used': dict(self.cons_summary['Used'])})
        self.cons_summary = {k: defaultdict(float) for k in self.cons_summary}
        self.beds.end_of_year()
        self.reset_summary()
        return

    def rescale_capabilities(self):
        """ TLO's `DynamicRescalingHRCapabilities`: staff time by the year's scaling factor, and by the growth of the population """
        n = len(self.sim.people.alive.uids)
        years = self.hr_scaling.index.values
        config = self.hr_scaling.loc[years[years <= self.date.year].max()]
        self.minutes *= config.dynamic_HR_scaling_factor
        if config.scale_HR_by_popsize in (True, 'True', 'TRUE'):
            self.minutes *= n / self.last_pop
        self.last_pop = n

    def log_staff(self):
        """ TLO's `HealthSystemLogger`: the number of staff of each type at each facility """
        staff = np.divide(self.minutes, self.minutes_per_staff, out=np.zeros_like(self.minutes), where=self.minutes_per_staff > 0)
        logger_summary.info(key='number_of_hcw_staff', description='The number of hcw_staff this year',
                            data={c: {f'FacilityID_{f}_Officer_{o}': part[i, j] for i, f in enumerate(self.fac_ids) for j, o in enumerate(self.officers)}
                                  for c, part in zip(self.clinics, np.split(staff, len(self.clinics)))})

    def on_death(self, uids):
        self.beds.on_death(uids)

    def finalize(self):
        super().finalize()
        if self.count_period == 'simulation':
            self.write_counts()
        if self.count_period is not None:
            names = ['event_name', 'module_name', 'treatment_id', 'facility_level', 'appt_footprint', 'beddays_footprint', 'equipment']
            as_dict = lambda d: dict(zip(names, d))
            logger_summary.info(key='hsi_event_details', description='Map from integer keys to hsi event detail dictionaries',
                                data={'hsi_event_key_to_event_details': {k: as_dict(d) for d, k in self.details.items()}})
            logger_summary.info(key='never_ran_hsi_event_details', description='Map from integer keys to never ran hsi event detail dictionaries',
                                data={'never_ran_hsi_event_key_to_event_details': {k: as_dict(d) for d, k in self.never_ran_details.items()}})
        self.equipment.write_to_log()
        if self.not_recognised: # As TLO's Consumables.on_simulation_end()
            not_recognised = {k if k is not None else '': sorted(v) for k, v in self.not_recognised.items()}
            warnings.warn(UserWarning(f'Item_Codes were not recognised.\n{not_recognised}'))
            logger.info(key='item_codes_not_recognised', data=not_recognised)


class Queue:
    """ The HSIs waiting to run, as arrays: one row per person and HSI """
    fields = ['uids', 'topen', 'tclose', 'facility', 'footprint', 'info', 'priority', 'rand']

    def __init__(self):
        self.hsis = [] # The HSI types and levels seen, by code
        self.counter = 0 # Entries ever added
        self.new = [] # Entries added since the arrays were last read: see flush()
        self.hsi = np.zeros(0, dtype=np.int64)
        for f in self.fields:
            setattr(self, f, np.zeros(0, dtype=float if f == 'rand' else np.int64))
        return

    def code(self, hsi, level):
        key = (hsi, level)
        if key not in self.hsis:
            self.hsis.append(key)
        return self.hsis.index(key)

    def add(self, hsi, uids, topen, tclose, facility, level, footprint, info, priority, rand):
        n = len(uids)
        new = dict(uids=uids, topen=topen, tclose=tclose, facility=facility, footprint=np.broadcast_to(footprint, n), info=np.broadcast_to(info, n),
                   priority=np.broadcast_to(priority, n), rand=np.broadcast_to(rand, n), hsi=np.full(n, self.code(hsi, level)))
        self.new.append(new)
        self.counter += n
        return

    def flush(self):
        """ Add the new entries to the arrays, all at once (rather than copying the queue for each) """
        if self.new:
            for f in self.fields + ['hsi']:
                parts = [getattr(self, f)] + [np.asarray(e[f], dtype=float if f == 'rand' else np.int64) for e in self.new]
                setattr(self, f, np.concatenate(parts))
            self.new = []
        return self

    def pop(self, mask):
        """ Remove the entries where `mask` is true, and return them (call flush() before making the mask) """
        out = sc.objdict({f: getattr(self, f)[mask] for f in self.fields + ['hsi']})
        self.drop(mask)
        return out

    def drop(self, mask):
        if mask.any():
            for f in self.fields + ['hsi']:
                setattr(self, f, getattr(self, f)[~mask])
        return

    def put_back(self, entries, mask):
        for f in self.fields + ['hsi']:
            setattr(self, f, np.concatenate([getattr(self, f), entries[f][mask]]))
        return

    def by_hsi(self, entries):
        """ The entries for each HSI type and level, in the order they were first scheduled """
        for code in np.unique(entries.hsi):
            rows = entries.hsi == code
            hsi, level = self.hsis[code]
            e = sc.objdict({f: entries[f][rows] for f in self.fields + ['hsi']})
            e.uids = ss.uids(e.uids)
            e.level = level
            yield hsi, e
