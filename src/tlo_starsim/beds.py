"""
Beds and equipment in the health system (as TLO's `tlo.methods.bed_days` and `tlo.methods.equipment`)

Beds: each district's level-3 facility has beds of each type (scaled to the population modeled); an HSI with a
bed-days footprint (e.g. 5 days in a general bed) takes them from today, moving to the next type when one runs out.
An in-patient's stay is kept as a first and last day in each type of bed.

Equipment: each facility has each item with a chance; an HSI that declares items before it runs can only run if they
are all there; the items used are recorded by facility.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

__all__ = ['BedDays', 'Equipment', 'IN_PATIENT_ADMISSION', 'IN_PATIENT_DAY_FIRST_DAY']

logger = logging.getLogger('tlo.methods.healthsystem')
logger_summary = logging.getLogger('tlo.methods.healthsystem.summary')

IN_PATIENT_ADMISSION = {'IPAdmission': 2} # Added to the footprint of an HSI that admits someone
IN_PATIENT_DAY_FIRST_DAY = {'InpatientDays': 0}
IN_PATIENT_DAY_SUBSEQUENT_DAYS = {'InpatientDays': 1} # For each in-patient, each day


class BedDays:
    """ The beds of each type at each facility, by day, and each in-patient's stay """
    def __init__(self, hs, capacity, availability='default'):
        self.hs = hs
        self.capacity_data = capacity.set_index('Facility_ID')
        self.types = list(self.capacity_data.columns) # In order: a stay moves to the next type when one is full
        self.availability = availability
        self.stayed = set() # The people in a bed, or due to be
        self.reserved = set() # Those whose beds were taken when issued today
        self.used = defaultdict(int) # This year, by type: bed-days used and available
        self.available = defaultdict(int)

    def init(self, sim, scaling):
        """ The tracker of free beds, [type, facility, day], for the whole run plus TLO's 150 days beyond """
        factor = {'all': 1.0, 'none': 0.0}.get(self.availability, scaling)
        self.capacity = np.ceil(self.capacity_data.values.T * factor).astype(int) # [type, facility]
        self.facility_index = {f: i for i, f in enumerate(self.capacity_data.index)}
        n_days = len(sim.t) + 150
        self.free = np.repeat(self.capacity[:, :, None], n_days, axis=2)
        return

    def states(self):
        """ Each person's first and last day in each type of bed (TLO's `hs_next_first_day_in_bed_<type>` and `hs_next_last_day_in_bed_<type>`) """
        return [ss.FloatArr(f'hs_next_{which}_day_in_bed_{t}') for which in ['first', 'last'] for t in self.types]

    def get(self, which, uid):
        return np.array([getattr(self.hs, f'hs_next_{which}_day_in_bed_{t}').raw[uid] for t in self.types])

    def set(self, which, uid, vals):
        for t, v in zip(self.types, vals):
            getattr(self.hs, f'hs_next_{which}_day_in_bed_{t}').raw[uid] = v

    def facility(self, uids):
        """ The index of each person's bed facility: their district's level-3 facility (as TLO) """
        fac = self.hs.facility_ids(uids, '3')
        return np.array([self.facility_index[f] for f in fac])

    def footprint_array(self, footprint):
        return np.array([footprint.get(t, 0) for t in self.types], dtype=int)

    def issue(self, uids, footprint):
        """
        The bed-days each person gets, by type, from what is free from today (TLO's `issue_bed_days_according_to_availability()`),
        one person at a time, each taking their beds at once (as TLO, where each HSI's stay begins before the next is issued)
        """
        uids = ss.uids(uids)
        days = np.broadcast_to(footprint, (len(uids), len(self.types))).copy()
        if not len(uids) or not days.any():
            return days
        today = self.hs.day
        facs = self.facility(uids)
        inpatient = self.hs.hs_is_inpatient[uids]
        for i in np.flatnonzero(days.sum(axis=1)): # A few people a day
            fp = days[i]
            out = np.zeros_like(fp)
            start = today
            held = [] # Days not given in one type, tried in the next
            for t in range(len(self.types)):
                want = list(range(start, start + fp[t])) + held
                start += fp[t]
                want.sort()
                free = self.free[t, facs[i], want] > 0 if want else np.zeros(0, dtype=bool)
                if not free.all():
                    k = np.argmin(free) # The first day without a bed; that and every later day move on
                    free[k:] = False
                    held = [d for d, ok in zip(want, free) if not ok]
                else:
                    held = []
                out[t] = free.sum()
            days[i] = out
            if not inpatient[i] and out.sum(): # Someone already in a bed has their stays combined in impose()
                self.occupy(uids[i], out)
                self.reserved.add(int(uids[i]))
        return days

    def impose(self, uids, days):
        """ Put people in beds for these bed-days (combined with any stay they are in, as TLO) """
        uids = ss.uids(uids)
        rows = days.sum(axis=1) > 0
        uids, days = uids[rows], days[rows]
        if not len(uids):
            return
        inpatient = self.hs.hs_is_inpatient[uids]
        for i, uid in enumerate(uids):
            fp = days[i]
            if int(uid) in self.reserved: # Taken when issued
                self.reserved.discard(int(uid))
                continue
            if inpatient[i]:
                remaining = self.remaining(uid)
                fp = self.combine(fp, remaining)
                self.release(uid)
            self.occupy(uid, fp)
        self.hs.hs_is_inpatient[uids] = True
        return

    def occupy(self, uid, fp):
        today = self.hs.day
        fac = self.facility(ss.uids([uid]))[0]
        first, last = np.full(len(fp), np.nan), np.full(len(fp), np.nan)
        start = today
        for t, n in enumerate(fp):
            if n > 0:
                first[t], last[t] = start, start + n - 1
                self.free[t, fac, start:start + n] -= 1
                start += n
        self.set('first', uid, first)
        self.set('last', uid, last)
        self.stayed.add(int(uid))
        return

    def remaining(self, uid):
        """ The bed-days left in a stay, from today """
        today = self.hs.day
        first, last = self.get('first', uid), self.get('last', uid)
        left = np.where(last >= today, 1 + last - np.fmax(today, first), 0)
        return np.nan_to_num(left).astype(int)

    def release(self, uid):
        """ Free the beds of the rest of a stay (e.g. at death) """
        fac = self.facility(ss.uids([uid]))[0]
        today = self.hs.day
        first, last = self.get('first', uid), self.get('last', uid)
        for t in range(len(self.types)):
            if last[t] >= today:
                self.free[t, fac, int(max(today, first[t])):int(last[t]) + 1] += 1
        self.set('first', uid, np.full(len(self.types), np.nan))
        self.set('last', uid, np.full(len(self.types), np.nan))
        return

    def combine(self, fp1, fp2):
        """ Two stays for one person as one, day by day the higher-priority type of bed (TLO's `combine_footprints_for_same_patient()`) """
        n = max(fp1.sum(), fp2.sum())
        lowest = len(self.types) - 1
        p1, p2 = np.full(n, lowest), np.full(n, lowest)
        p1[:fp1.sum()] = np.repeat(np.arange(len(self.types)), fp1)
        p2[:fp2.sum()] = np.repeat(np.arange(len(self.types)), fp2)
        return np.bincount(np.minimum(p1, p2), minlength=len(self.types))

    def on_death(self, uids):
        for uid in ss.uids(uids)[self.hs.hs_is_inpatient[ss.uids(uids)]]:
            self.release(uid)

    def start_of_day(self):
        """ Who is an in-patient today, and the in-patient days each facility has (TLO's `get_inpatient_appts()`) """
        today = self.hs.day
        if len(self.stayed): # Only those who have been in a bed can be in-patients
            uids = ss.uids(np.fromiter(self.stayed, dtype=np.int64))
            uids = uids[self.hs.sim.people.alive.raw[uids]]
            last = np.column_stack([getattr(self.hs, f'hs_next_last_day_in_bed_{t}')[uids] for t in self.types])
            inpatient = (last >= today).any(axis=1)
            self.hs.hs_is_inpatient[uids] = inpatient
            self.stayed = set(uids[inpatient].tolist())
        occupied = (self.capacity - self.free[:, :, today]).sum(axis=0)
        fac_ids = self.capacity_data.index.values
        return {int(fac_ids[i]): {appt: k * int(occupied[i]) for appt, k in IN_PATIENT_DAY_SUBSEQUENT_DAYS.items()} for i in np.flatnonzero(occupied > 0)}

    def end_of_day(self):
        today = self.hs.day
        fac_ids = self.capacity_data.index.values
        log = logger.isEnabledFor(logging.INFO)
        for t, name in enumerate(self.types):
            if log:
                logger.info(key=f'bed_tracker_{name}', data=dict(zip(fac_ids, self.free[t, :, today])), description=f'Use of bed_type {name}, by day and facility')
            total, free = self.capacity[t].sum(), self.free[t, :, today].sum()
            self.used[name] += total - free
            self.available[name] += total
        return

    def end_of_year(self):
        logger_summary.info(key='BedDays', description='Counts of the bed-days that have been used (by type).', data=dict(self.used))
        logger_summary.info(key='FractionOfBedDaysUsed', description='Fraction of the bed-days available in the last year that were used (by type).',
                            data={t: self.used[t] / n for t, n in self.available.items()})
        self.used, self.available = defaultdict(int), defaultdict(int)


class Equipment:
    """ The chance each facility has each item of equipment, and the items each facility has used """
    def __init__(self, catalogue, availability_data, facilities, availability='default'):
        self.lookup = catalogue.set_index('Item_Description').Item_Code.to_dict()
        self.codes = set(self.lookup.values())
        pkgs = catalogue.Pkg_Name.replace({float('nan'): None}).str.get_dummies(sep=',').set_index(catalogue.Item_Code).astype(bool)
        self.packages = {p.strip(): set(pkgs.index[pkgs[p]]) for p in pkgs.columns}
        self.prob = availability_data.set_index([availability_data.Facility_ID.astype(np.int64), availability_data.Item_Code.astype(np.int64)]).Pr_Available
        self.facilities = facilities
        self.availability = availability
        self.used = defaultdict(set) # Facility ID -> item codes ever used
        self.rng = ss.random(name='equipment')

    def parse(self, items):
        """ Item codes, from codes or descriptions (unknown ones are ignored, as in TLO, which warns) """
        items = [items] if isinstance(items, (str, int)) else items
        return {i if isinstance(i, int) else self.lookup[i] for i in items if (isinstance(i, int) and i in self.codes) or i in self.lookup}

    def from_pkg_names(self, names):
        return set().union(*[self.packages[n] for n in ([names] if isinstance(names, str) else names)])

    def probability_all_available(self, facility_ids, codes):
        if self.availability in ('all', 'none') or not codes:
            return np.full(len(facility_ids), 1.0 if (self.availability != 'none' or not codes) else 0.0)
        table = self.prob.unstack()[sorted(codes)].prod(axis=1)
        return table.reindex(facility_ids).values

    def all_available(self, uids, facility_ids, codes):
        """ Whether each person's facility has all these items (one draw each, as TLO's `is_all_items_available()`) """
        if not codes:
            return np.ones(len(uids), dtype=bool)
        return self.rng.rvs(uids) < self.probability_all_available(facility_ids, codes)

    def record(self, facility_ids, codes):
        for f in np.unique(facility_ids):
            self.used[int(f)] |= set(codes)

    def write_to_log(self):
        from tlo.logging.helpers import get_dataframe_row_as_dict_for_logging
        mfl = self.facilities
        ever = pd.Series({f: str(sorted(self.used.get(f, set()))) for f in mfl.Facility_ID}, name='EquipmentEverUsed')
        out = mfl.merge(ever, left_on='Facility_ID', right_index=True, how='left').drop(columns=['Facility_ID', 'Facility_Name'])
        for i in out.index:
            logger_summary.info(key='EquipmentEverUsed_ByFacilityID', description='For each facility_id (the set of facilities of the same level in a district), the set ofequipment items that are ever used.',
                                data=get_dataframe_row_as_dict_for_logging(out, i))
