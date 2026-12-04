"""
Equipment in the health system: each facility has each item with a chance; an HSI that declares items before it runs
can only run if they are all there; the items used are recorded by facility.
"""
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import starsim as ss

from tlo import logging
from tlo.logging.helpers import get_dataframe_row_as_dict_for_logging

__all__ = ['Equipment']

logger_summary = logging.getLogger('tlo.methods.healthsystem.summary')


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
        """ Item codes, from codes or descriptions (unknown ones are ignored with a warning, as TLO) """
        items = [items] if isinstance(items, (str, int)) else items
        unknown = [i for i in items if not ((isinstance(i, int) and i in self.codes) or i in self.lookup)]
        for i in unknown:
            warnings.warn(f'Unrecognised item: "{i}".')
        return {i if isinstance(i, int) else self.lookup[i] for i in items if i not in unknown}

    def from_pkg_names(self, names):
        names = [names] if isinstance(names, str) else names
        for n in names:
            if n not in self.packages:
                raise ValueError(f'That Pkg_Name is not in the catalogue: {n=}')
        return set().union(*[self.packages[n] for n in names])

    def probability_all_available(self, facility_ids, codes):
        if self.availability in ('all', 'none') or not codes:
            return np.full(len(facility_ids), 1.0 if (self.availability != 'none' or not codes) else 0.0)
        assert set(codes) <= self.codes, f'At least one item code was unrecognised: {codes=}'
        table = self.prob.unstack()[sorted(codes)].prod(axis=1)
        assert set(facility_ids) <= set(table.index), f'Unrecognised facility ID: {set(facility_ids) - set(table.index)}'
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
        mfl = self.facilities
        ever = pd.Series({f: str(sorted(self.used.get(f, set()))) for f in mfl.Facility_ID}, name='EquipmentEverUsed')
        out = mfl.merge(ever, left_on='Facility_ID', right_index=True, how='left').drop(columns=['Facility_ID', 'Facility_Name'])
        for i in out.index:
            logger_summary.info(key='EquipmentEverUsed_ByFacilityID', description='For each facility_id (the set of facilities of the same level in a district), the set ofequipment items that are ever used.',
                                data=get_dataframe_row_as_dict_for_logging(out, i))
