"""
The Expanded Programme on Immunisation (as TLO's `tlo.methods.epi`): childhood vaccines on a fixed schedule from
birth, HPV for 9-year-old girls from 2018, and the starting coverage of each vaccine by age, from WHO's estimates.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Module, read_pars, resources
from tlo.methods.healthsystem import HSI

__all__ = ['Epi']

logger = logging.getLogger('tlo.methods.epi')

ALL_DOSES = dict(bcg=1, opv=4, dtp=3, hib=3, hep=3, pneumo=3, rota=2, measles=2, rubella=2, hpv=1, td=2)
LEVELS = ['0', '1a', '1b', '2']


class Epi(Module):
    """ Vaccination: doses of each vaccine, and whether each person has had them all """
    INIT_DEPENDENCIES = {'Demography', 'HealthSystem'}

    def __init__(self, name='epi', path=resources, **kwargs):
        super().__init__(name=name)
        d = path / 'ResourceFile_EPI_WHO_estimates'
        self.define_pars(**read_pars(d / 'parameters.csv'))
        self.update_pars(**kwargs)
        who = pd.read_csv(d / 'WHO_estimates.csv')
        self.baseline_coverage = who[who.AgeOn01Jan2010.notnull()].set_index('AgeOn01Jan2010') # By age at the start (years after 2009 have none)
        # TLO adds the days with pandas' DateOffset, which drops a fraction (274.5 days is 274)
        self.schedule_days = pd.read_csv(d / 'vaccine_schedule.csv').set_index('vaccine').date_administration_days.astype(int)
        self.define_states(*[ss.IntArr(f'va_{v}', default=0) for v in ALL_DOSES], *[ss.BoolArr(f'va_{v}_all_doses') for v in ALL_DOSES])
        self.rng_init = ss.random(name='epi_init')
        self.rng_level = ss.choice(a=len(LEVELS), p=self.pars.prob_facility_level_for_vaccine, name='epi_level')
        self.rng_day = ss.randint(0, 365, name='hpv_day')
        self.hsis = {cls.__name__: cls(self) for cls in [HSI_BcgVaccine, HSI_opv, HSI_DtpHibHepVaccine, HSI_RotaVaccine, HSI_PneumoVaccine,
                                                        HSI_MeaslesRubellaVaccine, HSI_HpvVaccine, HSI_TdVaccine]}
        return

    def init_post(self):
        super().init_post()
        hs = self.sim.healthsystem
        code = hs.get_item_code_from_item_name
        self.items = dict(bcg=code('Syringe, autodisposable, BCG, 0.1 ml, with needle'), opv=code('Polio vaccine'),
                          pentavalent_vaccine=code('Pentavalent vaccine (DPT, Hep B, Hib)'), rota=code('Rotavirus vaccine'),
                          pneumo=code('Pneumococcal vaccine'), measles_and_rubella=code('Measles vaccine'), hpv=code('HPV vaccine'),
                          td=code('Tetanus toxoid, injection'),
                          syringes=[code('Syringe, Autodisable SoloShot IX '), code('Safety box for used syringes/needles, 5 liter')])

        uids = self.sim.people.alive.uids # The starting coverage for each person's birth cohort: one draw, so a person with one vaccine is likelier to have the others
        cov = self.baseline_coverage.reindex(self.sim.demography.age_years[uids])
        u = self.rng_init.rvs(uids)
        for col, vaccine, doses in [('BCG', 'bcg', 1), ('Pol3', 'opv', 3), ('DTP3', 'dtp', 3), ('HepB3', 'hep', 3), ('Hib3', 'hib', 3), ('MCV1', 'measles', 1)]:
            self[f'va_{vaccine}'][uids[u < cov[col].values]] = doses
        for vaccine, n in ALL_DOSES.items():
            self[f'va_{vaccine}_all_doses'][uids] = self[f'va_{vaccine}'][uids] >= n
        start = self.sim.t.start.to_pandas()
        self.regular(self.log_coverage, months=12, start=pd.DateOffset(years=1))
        self.regular(self.schedule_hpv, months=12, start=max(pd.Timestamp(2018, 1, 1), pd.Timestamp(start.year, 1, 1)))
        return

    def on_birth(self, mothers, children):
        """ The childhood schedule, all at one facility level drawn for each child """
        level = self.rng_level.rvs(children)
        schedule = [('HSI_BcgVaccine', ['bcg']), ('HSI_opv', ['opv1', 'opv2', 'opv3', 'opvIpv4']), ('HSI_PneumoVaccine', ['pneumo1', 'pneumo2', 'pneumo3']),
                    ('HSI_RotaVaccine', ['rota1', 'rota2']), ('HSI_DtpHibHepVaccine', ['dtpHibHep1', 'dtpHibHep2', 'dtpHibHep3']), ('HSI_MeaslesRubellaVaccine', ['MR1', 'MR2'])]
        hs = self.sim.healthsystem
        for i, lvl in enumerate(LEVELS):
            kids = children[level == i]
            for hsi, doses in schedule:
                for dose in doses:
                    hs.schedule(self.hsis[hsi], kids, topen=self.day + self.schedule_days[dose], priority=1, level=lvl)
        return

    def increment_dose(self, uids, vaccine):
        arr = self[f'va_{vaccine}']
        arr[uids] = arr[uids] + 1
        self[f'va_{vaccine}_all_doses'][uids[arr[uids] >= ALL_DOSES[vaccine]]] = True

    def report_daly_values(self):
        return np.zeros(len(self.sim.people.alive.uids))

    def schedule_hpv(self):
        """ TLO's `HpvScheduleEvent`: an HPV vaccine for each girl aged 9, on a random day this year, and again 4 weeks later """
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        girls = alive[(d.age_years[alive] == 9) & self.sim.people.female[alive]]
        day = self.day + self.rng_day.rvs(girls)
        level = self.rng_level.rvs(girls)
        hs = self.sim.healthsystem
        for i, lvl in enumerate(LEVELS):
            rows = level == i
            for weeks in (0, 4):
                hs.schedule(self.hsis['HSI_HpvVaccine'], girls[rows], topen=day[rows] + 7 * weeks, tclose=day[rows] + 7 * (weeks + 2), priority=2, level=lvl)

    def log_coverage(self):
        """ TLO's `EpiLoggingEvent`: the coverage of each vaccine, in percent, in the age group it is for """
        d = self.sim.demography
        alive = self.sim.people.alive.uids
        years, age = d.age_years[alive], self.sim.people.age[alive]

        def coverage(has, group):
            return has[group].sum() / group.sum() * 100 if group.sum() else 0

        v = {k: self[f'va_{k}'][alive] for k in ALL_DOSES}
        under_one = years <= 1
        infants = under_one & (age >= 0.27)
        toddlers = (age >= 1.25) & (years <= 2)
        girls = self.sim.people.female[alive] & (age >= 10) & (years <= 12)
        logger.info(key='ep_vaccine_coverage', data={
            'epNumInfantsUnder1': int(infants.sum()), 'epBcgCoverage': coverage(v['bcg'] > 0, under_one),
            'epDtp3Coverage': coverage(v['dtp'] >= 3, infants), 'epOpv3Coverage': coverage(v['opv'] >= 3, infants),
            'epHib3Coverage': coverage(v['hib'] >= 3, infants), 'epHep3Coverage': coverage(v['hep'] >= 3, infants),
            'epPneumo3Coverage': coverage(v['pneumo'] >= 3, infants), 'epRota2Coverage': coverage(v['rota'] >= 2, infants),
            'epMeaslesCoverage': coverage(v['measles'] >= 1, toddlers), 'epMeasles2Coverage': coverage(v['measles'] >= 2, toddlers),
            'epRubellaCoverage': coverage(v['rubella'] >= 1, toddlers), 'epHpvCoverage': coverage(v['hpv'] >= 1, girls)})


class HsiBaseVaccine(HSI):
    """ A vaccine: given if its consumables are there (and, for some, if the person still needs a dose) """
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{'EPI': 1}]
    vaccines = [] # The doses it gives
    item = None
    max_check = False # Only if the person has fewer doses than the full course

    def eligible(self, uids):
        if not self.max_check:
            return np.ones(len(uids), dtype=bool)
        v = self.vaccines[0]
        return self.module[f'va_{v}'][uids] < ALL_DOSES[v]

    def apply(self, uids, info):
        ep = self.module
        want = uids[self.eligible(uids)]
        got = want[self.get_consumables(want, item_codes=ep.items[self.item], optional_item_codes=ep.items['syringes'])]
        for v in self.vaccines:
            ep.increment_dose(got, v)


class HSI_BcgVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Childhood_Bcg'
    FOOTPRINTS = [{'EPI': 0.5}] # The childhood bundle shares an appointment
    vaccines, item, max_check = ['bcg'], 'bcg', True


class HSI_opv(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Childhood_Opv'
    FOOTPRINTS = [{'EPI': 0.5}]
    vaccines, item = ['opv'], 'opv'


class HSI_DtpHibHepVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Childhood_DtpHibHep'
    FOOTPRINTS = [{'EPI': 0.5}]
    vaccines, item = ['dtp', 'hib', 'hep'], 'pentavalent_vaccine'


class HSI_RotaVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Childhood_Rota'
    FOOTPRINTS = [{'EPI': 0.5}]
    vaccines, item, max_check = ['rota'], 'rota', True


class HSI_PneumoVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Childhood_Pneumo'
    FOOTPRINTS = [{'EPI': 0.5}]
    vaccines, item = ['pneumo'], 'pneumo'


class HSI_MeaslesRubellaVaccine(HsiBaseVaccine):
    """ Measles (and rubella from 2018); a second dose only from 2016 """
    TREATMENT_ID = 'Epi_Childhood_MeaslesRubella'
    item = 'measles_and_rubella'

    def apply(self, uids, info):
        ep = self.module
        n = ep.va_measles[uids]
        want = uids[(n == 0) | ((n == 1) & (self.module.date.year >= 2016))]
        got = want[self.get_consumables(want, item_codes=ep.items[self.item], optional_item_codes=ep.items['syringes'])]
        ep.increment_dose(got, 'measles')
        if self.module.date.year >= 2018:
            ep.increment_dose(got, 'rubella')


class HSI_HpvVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Adolescent_Hpv'
    vaccines, item, max_check = ['hpv'], 'hpv', True


class HSI_TdVaccine(HsiBaseVaccine):
    TREATMENT_ID = 'Epi_Pregnancy_Td'
    vaccines, item = ['td'], 'td'
