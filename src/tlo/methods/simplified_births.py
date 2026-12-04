"""
SimplifiedBirths: births at WPP's age-specific fertility rates, every pregnancy ending in a birth 9 months later, in
place of Contraception, Labour, PregnancySupervisor, PostnatalSupervisor and NewbornOutcomes (as TLO's
`tlo.methods.simplified_births`).
"""
import numpy as np
import pandas as pd
import starsim as ss

from tlo.core import AGE_RANGES, Module, read_pars, resources

__all__ = ['SimplifiedBirths']

BREASTFEEDING = ['none', 'non_exclusive', 'exclusive']


def monthly_asfr(asfr):
    """ The chance of a pregnancy in a month, by year and age range (TLO's `get_medium_variant_asfr_from_wpp_resourcefile()`) """
    asfr = asfr[asfr.Variant.isin(['WPP_Estimates', 'WPP_Medium variant'])]
    period = asfr.Period.str.split('-', expand=True).astype(int)
    prob = 1 - (1 - asfr.asfr) ** (1 / 12) # TLO bug (kept to match TLO): reads WPP's rate as an annual probability; fix: 1 - exp(-rate / 12)
    table = {}
    for year in range(period[0].min(), period[1].max() + 1):
        rows = (period[0] <= year) & (year <= period[1])
        by_age = dict(zip(asfr.Age_Grp[rows], prob[rows]))
        table[year] = np.array([by_age.get(a, 0.0) for a in AGE_RANGES]) # By age range code
    return table


class SimplifiedBirths(Module):
    """
    Pregnancies, deliveries and births, plus mock properties of the modules this replaces

    Every month, women who aren't pregnant become pregnant at their age group's fertility rate, and those due deliver.
    """
    INIT_DEPENDENCIES = {'Demography'}
    ALTERNATIVE_TO = {'Contraception', 'Labour', 'NewbornOutcomes', 'PostnatalSupervisor', 'PregnancySupervisor'}
    def __init__(self, name='simplifiedbirths', path=resources, force_one_birth_for_one_death=False, **kwargs):
        super().__init__(name=name)
        self.force_one_birth_for_one_death = force_one_birth_for_one_death # Rather than births at WPP's fertility rates
        self.last_poll = 0
        newborn = read_pars(path / 'ResourceFile_NewbornOutcomes' / 'parameter_values.csv')
        self.define_pars(months_between_pregnancy_and_delivery=9, prob_breastfeeding_type=newborn['prob_breastfeeding_type'][0])
        self.update_pars(**kwargs)
        self.asfr = monthly_asfr(pd.read_csv(path / 'demography' / 'ResourceFile_ASFR_WPP.csv'))
        self.define_states(
            ss.FloatArr('si_date_of_last_delivery', label='Day of the latest delivery (maybe in the future)'),
            ss.CatArr('si_breastfeeding_status_6mo_to_23mo', BREASTFEEDING, default='none'),
            ss.BoolArr('is_pregnant'),
            ss.FloatArr('date_of_last_pregnancy'),
            ss.CatArr('nb_low_birth_weight_status', ['extremely_low_birth_weight', 'very_low_birth_weight', 'low_birth_weight',
                                                  'normal_birth_weight', 'macrosomia'], default='normal_birth_weight'),
            ss.CatArr('nb_size_for_gestational_age', ['small_for_gestational_age', 'average_for_gestational_age', 'large_for_gestational_age'],
                   default='average_for_gestational_age'),
            ss.BoolArr('nb_late_preterm'),
            ss.BoolArr('nb_early_preterm'),
            ss.CatArr('nb_breastfeeding_status', BREASTFEEDING, default='none'),
        )
        self.rng_pregnancy = ss.random(name='pregnancy')
        self.rng_breastfeeding = ss.choice(a=len(BREASTFEEDING), p=self.pars.prob_breastfeeding_type, name='breastfeeding')
        self.rng_breastfeeding_later = ss.random(name='breastfeeding_6mo_to_23mo')
        self.births_by_year = {}
        return

    def init_post(self):
        super().init_post()
        self.regular(self.poll, months=1)
        return

    def poll(self):
        """ TLO's SimplifiedBirthsPoll: new pregnancies, deliveries, and breastfeeding """
        ppl = self.sim.people
        alive = ppl.alive.uids
        female = ppl.female[alive]

        # New pregnancies
        women = alive[female & ~self.is_pregnant[alive]]
        if self.force_one_birth_for_one_death:
            dem = self.sim.demography
            women = women[(dem.age_years[women] >= 15) & (dem.age_years[women] < 35)]
            died = dem.date_of_death.raw[:ppl.uid.len_used]
            n = int(((died >= self.last_poll) & (died < self.day)).sum())
            pregnant = women[np.argsort(self.rng_pregnancy.rvs(women))[:n]] # As many women, at random, as deaths since the last poll
            self.last_poll = self.day
        else:
            prob = self.asfr[self.date.year][self.sim.demography.age_range[women]]
            pregnant = women[self.rng_pregnancy.rvs(women) < prob]
        self.is_pregnant[pregnant] = True
        self.date_of_last_pregnancy[pregnant] = self.day
        self.si_date_of_last_delivery[pregnant] = self.days_from_now(months=self.pars.months_between_pregnancy_and_delivery)

        # Deliveries
        due = alive[female & self.is_pregnant[alive] & (self.si_date_of_last_delivery[alive] <= self.day)]
        self.is_pregnant[due] = False
        self.sim.do_births(due)
        self.births_by_year[self.date.year] = self.births_by_year.get(self.date.year, 0) + len(due)

        # Breastfeeding: as set at birth for ages 6-23 months, then none
        age = ppl.age[alive]
        aged_6mo_to_23mo = alive[(age >= 0.5) & (age < 2)]
        self.nb_breastfeeding_status[aged_6mo_to_23mo] = self.si_breastfeeding_status_6mo_to_23mo[aged_6mo_to_23mo]
        self.nb_breastfeeding_status[alive[age >= 2]] = 'none'
        return

    def on_birth(self, mothers, children):
        """ Breastfeeding at birth, and for 6-23 months: none if none at first, otherwise none or non-exclusive equally """
        initial = self.rng_breastfeeding.rvs(children)
        self.nb_breastfeeding_status[children] = initial
        self.si_breastfeeding_status_6mo_to_23mo[children] = np.where((initial > 0) & (self.rng_breastfeeding_later.rvs(children) >= 0.5), 1, 0)
        return
