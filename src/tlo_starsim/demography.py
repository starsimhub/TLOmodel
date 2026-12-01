"""
Demography: the initial population by district, age and sex, ageing, deaths from causes no module represents, and
the record of every death (as TLO's `tlo.methods.demography`).
"""
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from tlo import logging

from .core import AGE_RANGES, DAYS_IN_MONTH, DAYS_IN_YEAR, Cause, DateArr, Module, cause_mappers, read_pars, resources
from .lm import props_of

__all__ = ['Demography', 'AgeUpdate']

logger = logging.getLogger('tlo.methods.demography')
logger_scale_factor = logging.getLogger('tlo.methods.population')
logger_detail = logging.getLogger('tlo.methods.demography.detail')

MAX_AGE = 120


class AgeUpdate(Module):
    """
    TLO's daily `AgeUpdateEvent`. In TLO it runs after the day's regular events (whose places in the queue are older)
    and before care seeking and the health system, so `tlo_starsim.Sim` puts it there.
    """
    PINNED = 1
    def step(self):
        if self.day > 0:
            self.sim.demography.update_ages()


class Demography(Module):
    """
    The population: who is where, how old, and who dies of what

    Args:
        equal_allocation_by_district (bool): give every district the same number of people (as in TLO)
    """
    OPTIONAL_INIT_DEPENDENCIES = {'ImprovedHealthSystemAndCareSeekingScenarioSwitcher'}
    def __init__(self, name='demography', equal_allocation_by_district=False, path=resources, **kwargs):
        super().__init__(name=name)
        self.equal_allocation_by_district = equal_allocation_by_district
        d = path / 'demography'
        self.define_pars(**read_pars(d / 'ResourceFile_Demography_parameters.csv'))
        self.update_pars(**kwargs)
        self.pop_2010 = pd.read_csv(d / 'ResourceFile_Population_2010.csv')
        self.frac_births_male = pd.read_csv(d / 'ResourceFile_Pop_Frac_Births_Male.csv').set_index('Year')['frac_births_male']
        self.mortality = pd.read_csv(d / 'ResourceFile_Pop_DeathRates_Expanded_WPP.csv')
        self.gbd_deaths = pd.read_csv(path / 'gbd' / 'ResourceFile_CausesOfDeath_GBD2019.csv').set_index(['Sex', 'Age_Grp'])

        districts = self.pop_2010[['District_Num', 'District', 'Region']].drop_duplicates().sort_values('District_Num')
        self.districts = districts.District.tolist() # By district number
        self.regions = self.pop_2010.Region.unique().tolist()
        self.region_of_district = np.array([self.regions.index(r) for r in districts.Region])
        self.define_states(
            ss.FloatArr('date_of_birth', label='Date of birth, in days since the start of the sim'),
            ss.FloatArr('date_of_death', label='Date of death, in days since the start of the sim'),
            ss.Arr('cause_of_death', dtype=object, label="The TLO cause of death (set by do_death())"),
            ss.CatArr('sex', ['M', 'F']),
            ss.IntArr('mother_id', default=-10_000_000), # TLO's DEFAULT_MOTHER_ID, for the starting population
            ss.CatArr('district_of_residence', self.districts), # Its code is also the district number
            ss.CatArr('district_num_of_residence', list(range(len(self.districts)))),
            ss.CatArr('region_of_residence', self.regions),
            ss.IntArr('age_years', default=0),
            ss.CatArr('age_range', AGE_RANGES, default=AGE_RANGES[0]),
            ss.IntArr('age_days', default=0),
            ss.FloatArr('ti_other_death', label='Day of a scheduled death from other causes'),
        )
        self.rng_choose = ss.random(name='init_people')
        self.rng_birthday = ss.randint(0, 365, name='birthday')
        self.rng_death = ss.random(name='other_death')
        self.rng_death_day = ss.randint(0, 30, name='other_death_day')
        self.rng_sex = ss.random(name='newborn_sex')
        self.deaths = [] # One dataframe of deaths per day with any, as TLO's 'death' log
        self.population = [] # The yearly counts, as TLO's 'population' log
        return


    def init_post(self):
        super().init_post()
        self.process_causes_of_death()
        self.init_population()
        self.mort_risk = self.other_death_risk()
        self.regular(self.log_population, years=1) # As TLO's initialise_simulation() (its daily age update is AgeUpdate)
        self.regular(self.other_deaths_poll, months=1)
        tlo_mapper, gbd_mapper = cause_mappers(self.causes_of_death)
        logger.info(key='mapper_from_tlo_cause_to_common_label', data=tlo_mapper)
        logger.info(key='mapper_from_gbd_cause_to_common_label', data=gbd_mapper)
        logger.info(key='other_deaths', data=self.other_share.reset_index().to_dict(), description='proportion of all deaths that are represented as OtherDeaths')
        for _logger in (logger, logger_scale_factor):
            _logger.warning(key='scaling_factor', data={'scaling_factor': self.scaling_factor},
                            description='The data-to-model scaling factor (based on the initial population size, used to multiply-up results so that they correspond to the real population size.')
            _logger.warning(key='scaling_factor_district', data={'scaling_factor_district': self.scaling_factor_district()},
                            description='The data-to-model district_level scaling factor (based on the initial population size,used to multiply-up results so that they correspond to the real population size.')
        return

    def process_causes_of_death(self):
        """ The causes of death the modules declare, plus 'Other' for the GBD causes none of them represents """
        gbd = set(self.gbd_deaths.columns)
        self.causes_of_death = {}
        for mod in self.sim.custom.values():
            self.causes_of_death.update(getattr(mod, 'CAUSES_OF_DEATH', {}))
        represented = set().union(*[c.gbd_causes for c in self.causes_of_death.values()])
        self.other_gbd_causes = gbd - represented
        self.causes_of_death['Other'] = Cause('Other', self.other_gbd_causes)
        return

    def init_population(self):
        """ Draw each person's district, sex and age from the 2010 population, as TLO's `initialise_population()` """
        ppl = self.sim.people
        uids = ppl.auids
        pop = self.pop_2010[self.pop_2010.Age <= self.pars.max_age_initial].reset_index(drop=True)
        if self.equal_allocation_by_district:
            pop = pop.assign(Count=pop.Count / pop.groupby('District_Num').Count.transform('sum') * pop.Count.sum() / pop.District_Num.nunique())
        cum = np.cumsum(pop.Count.values / pop.Count.sum())
        rows = np.minimum(np.searchsorted(cum, self.rng_choose.rvs(uids), side='right'), len(pop) - 1)
        chosen = pop.iloc[rows]
        start = self.sim.t.start.to_pandas()
        age = chosen.Age.values
        last_birthday = np.array([(start - pd.DateOffset(years=int(a)) - start).days for a in range(age.max() + 1)])[age]
        dob = last_birthday - self.rng_birthday.rvs(uids)
        self.date_of_birth[uids] = dob
        self.sex[uids] = (chosen.Sex.values == 'F').astype(int)
        ppl.female[uids] = chosen.Sex.values == 'F'
        self.district_of_residence[uids] = chosen.District_Num.values
        self.district_num_of_residence[uids] = chosen.District_Num.values
        self.region_of_residence[uids] = self.region_of_district[chosen.District_Num.values]
        self.update_ages(uids, today=0)
        self.scaling_factor = pop.Count.sum() / len(uids) if not self.equal_allocation_by_district else self.pop_2010.Count.sum() / len(uids)
        return

    def scaling_factor_district(self):
        """ The real population of each district over the model's, at the start """
        model = pd.Series(self.district_of_residence.labels(self.sim.people.alive.uids)).value_counts()
        real = self.pop_2010.groupby('District').Count.sum()
        return (real / model.reindex(real.index)).to_dict()

    def update_ages(self, uids=None, today=None):
        """ Age, as TLO's `AgeUpdateEvent`: exact age from the date of birth, then whole years, ranges and days (for everyone, by default) """
        today = self.day if today is None else today
        if uids is None: # Whole arrays (the dead too, harmlessly): faster than indexing the alive
            n = self.sim.people.uid.len_used
            get = lambda arr: arr.raw[:n]
            def put(arr, vals): arr.raw[:n] = vals
        else:
            get = lambda arr: arr[uids]
            def put(arr, vals): arr[uids] = vals
        days = today - get(self.date_of_birth)
        age = days / DAYS_IN_YEAR
        years = age.astype(np.int64)
        put(self.sim.people.age, age)
        put(self.age_years, years)
        put(self.age_range, np.minimum(years // 5, len(AGE_RANGES) - 1))
        put(self.age_days, days.astype(np.int64))
        return

    def other_death_risk(self):
        """ The monthly chance of dying of a cause no module represents, by 5-year period, sex and age (TLO's `OtherDeathPoll`) """
        months = 1
        risk = self.mortality.assign(prob=lambda x: 1.0 - np.exp(-x.death_rate * months * DAYS_IN_MONTH / DAYS_IN_YEAR))
        self.other_share = self.gbd_deaths[sorted(self.other_gbd_causes)].sum(axis=1)
        share = self.other_share.rename('share').reset_index()
        risk['age_group'] = np.array(AGE_RANGES)[np.minimum(risk.age_years // 5, len(AGE_RANGES) - 1)]
        risk = risk.merge(share, left_on=['sex', 'age_group'], right_on=['Sex', 'Age_Grp'], how='left')
        risk['share'] = risk['share'].ffill()
        risk['prob'] *= risk['share']
        table = {} # (year, sex) -> probability by age in years
        for (year, sex), g in risk.groupby(['fallbackyear', 'sex']):
            arr = np.zeros(MAX_AGE + 1)
            arr[g.age_years.values] = g.prob.values
            table[(year, sex)] = arr
        return table

    def do_death(self, uids, cause):
        """ Kill these people today, of a cause declared by a module (TLO's `do_death()`, for many at once) """
        uids = ss.uids(uids)
        if len(uids):
            self.sim.people.request_death(uids, cause=cause)
        return

    def other_deaths_poll(self):
        """ TLO's `OtherDeathPoll`: deaths from causes no module represents, each on a day in the coming month """
        alive = self.sim.people.alive.uids
        years = self.age_years[alive]
        too_old = alive[years >= MAX_AGE]
        self.do_death(too_old, 'Other')
        rest = alive[years < MAX_AGE]
        year = int(np.floor(self.date.year / 5) * 5)
        prob = np.where(self.sex[rest] == 0, self.mort_risk[(year, 'M')][self.age_years[rest]], self.mort_risk[(year, 'F')][self.age_years[rest]])
        dying = rest[self.rng_death.rvs(rest) < prob]
        when = self.day + self.rng_death_day.rvs(dying)
        self.ti_other_death[dying] = np.fmin(self.ti_other_death[dying], when)
        return

    def step(self):
        """ Today's deaths from other causes (TLO's `InstantaneousDeath` events) """
        self.do_death((self.ti_other_death == self.day).uids, 'Other')
        return

    def log_population(self):
        """ TLO's `DemographyLoggingEvent`: the population by sex, age, and (with Lifestyle) wealth, urban and region """
        alive = self.sim.people.alive.uids
        n_f = int(self.sim.people.female[alive].sum())
        self.population.append(dict(year=self.date.year, total=len(alive), male=len(alive) - n_f, female=n_f))
        logger.info(key='population', data={'total': len(alive), 'male': len(alive) - n_f, 'female': n_f})
        sex = self.sex.labels(alive)
        ls = self.sim.custom.get('lifestyle')
        if ls is not None:
            cat = lambda x, cats: pd.Categorical(x, categories=cats)
            df = pd.DataFrame(dict(sex=cat(sex, self.sex.categories), li_wealth=cat(ls.li_wealth.labels(alive), ls.li_wealth.categories),
                                   li_urban=cat(ls.li_urban[alive], [False, True]), region=cat(self.region_of_residence.labels(alive), self.regions)))
            logger.info(key='population_by_wealth_urban_region', data=df.groupby(['sex', 'li_wealth', 'li_urban', 'region'], observed=False).size().to_dict())
        ranges = self.age_range[alive]
        for s, key in [('M', 'age_range_m'), ('F', 'age_range_f')]:
            counts = np.bincount(ranges[sex == s], minlength=len(AGE_RANGES))
            logger.info(key=key, data=dict(zip(AGE_RANGES, counts)))
        years = self.age_years[alive]
        logger.info(key='num_children', data=dict(enumerate(np.bincount(years[years < 5], minlength=5))))
        logger.info(key='person_years', data=self.person_years_last_year().to_dict())
        return

    def log_deceased(self, uids):
        """ Every property of each person who died (TLO's 'properties_of_deceased_persons') """
        from .lm import props_of
        start = self.sim.t.start.to_pandas()
        cols = {}
        for name, arr in props_of(self.sim).items():
            if not hasattr(arr, 'raw') or arr.raw.ndim != 1 or name.startswith('ti_'): # Not the port's own day counters
                continue
            vals = np.array([str(v) for v in arr.labels(uids)], dtype=object) if isinstance(arr, ss.CatArr) else arr[uids] # As text, so a column keeps one type (unset is 'None')
            if isinstance(arr, DateArr) or ('date' in name and isinstance(arr, ss.FloatArr)): # Days since the start, as dates
                vals = [pd.NaT if np.isnan(v) else start + pd.Timedelta(days=v) for v in vals]
            cols[name] = vals
        for i in range(len(uids)):
            logger_detail.info(key='properties_of_deceased_persons', data={k: v[i] for k, v in cols.items()},
                               description='values of all properties at the time of death for deceased persons')

    def person_years_last_year(self, mask=None):
        """
        Person-years lived in the past year by sex and single year of age (TLO's `calc_py_lived_in_last_year()`)

        Args:
            mask (array): optionally, only these people (a boolean array over every UID ever)
        """
        n = self.sim.people.uid.len_used
        dob, dod = self.date_of_birth.raw[:n], self.date_of_death.raw[:n]
        year_ago = self.day - (self.date.to_pandas() - (self.date.to_pandas() - pd.DateOffset(years=1))).days
        alive = self.sim.people.alive.raw[:n]
        keep = alive | (dod > year_ago)
        if mask is not None:
            keep &= np.asarray(mask)[:n]
        end = (np.where(alive, self.day, dod) - dob)[keep] / DAYS_IN_YEAR # TLO's age_exact_years: frozen at death
        start = (year_ago - dob[keep]) / DAYS_IN_YEAR
        y_end = end.astype(np.int64)
        y_start = np.floor(start).astype(np.int64)
        in_start = y_end - start
        in_end = end - y_end
        same = y_end == y_start
        in_start[same] = (end - start)[same]
        in_end[same] = 0
        born = start < 0
        in_start[born] = 0
        y_start[born] = 0
        sex = self.sex.labels(ss.uids(np.flatnonzero(keep)))
        py = pd.DataFrame(0.0, index=pd.Index(range(MAX_AGE + 1), name='age_years'), columns=['M', 'F'])
        for s in ['M', 'F']:
            m = sex == s
            py[s] += pd.Series(in_start[m]).groupby(y_start[m]).sum().reindex(py.index, fill_value=0).values
            py[s] += pd.Series(in_end[m]).groupby(y_end[m]).sum().reindex(py.index, fill_value=0).values
        return py

    def update_results(self):
        """ Record today's deaths, once each has its cause (Starsim tells the modules: see their on_death()) """
        super().update_results()
        ppl = self.sim.people
        dying = ppl.dying()
        if not len(dying):
            return
        causes = np.array(ppl.causes, dtype=object)[ppl.cause_of_death[dying]]
        self.date_of_death[dying] = self.day
        self.cause_of_death[dying] = causes
        self.deaths.append((self.date, dying, self.age_years[dying], self.sex[dying], causes))
        if logger.isEnabledFor(logging.INFO): # One entry per death, as TLO
            ls = self.sim.custom.get('lifestyle')
            wealth = ls.li_wealth.labels(dying) if ls is not None else np.full(len(dying), -99)
            props = props_of(self.sim) # Pregnancy is SimplifiedBirths' or the maternal modules'
            pregnant = props['is_pregnant'][dying] if 'is_pregnant' in props else None
            sexes = self.sex.labels(dying)
            ages = self.age_years[dying]
            for i, uid in enumerate(dying):
                data = dict(age=ages[i], sex=sexes[i], cause=causes[i], label=self.causes_of_death[causes[i]].label, person_id=uid, li_wealth=wealth[i])
                if pregnant is not None:
                    data['pregnancy'] = pregnant[i]
                logger.info(key='death', data=data)
            if logger_detail.isEnabledFor(logging.INFO):
                self.log_deceased(dying)
        return

    def on_birth(self, mothers, children):
        """ A newborn's sex, and the district of their mother (as TLO) """
        p_male = self.frac_births_male[self.date.year]
        female = self.rng_sex.rvs(children) >= p_male
        self.sex[children] = female.astype(int)
        self.sim.people.female[children] = female
        self.date_of_birth[children] = self.day
        self.mother_id[children] = mothers
        self.district_of_residence[children] = self.district_of_residence[mothers]
        self.district_num_of_residence[children] = self.district_num_of_residence[mothers]
        self.region_of_residence[children] = self.region_of_residence[mothers]
        self.update_ages(children)
        if logger.isEnabledFor(logging.INFO): # One entry per birth, as TLO
            props = props_of(self.sim)
            preg = props['date_of_last_pregnancy'][mothers] if 'date_of_last_pregnancy' in props else np.full(len(mothers), np.nan)
            mother_age = self.age_years[mothers]
            ids = self.mother_id[children] # Negative for a direct birth, as TLO
            unknown = np.isnan(preg) | (ids < 0)
            at_preg = np.where(unknown, -1, np.trunc(np.where(unknown, 0, preg - self.date_of_birth[mothers]) / DAYS_IN_YEAR)).astype(int)
            for m, c, a, ap in zip(ids, children, mother_age, at_preg):
                logger.info(key='on_birth', data={'mother': m, 'child': c, 'mother_age': a, 'mother_age_at_pregnancy': ap})
        return

    def deaths_df(self):
        """ Every death, as TLO's 'death' log """
        cols = ['date', 'age', 'sex', 'cause', 'label', 'person_id']
        if not self.deaths:
            return pd.DataFrame(columns=cols)
        rows = [pd.DataFrame(dict(date=date, age=age, sex=np.array(self.sex.categories)[sex], cause=causes, person_id=uids)) for date, uids, age, sex, causes in self.deaths]
        df = pd.concat(rows, ignore_index=True)
        df['label'] = df.cause.map({c: v.label for c, v in self.causes_of_death.items()})
        return df[cols]
