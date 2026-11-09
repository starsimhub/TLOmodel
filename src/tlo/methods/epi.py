from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tlo import Date, DateOffset, Module, Parameter, Property, Types, logging
from tlo.events import IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.methods import Metadata
from tlo.methods.hsi_event import HSI_Event
from tlo.util import read_csv_files

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# For each vaccine: (number of doses labelled as "all doses", description of the property for the number of doses
# received, description of the property for whether all doses have been received)
_VACCINES = {
    'bcg': (1, "number of doses of BCG vaccination", "whether all doses have been received of the vaccine bcg"),
    'opv': (4, "number of doses of OPV vaccine received", "whether all doses have been received of the OPV vaccine"),
    'dtp': (3, "number of doses of DTP vaccine received", "whether all doses have been received of the DTP vaccine"),
    'hib': (3, "number of doses of Hib vaccine received", "whether all doses have been received of the Hib vaccine"),
    'hep': (3, "number of doses of HepB vaccine received (infant series)",
            "whether all doses have been received of the HepB vaccine (infant series)"),
    'pneumo': (3, "number of doses of pneumococcal vaccine received",
               "whether all doses have been received of the pneumococcal vaccine"),
    'rota': (2, "number of doses of rotavirus vaccine received",
             "whether all doses have been received of the rotavirus vaccine"),
    'measles': (2, "number of doses of measles vaccine received",
                "whether all doses have been received of the measles vaccine"),
    'rubella': (2, "number of doses of rubella vaccine received",
                "whether all doses have been received of the rubella vaccine"),
    'hpv': (1, "number of doses of hpv vaccine received", "whether all doses have been received of the HPV vaccine"),
    'td': (2, "number of doses of tetanus/diphtheria vaccine received by pregnant women",
           "whether all doses have been received of the tetanus/diphtheria vaccine"),
}


# TODO Vitamin A
class Epi(Module):
    """This is the expanded programme on immunisation module
    it sets up the vaccination schedule for all children from birth
    """

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem'}

    # Declare Metadata
    METADATA = {Metadata.USES_HEALTHSYSTEM}

    PARAMETERS = {
        "baseline_coverage": Parameter(Types.DATA_FRAME, "baseline vaccination coverage (all vaccines)"),
        "vaccine_schedule": Parameter(Types.SERIES, "vaccination schedule applicable from 2018 onwards"),
        "prob_facility_level_for_vaccine": Parameter(Types.LIST,
                                                     "The probability of going to each facility-level (0 / 1a / 1b / 2)"
                                                     " for child having vaccines given through childhood immunisation "
                                                     "schedule. The probabilities must sum to 1.0 ")
    }

    PROPERTIES = {
        # -- Properties for the number of doses received of each vaccine --
        **{f"va_{v}": Property(Types.INT, d) for v, (_, d, _) in _VACCINES.items()},
        # -- Properties to inidcate whether the full number of doses have been received --
        **{f"va_{v}_all_doses": Property(Types.BOOL, d) for v, (_, _, d) in _VACCINES.items()},
    }

    def __init__(self, name=None):
        # NB. Parameters passed to the module can be inserted in the __init__ definition.
        super().__init__(name)

        self.all_doses = dict()
        self.cons_item_codes = dict()  # (will store dict giving item_codes for each vaccine)

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        p = self.parameters
        workbook = read_csv_files(resourcefilepath / 'ResourceFile_EPI_WHO_estimates', files=None)

        self.load_parameters_from_dataframe(workbook["parameters"])

        p["baseline_coverage"] = workbook["WHO_estimates"]
        p["vaccine_schedule"] = workbook["vaccine_schedule"].set_index('vaccine')['date_administration_days']

        # Declare definitions of how many doses is labelled as "all doses"
        self.all_doses.update({v: n for v, (n, _, _) in _VACCINES.items()})

    @staticmethod
    def _reset_properties(df, rows):
        """Set the number of doses of every vaccine to zero (and 'all_doses' to False) for the given rows"""
        df.loc[rows, [f"va_{v}" for v in _VACCINES]] = 0
        df.loc[rows, [f"va_{v}_all_doses" for v in _VACCINES]] = False

    def initialise_population(self, population):
        df = population.props
        p = self.parameters

        # Set default for properties
        self._reset_properties(df, df.is_alive)

        # match up vaccine coverage for each person based on their age (WHO estimates for each year prior to 2010,
        # assuming only <1 yr olds were vaccinated each year); anyone over age 29 will not have matching vaccine
        # coverage estimates, therefore no vaccinations for them
        df_vaccine_baseline = df[['age_years']].loc[df.is_alive].reset_index().merge(
            p["baseline_coverage"],
            left_on=["age_years"],
            right_on=["AgeOn01Jan2010"],
            how="left"
        ).set_index('person')

        # use same random draw value for all vaccines - will induce correlations (good)
        # there are individuals who have high probability of getting all vaccines
        # some individuals will have consistently poor coverage
        random_draw = self.rng.random_sample(len(df_vaccine_baseline))
        # BCG; Polio OPV (all-or-nothing: 3 doses); DTP3; Hep3 & Hib3 (available since 2002); Measles (1 dose only)
        for column, vaccine, doses in (("BCG", "bcg", 1), ("Pol3", "opv", 3), ("DTP3", "dtp", 3),
                                       ("HepB3", "hep", 3), ("Hib3", "hib", 3), ("MCV1", "measles", 1)):
            df.loc[df.is_alive & (random_draw < df_vaccine_baseline[column]), f"va_{vaccine}"] = doses

        # update the 'all_doses' properties for initial population
        for vaccine, max_dose in self.all_doses.items():
            df.loc[df.is_alive, f"va_{vaccine}_all_doses"] = df.loc[df.is_alive, f"va_{vaccine}"] >= max_dose

    def initialise_simulation(self, sim):
        # add an event to log to screen
        sim.schedule_event(EpiLoggingEvent(self), sim.date + DateOffset(years=1))

        # HPV vaccine given from 2018 onwards
        sim.schedule_event(HpvScheduleEvent(self), Date(max(self.sim.date.year, 2018), 1, 1))

        # Look up item codes for consumables
        self.get_item_codes()

        # Check that the values enetered for 'prob_facility_level_for_vaccine' sum to 1.0
        probs = self.parameters['prob_facility_level_for_vaccine']
        assert all(np.isfinite(probs)) and np.isclose(sum(probs), 1.0)

    def choose_facility_level(self):
        """Determine the facility level at which a person will receive their vaccinations"""
        return self.rng.choice(('0', '1a', '1b', '2'), p=self.parameters['prob_facility_level_for_vaccine'])

    def on_birth(self, mother_id, child_id):
        """Initialise our properties for a newborn individual

        birth doses occur within 24 hours of delivery

        2012 data is patchy, no record of Hep vaccine but it was used before 2012
        assume hepB3 coverage in 2012 same as 2011
        same with Hib

        Measles - first dose, only one dose pre-2016 and no rubella
        Measles, rubella - first dose, 2018 onwards

        :param mother_id: the ID for the mother for this child
        :param child_id: the ID for the new child
        """
        # Initialise all the properties that this module looks after:
        self._reset_properties(self.sim.population.props, child_id)

        # ----------------------------------- 2010-2018 -----------------------------------
        vax_date = self.parameters["vaccine_schedule"]

        # each entry is (hsi event class, [days to administration key 1, days to administration key 2, ...]
        vax_schedule = [
            # schedule bcg - now dependent on health system capacity / stocks
            (HSI_BcgVaccine, ['bcg']),
            # OPV doses 2-4 are given during the week 6, 10, 14 penta, pneumo, rota appts
            (HSI_opv, ['opv1', 'opv2', 'opv3', 'opvIpv4']),
            (HSI_PneumoVaccine, ['pneumo1', 'pneumo2', 'pneumo3']),
            (HSI_RotaVaccine, ['rota1', 'rota2']),
            (HSI_DtpHibHepVaccine, ['dtpHibHep1', 'dtpHibHep2', 'dtpHibHep3']),
            (HSI_MeaslesRubellaVaccine, ['MR1', 'MR2'])
        ]

        # choose facility level where child will receive all their childhood vaccinations
        facility_level_for_vaccines = self.choose_facility_level()

        for vax_hsi_event, admin_schedule in vax_schedule:
            for admin_key in admin_schedule:
                # Request the health system to have this vaccination appointment
                self.sim.modules['HealthSystem'].schedule_hsi_event(
                    vax_hsi_event(self, person_id=child_id, facility_level_of_this_hsi=facility_level_for_vaccines),
                    priority=1,
                    topen=self.sim.date + DateOffset(days=vax_date[admin_key]),
                    tclose=None
                )

    def report_daly_values(self):
        """ epi module returns dalys=0 for all persons alive """
        logger.debug(key="debug", data="This is epi reporting my health values")
        df = self.sim.population.props  # shortcut to population properties dataframe
        return pd.Series(index=df.index[df.is_alive], data=0)

    def increment_dose(self, person_id, vaccine):
        df = self.sim.population.props
        df.at[person_id, f"va_{vaccine}"] += 1
        if df.at[person_id, f"va_{vaccine}"] >= self.all_doses[vaccine]:
            df.at[person_id, f"va_{vaccine}_all_doses"] = True

    def get_item_codes(self):
        """Look-up the item-codes for each vaccine and update `self.cons_item_codes`"""
        get_item_code_from_item_name = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        for key, item_name in {
            'bcg': "Syringe, autodisposable, BCG, 0.1 ml, with needle",
            'opv': "Polio vaccine",
            'pentavalent_vaccine': "Pentavalent vaccine (DPT, Hep B, Hib)",
            'rota': "Rotavirus vaccine",
            'pneumo': "Pneumococcal vaccine",
            'measles_and_rubella': "Measles vaccine",
            'hpv': "HPV vaccine",
            'td': "Tetanus toxoid, injection",
        }.items():
            self.cons_item_codes[key] = get_item_code_from_item_name(item_name)
        self.cons_item_codes['syringes'] = [
            get_item_code_from_item_name("Syringe, Autodisable SoloShot IX "),
            get_item_code_from_item_name("Safety box for used syringes/needles, 5 liter")]


# ---------------------------------------------------------------------------------
# Schedule vaccines outside EPI
# ---------------------------------------------------------------------------------

class HpvScheduleEvent(RegularEvent, PopulationScopeEventMixin):
    """ HPV vaccine event - each year sample from 9 year old girls and schedule vaccine
    stagger vaccine administration across the year
    coverage estimates dependent on health system capacity
    average around 85% for 2018
    WHO recommends 2 doses
    schedule doses 1 month apart
    """

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=12))

    def apply(self, population):
        logger.debug(key="debug", data="HpvScheduleEvent selecting eligible 9-yr olds for HPV vaccine")

        df = population.props

        hpv_vax = df.index[df.is_alive & (df.age_years == 9) & (df.sex == "F")]

        # scatter vaccination days across the year
        # todo: HPV vaccine may be offered on scheduled clinic days / weeks - check
        random_day = self.module.rng.randint(365, size=len(hpv_vax))
        scheduled_vax_dates = self.sim.date + pd.to_timedelta(random_day, unit="d")

        for vax_date, person_id in zip(scheduled_vax_dates, hpv_vax):
            logger.debug(key="debug", data=f"HpvScheduleEvent scheduling HPV vaccine for {person_id}")

            event = HSI_HpvVaccine(self.module, person_id=person_id,
                                   facility_level_of_this_hsi=self.module.choose_facility_level())

            # first dose, then second dose four weeks later
            for weeks in (0, 4):
                self.sim.modules["HealthSystem"].schedule_hsi_event(
                    event,
                    priority=2,
                    topen=vax_date + DateOffset(weeks=weeks),
                    tclose=vax_date + DateOffset(weeks=weeks + 2),
                )


# ---------------------------------------------------------------------------------
# Health System Interaction Events
# ---------------------------------------------------------------------------------


class HsiBaseVaccine(HSI_Event, IndividualScopeEventMixin):
    """This is a base class for all vaccination HSI_Events. Handles initialisation and requesting consumables needed
    for the vaccination. For custom behaviour, you can override __init__ in subclasses and implemented your own
    constructors (or inherit directly from HSI_Event)
    unless specified, default facility level is 1a
    unless specified, footprint returned in 1 EPI appt
    if vaccine occurs as part of a treatment package within another appointment, use suppress_footprint=True

    Subclasses declare `_TREATMENT_ID`, the key of the consumable in `cons_item_codes` (`_CONS`), the vaccines for
    which a dose is given (`_VACCINES`) and whether the vaccine is only given if the person has not yet received all
    doses of the (first) vaccine (`_CHECK_ALL_DOSES`).
    """
    _TREATMENT_ID = None
    _CONS = None
    _VACCINES = ()
    _CHECK_ALL_DOSES = False

    def __init__(self, module, person_id, facility_level_of_this_hsi="1a", suppress_footprint=False):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Epi)

        assert isinstance(suppress_footprint, bool)
        self.suppress_footprint = suppress_footprint

        self.TREATMENT_ID = self.treatment_id()
        self.ACCEPTED_FACILITY_LEVEL = facility_level_of_this_hsi

    def treatment_id(self):
        """subclasses should declare `_TREATMENT_ID` (or override this method) to give the TREATMENT_ID"""
        if self._TREATMENT_ID is None:
            raise NotImplementedError
        return self._TREATMENT_ID

    def _get_vaccine_consumables(self):
        return self.get_consumables(item_codes=self.module.cons_item_codes[self._CONS],
                                    optional_item_codes=self.module.cons_item_codes["syringes"])

    def apply(self, person_id, squeeze_factor):
        if self._CHECK_ALL_DOSES and (self.sim.population.props.at[person_id, f"va_{self._VACCINES[0]}"]
                                      >= self.module.all_doses[self._VACCINES[0]]):
            return
        if self._get_vaccine_consumables():
            for vaccine in self._VACCINES:
                self.module.increment_dose(person_id, vaccine)

    @property
    def EXPECTED_APPT_FOOTPRINT(self):
        """Returns the EPI appointment footprint for this person according to the vaccine:
        * tetanus/diphtheria for pregnant women uses 1 EPI appt
        * childhood vaccines can occur in bundles at birth, weeks 6, 10 and 14
        * measles/rubella always given in one appt (`HSI_MeaslesRubellaVaccine`) in months 9, 15
        * hpv given for adolescents uses 1 EPI appt
        * if a vaccine is given at the same time as other vaccines, decrease the EPI footprint to 0.5
        """

        if self.suppress_footprint:
            return self.make_appt_footprint({})

        # these vaccines are always given jointly with other childhood vaccines.
        # NB. If p["vaccine_schedule"] changes, this would need to be updated.
        vaccine_bundle = ['Epi_Childhood_Bcg', 'Epi_Childhood_Opv', 'Epi_Childhood_DtpHibHep', 'Epi_Childhood_Rota',
                          'Epi_Childhood_Pneumo']

        # determine whether this HSI gives a vaccine as part of a vaccine bundle
        # if vaccine is in list of vaccine bundles, return EPI footprint 0.5
        # all other vaccines use 1 full EPI appt
        return self.make_appt_footprint({"EPI": 0.5 if self.treatment_id() in vaccine_bundle else 1})


class HSI_BcgVaccine(HsiBaseVaccine):
    """gives bcg vaccine 24 hours after birth or as soon as possible afterwards"""
    _TREATMENT_ID, _CONS, _VACCINES, _CHECK_ALL_DOSES = "Epi_Childhood_Bcg", "bcg", ("bcg",), True


class HSI_opv(HsiBaseVaccine):
    """gives poliovirus vaccine 24 hours after birth, plus weeks 6, 10, 14 or as soon as possible afterwards"""
    _TREATMENT_ID, _CONS, _VACCINES = "Epi_Childhood_Opv", "opv", ("opv",)


class HSI_DtpHibHepVaccine(HsiBaseVaccine):
    """ gives DTP-Hib_HepB vaccine """
    _TREATMENT_ID, _CONS, _VACCINES = "Epi_Childhood_DtpHibHep", "pentavalent_vaccine", ("dtp", "hib", "hep")


class HSI_RotaVaccine(HsiBaseVaccine):
    """ gives Rotavirus vaccine 6 and 10 weeks after birth """
    # rotavirus - oral vaccine; only 2 doses rotavirus given (week 6 and 10); available from 2012 onwards
    _TREATMENT_ID, _CONS, _VACCINES, _CHECK_ALL_DOSES = "Epi_Childhood_Rota", "rota", ("rota",), True

    def apply(self, person_id, squeeze_factor):
        logger.debug(key="debug", data=f"HSI_RotaVaccine: requesting vaccines for {person_id}")
        super().apply(person_id, squeeze_factor)


class HSI_PneumoVaccine(HsiBaseVaccine):
    """ gives Pneumococcal vaccine 6, 10 and 14 weeks after birth """
    _TREATMENT_ID, _CONS, _VACCINES = "Epi_Childhood_Pneumo", "pneumo", ("pneumo",)


class HSI_MeaslesRubellaVaccine(HsiBaseVaccine):
    """ administers measles+rubella vaccine """
    _TREATMENT_ID, _CONS = "Epi_Childhood_MeaslesRubella", "measles_and_rubella"

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        # give vaccine if first dose or if second dose and after 2016
        if (df.at[person_id, "va_measles"] == 0) or (
                (df.at[person_id, "va_measles"] == 1) and (self.sim.date.year >= 2016)):

            if self._get_vaccine_consumables():
                self.module.increment_dose(person_id, "measles")

                # rubella contained in vaccine from 2018
                if self.sim.date.year >= 2018:
                    self.module.increment_dose(person_id, "rubella")


class HSI_HpvVaccine(HsiBaseVaccine):
    """ gives HPV vaccine to 9 year old girls; recommended 2 doses (WHO) """
    _TREATMENT_ID, _CONS, _VACCINES, _CHECK_ALL_DOSES = "Epi_Adolescent_Hpv", "hpv", ("hpv",), True


class HSI_TdVaccine(HsiBaseVaccine):
    """ gives tetanus/diphtheria vaccine to pregnant women as part of routine antenatal care
    recommended 2+ doses (WHO)
    """
    _TREATMENT_ID, _CONS, _VACCINES = "Epi_Pregnancy_Td", "td", ("td",)


# ---------------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------------


class EpiLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """ output vaccine coverage every year """
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))
        assert isinstance(module, Epi)

    def apply(self, population):
        df = population.props

        def get_coverage(condition, subset):
            total = sum(subset)
            has_condition = sum(condition & subset)
            coverage = has_condition / total * 100 if total else 0
            assert coverage <= 100
            return coverage

        under_ones = df.is_alive & (df.age_years <= 1)

        # the eligible group for coverage estimates will be those from 14 weeks and older
        # younger infants won't have had the three-dose course yet
        from_14_weeks_to_one = df.is_alive & (df.age_years <= 1) & (df.age_exact_years >= 0.27)

        # measles/rubella vaccination coverage in <2 year old children: first dose is at 9 months, second dose is 15
        # months, so check coverage in 15 month -2 year olds
        from_15_months_to_two = df.is_alive & (df.age_exact_years >= 1.25) & (df.age_years <= 2)

        # HPV vaccination coverage in adolescent girls - 1 dose; first dose is at 9 years
        girls_from_ten_to_twelve = df.is_alive & (df.sex == 'F') & (df.age_exact_years >= 10) & (df.age_years <= 12)

        logger.info(
            key="ep_vaccine_coverage",
            data={
                "epNumInfantsUnder1": sum(from_14_weeks_to_one),
                "epBcgCoverage": get_coverage(df.va_bcg, under_ones),
                "epDtp3Coverage": get_coverage(df.va_dtp >= 3, from_14_weeks_to_one),
                "epOpv3Coverage": get_coverage(df.va_opv >= 3, from_14_weeks_to_one),
                "epHib3Coverage": get_coverage(df.va_hib >= 3, from_14_weeks_to_one),
                "epHep3Coverage": get_coverage(df.va_hep >= 3, from_14_weeks_to_one),
                "epPneumo3Coverage": get_coverage(df.va_pneumo >= 3, from_14_weeks_to_one),
                "epRota2Coverage": get_coverage(df.va_rota >= 2, from_14_weeks_to_one),
                "epMeaslesCoverage": get_coverage(df.va_measles >= 1, from_15_months_to_two),
                "epMeasles2Coverage": get_coverage(df.va_measles >= 2, from_15_months_to_two),
                "epRubellaCoverage": get_coverage(df.va_rubella >= 1, from_15_months_to_two),
                "epHpvCoverage": get_coverage(df.va_hpv >= 1, girls_from_ten_to_twelve)
            }
        )
