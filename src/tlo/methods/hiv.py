"""
The HIV Module
Overview:
HIV infection ---> AIDS onset Event (defined by the presence of AIDS symptoms) --> AIDS Death Event
Testing is spontaneously taken-up and can lead to accessing intervention services (ART, VMMC, PrEP).
AIDS symptoms can also lead to care-seeking and there is routine testing for HIV at all non-emergency Generic HSI
 events.
Persons can be on ART -
    - with viral suppression: when the person with not develop AIDS, or if they have already, it is relieved and they
        will not die of AIDS; and the person is not infectious
    - without viral suppression: when there is no benefit in avoiding AIDS and infectiousness is unchanged.
Maintenance on ART and PrEP is re-assessed at periodic 'Decision Events', at which it is determined if the person
  will attend the "next" HSI for continuation of the service; and if not, they are removed from that service and "stop
  treatment". If a stock-out or non-availability of health system resources prevent treatment continuation, the person
  "stops treatment". Stopping treatment leads to a new AIDS Event being scheduled. Persons can restart treatment. If a
  person has developed AIDS, starts treatment and then defaults from treatment, their 'original' AIDS Death Event will
  still occur.
If PrEP is not available due to limitations in the HealthSystem, the person defaults to not being on PrEP.
# Things to note:
    * Need to incorporate testing for HIV at first ANC appointment (as it does in generic HSI)
    * Need to incorporate testing for infants born to HIV-positive mothers (currently done in on_birth here).
    * Need to incorporate cotrim for infants born to HIV-positive mothers (not done here)
    * Cotrimoxazole is not included - either in effect of consumption of the drug (because the effect is not known).
    * Calibration has not been done: most things look OK - except HIV-AIDS deaths
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import pandas as pd

from tlo import DAYS_IN_YEAR, Date, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import (
    flatten_multi_index_series_into_dict_for_logging,
    get_counts_by_sex_and_age_group,
)
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata, demography, tb
from tlo.methods.causes import Cause
from tlo.methods.dxmanager import DxTest
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import create_age_range_lookup, read_csv_files, get_person_properties

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Default values of the properties for persons at initialisation and at birth
_PROPERTY_DEFAULTS = {
    # --- Current status
    "hv_inf": False, "hv_art": "not", "hv_on_cotrimoxazole": False, "hv_is_on_prep_oral": False,
    "hv_is_on_prep_inj": False, "hv_behaviour_change": False, "hv_diagnosed": False, "hv_number_tests": 0,
    "hv_arv_dispensing_interval": np.nan,
    # --- Dates on which things have happened
    "hv_date_inf": pd.NaT, "hv_last_test_date": pd.NaT, "hv_date_treated": pd.NaT, "hv_date_last_ART": pd.NaT,
    # --- Counters
    "hv_VMMC_in_last_year": False, "hv_days_on_oral_prep_AGYW": 0, "hv_days_on_oral_prep_FSW": 0,
    "hv_days_on_inj_prep_AGYW": 0, "hv_days_on_inj_prep_FSW": 0,
}

# Age-groups (labels in parameter names) for the Weibull parameters describing time from infection to death
_WEIBULL_AGE_GROUPS = {"1519": (5, 19), "2024": (20, 24), "2529": (25, 29), "3034": (30, 34), "3539": (35, 39),
                       "4044": (40, 44), "4549": (45, 49)}


def _schedule_hsi(hsi_event, priority=0, topen=None, tclose=None):
    """Schedule an HSI event with the HealthSystem; by default, with priority 0 and opening today."""
    sim = hsi_event.sim
    sim.modules["HealthSystem"].schedule_hsi_event(
        hsi_event, priority=priority, topen=sim.date if topen is None else topen, tclose=tclose)


class Hiv(Module, GenericFirstAppointmentsMixin):
    """
    The HIV Disease Module
    """

    def __init__(self, name=None, run_with_checks=False):
        super().__init__(name)

        assert isinstance(run_with_checks, bool)
        self.run_with_checks = run_with_checks

        self.stored_test_numbers = []  # create empty list for storing hiv test numbers
        self.stored_tdf_numbers = 0  # create container for storing numbers of tdf tests
        self.stored_selftest_numbers = 0  # create container for storing numbers of hiv self tests

        # hiv outputs needed for calibration
        keys = ["date", "hiv_prev_adult_1549", "hiv_adult_inc_1549", "hiv_prev_child", "population"]
        # initialise empty dict with set keys
        self.hiv_outputs = {k: [] for k in keys}

        self.daly_wts = dict()
        self.lm = dict()
        self.item_codes_for_consumables_required = dict()
        # create dict of years (keys) where VL testing is available (values=True / False)
        self.vl_testing_available_by_year: dict[int, bool] = {}

    INIT_DEPENDENCIES = {"Demography", "HealthSystem", "Lifestyle", "SymptomManager"}

    OPTIONAL_INIT_DEPENDENCIES = {"HealthBurden"}

    ADDITIONAL_DEPENDENCIES = {'Tb', 'NewbornOutcomes'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        "AIDS_non_TB": Cause(gbd_causes="HIV/AIDS", label="AIDS"),
        "AIDS_TB": Cause(gbd_causes="HIV/AIDS", label="AIDS"),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        "HIV": Cause(gbd_causes="HIV/AIDS", label="AIDS"),
    }

    PROPERTIES = {
        # --- Core Properties
        "hv_inf": Property(
            Types.BOOL,
            "Is person currently infected with HIV (NB. AIDS status is determined by presence of the AIDS Symptom.",
        ),
        "hv_art": Property(
            Types.CATEGORICAL,
            "ART status of person, whether on ART or not; and whether viral load is suppressed or not if on ART.",
            categories=["not", "on_VL_suppressed", "on_not_VL_suppressed"],
        ),
        "hv_on_cotrimoxazole": Property(
            Types.BOOL,
            "Whether the person is currently taking and receiving a malaria-protective effect from cotrimoxazole",
        ),
        "hv_is_on_prep_oral": Property(
            Types.BOOL,
            "Whether the person is currently taking and receiving a protective effect from oral Pre-Exposure "
            "Prophylaxis",
        ),
        "hv_is_on_prep_inj": Property(
            Types.BOOL,
            "Whether the person is currently taking and receiving a protective effect from injectable Pre-Exposure "
            "Prophylaxis",
        ),
        "hv_behaviour_change": Property(
            Types.BOOL,
            "Has this person been exposed to HIV prevention counselling following a negative HIV test result",
        ),
        "hv_diagnosed": Property(Types.BOOL, "Knows that they are HIV+: i.e. is HIV+ and tested as HIV+"),
        "hv_number_tests": Property(Types.INT, "Number of HIV tests ever taken"),
        "hv_arv_dispensing_interval": Property(Types.REAL, "Number of months of ARVs dispensed in current prescription"),
        # --- Dates on which things have happened:
        "hv_last_test_date": Property(Types.DATE, "Date of last HIV test"),
        "hv_date_inf": Property(Types.DATE, "Date infected with HIV"),
        "hv_date_treated": Property(Types.DATE, "date hiv treatment started"),
        "hv_date_last_ART": Property(Types.DATE, "date of last ART dispensation"),
        # --- Counters for logging:
        "hv_VMMC_in_last_year": Property(Types.BOOL, "whether VMMC was performed in the last year"),
        "hv_days_on_oral_prep_AGYW": Property(Types.INT,
                                              "number of days spent on oral prep per logger time interval for AGYW"),
        "hv_days_on_oral_prep_FSW": Property(Types.INT,
                                             "number of days spent on oral prep per logger time interval for FSW"),
        "hv_days_on_inj_prep_AGYW": Property(Types.INT,
                                             "number of days spent on inj prep per logger time interval for AGYW"),
        "hv_days_on_inj_prep_FSW": Property(Types.INT,
                                            "number of days spent on inj prep per logger time interval for FSW"),
    }

    PARAMETERS = {
        # Baseline characteristics
        "time_inf": Parameter(Types.DATA_FRAME, "prob of time since infection for baseline adult pop"),
        "art_coverage": Parameter(Types.DATA_FRAME, "coverage of ART at baseline"),
        "treatment_cascade": Parameter(Types.DATA_FRAME, "spectrum estimates of treatment cascade"),
        # Natural history - transmission - overall rates
        "beta": Parameter(Types.REAL, "Transmission rate"),
        "unaids_prevalence_adjustment_factor": Parameter(
            Types.REAL, "adjustment for baseline age-specific prevalence values to give correct population prevalence"),
        "prob_mtct_untreated": Parameter(Types.REAL, "Probability of mother to child transmission"),
        "prob_mtct_treated": Parameter(Types.REAL, "Probability of mother to child transmission, mother on ART"),
        "prob_mtct_incident_preg": Parameter(
            Types.REAL, "Probability of mother to child transmission, mother infected during pregnancy"),
        "monthly_prob_mtct_bf_untreated": Parameter(
            Types.REAL, "Probability of mother to child transmission during breastfeeding"),
        "monthly_prob_mtct_bf_treated": Parameter(
            Types.REAL, "Probability of mother to child transmission, mother infected during breastfeeding"),
        # Natural history - transmission - relative risk of HIV acquisition (non-intervention)
        "rr_fsw": Parameter(Types.REAL, "Relative risk of HIV with female sex work"),
        "rr_circumcision": Parameter(Types.REAL, "Relative risk of HIV with circumcision"),
        "rr_rural": Parameter(Types.REAL, "Relative risk of HIV in rural location"),
        "rr_windex_poorer": Parameter(Types.REAL, "Relative risk of HIV with wealth level poorer"),
        "rr_windex_middle": Parameter(Types.REAL, "Relative risk of HIV with wealth level middle"),
        "rr_windex_richer": Parameter(Types.REAL, "Relative risk of HIV with wealth level richer"),
        "rr_windex_richest": Parameter(Types.REAL, "Relative risk of HIV with wealth level richest"),
        "rr_sex_f": Parameter(Types.REAL, "Relative risk of HIV if female"),
        "rr_edlevel_primary": Parameter(Types.REAL, "Relative risk of HIV with primary education"),
        "rr_edlevel_secondary": Parameter(Types.REAL, "Relative risk of HIV with secondary education"),
        "rr_edlevel_higher": Parameter(Types.REAL, "Relative risk of HIV with higher education"),
        "rr_schisto": Parameter(Types.REAL, "Relative risk of HIV with high intensity S. haematobium infection"),
        # Natural history - transmission - relative risk of HIV acquisition (interventions)
        "rr_behaviour_change": Parameter(Types.REAL, "Relative risk of HIV with behaviour modification"),
        "proportion_reduction_in_risk_of_hiv_aq_if_on_oral_prep": Parameter(
            Types.REAL,
            "Proportion reduction in risk of HIV acquisition if on oral PrEP. 0 for no efficacy; 1.0 for perfect "
            "efficacy."),
        "proportion_reduction_in_risk_of_hiv_aq_if_on_inj_prep": Parameter(
            Types.REAL,
            "Proportion reduction in risk of HIV acquisition if on inj PrEP. 0 for no efficacy; 1.0 for perfect "
            "efficacy."),
        # Natural history - survival (adults)
        "min_months_between_aids_and_death": Parameter(
            Types.INT, "Minimum number of months for the time between AIDS and AIDS Death"),
        "mean_months_between_aids_and_death": Parameter(
            Types.REAL, "Mean number of months (distributed exponentially) for the time between AIDS and AIDS Death"),
        "mean_months_between_aids_and_death_infant": Parameter(
            Types.REAL, "Mean number of months for the time between AIDS and AIDS Death for infants"),
        **{
            f"infection_to_death_weibull_{kind}_{age_group}": Parameter(
                Types.REAL,
                f"{kind.capitalize()} parameter for Weibull describing time between infection and death for "
                f"{age_group[:2]}-{age_group[2:]} yo (units: years)")
            for kind in ("shape", "scale") for age_group in _WEIBULL_AGE_GROUPS
        },
        "art_default_to_aids_mean_years": Parameter(
            Types.REAL,
            "Mean years between when a person (any change) stops being on treatment to when AIDS is onset (if the "
            "absence of resuming treatment)."),
        "prop_delayed_aids_onset": Parameter(
            Types.REAL, "Proportion of PLHIV that will have delayed AIDS onset to compensate for AIDS-TB"),
        # Natural history - survival (children)
        "mean_survival_for_infants_infected_prior_to_birth": Parameter(
            Types.REAL, "Exponential rate parameter for mortality in infants who are infected before birth"),
        "infection_to_death_infant_infection_after_birth_weibull_scale": Parameter(
            Types.REAL, "Weibull scale parameter for mortality in infants who are infected after birth"),
        "infection_to_death_infant_infection_after_birth_weibull_shape": Parameter(
            Types.REAL, "Weibull shape parameter for mortality in infants who are infected after birth"),
        # Uptake of Interventions
        "hiv_testing_rates": Parameter(Types.DATA_FRAME, "annual rates of testing for children and adults"),
        "rr_test_hiv_positive": Parameter(Types.REAL, "relative likelihood of having HIV test for people with HIV"),
        "hiv_testing_rate_adjustment": Parameter(
            Types.REAL, "adjustment to current testing rates to account for multiple routes into HIV testing"),
        "prob_hiv_test_at_anc_or_delivery": Parameter(
            Types.REAL, "probability of a women having hiv test at anc or following delivery"),
        "prob_hiv_test_for_newborn_infant": Parameter(
            Types.REAL, "probability of a newborn infant having HIV test pre-discharge"),
        "prob_start_art_or_vs": Parameter(
            Types.REAL,
            "Probability that a person will start treatment and be virally suppressed following testing, from 2016 "
            "inputs reduced viral suppression rates to account for viral load testing effect"),
        "prob_behav_chg_after_hiv_test": Parameter(
            Types.REAL, "Probability that a person will change risk behaviours, if HIV-negative, following testing"),
        "prob_prep_for_fsw_after_hiv_test": Parameter(
            Types.REAL, "Probability that a FSW will start PrEP, if HIV-negative, following testing"),
        "prob_prep_for_agyw": Parameter(Types.REAL, "Probability that adolescent girls / young women will start PrEP"),
        "prob_circ_after_hiv_test": Parameter(
            Types.REAL, "Probability that a male will be circumcised, if HIV-negative, following testing"),
        "increase_in_prob_circ_2019": Parameter(
            Types.REAL,
            "increase in probability that a male will be circumcised, if HIV-negative, following testingfrom 2019 "
            "onwards"),
        "prob_circ_for_child_before_2020": Parameter(
            Types.REAL, "Probability that a male aging <15 yrs will be circumcised before year 2020"),
        "prob_circ_for_child_from_2020": Parameter(
            Types.REAL,
            "Probability that a male aging <15 yrs will be circumcised from year 2020, which is different from before "
            "2020 as children vmmc policy/fund/cases has changed, according to PEPFAR 2020 Country Operational Plan "
            "and DHIS2 data"),
        "probability_of_being_retained_on_prep_every_3_months": Parameter(
            Types.REAL,
            "Probability that someone who has initiated on prep will attend an appointment and be on prep for the "
            "next 3 months, until the next appointment."),
        "probability_of_being_retained_on_art_every_3_months": Parameter(
            Types.REAL,
            "Probability that someone who has initiated on treatment will attend an appointment and be on treatment "
            "for next 3 months, until the next appointment."),
        "probability_of_seeking_further_art_appointment_if_drug_not_available": Parameter(
            Types.REAL,
            "Probability that a person who 'should' be on art will seek another appointment (the following day and "
            "try for each of the next 7 days) if drugs were not available."),
        "probability_of_seeking_further_art_appointment_if_appointment_not_available": Parameter(
            Types.REAL,
            "Probability that a person who 'should' be on art will seek another appointment if the health-system has "
            "not been able to provide them with an appointment"),
        "prep_start_year": Parameter(Types.REAL, "Year from which PrEP is available"),
        "ART_age_cutoff_young_child": Parameter(Types.INT, "Age cutoff for ART regimen for young children"),
        "ART_age_cutoff_older_child": Parameter(Types.INT, "Age cutoff for ART regimen for older children"),
        "rel_probability_art_baseline_aids": Parameter(
            Types.REAL, "relative probability of person with HIV infection over 10 years being on ART at baseline"),
        "aids_tb_death_rate_with_tb_treatment": Parameter(
            Types.REAL, "probability of death if aids and tb, person on treatment for tb"),
        "aids_tb_death_rate_no_tb_treatment": Parameter(
            Types.REAL, "probability of death if aids and tb, person not on treatment for tb"),
        "hiv_healthseekingbehaviour_cap": Parameter(Types.INT, "number of repeat visits assumed for healthcare services"),
        "initial_dispensation_period_months": Parameter(
            Types.INT, "length of prescription for ARVs in months for prescriptions pre-2021"),
        "dispensation_period_months": Parameter(
            Types.DATA_FRAME, "prescription length probabilities for ARVs in months, varies by age/sex/year"),
        "dispensation_min_days": Parameter(Types.REAL, "Minimum days to attain ARV dispensation"),
        "length_of_inpatient_stay_if_terminal": Parameter(
            Types.LIST,
            "length in days of inpatient stay for end-of-life HIV patients: list has two elements [low-bound-inclusive,"
            " high-bound-exclusive]"),
        "aids_death_beddays_default": Parameter(Types.INT, "Default number of bed days for end-of-life AIDS care"),
        # ------------------ scale-up parameters for scenario analysis ------------------ #
        "type_of_scaleup": Parameter(
            Types.STRING,
            "argument to determine type scale-up of program which will be implemented, can be 'none', 'target' or "
            "'max'"),
        "scaleup_start_year": Parameter(
            Types.INT, "the year when the scale-up starts (it will occur on 1st January of that year)"),
        "scaleup_parameters": Parameter(Types.DATA_FRAME, "the parameters and values changed in scenario analysis"),
        # ------------------ program-related parameters ------------------ #
        "interval_for_viral_load_measurement_months": Parameter(
            Types.REAL, " the interval for viral load monitoring in months"),
        "annual_rate_selftest": Parameter(Types.REAL, "the annual rate of having an HIV self-test for those not on ART"),
        "selftest_start_year": Parameter(Types.REAL, "the year in which HIV self-tests become available"),
        "selftest_available": Parameter(
            Types.BOOL, "whether self-tests for HIV are available from the scale-up start date"),
        "young_adult_vls_factor": Parameter(
            Types.REAL,
            "adjustment factor for viral load suppression probability for young adults compared to older adults"),
        "proportion_young_adult_on_art": Parameter(Types.REAL, "proportion of adults on ART who are aged 15-29"),
        "prob_receive_viral_load_test_result": Parameter(
            Types.REAL, "the probability of receiving viral load test result"),
        "sensitivity_viral_load_test": Parameter(Types.REAL, "sensitivity of a viral load test"),
        "prob_of_viral_suppression_following_VL_test": Parameter(
            Types.REAL, "the probability of viral suppression following a viral load test"),
        "viral_load_testing_start_year": Parameter(
            Types.INT, "the year when the viral load testing starts (it will occur on 1st January of that year"),
        "delay_from_viral_load_to_result_months_min": Parameter(
            Types.REAL, "the minimum delay in months from viral load test to receiving result, months"),
        "delay_from_viral_load_to_result_months_max": Parameter(
            Types.REAL, "the maximum delay in months from viral load test to receiving result, months"),
        "tdf_test_replace_vl_test": Parameter(
            Types.BOOL, "whether urine TDF test should replace viral load monitoring during follow-up appts"),
        "targeted_adherence_monitoring": Parameter(
            Types.BOOL, "whether viral load monitoring or TDF testing should be targeted to specific groups"),
        "p_tdf_positive_given_suppressed": Parameter(
            Types.REAL, "probability of a urine TDF test returning positive if person virally suppressed"),
        "p_tdf_positive_given_not_suppressed": Parameter(
            Types.REAL, "probability of a urine TDF test returning positive if person not virally suppressed"),
        "injectable_prep_allowed": Parameter(Types.BOOL, "whether injectable prep is allowed"),
        "prob_injectable_prep_vs_oral": Parameter(
            Types.REAL, "probability of injectable prep vs oral prep, given if injectable_prep_allowed=True"),
        "linked_to_care_after_selftest": Parameter(
            Types.REAL, "probability a person who has had a self-test will be linked to care"),
        "selftest_sensitivity": Parameter(Types.REAL, "sensitivity of an HIV self-test"),
        "delay_from_selftest_to_facility_weibull_shape": Parameter(
            Types.REAL,
            "Weibull distribution shape parameter for number of days between a self-test result and confirmatory test"),
        "delay_from_selftest_to_facility_weibull_scale": Parameter(
            Types.REAL,
            "Weibull distribution scale parameter for number of days between a self-test result and confirmatory test"),
        "proportion_on_treatment_not_lost_to_follow_up": Parameter(
            Types.REAL, "proportion of people who are lost to follow up due to not attending follow-up appointments"),
        # ------------------ Module design parameters ------------------ #
        "hiv_regular_polling_event_frequency_months": Parameter(
            Types.INT, "Frequency in months for HivRegularPollingEvent"),
        "regular_polling_event_initialisation_delay_days": Parameter(
            Types.INT, "Delay in days for initial HivRegularPollingEvent"),
        "hiv_check_properties_event_delay_months": Parameter(
            Types.INT, "Delay in months for HivCheckPropertiesEvent, which checks configuration of all properties"),
        # ------------------ Time periods and data availability ------------------ #
        "baseline_year": Parameter(Types.INT, "Baseline year at which simulation starts"),
        "end_year_circumcision_data": Parameter(Types.INT, "End year for circumcision data availability"),
        "end_year_treatment_data": Parameter(Types.INT, "End year for treatment data availability"),
        "end_year_testing_data": Parameter(Types.INT, "End year for HIV testing data availability"),
        "years_since_infection_threshold_for_higher_art_probability": Parameter(
            Types.INT, "Minimum years since HIV infection required to assign higher ART probability at baseline"),
        "years_offset_for_dummy_test_date_at_baseline": Parameter(
            Types.INT,
            "Years prior to simulation start date to assign test date at baseline; Required for logical consistency "
            "so that all persons on ART have been tested and diagnosed, "),
        # ------------------ Age categorization parameters ------------------ #
        "age_threshold_child_adult_distinction": Parameter(Types.INT, "Age threshold for child/adult distinction"),
        "age_max_adult": Parameter(Types.INT, "Maximum age for adult categorization"),
        "age_max_infant": Parameter(Types.INT, "Maximum age for infant categorization"),
        "age_default_adult": Parameter(Types.INT, "Default age for adult viral suppression calculations"),
        "age_default_children": Parameter(Types.INT, "Default age for children viral suppression calculations"),
        "age_min_agyw": Parameter(Types.INT, "Minimum age for adolescent girls and young women (AGYW) category"),
        "age_max_agyw": Parameter(Types.INT, "Maximum age for adolescent girls and young women (AGYW) category"),
        "age_max_prep": Parameter(Types.INT, "Maximum age for PrEP eligibility"),
        "age_max_hiv_early_infant_test_years": Parameter(
            Types.REAL, "Maximum age in years for early infant HIV test eligibility"),
        "age_max_prophylaxis_years": Parameter(Types.REAL, "Maximum age in years for infant HIV prophylaxis"),
        # ------------------ Disease progression ------------------ #
        "hiv_infection_to_aids_untreated_threshold_years": Parameter(
            Types.INT,
            "Number of years after HIV infection at which a person is assumed to have AIDS if not virally suppressed "
            "on ART"),
        "prop_aids_death_is_tb_coinfection": Parameter(Types.REAL, "Proportion of AIDS deaths that have TB co-infection"),
        # ------------------ Testing parameters ------------------ #
        "hiv_early_infant_test_sensitivity": Parameter(Types.REAL, "Sensitivity of early infant HIV test"),
        "hiv_early_infant_test_specificity": Parameter(Types.REAL, "Specificity of early infant HIV test"),
        "hv_min_test_interval_days": Parameter(Types.INT, "Minimum interval in days between HIV tests"),
        "infant_hiv_test_first_weeks": Parameter(
            Types.INT, "Timing of first infant HIV test in weeks after birth in weeks"),
        "infant_hiv_test_second_months": Parameter(
            Types.INT, "Timing of second infant HIV test in months after birth in months"),
        "infant_hiv_test_third_months": Parameter(
            Types.INT, "Timing of third infant HIV test in months after birth in months"),
        "hiv_testing_initial_window_for_individuals_with_aids_at_init_days": Parameter(
            Types.INT,
            "Initial window in days for HIV testing via HSI event HSI_Test_and_Refer for individuals with AIDS at "
            "initialization"),
        "hiv_testing_close_window_for_individuals_with_aids_at_init_days": Parameter(
            Types.INT,
            "Close window in days for HIV testing via HSI event HSI_Test_and_Referfor individuals with AIDS at "
            "initialization"),
        # ------------------ Health-seeking behavior ------------------ #
        "odds_ratio_health_seeking_aids_symptoms_adults": Parameter(
            Types.REAL, "Odds ratio for health seeking behavior in adults with AIDS symptoms"),
        "odds_ratio_health_seeking_aids_symptoms_children": Parameter(
            Types.REAL, "Odds ratio for health seeking behavior in children with AIDS symptoms"),
        # ------------------ PrEP-related parameters ------------------ #
        "hiv_prep_refill_appointment_window_days": Parameter(
            Types.INT, "Window in days for PrEP refill appointments, checked if retained on prep every 3 months"),
        "prep_continuation_reevaluation_period_months": Parameter(
            Types.INT, "Months between PrEP continuation re-evaluation appointments"),
        "prep_cons_notavailable_retry_days": Parameter(
            Types.INT, "Days to retry PrEP appointment if consumables not available"),
        # ------------------ ART appointment timing ------------------ #
        "art_continuation_appointment_window_days": Parameter(
            Types.INT, "Window in days for ART continuation appointments"),
        "art_restart_appointment_delay_months": Parameter(
            Types.INT, "Delay in months for scheduling ART restart appointment"),
        "art_drug_notavailable_default_retry_months": Parameter(
            Types.INT, "Default months to retry ART appointment if drugs not available"),
        "art_level1a_healthseekingbehaviour_cap": Parameter(
            Types.INT, "Maximum number of retry attempts at level 1a facility before referral"),
        "art_level1a_appointment_delay_months": Parameter(
            Types.INT, "Delay in months for ART appointment retry at level 1a facility"),
        "art_level1b_appointment_delay_days": Parameter(
            Types.INT, "Delay in days for ART appointment at level 1b facility after referral"),
        "seek_further_art_appointment_if_appointment_not_available_min_delay_days": Parameter(
            Types.INT, "Minimum delay in days to seek further ART appointment if appointment not available"),
        "seek_further_art_appointment_if_appointment_not_available_max_delay_days": Parameter(
            Types.INT, "Maximum delay in days to seek further ART appointment if appointment not available"),
        # ------------------ Circumcision-related parameters ------------------ #
        "hiv_circ_procedure_first_followup_days": Parameter(
            Types.INT, "Days after circumcision procedure for first follow-up appointment"),
        "hiv_circ_procedure_second_followup_days": Parameter(
            Types.INT, "Days after circumcision procedure for second follow-up appointment"),
        "hiv_circ_cons_notavailable_retry_procedure_weeks": Parameter(
            Types.INT, "Weeks to retry circumcision procedure if consumables not available"),
        # ------------------ Infant prophylaxis parameters ------------------ #
        "infant_prophylaxis_followup_months": Parameter(
            Types.INT, "Months after starting infant prophylaxis for follow-up appointment"),
        "infant_prophylaxis_cons_notavailable_retry_days": Parameter(
            Types.INT, "Days to retry infant prophylaxis if consumables not available"),
    }

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """
        * 1) Reads the ResourceFiles
        * 2) Declare the Symptoms
        """
        p = self.parameters
        workbook = read_csv_files(resourcefilepath / 'ResourceFile_HIV', files=None)
        self.load_parameters_from_dataframe(workbook["parameters"])

        # Load data on HIV prevalence, assumed time since infected at baseline (year 2010), reported hiv testing
        # rates, assumed ART coverage at baseline (year 2010) and probability of art / viral suppression start after
        # positive HIV test
        for name, sheet in (("hiv_prev", "hiv_prevalence"), ("time_inf", "time_since_infection_at_baselin"),
                            ("hiv_testing_rates", "MoH_numbers_tests"), ("art_coverage", "art_coverage"),
                            ("prob_start_art_or_vs", "spectrum_treatment_cascade")):
            p[name] = workbook[sheet]
        # adjust the reported viral suppression rates for historical impact of VL testing
        self.adjust_viral_load_suppression_rates()

        # Load ARV dispensation schedule, spectrum estimates of treatment cascade and parameters for scale-up
        p["dispensation_period_months"] = workbook["arv_dispensation_schedule"]
        p["treatment_cascade"] = workbook["spectrum_treatment_cascade"]
        p['scaleup_parameters'] = workbook["scaleup_parameters"]

        # create nested dict for ARV dispensation schedule
        self.setup_art_dispensation_lookup()

        # DALY weights
        if "HealthBurden" in self.sim.modules.keys():
            hb = self.sim.modules["HealthBurden"]
            # Symptomatic HIV without anemia
            self.daly_wts["hiv_infection_but_not_aids"] = hb.get_daly_weight(17)
            # AIDS with antiretroviral treatment without anemia
            self.daly_wts["hiv_infection_on_ART"] = hb.get_daly_weight(20)
            #  AIDS without anti-retroviral treatment without anemia
            self.daly_wts["aids"] = hb.get_daly_weight(19)

        # 2) Declare the Symptoms.
        self.sim.modules["SymptomManager"].register_symptom(
            Symptom(
                name="aids_symptoms",
                odds_ratio_health_seeking_in_adults=p["odds_ratio_health_seeking_aids_symptoms_adults"],
                odds_ratio_health_seeking_in_children=p["odds_ratio_health_seeking_aids_symptoms_children"],
            )
        )

    def adjust_viral_load_suppression_rates(self):
        """
        Adjusts the 'virally_suppressed_on_art' column in a DataFrame
        using the VL testing adjustment formula.
        """
        p = self.parameters
        tests_per_year = min(1.0, 12.0 / p["interval_for_viral_load_measurement_months"])
        f_benefit = tests_per_year * p["prob_receive_viral_load_test_result"]

        def adjust(p_base):
            if pd.isna(p_base):
                return np.nan
            p_adj = p_base + f_benefit * (1 - p_base) * p["prob_of_viral_suppression_following_VL_test"]
            return max(0.0, min(1.0, p_adj))

        p["prob_start_art_or_vs"]["adjusted_viral_suppression_on_art"] = (
            p["prob_start_art_or_vs"]["overall_adjusted_viral_suppression_on_art"].apply(adjust)
        )

    def pre_initialise_population(self):
        """Do things required before the population is created
        * Build the LinearModels"""
        self._build_linear_models()

    @staticmethod
    def _predictors_for_location_wealth_and_education(p):
        """Predictors for the relative risk of HIV associated with rural location, wealth and education level"""
        return [
            Predictor("li_urban").when(False, p["rr_rural"]),
            Predictor("li_wealth", conditions_are_mutually_exclusive=True)
            .when(2, p["rr_windex_poorer"])
            .when(3, p["rr_windex_middle"])
            .when(4, p["rr_windex_richer"])
            .when(5, p["rr_windex_richest"]),
            Predictor("li_ed_lev", conditions_are_mutually_exclusive=True)
            .when(2, p["rr_edlevel_primary"])
            .when(3, p["rr_edlevel_secondary"]),
        ]

    def _build_linear_models(self):
        """Establish the Linear Models"""
        p = self.parameters

        # ---- LINEAR MODELS -----
        # LinearModel for the relative risk of becoming infected during the simulation
        # N.B. age assumed not to have an effect on incidence
        predictors = [
            Predictor("age_years").when("<15", 0.0).when("<49", 1.0).otherwise(0.0),
            Predictor("sex").when("F", p["rr_sex_f"]),
            Predictor("li_is_circ").when(True, p["rr_circumcision"]),
            Predictor("hv_is_on_prep_oral").when(True, 1.0 - p["proportion_reduction_in_risk_of_hiv_aq_if_on_oral_prep"]),
            Predictor("hv_is_on_prep_inj").when(True, 1.0 - p["proportion_reduction_in_risk_of_hiv_aq_if_on_inj_prep"]),
            *self._predictors_for_location_wealth_and_education(p),
            Predictor("hv_behaviour_change").when(True, p["rr_behaviour_change"])
        ]
        conditional_predictors = [
            Predictor().when('(ss_sh_infection_status == "High-infection") &(sex == "F")', p["rr_schisto"]),
        ] if "Schisto" in self.sim.modules else []
        self.lm["rr_of_infection"] = LinearModel.multiplicative(*(predictors + conditional_predictors))

        # LinearModels to give the shape and scale for the Weibull distribution describing time from infection to death
        # (NB. Weibull with shape=1 at age 0 is equivalent to exponential distribution)
        for kind, value_at_age_zero in (("scale", p["mean_survival_for_infants_infected_prior_to_birth"]),
                                        ("shape", 1)):
            predictor = Predictor("age_years", conditions_are_mutually_exclusive=True,
                                  conditions_are_exhaustive=True) \
                .when("==0", value_at_age_zero) \
                .when(".between(1,4)", p[f"infection_to_death_infant_infection_after_birth_weibull_{kind}"])
            for age_group, (low, high) in _WEIBULL_AGE_GROUPS.items():
                predictor.when(f".between({low}, {high})", p[f"infection_to_death_weibull_{kind}_{age_group}"])
            predictor.when(">= 50", p[f"infection_to_death_weibull_{kind}_4549"])
            self.lm[f"{kind}_parameter_for_infection_to_death"] = LinearModel.multiplicative(predictor)

        # -- Linear Model to give the mean months between aids and death depending on age
        self.lm["offset_parameter_for_months_from_aids_to_death"] = LinearModel.multiplicative(
            Predictor("age_years", conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            .when("<5", p["mean_months_between_aids_and_death_infant"])
            .when(">=5", p["mean_months_between_aids_and_death"])
        )

        # -- Linear Models for the Uptake of Services
        # Linear model that give the increase in likelihood of seeking a 'Spontaneous' Test for HIV
        # condition must be not on ART for test; allow children to be tested without symptoms; previously diagnosed
        # can be re-tested
        self.lm["lm_spontaneous_test_12m"] = LinearModel.multiplicative(
            Predictor("hv_inf").when(True, p["rr_test_hiv_positive"]).otherwise(1.0),
            Predictor("hv_art").when("not", 1.0).otherwise(0.0),
        )

        # Linear model for changing behaviour following an HIV-negative test
        self.lm["lm_behavchg"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["prob_behav_chg_after_hiv_test"],
            Predictor("hv_inf").when(False, 1.0).otherwise(0.0),
        )

        # Linear model for starting PrEP (if F/sex-workers), following when the person has tested HIV -ve:
        self.lm["lm_prep"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["prob_prep_for_fsw_after_hiv_test"],
            Predictor("hv_inf").when(False, 1.0).otherwise(0.0),
            Predictor("sex").when("F", 1.0).otherwise(0.0),
            Predictor("li_is_sexworker").when(True, 1.0).otherwise(0.0),
        )

        # Linear model for starting PrEP (if AGYW), given through regular poll:
        self.lm["lm_prep_agyw"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["prob_prep_for_agyw"],
            Predictor("sex").when("F", 1.0).otherwise(0.0),
            Predictor("hv_inf").when(False, 1.0).otherwise(0.0),
            Predictor("age_years").when("<15", 0.0).when(">25", 0.0).otherwise(1.0),
            Predictor("year", external=True, conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            .when("<2021", 0).otherwise(1.0),
        )

        # Linear model for circumcision (if M) following when the person has been tested:
        self.lm["lm_circ"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["prob_circ_after_hiv_test"],
            Predictor("hv_inf").when(False, 1.0).otherwise(0.0),
            Predictor("sex").when("M", 1.0).otherwise(0.0),
            Predictor("year", external=True, conditions_are_mutually_exclusive=True).when("<2019", 1)
            .otherwise(p["increase_in_prob_circ_2019"])
        )

        # Linear model for circumcision for male and aging <15 yrs who spontaneously presents for VMMC
        # This is to increase the VMMC cases/visits for <15 yrs males, which should account for about
        # 40% of total VMMC cases according to UNAIDS & WHO/DHIS2 2015-2019 data.
        self.lm["lm_circ_child"] = LinearModel.multiplicative(
            Predictor("sex").when("M", 1.0).otherwise(0.0),
            Predictor("age_years").when("<15", 1.0).otherwise(0.0),
            Predictor("year", external=True, conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True)
            .when("<2020", p["prob_circ_for_child_before_2020"])
            .otherwise(p["prob_circ_for_child_from_2020"])
        )

    def initialise_population(self, population):
        """Set our property values for the initial population."""
        df = population.props
        for column, value in _PROPERTY_DEFAULTS.items():
            if column != "hv_on_cotrimoxazole":
                df.loc[df.is_alive, column] = value

        # Launch sub-routines for allocating the right number of people into each category
        self.initialise_baseline_prevalence(population)  # allocate baseline prevalence
        self.initialise_baseline_art(population)  # allocate baseline art coverage
        self.initialise_baseline_tested(population)  # allocate baseline testing coverage

    def initialise_baseline_prevalence(self, population):
        """
        Assign baseline HIV prevalence, according to age, sex and key other variables (established in analysis of DHS
        data).
        """
        params = self.parameters
        df = population.props

        # prob of infection based on age and sex in baseline year (baseline_year):
        prevalence_db = params["hiv_prev"]
        prev_baseline = prevalence_db.loc[
            prevalence_db.year == params['baseline_year'], ["age_from", "sex", "prop_hiv_mw2021_v14"]
        ].rename(columns={"age_from": "age_years"})
        prob_of_infec = df[["age_years", "sex"]].loc[df.is_alive].merge(
            prev_baseline, on=["age_years", "sex"], how="left"
        )["prop_hiv_mw2021_v14"]

        # probability of being hiv-positive based on risk factors
        rel_prob_by_risk_factor = LinearModel.multiplicative(
            Predictor("li_is_sexworker").when(True, params["rr_fsw"]),
            Predictor("li_is_circ").when(True, params["rr_circumcision"]),
            *self._predictors_for_location_wealth_and_education(params),
        ).predict(df.loc[df.is_alive])

        # Rescale relative probability of infection so that its average is 1.0 within each age/sex group
        p = pd.DataFrame({"age_years": df["age_years"], "sex": df["sex"], "prob_of_infec": prob_of_infec,
                          "rel_prob_by_risk_factor": rel_prob_by_risk_factor})
        p["mean_of_rel_prob_within_age_sex_group"] = p.groupby(["age_years", "sex"])[
            "rel_prob_by_risk_factor"].transform("mean")
        p["scaled_rel_prob_by_risk_factor"] = p["rel_prob_by_risk_factor"] / p["mean_of_rel_prob_within_age_sex_group"]
        # add scaling factor 1.1 to match overall unaids prevalence
        # different assumptions on pop size result in slightly different overall prevalence so use adjustment factor
        p["overall_prob_of_infec"] = (
            p["scaled_rel_prob_by_risk_factor"] * p["prob_of_infec"] * params["unaids_prevalence_adjustment_factor"]
        )
        # this needs to be series of True/False
        infec = (self.rng.random_sample(len(p["overall_prob_of_infec"])) < p["overall_prob_of_infec"]) & df.is_alive

        # Assign the designated person as infected in the population.props dataframe:
        df.loc[infec, "hv_inf"] = True

        # Assign date that persons were infected by drawing from assumed distribution (for adults)
        # Clipped to prevent dates of infection before the person was born.
        time_inf = params["time_inf"]
        years_ago_inf = self.rng.choice(time_inf["year"], size=len(infec), replace=True, p=time_inf["scaled_prob"])
        hv_date_inf = pd.Series(self.sim.date - pd.to_timedelta(years_ago_inf * DAYS_IN_YEAR, unit="d"))
        df.loc[infec, "hv_date_inf"] = hv_date_inf.clip(lower=df.date_of_birth)

    def initialise_baseline_art(self, population):
        """assign initial art coverage levels
        also assign hiv test properties if allocated ART
        probability of being on ART scaled by length of time infected (>10 years)
        """
        df = population.props
        params = self.parameters

        # 1) Determine who is currently on ART
        # this is updated for revised UNAIDS estimates
        worksheet = self.parameters["art_coverage"]
        art_data = worksheet.loc[
            worksheet.year == (params['baseline_year'] - 1), ["year", "single_age", "sex", "prop_coverage_reduced"]
        ]

        # merge all susceptible individuals with their coverage probability based on sex and age
        prob_art = df[["age_years", "sex"]].loc[df.is_alive].merge(
            art_data, left_on=["age_years", "sex"], right_on=["single_age", "sex"], how="left",
        )["prop_coverage_reduced"]

        # make a series with relative risks of art which depends on >10 years infected (5x higher)
        rr_art = pd.Series(1, index=df.index)
        rr_art.loc[
            df.is_alive & (df.hv_date_inf < (self.sim.date - pd.DateOffset(
                years=params["years_since_infection_threshold_for_higher_art_probability"])))
        ] = params["rel_probability_art_baseline_aids"]

        # Rescale relative probability of infection so that its average is 1.0 within each age/sex group
        p = pd.DataFrame({"age_years": df["age_years"], "sex": df["sex"], "prob_art": prob_art,
                          "rel_prob_art_by_time_infected": rr_art})
        p["mean_of_rel_prob_within_age_sex_group"] = p.groupby(["age_years", "sex"])[
            "rel_prob_art_by_time_infected"].transform("mean")
        p["scaled_rel_prob_by_time_infected"] = (
            p["rel_prob_art_by_time_infected"] / p["mean_of_rel_prob_within_age_sex_group"]
        )
        p["overall_prob_of_art"] = p["scaled_rel_prob_by_time_infected"] * p["prob_art"]
        random_draw = self.rng.random_sample(size=len(df))

        art_idx = df.index[(random_draw < p["overall_prob_of_art"]) & df.is_alive & df.hv_inf]

        # 2) Determine adherence levels for those currently on ART, for each of adult men, adult women and children
        is_adult = df.age_years >= params["age_threshold_child_adult_distinction"]
        on_art = df.index.isin(art_idx)

        # get expected viral suppression rates by age and year
        prob_vs_adult, prob_vs_child = (
            self.prob_viral_suppression(df=df, year=self.sim.date.year, age_of_person=params[age])
            for age in ("age_default_adult", "age_default_children"))

        suppr, notsuppr = [], []  # lists of all indices for persons on ART and suppressed / not suppressed
        for in_group, prob in ((is_adult & (df.sex == "F"), prob_vs_adult), (is_adult & (df.sex == "M"), prob_vs_adult),
                               (~is_adult, prob_vs_child)):
            all_idx = df.index[on_art & in_group]
            vl_suppr = self.rng.random_sample(len(all_idx)) < prob
            suppr.extend(all_idx[vl_suppr])
            notsuppr.extend(all_idx[~vl_suppr])

        # Set ART status:
        df.loc[suppr, "hv_art"] = "on_VL_suppressed"
        df.loc[notsuppr, "hv_art"] = "on_not_VL_suppressed"

        # check that everyone on ART is labelled as such
        assert not (df.loc[art_idx, "hv_art"] == "not").any()

        # for logical consistency, ensure that all persons on ART have been tested and diagnosed
        # set last test date prior to baseline_year so not counted as a current new test
        # don't record individual property hv_number_tests for logging (occurred prior to baseline_year)
        df.loc[art_idx, "hv_last_test_date"] = self.sim.date - pd.DateOffset(
            years=params["years_offset_for_dummy_test_date_at_baseline"])
        df.loc[art_idx, "hv_diagnosed"] = True

        # all those on ART need to have event scheduled for continuation/cessation of treatment
        # this window is 1-90 days (3-monthly prescribing)
        dispensation_days = params['initial_dispensation_period_months'] * 30.5
        for person in art_idx:
            days = self.rng.randint(low=params['dispensation_min_days'], high=dispensation_days, dtype=np.int64)
            date_treated = self.sim.date - pd.to_timedelta(dispensation_days - days, unit="days")
            df.at[person, "hv_date_treated"] = date_treated
            df.at[person, "hv_date_last_ART"] = date_treated
            df.at[person, "hv_arv_dispensing_interval"] = params['initial_dispensation_period_months']

            self.sim.schedule_event(
                Hiv_DecisionToContinueTreatment(person_id=person, module=self),
                self.sim.date + pd.to_timedelta(days, unit="days"),
            )

    def initialise_baseline_tested(self, population):
        """assign initial hiv testing levels, only for adults
        all who have been allocated ART will already have property hv_diagnosed=True
        use the spectrum proportion PLHIV who know status to assign remaining tests
        """
        df = population.props
        p = self.parameters

        # get proportion plhiv who know staus from spectum estimates
        worksheet = p["treatment_cascade"]
        testing_data = worksheet.loc[worksheet.year == p['baseline_year'], ["year", "age", "know_status"]]
        is_adult = df.age_years >= p["age_threshold_child_adult_distinction"]

        # for each of adults and children, find proportion of PLHIV diagnosed (currently on ART) and sample the
        # deficit from the remaining undiagnosed pop
        test_index = []
        for age, in_age_group in (("adults", is_adult), ("children", ~is_adult)):
            know_status = testing_data.loc[(testing_data.age == age), "know_status"].values[0] / 100
            diagnosed = len(df[df.is_alive & df.hv_diagnosed & in_age_group])
            infected = len(df[df.is_alive & df.hv_inf & in_age_group])

            prop_currently_diagnosed = diagnosed / infected if infected > 0 else 0
            hiv_test_deficit = know_status - prop_currently_diagnosed
            number_deficit = int(hiv_test_deficit * infected)

            if hiv_test_deficit > 0:
                undiagnosed = df.index[df.is_alive & df.hv_inf & ~df.hv_diagnosed & in_age_group]
                test_index += list(self.rng.choice(undiagnosed, size=number_deficit, replace=False))

        df.loc[df.index.isin(test_index), "hv_diagnosed"] = True
        # dummy date for date last hiv test (before sim start), otherwise see big spike in testing 01-01-2010
        df.loc[test_index, "hv_last_test_date"] = self.sim.date - pd.DateOffset(
            years=p["years_offset_for_dummy_test_date_at_baseline"])

    def initialise_simulation(self, sim):
        """
        * 1) Schedule the Main HIV Regular Polling Event
        * 2) Schedule the Logging Event
        * 3) Determine who has AIDS and impose the Symptoms 'aids_symptoms'
        * 4) Schedule the AIDS onset events and AIDS death event for those infected already
        * 5) (Optionally) Schedule the event to check the configuration of all properties
        * 6) Define the DxTests
        * 7) Look-up and save the codes for consumables
        """
        df = sim.population.props
        p = self.parameters
        hs = self.sim.modules["HealthSystem"]

        # 1) Schedule the Main HIV Regular Polling Event
        sim.schedule_event(
            HivRegularPollingEvent(self), sim.date + DateOffset(days=p['regular_polling_event_initialisation_delay_days'])
        )

        # 2) Schedule the Logging Event
        sim.schedule_event(HivLoggingEvent(self), sim.date + DateOffset(years=1))

        # Optional: Schedule the scale-up of programs
        if self.parameters["type_of_scaleup"] != 'none':
            scaleup_start_date = Date(self.parameters["scaleup_start_year"], 1, 1)
            assert scaleup_start_date >= self.sim.start_date, f"Date {scaleup_start_date} is before simulation starts."
            sim.schedule_event(HivScaleUpEvent(self), scaleup_start_date)

        # 3) Determine who has AIDS and impose the Symptoms 'aids_symptoms'

        # Those on ART currently (will not get any further events scheduled):
        on_art_idx = df.index[df.is_alive & df.hv_inf & (df.hv_art == "on_VL_suppressed")]

        # Those that lived more than threshold years and not currently on ART are assumed to currently have AIDS
        #  (will have AIDS Death event scheduled)
        has_aids_idx = df.index[
            df.is_alive
            & df.hv_inf
            & ((self.sim.date - df.hv_date_inf).dt.days > p["hiv_infection_to_aids_untreated_threshold_years"] * 365)
            & (df.hv_art != "on_VL_suppressed")
        ]

        # Those that are in neither category are "before AIDS" (will have AIDS Onset Event scheduled)
        before_aids_idx = df.index[df.is_alive & df.hv_inf].difference(has_aids_idx).difference(on_art_idx)

        # Impose the symptom to those that have AIDS (the symptom is the definition of having AIDS)
        self.sim.modules["SymptomManager"].change_symptom(
            person_id=has_aids_idx.tolist(), symptom_string="aids_symptoms", add_or_remove="+", disease_module=self,
        )

        # 4) Schedule the AIDS onset events and AIDS death event for those infected already
        # AIDS Onset Event for those who are infected but not yet AIDS and have not ever started ART
        # NB. This means that those on ART at the start of the simulation may not have an AIDS event --
        # like it happened at some point in the past
        scale, shape, offset = self.get_time_from_infection_to_aids_distribution_parameters(before_aids_idx)
        days_infection_to_aids = self.sample_time_from_infection_to_aids_given_parameters(scale, shape, offset)
        days_since_infection = (self.sim.date - df.loc[before_aids_idx, "hv_date_inf"])
        # If any days_since_infection >= days_infection_to_aids are negative resample
        # these values until all are positive
        days_until_aids_is_negative = days_since_infection >= days_infection_to_aids
        while np.any(days_until_aids_is_negative):
            days_infection_to_aids[days_until_aids_is_negative] = (
                self.sample_time_from_infection_to_aids_given_parameters(
                    scale[days_until_aids_is_negative],
                    shape[days_until_aids_is_negative],
                    offset[days_until_aids_is_negative],
                )
            )
            days_until_aids_is_negative = days_since_infection >= days_infection_to_aids
        days_until_aids = days_infection_to_aids - days_since_infection
        date_onset_aids = self.sim.date + pd.to_timedelta(days_until_aids, unit='D')
        for person_id, date in zip(before_aids_idx, date_onset_aids):
            sim.schedule_event(HivAidsOnsetEvent(person_id=person_id, module=self, cause='AIDS_non_TB'), date=date)

        # Schedule the AIDS death events for those who have got AIDS already
        for person_id in has_aids_idx:
            # schedule a HSI_Test_and_Refer otherwise initial AIDS rates and deaths are far too high
            date_test = self.sim.date + pd.DateOffset(
                days=self.rng.randint(0, p["hiv_testing_initial_window_for_individuals_with_aids_at_init_days"]))
            _schedule_hsi(
                HSI_Hiv_TestAndRefer(person_id=person_id, module=self, referred_from="initialise_simulation"),
                priority=1, topen=date_test,
                tclose=self.sim.date + pd.DateOffset(
                    days=p["hiv_testing_close_window_for_individuals_with_aids_at_init_days"]))

            date_aids_death = self.sim.date + pd.DateOffset(months=self.rng.randint(
                low=p["min_months_between_aids_and_death"], high=p["mean_months_between_aids_and_death"]))

            # proportion of AIDS deaths that have TB co-infection
            cause_of_death = self.rng.choice(
                a=["AIDS_non_TB", "AIDS_TB"], size=1,
                p=[1 - p['prop_aids_death_is_tb_coinfection'], p['prop_aids_death_is_tb_coinfection']]
            )
            sim.schedule_event(HivAidsDeathEvent(person_id=person_id, module=self, cause=cause_of_death),
                               date=date_aids_death)

            # schedule hospital stay for end of life care if untreated
            self.schedule_end_of_life_care(person_id, date_aids_death, self.rng)

        # 5) (Optionally) Schedule the event to check the configuration of all properties
        if self.run_with_checks:
            sim.schedule_event(
                HivCheckPropertiesEvent(self), sim.date + pd.DateOffset(months=p["hiv_check_properties_event_delay_months"])
            )

        # 6) Store codes for the consumables needed (blood tube and gloves are optional items)
        # adult prep: 1 tablet daily
        # infant NVP 1.5mg daily for birth weight 2500g or above, for 6 weeks
        # First - line ART for adults(age > "ART_age_cutoff_older_child"): TDF/3TC/DTG 120/60/50mg, 1 tablet per day;
        #   cotrim adult tablet, 1 tablet per day, units specified in mg * dispensation days
        # ART for older children aged ("ART_age_cutoff_younger_child" < age <= "ART_age_cutoff_older_child"):
        #   ABC/3TC/DTG 120/60/50mg, 3 tablets per day; cotrim paediatric tablet, 4 tablets per day, units specified in
        #   mg * dispensation days
        # ART for younger children aged (age < "ART_age_cutoff_younger_child"): ABC/3TC/DTG 120/60/10mg, 2 tablets per
        #   day; cotrim paediatric tablet, 2 tablets per day, units specified in mg * dispensation days
        cotrim_child = "Sulfamethoxazole + trimethropin, oral suspension, 240 mg, 100 ml"
        for name, item, is_package in (
            ('hiv_rapid_test', "Test, HIV EIA Elisa", False),
            ('hiv_early_infant_test', "Test, HIV EIA Elisa", False),
            ('blood_tube', "Blood collecting tube, 5 ml", False),
            ('gloves', "Disposables gloves, powder free, 100 pieces per box", False),
            ('vl_measurement', "Viral Load", True),
            ('circ', "Male circumcision ", True),
            ('prep', "Tenofovir (TDF)/Emtricitabine (FTC), tablet, 300/200 mg", False),
            ('infant_prep', "Nevirapine, oral solution, 10 mg/ml", False),
            ('First-line ART regimen: adult', "First-line ART regimen: adult", False),
            ('First-line ART regimen: adult: cotrimoxazole', "Cotrimoxizole, 960mg pppy", False),
            ('First line ART regimen: older child', "First line ART regimen: older child", False),
            ('First line ART regimen: older child: cotrimoxazole', cotrim_child, False),
            ('First line ART regimen: young child', "First line ART regimen: young child", False),
            ('First line ART regimen: young child: cotrimoxazole', cotrim_child, False),
        ):
            self.item_codes_for_consumables_required[name] = (
                hs.get_item_codes_from_package_name(item) if is_package else hs.get_item_code_from_item_name(item))

        # 7) Define the DxTests: HIV Rapid Diagnostic Test and Test for Early Infant Diagnosis
        # NB. The rapid test is assumed to be 100% specific and sensitive. This is used to guarantee that all persons
        #  that start ART are truly HIV-pos.
        codes = self.item_codes_for_consumables_required
        optional_items = dict(optional_item_codes=[codes['blood_tube'], codes['gloves']])
        hs.dx_manager.register_dx_test(
            hiv_rapid_test=DxTest(property='hv_inf', item_codes=codes['hiv_rapid_test'], **optional_items),
            hiv_early_infant_test=DxTest(
                property='hv_inf', sensitivity=p["hiv_early_infant_test_sensitivity"],
                specificity=p["hiv_early_infant_test_specificity"], item_codes=codes['hiv_early_infant_test'],
                **optional_items))

        # 8) define the start date for viral load testing
        self.vl_testing_available_by_year = {
            year: year >= p["viral_load_testing_start_year"] for year in range(2010, sim.end_date.year + 1)
        }

    def update_parameters_for_program_change(self):
        """
        options for program scale-up are 'target' or 'max'
        other options switch on / off various interventions
        """
        p = self.parameters
        scaled_params = p["scaleup_parameters"].set_index('parameter_name')[
            'value' if p['type_of_scaleup'] == 'target' else 'prior_max'].to_dict()

        # scale-up HIV program
        # reduce risk of HIV - applies to whole adult population
        p["beta"] = p["beta"] * scaled_params["reduction_in_hiv_beta"]

        # increase PrEP coverage for FSW after HIV test
        # prep poll for AGYW - target to the highest risk; increase retention to 75% for FSW and AGYW
        # perfect retention on ART
        # increase probability of VMMC after hiv test
        for name in ("prob_prep_for_fsw_after_hiv_test", "prob_prep_for_agyw",
                     "probability_of_being_retained_on_prep_every_3_months",
                     "probability_of_being_retained_on_art_every_3_months", "prob_circ_after_hiv_test"):
            p[name] = scaled_params[name]

        # increase testing/diagnosis rates, default 2020 0.03/0.25 -> 93% dx
        p["hiv_testing_rates"]["annual_testing_rate_adults"] = scaled_params["annual_testing_rate_adults"]

        # ANC testing - value for mothers and infants testing
        p["prob_hiv_test_at_anc_or_delivery"] = scaled_params["prob_hiv_test_at_anc_or_delivery"]
        p["prob_hiv_test_for_newborn_infant"] = scaled_params["prob_hiv_test_for_newborn_infant"]

        # viral suppression rates
        # adults adjusted rates at 89% in 2025 -> 95% when VL monitoring incorporated
        # change all column values
        p["prob_start_art_or_vs"]["virally_suppressed_on_art"] = scaled_params["virally_suppressed_on_art"]
        self.adjust_viral_load_suppression_rates()  # then adjust these rates for VL testing effects

        # update exising linear models to use new scaled-up parameters
        self._build_linear_models()

    def on_birth(self, mother_id, child_id):
        """
        * Initialise our properties for a newborn individual;
        * schedule testing;
        * schedule infection during breastfeeding
        """
        p = self.parameters
        df = self.sim.population.props

        # Default Settings:
        for column, value in _PROPERTY_DEFAULTS.items():
            df.at[child_id, column] = value

        # ----------------------------------- MTCT - AT OR PRIOR TO BIRTH --------------------------
        #  DETERMINE IF THE CHILD IS INFECTED WITH HIV FROM THEIR MOTHER DURING PREGNANCY / DELIVERY
        mother = get_person_properties(
            df, abs(mother_id), ['date_of_last_pregnancy', 'hv_art', 'hv_date_inf', 'hv_diagnosed', 'hv_inf',
                                 'is_alive'])

        mother_infected_prior_to_pregnancy = mother.hv_inf & (mother.hv_date_inf <= mother.date_of_last_pregnancy)
        mother_infected_during_pregnancy = mother.hv_inf & (mother.hv_date_inf > mother.date_of_last_pregnancy)

        if mother_infected_prior_to_pregnancy:
            # mother has existing infection: whether mother ON ART and VL suppressed at time of delivery
            child_infected = self.rng.random_sample() < p[
                "prob_mtct_treated" if mother.hv_art == "on_VL_suppressed" else "prob_mtct_untreated"]
        elif mother_infected_during_pregnancy:
            #  mother has incident infection during pregnancy, NO ART
            child_infected = self.rng.random_sample() < p["prob_mtct_incident_preg"]
        else:
            # mother is not infected
            child_infected = False

        if child_infected:
            self.do_new_infection(child_id)

        # ----------------------------------- MTCT - DURING BREASTFEEDING --------------------------
        # If child is not infected and is being breastfed, then expose them to risk of MTCT through breastfeeding
        if (not child_infected) and (df.at[child_id, "nb_breastfeeding_status"] != "none") and mother.hv_inf:
            # Pass mother's id, whether from true or direct birth
            self.mtct_during_breastfeeding(abs(mother_id), child_id)

        # ----------------------------------- HIV testing --------------------------
        # If mother's HIV status not known, schedule test at delivery for mother (true or direct birth)
        # (usually performed by care_of_women_during_pregnancy module)
        if (
            "CareOfWomenDuringPregnancy" not in self.sim.modules
            and (not mother.hv_diagnosed)
            and mother.is_alive
            and (self.rng.random_sample() < p["prob_hiv_test_at_anc_or_delivery"])
        ):
            _schedule_hsi(HSI_Hiv_TestAndRefer(person_id=abs(mother_id), module=self, referred_from="ANC_routine"),
                          priority=1)

        # if mother known HIV+, schedule virological test for infant and give prep
        if mother.hv_diagnosed and df.at[child_id, "is_alive"]:
            _schedule_hsi(HSI_Hiv_StartInfantProphylaxis(
                person_id=child_id, module=self, referred_from="on_birth", repeat_visits=0), priority=1)

            def schedule_infant_test(delay):
                _schedule_hsi(HSI_Hiv_TestAndRefer(person_id=child_id, module=self, referred_from='Infant_testing'),
                              priority=1, topen=self.sim.date + delay)

            if "NewbornOutcomes" not in self.sim.modules and (
                    self.rng.random_sample() < p['prob_hiv_test_for_newborn_infant']):
                schedule_infant_test(pd.DateOffset(weeks=p["infant_hiv_test_first_weeks"]))

            # these later infant tests are not in newborn_outcomes
            if self.rng.random_sample() < p['prob_hiv_test_for_newborn_infant']:
                schedule_infant_test(pd.DateOffset(months=p["infant_hiv_test_second_months"]))
                schedule_infant_test(pd.DateOffset(months=p["infant_hiv_test_third_months"]))

    def report_daly_values(self):
        """Report DALYS for HIV, based on current symptomatic state of persons."""
        df = self.sim.population.props

        dalys = pd.Series(data=0, index=df.index[df.is_alive], dtype=float)

        # All those infected get the 'infected but not AIDS' daly_wt:
        dalys.loc[df.hv_inf & (df.hv_art == "not")] = self.daly_wts["hiv_infection_but_not_aids"]

        # infected and on ART and virally suppressed
        dalys.loc[df.hv_inf & (df.hv_art == "on_VL_suppressed")] = self.daly_wts["hiv_infection_on_ART"]

        # Overwrite the value for those that currently have symptoms of AIDS with the 'AIDS' daly_wt:
        dalys.loc[self.sim.modules["SymptomManager"].who_has("aids_symptoms")] = self.daly_wts["aids"]

        return dalys

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of HIV for all individuals
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, 'hv_inf')
        return {'number_living_with_hiv': number_by_age_group_sex}

    def mtct_during_breastfeeding(self, mother_id, child_id):
        """
        Compute risk of mother-to-child transmission and schedule HivInfectionDuringBreastFeedingEvent.
        If the child is breastfeeding currently, consider the time-until-infection assuming a constantly monthly risk of
         transmission. If the breastfeeding has ceased by the time of the scheduled infection, then it will not run.
        (This means that this event can be run at birth or at the time of the mother's infection without the need for
        further polling etc.)
        """
        monthly_prob_mtct_bf = self.parameters[
            "monthly_prob_mtct_bf_treated" if self.sim.population.props.at[mother_id, "hv_art"] == "on_VL_suppressed"
            else "monthly_prob_mtct_bf_untreated"]

        if monthly_prob_mtct_bf > 0.0:
            months_to_infection = int(self.rng.exponential(1 / monthly_prob_mtct_bf))
            date_of_infection = self.sim.date + pd.DateOffset(months=months_to_infection)
            self.sim.schedule_event(
                HivInfectionDuringBreastFeedingEvent(person_id=child_id, module=self), date_of_infection
            )

    def do_new_infection(self, person_id):
        """
        Enact that this person is infected with HIV
        * Update their hv_inf status and hv_date_inf
        * Schedule the AIDS onset event for this person
        """
        df = self.sim.population.props

        # Update HIV infection status for this person
        df.at[person_id, "hv_inf"] = True
        df.at[person_id, "hv_date_inf"] = self.sim.date

        # Schedule AIDS onset events for this person
        parameters = self.get_time_from_infection_to_aids_distribution_parameters([person_id])
        date_onset_aids = (
            self.sim.date + self.sample_time_from_infection_to_aids_given_parameters(*parameters)
        ).iloc[0]
        self.sim.schedule_event(event=HivAidsOnsetEvent(self, person_id, cause='AIDS_non_TB'), date=date_onset_aids)

    def sample_time_from_infection_to_aids_given_parameters(self, scale, shape, offset):
        """Generate time(s) between onset of infection and AIDS as Pandas time deltas.

        The times are generated from translated Weibull distributions discretised to
        an integer number of months.

        :param scale: Scale parameters of Weibull distributions (unit: years).
        :param shape: Shape parameters of Weibull distributions.
        :param offset: Offset to (negatively) shift Weibull variable by (unit: months).

        :return: Generated time deltas.
        """
        months_to_death = self.rng.weibull(shape) * scale * 12
        months_to_aids = np.round(months_to_death - offset).clip(0).astype(int)

        return pd.to_timedelta(months_to_aids * 30.5, unit='D')

    def get_time_from_infection_to_aids_distribution_parameters(self, person_ids):
        """Compute per-person parameters of distribution of time from infection to aids.

        Evaluates three linear models which output age specific scale, shape and offset
        parameters for the (translated) Weibull distribution used to generate the time
        from infection to aids for an individual.

        For those infected prior to, or at, birth, a Weibull distribution with shape
        parameter 1 (equivalent to an exponential distribution) is used.

        For those infected after birth a Weibull distribution with both shape and
        scale depending on age is used.

        :param person_ids: Iterable of ID indices of individuals to get parameters for.

        :return: Per-person parameters as a 3-tuple ``(scale, shape, offset)`` of
            ``pandas.Series`` objects.
        """
        subpopulation = self.sim.population.props.loc[person_ids]
        # get the scale parameters (unit: years), the shape parameter and the mean months between aids and death
        # (unit: months)
        return tuple(
            self.lm[name].predict(subpopulation)
            for name in ("scale_parameter_for_infection_to_death", "shape_parameter_for_infection_to_death",
                         "offset_parameter_for_months_from_aids_to_death")
        )

    def get_time_from_aids_to_death(self):
        """Gives time between onset of AIDS and death, returning a pd.DateOffset.
        Assumes that the time between onset of AIDS symptoms and deaths is exponentially distributed.
        """
        mean = self.parameters["mean_months_between_aids_and_death"]
        draw_number_of_months = int(np.round(self.rng.exponential(mean)))
        return pd.DateOffset(months=(draw_number_of_months + 1))

    def schedule_aids_onset_after_default(self, person_id):
        """Schedule a new (non-TB) AIDS onset event at a time (exponentially distributed) after stopping treatment."""
        months_to_aids = int(np.floor(self.rng.exponential(scale=self.parameters["art_default_to_aids_mean_years"])
                                      * 12.0))
        self.sim.schedule_event(
            event=HivAidsOnsetEvent(person_id=person_id, module=self, cause='AIDS_non_TB'),
            date=self.sim.date + pd.DateOffset(months=months_to_aids),
        )

    def schedule_end_of_life_care(self, person_id, date_of_death, rng, tclose=None):
        """Schedule a hospital stay for end-of-life care, of random duration, finishing on the date of death."""
        stay = self.parameters['length_of_inpatient_stay_if_terminal']
        beddays = rng.randint(low=stay[0], high=stay[1])
        date_admission = date_of_death - pd.DateOffset(days=beddays)
        _schedule_hsi(HSI_Hiv_EndOfLifeCare(person_id=person_id, module=self, beddays=beddays),
                      topen=date_admission if (date_admission >= self.sim.date) else self.sim.date, tclose=tclose)

    def do_when_hiv_diagnosed(self, person_id):
        """Things to do when a person has been tested and found (newly) to be HIV-positive:.
        * Consider if ART should be initiated, and schedule HSI if so.
        The person should not yet be on ART.
        """
        df = self.sim.population.props
        p = self.parameters

        if not (df.loc[person_id, "hv_art"] == "not"):
            logger.warning(
                key="message",
                data="This event should not be running. do_when_diagnosed is for newly diagnosed persons.",
            )

        # Consider if the person will be referred to start ART (children always are)
        if (df.loc[person_id, "age_years"] <= p["age_threshold_child_adult_distinction"]
                or self.rng.random_sample() < self.prob_art_start_after_test(self.sim.date.year)):
            _schedule_hsi(
                HSI_Hiv_StartOrContinueTreatment(person_id=person_id, module=self, facility_level_of_this_hsi="1a"))

    def prob_art_start_after_test(self, year):
        """ returns the probability of starting ART after a positive HIV test
        this value for initiation can be higher than the current reported coverage levels
        to account for defaulters
        """
        p = self.parameters
        prob_art = p["prob_start_art_or_vs"]
        current_year = year if year <= p["end_year_treatment_data"] else p["end_year_treatment_data"]
        return prob_art.loc[(prob_art.year == current_year) & (prob_art.age == "adults"),
                            "prob_art_if_dx_updated"].values[0]

    def prob_viral_suppression(self, df, year, age_of_person):
        """ returns the probability of viral suppression once on ART
        data from 2010-2025 from spectrum
        time-series ends at 2025
        """
        p = self.parameters
        prob_vs = p["prob_start_art_or_vs"]
        age_group = "adults" if age_of_person >= p['age_threshold_child_adult_distinction'] else "children"
        base = prob_vs.loc[(prob_vs.year == min(year, p["end_year_treatment_data"])) & (prob_vs.age == age_group),
                           "adjusted_viral_suppression_on_art"].values[0]
        assert base is not None

        # Children: return baseline
        if age_of_person < 15:
            return max(0.0, min(1.0, base))

        # Adults: apply young adult gap (absolute fraction) and rebalance 30+ to preserve adult average
        # Proportion of young adults (15–29) among adults (15+) currently on ART
        mask_adult_on_art = (df["age_years"] >= p['age_threshold_child_adult_distinction']) & (df["hv_art"].ne("not"))
        w = df.loc[mask_adult_on_art, "age_years"].between(
            p['age_threshold_child_adult_distinction'], 29, inclusive="both").mean() if mask_adult_on_art.sum() \
            else p["proportion_young_adult_on_art"]

        # Feasibility so both strata remain in [0,1]: young = base - gap >= 0 → gap ≤ base;
        # old = base + (w/(1-w))·gap ≤ 1 → gap ≤ (1-w)(1-base)/w
        gap = max(0.0, min(p["young_adult_vls_factor"], base, ((1.0 - w) * (1.0 - base)) / w))
        return max(0.0, min(1.0, (base - gap) if 15 <= age_of_person <= 29 else (base + (w / (1.0 - w)) * gap)))

    def update_viral_suppression_status(self):
        """Helper function to determine whether person who is currently not virally suppressed
        will become virally suppressed following viral load test"
        """
        return "on_VL_suppressed" if self.rng.random_sample() < self.parameters[
            "prob_of_viral_suppression_following_VL_test"] else "on_not_VL_suppressed"

    def setup_art_dispensation_lookup(self):
        """Preprocess the dispensation probability table into a nested dict for fast lookup."""
        self._art_dispensation_lookup = {
            key: (group_df["length_of_dispensation_months"].values, group_df["probability"].values)
            for key, group_df in self.parameters["dispensation_period_months"].groupby(["sub_group", "year"])
        }

    def get_art_dispensation_length(self, year, person, currently_breastfeeding):
        """
        Return ART dispensation duration (in months) based on year and person attributes
        """
        # subgroup assignment
        if person["age_years"] < 15:
            sub_group = "child"
        elif person["sex"] != "F":
            sub_group = "adult_male"
        else:
            sub_group = "pregnant" if person["is_pregnant"] else (
                "breastfeeding" if currently_breastfeeding else "adult_female")

        # Restrict to year
        if year < 2021:
            return self.parameters["initial_dispensation_period_months"]
        year = min(year, 2025)

        try:
            lengths, probs = self._art_dispensation_lookup[(sub_group, year)]
            return self.rng.choice(lengths, p=probs)
        except KeyError:
            raise ValueError(f"No ART dispensation data for sub_group={sub_group} and year={year}")

    def stops_treatment(self, person_id):
        """Helper function that is called when someone stops being on ART.
        Sets the flag for ART status. If the person was already on ART, it schedules a new AIDSEvent
        """
        df = self.sim.population.props

        # Schedule a new AIDS onset event if the person was on ART up until now
        if df.at[person_id, "hv_art"] == "on_VL_suppressed":
            self.schedule_aids_onset_after_default(person_id)

        # Set that the person is no longer on ART or cotrimoxazole
        df.at[person_id, "hv_art"] = "not"
        df.at[person_id, "hv_on_cotrimoxazole"] = False

    def per_capita_testing_rate(self):
        """This calculates the numbers of hiv tests performed in each time period.
        It looks at the cumulative number of tests ever performed and subtracts the
        number calculated at the last time point.
        Values are converted to per capita testing rates.
        This function is called by the logger and can be called at any frequency
        """
        df = self.sim.population.props

        # Number of tests performed in the last time period (cumulative, include those who have died), subtracting the
        # last stored number (0 if it's the first year); store this for future reference
        number_tests_in_last_period = df.hv_number_tests.sum() - (
            self.stored_test_numbers[-1] if self.stored_test_numbers else 0)
        self.stored_test_numbers.append(number_tests_in_last_period)

        # return per-capita testing rate for time-period
        return number_tests_in_last_period / len(df[df.is_alive])

    def decide_whether_hiv_test_for_mother(self, person_id, referred_from) -> bool:
        """
        This will return a True/False for whether an HIV test should be scheduled for a mother; and schedule the HIV
        Test if a test should be scheduled.
        This is called from `labour.py` under `interventions_delivered_pre_discharge` and
        `care_of_women_during_pregnancy.py`.
        Mothers who are not already diagnosed will have an HIV test with a certain probability defined by a parameter;
         mothers who are diagnosed already will not have another HIV test.
        """
        df = self.sim.population.props

        if not df.at[person_id, 'hv_diagnosed'] and (
                self.rng.random_sample() < self.parameters['prob_hiv_test_at_anc_or_delivery']):
            _schedule_hsi(HSI_Hiv_TestAndRefer(person_id=person_id, module=self, referred_from=referred_from))
            return True
        return False

    def decide_whether_hiv_test_for_infant(self, mother_id, child_id) -> None:
        """ This will schedule an HIV testing HSI for a child under certain conditions.
        It is called from newborn_outcomes.py under hiv_screening_for_at_risk_newborns.
        """
        df = self.sim.population.props
        p = self.parameters

        if (
            not df.at[child_id, "hv_diagnosed"]
            and df.at[mother_id, "hv_diagnosed"]
            and (df.at[child_id, "nb_pnc_check"] == 1)
            and (self.rng.random_sample() < self.parameters["prob_hiv_test_for_newborn_infant"])
        ):
            _schedule_hsi(HSI_Hiv_TestAndRefer(person_id=child_id, module=self, referred_from="newborn_outcomes"),
                          topen=self.sim.date + pd.DateOffset(weeks=p["infant_hiv_test_first_weeks"]))

    def perform_tdf_test(self, is_suppressed: bool) -> bool:
        """Simulate TDF urine test result (True: positive) based on known viral suppression status."""
        return self.rng.random_sample() < self.parameters[
            "p_tdf_positive_given_suppressed" if is_suppressed else "p_tdf_positive_given_not_suppressed"]

    def choose_type_of_prep(self):
        """Return the type of PrEP ('oral' or 'injectable') that a person will be given."""
        p = self.parameters
        if p['injectable_prep_allowed'] and (self.sim.date.year >= 2025):
            prob_injectable = p['prob_injectable_prep_vs_oral']
            return self.rng.choice(['injectable', 'oral'], p=[prob_injectable, 1 - prob_injectable])
        return 'oral'

    def record_hiv_test(self, person_id):
        """Update the person's properties to record that an HIV test has been performed today."""
        df = self.sim.population.props
        df.at[person_id, "hv_number_tests"] += 1
        df.at[person_id, "hv_last_test_date"] = self.sim.date

    def check_config_of_properties(self):
        """check that the properties are currently configured correctly"""
        df = self.sim.population.props
        df_alive = df.loc[df.is_alive]

        # basic check types of columns and dtypes
        orig = self.sim.population.new_row
        assert (df.dtypes == orig.dtypes).all()

        def is_subset(col_for_set, col_for_subset):
            # Confirms that the series of col_for_subset is true only for a subset of the series for col_for_set
            return set(col_for_subset.loc[col_for_subset].index).issubset(col_for_set.loc[col_for_set].index)

        # Check that core properties of current status are never None/NaN/NaT
        for column in ("hv_inf", "hv_art", "hv_behaviour_change", "hv_diagnosed", "hv_number_tests"):
            assert not df_alive[column].isna().any()

        # Check that the core HIV properties are 'nested' in the way expected.
        assert is_subset(col_for_set=df_alive.hv_inf, col_for_subset=df_alive.hv_diagnosed)
        assert is_subset(col_for_set=df_alive.hv_diagnosed, col_for_subset=(df_alive.hv_art != "not"))

        # Check that if person is not infected, the dates of HIV events are None/NaN/NaT
        assert df_alive.loc[~df_alive.hv_inf, "hv_date_inf"].isna().all()

        # Check that dates consistent for those infected with HIV
        assert not df_alive.loc[df_alive.hv_inf].hv_date_inf.isna().any()
        assert (df_alive.loc[df_alive.hv_inf].hv_date_inf >= df_alive.loc[df_alive.hv_inf].date_of_birth).all()

        # Check alignment between AIDS Symptoms and status and infection and ART status
        has_aids_symptoms = set(self.sim.modules["SymptomManager"].who_has("aids_symptoms"))
        assert has_aids_symptoms.issubset(df_alive.loc[df_alive.is_alive & df_alive.hv_inf].index)

        # a person can have AIDS onset if they're virally suppressed if had active TB
        # if cured of TB and still virally suppressed, AIDS symptoms are removed
        assert 0 == len(has_aids_symptoms.intersection(df_alive.loc[
            df_alive.is_alive & (df_alive.hv_art == "on_VL_suppressed") & (df_alive.tb_inf == "uninfected")].index))

    def do_at_generic_first_appt(
        self,
        person_id: int,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        # 'Automatic' testing for HIV for everyone attending care with AIDS symptoms:
        #  - suppress the footprint (as it done as part of another appointment)
        #  - do not do referrals if the person is HIV negative (assumed not time for counselling etc).
        if "aids_symptoms" in symptoms:
            event = HSI_Hiv_TestAndRefer(person_id=person_id, module=self, referred_from="hsi_generic_first_appt",
                                         suppress_footprint=True, do_not_refer_if_neg=True)
            schedule_hsi_event(event, priority=0, topen=self.sim.date)


# ---------------------------------------------------------------------------
#   Main Polling Event
# ---------------------------------------------------------------------------


class HivRegularPollingEvent(RegularEvent, PopulationScopeEventMixin):
    """ The HIV Regular Polling Events
    * Schedules persons becoming newly infected through horizontal transmission
    * Schedules who will present for voluntary ("spontaneous") testing
    """

    def __init__(self, module):
        super().__init__(
            module, frequency=DateOffset(months=module.parameters["hiv_regular_polling_event_frequency_months"])
        )  # repeats based on frequency of 'hiv_regular_polling_event_frequency_months', but this can be changed

    def apply(self, population):
        df = population.props
        m = self.module
        p = m.parameters
        rng = m.rng

        fraction_of_year_between_polls = self.frequency.months / 12
        beta = p["beta"] * fraction_of_year_between_polls
        is_adult = df.age_years.between(p['age_threshold_child_adult_distinction'], p['age_max_adult'])

        def random_date_before_next_poll():
            return self.sim.date + pd.DateOffset(days=rng.randint(0, 365 * fraction_of_year_between_polls))

        def schedule_before_next_poll(hsi_event):
            topen = random_date_before_next_poll()
            _schedule_hsi(hsi_event, priority=1, topen=topen,
                          tclose=topen + pd.DateOffset(months=self.frequency.months))

        # ----------------------------------- HORIZONTAL TRANSMISSION -----------------------------------
        def horizontal_transmission(to_sex, from_sex):
            # Count current number of alive 15-80 year-olds at risk of transmission
            # (= those infected and not VL suppressed):
            n_infectious = len(df.loc[
                df.is_alive & is_adult & df.hv_inf & (df.hv_art != "on_VL_suppressed") & (df.sex == from_sex)])

            if n_infectious == 0:
                return

            # Get Susceptible (non-infected alive 15-80 year-old) persons:
            susc_idx = df.index[df.is_alive & ~df.hv_inf & is_adult & (df.sex == to_sex)]
            n_susceptible = len(susc_idx)

            # Compute chance that each susceptible person becomes infected:
            #  - relative chance of infection (acts like a scaling-factor on 'beta')
            rr_of_infection = m.lm["rr_of_infection"].predict(df.loc[susc_idx])

            #  - probability of infection = beta * I/N
            p_infection = rr_of_infection * beta * (n_infectious / (n_infectious + n_susceptible))

            # New infections:
            will_be_infected = rng.random_sample(len(p_infection)) < p_infection
            idx_new_infection = list(will_be_infected[will_be_infected].index)

            # additional risk for fsw
            if to_sex == "F":
                fsw_at_risk = df.index[df.is_alive & ~df.hv_inf & df.li_is_sexworker
                                       & ~(df.hv_is_on_prep_oral | df.hv_is_on_prep_inj) & is_adult]

                #  - probability of infection - relative risk applies only to fsw
                p_infection_fsw = p["rr_fsw"] * beta * (n_infectious / (n_infectious + n_susceptible))
                idx_new_infection += list(fsw_at_risk[rng.random_sample(len(fsw_at_risk)) < p_infection_fsw])

            # Schedule the date of infection for each new infection:
            for idx in idx_new_infection:
                self.sim.schedule_event(HivInfectionEvent(m, idx), random_date_before_next_poll())

        # ----------------------------------- SPONTANEOUS TESTING / SELF-TEST -----------------------------------
        def select_persons_for_testing(test_rate, min_age):
            # adult testing trends also informed by demographic characteristics
            # relative probability of testing - this may skew testing rates higher or lower than moh reports
            eligible = df.is_alive & (df.age_years >= min_age)
            rr_of_test = m.lm["lm_spontaneous_test_12m"].predict(df[eligible])
            mean_prob_test = (rr_of_test * test_rate).mean()
            scaled_prob_test = (rr_of_test * test_rate) / mean_prob_test
            overall_prob_test = scaled_prob_test * test_rate

            random_draw = rng.random_sample(size=len(df[eligible]))
            return df.index[eligible & (random_draw < overall_prob_test)]

        def spontaneous_testing(current_year):
            # extract annual testing rates from MoH Reports
            test_rates = p["hiv_testing_rates"]
            testing_rate_adults = test_rates.loc[
                test_rates.year == current_year, "annual_testing_rate_adults"
            ].values[0] * p["hiv_testing_rate_adjustment"]

            for person_id in select_persons_for_testing(testing_rate_adults,
                                                        p['age_threshold_child_adult_distinction']):
                schedule_before_next_poll(HSI_Hiv_TestAndRefer(person_id=person_id, module=m, referred_from='HIV_poll'))

        def self_tests():
            # scaled in same way as general testing using linear model
            # can be a repeat test if diagnosed already
            # the same people may have been selected from general testing above
            if p["selftest_available"] & (self.sim.date.year >= p["selftest_start_year"]):
                for person_id in select_persons_for_testing(p["annual_rate_selftest"], 15):
                    schedule_before_next_poll(HSI_Hiv_SelfTest(person_id=person_id, module=m))

        # ----------------------------------- PrEP -----------------------------------
        def schedule_prep(person_ids):
            # dates are scattered throughout year
            for person in person_ids:
                schedule_before_next_poll(
                    HSI_Hiv_StartOrContinueOnPrep(person_id=person, module=m, type_of_prep=m.choose_type_of_prep()))

        def prep_for_agyw():
            """PrEP poll for AGYW and pregnant women"""
            if self.sim.date.year < p["prep_start_year"]:
                return

            # select highest risk agyw
            # Common mask for alive, undiagnosed, female, not on PrEP
            common = df.is_alive & ~df.hv_diagnosed & (df.sex == "F") & ~(df.hv_is_on_prep_oral | df.hv_is_on_prep_inj)

            # AGYW 15–25 and pregnant women (any age); combine and drop duplicates
            eligible_idx = df.index[common & df.age_years.between(p['age_min_agyw'], p['age_max_agyw'])].union(
                df.index[common & df.is_pregnant])

            if len(eligible_idx) == 0:
                return  # no eligible AGYW

            # calculate relative risk of infection
            rr_of_infection = m.lm["rr_of_infection"].predict(df.loc[eligible_idx])
            scaled_risk = rr_of_infection / rr_of_infection.mean()

            # get probabilities for receiving prep from linear model
            prob_prep = m.lm["lm_prep_agyw"].predict(df.loc[eligible_idx], year=self.sim.date.year)

            # number of AGYW expected to get PrEP = mean(prob_prep) * total AGYW
            expected_n = int(round(prob_prep.mean() * len(eligible_idx)))

            # subset to top 50% by risk
            high_risk_mask = scaled_risk >= np.percentile(scaled_risk, 50)
            high_risk_idx = eligible_idx[high_risk_mask]
            high_risk_probs = prob_prep[high_risk_mask]

            if len(high_risk_idx) == 0:
                return  # no one in top risk group

            # rescale probabilities so total matches expected_n; cap at 1
            rescaled_probs = np.minimum(
                high_risk_probs * (expected_n / high_risk_probs.sum())
                if expected_n > 0 and high_risk_probs.sum() > 0
                else pd.Series(0.0, index=high_risk_probs.index),
                1.0)

            # assign PrEP probabilistically
            schedule_prep(high_risk_idx[rng.random_sample(len(high_risk_idx)) < rescaled_probs])

        def prep_for_fsw():
            if self.sim.date.year >= p["prep_start_year"]:
                random_draw = rng.random_sample(size=len(df))
                schedule_prep(df.index[df.is_alive & ~df.hv_diagnosed & df.li_is_sexworker
                                       & ~(df.hv_is_on_prep_oral | df.hv_is_on_prep_inj)
                                       & (random_draw < p["prob_prep_for_fsw_after_hiv_test"])])

        # ----------------------------------- SPONTANEOUS VMMC FOR <15 YRS -----------------------------------
        def vmmc_for_child():
            """schedule the HSI_Hiv_Circ for <15 yrs males according to his age, circumcision status
            and the probability of being circumcised"""
            # work out who will be circumcised.
            will_go_to_circ = m.lm["lm_circ_child"].predict(
                df.loc[df.is_alive & (df.sex == "M") & (df.age_years < p["age_threshold_child_adult_distinction"])
                       & (~df.li_is_circ)],
                rng,
                year=self.sim.date.year,
            )

            # schedule the HSI based on the probability
            for person_id in will_go_to_circ.loc[will_go_to_circ].index:
                _schedule_hsi(HSI_Hiv_Circ(person_id=person_id, module=m))

        # Horizontal transmission: Male --> Female; Female --> Male
        horizontal_transmission(from_sex="M", to_sex="F")
        horizontal_transmission(from_sex="F", to_sex="M")

        # testing: if year later than 2020, set testing rates to those reported in 2020
        spontaneous_testing(current_year=min(self.sim.date.year, p['end_year_testing_data']))
        self_tests()

        # PrEP for AGYW and FSW
        prep_for_agyw()
        prep_for_fsw()

        # VMMC for <15 yrs in the population
        vmmc_for_child()


# ---------------------------------------------------------------------------
#   Natural History Events
# ---------------------------------------------------------------------------

class _HivPersonEvent(Event, IndividualScopeEventMixin):
    """Base class for the HIV events that happen to one person"""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)


class HivInfectionEvent(_HivPersonEvent):
    """ This person will become infected.
    * Do the infection process
    * Check for onward transmission through MTCT if the infection is to a mother who is currently breastfeeding.
    """

    def apply(self, person_id):
        df = self.sim.population.props

        # Check person is_alive
        if not df.at[person_id, "is_alive"]:
            return

        # Onset the infection for this person (which will schedule progression etc)
        self.module.do_new_infection(person_id)

        # Consider mother-to-child-transmission (MTCT) from this person to their children being breastfed
        for child_id in df.index[(df.mother_id == person_id) & (df.nb_breastfeeding_status != "none")]:
            self.module.mtct_during_breastfeeding(person_id, child_id)


class HivInfectionDuringBreastFeedingEvent(_HivPersonEvent):
    """ This person will become infected during breastfeeding
    * Do the infection process
    """

    def apply(self, person_id):
        df = self.sim.population.props

        # Check person is_alive and is breastfed currently.
        # If child is on NVP for HIV prophylaxis, then do not let the infection occur
        # (the prophylaxis is assumed to be perfectly effective in blocking transmission)
        if (
            not df.at[person_id, "is_alive"]
            or df.at[person_id, "nb_breastfeeding_status"] == "none"
            or df.at[person_id, "hv_is_on_prep_oral"]
        ):
            return

        # Onset the infection for this person (which will schedule progression etc)
        self.module.do_new_infection(person_id)


class HivAidsOnsetEvent(_HivPersonEvent):
    """ This person has developed AIDS.
    * Update their symptomatic status
    * Record the date at which AIDS onset
    * Schedule the AIDS death
    """

    def __init__(self, module, person_id, cause):
        super().__init__(module, person_id)
        self.cause = cause

    def apply(self, person_id):
        df = self.sim.population.props
        hiv = self.sim.modules["Hiv"]

        # Return if person is dead or no HIV+
        if not df.at[person_id, "is_alive"] or not df.at[person_id, "hv_inf"]:
            return

        # eligible for AIDS onset: not VL suppressed (with or without active tb); VL suppressed with active tb.
        # Do nothing if person is now on ART and VL suppressed (non-VL suppressed has no effect), unless cause is TB
        if (df.at[person_id, "hv_art"] == "on_VL_suppressed") and (self.cause != 'AIDS_TB'):
            return

        # need to delay onset of AIDS (non-tb) to compensate for AIDS-TB: redraw time to aids and reschedule
        if (self.cause == "AIDS_non_TB") and (hiv.rng.rand() < hiv.parameters["prop_delayed_aids_onset"]):
            hiv.schedule_aids_onset_after_default(person_id)

        # else assign aids onset (update symptoms) and schedule aids death
        else:
            self.sim.modules["SymptomManager"].change_symptom(
                person_id=person_id, symptom_string="aids_symptoms", add_or_remove="+", disease_module=hiv,
            )

            # Schedule AidsDeath: cause is HIV if "AIDS_non_TB" else active TB
            date_of_aids_death = self.sim.date + hiv.get_time_from_aids_to_death()
            death_event = HivAidsDeathEvent if self.cause == "AIDS_non_TB" else HivAidsTbDeathEvent
            self.sim.schedule_event(
                event=death_event(person_id=person_id, module=hiv, cause=self.cause), date=date_of_aids_death)

            # schedule hospital stay
            hiv.schedule_end_of_life_care(person_id, date_of_aids_death, hiv.rng, tclose=date_of_aids_death)


class HivAidsDeathEvent(_HivPersonEvent):
    """
    Causes someone to die of AIDS, if they are not VL suppressed on ART.
    if death scheduled by tb-aids, death event is HivAidsTbDeathEvent
    if death scheduled by hiv but person also has active TB, cause of
    death is AIDS_TB
    """

    def __init__(self, module, person_id, cause):
        super().__init__(module, person_id)
        self.cause = cause
        assert self.cause in ["AIDS_non_TB", "AIDS_TB"]

    def apply(self, person_id):
        df = self.sim.population.props

        # Check person is_alive
        if not df.at[person_id, "is_alive"]:
            return

        if df.at[person_id, "tb_inf"] == "active":
            # on or off ART, active TB infection, schedule AidsTbDeathEvent
            self.sim.schedule_event(
                event=HivAidsTbDeathEvent(person_id=person_id, module=self.module, cause="AIDS_TB"),
                date=self.sim.date,
            )
        elif df.at[person_id, "hv_art"] != "on_VL_suppressed":
            # off ART, no TB infection: cause is HIV (no TB)
            # (do nothing if person is now on ART and VL suppressed: non VL suppressed has no effect)
            self.sim.modules["Demography"].do_death(
                individual_id=person_id, cause="AIDS_non_TB", originating_module=self.module)


class HivAidsTbDeathEvent(_HivPersonEvent):
    """
    This event is caused by someone co-infected with HIV and active TB
    it causes someone to die of AIDS-TB, death dependent on tb treatment status
    and not affected by ART status
    can be called by Tb or Hiv module
    if the random draw doesn't result in AIDS-TB death, an AIDS death (HivAidsDeathEvent) will be scheduled
    """

    def __init__(self, module, person_id, cause):
        super().__init__(module, person_id)
        self.cause = cause

    def apply(self, person_id):
        df = self.sim.population.props
        hiv = self.sim.modules["Hiv"]
        p = hiv.parameters

        # Check person is_alive
        if not df.at[person_id, "is_alive"]:
            return

        if df.at[person_id, 'tb_on_treatment']:
            # treatment adjustment reduces probability of death
            risk_of_death = p["aids_tb_death_rate_with_tb_treatment"]
            if "CardioMetabolicDisorders" in self.sim.modules and df.at[person_id, "nc_diabetes"]:
                risk_of_death *= self.sim.modules["Tb"].parameters["rr_death_diabetes"]

            if self.module.rng.rand() < risk_of_death:
                self.sim.modules["Demography"].do_death(
                    individual_id=person_id, cause="AIDS_TB", originating_module=self.module)
            else:
                # if they survive, reschedule the aids death event (and hospital stay)
                # module calling rescheduled AIDS death should be Hiv (not TB)
                date_of_aids_death = self.sim.date + hiv.get_time_from_aids_to_death()
                self.sim.schedule_event(
                    event=HivAidsDeathEvent(person_id=person_id, module=hiv, cause="AIDS_non_TB"),
                    date=date_of_aids_death,
                )
                hiv.schedule_end_of_life_care(person_id, date_of_aids_death, self.module.rng,
                                              tclose=date_of_aids_death)

        # aids-tb and not on tb treatment
        elif self.module.rng.rand() < p["aids_tb_death_rate_no_tb_treatment"]:
            # Cause the death to happen immediately, cause defined by TB status
            self.sim.modules["Demography"].do_death(
                individual_id=person_id, cause="AIDS_TB", originating_module=self.module)


class Hiv_DecisionToContinueOnPrEP(_HivPersonEvent):
    """Helper event that is used to 'decide' if someone on PrEP should continue on PrEP.
    This event is scheduled by 'HSI_Hiv_StartOrContinueOnPrep' 3 months after it is run.
    """

    def __init__(self, module, person_id, type_of_prep):
        super().__init__(module, person_id)
        self.type_of_prep = type_of_prep

    def apply(self, person_id):
        df = self.sim.population.props
        p = self.module.parameters
        person = df.loc[person_id]
        m = self.module
        property = 'hv_is_on_prep_oral' if self.type_of_prep == 'oral' else 'hv_is_on_prep_inj'

        # If the person is no longer alive or has been diagnosed with hiv, they will not continue on PrEP
        if (not person["is_alive"]) or (person["hv_diagnosed"]):
            return

        # Check that they are on PrEP currently:
        if not person[property]:
            logger.warning(
                key="message",
                data="This event should not be running: Hiv_DecisionToContinueOnPrEP is for those currently on prep")

        # check still eligible, person must be <25 years old or a fsw
        if (person["age_years"] < p['age_max_prep']) or person["li_is_sexworker"]:

            # Determine if this appointment is actually attended by the person who has already started on PrEP
            if m.rng.random_sample() < p["probability_of_being_retained_on_prep_every_3_months"]:
                # Continue on PrEP - and schedule an HSI for a refill appointment today
                _schedule_hsi(
                    HSI_Hiv_StartOrContinueOnPrep(person_id=person_id, module=m, type_of_prep=self.type_of_prep),
                    tclose=self.sim.date + pd.DateOffset(days=p["hiv_prep_refill_appointment_window_days"]))
            else:
                # Defaults to being off PrEP - reset flag and take no further action
                df.at[person_id, property] = False


class Hiv_DecisionToContinueTreatment(_HivPersonEvent):
    """Helper event that is used to 'decide' if someone on Treatment should continue on Treatment.
    This event is scheduled by 'HSI_Hiv_StartOrContinueTreatment' 3 months after it is run.
    """

    def apply(self, person_id):
        df = self.sim.population.props
        p = self.module.parameters
        person = get_person_properties(df, person_id, ['hv_art', 'hv_arv_dispensing_interval', 'is_alive'])
        m = self.module

        if not person["is_alive"]:
            return

        # Check that they are on Treatment currently:
        if person["hv_art"] not in ["on_VL_suppressed", "on_not_VL_suppressed"]:
            logger.warning(
                key="message",
                data="This event should not be running, Hiv_DecisionToContinueTreatment is for those already on tx")

        # Determine if person who has already started on ART will return for next appointment
        # Convert 3-month retention probability to equivalent retention over a different number of months,
        # assuming constant hazard (i.e.exponential decay)
        prob_retention = p["probability_of_being_retained_on_art_every_3_months"] ** (
            person["hv_arv_dispensing_interval"] / 3)

        if m.rng.random_sample() < prob_retention:
            # Continue on Treatment - and schedule an HSI for a continuation appointment today
            _schedule_hsi(
                HSI_Hiv_StartOrContinueTreatment(person_id=person_id, module=m, facility_level_of_this_hsi="1a"),
                tclose=self.sim.date + pd.DateOffset(days=p["art_continuation_appointment_window_days"]))

        else:
            # Defaults to being off Treatment
            m.stops_treatment(person_id)

            # decide whether long-term LTFU or return within 3 months: if so, refer for another treatment in 3 months
            if m.rng.random_sample() < p['proportion_on_treatment_not_lost_to_follow_up']:
                _schedule_hsi(
                    HSI_Hiv_StartOrContinueTreatment(person_id=person_id, module=m, facility_level_of_this_hsi="1a"),
                    topen=self.sim.date + pd.DateOffset(months=3))


class Hiv_AdherenceCounselling(_HivPersonEvent):
    """Helper event that is used to 'decide' if someone on Treatment who is not currently
    virally suppressed will become suppressed
    """

    def apply(self, person_id):
        df = self.sim.population.props
        if df.at[person_id, "is_alive"]:
            df.at[person_id, "hv_art"] = self.module.update_viral_suppression_status()


class HivScaleUpEvent(Event, PopulationScopeEventMixin):
    """ This event exists to change parameters or functions
    depending on the scenario for projections which has been set
    It only occurs once on date: scaleup_start_date,
    called by initialise_simulation
    """

    def apply(self, population):
        self.module.update_parameters_for_program_change()


# ---------------------------------------------------------------------------
#   Health System Interactions (HSI)
# ---------------------------------------------------------------------------

class _HivHSI(HSI_Event, IndividualScopeEventMixin):
    """Base class for the HIV HSIs. Each subclass declares `HSI_DETAILS`: its TREATMENT_ID, its expected appointment
    footprint (or None, if the subclass defines `EXPECTED_APPT_FOOTPRINT` itself) and its ACCEPTED_FACILITY_LEVEL."""
    HSI_DETAILS = None

    def __init__(self, module, person_id):
        if type(self) is _HivHSI:
            raise NotImplementedError("_HivHSI is an abstract base class")
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Hiv)
        self.TREATMENT_ID, footprint, self.ACCEPTED_FACILITY_LEVEL = self.HSI_DETAILS
        if footprint is not None:
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint(footprint)


class HSI_Hiv_SelfTest(_HivHSI):
    """
    This is the HIV Self-test HSI.
    No consumables currently logged for HIV self-tests so counter can record numbers of tests given

    Self-tests are available from 2023 onwards and can be switched off via parameter selfttest_available
    Self-testing is scheduled via the regular poll and a positive result prompts a referral for a
    confirmatory test at a facility
    """
    HSI_DETAILS = ("Hiv_Test_Selftest", {"ConWithDCSA": 1}, "0")

    def apply(self, person_id, squeeze_factor):
        """Do the testing and referring to other services"""
        df = self.sim.population.props
        person = get_person_properties(df, person_id, ['hv_inf', 'is_alive'])
        p = self.module.parameters

        if not person["is_alive"]:
            return

        self.module.stored_selftest_numbers += 1

        # refer for confirmatory test if positive
        if person["hv_inf"] and p["selftest_sensitivity"] and p["linked_to_care_after_selftest"]:
            delay_days = round(int(
                self.module.rng.weibull(p["delay_from_selftest_to_facility_weibull_shape"])
                * p["delay_from_selftest_to_facility_weibull_scale"]
            ))
            _schedule_hsi(HSI_Hiv_TestAndRefer(person_id=person_id, module=self.module, referred_from="selftest"),
                          topen=self.sim.date + pd.DateOffset(days=delay_days))


class HSI_Hiv_TestAndRefer(_HivHSI):
    """
    This is the Test-and-Refer HSI. Individuals may seek an HIV test at any time. From this, they can be referred on to
    other services.
    This event is scheduled by:
        * the main event poll,
        * when someone presents for any care through a Generic HSI.
        * when an infant is born to an HIV-positive mother
    Following the test, they may or may not go on to present for uptake an HIV service: ART (if HIV-positive), VMMC (if
    HIV-negative and male) or PrEP (if HIV-negative and a female sex worker).
    If this event is called within another HSI, it may be desirable to limit the functionality of the HSI: do this
    using the arguments:
        * do_not_refer_if_neg=False : if the person is HIV-neg they will not be referred to VMMC or PrEP
        * suppress_footprint=True : the HSI will not have any footprint
    """
    HSI_DETAILS = ("Hiv_Test", {"VCTNegative": 1}, "1a")
    counter_for_test_not_available = 0  # (per-instance) number of times that the test was not available

    def __init__(
        self, module, person_id, do_not_refer_if_neg=False, suppress_footprint=False, referred_from=None,
    ):
        super().__init__(module, person_id)
        assert isinstance(do_not_refer_if_neg, bool) and isinstance(suppress_footprint, bool)
        self.do_not_refer_if_neg = do_not_refer_if_neg
        self.suppress_footprint = suppress_footprint
        self.referred_from = referred_from

    def apply(self, person_id, squeeze_factor):
        """Do the testing and referring to other services"""
        df = self.sim.population.props
        hiv_module: Hiv = self.module
        p = hiv_module.parameters
        health_system = self.sim.modules["HealthSystem"]

        if not df.at[person_id, "is_alive"]:
            return None

        # If person is diagnosed and on treatment do nothing do not occupy any resources;
        # if person has had test in last week, do not repeat test
        if (
            (df.at[person_id, "hv_diagnosed"] and (df.at[person_id, "hv_art"] != "not"))
            or (df.at[person_id, "hv_last_test_date"] >= (self.sim.date - DateOffset(
                days=p['hv_min_test_interval_days'])))
        ):
            return health_system.get_blank_appt_footprint()

        age_years = df.at[person_id, "age_years"]

        # Run test
        test_result = health_system.dx_manager.run_dx_test(
            dx_tests_to_run="hiv_early_infant_test" if age_years < p['age_max_hiv_early_infant_test_years']
            else "hiv_rapid_test",
            hsi_event=self)

        if test_result is None:
            # Test was not possible, set blank footprint and schedule another test (with a cap for number of repeat
            # tests; the current appointment is included in the count).
            self.counter_for_test_not_available += 1
            if self.counter_for_test_not_available <= p["hiv_healthseekingbehaviour_cap"]:
                _schedule_hsi(self, topen=self.sim.date + pd.DateOffset(days=p['hv_min_test_interval_days']))
            return self.make_appt_footprint({})

        # Update number of tests:
        hiv_module.record_hiv_test(person_id)

        hv_inf = df.at[person_id, "hv_inf"]

        # Log the test: line-list of summary information about each test
        logger.info(key='hiv_test', data={
            'age': age_years,
            'hiv_status': hv_inf,
            'hiv_diagnosed': df.at[person_id, 'hv_diagnosed'],
            'referred_from': self.referred_from,
            'person_id': person_id
        })

        # Offer services as needed:
        if test_result:
            # The test_result is HIV positive
            actual_appt_footprint = self.make_appt_footprint({"VCTPositive": 1})

            # Update diagnosis if the person is indeed HIV positive;
            if hv_inf:
                df.at[person_id, "hv_diagnosed"] = True
                hiv_module.do_when_hiv_diagnosed(person_id=person_id)

        else:
            # The test_result is HIV negative
            actual_appt_footprint = self.make_appt_footprint({"VCTNegative": 1})

            if not self.do_not_refer_if_neg:
                # dataframe for calling linear model predict()
                # only retrieve those properties used in this method and linear models
                person_df = df[[
                    'hv_inf',  # lm_behavchg, lm_circ, lm_prep
                    'sex',  # lm_circ, lm_prep
                    'li_is_circ',  # lm_circ
                    'li_is_sexworker',  # lm_prep
                    'hv_is_on_prep_oral', 'hv_is_on_prep_inj'  # lm_prep
                ]].loc[[person_id]]

                person = person_df.loc[person_id]

                # The test was negative: make referrals to other services:

                # Consider if the person's risk will be reduced by behaviour change counselling
                if hiv_module.lm["lm_behavchg"].predict(person_df, hiv_module.rng):
                    df.at[person_id, "hv_behaviour_change"] = True

                # If person is a man, and not circumcised, then consider referring to VMMC
                if (person["sex"] == "M") and (not person["li_is_circ"]):
                    if hiv_module.lm["lm_circ"].predict(person_df, hiv_module.rng, year=self.sim.date.year):
                        _schedule_hsi(HSI_Hiv_Circ(person_id=person_id, module=hiv_module))

                # If person is a woman and FSW, and not currently on PrEP then consider referring to PrEP
                # numbers available 2018 onwards
                if (person["sex"] == "F"
                    and person["li_is_sexworker"]
                    and not (person["hv_is_on_prep_oral"] or person["hv_is_on_prep_inj"])
                    and (self.sim.date.year >= p["prep_start_year"])
                    and hiv_module.lm["lm_prep"].predict(person_df, hiv_module.rng)
                ):
                    _schedule_hsi(HSI_Hiv_StartOrContinueOnPrep(
                        person_id=person_id, module=hiv_module, type_of_prep=hiv_module.choose_type_of_prep()))

        # Return the footprint. If it should be suppressed, return a blank footprint.
        return self.make_appt_footprint({}) if self.suppress_footprint else actual_appt_footprint


def _run_hiv_rapid_test(hsi_event, person_id):
    """Run the (confirmatory) HIV rapid test in an HSI; record the test for the person if it was performed."""
    test_result = hsi_event.sim.modules["HealthSystem"].dx_manager.run_dx_test(
        dx_tests_to_run="hiv_rapid_test", hsi_event=hsi_event)
    if test_result is not None:
        hsi_event.sim.modules["Hiv"].record_hiv_test(person_id)
    return test_result


class HSI_Hiv_Circ(_HivHSI):
    HSI_DETAILS = ("Hiv_Prevention_Circumcision", {"MaleCirc": 1}, '1b')
    number_of_occurrences = 0  # (per-instance) number of appointments, the current one included

    def apply(self, person_id, squeeze_factor):
        """ Do the circumcision for this man. If he is already circumcised, this is a follow-up appointment."""
        self.number_of_occurrences += 1  # The current appointment is included in the count.
        df = self.sim.population.props  # shortcut to the dataframe
        p = self.module.parameters

        person = get_person_properties(df, person_id, ['is_alive', 'li_is_circ'])

        # Do not run if the person is not alive
        if not person["is_alive"]:
            return

        # get confirmatory test
        _run_hiv_rapid_test(self, person_id)

        # if person not circumcised, perform the procedure
        if not person["li_is_circ"]:
            # Check/log use of consumables, if materials available, do circumcision and schedule follow-up appts
            # If materials not available, repeat the HSI, i.e., first appt.
            if self.get_consumables(item_codes=self.module.item_codes_for_consumables_required['circ']):
                # Update circumcision state and record for logger if VMMC performed
                df.at[person_id, "li_is_circ"] = True
                df.at[person_id, "hv_VMMC_in_last_year"] = True

                # Add used equipment
                self.add_equipment({'Drip stand', 'Stool, adjustable height', 'Autoclave',
                                    'Bipolar Diathermy Machine', 'Bed, adult', 'Trolley, patient'})

                # Schedule follow-up appts: first follow-up appt, 3 days from procedure; second, 7 days from procedure
                for delay in ('hiv_circ_procedure_first_followup_days', 'hiv_circ_procedure_second_followup_days'):
                    _schedule_hsi(self, topen=self.sim.date + DateOffset(days=p[delay]))

            elif self.number_of_occurrences <= p["hiv_healthseekingbehaviour_cap"]:
                # schedule repeating appt when consumables not available
                _schedule_hsi(
                    self, topen=self.sim.date + DateOffset(weeks=p['hiv_circ_cons_notavailable_retry_procedure_weeks']))


class HSI_Hiv_StartInfantProphylaxis(_HivHSI):
    HSI_DETAILS = ("Hiv_Prevention_Infant", {"Peds": 1, "VCTNegative": 1}, '1a')

    def __init__(self, module, person_id, referred_from, repeat_visits):
        super().__init__(module, person_id)
        self.referred_from = referred_from
        self.repeat_visits = repeat_visits

    def apply(self, person_id, squeeze_factor):
        """
        Start infant prophylaxis for this infant lasting for duration of breastfeeding
        or up to 18 months
        """
        df = self.sim.population.props
        p = self.module.parameters
        person = get_person_properties(df, person_id, ['hv_diagnosed', 'is_alive'])

        # Do not run if the child is not alive or is diagnosed with hiv;
        # if breastfeeding has ceased or child >18 months, no further prophylaxis required
        if (
            not person["is_alive"] or person["hv_diagnosed"]
            or (df.at[person_id, "nb_breastfeeding_status"] == "none")
            or (df.at[person_id, "age_years"] >= p['age_max_prophylaxis_years'])
        ):
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        # Check that infant prophylaxis is available and if it is, initiate:
        if self.get_consumables(item_codes={self.module.item_codes_for_consumables_required['infant_prep']: 63}):
            df.at[person_id, "hv_is_on_prep_oral"] = True

            # Schedule follow-up visit for 3 months time
            _schedule_hsi(HSI_Hiv_StartInfantProphylaxis(
                person_id=person_id, module=self.module, referred_from="repeat3months", repeat_visits=0),
                priority=1, topen=self.sim.date + DateOffset(months=p['infant_prophylaxis_followup_months']))

        else:
            # infant does not get NVP now but has repeat visit scheduled up to 5 times
            df.at[person_id, "hv_is_on_prep_oral"] = False

            if self.repeat_visits <= p["hiv_healthseekingbehaviour_cap"]:
                self.repeat_visits += 1

                # Schedule repeat visit for one week's time
                _schedule_hsi(HSI_Hiv_StartInfantProphylaxis(
                    person_id=person_id, module=self.module, referred_from="repeatNoCons",
                    repeat_visits=self.repeat_visits),
                    priority=1,
                    topen=self.sim.date + pd.DateOffset(days=p['infant_prophylaxis_cons_notavailable_retry_days']))

    def never_ran(self, *args, **kwargs):
        """This is called if this HSI was never run.
        Default the person to being off PrEP"""
        self.sim.population.props.at[self.target, "hv_is_on_prep_oral"] = False


class HSI_Hiv_StartOrContinueOnPrep(_HivHSI):
    HSI_DETAILS = ("Hiv_Prevention_Prep", {"PharmDispensing": 1, "VCTNegative": 1}, '1a')
    counter_for_drugs_not_available = 0  # (per-instance) number of times that the drugs were not available

    def __init__(self, module, person_id, type_of_prep):
        super().__init__(module, person_id)
        self.type_of_prep = type_of_prep

    def get_prep_column(self):
        return 'hv_is_on_prep_oral' if self.type_of_prep == 'oral' else 'hv_is_on_prep_inj'

    def apply(self, person_id, squeeze_factor):
        """Start PrEP for this person; or continue them on PrEP for 3 more months"""
        df = self.sim.population.props
        p = self.module.parameters
        person = get_person_properties(df, person_id, ['hv_diagnosed', 'is_alive'])
        prep_column = self.get_prep_column()
        days_on_prep_property = 'hv_days_on_oral_prep' if self.type_of_prep == 'oral' else 'hv_days_on_inj_prep'

        # Do not run if the person is not alive or is diagnosed with hiv
        if (not person["is_alive"]) or (person["hv_diagnosed"]):
            return

        # Run an HIV test
        test_result = self.sim.modules["HealthSystem"].dx_manager.run_dx_test(
            dx_tests_to_run="hiv_rapid_test", hsi_event=self)
        self.module.record_hiv_test(person_id)

        # If test is positive, flag as diagnosed and refer to ART
        if test_result is True:
            # label as diagnosed
            df.at[person_id, "hv_diagnosed"] = True

            # Do actions for when a person has been diagnosed with HIV
            self.module.do_when_hiv_diagnosed(person_id=person_id)

            return self.make_appt_footprint({"Over5OPD": 1, "VCTPositive": 1})

        # HIV test is negative - check that PrEP is available and if it is, initiate or continue PrEP:
        # 90 days supply oral tablets, injection lasts 8 weeks
        days_on_prep = p['initial_dispensation_period_months'] * 90 if self.type_of_prep == 'oral' else 56
        if self.get_consumables(item_codes={self.module.item_codes_for_consumables_required['prep']: days_on_prep}):
            df.at[person_id, prep_column] = True

            if df.at[person_id, "li_is_sexworker"]:
                df.at[person_id, f'{days_on_prep_property}_FSW'] += days_on_prep

            elif (
                (df.at[person_id, "sex"] == "F")
                and (p['age_min_agyw'] <= df.at[person_id, "age_years"] <= p['age_max_agyw'])
            ):
                df.at[person_id, f'{days_on_prep_property}_AGYW'] += days_on_prep

            # Schedule 'decision about whether to continue on PrEP'
            self.sim.schedule_event(
                Hiv_DecisionToContinueOnPrEP(person_id=person_id, module=self.module, type_of_prep=self.type_of_prep),
                self.sim.date + pd.DateOffset(days=days_on_prep),
            )

        else:
            # If PrEP is not available, the person will default and not be on PrEP
            df.at[person_id, prep_column] = False

            self.counter_for_drugs_not_available += 1  # The current appointment is included in the count.

            if self.counter_for_drugs_not_available <= p["hiv_healthseekingbehaviour_cap"]:
                # Schedule repeat visit for one week's time
                _schedule_hsi(self, priority=1,
                              topen=self.sim.date + pd.DateOffset(days=p['prep_cons_notavailable_retry_days']))

    def never_ran(self):
        """This is called if this HSI was never run.
        Default the person to being off PrEP"""
        self.sim.population.props.at[self.target, self.get_prep_column()] = False


class HSI_Hiv_StartOrContinueTreatment(_HivHSI):
    HSI_DETAILS = ("Hiv_Treatment", None, None)
    counter_for_drugs_not_available = 0  # (per-instance) number of times that the drugs were not available

    def __init__(self, module, person_id, facility_level_of_this_hsi):
        super().__init__(module, person_id)
        self.ACCEPTED_FACILITY_LEVEL = facility_level_of_this_hsi

    def apply(self, person_id, squeeze_factor):
        """This is a Health System Interaction Event - start or continue HIV treatment for 6 more months"""
        df = self.sim.population.props
        person = get_person_properties(
            df, person_id, ['hv_art', 'hv_arv_dispensing_interval', 'hv_date_last_ART', 'hv_diagnosed', 'hv_inf',
                            'is_alive', 'tb_diagnosed'])
        p = self.module.parameters
        hs = self.sim.modules["HealthSystem"]
        art_status_at_beginning_of_hsi = person["hv_art"]
        self.dispensation_interval = p['initial_dispensation_period_months']  # default

        if not person["is_alive"]:
            return

        # Confirm that the person is diagnosed (this should not run if they are not)
        assert person["hv_diagnosed"]

        # check whether person had Rx at least 3 months ago and is now due repeat prescription
        # alternate routes into testing/tx may mean person already has recent ARV dispensation
        if pd.notna(person["hv_arv_dispensing_interval"]) and (
            person["hv_date_last_ART"] > (self.sim.date - pd.DateOffset(months=person["hv_arv_dispensing_interval"]))
        ):
            return hs.get_blank_appt_footprint()

        # ------------------------- give ART ------------------------- #
        if art_status_at_beginning_of_hsi == "not":
            # after the test results, it can be guaranteed that the person is HIV-pos.
            assert person["hv_inf"]

            # Try to initiate the person onto ART:
            drugs_were_available = self.do_at_initiation(person_id)
        else:
            # Try to continue the person on ART:
            drugs_were_available = self.do_at_continuation(person_id)

        # if ART is available (1st item in drugs_were_available dict)
        if drugs_were_available.get('art', False):
            df.at[person_id, 'hv_date_last_ART'] = self.sim.date

            # If person has been placed/continued on ART, schedule decision about whether to continue on Treatment
            self.sim.schedule_event(
                Hiv_DecisionToContinueTreatment(person_id=person_id, module=self.module),
                self.sim.date + pd.DateOffset(months=self.dispensation_interval),
            )

        else:
            # ------------------------- if ART not available ------------------------- #
            # As drugs were not available, the person will default to being off ART (...if they were on ART at the
            # beginning of the HSI.)
            # NB. If the person was not on ART at the beginning of the HSI, then there is no need to stop them (which
            #  causes a new AIDSOnsetEvent to be scheduled.)
            self.counter_for_drugs_not_available += 1  # The current appointment is included in the count.

            if art_status_at_beginning_of_hsi != "not":
                self.module.stops_treatment(person_id)

            if self.module.rng.random_sample() <= p['probability_of_seeking_further_art_appointment_if_drug_not_available']:
                # add in referral straight back to tx
                # if defaulting, seek another treatment appointment in 6 months
                _schedule_hsi(HSI_Hiv_StartOrContinueTreatment(
                    person_id=person_id, module=self.module, facility_level_of_this_hsi="1a"),
                    topen=self.sim.date + pd.DateOffset(months=p['art_drug_notavailable_default_retry_months']))

            # If person 'decides to' seek another treatment appointment,
            # schedule a new HSI appointment for next month
            # NB. With a probability of 1.0, this will keep occurring,
            # if person has already tried unsuccessfully to get ART at level 1a 2 times
            #  then refer to level 1b
            elif self.counter_for_drugs_not_available <= p['art_level1a_healthseekingbehaviour_cap']:
                # repeat attempt for ARVs at level 1a
                _schedule_hsi(
                    self, topen=self.sim.date + pd.DateOffset(months=p['art_level1a_appointment_delay_months']))

            else:
                # refer to higher facility level
                _schedule_hsi(HSI_Hiv_StartOrContinueTreatment(
                    person_id=person_id, module=self.module, facility_level_of_this_hsi="2"),
                    topen=self.sim.date + pd.DateOffset(days=p['art_level1b_appointment_delay_days']))

        # also screen for tb
        if "Tb" in self.sim.modules and not person["tb_diagnosed"]:
            _schedule_hsi(tb.HSI_Tb_ScreeningAndRefer(person_id=person_id, module=self.sim.modules["Tb"]))

    def do_at_initiation(self, person_id):
        """Things to do when this the first appointment ART"""
        df = self.sim.population.props
        person = get_person_properties(df, person_id, ['age_years'])

        # assign dispensation period of 1 month for first prescription
        self.dispensation_interval = 1

        # Check if drugs are available, and provide drugs
        # this will return a dict where the first item is ART and the second is cotrimoxazole
        drugs_available = self.get_drugs(age_of_person=person["age_years"],
                                         dispensation_interval=self.dispensation_interval)

        # ART is first item in drugs_available dict
        if drugs_available.get('art', False):

            # get confirmatory test
            _run_hiv_rapid_test(self, person_id)

            # Assign person to be suppressed or un-suppressed viral load
            # (If person is VL suppressed This will prevent the Onset of AIDS, or an AIDS death if AIDS has already
            # onset)
            vl_status = self.determine_vl_status(age_of_person=person["age_years"], df=df)

            df.at[person_id, "hv_art"] = vl_status
            df.at[person_id, "hv_date_treated"] = self.sim.date
            df.at[person_id, "hv_arv_dispensing_interval"] = self.dispensation_interval

            # If VL suppressed, remove any symptoms caused by this module
            if vl_status == "on_VL_suppressed":
                self.sim.modules["SymptomManager"].clear_symptoms(person_id=person_id, disease_module=self.module)

        # if cotrimoxazole is available
        if drugs_available.get('cotrim', False):
            df.at[person_id, "hv_on_cotrimoxazole"] = True

        # Consider if TB preventive therapy should start
        self.consider_tb(person_id)

        return drugs_available

    def do_at_continuation(self, person_id):
        """Things to do when the person is already on ART"""
        df = self.sim.population.props
        person = df.loc[person_id]
        p = self.module.parameters
        is_suppressed = person["hv_art"] == "on_VL_suppressed"  # returns true if suppressed

        # default to person stopping cotrimoxazole
        df.at[person_id, "hv_on_cotrimoxazole"] = False

        # numbers look up dispensation length, DSD from 2021 onwards, else stick with default
        currently_breastfeeding = ((df["mother_id"] == person_id) & (df["nb_breastfeeding_status"] != "none")).any()

        if self.sim.date.year >= 2021:
            self.dispensation_interval = self.module.get_art_dispensation_length(
                year=self.sim.date.year, person=person, currently_breastfeeding=currently_breastfeeding)

        # Check if drugs are available and provide drugs:
        drugs_available = self.get_drugs(age_of_person=person["age_years"],
                                         dispensation_interval=self.dispensation_interval)

        if not drugs_available.get('art', False):
            # if ART not available for full dispensation length, check if one month available
            self.dispensation_interval = 1
            drugs_available = self.get_drugs(age_of_person=person["age_years"],
                                             dispensation_interval=self.dispensation_interval)

        # if cotrimoxazole is available, update person's property
        if drugs_available.get('cotrim', False):
            df.at[person_id, "hv_on_cotrimoxazole"] = True

        # store new dispensation length for person
        df.at[person_id, 'hv_arv_dispensing_interval'] = self.dispensation_interval

        # Viral Load Monitoring (or TDF test if switching)
        if drugs_available.get('art', False) and self.module.vl_testing_available_by_year[self.sim.date.year]:

            test_probability, test_type = self.decide_test_policy(person_id)

            if self.module.rng.random_sample() < test_probability:

                if test_type == 'TDF':
                    tdf_result = self.module.perform_tdf_test(is_suppressed=is_suppressed)

                    if not tdf_result and person["hv_art"] == "on_not_VL_suppressed":
                        # schedule Adherence Counselling - no delay
                        self.sim.schedule_event(
                            Hiv_AdherenceCounselling(person_id=person_id, module=self.module), self.sim.date)
                    self.module.stored_tdf_numbers += 1

                elif test_type == 'VL' and self.get_consumables(
                        self.module.item_codes_for_consumables_required['vl_measurement']):

                    # logic around unsuppressed person receiving and acting on result
                    if person["hv_art"] == "on_not_VL_suppressed":
                        q = p["prob_receive_viral_load_test_result"] * p["sensitivity_viral_load_test"]

                        if self.module.rng.random_sample() < q:
                            delay_months = self.module.rng.randint(3, 7)
                            self.sim.schedule_event(
                                Hiv_AdherenceCounselling(person_id=person_id, module=self.module),
                                self.sim.date + pd.DateOffset(months=delay_months),
                            )

                    logger.info(key='hiv_VLtest', data={'adult': person['age_years'] >= 15, 'person_id': person_id})

        return drugs_available

    def determine_vl_status(self, age_of_person, df):
        """Helper function to determine the VL status that the person will have.
        Return what will be the status of "hv_art"
        """
        prob_vs = self.module.prob_viral_suppression(df=df, year=self.sim.date.year, age_of_person=age_of_person)
        return "on_VL_suppressed" if (self.module.rng.random_sample() < prob_vs) else "on_not_VL_suppressed"

    def decide_test_policy(self, person_id):
        """
        Decide (a) the probability a person is offered a VL test this encounter,
        and (b) which test ('VL', 'TDF').
        """
        df = self.sim.population.props
        person = get_person_properties(df, person_id, ['age_years', 'hv_arv_dispensing_interval', 'is_pregnant'])
        p = self.module.parameters

        # 1) Choose test type
        test_type = 'TDF' if p['tdf_test_replace_vl_test'] else 'VL'

        # 2) Base probability from dispensing / VL interval, clamped to [0,1]
        test_prob = person['hv_arv_dispensing_interval'] / p['interval_for_viral_load_measurement_months']
        test_prob = max(0.0, min(1.0, test_prob))

        if p['targeted_adherence_monitoring'] and not (person['age_years'] < 30 or person['is_pregnant']):
            test_prob = 0

        return test_prob, test_type

    def get_drugs(self, age_of_person, dispensation_interval):
        """Helper function to get the ART according to the age of the person being treated. Returns dict to indicate
        whether individual drugs were available"""
        p = self.module.parameters
        dispensation_days = 30 * dispensation_interval

        # Formulation (and daily units of ART and cotrimoxazole) for young children, older children or adults
        if age_of_person < p["ART_age_cutoff_young_child"]:
            regimen, art_units, cotrim_units = "First line ART regimen: young child", 2, 240
        elif age_of_person <= p["ART_age_cutoff_older_child"]:
            regimen, art_units, cotrim_units = "First line ART regimen: older child", 3, 480
        else:
            regimen, art_units, cotrim_units = "First-line ART regimen: adult", 1, 960

        codes = self.module.item_codes_for_consumables_required
        art, cotrim = list(self.get_consumables(
            item_codes={codes[regimen]: dispensation_days * art_units},
            optional_item_codes={codes[f"{regimen}: cotrimoxazole"]: dispensation_days * cotrim_units},
            return_individual_results=True,
        ).values())[:2]

        # add drug names to dict
        return {'art': art, 'cotrim': cotrim}

    def consider_tb(self, person_id):
        """
        screen for tb
        Consider whether IPT is needed at this time. This is run only when treatment is initiated.
        """
        if "Tb" in self.sim.modules:
            self.sim.modules["Tb"].consider_ipt_for_those_initiating_art(person_id=person_id)

    def never_ran(self):
        """This is called if this HSI was never run.
        * Default the person to being off ART.
        * Determine if they will re-seek care themselves in the future:
        """
        # stop treatment for this person
        person_id = self.target
        self.module.stops_treatment(person_id)
        p = self.module.parameters

        # sample whether person will seek further appt
        if self.module.rng.random_sample() < p[
                "probability_of_seeking_further_art_appointment_if_appointment_not_available"]:
            _schedule_hsi(
                HSI_Hiv_StartOrContinueTreatment(person_id=person_id, module=self.module, facility_level_of_this_hsi="1a"),
                priority=1,
                topen=self.sim.date + pd.DateOffset(
                    days=p['seek_further_art_appointment_if_appointment_not_available_min_delay_days']),
                tclose=self.sim.date + pd.DateOffset(
                    days=p['seek_further_art_appointment_if_appointment_not_available_max_delay_days']))

    @property
    def EXPECTED_APPT_FOOTPRINT(self):
        """Returns the appointment footprint for this person according to their current status:
         * `NewAdult` for an adult, newly starting treatment
         * `EstNonCom` for an adult, re-starting treatment or already on treatment
         (NB. This is an appointment type that assumes that the patient does not have complications.)
         * `Peds` for a child - whether newly starting or already on treatment
        """
        person_id = self.target
        df = self.sim.population.props

        if df.at[person_id, 'age_years'] < self.module.parameters['age_threshold_child_adult_distinction']:
            return self.make_appt_footprint({"Peds": 1})  # Child

        if (df.at[person_id, 'hv_art'] == "not") & (pd.isna(df.at[person_id, 'hv_date_treated'])):
            return self.make_appt_footprint({"NewAdult": 1})  # Adult newly starting treatment
        else:
            return self.make_appt_footprint({"EstNonCom": 1})  # Adult already on treatment


class HSI_Hiv_EndOfLifeCare(_HivHSI):
    """
    this is a hospital stay for terminally-ill patients with AHD
    it does not affect disability weight or probability of death
    no consumables are logged but health system capacity (HR) is allocated
    there are no consequences if hospital bed is not available as person has scheduled death
    already within 2 weeks
    """
    HSI_DETAILS = ("Hiv_PalliativeCare", {}, "2")

    def __init__(self, module, person_id, beddays=None):
        super().__init__(module, person_id)
        if beddays is None:
            beddays = module.parameters['aids_death_beddays_default']
        self.beddays = beddays
        self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint({"general_bed": self.beddays})

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        if not df.at[person_id, "is_alive"] or df.at[person_id, "hv_art"] == "virally_suppressed":
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        logger.debug(key="message", data=f"HSI_Hiv_EndOfLifeCare: inpatient admission for {person_id}")


# ---------------------------------------------------------------------------
#   Logging
# ---------------------------------------------------------------------------


class HivLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """ Log Current status of the population, every year
        """
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))

    def apply(self, population):
        # get some summary statistics
        df = population.props
        now = self.sim.date
        since_last_log = now - DateOffset(months=self.repeat)

        def n(mask):
            """Number of persons for which the mask is True"""
            return len(df.index[mask])

        def ratio(numerator_mask, denominator_mask, default=0):
            """Ratio of numbers of persons for which each mask is True, or `default` if the denominator is zero"""
            denominator = n(denominator_mask)
            return n(numerator_mask) / denominator if denominator else default

        alive = df.is_alive
        alive_inf = df.hv_inf & alive
        is_adult = df.age_years >= 15
        is_child = df.age_years < 15
        age_1549 = df.age_years.between(15, 49)
        is_male = df.sex == "M"
        is_female = df.sex == "F"
        new_inf = alive & (df.hv_date_inf >= since_last_log)

        # ------------------------------------ SUMMARIES ------------------------------------
        # hiv prev among female sex workers (aged 15-49)
        fsw_1549 = alive & df.li_is_sexworker & is_female & age_1549
        n_fsw = n(fsw_1549)

        logger.info(
            key="summary_inc_and_prev_for_adults_and_children_and_fsw",
            description="Summary of HIV among adult (15+ and 15-49) and children (0-14s) and female sex workers"
                        " (15-49)",
            data={
                "pop_male_15plus": n(alive & is_adult & is_male),
                "pop_female_15plus": n(alive & is_adult & is_female),
                "pop_child": n(alive & is_child),
                "pop_total": n(alive),
                "male_plhiv_15plus": n(alive_inf & is_adult & is_male),
                "female_plhiv_15plus": n(alive_inf & is_adult & is_female),
                "child_plhiv": n(alive_inf & is_child),
                "total_plhiv": n(alive_inf),
                "hiv_prev_adult_15plus": ratio(alive_inf & is_adult, alive & is_adult),
                "hiv_prev_adult_1549": ratio(alive_inf & age_1549, alive & age_1549),
                "hiv_prev_child": ratio(alive_inf & is_child, alive & is_child),
                # incidence in the period since the last log for 15+, 15-49 and 0-14 year-olds (denominator is
                # approximate)
                "hiv_adult_inc_15plus": ratio(new_inf & is_adult, alive & is_adult),
                "n_new_infections_adult_1549": n(new_inf & age_1549),
                "hiv_adult_inc_1549": ratio(new_inf & age_1549, alive & age_1549),
                "hiv_child_inc": ratio(new_inf & is_child, alive & is_child),
                "hiv_prev_fsw": 0 if n_fsw == 0 else n(fsw_1549 & df.hv_inf) / n_fsw,
            },
        )

        # ------------------------------------ PREVALENCE BY AGE and SEX  ------------------------------------

        # Prevalence by Age/Sex (to make every category be output, do separately by 'sex')
        prev_by_age_and_sex = {}
        for sex in ["F", "M"]:
            hv_inf_by_age = df.loc[df.sex == sex].groupby(by=["age_range"])["hv_inf"]
            prev_by_age_and_sex[sex] = (hv_inf_by_age.sum() / hv_inf_by_age.count()).to_dict()

        logger.info(
            key="prev_by_age_and_sex",
            data=prev_by_age_and_sex,
            description="Prevalence of HIV split by age and sex",
        )

        # prevalence and incidence by age-group and sex
        sexes = {"male": is_male, "female": is_female}
        age_groups = {"1524": df.age_years.between(15, 24), "2549": df.age_years.between(25, 49)}
        data = {f"{sex}_prev_{age}": ratio(alive_inf & in_age & of_sex, alive & in_age & of_sex)
                for sex, of_sex in sexes.items() for age, in_age in age_groups.items()}
        data["total_prev"] = n(alive_inf) / n(alive)
        for sex, of_sex in sexes.items():
            for age, in_age in {**age_groups, **({"1549": age_1549} if sex == "male" else {})}.items():
                data[f"n_new_infections_{sex}_{age}"] = n(new_inf & in_age & of_sex)
        for sex, of_sex in sexes.items():
            for age, in_age in age_groups.items():
                data[f"{sex}_inc_{age}"] = ratio(new_inf & in_age & of_sex, alive & in_age & of_sex)

        logger.info(
            key="infections_by_2age_groups_and_sex",
            data=data,
            description="HIV infections split by 2 age-groups age and sex",
        )
        logger.info(
            key="prev_by_age_and_sex",
            data=prev_by_age_and_sex,
            description="Prevalence of HIV split by age and sex",
        )

        # ------------------------------------ TESTING ------------------------------------
        # testing can happen through lm[spontaneous_testing] or symptom-driven or ANC or TB
        tested_in_last_year = (df.hv_number_tests > 0) & (df.hv_last_test_date >= since_last_log)

        # proportion of adult population tested in past year
        tested = ratio(alive & tested_in_last_year & is_adult, alive & is_adult)

        # proportion of adult population tested in past year by sex
        # (NB. the number of adults tested which is logged is that for the last sex in this loop)
        testing_by_sex = {}
        for sex in ["F", "M"]:
            n_tested = n((df.sex == sex) & tested_in_last_year & is_adult)
            n_pop = n((df.sex == sex) & is_adult)
            testing_by_sex[sex] = n_tested / n_pop if n_pop else 0

        # per_capita_testing_rate: number of tests administered divided by population
        current_testing_rate = self.module.per_capita_testing_rate()

        # testing yield: number positive results divided by number tests performed
        # if person has multiple tests in one year, will only count 1
        testing_yield = ratio(df.hv_inf & tested_in_last_year, tested_in_last_year)

        # ------------------------------------ TREATMENT ------------------------------------
        def treatment_counts(subset):
            # total number of subset (subset is a true/false series)
            count = subset.sum()
            # proportion of subset living with HIV that are diagnosed:
            proportion_diagnosed = (subset & df.hv_diagnosed).sum() / count if count > 0 else 0.0
            # proportions of subset living with HIV on treatment:
            art = (subset & (df.hv_art != "not")).sum()
            art_cov = art / count if count > 0 else 0.0
            # proportion of subset on treatment that have good VL suppression
            art_vs = (subset & (df.hv_art == "on_VL_suppressed")).sum()
            art_cov_vs = art_vs / art if art > 0 else 0.0
            return proportion_diagnosed, art_cov, art_cov_vs

        dx_adult, art_cov_adult, art_cov_vs_adult = treatment_counts(alive_inf & is_adult)
        dx_children, art_cov_children, art_cov_vs_children = treatment_counts(alive_inf & is_child)

        alive_on_art = alive & (df.hv_art != "not")
        n_on_art_male_15plus = n(alive_on_art & is_adult & is_male)
        n_on_art_female_15plus = n(alive_on_art & is_adult & is_female)
        n_on_art_children = n(alive_on_art & is_child)

        # ------------------------------------ PREP AMONG FSW ------------------------------------
        fsw_15plus = alive & df.li_is_sexworker & is_adult
        prop_fsw_on_prep = (
            0 if n_fsw == 0 else n(fsw_15plus & (df.hv_is_on_prep_oral | df.hv_is_on_prep_inj)) / n(fsw_15plus)
        ) if n(fsw_15plus) else 0

        # ------------------------------------ MALE CIRCUMCISION ------------------------------------
        # NB. Among adult men
        adult_men = alive & is_male & is_adult

        logger.info(
            key="hiv_program_coverage",
            description="Coverage of interventions for HIV among adult (15+) and children (0-14s)",
            data={
                "number_adults_tested": n_tested,
                "prop_tested_adult": tested,
                "prop_tested_adult_male": testing_by_sex["M"],
                "prop_tested_adult_female": testing_by_sex["F"],
                "per_capita_testing_rate": current_testing_rate,
                "testing_yield": testing_yield,
                "dx_adult": dx_adult,
                "dx_childen": dx_children,
                "art_coverage_adult": art_cov_adult,
                "art_coverage_adult_VL_suppression": art_cov_vs_adult,
                "art_coverage_child": art_cov_children,
                "art_coverage_child_VL_suppression": art_cov_vs_children,
                "n_on_art_total": n_on_art_male_15plus + n_on_art_female_15plus + n_on_art_children,
                "n_on_art_male_15plus": n_on_art_male_15plus,
                "n_on_art_female_15plus": n_on_art_female_15plus,
                "n_on_art_children": n_on_art_children,
                "n_tdf_tests_performed": self.module.stored_tdf_numbers,
                "n_selftests_performed": self.module.stored_selftest_numbers,
                # proportion of adults (15+) exposed to behaviour change intervention
                "prop_adults_exposed_to_behav_intv": ratio(alive & df.hv_behaviour_change & is_adult, alive & is_adult),
                "prop_fsw_on_prep": prop_fsw_on_prep,
                # person-years on PrEP among FSW and AGYW
                "PY_PREP_ORAL_AGYW": df["hv_days_on_oral_prep_AGYW"].sum() / 365,
                "PY_PREP_ORAL_FSW": df["hv_days_on_oral_prep_FSW"].sum() / 365,
                "PY_PREP_INJ_AGYW": df["hv_days_on_inj_prep_AGYW"].sum() / 365,
                "PY_PREP_INJ_FSW": df["hv_days_on_inj_prep_FSW"].sum() / 365,
                "prop_men_circ": ratio(adult_men & df.li_is_circ, adult_men),
                "N_NewVMMC": n(df.hv_VMMC_in_last_year & is_adult),
                "Total_M_circ": n(adult_men & df.li_is_circ),
            },
        )
        # after logger, reset yearly logged properties
        for column, value in (("hv_VMMC_in_last_year", False), ("hv_days_on_oral_prep_AGYW", 0),
                              ("hv_days_on_inj_prep_AGYW", 0)):
            df[column] = value
        self.module.stored_tdf_numbers = 0
        self.module.stored_selftest_numbers = 0

        # ------------------------------------ Multi-month dispensing ------------------------------------
        # Filter denominator: alive, HIV-infected, and on ART
        denominator = df[df.is_alive & df.hv_inf & (df.hv_art != 'not')].copy()

        # Define group masks (breastfeeding mothers, and pregnant women, are excluded from the adult_female group)
        adult_women = (denominator["sex"] == "F") & (denominator["age_years"] >= 15)
        pregnant = adult_women & (denominator["is_pregnant"])
        breastfeeding = adult_women & denominator.index.isin(
            df.loc[df['nb_breastfeeding_status'] != 'none', 'mother_id'].dropna().unique())
        group_masks = {
            "child": denominator["age_years"] < 15, "pregnant_women": pregnant, "breastfeeding_women": breastfeeding,
            "adult_female": adult_women & ~(pregnant | breastfeeding),
            "adult_male": (denominator['sex'] == 'M') & (denominator['age_years'] >= 15),
        }

        # Assign group labels
        group_labels = pd.Series(index=denominator.index, dtype='object')
        for group, mask in group_masks.items():
            group_labels.loc[mask] = group
        group_labels = group_labels.dropna()

        # Filter and annotate the working dataframe
        grouped_df = denominator.loc[group_labels.index].assign(group=group_labels).copy()

        # Dispensing interval categories: ensure 'interval' is a Categorical with all possible levels
        dispense_labels = ['<3', '3-5', '6+']
        grouped_df['interval'] = pd.Categorical(
            pd.cut(grouped_df['hv_arv_dispensing_interval'], bins=[-float('inf'), 3, 6, float('inf')],
                   labels=dispense_labels, right=False),
            categories=dispense_labels
        )

        # Full index (of all groups) to ensure consistent logging keys across time
        full_index = pd.MultiIndex.from_product([list(group_masks), dispense_labels], names=['group', 'interval'])

        # Crosstab with full index reindexing
        prop_series = (
            pd.crosstab(grouped_df['group'], grouped_df['interval'], normalize='index')
            .reindex(columns=dispense_labels, fill_value=0)
            .stack()
            .reindex(full_index, fill_value=0)
        )

        # Log results
        logger.info(
            key="arv_dispensing_intervals",
            data=flatten_multi_index_series_into_dict_for_logging(prop_series),
            description="Proportion of people by ARV dispensing interval categories (<3, 3-5, 6+ months)"
        )


# ---------------------------------------------------------------------------
#   Debugging / Checking Events
# ---------------------------------------------------------------------------


class HivCheckPropertiesEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=1))  # runs every month

    def apply(self, population):
        self.module.check_config_of_properties()


# ---------------------------------------------------------------------------
#   Helper functions for analysing outputs
# ---------------------------------------------------------------------------


def set_age_group(ser):
    AGE_RANGE_CATEGORIES, AGE_RANGE_LOOKUP = create_age_range_lookup(
        min_age=demography.MIN_AGE_FOR_RANGE,
        max_age=demography.MAX_AGE_FOR_RANGE,
        range_size=demography.AGE_RANGE_SIZE,
    )
    ser = ser.astype("category")
    AGE_RANGE_CATEGORIES_filtered = [a for a in AGE_RANGE_CATEGORIES if a in ser.values]
    return ser.cat.reorder_categories(AGE_RANGE_CATEGORIES_filtered)


def map_to_age_group(ser):
    AGE_RANGE_CATEGORIES, AGE_RANGE_LOOKUP = create_age_range_lookup(
        min_age=demography.MIN_AGE_FOR_RANGE,
        max_age=demography.MAX_AGE_FOR_RANGE,
        range_size=demography.AGE_RANGE_SIZE,
    )
    return set_age_group(ser.map(AGE_RANGE_LOOKUP))


def unpack_raw_output_dict(raw_dict):
    x = pd.DataFrame.from_dict(data=raw_dict, orient="index")
    x.reset_index(inplace=True)
    x.rename(columns={"index": "age_group", 0: "value"}, inplace=True)
    x["age_group"] = set_age_group(x["age_group"])
    return x


# ---------------------------------------------------------------------------
#   Dummy Version of the Module
# ---------------------------------------------------------------------------


class DummyHivModule(Module):
    """Dummy HIV Module - it's only job is to create and maintain the 'hv_inf' and 'hv_art' properties.
    This can be used in test files."""

    INIT_DEPENDENCIES = {"Demography"}
    ALTERNATIVE_TO = {"Hiv"}

    PROPERTIES = {
        "hv_inf": Property(Types.BOOL, "DUMMY version of the property for hv_inf"),
        "hv_art": Property(Types.CATEGORICAL, "DUMMY version of the property for hv_art.",
                           categories=["not", "on_VL_suppressed", "on_not_VL_suppressed"]),
        "hv_diagnosed": Property(Types.BOOL, "DUMMY version of the property for hv_diagnosed.",
                                 categories=["not", "on_VL_suppressed", "on_not_VL_suppressed"]),
    }

    def __init__(self, name=None, hiv_prev=0.1, art_cov=0.75):
        super().__init__(name)
        self.hiv_prev = hiv_prev
        self.art_cov = art_cov

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        pass

    def initialise_population(self, population):
        df = population.props
        df.loc[df.is_alive, "hv_inf"] = self.rng.rand(sum(df.is_alive)) < self.hiv_prev
        df.loc[(df.is_alive & df.hv_inf), "hv_art"] = pd.Series(
            self.rng.rand(sum(df.is_alive & df.hv_inf)) < self.art_cov).replace(
            {True: "on_VL_suppressed", False: "not"}).values
        df.loc[(df.is_alive & df.hv_inf), "hv_diagnosed"] = (
            self.rng.random_sample(len(df.loc[(df.is_alive & df.hv_inf)])) < 0.5)

    def initialise_simulation(self, sim):
        pass

    def on_birth(self, mother, child):
        df = self.sim.population.props
        df.at[child, "hv_inf"] = self.rng.rand() < self.hiv_prev

        if df.at[child, "hv_inf"]:
            df.at[child, "hv_art"] = "on_VL_suppressed" if self.rng.rand() < self.art_cov else "not"
            df.at[child, "hv_diagnosed"] = self.rng.rand() < 0.5
