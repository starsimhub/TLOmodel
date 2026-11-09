"""
    This module schedules TB infection and natural history
    It schedules TB treatment and follow-up appointments along with preventive therapy
    for eligible people (HIV+ and paediatric contacts of active TB cases
"""
from functools import reduce
from pathlib import Path
from typing import Optional

import pandas as pd

from tlo import Date, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata, hiv
from tlo.methods.causes import Cause
from tlo.methods.dxmanager import DxTest
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.symptommanager import Symptom
from tlo.util import (
    get_person_properties,
    parse_csv_values_for_columns_with_mixed_datatypes,
    random_date,
    read_csv_files,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Default values of the properties for persons at initialisation and at birth
_PROPERTY_DEFAULTS = {
    "tb_inf": "uninfected", "tb_strain": "none", "tb_date_latent": pd.NaT, "tb_scheduled_date_active": pd.NaT,
    "tb_date_active": pd.NaT, "tb_smear": False,
    # ------------------ testing status ------------------ #
    "tb_date_tested": pd.NaT, "tb_diagnosed": False, "tb_date_diagnosed": pd.NaT, "tb_diagnosed_mdr": False,
    # ------------------ treatment status ------------------ #
    "tb_on_treatment": False, "tb_date_treated": pd.NaT, "tb_treatment_regimen": "none", "tb_ever_treated": False,
    "tb_treatment_failure": False, "tb_on_ipt": False, "tb_date_ipt": pd.NaT,
}

# Values of the dummy HIV properties used if the Hiv module is not registered
_DUMMY_HIV_PROPERTIES = {"hv_inf": False, "sy_aids_symptoms": 0, "hv_art": "not"}


def _run_dx_test(hsi_event, dx_test):
    """Run a diagnostic test as part of an HSI event and return the result."""
    return hsi_event.sim.modules["HealthSystem"].dx_manager.run_dx_test(dx_tests_to_run=dx_test, hsi_event=hsi_event)


def _smear_specific_test(prefix, smear_status):
    """Name of the diagnostic test whose sensitivity/specificity is specific to the person's smear status."""
    return f"{prefix}_smear_{'positive' if smear_status else 'negative'}"


class Tb(Module):
    """Set up the baseline population with TB prevalence"""

    def __init__(self, name=None, run_with_checks=False):
        super().__init__(name)

        self.daly_wts = dict()
        self.lm = dict()
        self.footprints_for_consumables_required = dict()
        self.symptom_list = {"fever", "respiratory_symptoms", "fatigue", "night_sweats"}
        self.district_list = list()
        self.item_codes_for_consumables_required = dict()

        assert isinstance(run_with_checks, bool)
        self.run_with_checks = run_with_checks

        # tb outputs needed for calibration/
        keys = ["date", "num_new_active_tb", "tbPrevLatent"]
        # initialise empty dict with set keys
        self.tb_outputs = {k: [] for k in keys}

    INIT_DEPENDENCIES = {"Demography", "HealthSystem", "Lifestyle", "SymptomManager", "Epi"}

    OPTIONAL_INIT_DEPENDENCIES = {"HealthBurden", "Hiv"}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        "TB": Cause(gbd_causes="Tuberculosis", label="TB (non-AIDS)"),
        "AIDS_TB": Cause(gbd_causes="HIV/AIDS", label="AIDS"),
    }

    CAUSES_OF_DISABILITY = {
        "TB": Cause(gbd_causes="Tuberculosis", label="TB (non-AIDS)"),
    }

    # Declaration of the specific symptoms that this module will use
    SYMPTOMS = {"fatigue", "night_sweats"}

    PROPERTIES = {
        # ------------------ natural history ------------------ #
        "tb_inf": Property(Types.CATEGORICAL, categories=["uninfected", "latent", "active"], description="tb status"),
        "tb_strain": Property(
            Types.CATEGORICAL,
            categories=["none", "ds", "mdr"],
            description="tb strain: drug-susceptible (ds) or multi-drug resistant (mdr)",
        ),
        "tb_date_latent": Property(Types.DATE, "Date acquired tb infection (latent stage)"),
        "tb_scheduled_date_active": Property(Types.DATE, "Date active tb is scheduled to start"),
        "tb_date_active": Property(Types.DATE, "Date active tb started"),
        "tb_smear": Property(Types.BOOL, "smear positivity with active infection: False=negative, True=positive"),
        # ------------------ testing status ------------------ #
        "tb_date_tested": Property(Types.DATE, "Date of last tb test"),
        "tb_diagnosed": Property(Types.BOOL, "person has current diagnosis of active tb"),
        "tb_date_diagnosed": Property(Types.DATE, "date most recent tb diagnosis"),
        "tb_diagnosed_mdr": Property(Types.BOOL, "person has current diagnosis of active mdr-tb"),
        # ------------------ treatment status ------------------ #
        "tb_on_treatment": Property(Types.BOOL, "on tb treatment regimen"),
        "tb_date_treated": Property(Types.DATE, "date most recent tb treatment started"),
        "tb_treatment_regimen": Property(
            Types.CATEGORICAL,
            categories=["none", "tb_tx_adult", "tb_tx_child", "tb_retx_adult", "tb_retx_child", "tb_mdrtx"],
            description="current tb treatment regimen",
        ),
        "tb_ever_treated": Property(Types.BOOL, "if ever treated for active tb"),
        "tb_treatment_failure": Property(Types.BOOL, "failed first line tb treatment"),
        "tb_treated_mdr": Property(Types.BOOL, "on tb treatment MDR regimen"),
        "tb_date_treated_mdr": Property(Types.DATE, "date tb MDR treatment started"),
        "tb_on_ipt": Property(Types.BOOL, "if currently on ipt"),
        "tb_date_ipt": Property(Types.DATE, "date ipt started"),
    }

    PARAMETERS = {
        # ------------------ baseline population ------------------ #
        "prop_mdr2010": Parameter(Types.REAL, "Proportion of active tb cases with multidrug resistance in 2010"),
        # ------------------ workbooks ------------------ #
        "who_incidence_estimates": Parameter(Types.REAL, "WHO estimated active TB incidence per 100,000 population"),
        "followup_times": Parameter(Types.DATA_FRAME, "times(weeks) tb treatment monitoring required after tx start"),
        "tb_high_risk_distr": Parameter(Types.LIST, "list of ten high-risk districts"),
        "ipt_coverage": Parameter(
            Types.DATA_FRAME, "national estimates of coverage of IPT in PLHIV and paediatric contacts"),
        # ------------------ natural history ------------------ #
        "incidence_active_tb_2010": Parameter(Types.REAL, "incidence of active tb in 2010 in all ages"),
        "rr_tb_child": Parameter(Types.REAL, "relative risk of tb infection if under 16 years of age"),
        "monthly_prob_relapse_tx_complete": Parameter(
            Types.REAL, "monthly probability of relapse once treatment complete"),
        "monthly_prob_relapse_tx_incomplete": Parameter(
            Types.REAL, "monthly probability of relapse if treatment incomplete"),
        "monthly_prob_relapse_2yrs": Parameter(
            Types.REAL, "monthly probability of relapse 2 years after treatment complete"),
        "rr_relapse_hiv": Parameter(Types.REAL, "relative risk of relapse for HIV-positive people"),
        "rr_relapse_diabetes": Parameter(
            Types.REAL, "relative risk of relapse for people with diabetes (treated/untreated)"),
        # ------------------ active disease ------------------ #
        "scaling_factor_WHO": Parameter(
            Types.REAL,
            "scaling factor applied to WHO estimates to account for the impact of interventions in place"),
        "duration_active_disease_years": Parameter(Types.REAL, "duration of active disease from onset to cure or death"),
        # ------------------ clinical features ------------------ #
        "prop_smear_positive": Parameter(Types.REAL, "proportion of new active cases that will be smear-positive"),
        "prop_smear_positive_hiv": Parameter(
            Types.REAL, "proportion of hiv+ active tb cases that will be smear-positive"),
        # ------------------ mortality ------------------ #
        # untreated
        "death_rate_smear_pos_untreated": Parameter(
            Types.REAL, "probability of death in smear-positive tb cases with untreated tb"),
        "death_rate_smear_neg_untreated": Parameter(
            Types.REAL, "probability of death in smear-negative tb cases with untreated tb"),
        # treated
        "death_rate_child0_4_treated": Parameter(
            Types.REAL, "probability of death in child aged 0-4 years with treated tb"),
        "death_rate_child5_14_treated": Parameter(
            Types.REAL, "probability of death in child aged 5-14 years with treated tb"),
        "death_rate_adult_treated": Parameter(
            Types.REAL, "probability of death in adult aged >=15 years with treated tb"),
        "rr_death_diabetes": Parameter(
            Types.REAL, "additional risk of death if person has diabetes (treated/untreated)"),
        # timing
        "death_timing_hiv_positive_min_months": Parameter(
            Types.INT, "Minimum months to death for HIV positive patients"),
        "death_timing_hiv_positive_max_months": Parameter(
            Types.INT, "Maximum months to death for HIV positive patients"),
        "death_timing_hiv_negative_min_months": Parameter(
            Types.INT, "Minimum months to death for HIV negative patients"),
        "death_timing_hiv_negative_max_months": Parameter(
            Types.INT, "Maximum months to death for HIV negative patients"),
        # ------------------ progression to active disease ------------------ #
        "rr_tb_bcg": Parameter(
            Types.REAL, "relative risk of progression to active disease for children with BCG vaccine"),
        "rr_tb_hiv": Parameter(Types.REAL, "relative risk of progression to active disease for PLHIV"),
        "rr_tb_aids": Parameter(Types.REAL, "relative risk of progression to active disease for PLHIV with AIDS"),
        "rr_tb_art_adult": Parameter(
            Types.REAL, "relative risk of progression to active disease for adults with HIV on ART"),
        "rr_tb_art_child": Parameter(
            Types.REAL, "relative risk of progression to active disease for adults with HIV on ART"),
        "rr_tb_obese": Parameter(Types.REAL, "relative risk of progression to active disease if obese"),
        "rr_tb_diabetes": Parameter(
            Types.REAL, "relative risk of progression to active disease with any type diabetes"),
        "rr_tb_alcohol": Parameter(
            Types.REAL, "relative risk of progression to active disease with heavy alcohol use"),
        "rr_tb_smoking": Parameter(Types.REAL, "relative risk of progression to active disease with smoking"),
        "rr_ipt_adult": Parameter(Types.REAL, "relative risk of active TB with IPT in adults"),
        "rr_ipt_child": Parameter(Types.REAL, "relative risk of active TB with IPT in children"),
        "rr_ipt_adult_hiv": Parameter(Types.REAL, "relative risk of active TB with IPT in adults with hiv"),
        "rr_ipt_child_hiv": Parameter(Types.REAL, "relative risk of active TB with IPT in children with hiv"),
        "rr_ipt_art_adult": Parameter(Types.REAL, "relative risk of active TB with IPT and ART in adults"),
        "rr_ipt_art_child": Parameter(Types.REAL, "relative risk of active TB with IPT and ART in children"),
        # ------------------ diagnostic tests ------------------ #
        "sens_xpert_smear_negative": Parameter(Types.REAL, "sensitivity of Xpert test in smear negative TB cases"),
        "sens_xpert_smear_positive": Parameter(Types.REAL, "sensitivity of Xpert test in smear positive TB cases"),
        "spec_xpert_smear_negative": Parameter(Types.REAL, "specificity of Xpert test in smear negative TB cases"),
        "spec_xpert_smear_positive": Parameter(Types.REAL, "specificity of Xpert test in smear positive TB cases"),
        "sens_sputum_smear_positive": Parameter(
            Types.REAL, "sensitivity of sputum smear microscopy in sputum positive cases"),
        "spec_sputum_smear_positive": Parameter(
            Types.REAL, "specificity of sputum smear microscopy in sputum positive cases"),
        "sens_clinical": Parameter(Types.REAL, "sensitivity of clinical diagnosis in detecting active TB"),
        "spec_clinical": Parameter(Types.REAL, "specificity of clinical diagnosis in detecting TB"),
        "sens_xray_smear_negative": Parameter(Types.REAL, "sensitivity of x-ray diagnosis in smear negative TB cases"),
        "sens_xray_smear_positive": Parameter(Types.REAL, "sensitivity of x-ray diagnosis in smear positive TB cases"),
        "spec_xray_smear_negative": Parameter(Types.REAL, "specificity of x-ray diagnosis in smear negative TB cases"),
        "spec_xray_smear_positive": Parameter(Types.REAL, "specificity of x-ray diagnosis in smear positive TB cases"),
        "sensitivity_sputum_test_smear_negative": Parameter(
            Types.REAL, "Sensitivity of sputum test for smear negative cases"),
        "specificity_sputum_test_smear_negative": Parameter(
            Types.REAL, "Specificity of sputum test for smear negative cases"),
        "sensitivity_culture_test": Parameter(Types.REAL, "Sensitivity of culture test"),
        "specificity_culture_test": Parameter(Types.REAL, "Specificity of culture test"),
        # ------------------ treatment success rates ------------------ #
        "prob_tx_success_ds": Parameter(
            Types.REAL, "Probability of treatment success for new and relapse TB cases"),
        "prob_tx_success_mdr": Parameter(Types.REAL, "Probability of treatment success for MDR-TB cases"),
        "prob_tx_success_0_4": Parameter(
            Types.REAL, "Probability of treatment success for children aged 0-4 years"),
        "prob_tx_success_5_14": Parameter(
            Types.REAL, "Probability of treatment success for children aged 5-14 years"),
        # ------------------ testing rates ------------------ #
        "rate_testing_general_pop": Parameter(
            Types.REAL, "rate of screening / testing per month in general population"),
        "rate_testing_active_tb": Parameter(
            Types.DATA_FRAME, "rate of screening / testing per month in population with active tb"),
        # ------------------ treatment regimens ------------------ #
        "ds_treatment_length": Parameter(
            Types.REAL, "length of treatment for drug-susceptible tb (first case) in months"),
        "ds_retreatment_length": Parameter(
            Types.REAL, "length of treatment for drug-susceptible tb (secondary case) in months"),
        "mdr_treatment_length": Parameter(Types.REAL, "length of treatment for mdr-tb in months"),
        "prob_retained_ipt_6_months": Parameter(
            Types.REAL, "probability of being retained on IPT every 6 months if still eligible"),
        "age_eligibility_for_ipt": Parameter(
            Types.REAL, "eligibility criteria (years of age) for IPT given to contacts of TB cases"),
        "ipt_start_date": Parameter(
            Types.INT, "year from which IPT is available for paediatric contacts of diagnosed active TB cases"),
        "first_line_test": Parameter(Types.STRING, "name of first test to be used for TB diagnosis"),
        "second_line_test": Parameter(Types.STRING, "name of second test to be used for TB diagnosis"),
        "number_high_risk_contacts": Parameter(Types.INT, "number of high risk contacts given ipt"),
        "data_end": Parameter(Types.INT, "last year for which data are available"),
        "max_duration_ipt_continued_treatment_months": Parameter(Types.INT, "last year for which data are available"),
        # todo check this
        "prob_treatment_availability": Parameter(Types.REAL, "The average probability tb treatment available"),
        "length_of_inpatient_stay_if_terminal": Parameter(
            Types.LIST, "length of inpatient stay for end-of-life TB patients. Minimum to maximum range."),
        "tb_healthseekingbehaviour_cap": Parameter(Types.INT, "number of repeat visits assumed for healthcare services"),
        "odds_ratio_health_seeking_adults_fatigue": Parameter(
            Types.REAL, "Odds ratio for health seeking in adults with fatigue"),
        "odds_ratio_health_seeking_children_fatigue": Parameter(
            Types.REAL, "Odds ratio for health seeking in children with fatigue"),
        "odds_ratio_health_seeking_adults_night_sweats": Parameter(
            Types.REAL, "Odds ratio for health seeking in adults with night sweats"),
        "odds_ratio_health_seeking_children_night_sweats": Parameter(
            Types.REAL, "Odds ratio for health seeking in children with night sweats"),
        # ------------------ age thresholds ------------------ #
        "age_threshold_adult_years": Parameter(Types.INT, "Age threshold for adult classification"),
        "age_threshold_ipt_dispensation": Parameter(Types.INT, "Age threshold for IPT dispensation regimine"),
        "age_threshold_infant_years": Parameter(Types.INT, "Age threshold for infant/under-5 classification"),
        # ------------------ scheduling intervals ------------------ #
        "screening_scheduling_window_months": Parameter(
            Types.INT, "Window for screening scheduling if selected for general screening in months"),
        "ipt_scheduling_window_child_of_tb_mother_days": Parameter(
            Types.INT, "Scheduling window for IPT in days for child of a mother with tb"),
        "min_days_symptomatic_required_for_screening": Parameter(
            Types.INT, "Minimum days required to be symptomatic for screening"),
        "tb_min_days_between_tests": Parameter(Types.INT, "Min days between TB tests"),
        "hv_min_days_between_tests": Parameter(Types.INT, "Min days between HIV tests"),
        "xray_scheduling_weeks_level2": Parameter(
            Types.INT, "Scheduling interval for level2 X-rays in weeks if consumables not available in level 1b"),
        "TbActiveCasePoll_frequency_years": Parameter(Types.INT, "Frequency of TbActiveCasePoll in years"),
        "TbActiveEvent_frequency_days": Parameter(Types.INT, "Frequency of TbActiveEvent in days"),
        "TbSelfCureEvent_frequency_months": Parameter(Types.INT, "Frequency of TbSelfCureEvent in years"),
        "TbRegularEvents_frequency_months": Parameter(Types.INT, "Frequency of TbRegularEvents in months"),
        "relapse_early_late_cutoff_years": Parameter(
            Types.INT, "Cut off between early and late relapse in years for which risk of relapse changes"),
        "ipt_reevaluate_continuation_frequency_months": Parameter(
            Types.INT, "Frequency to re-evaluate continuation of IPT in months"),
        "active_disease_duration_months": Parameter(Types.INT, "Duration for active disease monitoring in months"),
        "follow_up_interval_months": Parameter(Types.INT, "Follow-up interval in months"),
        "treatment_retry_weeks": Parameter(Types.INT, "Interval for treatment retry in weeks"),
        "ipt_scheduling_delay_days_min": Parameter(Types.INT, "Delay for ipt treatment HSI in days min"),
        "ipt_scheduling_delay_days_max": Parameter(Types.INT, "Delay for appointments in days max"),
        "xpert_appointment_delay_days": Parameter(Types.INT, "Delay for appointments in days"),
        "mdr_level2_appt_delay_days": Parameter(Types.INT, "Delay for MDR level 2 appointments in days"),
        "screening_appointment_window_days": Parameter(Types.INT, "Appointment window for TB screening in days"),
        "ipt_appointment_window_days": Parameter(Types.INT, "Appointment window for IPT in days"),
        "number_doses_3hp_per_dispensation": Parameter(Types.INT, "Number of 3hp doses per dispensation"),
        "number_doses_ipt_per_dispensation": Parameter(Types.INT, "Number of ipt doses per dispensation"),
        # ------------------ scale-up parameters for scenario analysis ------------------ #
        "type_of_scaleup": Parameter(
            Types.STRING,
            "argument to determine type scale-up of program which will be implemented, can be 'none', 'target' or "
            "'max'"),
        "scaleup_start_year": Parameter(
            Types.INT, "the year when the scale-up starts (it will occur on 1st January of that year)"),
        "scaleup_parameters": Parameter(Types.DATA_FRAME, "the parameters and values changed in scenario analysis")
    }

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """
        * 1) Reads the ResourceFiles
        * 2) Declares the DALY weights
        * 3) Declares the Symptoms
        """
        # 1) Read the ResourceFiles
        workbook = read_csv_files(resourcefilepath / "ResourceFile_TB", files=None)
        self.load_parameters_from_dataframe(workbook["parameters"])

        p = self.parameters

        # assume cases distributed equally across districts
        p["who_incidence_estimates"] = workbook["WHO_activeTB2023"]

        # use NTP reported treatment rates as testing rates (perfect referral)
        p["rate_testing_active_tb"] = workbook["NTP2019"]
        p["followup_times"] = workbook["followup"]

        # if using national-level model, include all districts in IPT coverage
        # p['tb_high_risk_distr'] = workbook['IPTdistricts']
        p["tb_high_risk_distr"] = workbook["all_districts"]

        p["ipt_coverage"] = workbook["ipt_coverage"]

        self.district_list = self.sim.modules["Demography"].parameters["pop_2010"]["District"].unique().tolist()

        # load parameters for scale-up projections
        p['scaleup_parameters'] = workbook["scaleup_parameters"]

        # 2) Get the DALY weights
        if "HealthBurden" in self.sim.modules.keys():
            hb = self.sim.modules["HealthBurden"]
            # HIV-negative: Drug-susceptible tuberculosis, not HIV infected; multi-drug resistant tuberculosis, not HIV
            # infected
            self.daly_wts["daly_tb"] = hb.get_daly_weight(0)
            self.daly_wts["daly_mdr_tb"] = hb.get_daly_weight(1)

            # HIV-positive: Drug-susceptible Tuberculosis, HIV infected without anaemia; Multi-drug resistant
            # Tuberculosis, HIV infected and anemia, moderate
            self.daly_wts["daly_tb_hiv"] = hb.get_daly_weight(7)
            self.daly_wts["daly_mdr_tb_hiv"] = hb.get_daly_weight(9)

        # 3) Declare the Symptoms
        # additional healthcare-seeking behaviour with these symptoms
        for symptom in ("fatigue", "night_sweats"):
            self.sim.modules["SymptomManager"].register_symptom(
                Symptom(
                    name=symptom,
                    odds_ratio_health_seeking_in_adults=p[f"odds_ratio_health_seeking_adults_{symptom}"],
                    odds_ratio_health_seeking_in_children=p[f"odds_ratio_health_seeking_children_{symptom}"],
                )
            )

    def pre_initialise_population(self):
        """Do things required before the population is created
        * Build the LinearModels"""
        self._build_linear_models()

    def _build_linear_models(self):
        """Establish the Linear Models"""
        p = self.parameters

        # predictor for diabetes (only if CardioMetabolicDisorders is registered)
        def diabetes_predictor(parameter):
            return [Predictor("nc_diabetes").when(True, p[parameter])] \
                if "CardioMetabolicDisorders" in self.sim.modules else []

        # predictors for children (aged <=15) and then adults, for a condition (formatted with the age condition) and
        # a function giving the relative risk for an age-group ("child" or "adult")
        def child_and_adult_predictors(condition, rr):
            return [Predictor().when(condition.format(age=age), rr(group))
                    for age, group in (("age_years <= 15", "child"), ("age_years > 15", "adult"))]

        # predictors for the effect of IPT (for children and adults)
        def ipt_predictors():
            return child_and_adult_predictors('tb_on_ipt & {age}', lambda group: p[f"rr_ipt_{group}"])

        # risk of active tb
        self.lm["active_tb"] = LinearModel.multiplicative(
            Predictor("age_years").when("<=15", p["rr_tb_child"]),
            # -------------- LIFESTYLE -------------- #
            Predictor().when('va_bcg_all_doses &(hv_inf == False) &(age_years <10)', p["rr_tb_bcg"]),  # child with bcg
            Predictor("li_bmi").when(">=4", p["rr_tb_obese"]),
            Predictor("li_ex_alc").when(True, p["rr_tb_alcohol"]),
            Predictor("li_tob").when(True, p["rr_tb_smoking"]),
            # -------------- IPT (hiv-) -------------- #
            *child_and_adult_predictors('~hv_inf &tb_on_ipt & {age}', lambda group: p[f"rr_ipt_{group}"]),
            # -------------- PLHIV -------------- #
            Predictor("hv_inf").when(True, p["rr_tb_hiv"]),
            Predictor("sy_aids_symptoms").when(">0", p["rr_tb_aids"]),
            # on ART, no IPT
            *child_and_adult_predictors('hv_inf & (hv_art == "on_VL_suppressed") &~tb_on_ipt & {age}',
                                        lambda group: p[f"rr_tb_art_{group}"]),
            # on ART, on IPT
            *child_and_adult_predictors('tb_on_ipt & hv_inf & {age} &(hv_art == "on_VL_suppressed")',
                                        lambda group: p[f"rr_tb_art_{group}"] * p[f"rr_ipt_art_{group}"]),
            # not on ART, on IPT
            *child_and_adult_predictors('tb_on_ipt & hv_inf & {age} &(hv_art != "on_VL_suppressed")',
                                        lambda group: p[f"rr_ipt_{group}_hiv"]),
            *diabetes_predictor('rr_tb_diabetes'),
        )

        # risk of relapse <2 years following treatment
        self.lm["risk_relapse_early"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["monthly_prob_relapse_tx_complete"],
            Predictor("hv_inf").when(True, p["rr_relapse_hiv"]),
            Predictor("tb_treatment_failure")
            .when(True, (p["monthly_prob_relapse_tx_incomplete"] / p["monthly_prob_relapse_tx_complete"])),
            *ipt_predictors(),
            *diabetes_predictor('rr_relapse_diabetes'),
        )

        # risk of relapse if >=2 years post treatment
        self.lm["risk_relapse_late"] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p["monthly_prob_relapse_2yrs"],
            Predictor("hv_inf").when(True, p["rr_relapse_hiv"]),
            *ipt_predictors(),
        )

        # probability of death
        self.lm["death_rate"] = LinearModel.multiplicative(
            Predictor().when("(tb_on_treatment == True) & (age_years <=4)", p["death_rate_child0_4_treated"]),
            Predictor().when("(tb_on_treatment == True) & (age_years <=14)", p["death_rate_child5_14_treated"]),
            Predictor().when("(tb_on_treatment == True) & (age_years >=15)", p["death_rate_adult_treated"]),
            Predictor().when("(tb_on_treatment == False) & (tb_smear == True)", p["death_rate_smear_pos_untreated"]),
            Predictor().when("(tb_on_treatment == False) & (tb_smear == False)", p["death_rate_smear_neg_untreated"]),
            *diabetes_predictor('rr_death_diabetes'),
        )

    def send_for_screening_general(self, population):
        df = population.props
        p = self.parameters

        random_draw = self.rng.random_sample(size=len(df))

        # randomly select some individuals for screening and testing
        # this may include some newly infected active tb cases (that's fine)
        screen_idx = df.index[
            df.is_alive & ~df.tb_diagnosed & ~df.tb_on_treatment & (random_draw < p["rate_testing_general_pop"])
        ]

        for person in screen_idx:
            hiv._schedule_hsi(HSI_Tb_ScreeningAndRefer(person_id=person, module=self), topen=random_date(
                self.sim.date, self.sim.date + DateOffset(months=p["screening_scheduling_window_months"]), self.rng))

    def select_tb_test(self, person_id):
        person = get_person_properties(self.sim.population.props, person_id, ['hv_diagnosed', 'tb_ever_treated'])

        # previously diagnosed/treated or hiv+ -> xpert; otherwise, sputum smear (unless xpert is the first-line test)
        if person["tb_ever_treated"] or person["hv_diagnosed"] or (self.parameters["first_line_test"] == 'xpert'):
            return "xpert"
        return "sputum"

    def get_consumables_for_dx_and_tx(self):
        p = self.parameters
        hs = self.sim.modules["HealthSystem"]
        codes = self.item_codes_for_consumables_required

        # TB Sputum smear test (assume that if smear-positive, sputum smear test is 100% specific and sensitive),
        # TB GeneXpert, TB Chest x-ray, TB Culture
        for name, item in (('sputum_test', "ZN Stain"), ('sputum_container', "Sputum container"),
                           ('slides', "Microscope slides, lime-soda-glass, pack of 50"),
                           ('gloves', "Disposables gloves, powder free, 100 pieces per box"),
                           ('xpert_test', "Xpert"),
                           ('chest_xray', "X-ray"),
                           ('lead_apron', "Lead rubber x-ray protective aprons up to 150kVp 0.50mm_each_CMST"),
                           ('culture_test', "MGIT960 Culture and DST")):
            codes[name] = hs.get_item_code_from_item_name(item)

        def tb_test(sensitivity, specificity, item_codes, **kwargs):
            return DxTest(property='tb_inf', target_categories=["active"], sensitivity=p[sensitivity],
                          specificity=p[specificity], item_codes=item_codes, **kwargs)

        optional_sputum_items = [codes['sputum_container'], codes['slides'], codes['gloves']]

        # sensitivity/specificity set for smear status of cases; TB clinical diagnosis; TB Culture
        hs.dx_manager.register_dx_test(
            tb_sputum_test_smear_positive=tb_test("sens_sputum_smear_positive", "spec_sputum_smear_positive",
                                                  codes['sputum_test'], optional_item_codes=optional_sputum_items),
            tb_sputum_test_smear_negative=tb_test("sensitivity_sputum_test_smear_negative",
                                                  "specificity_sputum_test_smear_negative",
                                                  codes['sputum_test'], optional_item_codes=optional_sputum_items),
            **{f"tb_{test}_smear_{smear}": tb_test(f"sens_{param}_smear_{smear}", f"spec_{param}_smear_{smear}",
                                                   codes[item], optional_item_codes=optional_items)
               for test, param, item, optional_items in (("xpert_test", "xpert", 'xpert_test', optional_sputum_items),
                                                         ("xray", "xray", 'chest_xray', codes['lead_apron']))
               for smear in ("positive", "negative")},
            tb_clinical=tb_test("sens_clinical", "spec_clinical", []),
            tb_culture_test=tb_test("sensitivity_culture_test", "specificity_culture_test", codes['culture_test']),
        )

        # 4) -------- Define the treatment options --------
        # treatment supplied as full kits for duration of treatment: adult/child treatment - primary, adult/child
        # treatment - secondary, mdr treatment, ipt, 3hp
        for name, item in (('tb_tx_adult', "Cat. I & III Patient Kit A"), ('tb_tx_child', "Cat. I & III Patient Kit B"),
                           ('tb_retx_adult', "Cat. II Patient Kit A1"), ('tb_retx_child', "Cat. II Patient Kit A2"),
                           ('tb_mdrtx', "Treatment: second-line drugs"),
                           ('tb_ipt', "Isoniazid/Pyridoxine, tablet 300 mg"), ('tb_3HP', "Isoniazid/Rifapentine")):
            codes[name] = hs.get_item_code_from_item_name(item)

    def initialise_population(self, population):
        df = population.props
        p = self.parameters

        # if HIV is not registered, create a dummy property
        if "Hiv" not in self.sim.modules:
            population.make_test_property("hv_inf", Types.BOOL)
            population.make_test_property("sy_aids_symptoms", Types.INT)
            population.make_test_property("hv_art", Types.STRING)
            for column, value in _DUMMY_HIV_PROPERTIES.items():
                df[column] = value

        # Set our property values for the initial population
        for column, value in _PROPERTY_DEFAULTS.items():
            if self.PROPERTIES[column].type_ == Types.CATEGORICAL:
                df[column].values[:] = value
            else:
                df[column] = value

        # # ------------------ infection status ------------------ #
        # WHO estimates of active TB for 2010 to get infected initial population
        # don't need to scale or include treated proportion as no-one on treatment yet
        inc_estimates = p["who_incidence_estimates"]
        incidence_year = (inc_estimates.loc[
            (inc_estimates.year == self.sim.date.year), "incidence_per_100k"
        ].values[0]) / 100_000

        incidence_year = incidence_year * p["scaling_factor_WHO"]

        self.assign_active_tb(population, strain="ds", incidence=incidence_year)
        self.assign_active_tb(population, strain="mdr", incidence=incidence_year * p['prop_mdr2010'])

    def initialise_simulation(self, sim):
        """
        * 1) Schedule the regular TB events
        * 2) schedule logging
        * 3) Define the DxTests and treatment options
        """
        # 1) Regular events
        sim.schedule_event(TbActiveEvent(self), sim.date)
        sim.schedule_event(TbRegularEvents(self), sim.date)
        sim.schedule_event(TbSelfCureEvent(self), sim.date)
        sim.schedule_event(
            TbActiveCasePoll(self), sim.date + DateOffset(years=self.parameters["TbActiveCasePoll_frequency_years"])
        )

        # Optional: Schedule the scale-up of programs
        if self.parameters["type_of_scaleup"] != 'none':
            scaleup_start_date = Date(self.parameters["scaleup_start_year"], 1, 1)
            assert scaleup_start_date >= self.sim.start_date, f"Date {scaleup_start_date} is before simulation starts."
            sim.schedule_event(TbScaleUpEvent(self), scaleup_start_date)

        # 2) log at the end of the year
        sim.schedule_event(TbLoggingEvent(self), sim.date + DateOffset(years=1))

        # 3) Define the DxTests and get the consumables required
        self.get_consumables_for_dx_and_tx()

        # 4) (Optionally) Schedule the event to check the configuration of all properties
        if self.run_with_checks:
            sim.schedule_event(TbCheckPropertiesEvent(self), sim.date + pd.DateOffset(months=1))

        # 5) send some baseline population for screening
        self.send_for_screening_general(sim.population)

    def update_parameters_for_program_scaleup(self):
        """ options for program scale-up are 'target' or 'max' """
        p = self.parameters
        scaled_params_workbook = p["scaleup_parameters"]
        for col in scaled_params_workbook.columns:
            scaled_params_workbook[col] = scaled_params_workbook[col].apply(
                parse_csv_values_for_columns_with_mixed_datatypes
            )

        scaled_params = scaled_params_workbook.set_index('parameter_name')[
            'value' if p['type_of_scaleup'] == 'target' else 'prior_max'].to_dict()

        # scale-up TB program
        # use NTP treatment rates
        p["rate_testing_active_tb"]["treatment_coverage"] = scaled_params["tb_treatment_coverage"]

        # increase tb treatment success rates
        for name in ("prob_tx_success_ds", "prob_tx_success_mdr", "prob_tx_success_0_4", "prob_tx_success_5_14"):
            p[name] = scaled_params[f"tb_{name}"]

        # change first-line testing for TB to xpert
        p["first_line_test"] = scaled_params["first_line_test"]
        p["second_line_test"] = scaled_params["second_line_test"]

        # increase coverage of IPT
        p["ipt_coverage"]["coverage_plhiv"] = scaled_params["ipt_coverage_plhiv"]
        p["ipt_coverage"]["coverage_paediatric"] = scaled_params["ipt_coverage_paediatric"]

        # update exising linear models to use new scaled-up paramters
        self._build_linear_models()

    def on_birth(self, mother_id, child_id):
        """Initialise properties for a newborn individual
        allocate IPT for child if mother diagnosed with TB
        """
        df = self.sim.population.props
        now = self.sim.date

        for column, value in _PROPERTY_DEFAULTS.items():
            df.at[child_id, column] = value

        if "Hiv" not in self.sim.modules:
            for column, value in _DUMMY_HIV_PROPERTIES.items():
                df.at[child_id, column] = value

        # Not interested in whether true or direct birth
        # give IPT to child of TB diagnosed mother if 2014 or later
        if df.at[abs(mother_id), "tb_diagnosed"] and (now.year >= self.parameters["ipt_start_date"]):
            hiv._schedule_hsi(
                HSI_Tb_Start_or_Continue_Ipt(self, person_id=child_id), priority=1, topen=now,
                tclose=now + DateOffset(days=self.parameters["ipt_scheduling_window_child_of_tb_mother_days"]))

    def report_daly_values(self):
        """
        This must send back a pd.Series or pd.DataFrame that reports on the average daly-weights that have been
        experienced by persons in the previous month. Only rows for alive-persons must be returned.
        The names of the series of columns is taken to be the label of the cause of this disability.
        It will be recorded by the healthburden module as <ModuleName>_<Cause>.
        """
        df = self.sim.population.props  # shortcut to population properties dataframe

        # to avoid errors when hiv module not running
        df_tmp = df.loc[df.is_alive]
        health_values = pd.Series(0.0, index=df_tmp.index, dtype=float)

        # hiv-negative (ds, mdr) and hiv-positive (ds, mdr)
        active = df_tmp.tb_inf == "active"
        for strain, hiv_status, daly_wt in (("ds", ~df_tmp.hv_inf, "daly_tb"), ("mdr", ~df_tmp.hv_inf, "daly_tb"),
                                            ("ds", df_tmp.hv_inf, "daly_tb_hiv"),
                                            ("mdr", df_tmp.hv_inf, "daly_mdr_tb_hiv")):
            health_values.loc[active & (df_tmp.tb_strain == strain) & hiv_status] = self.daly_wts[daly_wt]

        return health_values.loc[df.is_alive]

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of active TB for all individuals
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, 'tb_inf', 'active')
        return {'number_with_active_tb': number_by_age_group_sex}

    def calculate_untreated_proportion(self, population, strain):
        """
        calculate the proportion of active TB cases not on correct treatment
        if mdr-tb and on first-line treatment, count case as untreated
        they will continue to contribute to transmission
        """
        df = population.props

        # sum active tb cases
        active_cases = (df.tb_inf == "active") & (df.tb_strain == strain) & df.is_alive
        num_active_tb_cases = len(df[active_cases])

        # sum treated active tb cases
        # if mdr-tb must be on mdr treatment, otherwise consider as untreated case
        treated = active_cases & df.tb_on_treatment
        if strain == "mdr":
            treated = treated & (df.tb_treatment_regimen == "tb_mdrtx")
        num_treated_tb_cases = len(df[treated])

        return 1 - (num_treated_tb_cases / num_active_tb_cases) if num_active_tb_cases else 1

    def assign_active_tb(self, population, strain, incidence):
        """
        select individuals to be infected
        assign scheduled date of active tb onset
        update properties as needed
        symptoms and smear status are assigned in the TbActiveEvent
        """
        df = population.props
        rng = self.rng
        now = self.sim.date

        # identify eligible people, not currently with active tb infection
        eligible = df.index[df.is_alive & (df.tb_inf != "active")]

        # weight risk by individual characteristics
        # Compute chance that each susceptible person becomes infected:
        p_infection = self.lm["active_tb"].predict(df.loc[eligible]) * incidence

        # New infections:
        will_be_infected = self.rng.random_sample(len(p_infection)) < p_infection
        idx_new_infection = will_be_infected[will_be_infected].index

        df.loc[idx_new_infection, "tb_strain"] = strain

        # schedule onset of active tb, time now up to 1 year
        # set date of active tb - properties will be updated at TbActiveEvent poll daily
        for person_id in idx_new_infection:
            df.at[person_id, "tb_scheduled_date_active"] = now + pd.DateOffset(days=rng.randint(0, 365))

    def consider_ipt_for_those_initiating_art(self, person_id):
        """
        this is called by HIV when person is initiating ART
        checks whether person is eligible for IPT
        """
        df = self.sim.population.props

        eligible = df.at[person_id, "tb_inf"] != "active"

        # select coverage rate by year:
        now = self.sim.date
        year = now.year if now.year <= 2050 else 2050

        ipt = self.parameters["ipt_coverage"]
        ipt_coverage_plhiv = ipt.loc[ipt.year == year].coverage_plhiv

        if eligible & (self.rng.rand() < ipt_coverage_plhiv.values):
            # Schedule the TB treatment event:
            hiv._schedule_hsi(HSI_Tb_Start_or_Continue_Ipt(self, person_id=person_id), priority=1)

    def relapse_event(self, population):
        """The Tb Regular Relapse Event
        runs every month to randomly sample amongst those previously infected with active tb
        * Schedules persons who have previously been infected to relapse with a set probability
        * Sets a scheduled_date_active which is picked up by TbActiveEvent
        """
        df = population.props
        rng = self.rng
        now = self.sim.date
        p = self.parameters

        # need a monthly relapse for every person in df
        # should return risk=0 for everyone not eligible for relapse
        eligible = df.is_alive & df.tb_ever_treated & (df.tb_inf == "latent")
        cutoff_date = df.tb_date_treated + pd.DateOffset(years=p["relapse_early_late_cutoff_years"])

        # risk of relapse if <2 years post treatment start, includes risk if HIV+
        risk_of_relapse_early = self.lm["risk_relapse_early"].predict(df.loc[eligible & (now < cutoff_date)])
        will_relapse = rng.random_sample(len(risk_of_relapse_early)) < risk_of_relapse_early
        idx_will_relapse_early = will_relapse[will_relapse].index

        # risk of relapse if >=2 years post treatment start, includes risk if HIV+
        risk_of_relapse_later = self.lm["risk_relapse_late"].predict(df.loc[eligible & (now >= cutoff_date)])
        will_relapse_later = rng.random_sample(len(risk_of_relapse_later)) < risk_of_relapse_later
        idx_will_relapse_late2 = will_relapse_later[will_relapse_later].index

        # join both indices
        idx_will_relapse = idx_will_relapse_early.union(idx_will_relapse_late2).drop_duplicates()

        # set date of scheduled active tb
        # properties will be updated at TbActiveEvent every month
        df.loc[idx_will_relapse, "tb_scheduled_date_active"] = now

    def end_treatment(self, population):
        """
         * check for those eligible to finish treatment
         * sample for treatment failure and refer for follow-up screening/testing
         * if treatment has finished, change individual properties
         """
        df = population.props
        rng = self.rng
        now = self.sim.date
        p = self.parameters

        # check across population on tb treatment and end treatment if required
        # if current date is after (treatment start date + treatment length) -> end tx
        def end_tx_idx_for_regimens(regimens, treatment_length):
            return df.index[
                df.is_alive
                & df.tb_on_treatment
                & df.tb_treatment_regimen.isin(regimens)
                & (now > (df.tb_date_treated + pd.DateOffset(months=p[treatment_length])))
            ]

        # end treatment for new tb (ds) cases (6 months), retreatment cases (7 months) and mdr-tb cases (24 months)
        end_ds_tx_idx = end_tx_idx_for_regimens(["tb_tx_adult", "tb_tx_child"], "ds_treatment_length")
        end_ds_retx_idx = end_tx_idx_for_regimens(["tb_retx_adult", "tb_retx_child"], "ds_retreatment_length")
        end_mdr_tx_idx = end_tx_idx_for_regimens(["tb_mdrtx"], "mdr_treatment_length")

        # join indices
        end_tx_idx = end_ds_tx_idx.union(end_ds_retx_idx).union(end_mdr_tx_idx)

        # ---------------------- treatment failure ---------------------- #
        # sample some to have treatment failure
        # assume all retreatment cases will cure
        random_var = rng.random_sample(size=len(df))
        ends_ds_tx = df.index.isin(end_ds_tx_idx)

        # join indices of failing cases together
        tx_failure = reduce(
            pd.Index.union,
            (
                # children aged 0-4 ds-tb
                df.index[ends_ds_tx & (df.age_years < p["age_threshold_infant_years"])
                         & (random_var < (1 - p["prob_tx_success_0_4"]))],
                # children aged 5-14 ds-tb
                df.index[ends_ds_tx
                         & (df.age_years.between(p["age_threshold_infant_years"], p["age_threshold_adult_years"],
                                                 inclusive="left"))
                         & (random_var < (1 - p["prob_tx_success_5_14"]))],
                # adults ds-tb
                df.index[ends_ds_tx & (df.age_years >= p["age_threshold_adult_years"])
                         & (random_var < (1 - p["prob_tx_success_ds"]))],
                # all mdr cases on ds tx will fail
                df.index[ends_ds_tx & (df.tb_strain == "mdr")],
                # some mdr cases on mdr treatment will fail
                df.index[df.index.isin(end_mdr_tx_idx) & (df.tb_strain == "mdr")
                         & (random_var < (1 - p["prob_tx_success_mdr"]))],
            )
        )

        if not tx_failure.empty:
            df.loc[tx_failure, "tb_treatment_failure"] = True
            df.loc[tx_failure, "tb_ever_treated"] = True  # ensure classed as retreatment case

            for person in tx_failure:
                hiv._schedule_hsi(HSI_Tb_ScreeningAndRefer(person_id=person, module=self))

        # remove any treatment failure indices from the treatment end indices
        cure_idx = end_tx_idx.difference(tx_failure)

        # change individual properties for all to off treatment; tb_ever_treated will indicate that this person has had
        # one complete course of tb treatment (subsequent infections will be classified as retreatment)
        for column, value in (("tb_diagnosed", False), ("tb_on_treatment", False), ("tb_treated_mdr", False),
                              ("tb_ever_treated", True)):
            df.loc[end_tx_idx, column] = value

        # if cured, move infection status back to latent
        # leave tb_strain property set in case of relapse
        for column, value in (("tb_inf", "latent"), ("tb_date_latent", now), ("tb_smear", False)):
            df.loc[cure_idx, column] = value

        # this will clear all tb symptoms
        self.sim.modules["SymptomManager"].clear_symptoms(person_id=cure_idx, disease_module=self)

        # if HIV+ and on ART (virally suppressed), remove AIDS symptoms if cured of TB
        hiv_tb_infected = cure_idx.intersection(
            df.index[df.is_alive & df.hv_inf & (df.hv_art == "on_VL_suppressed")]
        )
        self.sim.modules["SymptomManager"].clear_symptoms(
            person_id=hiv_tb_infected, disease_module=self.sim.modules["Hiv"]
        )

    def refer_for_hiv_test(self, person_id):
        """Schedule an HIV test (HSI_Hiv_TestAndRefer) for this person, today."""
        hiv._schedule_hsi(hiv.HSI_Hiv_TestAndRefer(
            person_id=person_id, module=self.sim.modules["Hiv"], referred_from="Tb"), priority=1)

    def diagnose_and_refer_for_treatment(self, person_id, log_referral=False, **kwargs):
        """Record a (new) diagnosis of active TB for this person and schedule the start of treatment, today."""
        df = self.sim.population.props
        df.at[person_id, "tb_diagnosed"] = True
        df.at[person_id, "tb_date_diagnosed"] = self.sim.date

        if log_referral:
            logger.debug(key="message", data=f"schedule HSI_Tb_StartTreatment for person {person_id}")

        hiv._schedule_hsi(HSI_Tb_StartTreatment(person_id=person_id, module=self, **kwargs))

    def refer_for_culture_if_scaleup(self, person_id, referring_hsi):
        """Under program scale-up, refer for a culture test (HSI_Tb_Culture), today."""
        p = self.parameters
        if p['type_of_scaleup'] != 'none' and self.sim.date.year >= p['scaleup_start_year']:
            logger.debug(key="message", data=f"{referring_hsi}: scheduling culture for person {person_id}")
            hiv._schedule_hsi(HSI_Tb_Culture(self, person_id=person_id))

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
        for column in ("tb_inf", "tb_strain", "tb_smear", "tb_on_treatment", "tb_treatment_regimen",
                       "tb_ever_treated", "tb_on_ipt"):
            assert not df_alive[column].isna().any()

        # Check that the core TB properties are 'nested' in the way expected.
        assert is_subset(col_for_set=(df_alive.tb_inf != "uninfected"), col_for_subset=df_alive.tb_diagnosed)
        assert is_subset(col_for_set=df_alive.tb_diagnosed, col_for_subset=df_alive.tb_on_treatment)

        # Check that if person is infected, the dates of active TB is NOT missing
        assert not df.loc[(df.tb_inf == "active"), "tb_date_active"].isna().all()


# # ---------------------------------------------------------------------------
# #   TB infection event
# # ---------------------------------------------------------------------------


class TbActiveCasePoll(RegularEvent, PopulationScopeEventMixin):
    """The Tb Regular Poll Event for assigning active infections
    * selects people for active infection and schedules onset of active tb
    assign_active_tb uses a transmission model to assign new cases
    import_tb simulates importation of active tb independent of current prevalence
    """

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(years=module.parameters['TbActiveCasePoll_frequency_years']))

    def apply(self, population):
        p = self.module.parameters

        inc_estimates = p["who_incidence_estimates"]
        incidence_year = (inc_estimates.loc[
            (inc_estimates.year == min(self.sim.date.year, p["data_end"])), "incidence_per_100k"
        ].values[0]) / 100000

        prop_untreated_ds = self.module.calculate_untreated_proportion(population, strain="ds")
        prop_untreated_mdr = self.module.calculate_untreated_proportion(population, strain="mdr")

        # transmission ds-tb; and mdr-tb, around 1% of total tb incidence
        self.module.assign_active_tb(
            population, strain="ds", incidence=incidence_year * p["scaling_factor_WHO"] * prop_untreated_ds)
        self.module.assign_active_tb(
            population, strain="mdr",
            incidence=incidence_year * p["prop_mdr2010"] * p["scaling_factor_WHO"] * prop_untreated_mdr)


class TbRegularEvents(RegularEvent, PopulationScopeEventMixin):
    """This event runs each month and calls three functions:
    * scheduling TB screening for the general population
    * ending treatment if end of treatment regimen has been reached
    * determining who will relapse after a primary infection
    """

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=module.parameters['TbRegularEvents_frequency_months']))

    def apply(self, population):
        # schedule some background rates of tb testing (non-symptom-driven)
        self.module.send_for_screening_general(population)

        self.module.end_treatment(population)
        self.module.relapse_event(population)


class TbScaleUpEvent(Event, PopulationScopeEventMixin):
    """ This event exists to change parameters or functions
    depending on the scenario for projections which has been set
    It only occurs once on date: scaleup_start_date,
    called by initialise_simulation
    """

    def apply(self, population):
        self.module.update_parameters_for_program_scaleup()
        # note also culture test used in target/max scale-up in place of clinical dx


class TbActiveEvent(RegularEvent, PopulationScopeEventMixin):
    """
    * check for those with dates of active tb onset within last time-period
    *1 change individual properties for active disease
    *2 assign symptoms
    *3 if HIV+, assign smear status and schedule AIDS onset
    *4 if HIV-, assign smear status and schedule death
    *5 schedule screening for symptomatic active cases
    """

    def __init__(self, module):
        self.repeat = module.parameters['TbActiveEvent_frequency_days']
        super().__init__(module, frequency=DateOffset(days=self.repeat))

    def apply(self, population):
        df = population.props
        now = self.sim.date
        p = self.module.parameters
        rng = self.module.rng

        # find people eligible for progression to active disease
        # date of active disease scheduled to occur this week
        # some will be scheduled for future dates
        # if on IPT or treatment - do nothing
        active_idx = df.index[
            df.is_alive
            & (df.tb_scheduled_date_active < (now + DateOffset(days=self.repeat)))
            & (df.tb_scheduled_date_active >= now)
            & ~df.tb_on_ipt
            & ~df.tb_on_treatment
        ]

        if active_idx.empty:
            return

        # -------- 1) change individual properties for active disease --------
        df.loc[active_idx, "tb_inf"] = "active"
        df.loc[active_idx, "tb_date_active"] = now
        df.loc[active_idx, "tb_smear"] = False  # default property

        # -------- 2) assign symptoms --------
        self.sim.modules["SymptomManager"].change_symptom(
            person_id=active_idx,
            symptom_string=self.module.symptom_list,
            add_or_remove="+",
            disease_module=self.module,
            duration_in_days=None,
        )

        def schedule_death(person_id, hiv_status, cause):
            date_of_tb_death = self.sim.date + pd.DateOffset(months=int(rng.uniform(
                low=p[f"death_timing_hiv_{hiv_status}_min_months"], high=p[f"death_timing_hiv_{hiv_status}_max_months"]
            )))
            self.sim.schedule_event(
                event=TbDecideDeathEvent(person_id=person_id, module=self.module, cause=cause), date=date_of_tb_death)

        # -------- 3) if HIV+ assign smear status and schedule AIDS onset --------
        active_and_hiv = df.index[(df.index.isin(active_idx) & df.hv_inf)]

        # lower probability of being smear positive than HIV-
        smear_pos = rng.random_sample(len(active_and_hiv)) < p["prop_smear_positive_hiv"]
        df.loc[active_and_hiv[smear_pos], "tb_smear"] = True

        for person_id in active_and_hiv:
            if "Hiv" in self.sim.modules:
                self.sim.schedule_event(hiv.HivAidsOnsetEvent(self.sim.modules["Hiv"], person_id, cause="AIDS_TB"), now)
            else:
                # if Hiv not registered, give HIV+ person same time to death as HIV-
                schedule_death(person_id, "positive", "AIDS_TB")

        # -------- 4) if HIV- assign smear status and schedule death --------
        active_no_hiv = active_idx[~active_idx.isin(active_and_hiv)]
        smear_pos = rng.random_sample(len(active_no_hiv)) < p["prop_smear_positive"]
        df.loc[active_no_hiv[smear_pos], "tb_smear"] = True

        for person_id in active_no_hiv:
            schedule_death(person_id, "negative", "TB")

        # -------- 5) schedule screening for asymptomatic and symptomatic people --------
        # sample from all NEW active cases (active_idx) and determine whether they will seek a test
        year = min(2019, max(2011, now.year))

        active_testing_rates = p["rate_testing_active_tb"]

        # change to NTP testing rates
        current_active_testing_rate = active_testing_rates.loc[
            (active_testing_rates.year == year), "treatment_coverage"].values[0] / 100

        # multiply testing rate by average treatment availability to match treatment coverage
        current_active_testing_rate = current_active_testing_rate * (1 / p['prob_treatment_availability'])

        random_draw = rng.random_sample(size=len(df))

        # randomly select some symptomatic individuals for screening and testing
        # would only be screened if have symptoms for >= 14 days
        # sample some of active_idx to go for screening
        screen_active_idx = df.index[(df.index.isin(active_idx) & (random_draw < current_active_testing_rate))]

        # TB screening checks for symptoms lasting at least 14 days, so add delay
        for person in screen_active_idx:
            hiv._schedule_hsi(HSI_Tb_ScreeningAndRefer(person_id=person, module=self.module),
                              topen=self.sim.date + DateOffset(days=p["min_days_symptomatic_required_for_screening"]))


class TbSelfCureEvent(RegularEvent, PopulationScopeEventMixin):
    """annual event which allows some individuals to self-cure
    approximate time from infection to self-cure is 3 years
    HIV+ and not virally suppressed cannot self-cure
    note that frequency can't be changed here as parameters are set to annual values
    """

    def __init__(self, module):
        # note frequency must remain at 12 months or edit code below for duration active disease
        super().__init__(module, frequency=DateOffset(months=module.parameters['TbSelfCureEvent_frequency_months']))

    def apply(self, population):
        p = self.module.parameters
        now = self.sim.date
        df = population.props

        prob_self_cure = 1 / p["duration_active_disease_years"]

        # self-cure - move from active to latent, excludes cases that just became active
        random_draw = self.module.rng.random_sample(size=len(df))
        can_self_cure = (df.tb_inf == "active") & df.is_alive & (df.tb_date_active < now) & (random_draw < prob_self_cure)

        # hiv-negative
        self_cure = df.index[can_self_cure & ~df.hv_inf]

        # hiv-positive, on art and virally suppressed
        self_cure_art = df.index[can_self_cure & df.hv_inf & (df.hv_art == "on_VL_suppressed")]

        # resolve symptoms and change properties
        all_self_cure = [*self_cure, *self_cure_art]

        # leave tb strain set in case of relapse
        for column, value in (("tb_inf", "latent"), ("tb_diagnosed", False), ("tb_smear", False)):
            df.loc[all_self_cure, column] = value

        # this will clear all tb symptoms
        self.sim.modules["SymptomManager"].clear_symptoms(person_id=all_self_cure, disease_module=self.module)

        # resolve AIDS symptoms if virally suppressed
        self.sim.modules["SymptomManager"].clear_symptoms(
            person_id=self_cure_art, disease_module=self.sim.modules["Hiv"]
        )


# ---------------------------------------------------------------------------
#   Health System Interactions (HSI)
# ---------------------------------------------------------------------------


class _TbHSI(HSI_Event, IndividualScopeEventMixin):
    """Base class for the TB HSIs. Each subclass declares `HSI_DETAILS`: its TREATMENT_ID, its expected appointment
    footprint (or None, if the subclass defines `EXPECTED_APPT_FOOTPRINT` itself) and its ACCEPTED_FACILITY_LEVEL."""
    HSI_DETAILS = None

    def __init__(self, module, person_id):
        if type(self) is _TbHSI:
            raise NotImplementedError("_TbHSI is an abstract base class")
        super().__init__(module, person_id=person_id)
        assert isinstance(module, Tb)
        self.TREATMENT_ID, footprint, self.ACCEPTED_FACILITY_LEVEL = self.HSI_DETAILS
        if footprint is not None:
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint(footprint)

    def is_dead_or_diagnosed(self, person_id):
        """Whether the person is not alive or is already diagnosed with active TB"""
        df = self.sim.population.props
        return not df.at[person_id, "is_alive"] or df.at[person_id, "tb_diagnosed"]


class HSI_Tb_ScreeningAndRefer(_TbHSI):
    """
    This is the Screening-and-Refer HSI.
    A positive outcome from symptom-based screening will prompt referral to tb tests (sputum/xpert/xray)
    no consumables are required for screening (4 clinical questions)

    This event is scheduled by:
        * the main event poll,
        * when someone presents for care through a Generic HSI with tb-like symptoms
        * active screening / contact tracing programmes

    If this event is called within another HSI, it may be desirable to limit the functionality of the HSI: do this
    using the arguments:
        * suppress_footprint=True : the HSI will not have any footprint

    This event will:
    * screen individuals for TB symptoms
    * administer appropriate TB test
    * schedule treatment if needed
    * give IPT for paediatric contacts of diagnosed case
    """
    HSI_DETAILS = ("Tb_Test_Screening", {"Over5OPD": 1}, None)

    def __init__(self, module, person_id, suppress_footprint=False, facility_level='1a'):
        super().__init__(module, person_id)
        self.facility_level = facility_level
        assert isinstance(suppress_footprint, bool)
        self.suppress_footprint = suppress_footprint
        self.ACCEPTED_FACILITY_LEVEL = "1a" if self.facility_level == "1a" else "2"

    def apply(self, person_id, squeeze_factor):
        """Do the screening and referring to next tests"""
        df = self.sim.population.props
        now = self.sim.date
        p = self.module.parameters
        person = get_person_properties(
            df, person_id, ['age_years', 'district_of_residence', 'is_alive', 'tb_date_tested', 'tb_diagnosed',
                            'tb_on_treatment', 'tb_smear', 'tb_strain', 'tb_treatment_failure'])

        # Do nothing (do not occupy any resources) if the person is: not alive; already diagnosed; already on
        # treatment and not failing; or has tested within last 14 days
        if (
            not person["is_alive"]
            or person["tb_diagnosed"]
            or (person["tb_on_treatment"] and not person["tb_treatment_failure"])
            or person["tb_date_tested"] >= (self.sim.date - DateOffset(days=p["tb_min_days_between_tests"]))
        ):
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        logger.debug(key="message", data=f"HSI_Tb_ScreeningAndRefer: person {person_id}")

        smear_status = person["tb_smear"]

        # ------------------------- screening ------------------------- #

        # check if patient has: cough, fever, night sweat, weight loss
        # if none of the above conditions are present, no further action
        persons_symptoms = self.sim.modules["SymptomManager"].has_what(person_id=person_id)
        person_has_tb_symptoms = all(symptom in persons_symptoms for symptom in self.module.symptom_list)

        if not any(x in self.module.symptom_list for x in persons_symptoms):
            return self.make_appt_footprint({})

        # ------------------------- testing ------------------------- #
        # if screening indicates presumptive tb
        test = None
        test_result = None
        ACTUAL_APPT_FOOTPRINT = self.EXPECTED_APPT_FOOTPRINT

        # ------------------------- x-ray for children ------------------------- #

        # child under 5 -> chest x-ray, but access is limited
        # if xray not available, HSI_Tb_Xray_level1b will refer
        if person["age_years"] < p['age_threshold_infant_years']:
            ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({"Under5OPD": 1})

            # this HSI will choose relevant sensitivity/specificity depending on person's smear status
            hiv._schedule_hsi(HSI_Tb_Xray_level1b(person_id=person_id, module=self.module), topen=now)
            test_result = False  # to avoid calling a clinical diagnosis

        # ------------------------- select test for adults ------------------------- #

        # for all presumptive cases over 5 years of age
        else:
            # this selects a test for the person
            # if selection is xpert, will check for availability and return sputum if xpert not available
            test = self.module.select_tb_test(person_id)
            assert test in ["sputum", "xpert"]

            if test == "sputum":
                ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1, "LabTBMicro": 1})

                # relevant test depends on smear status (changes parameters on sensitivity/specificity
                # (if smear-negative, sputum smear should always return negative: run the dx test to log the consumable)
                test_result = _run_dx_test(self, _smear_specific_test("tb_sputum_test", smear_status))
                # if smear-negative, check for presence of all symptoms (clinical diagnosis)
                if not smear_status and all(x in self.module.symptom_list for x in persons_symptoms):
                    test_result = _run_dx_test(self, "tb_clinical")
                if test_result is not None:
                    # Add used equipment
                    self.add_equipment({'Sputum Collection box', 'Ordinary Microscope', 'Centrifuge'})

            # xpert: this can only be performed at level 1b/2, refer if necessary
            elif self.facility_level == "1a":
                hiv._schedule_hsi(
                    HSI_Tb_ScreeningAndRefer(person_id=person_id, module=self.module, facility_level="1b"),
                    topen=self.sim.date + DateOffset(days=p["xpert_appointment_delay_days"]))
                return self.make_appt_footprint({"Over5OPD": 1})

            else:
                # relevant test depends on smear status (changes parameters on sensitivity/specificity
                test_result = _run_dx_test(self, _smear_specific_test("tb_xpert_test", smear_status))
                if test_result is not None:
                    # Add used equipment
                    self.add_equipment({'Sputum Collection box', 'Gene Expert (16 Module)'})

        # ------------------------- testing referrals ------------------------- #

        # if none of the tests are available, try again for sputum
        # requires another appointment - added in ACTUAL_APPT_FOOTPRINT
        if test_result is None:
            test_result = _run_dx_test(self, _smear_specific_test("tb_sputum_test", smear_status))
            ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 2, "LabTBMicro": 1})
            if test_result is not None:
                # Add used equipment
                self.add_equipment({'Sputum Collection box', 'Ordinary Microscope'})

        # if still no result available, rely on clinical diagnosis
        if test_result is None:
            test_result = _run_dx_test(self, "tb_clinical")

        # ------------------------- testing outcomes ------------------------- #

        # diagnosed with mdr-tb - only if xpert used
        if test_result and (test == "xpert") and (person["tb_strain"] == "mdr"):
            df.at[person_id, "tb_diagnosed_mdr"] = True

        # if a test has been performed, update person's properties
        if test_result is not None:
            df.at[person_id, "tb_date_tested"] = now

        # if any test returns positive result, refer for appropriate treatment
        if test_result:
            self.module.diagnose_and_refer_for_treatment(person_id, log_referral=True)

            # ------------------------- give IPT to contacts ------------------------- #
            # if diagnosed, trigger ipt outreach event for up to "number_high_risk_contacts"  of case
            # only high-risk districts are eligible
            year = now.year if now.year < 2020 else 2019

            district = person["district_of_residence"]
            ipt = self.module.parameters["ipt_coverage"]
            ipt_coverage_paed = ipt.loc[ipt.year == year].coverage_paediatric.values[0] / 100

            if (district in p["tb_high_risk_distr"].district_name.values) & (
                self.module.rng.rand() < ipt_coverage_paed
            ):
                # randomly sample from eligible population within district
                ipt_eligible = df.index[
                    (df.age_years <= p["age_eligibility_for_ipt"])
                    & ~df.tb_diagnosed
                    & df.is_alive
                    & (df.district_of_residence == district)
                ]

                if ipt_eligible.any():
                    # select persons at highest risk of tb: choose top 5 highest risk contacts
                    rr_of_tb = self.module.lm["active_tb"].predict(df.loc[ipt_eligible])
                    ipt_sample = rr_of_tb.sort_values(ascending=False).head(p['number_high_risk_contacts']).index

                    for person_id in ipt_sample:
                        logger.debug(
                            key="message", data=f"HSI_Tb_ScreeningAndRefer: scheduling IPT for person {person_id}")
                        hiv._schedule_hsi(HSI_Tb_Start_or_Continue_Ipt(self.module, person_id=person_id),
                                          priority=1, topen=now)

        # ------------------------- Culture testing if program scale-up ------------------------- #
        # under program scale-up, if a person tests negative but still has symptoms
        # indicative of TB, they are referred for culture test which has perfect sensitivity
        # this has the effect to reduce false negatives
        if not test_result and person_has_tb_symptoms:
            self.module.refer_for_culture_if_scaleup(person_id, "HSI_Tb_ScreeningAndRefer")

        # Return the footprint. If it should be suppressed, return a blank footprint.
        return self.make_appt_footprint({}) if self.suppress_footprint else ACTUAL_APPT_FOOTPRINT


class HSI_Tb_ClinicalDiagnosis(_TbHSI):
    """
    This is a clinical diagnosis appt which is called when other tests have not been
    available and only a clinical diagnosis is required

    * it does not include any of the routine tests for TB or HIV
    therefore property tb_date_tested is not updated
    * It only requires 0.5 footprint of Under5OPD since it will almost exclusively
    be used for children unable to get xrays following initial diagnostic consultations
    """
    HSI_DETAILS = ("Tb_Test_Clinical", {"Under5OPD": 0.5}, '1a')

    def __init__(self, module, person_id, suppress_footprint=False):
        super().__init__(module, person_id)
        assert isinstance(suppress_footprint, bool)
        self.suppress_footprint = suppress_footprint

    def apply(self, person_id, squeeze_factor):
        """ Do the screening and referring process """
        test_result = None

        # If the person is dead or already diagnosed, do nothing do not occupy any resources
        if self.is_dead_or_diagnosed(person_id):
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        logger.debug(key="message", data=f"HSI_Tb_ClinicalDiagnosis: person {person_id}")

        # check if patient has: cough, fever, night sweat, weight loss
        set_of_symptoms_that_indicate_tb = set(self.module.symptom_list)
        persons_symptoms = self.sim.modules["SymptomManager"].has_what(person_id=person_id)

        if not set_of_symptoms_that_indicate_tb.intersection(persons_symptoms):
            # if none of the above conditions are present, no further action
            return self.make_appt_footprint({})

        elif set_of_symptoms_that_indicate_tb.issubset(persons_symptoms):
            # All symptoms present (clinical diagnosis): if returns positive result, refer for appropriate treatment
            test_result = _run_dx_test(self, "tb_clinical")
            if test_result:
                self.module.diagnose_and_refer_for_treatment(person_id, log_referral=True, facility_level="1a")

        # ------------------------- Culture testing if program scale-up ------------------------- #
        # under program scale-up, if a person tests negative but still has all symptoms
        # indicative of TB, they are referred for culture test which has perfect sensitivity
        # this has the effect to reduce false negatives
        if not test_result and all(symptom in persons_symptoms for symptom in self.module.symptom_list):
            self.module.refer_for_culture_if_scaleup(person_id, "HSI_Tb_ClinicalDiagnosis")


class HSI_Tb_Culture(_TbHSI):
    """
    This the TB culture HSI used for microbiological diagnosis of TB
    results (MGIT) are available after 2-6 weeks
    will return drug-susceptibility
    100% sensitivity in smear-positive
    80-90% sensitivity in smear-negative
    if this test is not available, not further action as this is
    already preceded by a sequence of tests
    """
    HSI_DETAILS = ("Tb_Test_Culture", {"LabTBMicro": 1}, '1b')

    def apply(self, person_id, squeeze_factor):
        if self.is_dead_or_diagnosed(person_id):
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        test_result = _run_dx_test(self, "tb_culture_test")

        # todo equipment required: MGIT instrument, MGIT tube, reagent kit included in consumables
        if test_result is not None:
            self.add_equipment({'Autoclave', 'Blood culture incubator', 'Vortex mixer',
                                'Dispensing pumps for culture media preparation', 'Biosafety Cabinet (Class II)',
                                'Centrifuge'})

        # if test returns positive result, refer for appropriate treatment
        if test_result:
            self.module.diagnose_and_refer_for_treatment(person_id, facility_level="1a")


class HSI_Tb_Xray(_TbHSI):
    """
    Base class for the x-ray HSIs (HSI_Tb_Xray_level1b and HSI_Tb_Xray_level2)
    usually used for testing children unable to produce sputum
    positive result will prompt referral to start treatment
    """
    HSI_DETAILS = ("Tb_Test_Xray", {"DiagRadio": 1}, None)
    FACILITY_LEVEL = None

    def __init__(self, module, person_id, suppress_footprint=False):
        if type(self) is HSI_Tb_Xray:
            raise NotImplementedError("HSI_Tb_Xray is an abstract base class")
        super().__init__(module, person_id)
        assert isinstance(suppress_footprint, bool)
        self.suppress_footprint = suppress_footprint
        self.ACCEPTED_FACILITY_LEVEL = self.FACILITY_LEVEL

    def refer_if_xray_not_available(self, person_id):
        raise NotImplementedError

    def apply(self, person_id, squeeze_factor):
        if self.is_dead_or_diagnosed(person_id):
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        ACTUAL_APPT_FOOTPRINT = self.EXPECTED_APPT_FOOTPRINT

        # select sensitivity/specificity of test based on smear status
        test_result = _run_dx_test(
            self, _smear_specific_test("tb_xray", self.sim.population.props.at[person_id, "tb_smear"]))
        if test_result is not None:
            self.add_equipment(self.healthcare_system.equipment.from_pkg_names('X-ray'))

        # if consumables not available, refer on; return blank footprint as xray did not occur
        if test_result is None:
            ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({})
            self.refer_if_xray_not_available(person_id)

        # if test returns positive result, refer for appropriate treatment
        if test_result:
            self.module.diagnose_and_refer_for_treatment(person_id, facility_level="1a")

        # Return the footprint. If it should be suppressed, return a blank footprint.
        return self.make_appt_footprint({}) if self.suppress_footprint else ACTUAL_APPT_FOOTPRINT


class HSI_Tb_Xray_level1b(HSI_Tb_Xray):
    """
    The is the x-ray HSI
    usually used for testing children unable to produce sputum
    positive result will prompt referral to start treatment
    if consumables not available, refer to level 2
    """
    FACILITY_LEVEL = '1b'

    def refer_if_xray_not_available(self, person_id):
        hiv._schedule_hsi(
            HSI_Tb_Xray_level2(person_id=person_id, module=self.module),
            topen=self.sim.date + pd.DateOffset(weeks=self.module.parameters["xray_scheduling_weeks_level2"]))


class HSI_Tb_Xray_level2(HSI_Tb_Xray):
    """
    This is the x-ray HSI performed at level 2
    usually used for testing children unable to produce sputum
    positive result will prompt referral to start treatment
    if consumables not available, rely on clinical diagnosis
    """
    FACILITY_LEVEL = '2'

    def refer_if_xray_not_available(self, person_id):
        hiv._schedule_hsi(HSI_Tb_ClinicalDiagnosis(person_id=person_id, module=self.module))


# # ---------------------------------------------------------------------------
# #   Treatment
# # ---------------------------------------------------------------------------
# # the consumables at treatment initiation include the cost for the full course of treatment
# # so the follow-up appts don't need to account for consumables, just appt time


class HSI_Tb_StartTreatment(_TbHSI):
    HSI_DETAILS = ("Tb_Treatment", None, None)
    number_of_occurrences = 0  # (per-instance) number of appointments, the current one included

    def __init__(self, module, person_id, facility_level="1a"):
        super().__init__(module, person_id)
        self.facility_level = facility_level
        self.ACCEPTED_FACILITY_LEVEL = "1a" if (self.facility_level == "1a") else "2"

    @property
    def EXPECTED_APPT_FOOTPRINT(self):
        """
        Return the expected appt footprint based on whether the HSI has been rescheduled due to unavailable treatment.
        """
        return self.make_appt_footprint({'TBNew': 1} if self.number_of_occurrences == 0 else {'PharmDispensing': 1})

    def apply(self, person_id, squeeze_factor):
        """This is a Health System Interaction Event - start TB treatment
        select appropriate treatment and request
        if available, change person's properties
        """
        df = self.sim.population.props
        p = self.module.parameters
        now = self.sim.date
        hs = self.sim.modules["HealthSystem"]
        person = get_person_properties(
            df, person_id, ['hv_diagnosed', 'hv_last_test_date', 'is_alive', 'tb_diagnosed', 'tb_diagnosed_mdr',
                            'tb_on_treatment'])
        self.number_of_occurrences += 1  # The current appointment is included in the count.

        # if person not alive, already on treatment or not yet diagnosed, do nothing
        if not person["is_alive"] or person["tb_on_treatment"] or not person["tb_diagnosed"]:
            return hs.get_blank_appt_footprint()

        # ------------------------- HIV test referral ------------------------- #
        # refer for HIV testing: all ages
        # do not run if already HIV diagnosed or had test in last week
        if not person["hv_diagnosed"] or (person["hv_last_test_date"] >= (now - DateOffset(days=7))):
            self.module.refer_for_hiv_test(person_id)

        treatment_regimen = self.select_treatment(person_id)
        # treatment supplied in kits, one kit per treatment course
        treatment_available = self.get_consumables(
            item_codes={self.module.item_codes_for_consumables_required[treatment_regimen]: 1}
        )

        # if require MDR treatment, and not currently at level 2, refer to level 2
        if (treatment_regimen == "tb_mdrtx") and (self.facility_level != "2"):
            hiv._schedule_hsi(HSI_Tb_StartTreatment(person_id=person_id, module=self.module, facility_level="2"),
                              topen=self.sim.date + DateOffset(days=p["mdr_level2_appt_delay_days"]))
            return hs.get_blank_appt_footprint()

        if treatment_available:
            # start person on tb treatment - update properties
            df.at[person_id, "tb_on_treatment"] = True
            df.at[person_id, "tb_date_treated"] = now
            df.at[person_id, "tb_treatment_regimen"] = treatment_regimen

            if person["tb_diagnosed_mdr"]:
                df.at[person_id, "tb_treated_mdr"] = True
                df.at[person_id, "tb_date_treated_mdr"] = now

            # schedule first follow-up appointment
            logger.debug(key="message", data=f"HSI_Tb_StartTreatment: scheduling first follow-up for person {person_id}")
            hiv._schedule_hsi(HSI_Tb_FollowUp(person_id=person_id, module=self.module),
                              topen=self.sim.date + DateOffset(months=p["follow_up_interval_months"]))

        # if treatment not available, return for treatment start in 1 week
        # cap repeated visits at 5
        elif self.number_of_occurrences <= p["tb_healthseekingbehaviour_cap"]:
            hiv._schedule_hsi(self, topen=self.sim.date + DateOffset(weeks=p["treatment_retry_weeks"]))

    def select_treatment(self, person_id):
        """
        helper function to select appropriate treatment and check whether
        consumables are available to start drug course
        treatment will always be for ds-tb unless mdr has been identified
        :return: drug_available [BOOL]
        """
        df = self.sim.population.props
        person = get_person_properties(df, person_id, ['age_years', 'tb_diagnosed_mdr', 'tb_ever_treated'])

        # -------- MDR-TB -------- #
        if person["tb_diagnosed_mdr"]:
            return "tb_mdrtx"

        # -------- First TB infection (could be undiagnosed mdr or ds-tb: treat as ds-tb) -------- #
        # -------- Secondary TB infection (possible treatment failure or subsequent reinfection) -------- #
        age_group = "adult" if person["age_years"] >= self.module.parameters['age_threshold_adult_years'] else "child"
        return f"tb_{'retx' if person['tb_ever_treated'] else 'tx'}_{age_group}"


# # ---------------------------------------------------------------------------
# #   Follow-up appts
# # ---------------------------------------------------------------------------
class HSI_Tb_FollowUp(_TbHSI):
    """
    This is a Health System Interaction Event
    clinical monitoring for tb patients on treatment
    will schedule sputum smear test if needed
    if positive sputum smear, schedule xpert test for drug sensitivity
    then schedule the next follow-up appt if needed
    """
    HSI_DETAILS = ("Tb_Test_FollowUp", {"TBFollowUp": 1}, '1a')

    def apply(self, person_id, squeeze_factor):
        p = self.module.parameters
        df = self.sim.population.props
        person = get_person_properties(
            df, person_id, ['is_alive', 'tb_diagnosed_mdr', 'tb_on_treatment', 'tb_smear', 'tb_treatment_regimen'])

        # Do not run if the person is not alive, or is not currently on treatment
        if (not person["is_alive"]) or (not person["tb_on_treatment"]):
            return

        ACTUAL_APPT_FOOTPRINT = self.EXPECTED_APPT_FOOTPRINT

        # months since treatment start - to compare with monitoring schedule
        # make sure it's an integer value
        months_since_tx = int((self.sim.date - df.at[person_id, "tb_date_treated"]).days / 30.5)

        logger.debug(key="message",
                     data=f"HSI_Tb_FollowUp: person {person_id} on month {months_since_tx} of treatment")

        # default clinical monitoring schedule for first infection ds-tb
        xperttest_result = None
        schedule, treatment_length = "ds_sputum", "ds_treatment_length"

        # if previously treated (strain is ds):
        if person["tb_treatment_regimen"] in ("tb_retx_adult", "tb_retx_child"):
            schedule, treatment_length = "ds_retreatment_sputum", "ds_retreatment_length"

        # if person diagnosed with mdr - this treatment schedule takes precedence
        elif person["tb_treatment_regimen"] == "tb_mdrtx":
            schedule, treatment_length = "mdr_sputum", "mdr_treatment_length"

        sputum_fup = p["followup_times"][schedule].dropna()
        treatment_length = p[treatment_length]

        # check schedule for sputum test and perform if necessary
        if months_since_tx in sputum_fup:
            ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({"TBFollowUp": 1, "LabTBMicro": 1})

            # choose test parameters based on smear status
            test_result = _run_dx_test(self, _smear_specific_test("tb_sputum_test", person["tb_smear"]))
            if test_result is not None:
                # Add used equipment
                self.add_equipment({'Sputum Collection box', 'Ordinary Microscope'})

            # if sputum test was available and returned positive and not diagnosed with mdr, schedule xpert test
            if test_result and not person["tb_diagnosed_mdr"]:
                ACTUAL_APPT_FOOTPRINT = self.make_appt_footprint({"TBFollowUp": 1, "LabTBMicro": 1, "LabMolec": 1})
                xperttest_result = _run_dx_test(self, _smear_specific_test("tb_xpert_test", person["tb_smear"]))
                if xperttest_result is not None:
                    # Add used equipment
                    self.add_equipment({'Sputum Collection box', 'Gene Expert (16 Module)'})

        # if xpert test returns new mdr-tb diagnosis
        if xperttest_result and (df.at[person_id, "tb_strain"] == "mdr"):
            df.at[person_id, "tb_diagnosed_mdr"] = True
            # already diagnosed with active tb so don't update tb_date_diagnosed
            df.at[person_id, "tb_treatment_failure"] = True

            # restart treatment (new regimen) if newly diagnosed with mdr-tb
            hiv._schedule_hsi(HSI_Tb_StartTreatment(person_id=person_id, module=self.module))

        # for all ds cases and known mdr cases:
        # schedule next clinical follow-up appt if still within treatment length
        elif months_since_tx < treatment_length:
            follow_up_date = self.sim.date + DateOffset(months=p["follow_up_interval_months"])
            logger.debug(key="message",
                         data=f"HSI_Tb_FollowUp: scheduling next follow-up for person {person_id} on {follow_up_date}")
            hiv._schedule_hsi(HSI_Tb_FollowUp(person_id=person_id, module=self.module), topen=follow_up_date)

        return ACTUAL_APPT_FOOTPRINT


# ---------------------------------------------------------------------------
#   IPT
# ---------------------------------------------------------------------------
class HSI_Tb_Start_or_Continue_Ipt(_TbHSI):
    """
    This is a Health System Interaction Event - give ipt to reduce risk of active TB
    It can be scheduled by:
    * HIV.HSI_Hiv_StartOrContinueTreatment for PLHIV, diagnosed and on ART
    * Tb.HSI_Tb_StartTreatment for up to 5 contacts of diagnosed active TB case

    Isoniazid preventive therapy for HIV-infected children : 6 months, 180 doses
    3HP (Isoniazid/Rifapentine) for adults: 12 weeks, 12 doses
    3HP for children ages >2 yrs hiv-
    """
    HSI_DETAILS = ("Tb_Prevention_Ipt", {"Over5OPD": 1}, '1a')
    number_of_occurrences = 0  # (per-instance) number of appointments, the current one included

    def apply(self, person_id, squeeze_factor):
        logger.debug(key="message", data=f"Starting IPT for person {person_id}")
        self.number_of_occurrences += 1

        df = self.sim.population.props  # shortcut to the dataframe
        p = self.module.parameters
        now = self.sim.date

        person = get_person_properties(
            df, person_id, ['age_years', 'hv_diagnosed', 'hv_last_test_date', 'is_alive', 'tb_diagnosed', 'tb_on_ipt'])

        # Do not run if the person is not alive or already on IPT or diagnosed active infection
        if (not person["is_alive"]) or person["tb_on_ipt"] or person["tb_diagnosed"]:
            return

        # refer for HIV testing: all ages
        # do not run if already HIV diagnosed or had test in last week
        if not person["hv_diagnosed"] or (
            person["hv_last_test_date"] >= (now - DateOffset(days=p["hv_min_days_between_tests"]))
        ):
            self.module.refer_for_hiv_test(person_id)

        # if currently have symptoms of TB, refer for screening/testing
        persons_symptoms = self.sim.modules["SymptomManager"].has_what(person_id=person_id)
        if any(x in self.module.symptom_list for x in persons_symptoms):
            hiv._schedule_hsi(HSI_Tb_ScreeningAndRefer(person_id=person_id, module=self.module),
                              tclose=self.sim.date + pd.DateOffset(days=p["screening_appointment_window_days"]))
            return

        # Check/log use of consumables, and give IPT if available
        # from 2019, 3HP given if eligible, no follow-up: 12 weeks dispensation, once weekly
        # otherwise 6 months dispensation, once daily
        if (self.sim.date.year >= 2019) and (person["age_years"] >= p["age_threshold_adult_years"]):
            drug, doses, days_to_follow_up = "tb_3HP", p['number_doses_3hp_per_dispensation'], \
                p['number_doses_3hp_per_dispensation'] * 7  # dosage is weekly
        else:
            drug, doses, days_to_follow_up = "tb_ipt", p['number_doses_ipt_per_dispensation'], \
                p['number_doses_ipt_per_dispensation']

        # if available, schedule IPT decision
        if self.get_consumables(item_codes={self.module.item_codes_for_consumables_required[drug]: doses}):
            # Update properties
            df.at[person_id, "tb_on_ipt"] = True
            df.at[person_id, "tb_date_ipt"] = self.sim.date

            # schedule decision to continue or end IPT after prescription ends
            self.sim.schedule_event(
                Tb_DecisionToContinueIPT(self.module, person_id), self.sim.date + DateOffset(days=days_to_follow_up))

        # Reschedule this HSI to occur again, up to 5 times in total
        elif self.number_of_occurrences <= p["tb_healthseekingbehaviour_cap"]:
            hiv._schedule_hsi(self, topen=self.sim.date + pd.DateOffset(days=p["ipt_scheduling_delay_days_min"]),
                              tclose=self.sim.date + pd.DateOffset(days=p["ipt_scheduling_delay_days_max"]))


class HSI_Tb_EndOfLifeCare(_TbHSI):
    """
    this is a hospital stay for terminally-ill patients with TB
    it does not affect disability weight or probability of death
    no consumables are logged but health system capacity (HR) is allocated
    there are no consequences if hospital bed is not available as person has scheduled death
    already within 2 weeks
    """
    HSI_DETAILS = ("Tb_PalliativeCare", {}, "2")

    def __init__(self, module, person_id, beddays=None):
        super().__init__(module, person_id)
        if beddays is None:
            stay = self.module.parameters['length_of_inpatient_stay_if_terminal']
            beddays = round((stay[0] + stay[1]) / len(stay), 1)
        self.beddays = beddays
        self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint({"general_bed": self.beddays})

    def apply(self, person_id, squeeze_factor):
        if not self.sim.population.props.at[person_id, "is_alive"]:
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        logger.debug(key="message", data=f"HSI_Tb_EndOfLifeCare: inpatient admission for {person_id}")


class Tb_DecisionToContinueIPT(Event, IndividualScopeEventMixin):
    """Helper event that is used to 'decide' if someone on IPT should continue or end
    This event is scheduled by 'HSI_Tb_Start_or_Continue_Ipt' after 6 months

    * end IPT for all
    * schedule further IPT for HIV+ if still eligible (no active TB diagnosed, <36 months IPT)
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        df = self.sim.population.props
        p = self.module.parameters
        person = get_person_properties(df, person_id, ['hv_diagnosed', 'is_alive', 'tb_date_ipt', 'tb_diagnosed'])
        m = self.module

        if not (person["is_alive"]):
            return

        # default update properties for all
        df.at[person_id, "tb_on_ipt"] = False

        # decide whether PLHIV will continue
        if (
            person["hv_diagnosed"]
            and (not person["tb_diagnosed"])
            and (person["tb_date_ipt"] < (self.sim.date - pd.DateOffset(
                days=p['max_duration_ipt_continued_treatment_months'] * 30.5)))
            and (m.rng.random_sample() < p["prob_retained_ipt_6_months"])
        ):
            hiv._schedule_hsi(HSI_Tb_Start_or_Continue_Ipt(person_id=person_id, module=m),
                              tclose=self.sim.date + pd.DateOffset(days=p["ipt_appointment_window_days"]))


# ---------------------------------------------------------------------------
#   Deaths
# ---------------------------------------------------------------------------


class TbDecideDeathEvent(Event, IndividualScopeEventMixin):
    """
    The scheduled hospitalisation and subsequent death for a tb case
    check whether death should occur using a linear model
    will depend on treatment status, smear status and age
    then schedule a hospital stay prior to that death
    hospital stay will not affect outcomes
    """

    def __init__(self, module, person_id, cause):
        super().__init__(module, person_id=person_id)
        self.cause = cause

    def apply(self, person_id):
        df = self.sim.population.props
        p = self.module.parameters

        if not df.at[person_id, "is_alive"] or not df.at[person_id, "tb_inf"] == "active":
            return

        logger.debug(
            key="message", data=f"TbDecideDeathEvent: checking whether death should occur for person {person_id}")

        # use linear model to determine whether this person will die:
        rng = self.module.rng
        death_rate_lm = self.module.lm["death_rate"]
        will_die = death_rate_lm.predict(df[death_rate_lm.columns_used(df)].loc[[person_id]], rng=rng)

        if will_die:
            # schedule hospital stay for this person, and death for this person after hospital stay
            beddays = rng.randint(low=p['length_of_inpatient_stay_if_terminal'][0],
                                  high=p['length_of_inpatient_stay_if_terminal'][1])
            hiv._schedule_hsi(
                HSI_Tb_EndOfLifeCare(person_id=person_id, module=self.sim.modules["Tb"], beddays=beddays))
            self.sim.schedule_event(
                event=TbDeathEvent(person_id=person_id, module=self.module),
                date=self.sim.date + pd.DateOffset(days=beddays),
            )


class TbDeathEvent(Event, IndividualScopeEventMixin):
    """
    The scheduled death for a tb case
    check whether this death should occur using a linear model
    will depend on treatment status, smear status and age
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        df = self.sim.population.props

        if not df.at[person_id, "is_alive"] or not df.at[person_id, "tb_inf"] == "active":
            return
        logger.debug(key="message", data=f"TbDeathEvent: cause this death for person {person_id}")

        self.sim.modules["Demography"].do_death(individual_id=person_id, cause="TB", originating_module=self.module)


# ---------------------------------------------------------------------------
#   Logging
# ---------------------------------------------------------------------------


class TbLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        """produce some outputs to check"""
        # run this event every 12 months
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

        new_active = df.tb_date_active >= since_last_log
        treated_in_last_year = df.tb_date_treated >= since_last_log
        alive = df.is_alive
        is_adult = df.age_years >= 15
        is_child = df.age_years < 15

        # ------------------------------------ INCIDENCE ------------------------------------
        # total number of new active cases in last year - ds + mdr
        # may have died in the last year but still counted as active case for the year

        # number of new active cases, latent cases and new active cases in HIV+
        new_tb_cases = n(new_active)
        inc_active_hiv = n(new_active & df.hv_inf)

        logger.info(
            key="tb_incidence",
            description="Number new active and latent TB cases, total and in PLHIV",
            data={
                "num_new_active_tb": new_tb_cases,
                "num_new_latent_tb": n(df.tb_date_latent >= since_last_log),
                "num_new_active_tb_in_hiv": inc_active_hiv,
                # proportion of active TB cases in the last year who are HIV-positive
                "prop_active_tb_in_plhiv": inc_active_hiv / new_tb_cases if new_tb_cases else 0.0,
            },
        )

        # save outputs to dict for calibration
        self.module.tb_outputs["date"] += [self.sim.date.year]
        self.module.tb_outputs["num_new_active_tb"] += [new_tb_cases]

        # ------------------------------------ PREVALENCE ------------------------------------
        # number of current active (and latent) cases divided by population alive: all, adults and children
        def prevalence(status, age_group=alive, default=0.0):
            denominator = n(age_group & alive)
            prev = n((df.tb_inf == status) & age_group & alive) / denominator if denominator else default
            assert prev <= 1
            return prev

        prev_latent = prevalence("latent")

        logger.info(
            key="tb_prevalence",
            description="Prevalence of active and latent TB cases, total and in PLHIV",
            data={
                "tbPrevActive": prevalence("active"),
                "tbPrevActiveAdult": prevalence("active", is_adult),
                "tbPrevActiveChild": prevalence("active", is_child),
                "tbPrevLatent": prev_latent,
                "tbPrevLatentAdult": prevalence("latent", is_adult),
                "tbPrevLatentChild": prevalence("latent", is_child, 0),
            },
        )

        # save outputs to dict for calibration
        self.module.tb_outputs["tbPrevLatent"] += [prev_latent]

        # ------------------------------------ MDR ------------------------------------
        # number new mdr tb cases
        new_mdr_cases = n((df.tb_strain == "mdr") & new_active)

        logger.info(
            key="tb_mdr",
            description="Incidence of new active MDR cases and the proportion of TB cases that are MDR",
            data={
                "tbNewActiveMdrCases": new_mdr_cases,
                "tbPropActiveCasesMdr": new_mdr_cases / new_tb_cases if new_mdr_cases else 0.0,
            },
        )

        # ------------------------------------ CASE NOTIFICATIONS ------------------------------------
        # number diagnoses (new, relapse, reinfection) in last timeperiod
        new_tb_diagnosis = n(new_active & (df.tb_date_diagnosed >= since_last_log))

        # ------------------------------------ TREATMENT ------------------------------------
        # number of tb cases who became active in last timeperiod and initiated treatment
        new_tb_tx = n(new_active & treated_in_last_year)

        # ipt coverage
        new_tb_ipt = n(df.tb_date_ipt >= since_last_log)

        logger.info(
            key="tb_treatment",
            description="TB treatment coverage",
            data={
                "tbNewDiagnosis": new_tb_diagnosis,
                "tbPropDiagnosed": new_tb_diagnosis / new_tb_cases if new_tb_diagnosis else 0.0,
                # treatment coverage: if became active and was treated in last timeperiod
                "tbTreatmentCoverage": new_tb_tx / new_tb_cases if new_tb_cases else 0.0,
                # this will give ipt among whole population - not just eligible pop
                "tbIptCoverage": new_tb_ipt / n(alive) if new_tb_ipt else 0.0,
            },
        )

        # ------------------------------------ TREATMENT DELAYS ------------------------------------
        # for every person initiated on treatment, record time from onset to treatment
        # each year a series of intervals in days (treatment date - onset date) are recorded
        # convert to list
        # this will include false positives as Nan or negative or delay > 3 years
        # (note tb onset may have been up to 3 years prior to treatment)
        def treatment_delays(age_group):
            # get index of persons starting tx in last time-period; calculate treatment_date - onset_date for each
            tx_idx = df.index[age_group & treated_in_last_year]
            return (df.loc[tx_idx, "tb_date_treated"] - df.loc[tx_idx, "tb_date_active"]).dt.days.tolist()

        is_adult_16 = df.age_years >= 16
        is_child_16 = df.age_years < 16

        logger.info(
            key="tb_treatment_delays",
            description="TB time from onset to treatment",
            data={
                "tbTreatmentDelayAdults": treatment_delays(is_adult_16),
                "tbTreatmentDelayChildren": treatment_delays(is_child_16),
            },
        )

        # ------------------------------------ FALSE POSITIVES ------------------------------------
        # from the numbers on treatment, extract those who did not have active TB infection
        # they will be diagnosed as positive, but tb_inf != active
        # proportion of new treatments which are false positives
        # (tb_date_active is not within last 3 years (or pd.NaT))
        false_positive = ~(df.tb_date_active >= (now - DateOffset(months=36))) & treated_in_last_year

        # number false positive, and proportion of persons starting on treatment (all new treated, regardless of tb
        # status) who are false positive
        adult_num_false_positive = n(false_positive & is_adult_16)
        child_num_false_positive = n(false_positive & is_child_16)

        logger.info(
            key="tb_false_positive",
            description="TB numbers on treatment without disease",
            data={
                "tbNumFalsePositiveAdults": adult_num_false_positive,
                "tbNumFalsePositiveChildren": child_num_false_positive,
                "tbPropFalsePositiveAdults": adult_num_false_positive / n(treated_in_last_year & is_adult_16)
                if adult_num_false_positive else 0.0,
                "tbPropFalsePositiveChildren": child_num_false_positive / n(treated_in_last_year & is_child_16)
                if child_num_false_positive else 0.0,
            },
        )


# ---------------------------------------------------------------------------
#   Debugging / Checking Events
# ---------------------------------------------------------------------------


class TbCheckPropertiesEvent(RegularEvent, PopulationScopeEventMixin):
    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=1))  # runs every month

    def apply(self, population):
        self.module.check_config_of_properties()


# ---------------------------------------------------------------------------
#   Dummy Version of the Module
# ---------------------------------------------------------------------------


class DummyTbModule(Module):
    """Dummy TB Module - it's only job is to create and maintain the 'tb_inf' property.
    This can be used in test files."""

    INIT_DEPENDENCIES = {"Demography"}
    ALTERNATIVE_TO = {"Tb"}

    PROPERTIES = {
        "tb_inf": Property(Types.CATEGORICAL, categories=["uninfected", "latent", "active"], description="tb status"),
    }

    def __init__(self, name=None, active_tb_prev=0.001):
        super().__init__(name)
        self.active_tb_prev = active_tb_prev

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        pass

    def initialise_population(self, population):
        df = population.props
        tb_idx = df.index[df.is_alive & (self.rng.random_sample(len(df.is_alive)) < self.active_tb_prev)]
        df.loc[tb_idx, "tb_inf"] = "active"

    def initialise_simulation(self, sim):
        pass

    def on_birth(self, mother, child):
        if self.rng.random_sample() < self.active_tb_prev:
            self.sim.population.props.at[child, "tb_inf"] = "active"
