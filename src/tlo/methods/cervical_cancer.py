"""
Cervical Cancer Disease Module

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import pandas as pd

from tlo import DAYS_IN_YEAR, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata
from tlo.methods.cancer_common import _DEFAULT_VALUE_BY_TYPE, CancerHSIMixin, CancerModuleMixin
from tlo.methods.cancer_consumables import get_consumable_item_codes_cancers
from tlo.methods.causes import Cause
from tlo.methods.dxmanager import DxTest
from tlo.methods.healthsystem import HSI_Event
from tlo.methods.symptommanager import Symptom
from tlo.util import random_date, read_csv_files

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_HPV_CIN = ["hpv", "cin1", "cin2", "cin3"]
_STAGES = ["stage1", "stage2a", "stage2b", "stage3", "stage4"]
_ALL_STATUSES = ["none"] + _HPV_CIN + _STAGES


class CervicalCancer(Module, GenericFirstAppointmentsMixin):
    """Cervical Cancer Disease Module"""

    INIT_DEPENDENCIES = {
        'Demography', 'HealthSystem', 'Lifestyle', 'SymptomManager', 'Hiv',
    }

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'HealthSeekingBehaviour'}

    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'CervicalCancer': Cause(gbd_causes='Cervical cancer', label='Cancer (Cervix)'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'CervicalCancer': Cause(gbd_causes='Cervical cancer', label='Cancer (Cervix)'),
    }

    PARAMETERS = {
        "init_prev_cin_hpv_cc_stage_hiv": Parameter(
            Types.LIST, "initial proportions in hpv cancer categories in women with hiv"),
        "init_prev_cin_hpv_cc_stage_nhiv": Parameter(
            Types.LIST, "initial proportions in hpv cancer categories in women without hiv"),
        "r_hpv": Parameter(Types.REAL, "probability per month of oncogenic hpv infection"),
        "r_cin1_hpv": Parameter(Types.REAL, "probability per month of incident cin1 amongst people with hpv"),
        "prob_revert_from_cin1": Parameter(Types.REAL, "probability of reverting from cin1 to none"),
        **{f"r_{to}_{frm}": Parameter(
            Types.REAL, f"probability per month of incident {to}{' cervical cancer' if to.startswith('stage') else ''}"
                        f" amongst people with {frm}")
           for to, frm in (("cin2", "cin1"), ("cin3", "cin2"), ("stage1", "cin3"), ("stage2a", "stage1"),
                           ("stage2b", "stage2a"), ("stage3", "stage2b"), ("stage4", "stage3"))},
        "rr_progress_cc_hiv": Parameter(
            Types.REAL, "risk ratio for progressing through cin and cervical cancer stages if have unsuppressed hiv"),
        "rr_hpv_vaccinated": Parameter(
            Types.REAL, "risk ratio for hpv if vaccinated - this is combined effect of probability the hpv is "
                        "vaccine-preventable and vaccine efficacy against vaccine-preventable hpv "),
        "rr_hpv_age50plus": Parameter(Types.REAL, "risk ratio for hpv if age 50 plus"),
        **{f"prob_cure_stage{s}": Parameter(Types.REAL, f"probability of cure if treated in stage {s} cervical cancer")
           for s in ("1", "2a", "2b", "3")},
        "r_death_cervical_cancer": Parameter(
            Types.REAL,
            "probability per month of death from cervical cancer amongst people with stage 4 cervical cancer"),
        "p_vaginal_bleeding_if_no_cc": Parameter(
            Types.REAL, "Probability of vaginal bleeding onset if not in stage 1/2/3/4"),
        "r_vaginal_bleeding_cc_stage1": Parameter(
            Types.REAL, "probability of vaginal bleeding if have stage 1 cervical cancer"),
        **{f"rr_vaginal_bleeding_cc_stage{s}": Parameter(
            Types.REAL, f"risk ratio for vaginal bleeding if have stage {s} cervical cancer")
           for s in ("2a", "2b", "3", "4")},
        "prob_referral_biopsy_given_vaginal_bleeding": Parameter(
            Types.REAL, "probability of being referred for a biopsy if presenting with vaginal bleeding"),
        "sensitivity_of_biopsy_for_cervical_cancer": Parameter(
            Types.REAL, "sensitivity of biopsy for diagnosis of cervical cancer"),
        "sensitivity_of_xpert_for_hpv_cin_cc": Parameter(
            Types.REAL, "sensitivity of xpert for presence of hpv, cin or cervical cancer"),
        "sensitivity_of_via_for_cin_cc": Parameter(Types.REAL, "sensitivity of via for cin and cervical cancer"),
        "prob_xpert_screen": Parameter(Types.REAL, "probability of xpert screening"),
        "prob_via_screen": Parameter(Types.REAL, "probability of via screening"),
        **{f"prob_{t}_successful": Parameter(
            Types.REAL, f"probability of {name} treatment successful in removing CIN (ce_hpv_cc_status set to none)")
           for t, name in (("thermoabl", "thermoablation"), ("cryotherapy", "cryotherapy"))},
        "transition_screening_method_year": Parameter(Types.REAL, "year screening method switches from VIA to Xpert"),
        "transition_to_thermo_year": Parameter(Types.REAL, "year CIN removal method switches from Cryo to Thermo"),
        **{f"screening_{m}_age_hv_{h}": Parameter(
            Types.REAL, f"{m}imum age individual to be screened if HIV {h}{'itive' if h == 'pos' else 'ative'}")
           for h in ("neg", "pos") for m in ("min", "max")},
        **{f"yrs_between_screen_hv_{h}": Parameter(Types.REAL, f"minimum years between screening if HIV {name}")
           for h, name in (("pos", "positive"), ("neg", "negative"))},
        "palliative_care_bed_days": Parameter(Types.REAL, "palliative_care_bed_days"),
        "stage_1_3_daly_wt": Parameter(Types.REAL, "GBD sequalae code corresponding to stage_1_3_daly_wt"),
        "stage_1_3_treated_daly_wt": Parameter(
            Types.REAL, "GBD sequalae code corresponding to stage_1_3_treated_daly_wt"),
        "stage4_daly_wt": Parameter(Types.REAL, "GBD sequalae code corresponding tostage4_daly_wt"),
        "min_yrs_between_screening_if_cin_treated": Parameter(
            Types.REAL, "minimum years between screening if individual has been treated for CIN previously"),
        "death_timing_spread_days": Parameter(Types.REAL, "Spread of death timing for stage 4 cancer"),
        "initial_post_treatment_check_months": Parameter(Types.REAL, "Months to first post-treatment check"),
        "months_to_next_appt_treated_less_than_12_mo_ago": Parameter(
            Types.REAL, "Follow-up interval for <12 months post-treatment"),
        "months_to_next_appt_treated_12_to_36_mo_ago": Parameter(
            Types.REAL, "Follow-up interval for 12-36 months post-treatment"),
        "months_to_next_appt_treated_36_to_60_mo_ago": Parameter(
            Types.REAL, "Follow-up interval for 36-60 months post-treatment"),
        "palliative_care_interval_months": Parameter(Types.REAL, "Interval between palliative care appointments"),
        "main_polling_frequency_months": Parameter(Types.REAL, "Main polling event frequency in months")
    }

    PROPERTIES = {
        "ce_hpv_cc_status": Property(
            Types.CATEGORICAL, "Current hpv / cervical cancer status - note that hpv means persistent hpv",
            categories=_ALL_STATUSES),
        "ce_date_diagnosis": Property(
            Types.DATE, "the date of diagnosis of cervical cancer stage (pd.NaT if never diagnosed)"),
        "ce_stage_at_diagnosis": Property(
            Types.CATEGORICAL, "the cancer stage at which cancer diagnosis was made", categories=["none"] + _STAGES),
        "ce_date_cin_removal": Property(Types.DATE, "the date of last cin removal (pd.NaT if never had cin removal)"),
        "ce_date_treatment": Property(
            Types.DATE, "date of first receiving attempted curative treatment (pd.NaT if never started treatment)"),
        "ce_ever_screened": Property(Types.BOOL, "whether ever been screened"),
        "ce_ever_treated": Property(Types.BOOL, "ever been treated for cc"),
        "ce_cured_date_cc": Property(Types.DATE, "ever cured of cervical cancer date"),
        "ce_cc_ever": Property(Types.BOOL, "ever had cc"),
        "ce_stage_at_which_treatment_given": Property(
            Types.CATEGORICAL,
            "the cancer stage at which treatment was given (because the treatment only has an effect during the stage"
            "at which it is given). (Note treatment only initiated in stage1/2a/2b/3",
            categories=_ALL_STATUSES),
        "ce_date_palliative_care": Property(
            Types.DATE, "date of first receiving palliative care (pd.NaT is never had palliative care)"),
        "ce_ever_diagnosed": Property(Types.BOOL, "ever diagnosed with cervical cancer (even if now cured)"),
        "ce_xpert_hpv_ever_pos": Property(Types.BOOL, "hpv positive on xpert test ever"),
        "ce_via_cin_ever_detected": Property(Types.BOOL, "cin ever_detected on via"),
        "ce_date_last_screened": Property(Types.DATE, "date of last screening"),
        "ce_date_thermoabl": Property(Types.DATE, "date of thermoablation for CIN"),
        "ce_date_cryotherapy": Property(Types.DATE, "date of cryotherapy for CIN"),
        "ce_date_via": Property(Types.DATE, "date of VIA screening"),
        "ce_date_xpert": Property(Types.DATE, "date of XPERT screening"),
        "ce_current_cc_diagnosed": Property(
            Types.BOOL, "currently has diagnosed cervical cancer (which until now has not been cured)"),
        "ce_biopsy": Property(Types.BOOL, "ce biopsy done ever")
    }

    # Returns the value of a parameter if given its name, otherwise the value given (used by `CancerHSIMixin`)
    _value = CancerModuleMixin._value

    def __init__(self, name=None, resourcefilepath=None):
        super().__init__(name)
        self.resourcefilepath = resourcefilepath

        self.polling_event = None  # Will store the regular polling event

        self.hpv_cin_options = list(_HPV_CIN)
        self.hpv_stage_options = list(_STAGES)

        self.linear_models_for_progression_of_hpv_cc_status = dict()
        self.lm_onset_vaginal_bleeding = None
        self.daly_wts = dict()
        self.item_codes_cervical_can = dict()

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Setup parameters used by the module, now including disability weights"""

        # Update parameters from the resourcefile
        self.load_parameters_from_dataframe(
            read_csv_files(Path(resourcefilepath) / "ResourceFile_Cervical_Cancer", files="parameter_values"))

        # Declare symptom (with typical healthcare seeking)
        self.sim.modules['SymptomManager'].register_symptom(Symptom(name='vaginal_bleeding'))

    def _property_defaults(self) -> dict:
        return {name: _DEFAULT_VALUE_BY_TYPE[prop.type_] for name, prop in self.PROPERTIES.items()}

    def initialise_population(self, population):
        """Set property values for the initial population."""
        df = population.props
        rng = self.rng
        p = self.parameters

        # defaults
        for name, value in self._property_defaults().items():
            df.loc[df.is_alive, name] = value

        # ------------------- SET INITIAL CE_HPV_CC_STATUS -------------------------------------------------------------
        for idx, param in (
            (df.index[(df["age_years"] > 15) & (df["sex"] == 'F') & ~df["hv_inf"]], 'init_prev_cin_hpv_cc_stage_nhiv'),
            (df.index[(df["age_years"] >= 15) & (df["sex"] == 'F') & df["hv_inf"]], 'init_prev_cin_hpv_cc_stage_hiv'),
        ):
            df.loc[idx, 'ce_hpv_cc_status'] = rng.choice(_ALL_STATUSES, size=len(idx), p=p[param])

        # -------------------- symptoms, diagnosis, treatment  -----------
        # For simplicity we assume all these are null at baseline - we don't think this will influence population
        # status in the present to any significant degree

    def initialise_simulation(self, sim):
        """
        * Schedule the main polling event
        * Schedule the main logging event
        * Define the LinearModels
        * Define the Diagnostic used
        * Define the Disability-weights
        * Schedule the palliative care appointments for those that are on palliative care at initiation
        """

        p = self.parameters
        sim = self.sim

        # ----- SCHEDULE MAIN POLLING EVENTS -----
        # Schedule main polling event to happen immediately
        self.polling_event = CervicalCancerMainPollingEvent(self)
        sim.schedule_event(self.polling_event, sim.date)

        # ----- SCHEDULE LOGGING EVENTS -----
        # Schedule logging event to happen immediately
        sim.schedule_event(CervicalCancerLoggingEvent(self), sim.date)

        # Look-up consumable item codes
        self.item_codes_cervical_can = get_consumable_item_codes_cancers(self)

        # Build linear models
        self.build_linear_models()

        # ----- DX TESTS -----
        # Create the diagnostic test representing screening and the use of a biopsy
        # in future could add different sensitivity according to target category
        for name, param, target_categories in (
            ('biopsy_for_cervical_cancer', 'sensitivity_of_biopsy_for_cervical_cancer', _STAGES),
            ('screening_with_xpert_for_cin_and_cervical_cancer', 'sensitivity_of_xpert_for_hpv_cin_cc',
             _HPV_CIN + _STAGES),
            ('screening_with_via_for_cin_and_cervical_cancer', 'sensitivity_of_via_for_cin_cc',
             _HPV_CIN[1:] + _STAGES),
        ):
            self.sim.modules['HealthSystem'].dx_manager.register_dx_test(**{name: DxTest(
                property='ce_hpv_cc_status', sensitivity=p[param], target_categories=list(target_categories))})

        # ----- DISABILITY-WEIGHT -----
        if "HealthBurden" in self.sim.modules:
            get_daly_weight = self.sim.modules["HealthBurden"].get_daly_weight
            # For those with cancer (any stage prior to stage 4) and never treated
            # ("Diagnosis and primary therapy phase of cervical cancer": "Cancer, diagnosis and primary therapy ",
            #  "has pain, nausea, fatigue, weight loss and high anxiety.")
            self.daly_wts["stage_1_3"] = get_daly_weight(sequlae_code=p['stage_1_3_daly_wt'])

            # For those with cancer (any stage prior to stage 4) and has been treated
            # ("Controlled phase of cervical cancer,Generic uncomplicated disease": "worry and daily medication,has a
            #  chronic disease that requires medication every day and causes some worry but minimal interference with
            #  daily activities".)
            self.daly_wts["stage_1_3_treated"] = get_daly_weight(sequlae_code=p['stage_1_3_treated_daly_wt'])

            # For those in stage 4: no palliative care
            # ("Metastatic phase of cervical cancer: "Cancer, metastatic","has severe pain, extreme fatigue, weight
            #  loss and high anxiety.")
            self.daly_wts["stage4"] = get_daly_weight(sequlae_code=p['stage4_daly_wt'])

            # For those in stage 4: with palliative care. By assumption, we say that the weight for those in stage 4
            # with palliative care is the same as that for those with stage 1-3 cancers.
            self.daly_wts["stage4_palliative_care"] = self.daly_wts["stage_1_3"]

    def build_linear_models(self) -> None:
        """Build linear models"""
        # ----- LINEAR MODELS -----
        # Define LinearModels for the progression of cancer, in each 1 month period
        # NB. The effect being produced is that treatment only has the effect in the stage at which the
        # treatment was received.

        df = self.sim.population.props
        p = self.parameters
        lm = self.linear_models_for_progression_of_hpv_cc_status

        def status_is(origin):
            return Predictor('ce_hpv_cc_status').when(origin, 1.0).otherwise(0.0)

        def unsuppressed_hiv():
            return [Predictor().when(f'hv_inf & (hv_art == "{art}")', (p['rr_progress_cc_hiv']))
                    for art in ("on_not_vl_suppressed", "not")]

        lm['hpv'] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p['r_hpv'],
            Predictor('va_hpv')
            .when(1, p['rr_hpv_vaccinated'])
            .when(2, p['rr_hpv_vaccinated']),
            Predictor('age_years', conditions_are_mutually_exclusive=True)
            .when('.between(0,15)', 0.0)
            .when('>50', p['rr_hpv_age50plus']),
            Predictor('sex').when('M', 0.0),
            Predictor('ce_hpv_cc_status').when('none', 1.0).otherwise(0.0),
            *unsuppressed_hiv(),
        )

        lm['cin1'] = LinearModel(
            LinearModelType.MULTIPLICATIVE,
            p['r_cin1_hpv'],
            status_is('hpv'),
            *unsuppressed_hiv(),
            # Assume no progression if ever has had treatment
            Predictor('ce_ever_treated', conditions_are_exhaustive=True, conditions_are_mutually_exclusive=True).when(
                True, 0.0).when(False, 1.0),
        )

        statuses = _ALL_STATUSES
        for i in range(3, len(statuses)):
            stage, origin = statuses[i], statuses[i - 1]
            lm[stage] = LinearModel(
                LinearModelType.MULTIPLICATIVE, p[f'r_{stage}_{origin}'], status_is(origin), *unsuppressed_hiv())

        # Check that the dict labels are correct as these are used to set the value of ce_hpv_cc_status
        if not set(lm).union({'none'}) == set(df.ce_hpv_cc_status.cat.categories):
            logger.warning(key="warning", data="Label dict are not correct.")

        # Linear Model for the onset of vaginal bleeding, in each 1 month period, at various stages of the disease
        p_vaginal_bleeding_if_no_cc = p['p_vaginal_bleeding_if_no_cc']
        stage1 = p['r_vaginal_bleeding_cc_stage1']
        predictor = Predictor('ce_hpv_cc_status', conditions_are_mutually_exclusive=True,
                              conditions_are_exhaustive=True)
        for status in ('none', 'cin1', 'cin2', 'cin3'):
            predictor.when(status, p_vaginal_bleeding_if_no_cc)
        predictor.when('stage1', stage1)
        for stage in _STAGES[1:]:
            predictor.when(stage, p[f'rr_vaginal_bleeding_cc_{stage}'] * stage1)

        self.lm_onset_vaginal_bleeding = LinearModel.multiplicative(
            Predictor('sex', conditions_are_mutually_exclusive=True, conditions_are_exhaustive=True).when('M', 0.0)
                                                                                                    .when('F', 1.0),
            predictor
        )

    def on_birth(self, mother_id, child_id):
        """Initialise properties for a newborn individual.
        :param mother_id: the mother for this child
        :param child_id: the new child
        """
        df = self.sim.population.props
        for name, value in self._property_defaults().items():
            df.at[child_id, name] = value

    def report_daly_values(self):

        # This must send back a dataframe that reports on the HealthStates for all individuals over the past month

        df = self.sim.population.props  # shortcut to population properties dataframe for alive persons

        disability_series_for_alive_persons = pd.Series(index=df.index[df.is_alive], data=0.0)
        in_stage_1_3 = df.ce_hpv_cc_status.isin(['stage1', 'stage2a', 'stage2b', 'stage3'])
        in_stage4 = df.ce_hpv_cc_status == "stage4"

        for mask, key in (
            # Those with cancer stages before stage4 and have either never been treated or are no longer in the stage
            # in which they were treated
            (in_stage_1_3, 'stage_1_3'),
            # Those with cancer stages before stage4 and who have been treated and who are still in the stage in which
            # they were treated.
            (pd.notnull(df.ce_date_treatment) & in_stage_1_3
             & (df.ce_hpv_cc_status == df.ce_stage_at_which_treatment_given), 'stage_1_3_treated'),
            # Those in stage4 cancer (who have not had palliative care)
            (in_stage4 & (pd.isnull(df.ce_date_palliative_care)), 'stage4'),
            # Those in stage4 cancer, who have had palliative care
            (in_stage4 & (~pd.isnull(df.ce_date_palliative_care)), 'stage4_palliative_care'),
        ):
            disability_series_for_alive_persons.loc[mask] = self.daly_wts[key]

        return disability_series_for_alive_persons

    def report_summary_stats(self):
        df = self.sim.population.props
        number_by_age_group_sex = get_counts_by_sex_and_age_group(df, 'ce_hpv_cc_status', tuple(_HPV_CIN[1:] + _STAGES))
        return {'number_at_any_stage': number_by_age_group_sex}

    def do_at_generic_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        if 'vaginal_bleeding' in symptoms:
            schedule_hsi_event(
                HSI_CervicalCancer_Presentation_WithVaginalBleeding(person_id=person_id, module=self),
                priority=0,
                topen=self.sim.date,
                tclose=None)

    def choose_cin_procedure_and_schedule_it(self, person_id):
        """Function to decide treatment for individuals with CIN based on year and to schedule the relevant HSI.
        If year is >= transition-year then Thermoablation, else  Cryotherapy
        :param person_id: person of interest
        """
        hsi_event_class = HSI_CervicalCancer_CINRemoval_Thermoablation \
            if self.sim.date.year >= self.parameters['transition_to_thermo_year'] \
            else HSI_CervicalCancer_CINRemoval_Cryotherapy

        # Schedule HSI event
        self.sim.modules["HealthSystem"].schedule_hsi_event(
            hsi_event=hsi_event_class(module=self, person_id=person_id),
            priority=0,
            topen=self.sim.date,
            tclose=None
        )

# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------

class CervicalCancerMainPollingEvent(RegularEvent, PopulationScopeEventMixin):
    """
    Regular event that updates all cervical cancer properties for population:
    * Acquisition and progression of hpv, cin, cervical cancer
    * Symptom Development according to stage of cervical Cancer
    * Deaths from cervical cancer for those in stage4
    """

    def __init__(self, module):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(months=p['main_polling_frequency_months']))
        # scheduled to run every 1 month: do not change as this is hard-wired into the values of all the parameters.
        self.selected_for_screening_last_month = {}  # Will store number screened for logging purposes.

    def apply(self, population):
        df = population.props  # shortcut to dataframe
        year = self.sim.date.year
        m = self.module
        rng = m.rng
        p = m.parameters

        # -------------------- ACQUISITION AND PROGRESSION OF CANCER (ce_hpv_cc_status) -------------------------------

        # determine if the person had a treatment during this stage of cancer (nb. treatment only has an effect on
        #  reducing progression risk during the stage at which is received.
        for stage, lm in reversed(list(m.linear_models_for_progression_of_hpv_cc_status.items())):
            # Note (1): terms in the LinearModels make the progression only applicable in the "origin" class.
            # Note (2): stages are iterated in reverse order to prevent a person progressing through all stages in one
            # time-step
            gets_new_stage = lm.predict(df[lm.columns_used(df)].loc[df.is_alive], rng)
            idx_gets_new_stage = gets_new_stage[gets_new_stage].index

            df.loc[idx_gets_new_stage, 'ce_hpv_cc_status'] = stage

        # Apply the reversion probability to change some 'cin1' to 'none'
        has_cin1 = df.is_alive & (df.sex == 'F') & (df.ce_hpv_cc_status == 'cin1')
        df.loc[has_cin1, 'ce_hpv_cc_status'] = np.where(
            rng.random(size=len(df[has_cin1])) < p['prob_revert_from_cin1'],
            'none',
            df.loc[has_cin1, 'ce_hpv_cc_status']
        )

        # Update the ce_cc_ever property (only if is_alive is True and ce_cc_ever is not True)
        df.loc[(df['is_alive']) & (~df['ce_cc_ever']), 'ce_cc_ever'] = (
            (df['ce_hpv_cc_status'].isin(_STAGES)) | df['ce_ever_treated'])

        # -------------------------------- SCREENING FOR CERVICAL CANCER USING XPERT HPV TESTING AND VIA---------------
        # A subset of women will receive a screening test. Age of eligibility for screening depending on HIV status

        # Define screening age and interval criteria based on HIV status
        # Individuals with HIV are recommended for screening earlier and with more frequency
        # Individuals who have been treated for CIN previously are recommended for screening with more frequency
        def by_hiv_status(param):
            return np.where(df.hv_diagnosed, p[f'{param}_hv_pos'], p[f'{param}_hv_neg'])

        screening_interval_in_days = (by_hiv_status('yrs_between_screen') * DAYS_IN_YEAR).astype(int)
        days_since_last_screen = (self.sim.date - df.ce_date_last_screened).dt.days

        # Define the eligible population for screening
        eligible_population = (
                df.is_alive
                & (df.sex == 'F')
                & (~df.ce_current_cc_diagnosed)
                & (df.age_years.between(by_hiv_status('screening_min_age'), by_hiv_status('screening_max_age'),
                                        inclusive="left"))
                & (
                        df.ce_date_last_screened.isnull()   # Never screened
                        | (days_since_last_screen > screening_interval_in_days)  # ... or, due a screen
                        | (                                                        # .... time since cin treatment
                            (df["ce_date_cryotherapy"].notnull() | df["ce_date_thermoabl"].notnull())
                            & (days_since_last_screen > (p['min_yrs_between_screening_if_cin_treated'] * DAYS_IN_YEAR))
                          )
                )
        )
        eligible_idx = eligible_population[eligible_population].index

        # Screen eligible population (randomly selected), using VIA or Xpert depending on the year
        if year < p['transition_screening_method_year']:
            selected_screening_method, prob, event_class = 'VIA', 'prob_via_screen', HSI_CervicalCancer_Screening_VIA
        else:
            selected_screening_method, prob, event_class = \
                'Xpert', 'prob_xpert_screen', HSI_CervicalCancer_Screening_Xpert
        selected_for_screening = eligible_idx[rng.random(size=len(eligible_idx)) < p[prob]]

        # Schedule HSI events
        self.sim.modules['HealthSystem'].schedule_batch_of_individual_hsi_events(
            hsi_event_class=event_class,
            person_ids=selected_for_screening,
            priority=0,
            topen=self.sim.date,
            tclose=None,
            module=m,
        )

        # store number of those screened on this Event, for logging purposes.
        self.selected_for_screening_last_month = {selected_screening_method: len(selected_for_screening)}

        # -------------------- UPDATING OF SYMPTOM OF vaginal bleeding OVER TIME --------------------------------
        # Each time this event is called (every month) individuals with cervical cancer may develop the symptom of
        # vaginal bleeding.  Once the symptom is developed it never resolves naturally. It may trigger
        # health-care-seeking behaviour.
        already_has_vaginal_bleeding = self.sim.modules['SymptomManager'].who_has('vaginal_bleeding')
        onset_vaginal_bleeding = m.lm_onset_vaginal_bleeding.predict(
            df.loc[df.is_alive & ~df.index.isin(already_has_vaginal_bleeding)], rng)
        self.sim.modules['SymptomManager'].change_symptom(
            person_id=onset_vaginal_bleeding[onset_vaginal_bleeding].index.tolist(),
            symptom_string='vaginal_bleeding',
            add_or_remove='+',
            disease_module=m
        )

        # -------------------- DEATH FROM cervical CANCER ---------------------------------------
        # There is a risk of death for those in stage4 only. Death date is spread across 90d interval.
        stage4_idx = df.index[df.is_alive & (df.ce_hpv_cc_status == "stage4")]
        selected_to_die = stage4_idx[rng.random_sample(size=len(stage4_idx)) < p['r_death_cervical_cancer']]

        date_min = self.sim.date
        date_max = self.sim.date + pd.DateOffset(days=p['death_timing_spread_days'])
        for person_id in selected_to_die:
            self.sim.schedule_event(CervicalCancer_DeathInStage4(m, person_id), random_date(date_min, date_max, rng))

# ---------------------------------------------------------------------------------------------------------
#   NATURAL HISTORY EVENTS
# ---------------------------------------------------------------------------------------------------------

class CervicalCancer_DeathInStage4(Event, IndividualScopeEventMixin):
    """Does a Cervical Cancer death for a person in Stage 4."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):

        person = self.sim.population.props.loc[person_id, ['is_alive', 'ce_hpv_cc_status']]

        # Only kill the person is they are alive and still in stage4
        if not (person['is_alive'] and (person['ce_hpv_cc_status'] == 'stage4')):
            return

        self.sim.modules['Demography'].do_death(individual_id=person_id,
                                                originating_module=self.module,
                                                cause='CervicalCancer')

# ---------------------------------------------------------------------------------------------------------
#   HEALTH SYSTEM INTERACTION EVENTS
# ---------------------------------------------------------------------------------------------------------

class _CervicalCancerHSIMixin(CancerHSIMixin):
    """Mixin for the HSI events of this module (setting TREATMENT_ID, appointment footprint, facility level and
    bed-days from class attributes), which also declares the equipment `EQUIPMENT` (if not None) on creation."""

    ACCEPTED_FACILITY_LEVEL = '1a'
    EQUIPMENT = None

    def __init__(self, module, person_id):
        super().__init__(module, person_id)
        if self.EQUIPMENT is not None:
            self.add_equipment(self.EQUIPMENT)


class _ScreeningMixin(_CervicalCancerHSIMixin):
    """Screening with a test (`TEST`: 'via' or 'xpert'); a positive result sets `DETECTED_PROPERTY` and leads to
    `_follow_up`."""

    TEST: str
    DETECTED_PROPERTY: str

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        item_codes = self.module.item_codes_cervical_can
        test = self.TEST

        # Check consumables are available
        cons_avail = self.get_consumables(
            item_codes=item_codes[f'cervical_cancer_screening_{test}'],
            optional_item_codes=item_codes[f'cervical_cancer_screening_{test}_optional'])

        if cons_avail:

            # Run a test to diagnose whether the person has condition:
            dx_result = hs.dx_manager.run_dx_test(
                dx_tests_to_run=f'screening_with_{test}_for_cin_and_cervical_cancer',
                hsi_event=self
            )

            # Update properties
            df.loc[person_id, ["ce_date_last_screened", f"ce_date_{test}", "ce_ever_screened"]] = \
                [self.sim.date, self.sim.date, True]

            if dx_result:
                df.at[person_id, self.DETECTED_PROPERTY] = True
                self._follow_up(df, person_id)

    def _follow_up(self, df, person_id):
        raise NotImplementedError


class HSI_CervicalCancer_Screening_VIA(_ScreeningMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is triggered if individual in eligible population is selected for screening based using this method.

    CIN HSI is scheduled if individual is diagnosed with CIN2 or CIN3
    Biopsy HSI is scheuduled if individual is believed to have severe cervical dysplasia (stage 1 to 4) based on
    observation of lesions in screening

    """

    TREATMENT_ID = "CervicalCancer_Screening_VIA"
    EQUIPMENT = {'Cusco’s/ bivalved Speculum (small, medium, large)'}
    TEST = 'via'
    DETECTED_PROPERTY = 'ce_via_cin_ever_detected'

    def _follow_up(self, df, person_id):
        current_status = df.at[person_id, 'ce_hpv_cc_status']
        # CIN removal if suspected CIN2 or CIN3
        if current_status in ['cin2', 'cin3']:
            self.module.choose_cin_procedure_and_schedule_it(person_id)

        # Biopsy if suspected Stage 1 to Stage 4
        elif current_status in _STAGES:
            self._schedule(HSI_CervicalCancer_Biopsy)


class HSI_CervicalCancer_Screening_Xpert(_ScreeningMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is triggered if individual in eligible population is selected for screening based on xpert screening
    probability

     Care recommendation depends on HIV status.
     If individual does not have HIV, proceed to VIA screening for confirmation.
     If individual has HIV, then send to CIN treatment regardless of severity (stage of cancer is not as readily
     detectable in xpert screening, so this step is required). In the CIN treatment appointment, if it is deemed to be
     severe, then biopsy will occur at this point.
    """

    TREATMENT_ID = "CervicalCancer_Screening_Xpert"
    EQUIPMENT = {'Cusco’s/ bivalved Speculum (small, medium, large)', 'Conventional PCR Equipment set'}
    TEST = 'xpert'
    DETECTED_PROPERTY = 'ce_xpert_hpv_ever_pos'

    def _follow_up(self, df, person_id):
        # If HIV negative, do VIA to confirm diagnosis and next steps
        if not df.loc[person_id, 'hv_diagnosed']:
            if df.at[person_id, 'ce_hpv_cc_status'] != 'none':
                self._schedule(HSI_CervicalCancer_Screening_VIA)

        # IF HIV positive, send for CIN treatment; Biopsy will occur within CIN treatment if required based on
        # severity of cancer
        else:
            self.module.choose_cin_procedure_and_schedule_it(person_id)


class HSI_CervicalCancer_Presentation_WithVaginalBleeding(
    _CervicalCancerHSIMixin, HSI_Event, IndividualScopeEventMixin
):
    """
    This event is triggered if individual presents symptom of vaginal bleeding

    Patient is sent for follow-up biopsy based on prob_referral_biopsy_given_vaginal_bleeding
    """

    TREATMENT_ID = "CervicalCancer_Presentation"

    def apply(self, person_id, squeeze_factor):
        if self.module.rng.random() <= self.module.parameters['prob_referral_biopsy_given_vaginal_bleeding']:
            self._schedule(HSI_CervicalCancer_Biopsy)


class _CINRemovalMixin(_CervicalCancerHSIMixin):
    """CIN treatment, which is successful with probability given by parameter `PROB_SUCCESS_PARAM` for those with
    hpv/CIN. Those with ce_hpv_cc_status stage1+ are sent for biopsy if this has not been performed previously."""

    CONS_CORE: Optional[str] = None
    CONS_OPTIONAL: str
    DATE_PROPERTY: str
    PROB_SUCCESS_PARAM: str

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        m = self.module
        item_codes = m.item_codes_cervical_can

        # Check consumables are available
        cons_avail = self.get_consumables(
            item_codes=item_codes[self.CONS_CORE] if self.CONS_CORE is not None else None,
            optional_item_codes=item_codes[self.CONS_OPTIONAL])

        if cons_avail:
            # Record date and stage of starting treatment
            df.at[person_id, self.DATE_PROPERTY] = self.sim.date

            # If individual has CIN, there is a chance that CIN treatment is successful
            if df.at[person_id, "ce_hpv_cc_status"] in m.hpv_cin_options:
                if m.rng.random_sample() <= m.parameters[self.PROB_SUCCESS_PARAM]:
                    df.at[person_id, "ce_date_cin_removal"] = self.sim.date
                    df.at[person_id, "ce_hpv_cc_status"] = 'none'

            # If individual has ce_hpv_cc_status stage1+, CIN treatment cannot be successful and individual will be
            # sent for biopsy if biopsy has not been performed previously
            elif df.at[person_id, "ce_hpv_cc_status"] in m.hpv_stage_options and (not df.at[person_id, "ce_biopsy"]):
                self._schedule(HSI_CervicalCancer_Biopsy)


class HSI_CervicalCancer_CINRemoval_Cryotherapy(_CINRemovalMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is triggered if individual requires CIN Treatment.

    Success of treatment is defined by indivdidual's ce_hpv_cc_status and prob_cryotherapy_successful
    """

    TREATMENT_ID = "CervicalCancer_CINRemoval_Cryotherapy"
    EQUIPMENT = 'Cryotherapy unit'  # Essential Equipment
    CONS_CORE = 'cervical_cancer_cryotherapy'
    CONS_OPTIONAL = 'cervical_cancer_cryotherapy_optional'
    DATE_PROPERTY = 'ce_date_cryotherapy'
    PROB_SUCCESS_PARAM = 'prob_cryotherapy_successful'


class HSI_CervicalCancer_CINRemoval_Thermoablation(_CINRemovalMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is triggered if individual requires CIN Treatment and year is 2024 or after

    Success of treatment is defined by indivdidual's ce_hpv_cc_status and prob_thermoabl_successful
    """

    TREATMENT_ID = "CervicalCancer_CINRemoval_Thermoablation"
    EQUIPMENT = {'LLETZ Machines', 'Cusco’s/ bivalved Speculum (small, medium, large)'}  # Essential Equipment
    CONS_OPTIONAL = 'cervical_cancer_thermoablation_optional'
    DATE_PROPERTY = 'ce_date_thermoabl'
    PROB_SUCCESS_PARAM = 'prob_thermoabl_successful'


class HSI_CervicalCancer_Biopsy(_CervicalCancerHSIMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_CervicalCancer_Screening_*, HSI_CervicalCancer_Presentation_WithVaginalBleeding,
    HSI_CervicalCancer_CIN_Cryotherapy, or HSI_CervicalCancer_CIN_Thermoablation

    This event begins the investigation that may result in diagnosis of cervical cancer and the scheduling of
    palliative care if diagnosis is stage 4
    """

    TREATMENT_ID = "CervicalCancer_Biopsy"
    ACCEPTED_FACILITY_LEVEL = '3'
    EQUIPMENT = {'Ultrasound scanning machine', 'Ordinary Microscope',
                 'Cusco’s/ bivalved Speculum (small, medium, large)'}  # Essential equipment

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        hs = self.sim.modules["HealthSystem"]
        cons_avail = self.get_consumables(
            item_codes=self.module.item_codes_cervical_can['screening_biopsy_core'],
            optional_item_codes=self.module.item_codes_cervical_can['screening_biopsy_endoscopy_cystoscopy_optional'])

        if cons_avail:
            # Use a biopsy to diagnose whether the person has cervical cancer
            dx_result = hs.dx_manager.run_dx_test(dx_tests_to_run='biopsy_for_cervical_cancer', hsi_event=self)
            df.at[person_id, "ce_biopsy"] = True
            status = df.at[person_id, 'ce_hpv_cc_status']

            # If biopsy confirms that individual does not have cervical cancer but CIN is detected, then individual is
            # sent for CIN treatment
            if (not dx_result) and (status in self.module.hpv_cin_options):
                self.module.choose_cin_procedure_and_schedule_it(person_id)

            # If biopsy confirms that individual has cervical cancer, register diagnosis and either refer to treatment
            # or palliative care
            elif dx_result and (status in self.module.hpv_stage_options):
                # Record date of diagnosis:
                df.at[person_id, 'ce_date_diagnosis'] = self.sim.date
                df.at[person_id, 'ce_stage_at_diagnosis'] = status
                df.at[person_id, 'ce_current_cc_diagnosed'] = True
                df.at[person_id, 'ce_ever_diagnosed'] = True

                # Start treatment, or palliative care if in stage4 (assume accurate detection of stage4)
                self._schedule(
                    HSI_CervicalCancer_Treatment_Start if status != 'stage4' else HSI_CervicalCancer_PalliativeCare)


class HSI_CervicalCancer_Treatment_Start(_CervicalCancerHSIMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_CervicalCancer_Biopsy following a diagnosis of
    cervical Cancer. It initiates the treatment of cervical Cancer.
    It is only for persons with a cancer that is not in stage4 and who have been diagnosed.
    Successful treatment, put people back in 'hpv' stage (from which a progression is not possible)
    """

    TREATMENT_ID = "CervicalCancer_Treatment_Start"
    APPT_FOOTPRINT = {"MajorSurg": 1}
    ACCEPTED_FACILITY_LEVEL = '3'
    BEDDAYS = 5

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        p = self.module.parameters
        item_codes = self.module.item_codes_cervical_can
        self.add_equipment(self.healthcare_system.equipment.from_pkg_names('Major Surgery'))

        # If the status is already in `stage4`, start palliative care (instead of treatment)
        if df.at[person_id, "ce_hpv_cc_status"] == 'stage4':
            self._schedule(HSI_CervicalCancer_PalliativeCare)
            return self.make_appt_footprint({})

        # Check that the person starting treatment has diagnosis date
        if pd.isnull(df.at[person_id, "ce_date_diagnosis"]):
            logger.warning(key="warning", data="Person treated for cervical cancer does not have diagnosis date")

        # Check that consumables are available
        if self.get_consumables(item_codes=item_codes['treatment_surgery_core'],
                                optional_item_codes=item_codes['treatment_surgery_optional']):
            # Log the use of adjuvant chemotherapy: try cisplatin first, if not available try fluorouracil (if neither
            # are available, there will be no treatment)
            for drug in ('cisplatin', 'fluorouracil'):
                if self.get_consumables(item_codes=item_codes[f'cervical_cancer_treatment_chemotherapy_{drug}'],
                                        optional_item_codes=item_codes['iv_drug_cons']):
                    break
            else:
                return

            # Record date and stage of starting treatment
            df.at[person_id, "ce_date_treatment"] = self.sim.date
            df.at[person_id, "ce_ever_treated"] = True
            df.at[person_id, "ce_stage_at_which_treatment_given"] = df.at[person_id, "ce_hpv_cc_status"]

            # stop vaginal bleeding
            self.sim.modules['SymptomManager'].change_symptom(
                person_id=person_id,
                symptom_string='vaginal_bleeding',
                add_or_remove='-',
                disease_module=self.module
            )

            # cure individual based on corresponding probabilities (stage1/2a/2b/3; otherwise 1.0)
            current_stage = df.at[person_id, "ce_hpv_cc_status"]
            prob_cure_at_this_stage = p[f'prob_cure_{current_stage}'] \
                if current_stage in ("stage1", "stage2a", "stage2b", "stage3") else 1.0

            if self.module.rng.random() <= prob_cure_at_this_stage:
                # Reset properties for this person at this episode is, in effect, over.
                # (Resets to 'hpv' stage, and no re-progression possible; see linear_models)
                df.at[person_id, "ce_hpv_cc_status"] = 'hpv'
                df.at[person_id, 'ce_current_cc_diagnosed'] = False
                df.at[person_id, 'ce_cured_date_cc'] = self.sim.date

            # Schedule a post-treatment check:
            self._schedule(HSI_CervicalCancer_Treatment_PostTreatmentCheck,
                           topen=self.sim.date + DateOffset(months=p['initial_post_treatment_check_months']))


class HSI_CervicalCancer_Treatment_PostTreatmentCheck(_CervicalCancerHSIMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This event is scheduled by HSI_CervicalCancer_StartTreatment and itself.
    It is only for those who have undergone treatment for cervical Cancer.
    If the person has developed cancer to stage4, the patient is initiated on palliative care; otherwise a further
    appointment is scheduled for one year.
    """

    TREATMENT_ID = "CervicalCancer_Treatment_PostTreatmentCheck"
    ACCEPTED_FACILITY_LEVEL = '3'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        p = self.module.parameters

        if df.at[person_id, 'ce_hpv_cc_status'] == 'stage4':
            # If person has progressed to stage4, then start Palliative Care immediately:
            self._schedule(HSI_CervicalCancer_PalliativeCare)

        else:
            months_since_treatment = int(
                (self.sim.date - df.at[person_id, 'ce_date_treatment']) // pd.Timedelta(days=30))

            if months_since_treatment < 12:
                months_to_next_appt = p['months_to_next_appt_treated_less_than_12_mo_ago']
            elif months_since_treatment < 36:
                months_to_next_appt = p['months_to_next_appt_treated_12_to_36_mo_ago']
            elif months_since_treatment < 60:
                months_to_next_appt = p['months_to_next_appt_treated_36_to_60_mo_ago']
            else:
                return  # no more follow-up appointments

            self.sim.modules["HealthSystem"].schedule_hsi_event(
                self, topen=self.sim.date + DateOffset(months=months_to_next_appt), tclose=None, priority=0)


class HSI_CervicalCancer_PalliativeCare(_CervicalCancerHSIMixin, HSI_Event, IndividualScopeEventMixin):
    """
    This is the event for palliative care. It does not affect the patients progress but does affect the disability
     weight and takes resources from the healthsystem.
    This event is scheduled by either:
    * HSI_CervicalCancer_Biopsy following a diagnosis of cervical Cancer at stage4.
    * HSI_CervicalCancer_PostTreatmentCheck following progression to stage4 during treatment.
    * Itself for the continuance of care.
    It is only for persons with a cancer in stage4.
    """

    TREATMENT_ID = "CervicalCancer_PalliativeCare"
    APPT_FOOTPRINT = {}
    ACCEPTED_FACILITY_LEVEL = '2'
    BEDDAYS = 'palliative_care_bed_days'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        # Check that the person is in stage4
        if not (df.at[person_id, "ce_hpv_cc_status"] == 'stage4'):
            logger.warning(key="warning", data="Person with palliative care not in stage 4.")

        # Check consumables are available
        if self.get_consumables(item_codes=self.module.item_codes_cervical_can['palliation']):
            # If consumables are available and the treatment will go ahead - add the used equipment
            self.add_equipment({'Infusion pump', 'Drip stand'})

            # Record the start of palliative care if this is first appointment
            if pd.isnull(df.at[person_id, "ce_date_palliative_care"]):
                df.at[person_id, "ce_date_palliative_care"] = self.sim.date

            # Schedule another instance of the event
            self.sim.modules["HealthSystem"].schedule_hsi_event(
                self,
                topen=self.sim.date + DateOffset(months=self.module.parameters['palliative_care_interval_months']),
                tclose=None,
                priority=0
            )

# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class CervicalCancerLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """The only logging event for this module"""

    def __init__(self, module):
        """schedule logging to repeat every 1 month
        """
        self.repeat = 1
        super().__init__(module, frequency=DateOffset(months=self.repeat))

    def apply(self, population):
        """Compute statistics regarding the current status of persons and output to the logger
        """
        df = population.props
        p = self.module.parameters
        now = self.sim.date

        # CURRENT STATUS COUNTS
        # Create dictionary for each subset, adding prefix to key name, and adding to make a flat dict for logging.
        # Current counts: total, total hiv negative, total hiv positive
        df_alive_females = df.loc[df.is_alive & (df['sex'] == 'F') & (df['age_years'] > 15)]
        out = {f'total_{k}': v for k, v in df_alive_females.ce_hpv_cc_status.value_counts().items()}
        for label, mask in (('hivneg', ~df_alive_females['hv_inf']), ('hivpos', df_alive_females['hv_inf'])):
            out.update({f'total_{label}_{k}': v
                        for k, v in df_alive_females.loc[mask].ce_hpv_cc_status.value_counts().items()})

        out.update({
            'total_males': len(df[df.is_alive & (df['sex'] == 'M')]),
            'total_dead': (~df['is_alive']).sum(),
            'total_overall': len(df),
        })

        # Calculate the decimal year
        decimal_year = now.year + (now.timetuple().tm_yday - 1) / 365.25
        date_1_year_ago = now - pd.DateOffset(years=1)
        date_1p25_years_ago = now - pd.DateOffset(days=456)
        date_0p75_years_ago = now - pd.DateOffset(days=274)

        def n_past_year(col):
            return df[col].between(date_1_year_ago, now).sum()

        died_of_cc_past_year = df.date_of_death.between(date_1_year_ago, now) & (df.cause_of_death == "CervicalCancer")
        n_deaths_past_year = died_of_cc_past_year.sum()

        has_cc = df.is_alive & df.ce_hpv_cc_status.isin(_STAGES)
        cc = has_cc.sum()
        prop_cc_hiv = (has_cc & df.hv_inf).sum() / cc if cc > 0 else np.nan

        screened_last_month = self.module.polling_event.selected_for_screening_last_month

        alive_women = df['is_alive'] & (df['sex'] == 'F')
        alive_women_15plus = alive_women & (df['age_years'] >= 15)
        diagnosed_past_year = df['ce_date_diagnosis'].between(date_1_year_ago, now)
        diagnosed_1_year_ago = df.ce_date_diagnosis.between(date_1p25_years_ago, date_0p75_years_ago)
        n_diagnosed_past_year = diagnosed_past_year.sum()
        n_women_alive = alive_women.sum()
        living_with_diagnosed_cc = df['ce_date_diagnosis'].notnull()
        n_women_living_with_diagnosed_cc = living_with_diagnosed_cc.sum()

        out.update({
            "rounded_decimal_year": round(decimal_year, 2),
            "n_deaths_past_year": n_deaths_past_year,
            "n_deaths_cc_hivneg_past_year": ((~df['hv_inf']) & died_of_cc_past_year).sum(),
            "n_deaths_cc_hivpos_past_year": ((df['hv_inf']) & died_of_cc_past_year).sum(),
            "n_treated_past_year": n_past_year('ce_date_treatment'),
            "n_cured_past_year": n_past_year('ce_cured_date_cc'),
            "prop_cc_hiv": prop_cc_hiv,
            **{f"n_diagnosed_past_year_{stage}": (diagnosed_past_year & (df.ce_stage_at_diagnosis == stage)).sum()
               for stage in _STAGES},
            "n_ever_diagnosed": ((df['is_alive']) & (df['ce_ever_diagnosed'])).sum(),
            "n_screened_xpert_this_month": screened_last_month.get("Xpert", 0),
            "n_screened_via_this_month": screened_last_month.get("VIA", 0),
            "n_women_alive": n_women_alive,
            "n_women_alive_1549": (alive_women_15plus & (df['age_years'] < 50)).sum(),
            "n_ever_screened": (
                (df['is_alive']) &
                (df['ce_ever_screened']) &
                (
                    (
                        (df['age_years'] > p['screening_min_age_hv_neg']) &
                        (df['age_years'] < p['screening_max_age_hv_neg']) &
                        (~df['hv_diagnosed'])
                    ) |
                    (
                        (df['age_years'] > p['screening_min_age_hv_pos']) &
                        (df['age_years'] < p['screening_max_age_hv_pos']) &
                        (~df['hv_diagnosed'])
                    )
                )
            ).sum(),
            "n_women_vaccinated": (alive_women_15plus & df['va_hpv']).sum(),
            **{f"n_vaginal_bleeding_{stage}": (
                df.is_alive & (df.sy_vaginal_bleeding == 2) & (df.ce_hpv_cc_status == stage)).sum()
               for stage in _STAGES},
            "n_diagnosed_past_year": n_diagnosed_past_year,
            "rate_diagnosed_cc": n_diagnosed_past_year / n_women_alive,
            "cc": cc,
            "n_women_living_with_diagnosed_cc": n_women_living_with_diagnosed_cc,
            "n_women_living_with_diagnosed_cc_age_lt_30": (living_with_diagnosed_cc & (df['age_years'] < 30)).sum(),
            "n_women_living_with_diagnosed_cc_age_3050":
                (living_with_diagnosed_cc & (df['age_years'] > 29) & (df['age_years'] < 50)).sum(),
            "n_women_living_with_diagnosed_cc_age_gt_50": (living_with_diagnosed_cc & (df['age_years'] > 49)).sum(),
            "n_diagnosed_1_year_ago": diagnosed_1_year_ago.sum(),
            "n_diagnosed_1_year_ago_died": (diagnosed_1_year_ago & ~df.is_alive).sum(),
            "n_women_hiv_unsuppressed": (alive_women_15plus & (
                ((df['hv_art'] == 'on_not_vl_suppressed') | (df['hv_art'] == 'not')) & (df['hv_inf']))).sum(),
            "n_women_hivneg": (alive_women & (df['age_years'] > 15) & (~df['hv_inf'])).sum(),
            "n_women_hivpos": (alive_women & (df['age_years'] > 15) & (df['hv_inf'])).sum(),
            "n_thermoabl_past_year": n_past_year('ce_date_thermoabl'),
            "n_cryotherapy_past_year": n_past_year('ce_date_cryotherapy'),
            "n_via_past_year": n_past_year('ce_date_via'),
            "n_xpert_past_year": n_past_year('ce_date_xpert'),
            "n_via_cin_ever_detected": ((df['is_alive']) & (df['ce_via_cin_ever_detected'])).sum(),
        })

        count_summary = {
            "population": len(df.is_alive),
            "n_deaths_past_year": n_deaths_past_year,
            "n_women_alive": n_women_alive,
            "n_women_living_with_diagnosed_cc": n_women_living_with_diagnosed_cc,
        }

        logger.info(key="deaths", data=count_summary, description="summary of deaths")

        logger.info(key="all", data=out, description="all_data")
