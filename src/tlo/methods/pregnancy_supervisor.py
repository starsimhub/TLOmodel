from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from tlo import (
    DAYS_IN_MONTH,
    DAYS_IN_YEAR,
    Date,
    DateOffset,
    Module,
    Parameter,
    Property,
    Types,
    logging,
)
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel
from tlo.methods import Metadata, labour, pregnancy_helper_functions, pregnancy_supervisor_lm
from tlo.methods.care_of_women_during_pregnancy import (
    HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare,
    HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact,
    HSI_CareOfWomenDuringPregnancy_FocusedANCVisit,
    HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement,
    HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour,
    HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy,
)
from tlo.methods.causes import Cause
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin, HSI_GenericEmergencyFirstAppt
from tlo.methods.postnatal_supervisor import apply_progression_of_hypertensive_disorders
from tlo.util import BitsetHandler, read_csv_files, get_person_properties

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Default values of the properties of this module (set at initialisation and on birth)
PROPERTY_DEFAULTS = {
    'ps_gestational_age_in_weeks': 0, 'ps_date_of_anc1': pd.NaT, 'ps_ectopic_pregnancy': 'none',
    'ps_placenta_praevia': False, 'ps_multiple_pregnancy': False, 'ps_syphilis': False,
    'ps_anaemia_in_pregnancy': 'none', 'ps_anc4': False, 'ps_abortion_complications': 0,
    'ps_prev_spont_abortion': False, 'ps_prev_stillbirth': False, 'ps_htn_disorders': 'none',
    'ps_prev_pre_eclamp': False, 'ps_gest_diab': 'none', 'ps_prev_gest_diab': False, 'ps_placental_abruption': False,
    'ps_antepartum_haemorrhage': 'none', 'ps_premature_rupture_of_membranes': False, 'ps_chorioamnionitis': False,
    'ps_emergency_event': False}

# Properties which are reset (to their default value) when a pregnancy ends
PROPERTIES_RESET_AFTER_PREGNANCY = [
    'ps_gestational_age_in_weeks', 'ps_date_of_anc1', 'ps_multiple_pregnancy', 'ps_placenta_praevia', 'ps_syphilis',
    'ps_anaemia_in_pregnancy', 'ps_anc4', 'ps_htn_disorders', 'ps_gest_diab', 'ps_placental_abruption',
    'ps_antepartum_haemorrhage', 'ps_premature_rupture_of_membranes', 'ps_chorioamnionitis', 'ps_emergency_event']

# Linear models (and the 'target' rate parameter used as their intercept) scaled according to the distribution of
# predictors in the population at initialisation and following the parameter update
MODELS_TO_SCALE = [
    ('placenta_praevia', 'prob_placenta_praevia'), ('maternal_anaemia', 'baseline_prob_anaemia_per_month'),
    ('gest_diab', 'prob_gest_diab_per_month'), ('gest_htn', 'prob_gest_htn_per_month'),
    ('pre_eclampsia', 'prob_pre_eclampsia_per_month'), ('placental_abruption', 'prob_placental_abruption_per_month'),
    ('antenatal_stillbirth', 'prob_still_birth_per_month'), ('early_initiation_anc4', 'odds_early_init_anc4'),
    ('spontaneous_abortion', 'prob_spontaneous_abortion_per_month'),
    ('early_onset_labour', 'baseline_prob_early_labour_onset')]
LABOUR_MODELS_TO_SCALE = [
    ('uterine_rupture_ip', 'prob_uterine_rupture'), ('postnatal_check', 'odds_will_attend_pnc'),
    ('probability_delivery_at_home', 'odds_deliver_at_home'),
    ('probability_delivery_health_centre', 'odds_deliver_in_health_centre')]


class PregnancySupervisor(Module, GenericFirstAppointmentsMixin):
    """This module is responsible for simulating the antenatal period of pregnancy (the period from conception until
     the termination of pregnancy). A number of outcomes are managed by this module including early pregnancy loss
     (induced/spontaneous abortion, ectopic pregnancy and antenatal stillbirth) and pregnancy complications of the
     antenatal period (nutritional deficiencies , anaemia, placental praevia/abruption,
     premature rupture of membranes (PROM), chorioamnionitis, hypertensive disorders (gestational hypertension,
     pre-eclampsia, eclampsia), gestational diabetes, maternal death). This module calculates likelihood of care seeking
     for routine antenatal care and emergency obstetric care in the event of severe complications."""

    def __init__(self, name=None):
        super().__init__(name)

        # First we define dictionaries which will store the current parameters of interest (to allow parameters to
        # change between 2010 and 2020) and the linear models
        self.current_parameters = dict()
        self.ps_linear_models = dict()

        # Here we define the mother and newborn information dictionary which stored surplus information about women
        # across the length of pregnancy and the postnatal period
        self.mother_and_newborn_info = dict()

        # This variable will store a Bitset handler for the property ps_abortion_complications
        self.abortion_complications = None

        # Default values of the mni dictionary. Dates of onset/resolution of complications are stored (as keys
        # '<complication>_onset'/'<complication>_resolution') to calculate DALYs
        self.default_mni_values = {
            'delete_mni': False,  # if True, mni deleted in report_daly_values function
            'didnt_seek_care': False, 'cons_not_avail': False, 'comp_not_avail': False, 'hcw_not_avail': False,
            'ga_anc_one': 0, 'anc_ints': [],
            **dict.fromkeys(['abortion_onset', 'abortion_haem_onset', 'abortion_sep_onset', 'eclampsia_onset',
                             'mild_mod_aph_onset', 'severe_aph_onset', 'chorio_onset'], pd.NaT),
            'chorio_in_preg': False,  # use in predictor in newborn linear models
            **dict.fromkeys(['ectopic_onset', 'ectopic_rupture_onset', 'gest_diab_onset', 'gest_diab_diagnosed_onset',
                             'gest_diab_resolution', 'none_anaemia_onset', 'none_anaemia_resolution',
                             'mild_anaemia_onset', 'mild_anaemia_resolution', 'moderate_anaemia_onset',
                             'moderate_anaemia_resolution', 'severe_anaemia_onset', 'severe_anaemia_resolution',
                             'mild_anaemia_pp_onset', 'mild_anaemia_pp_resolution', 'moderate_anaemia_pp_onset',
                             'moderate_anaemia_pp_resolution', 'severe_anaemia_pp_onset', 'severe_anaemia_pp_resolution',
                             'hypertension_onset', 'hypertension_resolution', 'obstructed_labour_onset', 'sepsis_onset',
                             'uterine_rupture_onset', 'mild_mod_pph_onset', 'severe_pph_onset', 'secondary_pph_onset',
                             'vesicovaginal_fistula_onset', 'vesicovaginal_fistula_resolution',
                             'rectovaginal_fistula_onset', 'rectovaginal_fistula_resolution'], pd.NaT),
            'test_run': False,  # used by labour module when running some model tests
            'pred_syph_infect': pd.NaT,  # date syphilis is predicted to onset
            'new_onset_spe': False, 'cs_indication': 'none'}

        self.default_labour_values = {
            'labour_state': None,  # Term Labour (TL), Early Preterm (EPTL), Late Preterm (LPTL) or Post Term (POTL)
            'birth_weight': 'normal_birth_weight', 'birth_size': 'average_for_gestational_age',
            'delivery_setting': None,  # home_birth, health_centre, hospital
            'twins': None, 'twin_count': 0, 'twin_one_comps': False, 'pnc_twin_one': 'none',
            'bf_status_twin_one': 'none', 'eibf_status_twin_one': False, 'an_placental_abruption': None,
            'corticosteroids_given': False, 'clean_birth_practices': False, 'abx_for_prom_given': False,
            'abx_for_pprom_given': False, 'endo_pp': False, 'retained_placenta': False, 'uterine_atony': False,
            'amtsl_given': False, 'cpd': False,
            'mode_of_delivery': 'vaginal_delivery',  # vaginal_delivery, instrumental, caesarean_section
            'neo_will_receive_resus_if_needed': False, 'hsi_cant_run': False, 'sought_care_for_complication': False,
            'sought_care_labour_phase': 'none', 'referred_for_cs': False, 'referred_for_blood': False,
            'received_blood_transfusion': False, 'referred_for_surgery': False, 'death_in_labour': False,
            'single_twin_still_birth': False, 'will_receive_pnc': 'none', 'passed_through_week_one': False}

        # n.b. default_all_mni_values is the same dict object as default_mni_values (which therefore also contains the
        # labour values)
        self.default_all_mni_values = self.default_mni_values
        self.default_all_mni_values.update(self.default_labour_values)

        # Finally we create a dictionary to capture the frequency of key outcomes for logging
        self.mnh_outcome_counter = pregnancy_helper_functions.generate_mnh_outcome_counter()['counter']

    INIT_DEPENDENCIES = {'Demography'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden', 'Malaria', 'CardioMetabolicDisorders', 'Hiv'}

    ADDITIONAL_DEPENDENCIES = {
         'Contraception', 'HealthSystem', 'Labour', 'CareOfWomenDuringPregnancy', 'Lifestyle'}

    METADATA = {Metadata.DISEASE_MODULE,
                Metadata.USES_HEALTHBURDEN}

    # Declare Causes of Death
    CAUSES_OF_DEATH = {cause: Cause(gbd_causes='Maternal disorders', label='Maternal Disorders') for cause in (
        'ectopic_pregnancy', 'spontaneous_abortion', 'induced_abortion', 'antepartum_haemorrhage',
        'severe_gestational_hypertension', 'severe_pre_eclampsia', 'eclampsia', 'antenatal_sepsis')}

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {'maternal': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders')}

    PARAMETERS = {key: Parameter(type_, description) for type_, specs in (
        (Types.LIST, (
            # n.b. Parameters are stored as LIST variables due to containing values to match both 2010 and 2015 data.
            # ECTOPIC PREGNANCY...
            ('prob_ectopic_pregnancy', 'probability of ectopic pregnancy'),
            ('prob_care_seeking_ectopic_pre_rupture', 'probability a woman will seek care for ectopic pregnancy prior '
                                                      'to rupture'),
            ('prob_ectopic_pregnancy_death', 'probability of a woman dying from a ruptured ectopic pregnancy'),
            # TWINS...
            ('prob_multiples', 'probability that a woman is currently carrying more than one pregnancy'),
            # PLACENTA PRAEVIA
            ('prob_placenta_praevia', 'probability that this womans pregnancy will be complicated by placenta praevia'),
            ('rr_placenta_praevia_previous_cs', 'relative risk of placenta praevia in a woman who has previously '
                                                'delivered via caesarean section'),
            # SYPHILIS
            ('prob_syphilis_during_pregnancy',
             'probability that this womans will develop syphilis during her pregnancy'),
        )),
        (Types.REAL, (
            # SPONTANEOUS AND INDUCED ABORTION
            ('prob_previous_miscarriage_at_baseline', 'probability that a woman at baseline will have previously '
                                                      'experienced a miscarriage'),
        )),
        (Types.LIST, (
            ('prob_spontaneous_abortion_per_month', 'underlying risk of spontaneous abortion per month'),
            ('rr_spont_abortion_age_35', 'relative risk of spontaneous abortion in women aged 35 years or older'),
            ('rr_spont_abortion_age_31_34', 'relative risk of spontaneous abortion in women aged 31-34 years old'),
            ('rr_spont_abortion_prev_sa', 'relative risk of spontaneous abortion in women who have previously '
                                          'experiences spontaneous abortion'),
            ('prob_complicated_sa', 'probability that a woman who experiences spontaneous abortion with experience any '
                                    'complications'),
            ('prob_induced_abortion_per_month', 'underlying risk of induced abortion per month'),
            ('prob_complicated_ia', 'probability that a woman who experiences induced abortion with experience any '
                                    'complications'),
            ('prob_haemorrhage_post_abortion', 'probability of haemorrhage following an abortion'),
            ('prob_sepsis_post_abortion', 'probability of sepsis following an abortion'),
            ('prob_injury_post_abortion', 'probability of injury following an abortion'),
            ('prob_induced_abortion_death', 'underlying risk of death following an induced abortion'),
            ('prob_spontaneous_abortion_death', 'underlying risk of death following an spontaneous abortion'),
            # ANAEMIA...
            ('baseline_prob_anaemia_per_month',
             'baseline risk of a woman developing anaemia secondary only to pregnant'),
            ('rr_anaemia_maternal_malaria', 'relative risk of anaemia secondary to malaria infection'),
            ('rr_anaemia_hiv_no_art', 'relative risk of anaemia for a woman with HIV not on ART'),
            ('prob_mild_mod_sev_anaemia', 'probabilities that a womans anaemia will be mild, moderate or severe'),
            # GESTATIONAL DIABETES...
            ('prob_gest_diab_per_month', 'underlying risk of gestational diabetes per month without the impact of risk '
                                         'factors'),
            ('rr_gest_diab_obesity', 'Relative risk of gestational diabetes for women who are obese'),
            # HYPERTENSIVE DISORDERS...
            ('prob_gest_htn_per_month', 'underlying risk of gestational hypertension per month without the impact of '
                                        'risk factors'),
            ('rr_gest_htn_obesity', 'Relative risk of gestational hypertension for women who are obese'),
            ('prob_pre_eclampsia_per_month', 'underlying risk of pre-eclampsia per month without the impact of risk '
                                             'factors'),
            ('rr_pre_eclampsia_obesity', 'Relative risk of pre-eclampsia for women who are obese'),
            ('rr_pre_eclampsia_multiple_pregnancy', 'Relative risk of pre-eclampsia for women who are pregnant with '
                                                    'twins'),
            ('rr_pre_eclampsia_chronic_htn',
             'Relative risk of pre-eclampsia in women who are chronically hypertensive'),
            ('rr_pre_eclampsia_diabetes_mellitus',
             'Relative risk of pre-eclampsia in women who have diabetes mellitus'),
            ('probs_for_mgh_matrix', 'probability of mild gestational hypertension moving between states: gestational '
                                     'hypertension, severe gestational hypertension, mild pre-eclampsia, severe '
                                     'pre-eclampsia, eclampsia'),
            ('probs_for_sgh_matrix', 'probability of severe gestational hypertension moving between states: '
                                     'gestational hypertension, severe gestational hypertension, mild pre-eclampsia, '
                                     'severe pre-eclampsia, eclampsia'),
            ('probs_for_mpe_matrix', 'probability of mild pre-eclampsia moving between states: gestational '
                                     'hypertension, severe gestational hypertension, mild pre-eclampsia, severe '
                                     'pre-eclampsia, eclampsia'),
            ('probs_for_spe_matrix', 'probability of severe pre-eclampsia moving between states: gestational '
                                     'hypertension, severe gestational hypertension, mild pre-eclampsia, severe '
                                     'pre-eclampsia, eclampsia'),
            ('probs_for_ec_matrix', 'probability of eclampsia moving between states: gestational hypertension, severe '
                                    'gestational hypertension, mild pre-eclampsia, severe pre-eclampsia, eclampsia'),
            ('prob_severe_pre_eclampsia_death', 'probability of death for a woman experiencing acute severe '
                                                'pre-eclampsia'),
            ('prob_eclampsia_death', 'probability of death for a woman experiencing eclampsia'),
            ('prob_monthly_death_severe_htn', 'monthly risk of death for a woman with severe hypertension'),
            # PLACENTAL ABRUPTION...
            ('prob_placental_abruption_per_month', 'monthly probability that a woman will develop placental abruption'),
            ('rr_placental_abruption_hypertension', 'Relative risk of placental abruption in women with hypertension'),
            ('rr_placental_abruption_previous_cs', 'Relative risk of placental abruption in women who delivered '
                                                   'previously via caesarean section'),
            # ANTEPARTUM HAEMORRHAGE...
            ('prob_aph_placenta_praevia', 'risk of antepartum haemorrhage due to ongoing placenta praevia'),
            ('prob_aph_placental_abruption', 'risk of antepartum haemorrhage due to placental abruption'),
            ('prob_mod_sev_aph', 'probabilities that APH is mild/moderate or severe'),
            ('prob_antepartum_haemorrhage_death', 'probability of death for a woman suffering acute antepartum '
                                                  'haemorrhage'),
            # PROM...
            ('prob_prom_per_month', 'monthly probability that a woman will experience premature rupture of membranes'),
            # CHORIOAMNIONITIS...
            ('prob_chorioamnionitis', 'monthly probability of a women developing chorioamnionitis'),
            ('prob_antenatal_sepsis_death', 'case fatality rate for chorioamnionitis'),
            # PRETERM LABOUR...
            ('baseline_prob_early_labour_onset', 'monthly baseline risk of labour onsetting before term'),
            ('rr_preterm_labour_post_prom', 'relative risk of early labour onset following PROM'),
            ('rr_preterm_labour_anaemia', 'relative risk of early labour onset in women with anaemia'),
            ('rr_preterm_labour_malaria', 'relative risk of early labour onset in women with malaria'),
            ('rr_preterm_labour_multiple_pregnancy',
             'relative risk of early labour onset in women pregnant with twins'),
            # ANTENATAL STILLBIRTH...
            ('prob_still_birth_per_month',
             'underlying risk of stillbirth per month without the impact of risk factors'),
            ('rr_still_birth_ga_41', 'relative risk of still birth in women with gestational age 41 weeks'),
            ('rr_still_birth_ga_42', 'relative risk of still birth in women with gestational age 42 weeks'),
            ('rr_still_birth_ga_>42', 'relative risk of still birth in women with gestational age > 42 weeks'),
            ('rr_still_birth_gest_diab', 'relative risk of still birth in women with gestational diabetes'),
            ('rr_still_birth_diab_mellitus', 'relative risk of still birth in women with diabetes mellitus'),
            ('rr_still_birth_maternal_malaria', 'relative risk of still birth in women with malaria'),
            ('rr_still_birth_maternal_syphilis', 'relative risk of still birth in women with syphilis'),
            ('rr_still_birth_pre_eclampsia', 'relative risk of still birth in women with pre-eclampsia'),
            ('rr_still_birth_eclampsia', 'relative risk of still birth in women with eclampsia'),
            ('rr_still_birth_gest_htn', 'relative risk of still birth in women with mild gestational hypertension'),
            ('rr_still_birth_chronic_htn', 'relative risk of still birth in women with chronic hypertension'),
            ('rr_still_birth_aph', 'relative risk of still birth in women with antepartum haemorrhage'),
            ('rr_still_birth_chorio', 'relative risk of still birth in women with chorioamnionitis'),
            # CARE SEEKING (NOT ANC)...
            ('prob_seek_care_pregnancy_complication', 'Probability that a woman who is pregnant will seek care in the '
                                                      'event of a complication'),
            ('prob_seek_care_pregnancy_loss', 'Probability that a woman who has developed complications post pregnancy '
                                              'loss will seek care'),
            ('prob_seek_care_induction', 'Probability that a woman who is post term will seek care for induction of '
                                         'labour'),
            # CARE SEEKING (ANC)...
            ('prob_anc1_months_2_to_4', 'list of probabilities that a woman will attend her first ANC visit at either '
                                        'month 2, 3 or 4 of pregnancy'),
            ('prob_anc1_months_5_to_9', 'list of probabilities that a woman will attend her first ANC visit on months '
                                        '5-10'),
            ('odds_early_init_anc4', 'probability of a woman undergoing 4 or more basic ANC visits with the first '
                                     'visit occurring prior or during month 4 of pregnancy (EANC4+)'),
            *((f'aor_early_anc4_{a}_{a + 4}', f'adjusted odds ratio of EANC4+ in women aged {a}-{a + 4}')
              for a in range(20, 50, 5)),
            ('aor_early_anc4_2010', 'adjusted odds ratio of EANC4+ in 2010'),
            ('aor_early_anc4_2015', 'adjusted odds ratio of EANC4+ in 2015'),
            ('aor_early_anc4_parity_2_3', 'adjusted odds ratio of EANC4+ in women with a parity of 2-3'),
            ('aor_early_anc4_parity_4_5', 'adjusted odds ratio of EANC4+ in women with a parity of 4-5'),
            ('aor_early_anc4_parity_6+', 'adjusted odds ratio of EANC4+ in women with a parity of 6+'),
            ('aor_early_anc4_secondary_edu', 'adjusted odds ratio of EANC4+ in women with secondary education'),
            ('aor_early_anc4_tertiary_edu', 'adjusted odds ratio of EANC4+ in women with tertiary education'),
            ('aor_early_anc4_richest_wealth', 'adjusted odds ratio of EANC4+ in women in the richest wealth quintile'),
            ('prob_late_initiation_anc4', 'probability a woman will undertake 4 or more ANC visits with the first '
                                          'being after 4 months'),
            ('prob_early_initiation_anc_below4', 'probabilities a woman will attend fewer than 4 ANC visits but the '
                                                 'first visit will occur before month 4'),
            ('prob_early_anc_at_facility_level_1_2',
             'probabilities a woman will attend ANC 1 at facility levels 1 or 2'),
            # TREATMENT EFFECTS...
            ('treatment_effect_ectopic_pregnancy_treatment', 'Treatment effect of ectopic pregnancy case management'),
            ('treatment_effect_post_abortion_care', 'Treatment effect of post abortion care'),
            ('treatment_effect_iron_folic_acid_anaemia', 'relative effect of daily iron and folic acid treatment on '
                                                         'risk of maternal anaemia '),
            ('treatment_effect_calcium_pre_eclamp', 'risk reduction of pre-eclampsia for women taking daily calcium '
                                                    'supplementation'),
            ('treatment_effect_gest_htn_calcium', 'Effect of calcium supplementation on risk of developing gestational '
                                                  'hypertension'),
            ('treatment_effect_anti_htns_progression', 'Effect of anti hypertensive medication in reducing the risk of '
                                                       'progression from mild to severe hypertension'),
            ('prob_glycaemic_control_diet_exercise', 'probability a womans GDM is controlled by diet and exercise '
                                                     'during the first month of treatment'),
            ('prob_glycaemic_control_orals', 'probability a womans GDM is controlled by oral anti-diabetics during the '
                                             'first month of treatment'),
            ('treatment_effect_gdm_case_management', 'Treatment effect of GDM case management on mothers risk of '
                                                     'stillbirth '),
            ('treatment_effect_still_birth_food_sups', 'risk reduction of still birth for women receiving nutritional '
                                                       'supplements'),
        )),
        (Types.INT, (
            # ANALYSIS PARAMETERS...
            ('anc_service_structure', 'stores type of ANC service being delivered in the model (anc4 or anc8) and is '
                                      'used in analysisscripts to change ANC structure'),
            ('analysis_year', 'Year on which the pregnancy analysis event is scheduled to update any relevant '
                              'parameters for analysis (1st day 1st month)'),
        )),
        (Types.BOOL, (
            ('ps_analysis_in_progress', 'Used within the pregnancy_helper_function to signify that analysis is '
                                        'currently being conducted'),
            ('alternative_anc_coverage', 'Signals within the analysis event that an alternative level of ANC coverage '
                                         'has been determined following the events run'),
            ('alternative_anc_quality', 'Signals within the analysis event that an alternative level of ANC quality '
                                        'has been determined following the events run'),
        )),
        (Types.REAL, (
            ('anc_availability_odds', 'Target odds of early initiation of ANC4+ when analysis is being conducted - '
                                      'only applied ifalternative_anc_coverage is true '),
            ('anc_availability_probability', 'Target probability of quality/consumables when analysis is being '
                                             'conducted - only applied if alternative_anc_quality is true'),
        )),
        (Types.BOOL, (
            ('alternative_ip_anc_quality', 'Signals within the analysis event that an alternative level of inpatient '
                                           'ANC quality has been determined following the events run'),
        )),
        (Types.REAL, (
            ('ip_anc_availability_probability', 'Target probability of quality/consumables when analysis is being '
                                                'conducted - only applied if alternative_ip_anc_quality is true'),
        )),
        (Types.BOOL, (
            ('sens_analysis_min', 'Signals within the analysis event and code that sensitivity analysis is being '
                                  'undertaken in which ANC is blocked from occurring'),
            ('sens_analysis_max', 'Signals within the analysis event and code that sensitivity analysis is being '
                                  'undertaken in which the maximum coverage of ANC is enforced'),
            ('interventions_analysis', 'Signals within the analysis event and code that intervention-based analysis is '
                                       'being undertaken in which the maximum coverage of ANC is enforced'),
        )),
        (Types.LIST, (
            ('interventions_under_analysis', 'Intervention for which their availability is being changed during '
                                             'analysis'),
            ('all_interventions', 'Names of all maternal and newborn health interventions'),
        )),
        (Types.REAL, (
            ('intervention_analysis_availability', 'Probability an intervention which is included in '
                                                   '"interventions_under_analysis" will beavailable'),
        )),
        (Types.INT, (
            # MODULE DESIGN, TIMING & SCHEDULING PARAMETERS ...
            ('parameter_update_year', 'Year when parameters are updated from 2010 to 2015 values'),
            ('main_polling_frequency_weeks', 'Frequency of PregnancySupervisorEvent in weeks'),
            ('hsi_event_window_days', 'HSI event tclose window in days'),
            ('pregnancy_max_days', 'Maximum days for pregnancy feasible'),
            ('death_delay_days_after_abortion', 'Days to delay death event after abortion'),
            ('death_delay_days_after_ectopic_rupture', 'Days to delay death event after ectopic rupture to allow any '
                                                       'treatment effects to mitigate risk of death '),
            ('ectopic_event_min_weeks', 'Minimum weeks before ectopic pregnancy event'),
            ('ectopic_event_max_weeks', 'Maximum weeks before ectopic pregnancy event'),
            ('ectopic_rupture_min_weeks', 'Minimum weeks before ectopic rupture event'),
            ('ectopic_rupture_max_weeks', 'Maximum weeks before ectopic rupture event'),
            ('week_anc_care_seeking_applied', 'Weeks of gestation at which initial care seeking is applied'),
            ('week_length_minus_one', 'Length of a week minus one day, allows for scheduling of early ANC cases'),
            # AGE & GESTATIONAL THRESHOLDS...
            ('min_age_reproductive', 'Minimum age for reproductive period'),
            ('max_age_reproductive', 'Maximum age for reproductive period'),
            ('gestation_week_for_first_risk_application', 'Gestational age in weeks when initial pregnancy risks are '
                                                          'applied'),
            ('gestation_week_ectopic_limit', 'Gestational age limit in weeks for ectopic pregnancy'),
            ('gestation_week_min_for_glycemic_diabetes', 'Minimum gestational age to apply gestational diabetes '
                                                         'control event'),
            ('preterm_labour_min_weeks', 'Min weeks to be classified as preterm labour'),
            *((f'preterm_labour_gestation_{g}_max',
               f'Maximum gestation week for preterm labour calculation at {g} weeks') for g in (22, 27, 31, 35)),
            # ANC VISIT SCHEDULING RANGES...
            *((f'anc_month_{m}_{x}_week', f'{x.title()}imum week for ANC month {m}') for m in range(2, 10)
              for x in ('min', 'max')),
            ('earliest_anc_care_seeking_month', 'Earliest month ANC can be scheduled'),
        )),
    ) for key, description in specs}

    PROPERTIES = {key: Property(type_, *spec) for key, type_, *spec in (
        ('ps_gestational_age_in_weeks', Types.REAL, 'current gestational age, in weeks, of a woman pregnancy'),
        ('ps_date_of_anc1', Types.DATE, 'Date first ANC visit is scheduled for'),
        ('ps_ectopic_pregnancy', Types.CATEGORICAL, 'Whether a woman is experiencing ectopic pregnancy and its current '
                                                    'state', ['none', 'not_ruptured', 'ruptured']),
        ('ps_multiple_pregnancy', Types.BOOL, 'Whether a woman is pregnant with multiple fetuses'),
        ('ps_placenta_praevia', Types.BOOL, 'Whether a woman pregnancy will be complicated by placentapraevia'),
        ('ps_syphilis', Types.BOOL, 'Whether a woman has syphilis during pregnancy'),
        ('ps_anaemia_in_pregnancy', Types.CATEGORICAL, 'Whether a woman has anaemia in pregnancy and its severity',
         ['none', 'mild', 'moderate', 'severe']),
        ('ps_anc4', Types.BOOL, 'Whether this woman is predicted to attend 4 or more antenatal care visits during her '
                                'pregnancy'),
        ('ps_abortion_complications', Types.BITSET, 'Bitset column holding types of abortion complication'),
        ('ps_prev_spont_abortion', Types.BOOL, 'Whether this woman has had any previous pregnancies end in spontaneous '
                                               'abortion'),
        ('ps_prev_stillbirth', Types.BOOL, 'Whether this woman has had any previous pregnancies end in still birth'),
        ('ps_htn_disorders', Types.CATEGORICAL, 'if this woman suffers from a hypertensive disorder of pregnancy',
         ['none', 'gest_htn', 'severe_gest_htn', 'mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia']),
        ('ps_prev_pre_eclamp', Types.BOOL, 'whether this woman has experienced pre-eclampsia in a previous pregnancy'),
        ('ps_gest_diab', Types.CATEGORICAL, 'whether this woman is experiencing gestational diabetes',
         ['none', 'uncontrolled', 'controlled']),
        ('ps_prev_gest_diab', Types.BOOL, 'whether this woman has ever suffered from gestational diabetes during a '
                                          'previous pregnancy'),
        ('ps_placental_abruption', Types.BOOL, 'Whether this woman is experiencing placental abruption'),
        ('ps_antepartum_haemorrhage', Types.CATEGORICAL, 'severity of this womans antepartum haemorrhage',
         ['none', 'mild_moderate', 'severe']),
        ('ps_premature_rupture_of_membranes', Types.BOOL,
         'whether this woman has experience rupture of membranes before the onset of labour. If this is <37 weeks from '
         'gestation the woman has preterm premature rupture of membranes'),
        ('ps_chorioamnionitis', Types.BOOL, 'Whether a woman is experiencing chorioamnionitis'),
        ('ps_emergency_event', Types.BOOL,
         'signifies a woman in undergoing an acute emergency event in her pregnancy- used to consolidated care seeking '
         'in the instance of multiple complications'),
    )}

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        # load parameters from the resource file
        parameter_dataframe = read_csv_files(resourcefilepath / 'ResourceFile_PregnancySupervisor',
                                            files='parameter_values')
        self.load_parameters_from_dataframe(parameter_dataframe)

        # Here we map 'disability' parameters to associated DALY weights to be passed to the health burden module.
        # Currently this module calculates and reports all DALY weights from all maternal modules
        if 'HealthBurden' in self.sim.modules.keys():
            get_daly_weight = self.sim.modules['HealthBurden'].get_daly_weight
            self.parameters['ps_daly_weights'] = {name: get_daly_weight(sequela) for name, sequela in {
                'abortion': 352, 'abortion_haem': 339, 'abortion_sep': 340, 'ectopic': 351, 'ectopic_rupture': 338,
                'mild_mod_aph': 339, 'severe_aph': 338, 'chorio': 340, 'mild_anaemia': 476, 'mild_anaemia_pp': 476,
                'moderate_anaemia': 480, 'moderate_anaemia_pp': 478, 'severe_anaemia': 478, 'severe_anaemia_pp': 478,
                'eclampsia': 861, 'hypertension': 343, 'gest_diab': 971, 'obstructed_labour': 348,
                'uterine_rupture': 338, 'sepsis': 340, 'mild_mod_pph': 339, 'severe_pph': 338, 'secondary_pph': 339,
                'vesicovaginal_fistula': 349, 'rectovaginal_fistula': 350}.items()}

    def initialise_population(self, population):
        df = population.props
        for col, value in PROPERTY_DEFAULTS.items():
            df.loc[df.is_alive, col] = value

        # This bitset property stores 'types' of complication that can occur after an abortion
        self.abortion_complications = BitsetHandler(self.sim.population, 'ps_abortion_complications',
                                                    ['sepsis', 'haemorrhage', 'injury', 'other'])

        # Finally, for women of reproductive age at baseline, we determine if they have ever previous experience a
        # miscarriage. This impacts future likelihood of miscarriage.
        params = self.parameters
        reproductive_age_women = df.index[df.is_alive & (df.sex == 'F') &
                                          (df.age_years > params['min_age_reproductive']) &
                                          (df.age_years < params['max_age_reproductive'])]
        previous_miscarriage = (self.rng.random_sample(len(reproductive_age_women)) <
                                params['prob_previous_miscarriage_at_baseline'])
        df.loc[reproductive_age_women[previous_miscarriage], 'ps_prev_spont_abortion'] = True

    def initialise_simulation(self, sim):
        # self.current_parameters is used to store the module level parameters for this time period
        pregnancy_helper_functions.update_current_parameter_dictionary(self, list_position=0)
        params = self.current_parameters

        # Next we register and schedule the PregnancySupervisorEvent, the logging event and the parameter update event
        sim.schedule_event(PregnancySupervisorEvent(self), sim.date)
        sim.schedule_event(PregnancyLoggingEvent(self), sim.date + DateOffset(years=1))
        sim.schedule_event(ParameterUpdateEvent(self), Date(max(params['parameter_update_year'], self.sim.date.year),
                                                            1, 1))

        # ... and finally register and schedule the parameter override event. This is used in analysis scripts to change
        # key parameters after the simulation 'burn in' period. The event is schedule to run even when analysis is not
        # conducted but no changes to parameters can be made.
        if self.sim.date.year <= params['analysis_year']:
            sim.schedule_event(PregnancyAnalysisEvent(self), Date(params['analysis_year'], 1, 1))

        # ==================================== LINEAR MODEL EQUATIONS =================================================
        # We create all of the custom linear models used within this module (stored in pregnancy_supervisor_lm.py).
        # These predict: probability of attending four ANC visits with the first visit occurring during or prior to the
        # fourth month of pregnancy (early_initiation_anc4), probability of death following ectopic pregnancy,
        # complicated miscarriage or induced abortion, and the monthly probability of miscarriage prior to 28 weeks,
        # anaemia, going into labour before term (early_onset_labour), placental abruption, antepartum haemorrhage (which
        # may only occur in the presence of praevia or abruption), gestational diabetes, gestational hypertension,
        # pre-eclampsia and antenatal stillbirth. placenta_praevia is the per-pregnancy probability of the placenta
        # covering the cervix (a predictor of antenatal bleeding)
        module_models = ('maternal_anaemia', 'early_onset_labour', 'pre_eclampsia', 'antenatal_stillbirth')
        self.ps_linear_models = {
            name: LinearModel.custom(
                getattr(pregnancy_supervisor_lm, 'preterm_labour' if name == 'early_onset_labour' else name),
                **({'module': self} if name in module_models else {'parameters': params}))
            for name in ['early_initiation_anc4', 'ectopic_pregnancy_death', 'spontaneous_abortion',
                         'spontaneous_abortion_death', 'induced_abortion_death', 'maternal_anaemia',
                         'early_onset_labour', 'placenta_praevia', 'placental_abruption', 'antepartum_haem',
                         'gest_diab', 'gest_htn', 'pre_eclampsia', 'antenatal_stillbirth']}

        # Scale models according to distribution of predictors in the dataframe at baseline, updating the parameter used
        # as the intercept of the linear models
        for model, parameter_key in MODELS_TO_SCALE:
            pregnancy_helper_functions.scale_linear_model_at_initialisation(
                self, model=self.ps_linear_models[model], parameter_key=parameter_key)

    def on_birth(self, mother_id, child_id):
        df = self.sim.population.props
        for col, value in PROPERTY_DEFAULTS.items():
            df.at[child_id, col] = value

    def further_on_birth_pregnancy_supervisor(self, mother_id):
        """
        This function is called by the on_birth function of NewbornOutcomes module or following an intrapartum
        stillbirth in the Labour Module. This function contains additional code related to the pregnancy supervisor
        module that should be ran on_birth. These additional on_birth functions ensure each modules
        (pregnancy,antenatal care, labour, newborn, postnatal) on_birth code is ran in the correct sequence
        (as this can vary depending on how modules are registered)
        :param mother_id: mothers individual id
        """
        df = self.sim.population.props
        mni = self.mother_and_newborn_info

        if not df.at[mother_id, 'is_alive']:
            return

        # We reset all women gestational age when they deliver as they are no longer pregnant
        df.at[mother_id, 'ps_gestational_age_in_weeks'] = 0
        df.at[mother_id, 'ps_date_of_anc1'] = pd.NaT

        # And store her anaemia status to calculate the prevalence of anaemia on birth
        if df.at[mother_id, 'ps_anaemia_in_pregnancy'] != 'none':
            self.mnh_outcome_counter[f'an_anaemia_{df.at[mother_id, "ps_anaemia_in_pregnancy"]}'] += 1

        # We currently assume that hyperglycemia due to gestational diabetes resolves following birth
        if df.at[mother_id, 'ps_gest_diab'] != 'none':
            df.at[mother_id, 'ps_gest_diab'] = 'none'

            # We store the date of resolution for women who were aware of their diabetes (as the DALY weight only
            # occurs after diagnosis)
            if not pd.isnull(mni[mother_id]['gest_diab_onset']):
                pregnancy_helper_functions.store_dalys_in_mni(mother_id, mni, 'gest_diab_resolution', self.sim.date)

    def on_hsi_alert(self, person_id, treatment_id):
        logger.debug(key='message', data='This is PregnancySupervisor, being alerted about a health system interaction '
                                         f'person {person_id} for: {treatment_id}')

    def report_daly_values(self):
        """
        This function calculates and reports the monthly daly weight values accumulated from Maternal Disorders. For
        simplicity all daly weights from Maternal Disorders are reported in this module (though may be attributable to
        conditions occurring antenatally, intrapartum or postnatally). Individual level monthly-daly weights are
        calculated using the mni dictionary where date of complication onset/resolution is stored.
        :return: daly_series
        """
        df = self.sim.population.props
        p = self.parameters['ps_daly_weights']
        mni = self.mother_and_newborn_info
        month_ago = self.sim.date - DateOffset(months=1)

        logger.debug(key='message', data='This is PregnancySupervisor reporting my health values')
        monthly_daly = dict()

        def log_error_if_negative(person):
            if not monthly_daly[person] >= 0:
                logger.info(key='error', data=f'Daly wt not correctly assigned for person {person}')

        # First we define a function that calculates disability associated with 'acute' complications of pregnancy
        def acute_daly_calculation(person, complication):
            onset = mni[person][f'{complication}_onset']

            # If the complication has onset within the last month we assume that the woman receives the whole weight
            # for that daly (otherwise she does not accrue dalys)
            if not pd.isnull(onset) and month_ago <= onset <= self.sim.date:
                monthly_daly[person] += p[complication]

                # Ensure some weight is assigned
                if onset != self.sim.date and monthly_daly[person] == 0:
                    logger.info(key='error', data=f'Daly wt not correctly assigned for person {person}')

                # Reset the variable within the mni dictionary to prevent double counting
                mni[person][f'{complication}_onset'] = pd.NaT

        # Next we define a function that calculates disability associated with 'chronic' complications of pregnancy
        def chronic_daly_calculations(person, complication):
            onset, resolution = mni[person][f'{complication}_onset'], mni[person][f'{complication}_resolution']

            # If the complication hasn't occurred, the function ends
            if pd.isnull(onset):
                return

            if pd.isnull(resolution):
                # If the complication has not yet resolved, and started more than a month ago, the woman gets a
                # months disability
                if onset < month_ago:
                    monthly_daly[person] += (p[complication] / DAYS_IN_YEAR) * (DAYS_IN_YEAR / 12)

                # Otherwise, if the complication started this month she gets a daly weight relative to the number of
                # days she has experience the complication
                elif month_ago <= onset <= self.sim.date:
                    days_since_onset = pd.Timedelta((self.sim.date - onset), unit='d')
                    monthly_daly[person] += days_since_onset.days * (p[complication] / DAYS_IN_YEAR)
                    log_error_if_negative(person)

            # Its possible for a condition to resolve (via treatment) and onset within the same month (i.e. anaemia). If
            # so, here we calculate how many days this month an individual has suffered
            elif resolution < onset:
                if (resolution == month_ago) and (onset == self.sim.date):
                    return

                # Calculate daily weight and how many days this woman hasnt had the complication, using the average
                # days in a month to calculate how many days shes had the complication this month
                days_without_complication = pd.Timedelta((onset - resolution), unit='d')
                days_with_comp = DAYS_IN_MONTH - days_without_complication.days
                monthly_daly[person] += (p[complication] / DAYS_IN_YEAR) * days_with_comp
                log_error_if_negative(person)

                mni[person][f'{complication}_resolution'] = pd.NaT

            else:
                # If the complication has truly resolved, check the dates make sense
                if not resolution >= onset:
                    logger.info(key='error', data=f'Complication resolution has occurred before onset in {person}')
                    return

                # We calculate how many days she has been free of the complication this month to determine how
                # many days she has suffered from the complication this month
                days_free_of_comp_this_month = pd.Timedelta((self.sim.date - resolution), unit='d')
                mid_way_calc = month_ago + days_free_of_comp_this_month
                days_with_comp_this_month = pd.Timedelta((self.sim.date - mid_way_calc), unit='d')
                monthly_daly[person] += days_with_comp_this_month.days * (p[complication] / DAYS_IN_YEAR)
                log_error_if_negative(person)

                # Reset the dates to stop additional disability being applied
                mni[person][f'{complication}_onset'] = pd.NaT
                mni[person][f'{complication}_resolution'] = pd.NaT

        # Then for each alive person in the MNI we cycle through all the complications that can lead to disability and
        # calculate their individual daly weight for the month
        for person in list(mni):
            if not df.at[person, 'is_alive']:
                continue

            monthly_daly[person] = 0
            for complication in ['abortion', 'abortion_haem', 'abortion_sep', 'ectopic', 'ectopic_rupture',
                                 'mild_mod_aph', 'severe_aph', 'chorio', 'eclampsia', 'obstructed_labour',
                                 'sepsis', 'uterine_rupture', 'mild_mod_pph', 'severe_pph', 'secondary_pph']:
                acute_daly_calculation(complication=complication, person=person)

            for complication in ['hypertension', 'gest_diab', 'mild_anaemia', 'moderate_anaemia',
                                 'severe_anaemia', 'mild_anaemia_pp', 'moderate_anaemia_pp', 'severe_anaemia_pp',
                                 'vesicovaginal_fistula', 'rectovaginal_fistula']:
                chronic_daly_calculations(complication=complication, person=person)

            # ensure value doesnt exceed one
            if monthly_daly[person] > 1:
                monthly_daly[person] = 1

            # delete_mni is used to signify that pregnancy has ended. We delete the mni variable for women whose
            # pregnancy has ended prematurely via this monthly function to allow for daly weights to be calculated
            # for women who are no long pregnant -this check ensures women who are still pregnant do not have the
            # entry in the mni deleted
            if mni[person]['delete_mni']:
                if (df.at[person, 'is_pregnant'] or df.at[person, 'la_is_postpartum'] or
                   (df.at[person, 'ps_ectopic_pregnancy'] != 'none')):
                    mni[person]['delete_mni'] = False
                else:
                    del mni[person]

        daly_series = pd.Series(data=0, index=df.index[df.is_alive])
        daly_series[monthly_daly.keys()] = list(monthly_daly.values())

        return daly_series

    def pregnancy_supervisor_property_reset(self, id_or_index):
        """
        This function is called when all properties housed in the PregnancySupervisorModule should be reset. For example
        following pregnancy loss
        :param id_or_index: pass the function either an individual ID (INT) or index of subset of data frame
        """
        df = self.sim.population.props
        for col in PROPERTIES_RESET_AFTER_PREGNANCY:
            df.loc[id_or_index, col] = PROPERTY_DEFAULTS[col]

    def apply_linear_model(self, lm, where):
        """
        Helper function will apply the linear model (lm) on the rows of the population dataframe selected by `where`
        to get a probability of some event happening to each individual. It then returns a series with same index with
        bools indicating the outcome based on the toss of the biased coin.
        :param lm: The linear model
        :param where: Boolean mask selecting the rows of the population dataframe
        :return: Series with same index containing outcomes (bool)
        """
        df = self.sim.population.props
        df_slice = df[lm.columns_used(df)].loc[where]
        return self.rng.random_sample(len(df_slice)) < lm.predict(df_slice, year=self.sim.date.year)

    def lm_outcome(self, lm_name, where):
        """Returns the index of the rows selected by `where` for which the outcome predicted by the linear model
        `lm_name` occurs (see apply_linear_model)"""
        outcome = self.apply_linear_model(self.ps_linear_models[lm_name], where)
        return outcome.index[outcome]

    def random_outcome(self, where, probability):
        """Returns the index of the rows selected by `where` for which an outcome with the given probability occurs"""
        index = where.index[where]
        return index[self.rng.random_sample(len(index)) < probability]

    def at_gestation(self, gestation_of_interest, *conditions):
        """Returns a boolean mask selecting women who are alive, pregnant (and not ectopic) and at the given
        gestational age, and for whom all the additional conditions (boolean masks) are True"""
        df = self.sim.population.props
        mask = (df.is_alive & df.is_pregnant & (df.ps_gestational_age_in_weeks == gestation_of_interest) &
                (df.ps_ectopic_pregnancy == 'none'))
        for condition in conditions:
            mask &= condition
        return mask

    def schedule_hsi_now(self, hsi_event):
        """Schedules an HSI event to occur today (with the default window for antenatal HSIs)"""
        self.sim.modules['HealthSystem'].schedule_hsi_event(
            hsi_event, priority=0, topen=self.sim.date,
            tclose=self.sim.date + DateOffset(days=self.current_parameters['hsi_event_window_days']))

    def schedule_anc_one(self, individual_id, anc_month):
        """
        This functions calculates the correct date each woman will attend her first ANC contact and schedules the visit
         for newly pregnant women depending on their predicted month of attendance
        :param anc_month: month of pregnancy that woman will attend ANC 1
        :param individual_id: individual_id
        """
        df = self.sim.population.props
        params = self.current_parameters

        # As care seeking is applied at week 8 gestational age, women who seek care within month two must attend within
        # the next week
        if anc_month == params['earliest_anc_care_seeking_month']:
            days_until_anc = self.rng.randint(0, params['week_length_minus_one'])

        else:
            # Otherwise we draw a week between the min max weeks (defined by parameters) for predicted month of visit,
            # and then a random day
            weeks_of_visit = self.rng.randint(params[f'anc_month_{anc_month}_min_week'],
                                              params[f'anc_month_{anc_month}_max_week']) - \
                params['week_anc_care_seeking_applied']
            days_until_anc = weeks_of_visit * 7 + self.rng.randint(0, params['week_length_minus_one'])

        first_anc_date = self.sim.date + DateOffset(days=days_until_anc)

        # We store that date as a property which is used by the HSI to ensure the event only runs when it should
        df.at[individual_id, 'ps_date_of_anc1'] = first_anc_date

        # Now the correct ANC HSI is scheduled depending on the ANC contact schedule that has been provided via
        # params['anc_service_structure'] - This functionality allows for comparative analysis of the focused ANC (4
        # visits recommended) and 8 contact scheduled (8 visits recommended) structures
        if params['anc_service_structure'] == 8:
            first_anc_appt = HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact(
                self.sim.modules['CareOfWomenDuringPregnancy'], person_id=individual_id)

        elif params['anc_service_structure'] == 4:
            first_anc_appt = HSI_CareOfWomenDuringPregnancy_FocusedANCVisit(
                self.sim.modules['CareOfWomenDuringPregnancy'], person_id=individual_id, visit_number=1)

        self.sim.modules['HealthSystem'].schedule_hsi_event(
            first_anc_appt, priority=0, topen=first_anc_date,
            tclose=first_anc_date + DateOffset(days=params['hsi_event_window_days']))

    def apply_risk_of_spontaneous_abortion(self, gestation_of_interest):
        """
        This function applies risk of spontaneous abortion to a slice of data frame and is called by
        PregnancySupervisorEvent. It calls the do_after_abortion function for women who loose their pregnancy (which
        resets properties, sets potential complications and care seeking)
        :param gestation_of_interest: gestation in weeks
        """
        for person in self.lm_outcome('spontaneous_abortion', self.at_gestation(gestation_of_interest)):
            self.do_after_abortion(person, 'spontaneous_abortion')

    def apply_risk_of_induced_abortion(self, gestation_of_interest):
        """
        This function applies risk of induced abortion to a slice of data frame and is called by
        PregnancySupervisorEvent. It calls the do_after_abortion for women who loose their pregnancy.
        :param gestation_of_interest: gestation in weeks
        """
        for person in self.random_outcome(self.at_gestation(gestation_of_interest),
                                          self.current_parameters['prob_induced_abortion_per_month']):
            self.do_after_abortion(person, 'induced_abortion')

    def do_after_abortion(self, individual_id, type_abortion):
        """
        This function is called for all women who experience a spontaneous or induced abortion. The function logs the
        pregnancy loss, resets key variables and determines risk of complication.
        :param individual_id: individual id
        :param type_abortion: STR "induced_abortion" or "spontaneous_abortion"
        """
        df = self.sim.population.props
        params = self.current_parameters

        # Log the pregnancy loss
        self.mnh_outcome_counter[type_abortion] += 1

        # This function officially ends a pregnancy through the contraception module (updates 'is_pregnant' and
        # determines post pregnancy contraception)
        self.sim.modules['Contraception'].end_pregnancy(individual_id)

        # Set the delete_mni variable true so after daly weights are calculated the woman is removed from the mni
        self.mother_and_newborn_info[individual_id]['delete_mni'] = True

        # Reset key pregnancy variables across modules
        self.reset_pregnancy_variables(individual_id, care_of_women=True)

        # Now determine if this pregnancy loss will lead to any complications, log the complicated pregnancy loss and
        # call the function which applies risk of each complication
        if type_abortion == 'spontaneous_abortion':
            df.at[individual_id, 'ps_prev_spont_abortion'] = True

        if self.rng.random_sample() < params[f'prob_complicated_{type_abortion[0]}a']:
            self.mnh_outcome_counter[f'complicated_{type_abortion}'] += 1
            self.apply_risk_of_abortion_complications(individual_id, type_abortion)

    def reset_pregnancy_variables(self, id_or_index, care_of_women):
        """Resets the due date (Labour) and pregnancy properties of this module (and optionally of the
        CareOfWomenDuringPregnancy module) following the end of a pregnancy"""
        self.sim.modules['Labour'].reset_due_date(id_or_index=id_or_index, new_due_date=pd.NaT)
        self.pregnancy_supervisor_property_reset(id_or_index=id_or_index)
        if care_of_women:
            self.sim.modules['CareOfWomenDuringPregnancy'].care_of_women_in_pregnancy_property_reset(
                id_or_index=id_or_index)

    def apply_risk_of_abortion_complications(self, individual_id, cause):
        """
        This function makes stores the type of complication experience by a woman following abortion.
        :param individual_id: individual_id
        :param cause: 'type' of abortion (spontaneous abortion OR induced abortion) (str)
        """
        params = self.current_parameters
        mni = self.mother_and_newborn_info

        # We apply a risk of developing specific complications associated with abortion type and store using a bitset
        # property (injury only occurs following induced abortion)
        complications = [('haemorrhage', 'abortion_haem_onset'), ('sepsis', 'abortion_sep_onset')]
        if cause == 'induced_abortion':
            complications.insert(0, ('injury', None))

        for complication, mni_variable in complications:
            if self.rng.random_sample() < params[f'prob_{complication}_post_abortion']:
                self.abortion_complications.set([individual_id], complication)
                if mni_variable is not None:
                    pregnancy_helper_functions.store_dalys_in_mni(individual_id, mni, mni_variable, self.sim.date)
                self.mnh_outcome_counter[f'{cause}_{complication}'] += 1

        if not self.abortion_complications.has_any([individual_id], 'sepsis', 'haemorrhage', 'injury', first=True):
            self.abortion_complications.set([individual_id], 'other')
            self.mnh_outcome_counter[f'{cause}_other_comp'] += 1

        # We assume only women with complicated abortions will experience disability
        pregnancy_helper_functions.store_dalys_in_mni(individual_id, mni, 'abortion_onset', self.sim.date)

        # Determine if those women will seek care
        self.care_seeking_pregnancy_loss_complications(individual_id, cause='abortion')

        # Schedule possible death
        self.sim.schedule_event(EarlyPregnancyLossDeathEvent(self, individual_id, cause=f'{cause}'),
                                self.sim.date + DateOffset(days=params['death_delay_days_after_abortion']))

    def apply_risk_of_anaemia(self, gestation_of_interest):
        """
        This function applies risk of anaemia to a slice of the data frame. It is called by PregnancySupervisorEvent
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props

        # We determine if a subset of pregnant women will become anaemic using a linear model, in which the
        # preceding deficiencies act as predictors
        anaemia = self.lm_outcome('maternal_anaemia', self.at_gestation(gestation_of_interest,
                                                                         df.ps_anaemia_in_pregnancy == 'none'))

        # We use a weight random draw to determine the severity of the anaemia
        df.loc[anaemia, 'ps_anaemia_in_pregnancy'] = pd.Series(
            self.rng.choice(['mild', 'moderate', 'severe'], p=self.current_parameters['prob_mild_mod_sev_anaemia'],
                            size=len(anaemia)), index=anaemia)

        for person in anaemia:
            # We store onset date of anaemia according to severity, as weights vary
            pregnancy_helper_functions.store_dalys_in_mni(
                person, self.mother_and_newborn_info, f'{df.at[person, "ps_anaemia_in_pregnancy"]}_anaemia_onset',
                self.sim.date)

    def apply_risk_of_gestational_diabetes(self, gestation_of_interest):
        """
        This function applies risk of gestational diabetes to a slice of the data frame. It is called by
        PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        gest_diab = self.lm_outcome('gest_diab', self.at_gestation(gestation_of_interest, df.ps_gest_diab == 'none'))

        # Gestational diabetes, at onset, is defined as uncontrolled prior to treatment
        df.loc[gest_diab, 'ps_gest_diab'] = 'uncontrolled'
        df.loc[gest_diab, 'ps_prev_gest_diab'] = True
        self.mnh_outcome_counter['gest_diab'] += len(gest_diab)

    def apply_risk_of_hypertensive_disorders(self, gestation_of_interest):
        """
        This function applies risk of mild pre-eclampsia and mild gestational diabetes to a slice of the data frame. It
        is called by PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props

        # We assume all women must develop mild pre-eclampsia/gestational hypertension before progressing to a more
        # severe disease
        pre_eclampsia = self.lm_outcome('pre_eclampsia', self.at_gestation(gestation_of_interest,
                                                                           df.ps_htn_disorders == 'none'))
        df.loc[pre_eclampsia, 'ps_prev_pre_eclamp'] = True
        df.loc[pre_eclampsia, 'ps_htn_disorders'] = 'mild_pre_eclamp'
        self.mnh_outcome_counter['mild_pre_eclamp'] += len(pre_eclampsia)

        # For women who dont develop pre-eclampsia during this month, we apply a risk of gestational hypertension
        gest_hypertension = self.lm_outcome('gest_htn', self.at_gestation(gestation_of_interest,
                                                                          df.ps_htn_disorders == 'none'))
        df.loc[gest_hypertension, 'ps_htn_disorders'] = 'gest_htn'
        self.mnh_outcome_counter['mild_gest_htn'] += len(gest_hypertension)

    def apply_risk_of_progression_of_hypertension(self, gestation_of_interest):
        """
        This function applies a risk of progression of hypertensive disorders to women who are experiencing one of the
        hypertensive disorders. It is called by PregnancySupervisorEvent
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        params = self.current_parameters

        # Here we select the women in the data frame who are at risk of progression (not on/on anti-hypertensives)
        at_risk = (df.is_pregnant & df.is_alive & (df.ps_gestational_age_in_weeks == gestation_of_interest) &
                   df.ps_htn_disorders.str.contains('gest_htn|mild_pre_eclamp|severe_gest_htn|severe_pre_eclamp') &
                   ~df.la_currently_in_labour)
        women_not_on_anti_htns = at_risk & ~df.ac_gest_htn_on_treatment
        women_on_anti_htns = at_risk & df.ac_gest_htn_on_treatment

        # Probability of moving between states is stored in a matrix. Risk of progression from mild gestational
        # hypertension to severe gestational hypertension is modified by treatment effect
        probs_mgh = params['probs_for_mgh_matrix']
        for selected, risk in ((women_not_on_anti_htns, probs_mgh[1]),
                               (women_on_anti_htns, probs_mgh[1] * params['treatment_effect_anti_htns_progression'])):
            apply_progression_of_hypertensive_disorders(
                self, selected, [1.0 - (risk + probs_mgh[2]), risk, probs_mgh[2], 0.0, 0.0], 'ps_htn_disorders',
                'ps_emergency_event', '')

    def apply_risk_of_death_from_hypertension(self, gestation_of_interest):
        """
        This function applies risk of death to women with severe hypertensive disease (severe gestational hypertension/
        severe pre-eclampsia). For women who die this function schedules InstantaneousDeathEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props

        # Risk of death is applied to women with severe hypertensive disease
        for person in self.random_outcome(
            self.at_gestation(gestation_of_interest, ~df.la_currently_in_labour,
                              df.ps_htn_disorders == 'severe_gest_htn'),
                self.current_parameters['prob_monthly_death_severe_htn']):
            self.mnh_outcome_counter['severe_gestational_hypertension_m_death'] += 1
            self.mnh_outcome_counter['direct_mat_death'] += 1
            self.sim.modules['Demography'].do_death(individual_id=person, cause='severe_gestational_hypertension',
                                                    originating_module=self)
            del self.mother_and_newborn_info[person]

    def apply_risk_of_placental_abruption(self, gestation_of_interest):
        """
        This function applies risk of placental abruption to a slice of the dataframe. It is called by
        PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        placenta_abruption = self.lm_outcome('placental_abruption', self.at_gestation(
            gestation_of_interest, ~df.ps_placental_abruption, ~df.la_currently_in_labour))
        df.loc[placenta_abruption, 'ps_placental_abruption'] = True
        self.mnh_outcome_counter['placental_abruption'] += len(placenta_abruption)

    def apply_risk_of_antepartum_haemorrhage(self, gestation_of_interest):
        """
        This function applies risk of antepartum haemorrhage to a slice of the dataframe. It is called by
        PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        mni = self.mother_and_newborn_info

        aph = self.lm_outcome('antepartum_haem', self.at_gestation(
            gestation_of_interest, ~df.la_currently_in_labour, df.ps_antepartum_haemorrhage == 'none'))

        # Weighted random draw is used to determine severity (for DALY weight mapping). We store the severity of the
        # bleed and signify this woman is experiencing an emergency event
        df.loc[aph, 'ps_antepartum_haemorrhage'] = pd.Series(self.rng.choice(
            ['mild_moderate', 'severe'], p=self.current_parameters['prob_mod_sev_aph'], size=len(aph)), index=aph)
        df.loc[aph, 'ps_emergency_event'] = True

        # Store complication onset (to calculate daly weights) and log each new case of APH
        severe = df.loc[aph, 'ps_antepartum_haemorrhage'] == 'severe'
        for women, severity in ((aph[severe.values], 'severe'), (aph[~severe.values], 'mild_mod')):
            for person in women:
                pregnancy_helper_functions.store_dalys_in_mni(person, mni, f'{severity}_aph_onset', self.sim.date)
            self.mnh_outcome_counter[f'{severity}_antepartum_haemorrhage'] += len(women)

    def apply_risk_of_premature_rupture_of_membranes_and_chorioamnionitis(self, gestation_of_interest):
        """
        This function applies risk of premature rupture of membranes to a slice of the dataframe. It is called by
        PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        params = self.current_parameters
        mni = self.mother_and_newborn_info

        # select at risk population and apply risk (we allow women to seek care for PROM)
        prom = self.random_outcome(self.at_gestation(gestation_of_interest, ~df.la_currently_in_labour),
                                   params['prob_prom_per_month'])
        df.loc[prom, 'ps_premature_rupture_of_membranes'] = True
        df.loc[prom, 'ps_emergency_event'] = True
        self.mnh_outcome_counter['PROM'] += len(prom)

        # Determine if those with PROM will develop infection prior to care seeking
        infection = prom[self.rng.random_sample(len(prom)) < params['prob_chorioamnionitis']]
        df.loc[infection, 'ps_chorioamnionitis'] = True

        for person in infection:
            pregnancy_helper_functions.store_dalys_in_mni(person, mni, 'chorio_onset', self.sim.date)
            mni[person]['chorio_in_preg'] = True
            self.mnh_outcome_counter['clinical_chorioamnionitis'] += 1

    def apply_risk_of_preterm_labour(self, gestation_of_interest):
        """
        This function applies risk of preterm labour to a slice of the dataframe. It is called by
        PregnancySupervisorEvent.
        :param gestation_of_interest: gestation in weeks
        """
        df = self.sim.population.props
        params = self.current_parameters

        preterm_labour = self.lm_outcome('early_onset_labour', self.at_gestation(
            gestation_of_interest, df.ac_admitted_for_immediate_delivery == 'none', ~df.la_currently_in_labour))

        # To prevent clustering of labour onset we scatter women to go into labour on a random day before their
        # next month gestation
        for person in preterm_labour:
            current_gestation = df.at[person, 'ps_gestational_age_in_weeks']

            if current_gestation == 22:
                # We only allow labour to onset from 24 weeks (to match with our definition of preterm labour)
                onset_day = self.rng.randint((params['preterm_labour_min_weeks'] - current_gestation) * 7,
                                             (params['preterm_labour_gestation_22_max'] - current_gestation) * 7)
            elif current_gestation in (27, 31, 35):
                onset_day = self.rng.randint(
                    0, (params[f'preterm_labour_gestation_{int(current_gestation)}_max'] - current_gestation) * 7)
            else:
                # If any other gestational ages are pass, the function should end
                return

            # Due date is updated and the labour onset event is scheduled for the new due date
            new_due_date = self.sim.date + DateOffset(days=onset_day)
            self.sim.modules['Labour'].reset_due_date(id_or_index=person, new_due_date=new_due_date)
            logger.debug(key='message', data=f'Mother {person} will go into preterm labour on {new_due_date}')
            self.sim.schedule_event(labour.LabourOnsetEvent(self.sim.modules['Labour'], person), new_due_date)

    def update_variables_post_still_birth_for_data_frame(self, women):
        """
        This function updates variables for a slice of the dataframe who have experience antepartum stillbirth
        :param women: women who are experiencing stillbirth
        """
        df = self.sim.population.props

        # We reset the relevant pregnancy variables
        df.loc[women.index, 'ps_prev_stillbirth'] = True

        # We turn the 'delete_mni' key to true- so after the next daly poll this womans entry is deleted, and reset
        # pregnancy status and update contraceptive status
        for person in women.index:
            self.sim.modules['Contraception'].end_pregnancy(person)
            self.mother_and_newborn_info[person]['delete_mni'] = True
            self.mnh_outcome_counter['antenatal_stillbirth'] += 1

        # Call functions across the modules to ensure properties are rest
        self.reset_pregnancy_variables(women.index, care_of_women=True)

    def update_variables_post_still_birth_for_individual(self, individual_id):
        """
        This function is called to reset all the relevant pregnancy and treatment variables for a woman who undergoes
        stillbirth outside of the PregnancySupervisor polling event.
        :param individual_id: individual_id
        """
        self.sim.population.props.at[individual_id, 'ps_prev_stillbirth'] = True
        self.mother_and_newborn_info[individual_id]['delete_mni'] = True
        self.mnh_outcome_counter['antenatal_stillbirth'] += 1

        # Reset pregnancy and schedule possible update of contraception
        self.sim.modules['Contraception'].end_pregnancy(individual_id)
        self.reset_pregnancy_variables(individual_id, care_of_women=True)

    def apply_risk_of_still_birth(self, gestation_of_interest):
        """
        This function applies risk of still birth to a slice of the data frame. It is called by PregnancySupervisorEvent
        :param gestation_of_interest: INT used to select women from the data frame at certain gestation
        """
        df = self.sim.population.props
        still_birth = self.apply_linear_model(self.ps_linear_models['antenatal_stillbirth'], self.at_gestation(
            gestation_of_interest, df.ac_admitted_for_immediate_delivery == 'none', ~df.la_currently_in_labour,
            ~df.ps_emergency_event))
        self.update_variables_post_still_birth_for_data_frame(still_birth.loc[still_birth])

    def induction_care_seeking_and_still_birth_risk(self, gestation_of_interest):
        """
        This function is called for post term women and applies a probability that they will seek care for induction
        and if not will experience risk of antenatal stillbirth
        :param gestation_of_interest: INT used to select women from the data frame at certain gestation
        """
        df = self.sim.population.props

        # We select the appropriate women and apply a probability they will seek care for induction
        post_term_women = df.index[self.at_gestation(
            gestation_of_interest, df.ac_admitted_for_immediate_delivery == 'none', ~df.la_currently_in_labour,
            ~df.ps_emergency_event)]
        care_seekers = self.rng.random_sample(len(post_term_women)) < self.current_parameters['prob_seek_care_induction']

        # If they do, we scheduled them to preset to a health facility immediately (this HSI schedules the correct
        # labour modules)
        for person in post_term_women[care_seekers]:
            self.schedule_hsi_now(HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour(
                self.sim.modules['CareOfWomenDuringPregnancy'], person_id=person))

        # For those who dont seek care we a apply a weekly risk of stillbirth (this function is called weekly for women
        # who are post term)
        still_birth_lm = self.ps_linear_models['antenatal_stillbirth']
        still_birth_risk = still_birth_lm.predict(df[still_birth_lm.columns_used(df)].loc[post_term_women[~care_seekers]])
        weekly_risk = still_birth_risk / ((DAYS_IN_YEAR / 12) / 7)
        still_birth = self.rng.random_sample(len(weekly_risk)) < weekly_risk

        self.update_variables_post_still_birth_for_data_frame(still_birth.loc[still_birth])

    def care_seeking_pregnancy_loss_complications(self, individual_id, cause):
        """
        This function manages care seeking for women experiencing ectopic pregnancy or complications following
        spontaneous/induced abortion.
        :param individual_id: individual_id
        :param cause: 'abortion', 'ectopic_pre_rupture', 'ectopic_ruptured'
        :return: Returns True/False value to signify care seeking
        """
        params = self.current_parameters

        # Care seeking probability varies according to complication
        if self.rng.random_sample() < params['prob_care_seeking_ectopic_pre_rupture' if cause == 'ectopic_pre_rupture'
                                             else 'prob_seek_care_pregnancy_loss']:
            # We assume women will seek care via HSI_GenericEmergencyFirstApptAtFacilityLevel1 and will be admitted for
            # care in CareOfWomenDuringPregnancy module
            self.schedule_hsi_now(HSI_GenericEmergencyFirstAppt(self, person_id=individual_id))
            return True

        self.mother_and_newborn_info[individual_id]['didnt_seek_care'] = True
        return False

    def apply_risk_of_death_from_monthly_complications(self, individual_id):
        """
        This function calculates the risk of death for women who have developed complications but have not received
        treatment.  It is called by the PregnancySupervisor Event and HSI_CareOfWomenDuringPregnancy_Maternal
        EmergencyAssessment if care cant be delivered .
        :param individual_id: individual_id
        """
        df = self.sim.population.props
        mni = self.mother_and_newborn_info
        mother = get_person_properties(df, individual_id, ['ps_chorioamnionitis', 'ps_htn_disorders'])

        # Function checks df for any potential cause of death, uses CFR parameters to determine risk of death
        # (either from one or multiple causes) and if death occurs returns the cause
        potential_cause_of_death = pregnancy_helper_functions.check_for_risk_of_death_from_cause_maternal(
                self, individual_id=individual_id, timing='antenatal')

        # If a cause is returned death is scheduled
        if potential_cause_of_death:
            pregnancy_helper_functions.log_mni_for_maternal_death(self, individual_id)
            self.sim.modules['Demography'].do_death(individual_id=individual_id, cause=potential_cause_of_death,
                                                    originating_module=self)
            self.mnh_outcome_counter['direct_mat_death'] += 1
            del mni[individual_id]

        # If not we reset variables and the woman survives
        else:
            mni[individual_id]['didnt_seek_care'] = False

            if (mother.ps_htn_disorders == 'severe_pre_eclamp') and mni[individual_id]['new_onset_spe']:
                mni[individual_id]['new_onset_spe'] = False

            if mother.ps_htn_disorders == 'eclampsia':
                df.at[individual_id, 'ps_htn_disorders'] = 'severe_pre_eclamp'

            if mother.ps_chorioamnionitis:
                df.at[individual_id, 'ps_chorioamnionitis'] = False

    def schedule_first_anc_contact_for_new_pregnancy(self, gestation_of_interest):
        """
        This function is called by the PregnancySupervisorEvent for all pregnant women at 8 weeks gestational age to
         determine if/when they will attend their first ANC visit.
        :param gestation_of_interest: INT used to select women from the data frame at certain gestation
        """
        df = self.sim.population.props
        params = self.current_parameters

        # In analysis is occuring where ANC4+ should occur for all women this is set here
        if params['ps_analysis_in_progress'] and params['sens_analysis_max']:
            for person in df.index[self.at_gestation(gestation_of_interest)]:
                df.at[person, 'ps_anc4'] = True
                self.schedule_anc_one(individual_id=person, anc_month=2)
            return

        # First we identify all the women predicted to attend ANC, with the first visit occurring before 4 months
        early_initiation_anc4 = self.apply_linear_model(self.ps_linear_models['early_initiation_anc4'],
                                                        self.at_gestation(gestation_of_interest))
        early_anc4 = early_initiation_anc4.index[early_initiation_anc4]

        # Of the women who will not attend ANC4 early, we determine who will attend ANC4 later in pregnancy
        not_early_anc4 = early_initiation_anc4.index[~early_initiation_anc4]
        late_initiation_anc4 = self.rng.random_sample(len(not_early_anc4)) < params['prob_late_initiation_anc4']

        # Update this variable used in the ANC HSIs for scheduling the next visits
        df.loc[early_anc4, 'ps_anc4'] = True
        df.loc[not_early_anc4[late_initiation_anc4], 'ps_anc4'] = True

        # Select any women who are not predicted to attend ANC4 and see if any of them will still attend their first
        # visit early in pregnancy
        anc_below_4 = df.index[self.at_gestation(gestation_of_interest, ~df.ps_anc4)]
        early_initiation_anc_below_4 = (self.rng.random_sample(len(anc_below_4)) <
                                        params['prob_early_initiation_anc_below4'])

        # Schedule the HSIs according to the predicted month of gestation at which each woman will attend her first
        # visit
        for person in [*early_anc4, *anc_below_4[early_initiation_anc_below_4]]:
            self.schedule_anc_one(individual_id=person,
                                  anc_month=self.rng.choice([2, 3, 4], p=params['prob_anc1_months_2_to_4']))

        for person in [*not_early_anc4[late_initiation_anc4], *anc_below_4[~early_initiation_anc_below_4]]:
            random_draw_gest_at_anc = self.rng.choice([5, 6, 7, 8, 9, 10], p=params['prob_anc1_months_5_to_9'])

            # We use month ten to capture women who will never attend ANC during their pregnancy
            if random_draw_gest_at_anc != 10:
                self.schedule_anc_one(individual_id=person, anc_month=random_draw_gest_at_anc)

    def do_at_generic_first_appt_emergency(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        schedule_hsi_event: HSIEventScheduler,
        **kwargs,
    ) -> None:
        scheduling_options = {
            "priority": 0,
            "topen": self.sim.date,
            "tclose": self.sim.date + pd.DateOffset(days=self.current_parameters['hsi_event_window_days']),
        }
        cowdp = self.sim.modules["CareOfWomenDuringPregnancy"]

        # -----  ECTOPIC PREGNANCY  -----
        if individual_properties["ps_ectopic_pregnancy"] != 'none':
            schedule_hsi_event(HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy(
                module=cowdp, person_id=person_id), **scheduling_options)

        # -----  COMPLICATIONS OF ABORTION  -----
        if self.abortion_complications.has_any([person_id], "sepsis", "injury", "haemorrhage", "other", first=True):
            schedule_hsi_event(HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement(
                module=cowdp, person_id=person_id), **scheduling_options)


class PregnancySupervisorEvent(RegularEvent, PopulationScopeEventMixin):
    """ This is the PregnancySupervisorEvent, it is a weekly event which has four primary functions.
    1.) It updates the gestational age (in weeks) of all women who are pregnant
    2.) It applies monthly risk of key complications associated with pregnancy
    3.) It determines if women who experience life seeking complications associated with pregnancy will seek care
    4.) It applies risk of death and stillbirth to women who do not seek care following complications"""
    def __init__(self, module, ):
        super().__init__(module, frequency=DateOffset(weeks=module.parameters['main_polling_frequency_weeks']))

    def apply(self, population):
        df = population.props
        module = self.module
        params = module.current_parameters
        mni = module.mother_and_newborn_info

        # =================================== UPDATING LENGTH OF PREGNANCY ============================================
        # Length of pregnancy is commonly measured as gestational age which commences on the first day of a womans last
        # menstrual period (therefore including around 2 weeks in which a woman isnt pregnant)

        # We calculate a womans gestational age by first calculating the foetal age (measured from conception) and then
        # adding 2 weeks. The literature describing the epidemiology of maternal conditions almost exclusively uses
        # gestational age
        alive_and_preg = df.is_alive & df.is_pregnant
        foetal_age_in_days = self.sim.date - df.loc[alive_and_preg, 'date_of_last_pregnancy']
        df.loc[alive_and_preg, "ps_gestational_age_in_weeks"] = np.ceil(foetal_age_in_days / np.timedelta64(1, 'W')) + 2

        if not (df.loc[alive_and_preg, 'ps_gestational_age_in_weeks'] > 1).all().all():
            logger.info(key='error', data='Gestational age was incorrectly calculated for some women')

        # Here we begin to populate the mni dictionary for each newly pregnant woman. Within this module this dictionary
        # contains information about the onset of complications in order to calculate monthly DALYs
        for person in df.index[alive_and_preg & (df['ps_gestational_age_in_weeks'] == 3)]:
            pregnancy_helper_functions.update_mni_dictionary(module, individual_id=person)

        # =========================== APPLYING RISK OF ADVERSE PREGNANCY OUTCOMES =====================================
        # The aim of this event is to apply risk of certain outcomes of pregnancy at relevant points in a womans
        # gestation. Risk of complications that occur only once during pregnancy (below) are applied within the event,
        # otherwise code applying risk is stored in functions (above)

        # At the beginning of pregnancy (3 weeks GA (and therefore the first week a woman is pregnant) we determine if
        # a woman will develop ectopic pregnancy, multiple pregnancy, placenta praevia and if/when she will seek care
        # for her first antenatal visit
        init_preg_risk_app = params['gestation_week_for_first_risk_application']

        #  ------------------------------APPLYING RISK OF ECTOPIC PREGNANCY -------------------------------------------
        ectopic = module.random_outcome(
            df.is_alive & df.is_pregnant & (df.ps_gestational_age_in_weeks == init_preg_risk_app),
            params['prob_ectopic_pregnancy'])
        df.loc[ectopic, 'ps_ectopic_pregnancy'] = 'not_ruptured'

        # For women whose pregnancy is ectopic we scheduled them to the EctopicPregnancyEvent in between 3-5 weeks
        # (this simulates time period prior to which symptoms onset- and may trigger care seeking)
        for person in ectopic:
            module.mnh_outcome_counter['ectopic_unruptured'] += 1
            days_until_event = module.rng.randint(params['ectopic_event_min_weeks'] * 7,
                                                  params['ectopic_event_max_weeks'] * 7)
            self.sim.schedule_event(EctopicPregnancyEvent(module, person),
                                    self.sim.date + pd.Timedelta(days=days_until_event))

        #  ---------------------------- APPLYING RISK OF MULTIPLE PREGNANCY -------------------------------------------
        # For the women who aren't having an ectopic, we determine if they may be carrying multiple pregnancies
        multiples = module.random_outcome(module.at_gestation(init_preg_risk_app), params['prob_multiples'])
        df.loc[multiples, 'ps_multiple_pregnancy'] = True
        module.mnh_outcome_counter['multiple_pregnancy'] += len(multiples)

        #  -----------------------------APPLYING RISK OF PLACENTA PRAEVIA  -------------------------------------------
        # Next,we apply a one off risk of placenta praevia (placenta will grow to cover the cervix either partially or
        # completely) which will increase likelihood of bleeding later in pregnancy
        placenta_praevia = module.lm_outcome('placenta_praevia', module.at_gestation(init_preg_risk_app))
        df.loc[placenta_praevia, 'ps_placenta_praevia'] = True
        module.mnh_outcome_counter['placenta_praevia'] += len(placenta_praevia)

        #  ------------------------- APPLYING RISK OF SYPHILIS INFECTION DURING PREGNANCY  ---------------------------
        # Finally apply risk that syphilis will develop during pregnancy, scheduling point of onset randomly during
        # possible length of pregnancy
        for person in module.random_outcome(module.at_gestation(init_preg_risk_app),
                                            params['prob_syphilis_during_pregnancy']):
            onset_date = self.sim.date + pd.Timedelta(days=module.rng.randint(0, params['pregnancy_max_days']))
            mni[person]['pred_syph_infect'] = onset_date
            self.sim.schedule_event(SyphilisInPregnancyEvent(module, person), onset_date)

        # ------------------------ APPLY RISK OF ADDITIONAL PREGNANCY COMPLICATIONS -----------------------------------
        # The following functions apply risk of key complications/outcomes of pregnancy at specific time points of a
        # mothers gestation in weeks. These 'gestation_of_interest' parameters roughly represent the last week in each
        # month of pregnancy. These time  points at which risk is applied, vary between complications according to their
        # epidemiology

        # The application of these risk is intentionally ordered as described below...

        # Women in the first five months of pregnancy are at risk of spontaneous abortion (miscarriage)
        for gestation_of_interest in [4, 8, 13, 17, 22]:
            module.apply_risk_of_spontaneous_abortion(gestation_of_interest=gestation_of_interest)

        # From the second month of pregnancy until month 5 women who do not experience spontaneous abortion may undergo
        # induced abortion
        for gestation_of_interest in [8, 13, 17, 22]:
            module.apply_risk_of_induced_abortion(gestation_of_interest=gestation_of_interest)

        # Next, at 8 weeks gestation, we determine if/when women will seek antenatal care
        if not params['ps_analysis_in_progress'] or not params['sens_analysis_min']:
            module.schedule_first_anc_contact_for_new_pregnancy(gestation_of_interest=8)

        # Every month a risk of maternal anaemia is applied
        for gestation_of_interest in [4, 8, 13, 17, 22, 27, 31, 35, 40]:
            module.apply_risk_of_anaemia(gestation_of_interest=gestation_of_interest)

        # For women whose pregnancy will continue will apply a risk of developing a number of acute and chronic
        # (length of pregnancy) complications
        for gestation_of_interest in [22, 27, 31, 35, 40]:
            module.apply_risk_of_hypertensive_disorders(gestation_of_interest=gestation_of_interest)
            module.apply_risk_of_gestational_diabetes(gestation_of_interest=gestation_of_interest)
            module.apply_risk_of_placental_abruption(gestation_of_interest=gestation_of_interest)
            module.apply_risk_of_antepartum_haemorrhage(gestation_of_interest=gestation_of_interest)
            module.apply_risk_of_premature_rupture_of_membranes_and_chorioamnionitis(
                gestation_of_interest=gestation_of_interest)

        for gestation_of_interest in [27, 31, 35, 40]:
            # Women with hypertension are at risk of there condition progression, this risk is applied months 6-9
            module.apply_risk_of_progression_of_hypertension(gestation_of_interest=gestation_of_interest)
            # And of death...
            module.apply_risk_of_death_from_hypertension(gestation_of_interest=gestation_of_interest)

        # From month 5-8 we apply risk of a woman going into early labour
        for gestation_of_interest in [22, 27, 31, 35]:
            module.apply_risk_of_preterm_labour(gestation_of_interest=gestation_of_interest)

        # ------------------------------- CARE SEEKING FOR PREGNANCY EMERGENCIES --------------------------------------
        # Every week when the event runs we determine if any women who have experience an emergency event in pregnancy
        # will seek care

        def apply_death_risk(person_id):
            # We reset this variable to prevent additional unnecessary care seeking next month
            df.at[person_id, 'ps_emergency_event'] = False
            mni[person_id]['didnt_seek_care'] = True

            # As women may have experience more than one complication during the moth we determine here which of the
            # complication will be the primary cause of death
            module.apply_risk_of_death_from_monthly_complications(person_id)

        # Any women for whom ps_emergency_event == True may chose to seek care for one or more severe complications
        # (antepartum haemorrhage, severe pre-eclampsia, eclampsia or premature rupture of membranes) - this is distinct
        # from care seeking following abortion/ectopic
        potential_care_seekers = df.index[
            df.is_alive & df.is_pregnant & (df.ps_ectopic_pregnancy == 'none') & df.ps_emergency_event &
            ~df.la_currently_in_labour & (df.la_due_date_current_pregnancy != self.sim.date)]
        care_seeking = (module.rng.random_sample(len(potential_care_seekers)) <
                        params['prob_seek_care_pregnancy_complication'])

        # We assume women who seek care will present to a form of Maternal Assessment Unit- not through normal A&E
        for person in potential_care_seekers[care_seeking]:
            if not df.at[person, 'hs_is_inpatient']:
                module.schedule_hsi_now(HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(
                    self.sim.modules['CareOfWomenDuringPregnancy'], person_id=person))
            else:
                # Women who cant seek care as they are admitted for another reason have a risk of death applied
                apply_death_risk(person)

        # -------- APPLYING RISK OF DEATH/STILL BIRTH FOR NON-CARE SEEKERS FOLLOWING PREGNANCY EMERGENCIES --------
        # We select the women who have chosen not to seek care following pregnancy emergency- and we now apply risk of
        # death
        for person in potential_care_seekers[~care_seeking]:
            apply_death_risk(person)

        # ============================ RISK OF STILLBIRTH ========================================================
        # Next we apply a background risk of antenatal stillbirth...
        for gestation_of_interest in [27, 31, 35, 40]:
            module.apply_risk_of_still_birth(gestation_of_interest=gestation_of_interest)

        # ============================ POST TERM RISK OF STILLBIRTH ==================================================
        # Finally we determine if women who are post term will seek care for induction/experience stillbirth
        for gestation_of_interest in [41, 42, 43, 44, 45]:
            module.induction_care_seeking_and_still_birth_risk(gestation_of_interest=gestation_of_interest)

        # Finally reset the emergency event property for care seeking women (used to ensure risk of stillbirth is
        # applied to women who arent seeking care that month)
        df.loc[potential_care_seekers, 'ps_emergency_event'] = False


class EctopicPregnancyEvent(Event, IndividualScopeEventMixin):
    """This is EctopicPregnancyEvent. It is scheduled by the set_pregnancy_complications function within
     PregnancySupervisorEvent for women who have experienced ectopic pregnancy. This event makes changes to the data
     frame for women with ectopic pregnancies, applies a probability of care seeking and schedules the
     EctopicRuptureEvent."""

    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props
        params = self.module.current_parameters

        if (
            not df.at[individual_id, 'is_alive'] or
            not df.at[individual_id, 'is_pregnant'] or
            (df.at[individual_id, 'ps_ectopic_pregnancy'] != 'not_ruptured') or
            (df.at[individual_id, 'ps_gestational_age_in_weeks'] >= params['gestation_week_ectopic_limit'])
        ):
            return

        # Reset pregnancy variables and store onset for daly calculation
        self.sim.modules['Contraception'].end_pregnancy(individual_id)
        pregnancy_helper_functions.store_dalys_in_mni(individual_id, self.module.mother_and_newborn_info,
                                                      'ectopic_onset', self.sim.date)
        self.module.reset_pregnancy_variables(individual_id, care_of_women=False)

        # Determine if women will seek care at this stage. For women who dont seek care (and get treatment) we schedule
        # EctopicPregnancyRuptureEvent (simulating fallopian tube rupture) in an additional 2-4 weeks from this event (if
        # care seeking is unsuccessful then this event is scheduled by the HSI (did_not_run)
        if not self.module.care_seeking_pregnancy_loss_complications(individual_id, cause='ectopic_pre_rupture'):
            days_until_rupture = self.module.rng.randint(params['ectopic_rupture_min_weeks'] * 7,
                                                         params['ectopic_rupture_max_weeks'] * 7)
            self.sim.schedule_event(EctopicPregnancyRuptureEvent(self.module, individual_id),
                                    self.sim.date + pd.Timedelta(days=days_until_rupture))


class EctopicPregnancyRuptureEvent(Event, IndividualScopeEventMixin):
    """This is EctopicPregnancyRuptureEvent. It is scheduled by the EctopicPregnancyEvent for women who have
    experienced an ectopic pregnancy which has ruptured due to lack of treatment. This event manages care seeking post
    rupture and schedules EarlyPregnancyLossDeathEvent"""

    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props

        if not df.at[individual_id, 'is_alive'] or (df.at[individual_id, 'ps_ectopic_pregnancy'] != 'not_ruptured'):
            return

        self.module.mnh_outcome_counter['ectopic_ruptured'] += 1

        # Set the variable
        df.at[individual_id, 'ps_ectopic_pregnancy'] = 'ruptured'
        pregnancy_helper_functions.store_dalys_in_mni(individual_id, self.module.mother_and_newborn_info,
                                                      'ectopic_rupture_onset', self.sim.date)

        # We see if this woman will now seek care following rupture
        self.module.care_seeking_pregnancy_loss_complications(individual_id, cause='ectopic_ruptured')

        # We delayed the death event by three days to allow any treatment effects to mitigate risk of death
        self.sim.schedule_event(
            EarlyPregnancyLossDeathEvent(self.module, individual_id, cause='ectopic_pregnancy'),
            self.sim.date + DateOffset(days=self.module.current_parameters['death_delay_days_after_ectopic_rupture']))


class EarlyPregnancyLossDeathEvent(Event, IndividualScopeEventMixin):
    """This is EarlyPregnancyLossDeathEvent. It is scheduled by the EctopicPregnancyRuptureEvent & abortion for
    women who are at risk of death following a loss of their pregnancy"""

    def __init__(self, module, individual_id, cause):
        super().__init__(module, person_id=individual_id)

        self.cause = cause

    def apply(self, individual_id):
        df = self.sim.population.props
        mni = self.module.mother_and_newborn_info

        if not df.at[individual_id, 'is_alive']:
            return

        # Individual risk of death is calculated through the linear model
        risk_of_death = self.module.ps_linear_models[f'{self.cause}_death'].predict(
            df.loc[[individual_id]])[individual_id]

        # If the death occurs we record it here
        if self.module.rng.random_sample() < risk_of_death:
            if individual_id in mni:
                pregnancy_helper_functions.log_mni_for_maternal_death(self.module, individual_id)
                mni[individual_id]['delete_mni'] = True

            self.module.mnh_outcome_counter[f'{self.cause}_m_death'] += 1
            self.module.mnh_outcome_counter['direct_mat_death'] += 1
            self.sim.modules['Demography'].do_death(individual_id=individual_id, cause=f'{self.cause}',
                                                    originating_module=self.module)
            return

        # Otherwise we reset any variables
        if self.cause == 'ectopic_pregnancy':
            df.at[individual_id, 'ps_ectopic_pregnancy'] = 'none'
        else:
            self.module.abortion_complications.unset(individual_id, 'sepsis', 'haemorrhage', 'injury', 'other')
            df.at[individual_id, 'ac_received_post_abortion_care'] = False

        if individual_id in mni:
            mni[individual_id]['delete_mni'] = True


class GestationalDiabetesGlycaemicControlEvent(Event, IndividualScopeEventMixin):
    """
    This is GestationalDiabetesGlycaemicControlEvent. It is scheduled by CareOfWomenDuringPregnancy module after a
    woman is started on treatment for gestational diabetes. This event determines if the treatment a woman has been
    started on for GDM will effectively control her blood sugars
    """

    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props
        params = self.module.current_parameters
        mother = get_person_properties(
            df, individual_id, ['ac_gest_diab_on_treatment', 'is_alive', 'is_pregnant', 'ps_gest_diab',
                'ps_gestational_age_in_weeks'])

        if (not mother.is_alive or
            not mother.is_pregnant or
            (mother.ps_gestational_age_in_weeks < params['gestation_week_min_for_glycemic_diabetes']) or
           ((mother.ps_gest_diab == 'none') and (mother.ac_gest_diab_on_treatment == 'none'))):
            return

        # We apply a probability that the treatment this woman is receiving for her GDM (diet and exercise/
        # oral anti-diabetics) will not control this womans hyperglycaemia
        if self.module.rng.random_sample() > params[f'prob_glycaemic_control_{mother.ac_gest_diab_on_treatment }']:
            # If so we reset her diabetes status as uncontrolled, her treatment is ineffective at reducing
            # risk of still birth, and when she returns for follow up she should be started on the next
            # treatment available
            df.at[individual_id, 'ps_gest_diab'] = 'uncontrolled'


class SyphilisInPregnancyEvent(Event, IndividualScopeEventMixin):
    """
    This is SyphilisInPregnancyEvent. It is scheduled by PregnancySupervisorEvent module after a
    woman becomes pregnant and is predicted to experience syphilis during their pregnancy. This event onsets Syphilis
    in those women """

    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props
        mni = self.module.mother_and_newborn_info

        if (not df.at[individual_id, 'is_alive'] or
            not df.at[individual_id, 'is_pregnant'] or
            (individual_id not in mni) or
           (not (mni[individual_id]['pred_syph_infect'] == self.sim.date))):
            return

        df.at[individual_id, 'ps_syphilis'] = True
        self.module.mnh_outcome_counter['syphilis'] += 1


class ParameterUpdateEvent(Event, PopulationScopeEventMixin):
    """This is ParameterUpdateEvent. It is scheduled to occur once on 2015 to update parameters being used by the
    maternal and newborn health model"""
    def __init__(self, module):
        super().__init__(module)

    def apply(self, population):

        logger.debug(key='message', data='Now updating parameters in the maternal and perinatal health modules...')

        for module in [self.module,
                       self.sim.modules['CareOfWomenDuringPregnancy'],
                       self.sim.modules['Labour'],
                       self.sim.modules['NewbornOutcomes'],
                       self.sim.modules['PostnatalSupervisor']]:
            pregnancy_helper_functions.update_current_parameter_dictionary(module, list_position=1)

        # Scale the linear models again according to the distribution of the population
        labour_module = self.sim.modules['Labour']
        for module, models, models_to_be_scaled in [
                (self.module, self.module.ps_linear_models, MODELS_TO_SCALE),
                (labour_module, labour_module.la_linear_models, LABOUR_MODELS_TO_SCALE)]:
            for model, parameter_key in models_to_be_scaled:
                pregnancy_helper_functions.scale_linear_model_at_initialisation(
                    module, model=models[model], parameter_key=parameter_key)


class PregnancyAnalysisEvent(Event, PopulationScopeEventMixin):
    """
    This is PregnancyAnalysisEvent. This event is scheduled in initialise_simulation. When this event runs, and if
    either of the module parameters the signify analysis is being conducted are set to True, then key parameters
    are overridden to alter the coverage and/or quality of routine antenatal care delivery.
    """
    def __init__(self, module):
        super().__init__(module)

    def apply(self, population):
        params = self.module.current_parameters
        df = self.sim.population.props

        # Check if either of the analysis parameters are set to True (otherwise no parameters are updated)
        if not any(params[k] for k in ['alternative_anc_coverage', 'alternative_anc_quality',
                                       'alternative_ip_anc_quality', 'sens_analysis_max', 'sens_analysis_min',
                                       'interventions_analysis']):
            return

        # Update this parameter which is a signal used in the pregnancy_helper_function_file to ensure that
        # alternative functionality for determining availability of interventions only occurs when analysis is
        # occurring
        params['ps_analysis_in_progress'] = True

        if params['alternative_anc_coverage']:
            # Reset the intercept parameter of the equation determining care seeking for ANC4+ and scale the model
            target = params['anc_availability_odds']
            params['odds_early_init_anc4'] = 1
            reproductive_age_women = (df.is_alive & (df.sex == 'F') & (df.age_years > params['min_age_reproductive']) &
                                      (df.age_years < params['max_age_reproductive']))
            mean = self.module.ps_linear_models['early_initiation_anc4'].predict(
                df.loc[reproductive_age_women], year=self.sim.date.year).mean()
            mean = mean / (1.0 - mean)

            # Update parameters that also control when women will initiate visits
            params['odds_early_init_anc4'] = \
                1.0 * (target / mean) if (target != 0 and mean != 0 and not np.isnan(mean)) else 1.0
            params['prob_anc1_months_2_to_4'] = [1.0, 0, 0]
            params['prob_late_initiation_anc4'] = 0

        # Override the availability of IPTp consumables with the set level of coverage
        if (params['alternative_anc_quality'] or params['sens_analysis_max']) and 'Malaria' in self.sim.modules:
            iptp = self.sim.modules['Malaria'].item_codes_for_consumables_required['malaria_iptp']
            self.sim.modules['HealthSystem'].override_availability_of_consumables(
                {iptp: params['anc_availability_probability']})

        if params['sens_analysis_max']:
            cowdp_params = self.sim.modules['CareOfWomenDuringPregnancy'].current_parameters
            for parameter in ['prob_seek_anc5', 'prob_seek_anc6', 'prob_seek_anc7', 'prob_seek_anc8']:
                cowdp_params[parameter] = 1.0
            params['prob_seek_care_pregnancy_complication'] = 1.0
            cowdp_params['prob_adherent_ifa'] = 1.0

        if params['sens_analysis_min']:
            params['prob_seek_care_pregnancy_complication'] = 0.0


class PregnancyLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """This is PregnancyLoggingEvent. It runs yearly to produce summary statistics around pregnancy."""

    def __init__(self, module):
        self.repeat = 1
        super().__init__(module, frequency=DateOffset(years=self.repeat))

    def apply(self, population):
        df = self.sim.population.props
        c = self.module.mnh_outcome_counter

        # DENOMINATORS
        # Define denominators used to calculate rates, cancel the event if any are 0 to prevent division by 0 errors
        live_births = len(df[(df['date_of_birth'].dt.year == self.sim.date.year - 1) & (df['mother_id'] >= 0)])
        pregnancies = len(df[df['date_of_last_pregnancy'].dt.year == self.sim.date.year - 1])
        comp_pregnancies = (c['ectopic_unruptured'] + c['spontaneous_abortion'] + c['induced_abortion'] +
                            c['antenatal_stillbirth'] + c['intrapartum_stillbirth'] + live_births)
        deliveries = live_births - c['twin_birth']
        total_births = live_births + c['antenatal_stillbirth'] + c['intrapartum_stillbirth']
        total_preterm_birth = c['early_preterm_labour'] + c['late_preterm_labour']

        if 0 in [live_births, pregnancies, comp_pregnancies, deliveries, total_births, total_preterm_birth]:
            return

        # MATERNAL COMPLICATION INCIDENCE
        # Log the yearly dictionary (allows for analyses with outcomes not used in this event)
        logger.info(key='yearly_mnh_counter_dict', data=c)

        # Calculate and store rates of key maternal and neonatal complications
        def rate (count, denom, multiplier):
            return (count/denom) * multiplier

        def total(*outcomes):
            return sum(c[outcome] for outcome in outcomes)

        # The counts of the complications (named as the keys of the logged rates) that are not in the counter
        n = {**c, 'an_anaemia': total('an_anaemia_mild', 'an_anaemia_moderate', 'an_anaemia_severe'),
             'pn_anaemia': total('pn_anaemia_mild', 'pn_anaemia_moderate', 'pn_anaemia_severe'),
             'preterm_birth': total_preterm_birth,
             'antepartum_haem': total('mild_mod_antepartum_haemorrhage', 'severe_antepartum_haemorrhage'),
             'sepsis': total('clinical_chorioamnionitis', 'sepsis_intrapartum', 'sepsis_postnatal'),
             'postpartum_haem': total('primary_postpartum_haemorrhage', 'secondary_postpartum_haemorrhage'),
             'fistula': total('vesicovaginal_fistula', 'rectovaginal_fistula'),
             'nb_sepsis': total('early_onset_sepsis', 'late_onset_sepsis'),
             'nb_enceph': total('mild_enceph', 'moderate_enceph', 'severe_enceph'),
             'nb_cba': total('congenital_heart_anomaly', 'limb_or_musculoskeletal_anomaly', 'urogenital_anomaly',
                             'digestive_anomaly', 'other_anomaly'),
             'nb_rds': c['respiratory_distress_syndrome'], 'nb_lbw': c['low_birth_weight'],
             'nb_macrosomia': c['macrosomia'], 'nb_sga': c['small_for_gestational_age']}
        n['nb_resp_diff'] = total('respiratory_distress_syndrome', 'not_breathing_at_birth') + n['nb_enceph']

        # Log the rates of the maternal complications and of the newborn complications
        for key, rates in (
            ('mat_comp_incidence', (
                ('an_anaemia', live_births, 100), ('ectopic_unruptured', pregnancies, 1000),
                ('induced_abortion', comp_pregnancies, 1000), ('spontaneous_abortion', comp_pregnancies, 1000),
                ('placenta_praevia', pregnancies, 1000), ('gest_diab', comp_pregnancies, 1000),
                ('PROM', comp_pregnancies, 1000), ('preterm_birth', live_births, 100),
                *((k, live_births, 1000) for k in (
                    'antepartum_haem', 'obstructed_labour', 'uterine_rupture', 'sepsis', 'mild_pre_eclamp',
                    'mild_gest_htn', 'severe_pre_eclamp', 'severe_gest_htn', 'eclampsia', 'postpartum_haem',
                    'fistula')),
                ('pn_anaemia', c['six_week_survivors'], 100))),
            ('nb_comp_incidence', (
                ('twin_birth', deliveries, 100), ('nb_sepsis', live_births, 1000), ('nb_enceph', live_births, 1000),
                ('nb_resp_diff', live_births, 100), ('nb_cba', live_births, 1000),
                ('nb_rds', total_preterm_birth, 1000),
                *((k, live_births, 100) for k in ('nb_lbw', 'nb_macrosomia', 'nb_sga')))),
        ):
            logger.info(key=key, data={k: rate(n[k], denom, multiplier) for k, denom, multiplier in rates})

        # DIRECT MATERNAL DEATHS, NEWBORN DEATHS AND STILLBIRTH
        # Calculate and store rates of maternal and newborn death and stillbirth
        neonatal_deaths = len(df[(df['date_of_death'].dt.year == self.sim.date.year - 1) & (df['age_days'] <= 28)])
        stillbirths = c['antenatal_stillbirth'] + c['intrapartum_stillbirth']

        general_death_data = {'antenatal_sbr': rate(c['antenatal_stillbirth'], total_births, 1000),
                              'intrapartum_sbr': rate(c['intrapartum_stillbirth'], total_births, 1000),
                              'total_stillbirths': stillbirths,
                              'sbr': rate(stillbirths, total_births, 1000),
                              'neonatal_deaths': neonatal_deaths,
                              'nmr' : rate(neonatal_deaths, live_births, 1000),
                              'direct_maternal_deaths': c['direct_mat_death'],
                              'direct_mmr': rate(c['direct_mat_death'], live_births, 100_000)}

        cause_specific_mmrs = {k: rate(c[k], total_births, 100_000) for k in c if 'm_death' in k}
        cause_specific_nmrs = {k: rate(c[k], total_births, 1000) for k in c if 'n_death' in k}
        general_death_data.update({**cause_specific_mmrs, **cause_specific_nmrs})

        logger.info(key='deaths_and_stillbirths', data=general_death_data)

        # Finally log coverage of key health services
        anc1 = sum(c[f'anc{i}'] for i in range(1, 9)) + c['anc8+']
        anc4 = sum(c[f'anc{i}'] for i in range(4, 9)) + c['anc8+']
        anc8 = c['anc8'] + c['anc8+']

        # n.b. n_pnc1+ is currently calculated from maternal PNC visits
        m_pnc1 = sum(c[f'm_pnc{i}'] for i in range(1, 3)) + c['m_pnc3+']

        # HEALTH SERVICE COVERAGE
        logger.info(key='service_coverage', data={k: rate(count, total_births, 100) for k, count in {
            'anc1+': anc1, 'anc4+': anc4, 'anc8+': anc8, 'fd_rate': anc1, 'hb_rate': c['home_birth_delivery'],
            'hc_rate': c['health_centre_delivery'], 'hp_rate': c['hospital_delivery'], 'm_pnc1+': m_pnc1,
            'n_pnc1+': m_pnc1}.items()})

        # Reset the dictionary so all values = 0
        self.module.mnh_outcome_counter = {
            k: 0 for k in pregnancy_helper_functions.generate_mnh_outcome_counter()['outcomes']}
