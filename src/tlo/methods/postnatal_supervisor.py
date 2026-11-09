from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tlo import DateOffset, Module, Parameter, Property, Types, logging, util
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel
from tlo.methods import Metadata, postnatal_supervisor_lm, pregnancy_helper_functions
from tlo.methods.causes import Cause
from tlo.methods.hsi_event import HSI_Event
from tlo.util import read_csv_files, get_person_properties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Hypertensive disorders which may resolve or progress during the postnatal period
HTN_DISORDERS = 'gest_htn|severe_gest_htn|mild_pre_eclamp|severe_pre_eclamp|eclampsia'

# Default values of the properties of this module (set at initialisation and on birth)
PROPERTY_DEFAULTS = {
    'pn_postnatal_period_in_weeks': 0, 'pn_htn_disorders': 'none', 'pn_postpartum_haem_secondary': False,
    'pn_sepsis_late_postpartum': False, 'pn_sepsis_early_neonatal': False, 'pn_sepsis_late_neonatal': False,
    'pn_anaemia_following_pregnancy': 'none', 'pn_obstetric_fistula': 'none', 'pn_emergency_event_mother': False}


def apply_progression_of_hypertensive_disorders(module, selected, probs_gest_htn, column, emergency_column, suffix):
    """
    Moves the selected women between hypertensive disorder states (using a probability matrix and
    util.transition_states) and logs new onset cases. Used for both the antenatal (PregnancySupervisor) and postnatal
    (PostnatalSupervisor) periods.
    :param module: module whose current_parameters/rng are used
    :param selected: rows of the population dataframe selected (boolean mask or list of ids)
    :param probs_gest_htn: probabilities of a woman with gestational hypertension moving to each state
    :param column: property storing the hypertensive disorder
    :param emergency_column: property signifying an emergency (for care seeking), or None
    :param suffix: suffix of the parameters holding the remaining columns of the probability matrix
    """
    df = module.sim.population.props
    params = module.current_parameters
    ps = module.sim.modules['PregnancySupervisor']
    mni = ps.mother_and_newborn_info

    disease_states = ['gest_htn', 'severe_gest_htn', 'mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia']
    prob_matrix = pd.DataFrame(columns=disease_states, index=disease_states)
    prob_matrix['gest_htn'] = probs_gest_htn
    for state, key in zip(disease_states[1:], ['sgh', 'mpe', 'spe', 'ec']):
        prob_matrix[state] = params[f'probs_for_{key}_matrix{suffix}']

    # We update the data frame with transitioned states (which may not have changed)
    current_status = df.loc[selected, column]
    new_status = util.transition_states(current_status, prob_matrix, module.rng)
    df.loc[selected, column] = new_status

    # ... and then log new progressed cases, setting the emergency property for those who need to seek care
    for disease in ['mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia', 'severe_gest_htn']:
        new_onset = (current_status != disease) & (new_status == disease)
        new_onset = new_onset.index[new_onset]
        if new_onset.empty:
            continue
        if emergency_column is not None and disease in ('severe_pre_eclamp', 'eclampsia'):
            df.loc[new_onset, emergency_column] = True
        for person in new_onset:
            if disease == 'eclampsia':
                pregnancy_helper_functions.store_dalys_in_mni(person, mni, 'eclampsia_onset', module.sim.date)
            ps.mnh_outcome_counter[disease] += 1
            if disease == 'severe_pre_eclamp':
                mni[person]['new_onset_spe'] = True


class PostnatalSupervisor(Module):
    """ This module is responsible for the key conditions/complications experienced by a mother and by a neonate
    following labour and the immediate postpartum period (this period, from birth to day +1, is covered by the labour
    module).

    For mothers: This module applies risk of complications across the postnatal period, which is  defined as birth
    until day 42 post-delivery. PostnatalWeekOneMaternalEvent represents the first week post birth where risk of
    complications remains high. The primary mortality causing complications here are infection/sepsis, secondary
    postpartum haemorrhage and hypertension. Women with or without complications may/may not seek Postnatal Care within
    the Labour module for assessment and treatment of any complications assigned in this module. Additionally the
    PostnatalSupervisorEvent applies risk of complications in the following 3 weeks of the postnatal period.

    For neonates: This module applies risk of complications during the neonatal period, from birth until day 28. The
    PostnatalWeekOneNeonatalEvent Event applies risk of early onset neonatal sepsis (sepsis onsetting prior to day 7 of
    life). Care  may be sought (as described above) and neonates can be admitted for treatment. The PostnatalSupervisor
    Event applies risk of late onset neonatal sepsis from week 2-4 (ending on day 28). This event also determines
    additional care seeking for neonates who are unwell during this time period. All neonatal variables are reset on
    day 28.
    """
    def __init__(self, name=None):
        super().__init__(name)

        # First we define dictionaries which will store the current parameters of interest (to allow parameters to
        # change between 2010 and 2020) and the linear models
        self.current_parameters = dict()
        self.pn_linear_models = dict()

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem'}

    ADDITIONAL_DEPENDENCIES = {'Labour', 'Lifestyle', 'NewbornOutcomes', 'PregnancySupervisor'}

    METADATA = {Metadata.DISEASE_MODULE,
                Metadata.USES_HEALTHSYSTEM,
                Metadata.USES_HEALTHBURDEN}  # declare that this is a disease module (leave as empty set otherwise)

    # Declare Causes of Death
    CAUSES_OF_DEATH = {
        'secondary_postpartum_haemorrhage': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders'),
        'postpartum_sepsis': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders'),
        'severe_pre_eclampsia': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders'),
        'eclampsia': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders'),
        'severe_gestational_hypertension': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders'),
        'early_onset_sepsis': Cause(gbd_causes='Neonatal disorders', label='Neonatal Disorders'),
        'late_onset_sepsis': Cause(gbd_causes='Neonatal disorders', label='Neonatal Disorders'),
    }

    # Declare Causes of Disability
    CAUSES_OF_DISABILITY = {
        'maternal': Cause(gbd_causes='Maternal disorders', label='Maternal Disorders')
    }

    PARAMETERS = {
        # n.b. Parameters are stored as LIST variables due to containing values to match both 2010 and 2015 data.
        # OBSTETRIC FISTULA
        'prob_obstetric_fistula': Parameter(Types.LIST, 'probability of a woman developing an obstetric fistula after '
                                                        'birth'),
        'rr_obstetric_fistula_obstructed_labour': Parameter(Types.LIST, 'relative risk of obstetric fistula in women '
                                                                        'who experienced obstructed labour'),
        'prevalence_type_of_fistula': Parameter(Types.LIST, 'prevalence of 1.) vesicovaginal 2.)rectovaginal fistula '),
        # SECONDARY POSTPARTUM HAEMORRHAGE
        'prob_secondary_pph': Parameter(Types.LIST, 'baseline probability of secondary PPH'),
        'rr_secondary_pph_endometritis': Parameter(Types.LIST, 'relative risk of secondary postpartum haemorrhage in '
                                                               'women with sepsis secondary to endometritis'),
        'prob_secondary_pph_severity': Parameter(Types.LIST, 'probability of mild, moderate or severe secondary PPH'),
        'cfr_secondary_postpartum_haemorrhage': Parameter(Types.LIST, 'case fatality rate for secondary pph'),
        # HYPERTENSIVE DISORDERS
        'prob_htn_resolves': Parameter(Types.LIST, 'Weekly probability of resolution of hypertension'),
        'weekly_prob_gest_htn_pn': Parameter(Types.LIST, 'weekly probability of a woman developing gestational '
                                                         'hypertension during the postnatal period'),
        'rr_gest_htn_obesity': Parameter(Types.LIST, 'Relative risk of gestational hypertension for women who are '
                                                     'obese'),
        'prob_pre_eclampsia_per_month': Parameter(Types.LIST, 'underlying risk of pre-eclampsia per month without the '
                                                              'impact of risk factors'),
        'weekly_prob_pre_eclampsia_pn': Parameter(Types.LIST, 'weekly probability of a woman developing mild '
                                                              'pre-eclampsia during the postnatal period'),
        'rr_pre_eclampsia_obesity': Parameter(Types.LIST, 'Relative risk of pre-eclampsia for women who are obese'),
        'rr_pre_eclampsia_chronic_htn': Parameter(Types.LIST, 'Relative risk of pre-eclampsia in women who are '
                                                              'chronically hypertensive'),
        'rr_pre_eclampsia_diabetes_mellitus': Parameter(Types.LIST, 'Relative risk of pre-eclampsia in women who have '
                                                                    'diabetes mellitus'),
        'probs_for_mgh_matrix_pn': Parameter(Types.LIST, 'probability of mild gestational hypertension moving between '
                                                         'states: gestational hypertension, severe gestational '
                                                         'hypertension, mild pre-eclampsia, severe pre-eclampsia, '
                                                         'eclampsia'),
        'probs_for_sgh_matrix_pn': Parameter(Types.LIST, 'probability of severe gestational hypertension moving '
                                                         'between states: gestational hypertension, severe '
                                                         'gestational hypertension, mild pre-eclampsia, severe '
                                                         'pre-eclampsia, eclampsia'),
        'probs_for_mpe_matrix_pn': Parameter(Types.LIST, 'probability of mild pre-eclampsia moving between states: '
                                                         'gestational hypertension, severe gestational hypertension, '
                                                         'mild pre-eclampsia, severe pre-eclampsia, eclampsia'),
        'probs_for_spe_matrix_pn': Parameter(Types.LIST, 'probability of severe pre-eclampsia moving between states: '
                                                         'gestational hypertension, severe gestational hypertension, '
                                                         'mild pre-eclampsia, severe pre-eclampsia, eclampsia'),
        'probs_for_ec_matrix_pn': Parameter(Types.LIST, 'probability of eclampsia moving between states: gestational '
                                                        'hypertension, severe gestational hypertension, mild '
                                                        'pre-eclampsia, severe pre-eclampsia, eclampsia'),
        'cfr_eclampsia': Parameter(Types.LIST, 'case fatality rate of eclampsia in the postnatal period'),
        'cfr_severe_pre_eclampsia': Parameter(Types.LIST, 'case fatality rate of severe pre-eclampsia in the '
                                                          'postnatal period'),
        'weekly_prob_death_severe_gest_htn': Parameter(Types.LIST, 'weekly risk of death from  severe hypertension in '
                                                                   'the postnatal period'),
        'bmi_obesity': Parameter(Types.LIST, 'BMI for obesity classification'),
        # ANAEMIA
        'baseline_prob_anaemia_per_week': Parameter(Types.LIST, 'Weekly probability of anaemia in pregnancy'),
        'rr_anaemia_maternal_malaria': Parameter(Types.LIST, 'relative risk of anaemia secondary to malaria infection'),
        'rr_anaemia_recent_haemorrhage': Parameter(Types.LIST, 'relative risk of anaemia secondary to recent '
                                                               'haemorrhage'),
        'rr_anaemia_hiv_no_art': Parameter(Types.LIST, 'relative risk of anaemia for a woman with HIV not on ART'),
        'prob_type_of_anaemia_pn': Parameter(Types.LIST, 'probability of a woman with anaemia having mild, moderate '
                                                         'or severe anaemia'),
        # MATERNAL SEPSIS
        'prob_late_sepsis_endometritis': Parameter(Types.LIST, 'probability of developing sepsis following postpartum '
                                                               'endometritis infection'),
        'rr_sepsis_endometritis_post_cs': Parameter(Types.LIST, 'relative risk of endometritis following caesarean '
                                                                'delivery'),
        'prob_late_sepsis_urinary_tract': Parameter(Types.LIST, 'probability of developing sepsis following '
                                                                'postpartum UTI'),
        'prob_late_sepsis_skin_soft_tissue': Parameter(Types.LIST, 'probability of developing sepsis following '
                                                                   'postpartum skin/soft tissue infection'),
        'rr_sepsis_sst_post_cs': Parameter(Types.LIST, 'relative risk of skin/soft tissue sepsis following caesarean '
                                                       'delivery'),
        'cfr_postpartum_sepsis': Parameter(Types.LIST, 'case fatality rate for postnatal sepsis'),
        # NEWBORN SEPSIS
        'prob_early_onset_neonatal_sepsis_week_1': Parameter(Types.LIST, 'Baseline probability of a newborn '
                                                                         'developing sepsis in week one of life'),
        'rr_eons_maternal_chorio': Parameter(Types.LIST, 'relative risk of EONS in newborns whose mothers have '
                                                         'chorioamnionitis'),
        'rr_eons_maternal_prom': Parameter(Types.LIST, 'relative risk of EONS in newborns whose mothers have PROM'),
        'rr_eons_preterm_neonate': Parameter(Types.LIST, 'relative risk of EONS in preterm newborns'),
        'cfr_early_onset_neonatal_sepsis': Parameter(Types.LIST, 'case fatality for early onset neonatal sepsis'),
        'prob_late_onset_neonatal_sepsis': Parameter(Types.LIST, 'probability of late onset neonatal sepsis (all '
                                                                 'cause)'),
        'cfr_late_neonatal_sepsis': Parameter(Types.LIST, 'Risk of death from late neonatal sepsis'),
        'prob_sepsis_disabilities': Parameter(Types.LIST, 'Probabilities of varying disability levels after neonatal '
                                                          'sepsis'),
        # CARE SEEKING
        'prob_care_seeking_postnatal_emergency': Parameter(Types.LIST, 'baseline probability of emergency care '
                                                                       'seeking for women in the postnatal period'),
        'prob_care_seeking_postnatal_emergency_neonate': Parameter(Types.LIST, 'baseline probability care will be '
                                                                               'sought for a neonate with a '
                                                                               'complication'),
        'odds_care_seeking_fistula_repair': Parameter(Types.LIST, 'odds of a woman seeking care for treatment of '
                                                                  'obstetric fistula'),
        'aor_cs_fistula_age_15_19': Parameter(Types.LIST, 'odds ratio for care seeking for treatment of obstetric '
                                                          'fistula in 15-19 year olds'),
        'aor_cs_fistula_age_lowest_education': Parameter(Types.LIST, 'odds ratio for care seeking for treatment of '
                                                                     'obstetric fistula in women in the lowest '
                                                                     'education quantile'),
        # TREATMENT EFFECTS
        'treatment_effect_early_init_bf': Parameter(Types.LIST, 'effect of early initiation of breastfeeding on '
                                                                'neonatal sepsis rates '),
        'treatment_effect_iron_folic_acid_anaemia': Parameter(Types.LIST, 'effect of iron and folic acid '
                                                                          'supplementation on anaemia risk'),
        'treatment_effect_abx_prom': Parameter(Types.LIST, 'effect of early antibiotics given to a mother with PROM '
                                                           'on neonatal sepsis rates '),
        'treatment_effect_clean_birth': Parameter(Types.LIST, 'Treatment effect of clean birth practices on early '
                                                              'onset neonatal sepsis risk'),
        'treatment_effect_cord_care': Parameter(Types.LIST, 'Treatment effect of chlorhexidine cord care on early '
                                                            'onset neonatal sepsis risk'),
        'treatment_effect_anti_htns_progression_pn': Parameter(Types.LIST, 'Treatment effect of oral anti '
                                                                           'hypertensives on progression from '
                                                                           'mild/mod to severe '
                                                                           'gestationalhypertension'),
        # TIMING AND SCHEDULING PARAMETERS
        'main_polling_event_frequency_weeks': Parameter(Types.INT, ' PostnatalSupervisorEvent polling frequency in '
                                                                   'weeks'),
        'fistula_repair_min_days': Parameter(Types.LIST, 'Minimum days after birth to schedule obstetric fistula '
                                                         'repair'),
        'fistula_repair_max_days': Parameter(Types.LIST, 'Maximum days after birth to schedule obstetric fistula '
                                                         'repair'),
        'fistula_repair_appointment_window_days': Parameter(Types.LIST, 'Number of days for fistula repair '
                                                                        'appointment scheduling window'),
        'emergency_postnatal_care_appointment_window_days': Parameter(Types.LIST, 'Number of days for emergency '
                                                                                  'postnatal care appointment '
                                                                                  'scheduling window'),
        'pnc_one_maternal_appt_max_days_without_complications': Parameter(Types.LIST, 'Maximum number of days from '
                                                                                      'current date for '
                                                                                      'pnc_one_maternal_appt if no '
                                                                                      'complications'),
        'pnc_one_maternal_appt_window_days': Parameter(Types.LIST, 'Number of days for pnc_one_maternal_appt '
                                                                   'scheduling window'),
        'postnatal_check_sepsis_appt_window_days': Parameter(Types.LIST, 'Number of days for postnatal check if '
                                                                         'sepsis - scheduling window'),
        'pnc_one_neonatal_sepsis_appt_window_days': Parameter(Types.LIST, 'Number of days for pnc_one_neonatal if '
                                                                          'sepsis - scheduling window'),
        'final_week_postnatal_period': Parameter(Types.INT, 'Final week of the postnatal period - week 6'),
        'postnatal_reset_week': Parameter(Types.INT, 'Week at which postnatal variables are reset overall: Changes '
                                                     'made 2 weeks afterthe end of the postnatal and neonatal period '
                                                     'in case either the mother or newborn are receiving treatment '
                                                     'following the last PNC visit '),
        'obstetric_fistula_repair_beddays': Parameter(Types.INT, 'Number of beddays required for obstetric fistula '
                                                                 'repair'),
        'neonatal_period_end_days': Parameter(Types.INT, 'End of neonatal period in days')
    }

    PROPERTIES = {
        'pn_postnatal_period_in_weeks': Property(Types.REAL, 'The number of weeks a woman is in the postnatal period '
                                                             '(1-6)'),
        'pn_htn_disorders': Property(Types.CATEGORICAL, 'Hypertensive disorders of the postnatal period',
                                     categories=['none', 'resolved', 'gest_htn', 'severe_gest_htn', 'mild_pre_eclamp',
                                                 'severe_pre_eclamp', 'eclampsia']),
        'pn_postpartum_haem_secondary': Property(Types.BOOL, 'Whether this woman is experiencing a secondary '
                                                             'postpartum haemorrhage'),
        'pn_sepsis_late_postpartum': Property(Types.BOOL, 'Whether this woman is experiencing postnatal (day7+) '
                                                          'sepsis'),
        'pn_obstetric_fistula': Property(Types.CATEGORICAL, 'Type of fistula developed after birth',
                                         categories=['none', 'vesicovaginal', 'rectovaginal']),
        'pn_sepsis_early_neonatal': Property(Types.BOOL, 'Whether this neonate has developed early onset neonatal '
                                                         'sepsis during week one of life'),
        'pn_sepsis_late_neonatal': Property(Types.BOOL, 'Whether this neonate has developed late neonatal sepsis '
                                                        'following discharge'),
        'pn_anaemia_following_pregnancy': Property(Types.CATEGORICAL, 'severity of anaemia following pregnancy',
                                                   categories=['none', 'mild', 'moderate', 'severe']),
        'pn_emergency_event_mother': Property(Types.BOOL, 'Whether a mother is experiencing an emergency complication '
                                                          'postnatally'),
    }

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        parameter_dataframe = read_csv_files(resourcefilepath / 'ResourceFile_PostnatalSupervisor',
                                            files='parameter_values')
        self.load_parameters_from_dataframe(parameter_dataframe)

    def initialise_population(self, population):
        df = population.props
        for col, value in PROPERTY_DEFAULTS.items():
            df.loc[df.is_alive, col] = value

    def initialise_simulation(self, sim):
        # For the first period (2010-2015) we use the first value in each list as a parameter
        pregnancy_helper_functions.update_current_parameter_dictionary(self, list_position=0)

        # Schedule the first instance of the PostnatalSupervisorEvent
        sim.schedule_event(PostnatalSupervisorEvent(self), sim.date)

        # ======================================= LINEAR MODEL EQUATIONS =============================================
        # All linear equations used in this module are stored within the pn_linear_models dict. These determine a
        # mothers risk of obstetric fistula, secondary postpartum haemorrhage, sepsis secondary to endometritis or skin
        # and soft tissue infection, gestational hypertension, pre-eclampsia and anaemia in the postnatal period, a
        # neonates risk of early (week one) and late (day 7-28) onset neonatal sepsis, and if a mother will seek care
        # for treatment of obstetric fistula. Each equation is the function 'predict_<name>' in postnatal_supervisor_lm
        params = self.current_parameters
        self.pn_linear_models = {
            name: LinearModel.custom(getattr(postnatal_supervisor_lm, f'predict_{name}'),
                                     **({'module': self} if name in ('pre_eclampsia_pn', 'anaemia_after_pregnancy')
                                        else {'parameters': params}))
            for name in ['obstetric_fistula', 'secondary_postpartum_haem', 'sepsis_endometritis_late_postpartum',
                         'sepsis_sst_late_postpartum', 'gest_htn_pn', 'pre_eclampsia_pn', 'anaemia_after_pregnancy',
                         'early_onset_neonatal_sepsis_week_1', 'late_onset_neonatal_sepsis',
                         'care_seeking_for_fistula_repair']}

        if 'Hiv' not in self.sim.modules:
            logger.debug(key='message', data='HIV module is not registered in this simulation run and therefore HIV '
                                             'testing will not happen in postnatal care')

    def on_birth(self, mother_id, child_id):
        df = self.sim.population.props
        for col, value in PROPERTY_DEFAULTS.items():
            df.at[child_id, col] = value

    def further_on_birth_postnatal_supervisor(self, mother_id):
        """
        This function is called by the on_birth function of NewbornOutcomes module or following an intrapartum
        stillbirth in the Labour Module. This function contains additional code related to the postnatal supervisor
        module that should be ran on_birth. These additional on_birth functions ensure each modules
        (pregnancy,antenatal care, labour, newborn, postnatal) on_birth code is ran in the correct sequence
        (as this can vary depending on how modules are registered)
        :param mother_id: mothers individual id
        """
        df = self.sim.population.props
        params = self.current_parameters
        ps = self.sim.modules['PregnancySupervisor']

        if not df.at[mother_id, 'is_alive']:
            return

        # Here we determine if, following childbirth, this woman will develop a fistula
        def predict(eq, **externals):
            lm = self.pn_linear_models[eq]
            return lm.predict(df[lm.columns_used(df)].loc[[mother_id]], **externals)[mother_id]

        if self.rng.random_sample() < predict('obstetric_fistula'):
            # We determine the specific type of fistula this woman is experiencing, to match with DALY weights
            fistula_type = self.rng.choice(['vesicovaginal', 'rectovaginal'], p=params['prevalence_type_of_fistula'])
            df.at[mother_id, 'pn_obstetric_fistula'] = fistula_type

            # Store the onset weight for daly calculations
            pregnancy_helper_functions.store_dalys_in_mni(mother_id, ps.mother_and_newborn_info,
                                                          f'{fistula_type}_fistula_onset', self.sim.date)
            ps.mnh_outcome_counter[f'{fistula_type}_fistula'] += 1

            # Determine if she will seek care for repair, and if so schedule repair to occur for 1 week postnatal
            if predict('care_seeking_for_fistula_repair'):
                repair_date = self.sim.date + DateOffset(days=(self.rng.randint(
                    params['fistula_repair_min_days'], params['fistula_repair_max_days'])))
                self.sim.modules['HealthSystem'].schedule_hsi_event(
                    HSI_PostnatalSupervisor_TreatmentForObstetricFistula(self, person_id=mother_id), priority=0,
                    topen=repair_date,
                    tclose=repair_date + DateOffset(days=params['fistula_repair_appointment_window_days']))

        # Certain conditions experienced in pregnancy (hypertensive disorders and anaemia) are liable to continue into
        # the postnatal period
        for ps_col, pn_col in [('ps_htn_disorders', 'pn_htn_disorders'),
                               ('ps_anaemia_in_pregnancy', 'pn_anaemia_following_pregnancy')]:
            if df.at[mother_id, ps_col] != 'none':
                df.at[mother_id, pn_col] = df.at[mother_id, ps_col]

    def on_hsi_alert(self, person_id, treatment_id):
        logger.debug(key='message', data=f'This is PostnatalSupervisor, being alerted about a health system '
                                         f'interaction person {person_id} for: {treatment_id}')

    def report_daly_values(self):
        logger.debug(key='message', data='This is PostnatalSupervisor reporting my health values')
        df = self.sim.population.props
        return pd.Series(data=0, index=df.index[df.is_alive])

    def apply_linear_model(self, lm, where):
        """
        Helper function will apply the linear model (lm) on the rows of the population dataframe selected by `where`
        to get a probability of some event happening to each individual. It then returns a series with same index with
        bools indicating the outcome based on the toss of the biased coin.
        :param lm: The linear model
        :param where: Boolean mask selecting the rows of the population dataframe
        :return: Series with same index containing outcomes (bool)
        """
        population = self.sim.population.props
        columns = lm.columns_used(population)
        if isinstance(columns, list) and 'ps_premature_rupture_of_membranes' not in columns:
            columns.append('ps_premature_rupture_of_membranes')
        df = population[columns].loc[where]
        mni_df = pregnancy_helper_functions.info_dict_to_dataframe(
            self.sim.modules['PregnancySupervisor'].mother_and_newborn_info,
            ['mode_of_delivery', 'abx_for_prom_given', 'chorio_in_preg', 'endo_pp'])

        # Here we define the external variables as series to pass to the linear model
        def external(key):
            return pd.Series(mni_df[key] if key in mni_df.columns else False, index=df.index)

        return self.rng.random_sample(len(df)) < lm.predict(
            df, mode_of_delivery=external('mode_of_delivery'), received_abx_for_prom=external('abx_for_prom_given'),
            maternal_prom=pd.Series(df['ps_premature_rupture_of_membranes'], index=df.index),
            endometritis=external('endo_pp'), maternal_chorioamnionitis=external('chorio_in_preg'))

    def set_postnatal_complications_mothers(self, week):
        """
        This function is called by the PostnatalSupervisor event. It applies risk of key complications to a subset of
        women during each week of the postnatal period starting from week 2. Currently this includes sepsis,
        anaemia and hypertension
        :param week: week in the postnatal period used to select women in the data frame.
         """
        df = self.sim.population.props
        params = self.current_parameters
        store_dalys_in_mni = pregnancy_helper_functions.store_dalys_in_mni
        ps = self.sim.modules['PregnancySupervisor']
        mni, counter = ps.mother_and_newborn_info, ps.mnh_outcome_counter

        def at_week():
            return df.is_alive & df.la_is_postpartum & (df.pn_postnatal_period_in_weeks == week)

        def onset(eq):
            """Runs the linear model `eq` for women in this week of the postnatal period and returns the index of
            those for whom the outcome occurs"""
            result = self.apply_linear_model(self.pn_linear_models[eq], at_week() & ~df.hs_is_inpatient)
            return result.index[result]

        # -------------------------------------- SEPSIS --------------------------------------------------------------
        # We apply risk of developing sepsis after either endometritits, skin/soft tissue infection (linear models) or
        # urinary tract infection (fixed parameter). If sepsis develops then the mother may choose to seek care
        onset_sepsis_endo = onset('sepsis_endometritis_late_postpartum')
        onset_sepsis_sst = onset('sepsis_sst_late_postpartum')
        at_risk = df.index[at_week() & ~df.hs_is_inpatient]
        onset_sepsis_urinary = at_risk[self.rng.random_sample(len(at_risk)) < params['prob_late_sepsis_urinary_tract']]

        for index_slice in [onset_sepsis_endo, onset_sepsis_sst, onset_sepsis_urinary]:
            df.loc[index_slice, 'pn_sepsis_late_postpartum'] = True
            df.loc[index_slice, 'pn_emergency_event_mother'] = True

        # Women with sepsis secondary to endometritis have this mni variable updated as it will function as a predictor
        # in a linear model
        for person in onset_sepsis_endo:
            mni[person]['endo_pp'] = True

        # Log the complication for analysis
        for person in df.index[at_week() & ~df.hs_is_inpatient & df.pn_sepsis_late_postpartum]:
            store_dalys_in_mni(person, mni, 'sepsis_onset', self.sim.date)
            counter['sepsis_postnatal'] += 1

        # ------------------------------------ SECONDARY PPH ----------------------------------------------------------
        # Next we determine if any women will experience postnatal bleeding, set the emergency property and log onset
        onset_pph = onset('secondary_postpartum_haem')
        df.loc[onset_pph, 'pn_postpartum_haem_secondary'] = True
        df.loc[onset_pph, 'pn_emergency_event_mother'] = True

        for person in onset_pph:
            store_dalys_in_mni(person, mni, 'secondary_pph_onset', self.sim.date)
            counter['secondary_postpartum_haemorrhage'] += 1

        # ---------------------------------------------  ANAEMIA --------------------------------------------------
        # We apply a risk of anaemia developing in this week, and determine its severity
        onset_anaemia = onset('anaemia_after_pregnancy')
        df.loc[onset_anaemia, 'pn_anaemia_following_pregnancy'] = pd.Series(
            self.rng.choice(['mild', 'moderate', 'severe'], p=params['prob_type_of_anaemia_pn'], size=len(onset_anaemia)),
            index=onset_anaemia)

        for person in onset_anaemia:
            store_dalys_in_mni(person, mni, f'{df.at[person, "pn_anaemia_following_pregnancy"]}_anaemia_pp_onset',
                               self.sim.date)

        # --------------------------------------- HYPERTENSION ------------------------------------------
        # For women who are still experiencing a hypertensive disorder of pregnancy we determine if that will now
        # resolve
        def has_htn():
            return at_week() & df.pn_htn_disorders.str.contains(HTN_DISORDERS) & ~df.hs_is_inpatient

        women_with_htn = df.index[has_htn()]
        resolvers = women_with_htn[self.rng.random_sample(len(women_with_htn)) < params['prob_htn_resolves']]

        for person in resolvers:
            if not pd.isnull(mni[person]['hypertension_onset']):
                store_dalys_in_mni(person, mni, 'hypertension_resolution', self.sim.date)

        df.loc[resolvers, 'pn_htn_disorders'] = 'resolved'

        # And for the women whose hypertension doesn't resolve we now see if it will progress to a worsened state (risk
        # of progression from mild to severe gestational hypertension is reduced by anti-hypertensives)
        probs_mgh = params['probs_for_mgh_matrix_pn']
        for on_treatment, risk in ((False, probs_mgh[1]),
                                   (True, probs_mgh[1] * params['treatment_effect_anti_htns_progression_pn'])):
            treated = df.la_gest_htn_on_treatment
            apply_progression_of_hypertensive_disorders(
                self, has_htn() & (treated if on_treatment else ~treated),
                [1.0 - (risk + probs_mgh[2]), risk, probs_mgh[2], 0.0, 0.0], 'pn_htn_disorders',
                'pn_emergency_event_mother', '_pn')

        #  -------------------------------- RISK OF PRE-ECLAMPSIA/GESTATIONAL HYPERTENSION ---------------------------
        # Here we apply a risk to women developing de-novo hypertension in the later postnatal period
        pre_eclampsia = self.apply_linear_model(self.pn_linear_models['pre_eclampsia_pn'],
                                                at_week() & (df.pn_htn_disorders == 'none'))
        pre_eclampsia = pre_eclampsia.index[pre_eclampsia]
        df.loc[pre_eclampsia, 'ps_prev_pre_eclamp'] = True
        df.loc[pre_eclampsia, 'pn_htn_disorders'] = 'mild_pre_eclamp'
        counter['mild_pre_eclamp'] += len(pre_eclampsia)

        gest_hypertension = self.apply_linear_model(self.pn_linear_models['gest_htn_pn'],
                                                    at_week() & (df.pn_htn_disorders == 'none'))
        df.loc[gest_hypertension.index[gest_hypertension], 'pn_htn_disorders'] = 'gest_htn'
        counter['mild_gest_htn'] += len(gest_hypertension.index[gest_hypertension])

        # -------------------------------- RISK OF DEATH SEVERE HYPERTENSION ------------------------------------------
        # Risk of death is applied to women with severe hypertensive disease
        at_risk_of_death_htn = df.index[at_week() & (df.pn_htn_disorders == 'severe_gest_htn')]
        for person in at_risk_of_death_htn[self.rng.random_sample(len(at_risk_of_death_htn)) <
                                           params['weekly_prob_death_severe_gest_htn']]:
            counter['severe_gestational_hypertension_m_death'] += 1
            counter['direct_mat_death'] += 1
            self.sim.modules['Demography'].do_death(individual_id=person, cause='severe_gestational_hypertension',
                                                    originating_module=self)
            del mni[person]

        # ----------------------------------------- CARE SEEKING ------------------------------------------------------
        # We now use the pn_emergency_event_mother property that has just been set for women who are experiencing
        # severe complications to select a subset of women who may choose to seek care
        can_seek_care = df.index[at_week() & df.pn_emergency_event_mother & ~df.hs_is_inpatient]
        care_seekers = self.rng.random_sample(len(can_seek_care)) < params['prob_care_seeking_postnatal_emergency']

        # Reset this property to stop repeat care seeking
        df.loc[can_seek_care, 'pn_emergency_event_mother'] = False

        # Schedule the HSI event, and for women who do not seek care we immediately apply risk of death
        from tlo.methods.labour import HSI_Labour_ReceivesPostnatalCheck
        for person in can_seek_care[care_seekers]:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                HSI_Labour_ReceivesPostnatalCheck(self.sim.modules['Labour'], person_id=person), priority=0,
                topen=self.sim.date,
                tclose=self.sim.date + DateOffset(days=params['emergency_postnatal_care_appointment_window_days']))

        for person in can_seek_care[~care_seekers]:
            self.apply_risk_of_maternal_or_neonatal_death_postnatal(mother_or_child='mother', individual_id=person)

        if week == params['final_week_postnatal_period']:
            # Here we reset any remaining pregnancy variables (as some are used as predictors in models in the postnatal
            # period)
            final_week_women = df.index[at_week()]
            ps.pregnancy_supervisor_property_reset(id_or_index=final_week_women)
            self.sim.modules['CareOfWomenDuringPregnancy'].care_of_women_in_pregnancy_property_reset(
                id_or_index=final_week_women)

    def apply_risk_of_neonatal_complications_in_week_one(self, child_id, mother_id):
        """
        This function is called by PostnatalWeekOneEvent for newborns to determine risk of complications. Currently
        this is limited to early onset neonatal sepsis
        :param child_id: childs individual id
        :param mother_id: mothers individual id
        :return:
        """
        df = self.sim.population.props
        mni_df = pregnancy_helper_functions.info_dict_to_dataframe(
            self.sim.modules['PregnancySupervisor'].mother_and_newborn_info, ['chorio_in_preg'])
        nci = self.sim.modules['NewbornOutcomes'].newborn_care_info
        nci_df = pregnancy_helper_functions.info_dict_to_dataframe(nci, ['abx_for_prom_given'])
        lm = self.pn_linear_models['early_onset_neonatal_sepsis_week_1']
        child = df[lm.columns_used(df)].loc[[child_id]]
        index = child.index

        # We apply a risk that this womans newborn will develop sepsis during week one (with external variables)
        risk_eons = lm.predict(
            child, received_abx_for_prom=pd.Series(nci_df.at[child_id, 'abx_for_prom_given'], index=index),
            maternal_chorioamnionitis=pd.Series(
                mni_df.at[mother_id, 'chorio_in_preg'] if mother_id in mni_df.index else False, index=index),
            maternal_prom=pd.Series(df.at[mother_id, 'ps_premature_rupture_of_membranes'], index=index))[child_id]

        # Update the df, nci and log the case
        if self.rng.random_sample() < risk_eons:
            df.at[child_id, 'pn_sepsis_early_neonatal'] = True
            nci[child_id]['sepsis_postnatal'] = True
            self.sim.modules['PregnancySupervisor'].mnh_outcome_counter['early_onset_sepsis'] += 1

    def set_postnatal_complications_neonates(self, upper_and_lower_day_limits):
        """
        This function is called by the PostnatalSupervisor event. It applies risk of key complication to neonates
        during each week of the neonatal period after week one (weeks 2, 3 & 4). This is currently limited to sepsis but
        may be expanded at a later date
        :param upper_and_lower_day_limits: 2 value list of the first and last day of each week of the neonatal period
        """
        df = self.sim.population.props
        nci = self.sim.modules['NewbornOutcomes'].newborn_care_info
        params = self.current_parameters
        lower, upper = upper_and_lower_day_limits

        # Here we apply risk of late onset neonatal sepsis (sepsis onsetting after day 7) to newborns
        onset_sepsis = self.apply_linear_model(
            self.pn_linear_models['late_onset_neonatal_sepsis'],
            df.is_alive & (df.mother_id >= 0) & ~df.nb_death_after_birth & (df.age_days > lower) &
            (df.age_days < upper) & (df.date_of_birth > self.sim.start_date) & ~df.hs_is_inpatient)
        onset_sepsis = onset_sepsis.index[onset_sepsis]

        df.loc[onset_sepsis, 'pn_sepsis_late_neonatal'] = True
        for person in onset_sepsis:
            if person in nci:
                nci[person]['sepsis_postnatal'] = True
            self.sim.modules['PregnancySupervisor'].mnh_outcome_counter['late_onset_sepsis'] += 1

        # Then we determine if care will be sought for newly septic newborns and schedule the HSI accordingly, applying
        # risk of death for newborns for which care is not sought
        care_seeking = self.rng.random_sample(len(onset_sepsis)) < params['prob_care_seeking_postnatal_emergency_neonate']

        from tlo.methods.newborn_outcomes import HSI_NewbornOutcomes_ReceivesPostnatalCheck
        for person in onset_sepsis[care_seeking]:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                HSI_NewbornOutcomes_ReceivesPostnatalCheck(self.sim.modules['NewbornOutcomes'], person_id=person),
                priority=0, topen=self.sim.date,
                tclose=self.sim.date + DateOffset(days=params['postnatal_check_sepsis_appt_window_days']))

        for person in onset_sepsis[~care_seeking]:
            self.apply_risk_of_maternal_or_neonatal_death_postnatal(mother_or_child='child', individual_id=person)

    def apply_risk_of_maternal_or_neonatal_death_postnatal(self, mother_or_child, individual_id):
        """
        This function is called to calculate an individuals risk of death following the onset of a complication. For
        individuals who dont seek care this is immediately after the onset of complications. For those who seek care it
        is called at the end of the HSI to allow for treatment effects. Either a mother or a child can be passed to the
        function.
        :param mother_or_child: Person of interest for the effect of this function - pass 'mother' or 'child' to
         apply risk of death correctly
        :param individual_id: individual_id
        """
        df = self.sim.population.props
        params = self.current_parameters
        ps = self.sim.modules['PregnancySupervisor']
        mni = ps.mother_and_newborn_info

        # ================================== MATERNAL DEATH EQUATIONS ==============================================
        if mother_or_child == 'mother':
            htn = df.at[individual_id, 'pn_htn_disorders']

            # Function checks df for any potential cause of death, uses CFR parameters to determine risk of death
            # (either from one or multiple causes) and if death occurs returns the cause
            potential_cause_of_death = pregnancy_helper_functions.check_for_risk_of_death_from_cause_maternal(
                self, individual_id=individual_id, timing='postnatal')

            # If a cause is returned death is scheduled
            if potential_cause_of_death:
                mni[individual_id]['didnt_seek_care'] = True
                pregnancy_helper_functions.log_mni_for_maternal_death(self, individual_id)
                ps.mnh_outcome_counter['direct_mat_death'] += 1
                self.sim.modules['Demography'].do_death(individual_id=individual_id, cause=potential_cause_of_death,
                                                        originating_module=self)
                del mni[individual_id]

            else:
                # Reset variables for women who survive
                df.at[individual_id, 'pn_postpartum_haem_secondary'] = False
                df.at[individual_id, 'pn_sepsis_late_postpartum'] = False
                if htn == 'eclampsia':
                    df.at[individual_id, 'pn_htn_disorders'] = 'severe_pre_eclamp'
                if htn == 'severe_pre_eclamp' and mni[individual_id]['new_onset_spe']:
                    mni[individual_id]['new_onset_spe'] = False

        # ================================== NEONATAL DEATH EQUATIONS ==============================================
        if mother_or_child == 'child':
            # Neonates can have either early or late onset sepsis, not both at once- so we use either equation
            # depending on this neonates current condition
            early, late = df.at[individual_id, 'pn_sepsis_early_neonatal'], df.at[individual_id, 'pn_sepsis_late_neonatal']
            if late or early:
                risk_of_death = params['cfr_early_onset_neonatal_sepsis' if early else 'cfr_late_neonatal_sepsis']
                cause = 'late_onset_sepsis' if late else 'early_onset_sepsis'

                # If this neonate will die then we make the appropriate changes, otherwise we reset the variables
                if self.rng.random_sample() < risk_of_death:
                    ps.mnh_outcome_counter[f'{cause}_n_death'] += 1
                    self.sim.modules['Demography'].do_death(individual_id=individual_id, cause=cause,
                                                            originating_module=self)
                else:
                    df.at[individual_id, 'pn_sepsis_late_neonatal'] = False
                    df.at[individual_id, 'pn_sepsis_early_neonatal'] = False


class PostnatalSupervisorEvent(RegularEvent, PopulationScopeEventMixin):
    """
    This is the PostnatalSupervisorEvent. This event runs every week and is responsible for applying risk of
    complications to mothers and newborns in the postnatal and neonatal periods. Risk is applied after the first week of
     life as this is managed via PostnatalWeekOneMaternalEvent and PostnatalWeekOneNeonatalEvent. In addition this
      event ensures that the relevant postnatal/neonatal variables are reset for those who survive.
    """
    def __init__(self, module, ):
        p = module.parameters
        super().__init__(module, frequency=DateOffset(weeks=p['main_polling_event_frequency_weeks']))

    def apply(self, population):
        df = population.props
        params = self.module.parameters
        store_dalys_in_mni = pregnancy_helper_functions.store_dalys_in_mni
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info
        mnh_counter = self.sim.modules['PregnancySupervisor'].mnh_outcome_counter

        # ================================ UPDATING LENGTH OF POSTPARTUM PERIOD  IN WEEKS  ============================
        # Here we update how far into the postpartum period each woman who has recently delivered is
        alive_and_recently_delivered = df.is_alive & df.la_is_postpartum
        ppp_in_days = self.sim.date - df.loc[alive_and_recently_delivered, 'la_date_most_recent_delivery']
        df.loc[alive_and_recently_delivered, 'pn_postnatal_period_in_weeks'] = np.ceil(ppp_in_days /
                                                                                       np.timedelta64(1, 'W'))
        logger.debug(key='message', data=f'updating postnatal periods on date {self.sim.date}')

        # Check that all women are week 1 or above
        if not (df.loc[alive_and_recently_delivered, 'pn_postnatal_period_in_weeks'] > 0).all().all():
            logger.info(key='error', data='Postnatal weeks incorrectly calculated')

        # ================================= COMPLICATIONS/CARE SEEKING ================================================
        # Risk of complications is applied to women in weeks 2, 3, 4, 5 and 6 of the postnatal period and then to
        # neonates in week 2, 3 and 4 of the neonatal period (upper and lower limit days in the week define one week)
        for week in [2, 3, 4, 5, 6]:
            self.module.set_postnatal_complications_mothers(week=week)

        for upper_and_lower_day_limits in [[7, 15], [14, 22], [21, 29]]:
            self.module.set_postnatal_complications_neonates(upper_and_lower_day_limits=upper_and_lower_day_limits)

        # -------------------------------------- RESETTING VARIABLES --------------------------------------------------
        # Finally we reset any variables that have been modified during this module
        # We make these changes 2 weeks after the end of the postnatal and neonatal period in case of either mother or
        # newborn are receiving treatment following the last PNC visit (around day 42)
        reset_week_postnatal_women = (df.is_alive & df.la_is_postpartum &
                                      (df.pn_postnatal_period_in_weeks == params['postnatal_reset_week']))

        # Schedule date of resolution for any women with hypertension or anaemia
        for person in df.index[reset_week_postnatal_women & df.pn_htn_disorders.str.contains(HTN_DISORDERS)]:
            if not pd.isnull(mni[person]['hypertension_onset']):
                store_dalys_in_mni(person, mni, 'hypertension_resolution', self.sim.date)

        for person in df.index[reset_week_postnatal_women & (df.pn_anaemia_following_pregnancy != 'none')]:
            store_dalys_in_mni(person, mni, f'{df.at[person, "pn_anaemia_following_pregnancy"]}_anaemia'
                                            f'_pp_resolution', self.sim.date)

        # Set mni[person]['delete_mni'] to True meaning after the next DALY event each womans MNI dict is deleted
        for person in df.index[reset_week_postnatal_women]:
            pn_checks = df.at[person, 'la_pn_checks_maternal']
            anaemia = df.at[person, 'pn_anaemia_following_pregnancy']
            mni[person]['delete_mni'] = True
            mnh_counter['six_week_survivors'] += 1

            if anaemia != 'none':
                mnh_counter[f'pn_anaemia_{anaemia}'] += 1

            mnh_counter['m_pnc3+' if pn_checks >= 3 else f'm_pnc{pn_checks}'] += 1
            logger.info(key='total_mat_pnc_visits', data={'mother': person, 'visits': pn_checks, 'anaemia': anaemia})

        for col, value in [('pn_postnatal_period_in_weeks', 0), ('la_is_postpartum', False),
                           ('la_pn_checks_maternal', 0), ('pn_sepsis_late_postpartum', False),
                           ('pn_postpartum_haem_secondary', False), ('pn_htn_disorders', 'none'),
                           ('pn_anaemia_following_pregnancy', 'none')]:
            df.loc[reset_week_postnatal_women, col] = value

        # For the neonates we now determine if they will develop any long term neurodevelopmental impairment following
        # survival of the neonatal period
        week_5_postnatal_neonates = (df.is_alive & (df.age_days > params['neonatal_period_end_days'])
                                     & (df.age_days <= params['neonatal_period_end_days'] + 7) &
                                     (df.date_of_birth > self.sim.start_date))

        for person in df.index[week_5_postnatal_neonates]:
            pn_checks = df.at[person, 'nb_pnc_check']
            mnh_counter['n_pnc3+' if pn_checks >= 3 else f'n_pnc{pn_checks}'] += 1
            self.sim.modules['NewbornOutcomes'].set_disability_status(person)
            logger.info(key='total_neo_pnc_visits', data={'child': person, 'visits': pn_checks})

        # And then reset any key variables
        df.loc[week_5_postnatal_neonates, 'pn_sepsis_early_neonatal'] = False
        df.loc[week_5_postnatal_neonates, 'pn_sepsis_late_neonatal'] = False


class PostnatalWeekOneMaternalEvent(Event, IndividualScopeEventMixin):
    """
    This is PostnatalWeekOneMaternalEvent. It is scheduled for all mothers who survive labour and the first 48 hours
    after birth. This event applies risk of key complications that can occur in the first week after birth. This event
    also schedules postnatal care for those women predicted to attend after 48 hours or in the situation where they have
    developed a complication. For women who dont seek care for themselves risk of death is applied.
    """
    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props
        params = self.module.current_parameters
        ps = self.sim.modules['PregnancySupervisor']
        mni = ps.mother_and_newborn_info
        rng = self.module.rng
        lms = self.module.pn_linear_models
        store_dalys_in_mni = pregnancy_helper_functions.store_dalys_in_mni
        mother = get_person_properties(
            df, individual_id, ['is_alive', 'la_date_most_recent_delivery', 'la_is_postpartum',
                'pn_anaemia_following_pregnancy', 'pn_htn_disorders'])

        if not mother.is_alive:
            return

        # Run some checks on the mothers arriving to this event after delivery
        if (not mother.la_is_postpartum or
            not (self.sim.date - mother.la_date_most_recent_delivery) < pd.to_timedelta(7, unit='d') or
           mni[individual_id]['passed_through_week_one']):
            logger.info(key='error', data='Mother incorrectly scheduled to arrive at PostnatalWeekOneMaternalEvent')
            return

        # Signify this woman has reached week one of the postnatal period (this variable is used in the labour module)
        mni[individual_id]['passed_through_week_one'] = True

        # And remove women from the labour list
        self.sim.modules['Labour'].women_in_labour.remove(individual_id)

        # Next we apply risk of key complications in the first week following delivery (n.b. the mothers row is
        # re-selected for each prediction as some predictors are updated in between)
        def risk_of(eq, **externals):
            return lms[eq].predict(df[lms[eq].columns_used(df)].loc[[individual_id]], **externals)[individual_id]

        index = pd.Index([individual_id], name=df.index.name)

        #  -----------------------------------MATERNAL  SEPSIS --------------------------------------------------------
        # Determine individual risk of sepsis for each possible cause and use random draw to determine if sepsis occurs
        mode_of_delivery = pd.Series(mni[individual_id]['mode_of_delivery'], index=index)
        risk_sepsis_endometritis = risk_of('sepsis_endometritis_late_postpartum', mode_of_delivery=mode_of_delivery)
        risk_sepsis_skin_soft_tissue = risk_of('sepsis_sst_late_postpartum', mode_of_delivery=mode_of_delivery)

        endo_result = risk_sepsis_endometritis > rng.random_sample()
        ut_result = params['prob_late_sepsis_urinary_tract'] > rng.random_sample()
        ssti_result = risk_sepsis_skin_soft_tissue > rng.random_sample()

        # If the individual develops sepsis, update key variables and log the case
        if endo_result or ut_result or ssti_result:
            df.at[individual_id, 'pn_sepsis_late_postpartum'] = True
            store_dalys_in_mni(individual_id, mni, 'sepsis_onset', self.sim.date)
            ps.mnh_outcome_counter['sepsis_postnatal'] += 1

            # Sepsis secondary to endometritis is stored within the mni as it is used as a predictor in a linear model
            if endo_result:
                mni[individual_id]['endo_pp'] = True

        #  ---------------------------------------- SECONDARY PPH ------------------------------------------------
        # Next we apply risk of secondary postpartum bleeding
        if risk_of('secondary_postpartum_haem', endometritis=pd.Series(mni[individual_id]['endo_pp'], index=index)) > \
           rng.random_sample():
            df.at[individual_id, 'pn_postpartum_haem_secondary'] = True
            store_dalys_in_mni(individual_id, mni, 'secondary_pph_onset', self.sim.date)
            ps.mnh_outcome_counter['secondary_postpartum_haemorrhage'] += 1

        # ------------------------------------------------ NEW ONSET ANAEMIA ------------------------------------------
        # And then risk of developing anaemia...
        if mother.pn_anaemia_following_pregnancy == 'none' and risk_of('anaemia_after_pregnancy') > rng.random_sample():
            df.at[individual_id, 'pn_anaemia_following_pregnancy'] = rng.choice(
                ['mild', 'moderate', 'severe'], p=params['prob_type_of_anaemia_pn'], size=1)
            store_dalys_in_mni(individual_id, mni, f'{df.at[individual_id, "pn_anaemia_following_pregnancy"]}_'
                                                   f'anaemia_pp_onset', self.sim.date)

        # -------------------------------------------- HYPERTENSION -----------------------------------------------
        # For women who remain hypertensive after delivery we apply a probability that this will resolve in the
        # first week after birth
        if mother.pn_htn_disorders not in ('none', 'resolved'):
            if rng.random_sample() < params['prob_htn_resolves']:
                if not pd.isnull(mni[individual_id]['hypertension_onset']):
                    # Store date of resolution for women who were aware of their hypertension (in keeping with daly
                    # weight definition)
                    store_dalys_in_mni(individual_id, mni, 'hypertension_resolution', self.sim.date)
                    df.at[individual_id, 'pn_htn_disorders'] = 'resolved'

            else:
                # If not, we apply a risk that the hypertension might worsen and progress into a more severe form. We
                # modify the probability of progressing from mild to severe gestational hypertension for women who are
                # on antihypertensives
                probs_mgh = list(params['probs_for_mgh_matrix_pn'])
                if df.at[individual_id, 'la_gest_htn_on_treatment']:
                    probs_mgh[1] = probs_mgh[1] * params['treatment_effect_anti_htns_progression_pn']
                    probs_mgh[0] = 1.0 - (probs_mgh[1] + probs_mgh[2])

                apply_progression_of_hypertensive_disorders(self.module, [individual_id], probs_mgh,
                                                            'pn_htn_disorders', None, '_pn')

        #  ---------------------------- RISK OF POSTPARTUM PRE-ECLAMPSIA/HYPERTENSION ----------------------------
        # Women who are normatensive after delivery may develop new hypertension for the first time after birth
        if df.at[individual_id, 'pn_htn_disorders'] == 'none':
            if risk_of('pre_eclampsia_pn') > rng.random_sample():
                df.at[individual_id, 'pn_htn_disorders'] = 'mild_pre_eclamp'
                df.at[individual_id, 'ps_prev_pre_eclamp'] = True
                ps.mnh_outcome_counter['mild_pre_eclamp'] += 1

            elif risk_of('gest_htn_pn') > rng.random_sample():
                df.at[individual_id, 'pn_htn_disorders'] = 'gest_htn'
                ps.mnh_outcome_counter['mild_gest_htn'] += 1

        # ======================================  POSTNATAL CHECK  ==================================================
        # Import the HSI which represents postnatal care
        from tlo.methods.labour import HSI_Labour_ReceivesPostnatalCheck

        pnc_one_maternal = HSI_Labour_ReceivesPostnatalCheck(self.sim.modules['Labour'], person_id=individual_id)

        # If a mother has developed complications in the first week after birth and has been predicted to attend PNC
        # anyway she will attend now. If she was not predicted to attend but now develops complications she may
        # choose to seek care
        htn = df.at[individual_id, 'pn_htn_disorders']
        if (df.at[individual_id, 'pn_sepsis_late_postpartum'] or df.at[individual_id, 'pn_postpartum_haem_secondary']
           or (htn == 'severe_pre_eclamp' and mni[individual_id]['new_onset_spe']) or (htn == 'eclampsia')):

            # We assume the probability of care seeking is higher in women with complications
            if (mni[individual_id]['will_receive_pnc'] == 'late') or (rng.random_sample() <
                                                                      params['prob_care_seeking_postnatal_emergency']):
                self.sim.modules['HealthSystem'].schedule_hsi_event(
                    pnc_one_maternal, priority=0, topen=self.sim.date,
                    tclose=self.sim.date + pd.DateOffset(days=params['pnc_one_maternal_appt_window_days']))

            # If she will not receive treatment for her complications we apply risk of death now
            else:
                self.module.apply_risk_of_maternal_or_neonatal_death_postnatal(mother_or_child='mother',
                                                                               individual_id=individual_id)

        # Women without complications in week one are scheduled to attend PNC in the future
        elif mni[individual_id]['will_receive_pnc'] == 'late':
            appt_date = self.sim.date + pd.DateOffset(
                rng.randint(0, params['pnc_one_maternal_appt_max_days_without_complications']))
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                pnc_one_maternal, priority=0, topen=appt_date,
                tclose=appt_date + pd.DateOffset(days=params['pnc_one_maternal_appt_window_days']))


class PostnatalWeekOneNeonatalEvent(Event, IndividualScopeEventMixin):
    """
    This is PostnatalWeekOneNeonatalEvent. It is scheduled for all newborns who survive labour and the first 48 hours
     after birth. This event applies risk of key complications that can occur in the first week after birth. This event
     also schedules postnatal care for those newborns predicted to attend after 48 hours or in the situation where they
      have developed a complication. For newborns who don't seek care for themselves risk of death is applied.
    """

    def __init__(self, module, individual_id):
        super().__init__(module, person_id=individual_id)

    def apply(self, individual_id):
        df = self.sim.population.props
        params = self.module.current_parameters
        nci = self.sim.modules['NewbornOutcomes'].newborn_care_info

        if not df.at[individual_id, 'is_alive']:
            return

        # Run checks to ensure only the right newborns have arrived here
        if not df.at[individual_id, 'age_days'] < 7 or nci[individual_id]['passed_through_week_one']:
            logger.info(key='error', data='Child incorrectly scheduled for PostnatalWeekOneNeonatalEvent')
            return

        nci[individual_id]['passed_through_week_one'] = True

        # Apply risk of complication (early onset sepsis)
        self.module.apply_risk_of_neonatal_complications_in_week_one(child_id=individual_id,
                                                                     mother_id=df.at[individual_id, 'mother_id'])

        # ===============================  POSTNATAL CHECK  =========================================================
        # As with mothers we now determine if this child will receive postnatal care
        from tlo.methods.newborn_outcomes import HSI_NewbornOutcomes_ReceivesPostnatalCheck

        pnc_one_neonatal = HSI_NewbornOutcomes_ReceivesPostnatalCheck(
            self.sim.modules['NewbornOutcomes'], person_id=individual_id)

        # Neonates with sepsis are more likely to receive PNC that those without
        if df.at[individual_id, 'pn_sepsis_early_neonatal']:
            if (nci[individual_id]['will_receive_pnc'] == 'late') or \
               (self.module.rng.random_sample() < params['prob_care_seeking_postnatal_emergency_neonate']):
                self.sim.modules['HealthSystem'].schedule_hsi_event(
                    pnc_one_neonatal, priority=0, topen=self.sim.date,
                    tclose=self.sim.date + pd.DateOffset(days=params['pnc_one_neonatal_sepsis_appt_window_days']))
            else:
                # Apply risk of death for those who wont seek care
                self.module.apply_risk_of_maternal_or_neonatal_death_postnatal(mother_or_child='child',
                                                                               individual_id=individual_id)

        # Finally we determine if newborns without infection will receive PNC
        elif nci[individual_id]['will_receive_pnc'] == 'late':
            days_till_day_7 = 7 - df.at[individual_id, 'age_days']
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                pnc_one_neonatal, priority=0,
                topen=self.sim.date + pd.DateOffset(self.module.rng.randint(0, days_till_day_7)), tclose=None)


class HSI_PostnatalSupervisor_TreatmentForObstetricFistula(HSI_Event, IndividualScopeEventMixin):
    """This is HSI_PostnatalSupervisor_TreatmentForObstetricFistula. It is scheduled by the on_birth function of this
     module for women have developed obstetric fistula and choose to seek care. Treatment delivered in this event
    includes surgical correction of obstetric fistula
    """
    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, PostnatalSupervisor)

        self.TREATMENT_ID = 'PostnatalCare_TreatmentForObstetricFistula'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'MajorSurg': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1b'
        self.ALERT_OTHER_DISEASES = []
        self.BEDDAYS_FOOTPRINT = (
            self.make_beddays_footprint({'general_bed': module.parameters['obstetric_fistula_repair_beddays']}))

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        if not df.at[person_id, 'is_alive']:
            return

        # Define the consumables
        ic = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        self.get_consumables(item_codes={
            ic(name): quantity for name, quantity in [
                ('Scalpel blade size 22 (individually wrapped)_100_CMST', 1), ('Halothane (fluothane)_250ml_CMST', 100),
                ('Ceftriaxone 1g, PFR_each_CMST', 2), ('Metronidazole 200mg_1000_CMST', 6000),
                ('Cannula iv  (winged with injection pot) 18_each_CMST', 1), ('Paracetamol, tablet, 500 mg', 8000),
                ('Declofenac injection_each_CMST', 1), ('Foley catheter', 1), ('Bag, urine, collecting, 2000 ml', 1),
                ("ringer's lactate (Hartmann's solution), 1000 ml_12_IDA", 2000),
                ('Sodium chloride, injectable solution, 0,9 %, 500 ml', 2000),
                ('Giving set iv administration + needle 15 drops/ml_each_CMST', 1),
                ('Chlorhexidine 1.5% solution_5_CMST', 50)]})

        self.add_equipment({'VVF and RVF set', *self.healthcare_system.equipment.from_pkg_names('Major Surgery')})

        # Log the end of disability in the MNI and reset the property
        pregnancy_helper_functions.store_dalys_in_mni(
            person_id, self.sim.modules['PregnancySupervisor'].mother_and_newborn_info,
            f'{df.at[person_id, "pn_obstetric_fistula"]}_fistula_resolution', self.sim.date)
        df.at[person_id, 'pn_obstetric_fistula'] = 'none'
