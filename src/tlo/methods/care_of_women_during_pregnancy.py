from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tlo import DateOffset, Module, Parameter, Property, Types, logging
from tlo.events import IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.methods import Metadata, pregnancy_helper_functions
from tlo.methods.dxmanager import DxTest
from tlo.methods.epi import HSI_TdVaccine
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.labour import LabourOnsetEvent, _schedule_hsi, maternal_consumables
from tlo.methods.malaria import HSI_MalariaIPTp
from tlo.methods.tb import HSI_Tb_ScreeningAndRefer
from tlo.util import read_csv_files, get_person_properties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Default values of the properties of this module (set at initialisation, on birth and when a pregnancy ends)
_PROPERTY_DEFAULTS = {
    'ac_total_anc_visits_current_pregnancy': 0, 'ac_to_be_admitted': False, 'ac_date_next_contact': pd.NaT,
    'ac_receiving_iron_folic_acid': False, 'ac_receiving_bep_supplements': False,
    'ac_receiving_calcium_supplements': False, 'ac_gest_htn_on_treatment': False, 'ac_gest_diab_on_treatment': 'none',
    'ac_ectopic_pregnancy_treated': False, 'ac_received_post_abortion_care': False,
    'ac_received_abx_for_prom': False, 'ac_mag_sulph_treatment': False, 'ac_iv_anti_htn_treatment': False,
    'ac_admitted_for_immediate_delivery': 'none',
}

class CareOfWomenDuringPregnancy(Module):
    """This is the CareOfWomenDuringPregnancy module which contains health system interaction events relevant to
     pregnancy and pregnancy loss including:

     1.) HSI_CareOfWomenDuringPregnancy_AntenatalCareContact (1-8) representing all 8 routine antenatal care contacts
        (ANC) recommended during pregnancy (with sequential scheduling of each event occurring within the HSI)

     2.) HSI_CareOfWomenDuringPregnancy_FocusedANCVisit which replicates the pre 2016 structure of ANC (focused ANC)
         used in some analysis scripts

     3.) HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement representing treatment for complications following
         abortion (post abortion care of PAC) for women seeking care from the community

     4.) HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy representing treatment for ectopic pregnancy for
         women seeking care from the community

     5.) HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare which represents antenatal inpatient care for women
         who require admission following complications of pregnancy, detected via ANC or following care seeking from the
         community including treatment and/or referral for (hypertension, diabetes, antepartum haemorrhage, anaemia,
         premature of membranes, chorioamnionitis)

    Additionally, the module stores a number of HSIs which represent follow up for women who are scheduled for
    additional testing following an admission and initiation of treatment (i.e. anaemia or gestational diabetes).
    Individual interventions are stored as functions within the module to prevent repetition.
    """

    def __init__(self, name=None):
        super().__init__(name)

        # First we define dictionaries which will store the current parameters of interest (to allow parameters to
        # change between 2010 and 2020)
        self.current_parameters = dict()

        # and then define a dictionary which will hold the required consumables for each intervention
        self.item_codes_preg_consumables = dict()

        # Finally set up a counter for ANC visits.
        self.anc_counter = dict()

    INIT_DEPENDENCIES = {'Demography', 'HealthSystem', 'PregnancySupervisor'}

    ADDITIONAL_DEPENDENCIES = {'Contraception', 'Labour', 'Lifestyle'}

    METADATA = {
        Metadata.USES_HEALTHSYSTEM,
    }

    PARAMETERS = {
        # n.b. Parameters are stored as LIST variables due to containing values to match both 2010 and 2015 data.
        # CARE SEEKING...
        'max_anc_visits': Parameter(Types.INT, 'Maximum number of ANC visits'),
        'prob_seek_anc2': Parameter(Types.LIST,
            'Probability a woman who is not predicted to attended four or more ANC visits will attend ANC2'),
        'prob_seek_anc3': Parameter(Types.LIST,
            'Probability a woman who is not predicted to attended four or more ANC visits will attend ANC3'),
        'prob_seek_anc5': Parameter(Types.LIST,
            'Probability a woman who is predicted to attend four or more ANC visits will attend ANC5'),
        'prob_seek_anc6': Parameter(Types.LIST,
            'Probability a woman who is predicted to attend four or more ANC visits will attend ANC6'),
        'prob_seek_anc7': Parameter(Types.LIST,
            'Probability a woman who is predicted to attend four or more ANC visits will attend ANC7'),
        'prob_seek_anc8': Parameter(Types.LIST,
            'Probability a woman who is predicted to attend four or more ANC visits will attend ANC8'),
        'anc_consistency_threshold': Parameter(Types.INT,
            'Minimum ANC appts required to attend for remaining ANC appts to be automatically scheduled'),
        # TREATMENT EFFECTS...
        'effect_of_ifa_for_resolving_anaemia': Parameter(Types.LIST,
            'treatment effectiveness of starting iron and folic acid on resolving anaemia'),
        'treatment_effect_blood_transfusion_anaemia': Parameter(Types.LIST,
            'treatment effectiveness of blood transfusion for anaemia in pregnancy'),
        # INTERVENTION PROBABILITIES...
        'prob_intervention_delivered_urine_ds': Parameter(Types.LIST,
            'probability a woman will receive the intervention "urine dipstick" given that the HSI has ran and the '
            'consumables are available (proxy for clinical quality)'),
        'prob_intervention_delivered_bp': Parameter(Types.LIST,
            'probability a woman will receive the intervention "blood pressure measurement" given that the HSI has '
            'ran and the consumables are available (proxy for clinical quality)'),
        'prob_adherent_ifa': Parameter(Types.LIST,
            'probability a woman who is given iron and folic acid will adhere to the treatment for their pregnancy'),
        'prob_intervention_delivered_syph_test': Parameter(Types.LIST,
            'probability a woman will receive the intervention "Syphilis test" given that the HSI has ran and the '
            'consumables are available (proxy for clinical quality)'),
        'prob_intervention_delivered_gdm_test': Parameter(Types.LIST,
            'probability a woman will receive the intervention "GDM screening" given that the HSI has ran and the '
            'consumables are available (proxy for clinical quality)'),
        'prob_delivery_modes_ec': Parameter(Types.LIST,
            'probabilities that a woman admitted with eclampsia will deliver normally, via caesarean or via assisted '
            'vaginal delivery'),
        'prob_delivery_modes_spe': Parameter(Types.LIST,
            'probabilities that a woman admitted with severe pre-eclampsia will deliver normally, via caesarean or '
            'via assisted vaginal delivery'),
        # ASSESSMENT SENSITIVITIES/SPECIFICITIES...
        'sensitivity_bp_monitoring': Parameter(Types.LIST,
            'sensitivity of blood pressure monitoring to detect hypertension'),
        'specificity_bp_monitoring': Parameter(Types.LIST,
            'specificity of blood pressure monitoring to detect hypertension'),
        'sensitivity_urine_protein_1_plus': Parameter(Types.LIST,
            'sensitivity of a urine dipstick test to detect proteinuria at 1+'),
        'specificity_urine_protein_1_plus': Parameter(Types.LIST,
            'specificity of a urine dipstick test to detect proteinuria at 1+'),
        'sensitivity_poc_hb_test': Parameter(Types.LIST, 'sensitivity of a point of care Hb test to detect anaemia'),
        'specificity_poc_hb_test': Parameter(Types.LIST, 'specificity of a point of care Hb test to detect anaemia'),
        'sensitivity_fbc_hb_test': Parameter(Types.LIST, 'sensitivity of a Full Blood Count test to detect anaemia'),
        'specificity_fbc_hb_test': Parameter(Types.LIST, 'specificity of a Full Blood Count test to detect anaemia'),
        'sensitivity_blood_test_glucose': Parameter(Types.LIST,
            'sensitivity of a blood test to detect raised blood glucose'),
        'specificity_blood_test_glucose': Parameter(Types.LIST,
            'specificity of a blood test to detect raised blood glucose'),
        'sensitivity_blood_test_syphilis': Parameter(Types.LIST, 'sensitivity of a blood test to detect syphilis'),
        'specificity_blood_test_syphilis': Parameter(Types.LIST, 'specificity of a blood test to detect syphilis'),
        # ANC GESTATIONAL AGE ...
        'anc_gestational_age_weeks_anc2': Parameter(Types.INT, 'recommended gestational age in weeks for ANC2'),
        'anc_gestational_age_weeks_anc3': Parameter(Types.INT, 'recommended gestational age in weeks for ANC3'),
        'anc_gestational_age_weeks_anc4': Parameter(Types.INT, 'recommended gestational age in weeks for ANC4'),
        'anc_gestational_age_weeks_anc5': Parameter(Types.INT, 'recommended gestational age in weeks for ANC5'),
        'anc_gestational_age_weeks_anc6': Parameter(Types.INT, 'recommended gestational age in weeks for ANC6'),
        'anc_gestational_age_weeks_anc7': Parameter(Types.INT, 'recommended gestational age in weeks for ANC7'),
        'anc_gestational_age_weeks_anc8': Parameter(Types.INT, 'recommended gestational age in weeks for ANC8'),
        'anc_gestational_age_weeks_late_anc': Parameter(Types.INT, 'gestational age in weeks for late ANC visits'),
        'gestational_age_weeks_upper_bound': Parameter(Types.INT, 'gestational age beyond normal length of pregnancy'),
        # FOCUSED ANC GESTATIONAL AGE ...
        'focused_anc_gestational_age_weeks_visit2': Parameter(Types.INT,
            'recommended gestational age in weeks for focused ANC visit 2'),
        'focused_anc_gestational_age_weeks_visit3': Parameter(Types.INT,
            'recommended gestational age in weeks for focused ANC visit 3'),
        'focused_anc_gestational_age_weeks_visit4': Parameter(Types.INT,
            'recommended gestational age in weeks for focused ANC visit 4'),
        # DELIVERY GESTATIONAL AGE ...
        'delivery_weeks_placental_abruption': Parameter(Types.INT,
            'gestational age in weeks for delivery in placental abruption'),
        'delivery_weeks_placenta_praevia_severe': Parameter(Types.INT,
            'gestational age in weeks for delivery in severe placenta praevia'),
        'delivery_weeks_placenta_praevia_mild': Parameter(Types.INT,
            'gestational age in weeks for delivery in mild placenta praevia'),
        'delivery_weeks_prom_no_infection': Parameter(Types.INT,
            'gestational age in weeks for delivery in PROM without infection'),
        'delivery_weeks_chorioamnionitis': Parameter(Types.INT,
            'gestational age in weeks for delivery in chorioamnionitis'),
        'delivery_ga_weeks_cs': Parameter(Types.INT, 'gestational age in weeks at which CS will most likely be '
                                                     'scheduled for in those for which it is indicated'),
        # FOLLOW-UP TIMING AND CLINICAL...
        'follow_up_days_anaemia': Parameter(Types.INT, 'days until follow-up for anaemia treatment'),
        'days_to_glycaemic_control_event': Parameter(Types.INT, 'days to glycaemic control event'),
        'follow_up_days_gestational_diabetes': Parameter(Types.INT, 'days until follow-up for gestational diabetes'),
        'days_to_rupture_ectopic_untreated': Parameter(Types.INT,
            'days until rupture event if individual has untreated ectopic pregnancy'),
        'bmi_min_gdm': Parameter(Types.REAL, 'Min BMI to be diagnosed with gestational diabetes'),
        'avg_mother_weight_kg': Parameter(Types.REAL, 'Average weight of mother'),
        # BEDDAYS ...
        'beddays_default': Parameter(Types.INT, 'default beddays for antenatal inpatient admission'),
        'beddays_postabortion': Parameter(Types.INT, ' beddays following abortion'),
        'beddays_etopic_pregnancy': Parameter(Types.INT, 'default following etopic pregnancy'),
    }

    PROPERTIES = {
        'ac_total_anc_visits_current_pregnancy': Property(Types.INT,
            'rolling total of antenatal visits this woman has attended during her pregnancy'),
        'ac_date_next_contact': Property(Types.DATE,
            'Date on which this woman is scheduled to return for her next ANC contact'),
        'ac_to_be_admitted': Property(Types.BOOL, 'Whether this woman requires admission following an ANC visit'),
        'ac_receiving_iron_folic_acid': Property(Types.BOOL,
            'whether this woman is receiving daily iron & folic acid supplementation'),
        'ac_receiving_bep_supplements': Property(Types.BOOL,
            'whether this woman is receiving daily balanced energy and protein supplementation'),
        'ac_receiving_calcium_supplements': Property(Types.BOOL,
            'whether this woman is receiving daily calcium supplementation'),
        'ac_gest_htn_on_treatment': Property(Types.BOOL,
            'Whether this woman has been initiated on treatment for gestational hypertension'),
        'ac_gest_diab_on_treatment': Property(Types.CATEGORICAL,
            'Treatment this woman is receiving for gestational diabetes',
                                              categories=['none', 'diet_exercise', 'orals', 'insulin']),
        'ac_ectopic_pregnancy_treated': Property(Types.BOOL,
            'Whether this woman has received treatment for an ectopic pregnancy'),
        'ac_received_post_abortion_care': Property(Types.BOOL,
            'bitset list of interventions delivered to a woman undergoing post abortion care'),
        'ac_received_abx_for_prom': Property(Types.BOOL,
            'Whether this woman has received antibiotics as treatment for premature rupture of membranes'),
        'ac_mag_sulph_treatment': Property(Types.BOOL,
            'Whether this woman has received magnesium sulphate for treatment of severe pre-eclampsia/eclampsia'),
        'ac_iv_anti_htn_treatment': Property(Types.BOOL,
            'Whether this woman has received intravenous antihypertensive drugs for treatment of severe hypertension'),
        'ac_admitted_for_immediate_delivery': Property(Types.CATEGORICAL, 'Admission type for women needing urgent '
                                                                          'delivery in the antenatal period',
                                                       categories=['none', 'induction_now', 'induction_future',
                                                                   'caesarean_now', 'caesarean_future', 'avd_now']),
    }

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        parameter_dataframe = read_csv_files(resourcefilepath / 'ResourceFile_AntenatalCare',
                                            files='parameter_values')
        self.load_parameters_from_dataframe(parameter_dataframe)

    def initialise_population(self, population):
        df = population.props
        for col, value in _PROPERTY_DEFAULTS.items():
            df.loc[df.is_alive, col] = value

    def get_and_store_pregnancy_item_codes(self):
        """
        This function defines the required consumables for each intervention delivered during this module and stores
        them in a module level dictionary called within HSIs
        """
        ic = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        c, shared_consumables = maternal_consumables(ic)

        # n.b. for the items marked 'dose changes at run time' the quantity is scaled by the length of pregnancy
        self.item_codes_preg_consumables.update({
            **shared_consumables,
            'ectopic_pregnancy_core': {ic('Halothane (fluothane)_250ml_CMST'): 100},
            'ectopic_pregnancy_optional': {
                ic('Scalpel blade size 22 (individually wrapped)_100_CMST'): 1, c.saline: 2000, c.paracetamol: 8000,
                c.pethidine: 6, ic('Suture pack'): 1, c.gauze: 30, c.cannula: 1, c.giving_set: 1, c.gloves: 1},
            'post_abortion_care_core': {ic('Misoprostol, tablet, 200 mcg'): 600},
            'post_abortion_care_optional': {c.cbc: 1, c.tube: 1, c.paracetamol: 8000, c.gauze: 30, c.cannula: 1,
                                            c.giving_set: 1, c.gloves: 1},
            'post_abortion_care_sepsis_core': {c.benzathine: 8, c.gentamycin: 6},
            'post_abortion_care_sepsis_optional': {c.saline: 2000, c.cannula: 1, c.giving_set: 1, c.gloves: 1,
                                                   c.oxygen: 23_040},
            'post_abortion_care_shock': {c.saline: 2000, c.oxygen: 23_040},
            'post_abortion_care_shock_optional': {c.cannula: 1, c.giving_set: 1, c.gloves: 1},
            'urine_dipstick': {ic('Urine analysis'): 1},
            'balanced_energy_protein': {ic('Dietary supplements (country-specific)'): 1},  # dose changes at run time
            'itn': {ic('Insecticide-treated net'): 1},
            'calcium': {ic('Calcium, tablet, 600 mg'): 1},
            'albendazole': {ic('Albendazole 200mg_1000_CMST'): 400},
            'hep_b_test': {ic('Hepatitis B test kit-Dertemine_100 tests_CMST'): 1},
            'syphilis_test': {ic('Test, Rapid plasma reagin (RPR)'): 1},
            'syphilis_treatment': {c.benzathine: 1},
            'gdm_test': {ic('Blood glucose level test'): 1},
            'oral_diabetic_treatment': {ic('Glibenclamide 5mg_1000_CMST'): 1},  # dose changes at run time
            'insulin_treatment': {ic('Insulin soluble 100 IU/ml, 10ml_each_CMST'): 1},  # dose changes at run time
        })

    def scaled_consumables(self, key, multiplier):
        """Returns the consumables stored under `key` with each quantity multiplied by `multiplier` (used for
        consumables whose dose depends on the remaining length of pregnancy)"""
        return {k: v * multiplier for (k, v) in self.item_codes_preg_consumables[key].items()}

    def initialise_simulation(self, sim):

        # We call the following function to store the required consumables for the simulation run within the appropriate
        # dictionary
        self.get_and_store_pregnancy_item_codes()

        # set up anc counter
        self.anc_counter = dict.fromkeys(range(1, 9), 0)

        # Schedule logging event
        sim.schedule_event(CareOfWomenDuringPregnancyLoggingEvent(self), sim.date + DateOffset(days=364))

        # For the first period (2010-2015) we use the first value in each list as a parameter
        pregnancy_helper_functions.update_current_parameter_dictionary(self, list_position=0)

        # ==================================== REGISTERING DX_TESTS =================================================
        # Next we register the relevant dx_tests used within this module: measurement of blood pressure used in ANC
        # screening to detect hypertension in pregnancy; a urine dipstick which is used to measuring the presence and
        # amount of protein in a woman's urine, proteinuria being indicative of pre-eclampsia/eclampsia; point of care
        # haemoglobin testing used in ANC to detect anaemia (all-severity); laboratory based full blood count testing
        # used in hospitals to determine severity of anaemia via Hb levels; point of care glucose testing used in ANC to
        # detect hyperglycemia, associated with gestational diabetes and point of care testing for syphilis.
        # (name of test: property, target categories, suffix of the sensitivity/specificity parameters)
        params = self.current_parameters
        self.sim.modules['HealthSystem'].dx_manager.register_dx_test(**{
            name: DxTest(property=prop, target_categories=categories, sensitivity=params[f'sensitivity_{suffix}'],
                         specificity=params[f'specificity_{suffix}'])
            for name, prop, categories, suffix in (
                ('blood_pressure_measurement', 'ps_htn_disorders',
                 ['gest_htn', 'mild_pre_eclamp', 'severe_gest_htn', 'severe_pre_eclamp', 'eclampsia'], 'bp_monitoring'),
                ('urine_dipstick_protein', 'ps_htn_disorders', ['mild_pre_eclamp', 'severe_pre_eclamp', 'eclampsia'],
                 'urine_protein_1_plus'),
                ('point_of_care_hb_test', 'ps_anaemia_in_pregnancy', ['mild', 'moderate', 'severe'], 'poc_hb_test'),
                ('full_blood_count_hb', 'ps_anaemia_in_pregnancy', ['mild', 'moderate', 'severe'], 'fbc_hb_test'),
                ('blood_test_glucose', 'ps_gest_diab', ['uncontrolled'], 'blood_test_glucose'),
                ('blood_test_syphilis', 'ps_syphilis', None, 'blood_test_syphilis'))})

        if 'Hiv' not in self.sim.modules:
            logger.debug(key='message', data='HIV module is not registered in this simulation run and therefore HIV '
                                             'testing will not happen in antenatal care')

    def care_of_women_in_pregnancy_property_reset(self, id_or_index):
        """
        This function is called following birth/pregnancy loss to reset the variables stored in this module. This
        prevents women experiencing the effects of these properties in future pregnancies
        :param id_or_index: individual id OR set of indexes to change the properties
        :return:
        """
        df = self.sim.population.props
        for col, value in _PROPERTY_DEFAULTS.items():
            df.loc[id_or_index, col] = value

    def on_birth(self, mother_id, child_id):
        df = self.sim.population.props
        for col, value in _PROPERTY_DEFAULTS.items():
            df.at[child_id, col] = value

    def further_on_birth_care_of_women_in_pregnancy(self, mother_id):
        """
        This function is called by the on_birth function of NewbornOutcomes module following a live birth or the Labour
         module following an intrapartum stillbirth . This function contains additional code related to the antenatal
         care module that should be ran following all births/late stillbirths - this is to ensure each modules
         (pregnancy,antenatal care, labour, newborn, postnatal) on_birth code is ran in the correct sequence
        :param mother_id: mothers individual id
        """
        df = self.sim.population.props
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info
        max_anc_visits = self.parameters['max_anc_visits']

        if df.at[mother_id, 'is_alive']:
            anc_count = df.at[mother_id, "ac_total_anc_visits_current_pregnancy"]

            #  run a check at birth to make sure no women exceed max no. visits
            if anc_count > max_anc_visits + 1:
                logger.info(key='error', data=f'Mother {mother_id} attended >8 ANC visits during her pregnancy')

            self.sim.modules['PregnancySupervisor'].mnh_outcome_counter[
                'anc8+' if anc_count > max_anc_visits else f'anc{anc_count}'] += 1

            # We log the gestational age at first ANC
            ga_anc_one = float(mni[mother_id]['ga_anc_one']) if 'ga_anc_one' in mni[mother_id] else 0.0
            logger.info(key='ga_at_anc1', data={'person_id': mother_id, 'ga_anc_one': ga_anc_one},
                        description='A dictionary containing the number of ANC visits each woman has on birth')

    def on_hsi_alert(self, person_id, treatment_id):
        logger.debug(key='message', data=f'This is CareOfWomenDuringPregnancy, being alerted about a health system '
                                         f'interaction person {person_id} for: {treatment_id}')

    #  ================================ ADDITIONAL ANTENATAL HELPER FUNCTIONS =========================================
    def get_approx_days_of_pregnancy(self, person_id):
        """
        This function calculates the approximate number of days remaining in a woman's pregnancy - assuming all
         pregnancies go to full term (40 weeks gestational age)
        :param person_id: Mothers individual id
        :return: Approximate number of days left in a term pregnancy
        """
        df = self.sim.population.props

        approx_days = (40 - df.at[person_id, 'ps_gestational_age_in_weeks']) * 7

        # Ensure only a positive number of days is returned
        if approx_days <= 1:
            approx_days = 7

        return round(approx_days)

    def determine_gestational_age_for_next_contact(self, person_id):
        """
        This function is called by each of the ANC HSIs to determine the number of weeks before a woman is required to
        return for her next ANC contact in the schedule
        :param person_id: individual_id
        """
        ga = self.sim.population.props.at[person_id, 'ps_gestational_age_in_weeks']
        params = self.current_parameters

        # The recommended ANC schedule (gestational age in weeks at which it is recommended women attend) is
        # ANC1 - 12wks, ANC2 - 20wks, ANC3 - 26wks, ANC4 - 30wks, ANC5 - 34wks, ANC6 - 36wks, ANC7 - 38wks,
        # ANC8 - 40 wks

        # Using a woman's gestational age at the time of her current visit, we calculate how many weeks in the future
        # until she should return for her next visit in the schedule (the first visit in the schedule recommended at a
        # gestational age greater than her current gestational age)
        for visit in range(2, 9):
            if ga < params[f'anc_gestational_age_weeks_anc{visit}']:
                return params[f'anc_gestational_age_weeks_anc{visit}']

        # We schedule women who present very late for ANC to return in two weeks
        if params['anc_gestational_age_weeks_late_anc'] > ga:
            return params['anc_gestational_age_weeks_late_anc']

        # Return a gestation beyond the normal length of pregnancy. This wont be used for scheduling because women
        # arent scheduled ANC past 42 weeks (see next function)
        return params['gestational_age_weeks_upper_bound']

    def antenatal_care_scheduler(self, individual_id, visit_to_be_scheduled, recommended_gestation_next_anc):
        """
        This function is responsible for scheduling a woman's next ANC contact in the schedule if she chooses to seek
        care again.  It is called by each of the ANC HSIs.
        :param individual_id: individual_id
        :param visit_to_be_scheduled: Number if next visit in the schedule (2-8)
        :param recommended_gestation_next_anc: Gestational age in weeks a woman should be for the next visit in her
        schedule
        """
        df = self.sim.population.props
        params = self.current_parameters

        # Prevent women returning to ANC at very late gestational age
        if df.at[individual_id, 'ps_gestational_age_in_weeks'] >= params['anc_gestational_age_weeks_late_anc']:
            return

        # We check that women will only be scheduled for the next ANC contact in the schedule
        if df.at[individual_id, 'ps_gestational_age_in_weeks'] > recommended_gestation_next_anc:
            logger.info(key='error', data=f'Attempted to schedule an ANC visit for mother {individual_id} at a'
                                          f' gestation lower than her current gestation')
            return

        if self.sim.modules['PregnancySupervisor'].current_parameters['anc_service_structure'] == 8:
            visit = _ANC_CONTACTS[visit_to_be_scheduled](self, person_id=individual_id)
        else:
            visit = HSI_CareOfWomenDuringPregnancy_FocusedANCVisit(self, person_id=individual_id,
                                                                   visit_number=visit_to_be_scheduled)

        # If this woman has attended less than 4 visits, and is predicted to attend > 4 (as determined via the
        # PregnancySupervisor module when ANC1 is scheduled) her subsequent ANC appointment is automatically
        # scheduled. We store the date of her next visit and use this date as part of a check when the ANC HSIs run
        if ((visit_to_be_scheduled <= params['anc_consistency_threshold']) and df.at[individual_id, 'ps_anc4']) or (
            (((visit_to_be_scheduled < params['anc_consistency_threshold']) and not df.at[individual_id, 'ps_anc4']) or
             (visit_to_be_scheduled > params['anc_consistency_threshold'])) and
                self.rng.random_sample() < params[f'prob_seek_anc{visit_to_be_scheduled}']):
            self.schedule_anc_visit(visit, individual_id, recommended_gestation_next_anc, 'ac_date_next_contact')

    def schedule_anc_visit(self, visit, individual_id, recommended_gestation_next_anc, date_property):
        """Schedules the ANC HSI `visit` for the date on which the woman will reach the recommended gestational age for
        her next visit, storing that date in the property `date_property`"""
        # We subtract this woman's current gestational age from the recommended gestational age for the next contact
        # and use this value as the number of weeks until she is required to return for her next ANC
        ga = self.sim.population.props.at[individual_id, 'ps_gestational_age_in_weeks']
        visit_date = self.sim.date + DateOffset(weeks=int(recommended_gestation_next_anc - ga))
        _schedule_hsi(self.sim, visit, 7, topen=visit_date)
        self.sim.population.props.at[individual_id, date_property] = visit_date

    def schedule_admission(self, individual_id):
        """
        This function is called within each of the ANC HSIs for women who require admission due to a complication
        detected during ANC
        :param individual_id: individual_id
        """
        df = self.sim.population.props

        # Check correct women have been sent for admission
        if not df.at[individual_id, 'ac_to_be_admitted']:
            logger.info(key='error', data=f'Mother {individual_id} was scheduled for admission despite not requiring'
                                          f' it')
            return

        logger.info(key='anc_interventions', data={'mother': individual_id, 'intervention': 'admission'})

        # Schedule the appropriate event
        _schedule_hsi(self.sim, HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(
            self.sim.modules['CareOfWomenDuringPregnancy'], person_id=individual_id), 1)

        # Reset the variable to prevent future scheduling errors
        df.at[individual_id, 'ac_to_be_admitted'] = False

    def call_if_maternal_emergency_assessment_cant_run(self, hsi_event):
        """
        This function is called if HSI_CareOfWomenDuringPregnancy_MaternalEmergencyAssessment is unable to run to ensure
         women still experience risk of death associated with the complication they had sought treatment for (as risk of
        death is applied following treatment within the HSI)
        :param hsi_event: HSI event in which the function has been called:
        """
        df = self.sim.population.props
        individual_id = hsi_event.target

        if df.at[individual_id, 'is_pregnant'] and not df.at[individual_id, 'la_currently_in_labour']:
            logger.debug(key='message', data=f'HSI_CareOfWomenDuringPregnancy_MaternalEmergencyAssessment: did not'
                                             f' run for person {individual_id}')

            self.sim.modules['PregnancySupervisor'].apply_risk_of_death_from_monthly_complications(individual_id)

    # ================================= INTERVENTIONS DELIVERED DURING ANC ============================================
    # The following functions contain the interventions that are delivered as part of routine ANC contacts. Functions
    # are called from within the ANC HSIs. Which interventions are called depends on the mothers gestation and the
    # number of visits she has attended at the time each HSI runs (see ANC HSIs)

    def check_intervention_should_run_and_update_mni(self, person_id, int_1, int2):
        """
        This function is called to check if specific interventions within the ANC matrix should run for an individual.
        If the individual has received the intervention the appropriate amount of times per pregnancy then the
        intervention wont run again
        :param person_id: individual id
        :param int_1: first intervention (i.e. first tetanus vaccine)
        :param int2: second intervention (i.e. second tetanus vaccine)
        :return BOOL (should the intervention be delivered)
        """
        anc_ints = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info[person_id]['anc_ints']

        # If both of the interventions have been delivered, return false to prevent the intervention being delivered
        # again
        if int2 in anc_ints:
            return False

        # Otherwise store the first intervention (or the second, if the first has already been given) within the mni and
        # return True so the intervention is delivered
        anc_ints.append(int2 if int_1 in anc_ints else int_1)
        return True

    def screening_interventions_delivered_at_every_contact(self, hsi_event):
        """
        This function contains the screening interventions which are delivered at every ANC contact regardless of the
        woman's gestational age and include blood pressure measurement and urine dipstick testing
        :param hsi_event: HSI event in which the function has been called:
        """
        person_id = hsi_event.target
        df = self.sim.population.props
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info

        proteinuria_diagnosed = self.intervention_deliverable(
            hsi_event, 'urine_dipstick', quality='prob_intervention_delivered_urine_ds', equipment={'Urine dip Stick'},
            cons='urine_dipstick', dx_test='urine_dipstick_protein')

        hypertension_diagnosed = self.intervention_deliverable(
            hsi_event, 'bp_measurement', quality='prob_intervention_delivered_bp', equipment={'Sphygmomanometer'},
            dx_test='blood_pressure_measurement')

        if hypertension_diagnosed and not df.at[person_id, 'ac_gest_htn_on_treatment'] and \
            (df.at[person_id, 'ps_htn_disorders'] != 'none') and pd.isnull(mni[person_id]['hypertension_onset']):

            # We store date of onset to calculate dalys- only women who are aware of diagnosis experience DALYs
            # (see daly weight for hypertension)
            pregnancy_helper_functions.store_dalys_in_mni(person_id, mni, 'hypertension_onset', self.sim.date)

        # If either high blood pressure or proteinuria are detected (or both) we assume this woman needs to be admitted
        # for further treatment following this ANC contact. Only women who are not on treatment OR are determined to
        # have severe disease whilst on treatment are admitted
        if (hypertension_diagnosed or proteinuria_diagnosed) and (
            (df.at[person_id, 'ps_htn_disorders'] == 'severe_pre_eclamp') or
            (df.at[person_id, 'ps_htn_disorders'] == 'eclampsia') or
                not df.at[person_id, 'ac_gest_htn_on_treatment']):
            df.at[person_id, 'ac_to_be_admitted'] = True

        # Here we conduct screening and initiate treatment for depression as needed
        if 'Depression' in self.sim.modules:
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'depression_screen'})
            self.sim.modules['Depression'].do_on_presentation_to_care(person_id=person_id, hsi_event=hsi_event)

    def intervention_deliverable(self, hsi_event, int_name, cons=None, opt_cons=None, quality=None,
                                 hcw_avail_param=None, **kwargs):
        """Determines (via pregnancy_helper_functions.check_int_deliverable) if the intervention `int_name` can be
        delivered in an HSI. `cons`/`opt_cons` are the keys of the consumables stored in item_codes_preg_consumables
        (or dictionaries of consumables). The quality parameters used are either this module's parameter `quality` or
        the Labour module's parameter `hcw_avail_param` (with the mean competence of health care workers in hospitals).
        Other keyword arguments are passed to check_int_deliverable"""
        if quality is not None:
            kwargs['q_param'] = [self.current_parameters[quality]]
        elif hcw_avail_param is not None:
            l_params = self.sim.modules['Labour'].current_parameters
            kwargs['q_param'] = [l_params[hcw_avail_param], l_params['mean_hcw_competence_hp']]

        def lookup(consumables):
            return self.item_codes_preg_consumables[consumables] if isinstance(consumables, str) else consumables

        return pregnancy_helper_functions.check_int_deliverable(
            self, int_name=int_name, hsi_event=hsi_event, cons=lookup(cons), opt_cons=lookup(opt_cons), **kwargs)

    def iron_and_folic_acid_supplementation(self, hsi_event):
        """This function contains the intervention iron and folic acid supplementation delivered during ANC.
        :param hsi_event: HSI event in which the function has been called
        """
        df = self.sim.population.props
        person_id = hsi_event.target
        params = self.current_parameters
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info

        if not df.at[person_id, 'ac_receiving_iron_folic_acid']:

            # check consumable availability - dose is total days of pregnancy x 2 tablets
            if self.intervention_deliverable(
                    hsi_event, 'iron_folic_acid',
                    cons=self.scaled_consumables('iron_folic_acid', self.get_approx_days_of_pregnancy(person_id) * 2)):
                logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'iron_folic_acid'})

                # Importantly, only women who will be adherent to iron will experience the benefits of the
                # treatment effect
                if self.rng.random_sample() < params['prob_adherent_ifa']:
                    df.at[person_id, 'ac_receiving_iron_folic_acid'] = True

                    # Women started on IFA at this stage may already be anaemic, we here apply a probability that
                    # starting on a course of IFA will correct anaemia prior to follow up
                    if self.rng.random_sample() < params['effect_of_ifa_for_resolving_anaemia']:

                        # Store date of resolution for daly calculations
                        pregnancy_helper_functions.store_dalys_in_mni(
                            person_id, mni, f'{df.at[person_id, "ps_anaemia_in_pregnancy"]}_anaemia_resolution',
                            self.sim.date)

                        df.at[person_id, 'ps_anaemia_in_pregnancy'] = 'none'

    def balance_energy_and_protein_supplementation(self, hsi_event):
        """This function contains the intervention balance energy and protein supplementation delivered during ANC.
        :param hsi_event: HSI event in which the function has been called
        """
        df = self.sim.population.props
        person_id = hsi_event.target

        # Check the woman is not already receiving the supplements and if the consumables are available...
        if not df.at[person_id, 'ac_receiving_bep_supplements'] and self.intervention_deliverable(
                hsi_event, 'protein_supplement',
                cons=self.scaled_consumables('balanced_energy_protein', self.get_approx_days_of_pregnancy(person_id))) \
                and (df.at[person_id, 'li_bmi'] == 1):
            df.at[person_id, 'ac_receiving_bep_supplements'] = True
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'b_e_p'})

    def insecticide_treated_bed_net(self, hsi_event):
        """This function simply logs a consumable request for insecticide treated bed nets. Coverage of ITN and its
        effect is managed through the malaria module's calculation of malaria incidence.
        :param hsi_event: HSI event in which the function has been called
        """
        hsi_event.get_consumables(item_codes=self.item_codes_preg_consumables['itn'])

    def tb_screening(self, hsi_event):
        """
        This function schedules HSI_TbScreening which represents screening for TB. Screening is only scheduled if
        if the TB module is registered.
        :param hsi_event: HSI event in which the function has been called
        """
        # Currently we schedule women to the TB screening HSI in the TB module
        if 'Tb' in self.sim.modules:
            _schedule_hsi(self.sim, HSI_Tb_ScreeningAndRefer(module=self.sim.modules['Tb'], person_id=hsi_event.target),
                          1)

    def tetanus_vaccination(self, hsi_event):
        """
        This function contains the intervention tetanus vaccination. A booster dose of the vaccine is given to all women
         during ANC. Effect of vaccination is managed by the EPI module and therefore here we just capture consumables
         and number of doses
        :param hsi_event: HSI event in which the function has been called
        """
        # Define the HSI in which the vaccine is delivered
        if 'Epi' in self.sim.modules:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                HSI_TdVaccine(self.sim.modules['Epi'], person_id=hsi_event.target, suppress_footprint=True),
                priority=0, topen=self.sim.date)

    def calcium_supplementation(self, hsi_event):
        """This function contains the intervention calcium supplementation delivered during ANC.
        :param hsi_event: HSI event in which the function has been called
        """
        df = self.sim.population.props
        person_id = hsi_event.target

        # If the woman is not already receiving supplements AND has been designated as high risk for pre-eclampsia
        # (as defined by ANC guidelines) then she will receive the interventions, conditional on consumables
        if not df.at[person_id, 'ac_receiving_calcium_supplements'] and (
            (df.at[person_id, 'la_parity'] == 0) or (df.at[person_id, 'la_parity'] > 4)) and \
            self.intervention_deliverable(
                hsi_event, 'calcium_supplement',
                cons=self.scaled_consumables('calcium', self.get_approx_days_of_pregnancy(person_id) * 3)):
            df.at[person_id, 'ac_receiving_calcium_supplements'] = True
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'calcium'})

    def point_of_care_hb_testing(self, hsi_event):
        """
        This function contains the intervention point of care haemoglobin testing provided to women during ANC1/ANC6
        to detect anaemia during pregnancy
        :param hsi_event: HSI event in which the function has been called
        """
        person_id = hsi_event.target

        # If this woman has already had her Hb checked twice during pregnancy she will not receive another Hb test
        if not self.check_intervention_should_run_and_update_mni(person_id, 'hb_1', 'hb_2'):
            return

        logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'hb_screen'})

        if self.intervention_deliverable(hsi_event, 'hb_test', 'hb_test', 'blood_test_equipment',
                                         dx_test='point_of_care_hb_test'):
            self.sim.population.props.at[person_id, 'ac_to_be_admitted'] = True

    def albendazole_administration(self, hsi_event):
        """
        This function contains the intervention albendazole administration (de-worming) and is provided to women during
         ANC
        :param hsi_event: HSI event in which the function has been called
        """
        person_id = hsi_event.target
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info

        # If this woman has already had deworming the intervention is not delivered again
        if 'albend' in mni[person_id]['anc_ints']:
            return

        mni[person_id]['anc_ints'].append('albend')

        # We run this function to store the associated consumables with albendazole administration. This
        # intervention has no effect in the model due to limited evidence. If the consumables are available and the HCW
        # will provide the tablets, the intervention is given
        if hsi_event.get_consumables(item_codes=self.item_codes_preg_consumables['albendazole']):
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'albendazole'})

    def hep_b_testing(self, hsi_event):
        """
        This function contains the intervention Hepatitis B testing and is provided to women during ANC. As Hepatitis
        B is not modelled currently this intervention just maps consumables used during ANC
        :param hsi_event: HSI event in which the function has been called
        """
        person_id = hsi_event.target
        cons = self.item_codes_preg_consumables

        # If this woman has already been tested for hep b twice in her pregnancy the intervention will not run
        if not self.check_intervention_should_run_and_update_mni(person_id, 'hep_b_1', 'hep_b_2'):
            return

        # This intervention is a placeholder prior to the Hepatitis B module being coded. We log all the consumables
        # required but we only condition the event test happening on the availability of the test itself
        if hsi_event.get_consumables(item_codes=cons['hep_b_test'], optional_item_codes=cons['blood_test_equipment']):
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'hep_b'})

    def syphilis_screening_and_treatment(self, hsi_event):
        """
        This function contains the intervention Syphilis testing and is provided to women during ANC. As Syphilis is
        not modelled currently this intervention just maps consumables used during ANC
        :param hsi_event: HSI event in which the function has been called
        """
        person_id = hsi_event.target

        # If this woman has already been screened twice for syphilis then the intervention will not run
        if not self.check_intervention_should_run_and_update_mni(person_id, 'syph_1', 'syph_2'):
            return

        if self.intervention_deliverable(hsi_event, 'syphilis_test', 'syphilis_test', 'blood_test_equipment',
                                         quality='prob_intervention_delivered_syph_test',
                                         dx_test='blood_test_syphilis') and \
           self.intervention_deliverable(hsi_event, 'syphilis_treatment', 'syphilis_treatment', 'blood_test_equipment'):

            # We assume that treatment is 100% effective at curing infection
            self.sim.population.props.at[person_id, 'ps_syphilis'] = False
            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'syphilis_treat'})

    def hiv_testing(self, hsi_event):
        """
        This function contains the scheduling for HIV testing and is provided to women during ANC.
        :param hsi_event: HSI event in which the function has been called
        """
        person_id = hsi_event.target
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info

        # If she has already been tested for HIV she will not be tested again during ANC
        if 'hiv' in mni[person_id]['anc_ints']:
            return

        if 'Hiv' in self.sim.modules:
            # The decision of whether the woman gets a test is determined by the Hiv module
            if self.sim.modules['Hiv'].decide_whether_hiv_test_for_mother(
                    person_id, referred_from="care_of_women_during_pregnancy"):
                mni[person_id]['anc_ints'].append('hiv')

            logger.info(key='anc_interventions', data={'mother': person_id, 'intervention': 'hiv_screen'})

    def iptp_administration(self, hsi_event):
        """
        This function schedules HSI_MalariaIPTp for women who should receive IPTp during pregnancy (if the malaria
        module is registered)
        :param hsi_event: HSI event in which the function has been called
        """
        # If the Malaria module is registered women are scheduled to receive IPTp via this HSI event
        if 'Malaria' in self.sim.modules:
            self.sim.modules['HealthSystem'].schedule_hsi_event(
                HSI_MalariaIPTp(person_id=hsi_event.target,
                                module=self.sim.modules['Malaria']), topen=self.sim.date, tclose=None, priority=0)

    def gdm_screening(self, hsi_event):
        """This function contains intervention of gestational diabetes screening during ANC. Screening is only conducted
         on women with pre-specified risk factors for the disease.
        :param hsi_event: HSI event in which the function has been called
        """
        df = self.sim.population.props
        person_id = hsi_event.target
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info

        # Women already screened will not be screened again
        if 'gdm_screen' in mni[person_id]['anc_ints']:
            return

        # We check if this woman has any of the key risk factors, if so they are sent for additional blood tests
        if (df.at[person_id, 'li_bmi'] >= self.current_parameters['bmi_min_gdm'] or
            df.at[person_id, 'ps_prev_gest_diab'] or df.at[person_id, 'ps_prev_stillbirth']) and \
            self.intervention_deliverable(hsi_event, 'gdm_test', 'gdm_test', 'blood_test_equipment',
                                          quality='prob_intervention_delivered_gdm_test', dx_test='blood_test_glucose',
                                          equipment={'Glucometer'}) and \
                df.at[person_id, 'ac_gest_diab_on_treatment'] == 'none':

            # Store onset after diagnosis as daly weight is tied to diagnosis
            pregnancy_helper_functions.store_dalys_in_mni(person_id, mni, 'gest_diab_onset', self.sim.date)
            df.at[person_id, 'ac_to_be_admitted'] = True

    def interventions_delivered_each_visit_from_anc2(self, hsi_event):
        """This function contains a collection of interventions that are delivered to women every time they attend ANC
        from ANC visit 2
        :param hsi_event: HSI event in which the function has been called
        """
        self.screening_interventions_delivered_at_every_contact(hsi_event=hsi_event)
        self.iron_and_folic_acid_supplementation(hsi_event=hsi_event)
        self.balance_energy_and_protein_supplementation(hsi_event=hsi_event)
        self.calcium_supplementation(hsi_event=hsi_event)

    def check_anc1_can_run(self, individual_id, gest_age_next_contact):
        """
        This function is called by the first ANC contact and runs a series of checks to determine if the HSI should run
        on the date it has been scheduled for
        :param individual_id: individual id
        :param gest_age_next_contact: gestational age, in weeks, this woman is due to return for her next ANC
        :returns True/False as to whether the event can run
        """
        df = self.sim.population.props
        mother = get_person_properties(df, individual_id, ['is_alive', 'is_pregnant', 'la_currently_in_labour'])

        # Calculate the difference between the current date and when anc1 was scheduled for this woman at the start of
        # pregnancy
        date_difference = self.sim.date - df.at[individual_id, 'ps_date_of_anc1']

        # Only women who are alive, still pregnant and not in labour can attend ANC1
        if not mother.is_alive or not mother.is_pregnant or mother.la_currently_in_labour:
            return False

        # Here we block the event from running for previously scheduled ANC1 HSIs for women who have lost a pregnancy
        # and become pregnant again
        if (
            (date_difference > pd.to_timedelta(7, unit='D')) or
            (df.at[individual_id, 'ac_total_anc_visits_current_pregnancy'] > 0) or
            (df.at[individual_id, 'ps_gestational_age_in_weeks'] < 7)
             ):
            return False

        # If the woman is an inpatient when ANC1 is scheduled, she will try and return at the next appropriate
        # gestational age
        if df.at[individual_id, 'hs_is_inpatient']:

            # We assume that she will return for her first appointment at the next gestation in the schedule
            logger.debug(key='message', data=f'mother {individual_id} is scheduled to attend ANC today but is '
                                             f'currently an inpatient- she will be scheduled to arrive at her next '
                                             f'visit instead no interventions will be delivered here')

            self.schedule_anc_visit(HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact(
                self, person_id=individual_id), individual_id, gest_age_next_contact, 'ps_date_of_anc1')
            return False

        return True

    def check_subsequent_anc_can_run(self, individual_id, this_visit_number, gest_age_next_contact):
        """
        This function is called by the subsequent ANC contacts and runs a series of checks to determine if the HSI
        should run on the date it has been scheduled for
        :param individual_id: individual id
        :param this_visit_number: Number of the next ANC contact in the schedule
        :param gest_age_next_contact: gestational age, in weeks, this woman is due to return for her next ANC
        :returns True/False as to whether the event can run
        """

        df = self.sim.population.props
        date_difference = self.sim.date - df.at[individual_id, 'ac_date_next_contact']
        min_ga_for_this_visit = self.current_parameters[f'anc_gestational_age_weeks_anc{this_visit_number}']

        # If women have died, are no longer pregnant, are in labour, are postnatal, are pregnant but with a gestational
        # age lower than required for this anc visit or are 'late' to attend this visit (usually for visits scheduled in
        # one pregnancy but running in a subsequent one) it will not run
        if (not df.at[individual_id, 'is_alive'] or
            not df.at[individual_id, 'is_pregnant'] or
            df.at[individual_id, 'la_currently_in_labour'] or
            df.at[individual_id, 'la_is_postpartum'] or
            (df.at[individual_id, 'ps_gestational_age_in_weeks'] < min_ga_for_this_visit) or
            (date_difference > pd.to_timedelta(7, unit='D') or
             not df.at[individual_id, 'ac_total_anc_visits_current_pregnancy'] == (this_visit_number - 1))):
            return False

        # If the woman is currently an inpatient then she will return at the next point in the contact schedule but
        # receive the care she has missed in this visit
        if df.at[individual_id, 'hs_is_inpatient']:
            self.antenatal_care_scheduler(individual_id, visit_to_be_scheduled=this_visit_number,
                                          recommended_gestation_next_anc=gest_age_next_contact)
            return False

        return True

    # =============================== INTERVENTIONS DELIVERED DURING INPATIENT CARE ===================================
    # The following functions contain code for the interventions which are called by antenatal HSIs (not including
    # routine ANC) this includes post abortion/ectopic care and antenatal inpatient care

    def full_blood_count_testing(self, hsi_event):
        """This function contains the intervention 'full blood count testing' and represents blood testing requiring a
        laboratory. It is called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare for women admitted due to
        anaemia
        :param hsi_event: HSI event in which the function has been called
        :returns: result of the FBC ['none', 'mild_mod', 'severe'] (STR)
        """
        # If the test correctly identifies a woman's anaemia we assume it correctly identifies its severity, we return a
        # none value if no anaemia was detected
        if self.intervention_deliverable(hsi_event, 'full_blood_count', opt_cons='blood_test_equipment',
                                         equipment={'Analyser, Haematology'}, dx_test='full_blood_count_hb'):
            return self.sim.population.props.at[hsi_event.target, 'ps_anaemia_in_pregnancy']
        return 'none'

    def antenatal_blood_transfusion(self, individual_id, hsi_event):
        """
        This function contains the intervention 'blood transfusion'. It is called by either
        HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare or HSI_CareOfWomenDuringPregnancy_PostAbortionCase
        Management for women requiring blood for either haemorrhage or severe anaemia.
        given iron and folic acid supplements during ANC
        :param individual_id: individual_id
        :param hsi_event: HSI event in which the function has been called
        """
        # If the woman is receiving blood due to anaemia we apply a probability that a transfusion of 2 units
        # RBCs will correct this woman's severe anaemia
        if self.intervention_deliverable(
                hsi_event, 'blood_transfusion', 'blood_transfusion', 'blood_test_equipment',
                hcw_avail_param='prob_hcw_avail_blood_tran',
                equipment=hsi_event.healthcare_system.equipment.from_pkg_names('Blood Transfusion')) and \
                self.current_parameters['treatment_effect_blood_transfusion_anaemia'] > self.rng.random_sample():
            pregnancy_helper_functions.store_dalys_in_mni(
                individual_id, self.sim.modules['PregnancySupervisor'].mother_and_newborn_info,
                'severe_anaemia_resolution', self.sim.date)
            self.sim.population.props.at[individual_id, 'ps_anaemia_in_pregnancy'] = 'none'

    def initiate_maintenance_anti_hypertensive_treatment(self, individual_id, hsi_event):
        """
        This function contains initiation of oral antihypertensive medication for women with high blood pressure. It is
        called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare for women who have been identified as having
         high blood pressure in pregnancy but are not yet receiving treatment
        :param individual_id: individual_id
        :param hsi_event: HSI event in which the function has been called
        """
        # Calculate the approximate dose for the remainder of pregnancy and check availability
        if self.intervention_deliverable(
                hsi_event, 'oral_antihypertensives',
                cons=self.scaled_consumables('oral_antihypertensives',
                                             self.get_approx_days_of_pregnancy(individual_id) * 4)):
            self.sim.population.props.at[individual_id, 'ac_gest_htn_on_treatment'] = True

    def initiate_treatment_for_severe_hypertension(self, individual_id, hsi_event):
        """
        This function contains initiation of intravenous antihypertensive medication for women with severely high blood
        pressure. It is called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare for women who have been
        admitted due to severely high blood pressure (severe gestational hypertension, severe pre-eclampsia or
        eclampsia)
        :param individual_id: individual_id
        :param hsi_event: HSI event in which the function has been called
        """
        df = self.sim.population.props

        if self.intervention_deliverable(hsi_event, 'iv_antihypertensives', 'iv_antihypertensives',
                                         'iv_drug_equipment', equipment={'Drip stand', 'Infusion pump'}):

            # We assume women treated with antihypertensives would no longer be severely hypertensive- meaning they
            # are not at risk of death from severe gestational hypertension in the PregnancySupervisor event
            if df.at[individual_id, 'ps_htn_disorders'] == 'severe_gest_htn':
                df.at[individual_id, 'ps_htn_disorders'] = 'gest_htn'

            # We dont assume antihypertensives convert severe pre-eclampsia/eclampsia to a more mild version of the
            # disease (as the disease is multi-system and hypertension is only one contributing factor to mortality) but
            # instead use this property to reduce risk of acute death from this episode of disease
            if df.at[individual_id, 'ps_htn_disorders'] in ('severe_pre_eclamp', 'eclampsia'):
                df.at[individual_id, 'ac_iv_anti_htn_treatment'] = True

    def treatment_for_severe_pre_eclampsia_or_eclampsia(self, individual_id, hsi_event):
        """
        This function contains initiation of intravenous magnesium sulphate medication for women with severely
        pre-eclampsia/eclampsia It is called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare for women who
        have been admitted with those conditions
        :param individual_id: individual_id
        :param hsi_event: HSI event in which the function has been called
        """
        if self.intervention_deliverable(hsi_event, 'mgso4', 'magnesium_sulfate', 'eclampsia_management_optional',
                                         hcw_avail_param='prob_hcw_avail_anticonvulsant',
                                         equipment={'Drip stand', 'Infusion pump'}):
            self.sim.population.props.at[individual_id, 'ac_mag_sulph_treatment'] = True

    def antibiotics_for_prom(self, individual_id, hsi_event):
        """
        This function contains initiation of antibiotics for women with who have been admitted following premature
        rupture of membranes .It is called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare
        :param individual_id: individual_id
        :param hsi_event: HSI event in which the function has been called
        """
        if self.intervention_deliverable(hsi_event, 'abx_for_prom', 'abx_for_prom', 'iv_drug_equipment',
                                         hcw_avail_param='prob_hcw_avail_iv_abx',
                                         equipment={'Drip stand', 'Infusion pump'}):
            self.sim.population.props.at[individual_id, 'ac_received_abx_for_prom'] = True

    def ectopic_pregnancy_treatment_doesnt_run(self, hsi_event):
        """
        This function is called within HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy if the event cannot
        run/the intervention cannot be delivered. This ensures that women with ectopic pregnancies that haven't ruptured
        will experience rupture and risk of death without treatment
        :param hsi_event: HSI event in which the function has been called
        """
        individual_id = hsi_event.target

        logger.debug(key='message', data='HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy: did not run')

        from tlo.methods.pregnancy_supervisor import EctopicPregnancyRuptureEvent

        # If this event cannot run we ensure all women will eventually experience rupture due to untreated ectopic
        if self.sim.population.props.at[individual_id, 'ps_ectopic_pregnancy'] == 'not_ruptured':
            self.sim.schedule_event(
                EctopicPregnancyRuptureEvent(self.sim.modules['PregnancySupervisor'], individual_id),
                self.sim.date + DateOffset(days=self.current_parameters['days_to_rupture_ectopic_untreated']))

    def calculate_beddays(self, individual_id):
        """
        This function is called by HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare to calculate the number of
        beddays required by a women following admission. This is determined according to the reason for her admission
        and her gestation
        :param individual_id: individual_id
        :return:
        """
        mother = get_person_properties(
            self.sim.population.props, individual_id,
            ['ps_antepartum_haemorrhage', 'ps_chorioamnionitis', 'ps_gestational_age_in_weeks', 'ps_placenta_praevia',
             'ps_placental_abruption', 'ps_premature_rupture_of_membranes'])

        # Women with abruption, praevia or chorioamnionitis prior to 28 weeks will not be delivered until they have
        # reached that gestation
        if ((mother.ps_placental_abruption or
             (mother.ps_placenta_praevia and (mother.ps_antepartum_haemorrhage == 'severe')) or
             mother.ps_chorioamnionitis) and
            (mother.ps_gestational_age_in_weeks < 28)):
            return int((28 * 7) - (mother.ps_gestational_age_in_weeks * 7))

        # Similarly more mild bleeding or PROM without infection occuring prior to 37 weeks will not be delivered until
        # they have reached that gestation
        if ((mother.ps_placenta_praevia and (mother.ps_antepartum_haemorrhage == 'mild_moderate')) or
              (mother.ps_premature_rupture_of_membranes and not mother.ps_chorioamnionitis)) and \
             (mother.ps_gestational_age_in_weeks < 37):
            return int((37 * 7) - (mother.ps_gestational_age_in_weeks * 7))

        return self.current_parameters['beddays_default']

    def schedule_gdm_control_event_and_follow_up(self, person_id, days_until_control_event):
        """Schedules GestationalDiabetesGlycaemicControlEvent (which determines if a woman's treatment for gestational
        diabetes will be effective in controlling her blood sugar prior to her next check up) and the outpatient
        follow-up at which her blood sugar is tested again"""
        from tlo.methods.pregnancy_supervisor import GestationalDiabetesGlycaemicControlEvent
        self.sim.schedule_event(GestationalDiabetesGlycaemicControlEvent(self.sim.modules['PregnancySupervisor'],
                                                                         person_id),
                                self.sim.date + DateOffset(days=days_until_control_event))

        _schedule_hsi(self.sim, HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes(
            self, person_id=person_id), 3,
            topen=self.sim.date + DateOffset(days=self.current_parameters['follow_up_days_gestational_diabetes']))


class _LogIfCannotRunMixin:
    """Mixin for HSIs which only log a message (and return DID_NOT_RUN_RETURN_VALUE) if they do not run or are not
    available. The message is labelled with LOG_NAME (by default, the name of the class)"""
    LOG_NAME = None
    DID_NOT_RUN_RETURN_VALUE = None

    def did_not_run(self):
        logger.debug(key='message', data=f'{self.LOG_NAME or type(self).__name__}: did not run')
        return self.DID_NOT_RUN_RETURN_VALUE

    def not_available(self):
        logger.debug(key='message', data=f'{self.LOG_NAME or type(self).__name__}: cannot not run with this '
                                         f'configuration')


class _HSI_CareOfWomenDuringPregnancy_AntenatalCareContact(_LogIfCannotRunMixin, HSI_Event,
                                                           IndividualScopeEventMixin):
    """Base class for the eight routine antenatal care contacts (ANC1-ANC8) of the ANC8 service structure. Each contact
    is scheduled for women who choose to seek additional ANC after their previous visit (ANC1 is scheduled by the
    PregnancySupervisor Event). Each contact delivers the interventions to women which are part of that visit, along
    with interventions that should be delivered according to a woman's gestational age and position in her ANC
    schedule. Finally scheduling the next ANC contact in the schedule occurs during this HSI along with admission to
    antenatal inpatient ward in the case of complications. Subclasses set VISIT_NUMBER."""

    VISIT_NUMBER = None

    def __init__(self, module, person_id):
        if type(self) is _HSI_CareOfWomenDuringPregnancy_AntenatalCareContact:
            # This is an abstract base class (NotImplementedError signals this to `tlo.analysis.hsi_events`)
            raise NotImplementedError("_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact is a base class and "
                                      "should not be instantiated directly")
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_Outpatient'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint(
            {('AntenatalFirst' if self.VISIT_NUMBER == 1 else 'ANCSubsequent'): 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        visit = self.VISIT_NUMBER

        # Calculate when this woman should return for her next visit and check this visit can run
        gest_age_next_contact = self.module.determine_gestational_age_for_next_contact(person_id)
        if visit == 1:
            can_anc_run = self.module.check_anc1_can_run(person_id, gest_age_next_contact)
        else:
            can_anc_run = self.module.check_subsequent_anc_can_run(person_id, visit, gest_age_next_contact)

        if not can_anc_run:
            # return a blank footprint as the appointment could not run as intended
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        self.module.anc_counter[visit] += 1

        # We add a visit to a rolling total of ANC visits in this pregnancy
        df.at[person_id, 'ac_total_anc_visits_current_pregnancy'] += 1

        self.deliver_interventions(person_id, df.at[person_id, 'ps_gestational_age_in_weeks'],
                                   self.module.current_parameters, gest_age_next_contact)

        # If the woman has had any complications detected during ANC she is admitted for treatment to be initiated
        if df.at[person_id, 'ac_to_be_admitted']:
            self.module.schedule_admission(person_id)

        # return nothing implies that the footprint used matches the EXPECTED_APPT_FOOTPRINT

    def deliver_interventions(self, person_id, ga, params, gest_age_next_contact):
        """Delivers the interventions of a subsequent ANC contact (ANC2-ANC8) and schedules the next contact"""
        visit = self.VISIT_NUMBER
        module = self.module

        # Add equipment used during ANC visit not directly related to interventions
        if visit == 6:
            self.add_equipment({'Weighing scale', 'Measuring tapes', 'Stethoscope, foetal, monaural, Pinard, plastic'})
        else:
            self.add_equipment(self.healthcare_system.equipment.from_pkg_names('ANC'))
        if visit in (2, 5):
            self.add_equipment({'Ultrasound, combined 2/4 pole interferential with vacuum and dual frequency 1-3MHZ',
                                'Ultrasound quality control'})

        # First we administer the interventions all women will receive at this contact regardless of gestational age
        module.interventions_delivered_each_visit_from_anc2(hsi_event=self)
        if visit == 2:
            module.tetanus_vaccination(hsi_event=self)

        if visit == 7:
            if ga < params['anc_gestational_age_weeks_anc8']:
                module.iptp_administration(hsi_event=self)
                module.antenatal_care_scheduler(person_id, visit_to_be_scheduled=8,
                                                recommended_gestation_next_anc=gest_age_next_contact)

        elif visit < 7:
            # And we schedule the next ANC appointment
            if ga < params['anc_gestational_age_weeks_anc8']:
                module.antenatal_care_scheduler(person_id, visit_to_be_scheduled=visit + 1,
                                                recommended_gestation_next_anc=gest_age_next_contact)

            # Then we administer interventions that are due to be delivered at this woman's gestational age, which may
            # be in addition to intervention delivered at this visit
            for next_visit, interventions in _ANC_INTERVENTIONS_BY_GESTATION[visit - 2:]:
                if ga < params[f'anc_gestational_age_weeks_anc{next_visit}']:
                    for intervention in interventions:
                        getattr(module, intervention)(hsi_event=self)
                    break


# Interventions delivered during ANC2-ANC6 according to a woman's gestational age: the interventions listed alongside
# the first later visit whose recommended gestational age is greater than the woman's gestational age are delivered
_ANC_INTERVENTIONS_BY_GESTATION = (
    (3, ('albendazole_administration', 'iptp_administration')),
    (4, ('iptp_administration', 'gdm_screening')),
    (5, ('iptp_administration',)),
    (6, ('iptp_administration', 'hep_b_testing', 'syphilis_screening_and_treatment')),
    (7, ('point_of_care_hb_testing',)),
    (8, ('iptp_administration',)),
)


class HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """ This is the  HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareContact which represents the first routine
    antenatal care contact (ANC1). It is scheduled by the PregnancySupervisor Event for women who choose to seek
    routine antenatal care during their pregnancy. It is recommended that this visit occur before 12 weeks gestation.
    This event delivers the interventions to women which are part of ANC1. Additionally interventions that should be
    offered in the early ANC contacts are provided to women who present to ANC1 later in their pregnancy. Scheduling
    the next ANC contact in the occurs during this HSI along with admission to antenatal inpatient ward in the
    case of complications """
    VISIT_NUMBER = 1
    LOG_NAME = 'HSI_CareOfWomenDuringPregnancy_FirstAntenatalCareVisit'

    def deliver_interventions(self, person_id, ga, params, gest_age_next_contact):
        module = self.module

        # store GA at first visit
        self.sim.modules['PregnancySupervisor'].mother_and_newborn_info[person_id]['ga_anc_one'] = ga

        # Add equipment used during first ANC visit not directly related to interventions
        self.add_equipment(self.healthcare_system.equipment.from_pkg_names('ANC'))
        self.add_equipment(
            {'Height Pole (Stadiometer)', 'MUAC tape',
             'Ultrasound, combined 2/4 pole interferential with vacuum and dual frequency 1-3MHZ',
             'Ultrasound quality control'})

        # First all women, regardless of ANC contact or gestation, undergo urine and blood pressure measurement
        # and depression screening
        module.screening_interventions_delivered_at_every_contact(hsi_event=self)

        # Next, all women attending their first ANC receive the following interventions, regardless of gestational
        # age at presentation
        module.iron_and_folic_acid_supplementation(hsi_event=self)
        module.balance_energy_and_protein_supplementation(hsi_event=self)
        module.insecticide_treated_bed_net(hsi_event=self)
        module.tb_screening(hsi_event=self)
        module.hiv_testing(hsi_event=self)
        module.hep_b_testing(hsi_event=self)
        module.syphilis_screening_and_treatment(hsi_event=self)
        module.point_of_care_hb_testing(hsi_event=self)
        module.tetanus_vaccination(hsi_event=self)

        # If the woman presents after 20 weeks she is provided interventions she has missed by presenting late
        if ga > params['anc_gestational_age_weeks_anc2'] - 1:
            self.add_equipment({'Stethoscope, foetal, monaural, Pinard, plastic'})
            module.point_of_care_hb_testing(hsi_event=self)
            module.albendazole_administration(hsi_event=self)
            module.iptp_administration(hsi_event=self)
            module.calcium_supplementation(hsi_event=self)

        # Any women presenting for ANC1 after 26 week are also required to have a GDM screen
        if ga >= params['anc_gestational_age_weeks_anc3']:
            module.gdm_screening(hsi_event=self)

        # Then we determine if this woman will return for her next ANC visit
        if ga < params['anc_gestational_age_weeks_anc8']:
            module.antenatal_care_scheduler(person_id, visit_to_be_scheduled=2,
                                            recommended_gestation_next_anc=gest_age_next_contact)


class HSI_CareOfWomenDuringPregnancy_SecondAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The second routine antenatal care contact (ANC2), recommended at 20 weeks gestation"""
    VISIT_NUMBER = 2
    LOG_NAME = 'HSI_CareOfWomenDuringPregnancy_SecondAntenatalCareVisit'


class HSI_CareOfWomenDuringPregnancy_ThirdAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The third routine antenatal care contact (ANC3), recommended at 26 weeks gestation"""
    VISIT_NUMBER = 3


class HSI_CareOfWomenDuringPregnancy_FourthAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The fourth routine antenatal care contact (ANC4), recommended at 30 weeks gestation"""
    VISIT_NUMBER = 4


class HSI_CareOfWomenDuringPregnancy_FifthAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The fifth routine antenatal care contact (ANC5), recommended at 34 weeks gestation"""
    VISIT_NUMBER = 5


class HSI_CareOfWomenDuringPregnancy_SixthAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The sixth routine antenatal care contact (ANC6), recommended at 36 weeks gestation"""
    VISIT_NUMBER = 6

    def not_available(self):
        # (message kept identical to that of the original implementation of this event)
        logger.debug(key='message', data='HSI_CareOfWomenDuringPregnancy_SixthAntenatalCareContact: cannot not run '
                                         'withthis configuration')


class HSI_CareOfWomenDuringPregnancy_SeventhAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The seventh routine antenatal care contact (ANC7), recommended at 38 weeks gestation"""
    VISIT_NUMBER = 7


class HSI_CareOfWomenDuringPregnancy_EighthAntenatalCareContact(_HSI_CareOfWomenDuringPregnancy_AntenatalCareContact):
    """The eighth routine antenatal care contact (ANC8), recommended at 40 weeks gestation"""
    VISIT_NUMBER = 8


_ANC_CONTACTS = {cls.VISIT_NUMBER: cls for cls in _HSI_CareOfWomenDuringPregnancy_AntenatalCareContact.__subclasses__()}


class HSI_CareOfWomenDuringPregnancy_FocusedANCVisit(HSI_Event, IndividualScopeEventMixin):
    """
     This is HSI_CareOfWomenDuringPregnancy_FocusedANCVisit which is scheduled by the PregnancySupervisor if the
     parameter 'anc_service_structure' == 4. This HSI replicates the ANC service structured used within Malawi prior
     to 2016. We use this HSI to replicate the Focused ANC service structure (4 visits at approx 16, 22, 30, 36 weeks)
     within some analyses as the scheduled of interventions per visit is different from the ANC8 structure. This event
     represents all four ANC visits.
     """
    def __init__(self, module, person_id, visit_number):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.visit_number = visit_number

        self.TREATMENT_ID = 'AntenatalCare_Outpatient'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({('AntenatalFirst' if (self.visit_number == 1)
                                                                  else 'ANCSubsequent'): 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        mother = get_person_properties(df, person_id, ['ps_gestational_age_in_weeks'])
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info
        params = self.module.parameters

        # First we determine at what point in this woman's pregnancy should she return for another visit (the first
        # visit in the focused ANC schedule recommended at a gestational age greater than her current gestational age)
        recommended_gestation_next_anc = next(
            (params[f'focused_anc_gestational_age_weeks_visit{visit}'] for visit in (2, 3, 4)
             if mother.ps_gestational_age_in_weeks < params[f'focused_anc_gestational_age_weeks_visit{visit}']),
            params['gestational_age_weeks_upper_bound'])

        # We calculate the difference between today's date and the date this event should run
        date_property = 'ps_date_of_anc1' if self.visit_number == 1 else 'ac_date_next_contact'
        date_difference = self.sim.date - df.at[person_id, date_property]

        # Only women who are alive, still pregnant, not in labour, less than a week 'over due' for the event, have
        # attended less than four visits and are greater than 7 weeks pregnant will undergo the HSI
        if (
            not df.at[person_id, 'is_alive'] or
            not df.at[person_id, 'is_pregnant'] or
            df.at[person_id, 'la_currently_in_labour'] or
            (date_difference > pd.to_timedelta(7, unit='D')) or
            (df.at[person_id, 'ac_total_anc_visits_current_pregnancy'] >= 4) or
            (df.at[person_id, 'ps_gestational_age_in_weeks'] < 7) or
            self.visit_number > 4 or
            self.visit_number != (df.at[person_id, 'ac_total_anc_visits_current_pregnancy'] + 1)
        ):
            # return blank footprint as the appointment did not run as intended.
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        # Women who are inpatients at the time the HSI should run will return at the next recommended point in
        # pregnancy
        elif df.at[person_id, 'hs_is_inpatient'] and (df.at[person_id, 'ps_gestational_age_in_weeks'] < 37):
            self.module.schedule_anc_visit(self, person_id, recommended_gestation_next_anc, date_property)

            # return blank footprint as the appointment did not run as intended.
            return self.sim.modules["HealthSystem"].get_blank_appt_footprint()

        self.module.anc_counter[self.visit_number] += 1

        # updated mni with GA at first visit
        if self.visit_number == 1:
            mni[person_id]['ga_anc_one'] = df.at[person_id, 'ps_gestational_age_in_weeks']

        # We add a visit to a rolling total of ANC visits in this pregnancy used for logging
        df.at[person_id, 'ac_total_anc_visits_current_pregnancy'] += 1

        # Next interventions are delivered according to gestational age and visit number
        self.module.screening_interventions_delivered_at_every_contact(hsi_event=self)
        self.module.iron_and_folic_acid_supplementation(hsi_event=self)
        self.module.iptp_administration(hsi_event=self)

        if self.visit_number == 1:
            self.module.tb_screening(hsi_event=self)
            self.module.hiv_testing(hsi_event=self)
            self.module.syphilis_screening_and_treatment(hsi_event=self)
            self.module.point_of_care_hb_testing(hsi_event=self)
            self.module.tetanus_vaccination(hsi_event=self)

        elif (self.visit_number == 2) or ((mother.ps_gestational_age_in_weeks > 20) and (self.visit_number == 1)):
            self.module.albendazole_administration(hsi_event=self)
            self.module.tetanus_vaccination(hsi_event=self)

        elif self.visit_number == 3 or ((mother.ps_gestational_age_in_weeks > 30) and (self.visit_number == 1)):
            self.module.point_of_care_hb_testing(hsi_event=self)

        # Following this the woman's next visit is scheduled (if she hasn't already attended 4 visits), updating the
        # visit number for the event scheduling
        if self.visit_number < 4:
            self.visit_number = self.visit_number + 1
            self.module.antenatal_care_scheduler(individual_id=person_id,
                                                 visit_to_be_scheduled=self.visit_number,
                                                 recommended_gestation_next_anc=recommended_gestation_next_anc)

        # If the woman has had any complications detected during ANC she is admitted for treatment to be initiated
        if df.at[person_id, 'ac_to_be_admitted']:
            self.module.schedule_admission(person_id)


class HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour(HSI_Event, IndividualScopeEventMixin):
    """
    This is HSI_CareOfWomenDuringPregnancy_PresentsForInductionOfLabour. It is schedule by the PregnancySupervisor Event
    for women who present to the health system for induction as their labour has progressed longer than expected.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_Inpatient'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
        self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint({'maternity_bed': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props

        # If the woman is no longer alive, pregnant is in labour or is an inpatient already then the event doesnt run
        if not df.at[person_id, 'is_alive'] or not df.at[person_id, 'is_pregnant'] or \
           df.at[person_id, 'la_currently_in_labour'] or df.at[person_id, 'hs_is_inpatient']:
            return

        # We set this admission property to show shes being admitted for induction of labour and hand her over to the
        # labour events
        df.at[person_id, 'ac_admitted_for_immediate_delivery'] = 'induction_now'
        logger.debug(key='message', data=f'Mother {person_id} will move to labour ward for '
                                         f'{df.at[person_id, "ac_admitted_for_immediate_delivery"]} today')

        self.sim.schedule_event(LabourOnsetEvent(self.sim.modules['Labour'], person_id), self.sim.date)


class HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(_LogIfCannotRunMixin, HSI_Event,
                                                                IndividualScopeEventMixin):
    """
    This is HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare. This HSI can be scheduled by any of the ANC HSIs
    for women who have been identified as having complications or by HSI_CareOfWomenDuringPregnancy_
    MaternalEmergencyAssessment or HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientFollowUp.This HSI represents the
    antenatal ward which would deliver care to women experiencing complications associated with their pregnancy
    including anaemia, hypertension, gestational diabetes, antepartum haemorrhage, premature rupture of membranes or
    chorioamnionitis. For women whom delivery is indicated as part of treatment for a complications they are scheduled
    to the LabourOnset Event
    """
    DID_NOT_RUN_RETURN_VALUE = False

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_Inpatient'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
        self.ACCEPTED_FACILITY_LEVEL = '1b'

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        params = self.module.current_parameters
        mother = get_person_properties(
            df, person_id, ['ac_date_next_contact', 'ac_gest_diab_on_treatment', 'ac_gest_htn_on_treatment',
                'ac_receiving_iron_folic_acid', 'hs_is_inpatient', 'is_alive', 'is_pregnant', 'la_currently_in_labour',
                'ps_anaemia_in_pregnancy', 'ps_antepartum_haemorrhage', 'ps_chorioamnionitis', 'ps_gest_diab',
                'ps_gestational_age_in_weeks', 'ps_htn_disorders', 'ps_placenta_praevia', 'ps_placental_abruption',
                'ps_premature_rupture_of_membranes'])
        mni = self.sim.modules['PregnancySupervisor'].mother_and_newborn_info
        ga = mother.ps_gestational_age_in_weeks

        # Define beddays, must be accessed outside of init because of parameter access
        self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint(
            {'maternity_bed': self.module.calculate_beddays(person_id)})

        if not mother.is_alive or not (mother.is_pregnant and not mother.la_currently_in_labour and
                                       not mother.hs_is_inpatient):
            return

        # store the GA at which CS will most likely be scheduled for in those for which it is indicated
        assumed_weeks_till_delivery = params['delivery_ga_weeks_cs']

        def admit_for_delivery(admission, cs_indication=None, weeks_till_delivery=None):
            """Stores what type of delivery this woman is being admitted for and (if given) the indication for
            caesarean section and the gestational age at which delivery is planned"""
            nonlocal assumed_weeks_till_delivery
            df.at[person_id, 'ac_admitted_for_immediate_delivery'] = admission
            if cs_indication is not None:
                mni[person_id]['cs_indication'] = cs_indication
            if weeks_till_delivery is not None:
                assumed_weeks_till_delivery = weeks_till_delivery

        # The event represents inpatient care delivered within the antenatal ward at a health facility. Therefore
        # it is assumed that women with a number of different complications could be sent to this HSI for treatment.

        # ================================= INITIATE TREATMENT FOR ANAEMIA ========================================
        # Women who are referred from ANC or an outpatient appointment following point of care Hb which detected
        # anaemia first have a full blood count test to determine the severity of their anaemia
        if mother.ps_anaemia_in_pregnancy != 'none':

            # This test returns one of a number of possible outcomes as seen below...
            fbc_result = self.module.full_blood_count_testing(self)
            if fbc_result not in ('none', 'mild', 'moderate', 'severe'):
                logger.info(key='error', data='FBC result error')

            if fbc_result in ('mild', 'moderate', 'severe'):
                # In the case of severe anaemia (Hb <7) this woman should receive a blood transfusion to correct her
                # anaemia
                if fbc_result == 'severe':
                    self.module.antenatal_blood_transfusion(person_id, self)

                # Women are started on daily iron and folic acid supplementation (if they are not already receiving
                # supplements) as treatment for anaemia
                if not mother.ac_receiving_iron_folic_acid:
                    self.module.iron_and_folic_acid_supplementation(self)

                # Women treated for anaemia will need follow up to ensure the treatment has been effective. Clinical
                # guidelines suggest follow up one month after treatment

                # To avoid issues with scheduling of events we assume women who are not scheduled to return to
                # routine ANC OR their next ANC appointment is more than a month away will be asked to routine for
                # follow up
                if (pd.isnull(mother.ac_date_next_contact) or
                    ((mother.ac_date_next_contact - self.sim.date) >
                     pd.to_timedelta(params['follow_up_days_anaemia'], unit='D'))):
                    _schedule_hsi(self.sim, HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia(
                        self.sim.modules['CareOfWomenDuringPregnancy'], person_id=person_id), 7,
                        topen=self.sim.date + DateOffset(days=params['follow_up_days_anaemia']))

        # ======================== INITIATE TREATMENT FOR GESTATIONAL DIABETES (case management) ==================
        # Women admitted with gestational diabetes are given dietary and exercise advice as first line treatment
        if (mother.ps_gest_diab == 'uncontrolled') and (mother.ac_gest_diab_on_treatment == 'none'):
            df.at[person_id, 'ac_gest_diab_on_treatment'] = 'diet_exercise'
            df.at[person_id, 'ps_gest_diab'] = 'controlled'

            # We then schedule GestationalDiabetesGlycaemicControlEvent which determines if this treatment will be
            # effective in controlling this woman's blood sugar prior to her next check up, and schedule this woman to
            # return for blood sugar testing to evaluate the effectiveness of her treatment and potentially move to
            # second line treatment
            self.module.schedule_gdm_control_event_and_follow_up(person_id, params['days_to_glycaemic_control_event'])

        # =============================== INITIATE TREATMENT FOR HYPERTENSION =====================================
        # Treatment delivered to mothers with hypertension is dependent on severity. Women admitted due to more mild
        # hypertension are started on regular oral antihypertensives therapy (reducing risk of progression to more
        # severe hypertension)
        if mother.ps_htn_disorders in ('gest_htn', 'mild_pre_eclamp') and not mother.ac_gest_htn_on_treatment:
            self.module.initiate_maintenance_anti_hypertensive_treatment(person_id, self)

        # Women with severe gestational hypertension or severe forms of pre-eclampsia are also started on routine oral
        # antihypertensives (if not already receiving- this will prevent progression once this episode of severe
        # hypertension has been rectified)
        elif mother.ps_htn_disorders in ('severe_gest_htn', 'severe_pre_eclamp', 'eclampsia'):
            if not mother.ac_gest_htn_on_treatment:
                self.module.initiate_maintenance_anti_hypertensive_treatment(person_id, self)

            # Treatment guidelines dictate that women with severe forms of pre-eclampsia should be admitted for
            # delivery to reduce risk of death and pregnancy loss. They are given intravenous magnesium sulfate which
            # reduces risk of death from eclampsia and reduces a woman's risk of progressing from severe pre-eclampsia
            # to eclampsia during the intrapartum period
            if mother.ps_htn_disorders != 'severe_gest_htn':
                self.module.treatment_for_severe_pre_eclampsia_or_eclampsia(person_id, hsi_event=self)

            # In addition, women with more severe disease are given intravenous anti hypertensives to reduce risk
            # of death
            self.module.initiate_treatment_for_severe_hypertension(person_id, self)

            # Finally the type of delivery this woman is being admitted for is stored. Mode of delivery is dependent on
            # individual case severity. We use a probability weighted random draw to determine mode of delivery here
            # (and log the indication for any caesarean deliveries)
            if mother.ps_htn_disorders != 'severe_gest_htn':
                admission = self.module.rng.choice(
                    ['induction_now', 'avd_now', 'caesarean_now'],
                    p=params['prob_delivery_modes_ec' if mother.ps_htn_disorders == 'eclampsia' else
                             'prob_delivery_modes_spe'])
                admit_for_delivery(admission, 'spe_ec' if admission in ('caesarean_now', 'caesarean_future') else None)

        # ========================= INITIATE TREATMENT FOR ANTEPARTUM HAEMORRHAGE =================================
        # Treatment delivered to mothers due to haemorrhage in the antepartum period is dependent on the underlying
        # etiology of the bleeding (in this model, whether a woman is experiencing a placental abruption or
        # placenta praevia)
        if mother.ps_antepartum_haemorrhage != 'none':
            # ---------------------- APH SECONDARY TO PLACENTAL ABRUPTION -----------------------------------------
            # Women experiencing placenta abruption at are admitted for immediate caesarean delivery due to high risk
            # of mortality/morbidity
            if mother.ps_placental_abruption and ga >= params['delivery_weeks_placental_abruption']:
                admit_for_delivery('caesarean_now', 'an_aph_pa')

            elif mother.ps_placental_abruption and ga < params['delivery_weeks_placental_abruption']:
                admit_for_delivery('caesarean_future', 'an_aph_pa', params['delivery_weeks_placental_abruption'])

            # ---------------------- APH SECONDARY TO PLACENTA PRAEVIA -----------------------------------------
            # The treatment plan for a woman with placenta praevia is dependent on both the severity of the bleed and
            # her current gestation at the time of bleeding
            if mother.ps_placenta_praevia:
                severe = mother.ps_antepartum_haemorrhage == 'severe'

                # Women experiencing severe bleeding are admitted immediately for caesarean section
                if (severe and ga >= params['delivery_weeks_placenta_praevia_severe']) or \
                   (ga >= params['delivery_weeks_placenta_praevia_mild']):
                    admit_for_delivery('caesarean_now', 'an_aph_pp')

                elif severe and (ga <= params['delivery_weeks_placenta_praevia_severe']):
                    admit_for_delivery('caesarean_future', 'an_aph_pp',
                                       params['delivery_weeks_placenta_praevia_severe'])

                elif not severe and (ga < params['delivery_weeks_placenta_praevia_mild']):
                    admit_for_delivery('caesarean_future', 'an_aph_pp', params['delivery_weeks_placenta_praevia_mild'])

            if df.at[person_id, 'ac_admitted_for_immediate_delivery'] == 'none':
                logger.info(key='error', data=f'Mother {person_id} was not admitted for delivery following APH')

        # ===================================== INITIATE TREATMENT FOR PROM =======================================
        # Treatment for women with premature rupture of membranes is dependent upon a woman's gestational age and if
        # she also has an infection of membrane surrounding the foetus (the chorion)
        if mother.ps_premature_rupture_of_membranes and not mother.ps_chorioamnionitis:
            # If the woman has PROM but no infection, she is given prophylactic antibiotics which will reduce
            # the risk of maternal and neonatal infection
            self.module.antibiotics_for_prom(person_id, self)

            # Guidelines suggest women over 34 weeks of gestation should be admitted for induction due to
            # increased risk of morbidity and mortality. Otherwise they may stay as an inpatient until their gestation
            # as increased prior to delivery
            if ga >= params['delivery_weeks_prom_no_infection']:
                admit_for_delivery('induction_now')
            elif ga < params['delivery_weeks_prom_no_infection']:
                admit_for_delivery('induction_future', weeks_till_delivery=params['delivery_weeks_prom_no_infection'])

        # ============================== INITIATE TREATMENT FOR CHORIOAMNIONITIS ==================================
        # Women with chorioamnionitis are admitted for delivery (and will receive antibiotics in the labour module)
        if mother.ps_chorioamnionitis:
            if ga >= params['delivery_weeks_chorioamnionitis']:
                admit_for_delivery('induction_now')
            elif ga <= params['delivery_weeks_chorioamnionitis']:
                admit_for_delivery('induction_future', weeks_till_delivery=params['delivery_weeks_chorioamnionitis'])

        # ======================== ADMISSION FOR DELIVERY (INDUCTION) ========================================
        # Women for whom immediate delivery is indicated are schedule to move straight to the labour model where
        # they will have the appropriate properties set and facility delivery at a hospital scheduled (mode of
        # delivery will match the recommended mode here)
        if df.at[person_id, 'ac_admitted_for_immediate_delivery'] in ('avd_now', 'induction_now', 'caesarean_now'):
            self.sim.schedule_event(LabourOnsetEvent(self.sim.modules['Labour'], person_id), self.sim.date)

        # Women who require delivery BUT are not in immediate risk of morbidity/mortality will remain as
        # inpatients until they can move to the labour model. Currently it is possible for women to go into
        # labour whilst as an inpatient - it is assumed they are delivered via the mode recommended here
        # (i.e induction/caesarean)
        elif df.at[person_id, 'ac_admitted_for_immediate_delivery'] in ('avd_future', 'caesarean_future',
                                                                        'induction_future'):

            # Here we calculate how many days this woman needs to remain on the antenatal ward before she can go
            # for delivery (assuming delivery is indicated to occur at 37 weeks) and schedule the LabourOnset event for
            # when this woman will be able to progress for delivery
            days_until_safe_for_cs = int((assumed_weeks_till_delivery * 7) - (ga * 7)) if \
                ga < assumed_weeks_till_delivery else 1
            admission_date = self.sim.date + DateOffset(days=days_until_safe_for_cs)

            logger.debug(key='message', data=f'Mother {person_id} will move to labour ward for '
                                             f'{df.at[person_id, "ac_admitted_for_immediate_delivery"]} on '
                                             f'{admission_date}')

            self.sim.schedule_event(LabourOnsetEvent(self.sim.modules['Labour'], person_id), admission_date)


class HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfAnaemia(_LogIfCannotRunMixin, HSI_Event,
                                                                            IndividualScopeEventMixin):
    """
    HSI_CareOfWomenDuringPregnancy_AntenatalManagementOfAnaemia. It is scheduled by HSI_CareOfWomenDuringPregnancy_
    AntenatalWardInpatientCare for women who have developed anaemia during pregnancy. This event manages repeat blood
    testing for women who were found to be anaemic and treated. If the woman remains anaemic she is readmitted to the
    inpatient ward for further care.
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_FollowUp'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'
        self.ALERT_OTHER_DISEASES = []

    def apply(self, person_id, squeeze_factor):
        mother = get_person_properties(self.sim.population.props, person_id,
                                       ['hs_is_inpatient', 'is_alive', 'is_pregnant', 'la_currently_in_labour'])

        if not mother.is_alive or not mother.is_pregnant:
            return

        # We only run the event if the woman is not already in labour or already admitted due to something else. The
        # health care worker performs a full blood count and if she is determined to still be anaemic she is admitted
        # for additional treatment via the inpatient event
        if not mother.la_currently_in_labour and not mother.hs_is_inpatient and \
           self.module.full_blood_count_testing(self) in ('mild', 'moderate', 'severe'):
            _schedule_hsi(self.sim, HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare(
                self.sim.modules['CareOfWomenDuringPregnancy'], person_id=person_id), 1)


class HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes(_LogIfCannotRunMixin,
                                                                                        HSI_Event,
                                                                                        IndividualScopeEventMixin):
    """
     This is HSI_CareOfWomenDuringPregnancy_AntenatalOutpatientManagementOfGestationalDiabetes. It is scheduled by
     HSI_CareOfWomenDuringPregnancy_AntenatalWardInpatientCare for women who have developed gestational diabetes during
     pregnancy. This event manages repeat blood testing for women who were found to have GDM and treated. If the woman
     remains hyperglycaemic she is moved to the next line treatment and scheduled to return for follow up.
    """
    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_FollowUp'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'Over5OPD': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1a'
        self.ALERT_OTHER_DISEASES = []

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        mother = get_person_properties(
            df, person_id, ['ac_gest_diab_on_treatment', 'hs_is_inpatient', 'is_alive', 'is_pregnant',
                'la_currently_in_labour', 'ps_gest_diab', 'ps_gestational_age_in_weeks'])

        if not mother.is_alive or not mother.is_pregnant:
            return

        # If the treatment a woman was started on has not controlled her hyperglycemia she will be started on the
        # next treatment
        if not mother.la_currently_in_labour and not mother.hs_is_inpatient and mother.ps_gest_diab != 'none' \
                and (mother.ac_gest_diab_on_treatment != 'none') and (mother.ps_gestational_age_in_weeks > 21):

            est_length_preg = self.module.get_approx_days_of_pregnancy(person_id)

            if mother.ps_gest_diab != 'uncontrolled':
                return

            # Women for whom diet and exercise was not effective in controlling hyperglycemia are started on oral
            # meds. Assume new treatment is effective in controlling blood glucose on initiation and schedule followup
            # (GestationalDiabetesGlycaemicControlEvent which determines if this new treatment will effectively control
            # blood glucose prior to next follow up)
            if mother.ac_gest_diab_on_treatment == 'diet_exercise' and self.module.intervention_deliverable(
                    self, 'gdm_treatment_orals',
                    cons=self.module.scaled_consumables('oral_diabetic_treatment', est_length_preg * 10)):
                df.at[person_id, 'ac_gest_diab_on_treatment'] = 'orals'
                df.at[person_id, 'ps_gest_diab'] = 'controlled'
                self.module.schedule_gdm_control_event_and_follow_up(person_id, 7)

            # This process is repeated for mothers for whom oral medication is not effectively controlling their
            # blood sugar- they are started on insulin. Dose is (avg.) 0.8 units per KG per day. Average weight is an
            # appoximation
            if mother.ac_gest_diab_on_treatment == 'orals':
                required_units_per_preg = self.module.current_parameters['avg_mother_weight_kg'] * (
                    0.8 * est_length_preg)
                if self.module.intervention_deliverable(
                        self, 'gdm_treatment_insulin',
                        cons=self.module.scaled_consumables('insulin_treatment',
                                                            np.ceil(required_units_per_preg/1000))):
                    df.at[person_id, 'ac_gest_diab_on_treatment'] = 'insulin'
                    df.at[person_id, 'ps_gest_diab'] = 'controlled'


class HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement(_LogIfCannotRunMixin, HSI_Event,
                                                                IndividualScopeEventMixin):
    """
    This is HSI_CareOfWomenDuringPregnancy_PostAbortionCaseManagement. It is scheduled by
    HSI_GenericEmergencyFirstApptAtFacilityLevel1 for women who have presented to hospital due to the complications of
    either induced or spontaneous abortion. This event manages interventions delivered for women who are experiencing
    either sepsis, haemorrhage or injury post-abortion.
    """
    DID_NOT_RUN_RETURN_VALUE = False

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_PostAbortion'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
        self.ACCEPTED_FACILITY_LEVEL = '1b'  # any hospital?
        self.BEDDAYS_FOOTPRINT = (  # todo: check with TC
            self.make_beddays_footprint({'maternity_bed': module.parameters['beddays_postabortion']}))

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        abortion_complications = self.sim.modules['PregnancySupervisor'].abortion_complications
        cons = self.module.item_codes_preg_consumables

        if not df.at[person_id, 'is_alive'] or not abortion_complications.has_any(
                [person_id], 'sepsis', 'haemorrhage', 'injury', 'other', first=True):
            return

        # The consumables required depend on the complications this woman is experiencing (n.b. the stored dictionaries
        # of consumables for post abortion care are updated)
        pac_cons, pac_opt_cons = cons['post_abortion_care_core'], cons['post_abortion_care_optional']
        for complication, core, optional in (
            ('sepsis', 'post_abortion_care_sepsis_core', 'post_abortion_care_sepsis_optional'),
            ('haemorrhage', 'blood_transfusion', 'iv_drug_equipment'),
            ('injury', 'post_abortion_care_shock', 'post_abortion_care_shock_optional'),
        ):
            if abortion_complications.has_any([person_id], complication, first=True):
                pac_cons.update(cons[core])
                pac_opt_cons.update(cons[optional])

        if self.module.intervention_deliverable(
                self, 'post_abortion_care_core', pac_cons, pac_opt_cons, hcw_avail_param='prob_hcw_avail_retained_prod',
                equipment={'D&C set', 'Suction Curettage machine', 'Drip stand', 'Infusion pump', 'Evacuation set'}):
            df.at[person_id, 'ac_received_post_abortion_care'] = True


class HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy(HSI_Event, IndividualScopeEventMixin):
    """
    This is HSI_CareOfWomenDuringPregnancy_TreatmentForEctopicPregnancy. It is scheduled by
    HSI_GenericEmergencyFirstApptAtFacilityLevel1 for women who have presented to hospital due to ectopic pregnancy.
    This event manages interventions delivered as part of the case management of ectopic pregnancy
    """

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)
        assert isinstance(module, CareOfWomenDuringPregnancy)

        self.TREATMENT_ID = 'AntenatalCare_PostEctopicPregnancy'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({'MajorSurg': 1})
        self.ACCEPTED_FACILITY_LEVEL = '1b'
        self.BEDDAYS_FOOTPRINT = (  # todo: check with TC
            self.make_beddays_footprint({'maternity_bed': module.parameters['beddays_etopic_pregnancy']}))

    def apply(self, person_id, squeeze_factor):
        df = self.sim.population.props
        mother = get_person_properties(df, person_id, ['is_alive', 'ps_ectopic_pregnancy'])

        if not mother.is_alive or (mother.ps_ectopic_pregnancy == 'none'):
            return

        if self.module.intervention_deliverable(self, 'ectopic_pregnancy_treatment', 'ectopic_pregnancy_core',
                                                'ectopic_pregnancy_optional', hcw_avail_param='prob_hcw_avail_surg',
                                                equipment={'Laparotomy Set'}):
            self.sim.modules['PregnancySupervisor'].mother_and_newborn_info[person_id]['delete_mni'] = True

            # For women who have sought care after they have experienced rupture we use this treatment variable to
            # reduce risk of death (women who present prior to rupture do not pass through the death event as we assume
            # rupture is on the causal pathway to death - hence no treatment property)
            if mother.ps_ectopic_pregnancy == 'ruptured':
                df.at[person_id, 'ac_ectopic_pregnancy_treated'] = True

        # However if treatment cant be delivered for women who have not yet experienced rupture (due to lack of
        # consumables) we schedule these women to arrive at the rupture event as they have not received treatment
        elif df.at[person_id, 'ps_ectopic_pregnancy'] == 'not_ruptured':
            self.module.ectopic_pregnancy_treatment_doesnt_run(self)

    def never_ran(self):
        self.module.ectopic_pregnancy_treatment_doesnt_run(self)

    not_available = never_ran

    def did_not_run(self):
        self.never_ran()
        return False


class CareOfWomenDuringPregnancyLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """This is CareOfWomenDuringPregnancyLoggingEvent. It runs yearly to capture the number of ANC visits which
    have ran (and interventions are delivered) for women during pregnancy."""

    def __init__(self, module):
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))

    def apply(self, population):
        logger.info(key='anc_visits_which_ran', data=self.module.anc_counter)
        self.module.anc_counter = dict.fromkeys(range(1, 9), 0)
