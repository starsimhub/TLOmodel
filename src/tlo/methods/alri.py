"""
Childhood Acute Lower Respiratory Infection Module

Overview
--------
Individuals are exposed to the risk of infection by a pathogen (and potentially also with a bacterial
co-infection / secondary infection) that can cause one of two types of acute lower respiratory infection (Alri)
modelled in TLO.
The disease is manifested as either pneumonia or other alri (including bronchiolitis).

During an episode (prior to recovery - either naturally or cured with treatment), symptoms are manifested
and there may be complications (e.g. local pulmonary complication: pleural effusion, empyema, lung abscess,
pneumothorax; and/or systemic complications: sepsis; and/or complications regarding oxygen exchange: hypoxaemia.
The complications are onset at the time of disease onset.

The individual may recover naturally or die. The risk of death depends on the type of disease and the presence of some
of the complications.

Health care seeking is prompted by the onset of the symptom. The individual can be treated; if successful the risk of
death is lowered and the person is "cured" (symptom resolved) some days later.
"""
from __future__ import annotations

from collections import defaultdict
from functools import partialmethod
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from tlo import DAYS_IN_YEAR, DateOffset, Module, Parameter, Property, Types, logging
from tlo.analysis.utils import get_counts_by_sex_and_age_group
from tlo.events import Event, IndividualScopeEventMixin, PopulationScopeEventMixin, RegularEvent
from tlo.lm import LinearModel, LinearModelType, Predictor
from tlo.methods import Metadata
from tlo.methods.causes import Cause
from tlo.methods.hsi_event import HSI_Event
from tlo.methods.hsi_generic_first_appts import GenericFirstAppointmentsMixin
from tlo.methods.symptommanager import Symptom
from tlo.util import random_date, read_csv_files, sample_outcome, get_person_properties

if TYPE_CHECKING:
    from tlo.methods.hsi_generic_first_appts import HSIEventScheduler
    from tlo.population import IndividualProperties

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Helper function for conversion between odds and probabilities
to_odds = lambda pr: pr / (1.0 - pr)  # noqa: E731
to_prob = lambda odds: odds / (1.0 + odds)  # noqa: E731

# Labels of the pathogens used in the descriptions of the parameters for the incidence rate by pathogen and for the
# proportion of pneumonia by pathogen (each in the order in which the parameters are declared).
_LABELS_FOR_INCIDENCE_PARAMETERS = {
    'RSV': 'RSV',
    'Rhinovirus': 'Rhinovirus',
    'HMPV': 'HMPV',
    'Parainfluenza': 'Parainfluenza 1-4',
    'Strep_pneumoniae_PCV13': 'Streptoccocus pneumoniae PCV13 serotype',
    'Strep_pneumoniae_non_PCV13': 'Streptoccocus pneumoniae non PCV13 serotype',
    'Hib': 'Haemophilus influenzae type b',
    'H.influenzae_non_type_b': 'Haemophilus influenzae non-type b',
    'Enterobacteriaceae': 'Enterobacteriaceae',
    'other_Strepto_Enterococci': 'other streptococci and Enterococci including Streptococcus pyogenes and '
                                 'Enterococcus faecium',
    'Staph_aureus': 'Staphylococcus aureus',
    'Influenza': 'Influenza type A, B, and C',
    'P.jirovecii': 'P. jirovecii',
    'other_viral_pathogens': 'other viral pathogens',
    'other_bacterial_pathogens': 'other viral pathogens',
    'other_pathogens_NoS': 'other pathogens not otherwise specified',
}
_LABELS_FOR_PROPORTION_PNEUMONIA_PARAMETERS = {
    'RSV': 'RSV',
    'Rhinovirus': 'Rhinovirus',
    'HMPV': 'HMPV',
    'Parainfluenza': 'Parainfluenza',
    'Strep_pneumoniae_PCV13': 'S. pneumoniae PCV13-type',
    'Strep_pneumoniae_non_PCV13': 'S. pneumoniae non PCV13-type',
    'Hib': 'Hib ALRI',
    'H.influenzae_non_type_b': 'H.influenzae non type-b',
    'Staph_aureus': 'S. aureus',
    'Enterobacteriaceae': 'Enterobacteriaceae',
    'other_Strepto_Enterococci': 'other Streptococci- and Enterococci',
    'Influenza': 'Influenza',
    'P.jirovecii': 'P. jirovecii',
    'other_viral_pathogens': 'other viral pathogens',
    'other_bacterial_pathogens': 'other bacterial pathogens',
    'other_pathogens_NoS': 'other pathogens NoS',
}

# ---------------------------------------------------------------------------------------------------------
#   MODULE DEFINITION
# ---------------------------------------------------------------------------------------------------------


class Alri(Module, GenericFirstAppointmentsMixin):
    """This is the disease module for Acute Lower Respiratory Infections."""

    INIT_DEPENDENCIES = {'Demography', 'Epi', 'Hiv', 'Lifestyle', 'NewbornOutcomes', 'SymptomManager', 'Wasting'}

    OPTIONAL_INIT_DEPENDENCIES = {'HealthBurden'}

    # Declare Metadata
    METADATA = {
        Metadata.DISEASE_MODULE,
        Metadata.USES_SYMPTOMMANAGER,
        Metadata.USES_HEALTHSYSTEM,
        Metadata.USES_HEALTHBURDEN,
        Metadata.REPORTS_DISEASE_NUMBERS
    }

    pathogens = {
        'viral': [
            'RSV',
            'Rhinovirus',
            'HMPV',
            'Parainfluenza',
            'Influenza',
            'other_viral_pathogens'  # <-- Coronaviruses NL63, 229E OC43 and HKU1,
            # Cytomegalovirus, Parechovirus/Enterovirus, Adenovirus, Bocavirus
        ],
        'bacterial': [
            'Strep_pneumoniae_PCV13',  # <--  risk of acquisition is affected by the pneumococcal vaccine
            'Strep_pneumoniae_non_PCV13',  # <--  risk of acquisition is not affected by the pneumococcal vaccine
            'Hib',
            'H.influenzae_non_type_b',
            'Staph_aureus',
            'Enterobacteriaceae',  # includes E. coli, Enterobacter species, and Klebsiella species
            'other_Strepto_Enterococci',  # includes Streptococcus pyogenes and Enterococcus faecium
            'other_bacterial_pathogens'
            # <-- includes Bordetella pertussis, Chlamydophila pneumoniae,
            # Legionella species, Mycoplasma pneumoniae, Moraxella catarrhalis, Non-fermenting gram-negative
            # rods (Acinetobacter species and Pseudomonas species), Neisseria meningitidis
        ],
        'fungal/other': [
            'P.jirovecii',
            'other_pathogens_NoS'
        ]
    }

    # Make set of all pathogens combined:
    all_pathogens = sorted(set(chain.from_iterable(pathogens.values())))

    # Declare Causes of Death and Causes of Disability
    CAUSES_OF_DEATH = {
        f"ALRI_{path}": Cause(gbd_causes={'Lower respiratory infections'}, label='Lower respiratory infections')
        for path in all_pathogens
    }
    CAUSES_OF_DISABILITY = {
        f"ALRI_{path}": Cause(gbd_causes={'Lower respiratory infections'}, label='Lower respiratory infections')
        for path in all_pathogens
    }

    # Declare the disease types:
    disease_types = sorted({'pneumonia', 'other_alri'})

    classifications = sorted({
        'danger_signs_pneumonia', 'fast_breathing_pneumonia', 'chest_indrawing_pneumonia', 'cough_or_cold'
    })

    all_symptoms = sorted({
        'cough', 'difficult_breathing', 'cyanosis', 'fever', 'tachypnoea', 'chest_indrawing', 'danger_signs'
    })

    # Declare the Alri complications:
    complications = sorted({'pneumothorax', 'pleural_effusion', 'empyema', 'lung_abscess', 'sepsis', 'hypoxaemia'})
    _complication_cols = [f"ri_complication_{c}" for c in complications]

    # Values of the properties (other than those for the complications and 'ri_end_of_current_episode') for a person
    # without a current episode
    _no_episode_values = {
        'ri_current_infection_status': False, 'ri_primary_pathogen': np.nan, 'ri_secondary_bacterial_pathogen': np.nan,
        'ri_disease_type': np.nan, 'ri_SpO2_level': '>=93%', 'ri_on_treatment': False,
        'ri_start_of_current_episode': pd.NaT, 'ri_scheduled_recovery_date': pd.NaT, 'ri_scheduled_death_date': pd.NaT}

    # Declare the antibiotics that can be used
    antibiotics = sorted({
        'Amoxicillin_tablet_or_suspension_3days',
        'Amoxicillin_tablet_or_suspension_5days',
        'Amoxicillin_tablet_or_suspension_7days',
        '1st_line_IV_antibiotics',
    })

    PARAMETERS = {
        # Incidence rate by pathogens  -----
        **{
            f'base_inc_rate_ALRI_by_{patho}': Parameter(
                Types.LIST, f'baseline incidence {"rate " if patho == "RSV" else ""}of Alri caused by {label} in age '
                            f'groups 0-11, 12-23, 24-59 months, per child per year')
            for patho, label in _LABELS_FOR_INCIDENCE_PARAMETERS.items()
        },
        # Proportions of what disease type (pneumonia/ bronchiolitis/ other alri) -----
        **{
            f'proportion_pneumonia_in_{patho}_ALRI': Parameter(
                Types.LIST, f'proportion of {label}-attributed ALRI manifesting as pneumonia'
                            f'{"" if patho == "other_Strepto_Enterococci" else " "}by age, (based on PERCH CXR+ '
                            'results)')
            for patho, label in _LABELS_FOR_PROPORTION_PNEUMONIA_PARAMETERS.items()
        },
        **{key: Parameter(type_, *spec) for type_, specs in (
            (Types.REAL, (
                # Risk factors for incidence infection -----
                ('rr_ALRI_HIV/AIDS', 'relative rate of acquiring Alri for children with HIV+/AIDS '),
                ('rr_ALRI_incomplete_measles_immunisation', 'relative rate of acquiring Alri for children with '
                                                            'incomplete measles immunisation'),
                ('rr_ALRI_low_birth_weight', 'relative rate of acquiring Alri for infants with low birth weight'),
                ('rr_ALRI_non_exclusive_breastfeeding', 'relative rate of acquiring Alri for not exclusive '
                                                        'breastfeeding upto 6 months'),
                ('rr_ALRI_indoor_air_pollution', 'relative rate of acquiring Alri for indoor air pollution'),
                # Probability of bacterial co- / secondary infection -----
                ('prob_viral_pneumonia_bacterial_coinfection', 'probability of primary viral pneumonia having a '
                                                               'bacterial co-infection'),
            )),
            (Types.LIST, (
                ('proportion_bacterial_coinfection_pathogen',
                 'list of proportions of each bacterial pathogens in a viral/bacterial co-infection pneumonia,the '
                 'current values used are the pathogen attributable fractions (AFs) from PERCH for all ages. The AFs '
                 'were scaled to bacterial pathogens only causes - value assumed to be the proportions of bacterial '
                 'pathogens causing co-/secondary infection'),
            )),
            (Types.REAL, (
                # Duration of disease - natural history
                ('max_alri_duration_in_days_without_treatment', 'maximum duration in days of untreated ALRI episode, '
                                                                'assuming an average of 7 days'),
                # Probability of complications -----
                ('overall_progression_to_severe_ALRI', 'probability of progression to severe ALRI'),
                ('prob_pulmonary_complications_in_pneumonia', 'probability of pulmonary complications in (CXR+) '
                                                              'pneumonia'),
                ('prob_pleural_effusion_in_pulmonary_complicated_pneumonia', 'probability of pleural effusion in '
                                                                             'pneumonia with pulmonary complications'),
                ('prob_empyema_in_pulmonary_complicated_pneumonia', 'probability of empyema in pneumonia with '
                                                                    'pulmonary complications'),
                ('prob_lung_abscess_in_pulmonary_complicated_pneumonia', 'probability of lung abscess in pneumonia '
                                                                         'with pulmonary complications'),
                ('prob_pneumothorax_in_pulmonary_complicated_pneumonia', 'probability of pneumothorax in pneumonia '
                                                                         'with pulmonary complications'),
                ('prob_hypoxaemia_in_pneumonia', 'probability of hypoxaemia in pneumonia cases'),
                ('prob_hypoxaemia_in_other_alri', 'probability of hypoxaemia in bronchiolitis and other alri cases'),
                ('prob_bacteraemia_in_pneumonia', 'probability of bacteraemia in pneumonia'),
                ('prob_progression_to_sepsis_with_bacteraemia',
                 'probability of progression to sepsis from bactereamia'),
                ('proportion_hypoxaemia_with_SpO2<90%', 'proportion of hypoxaemic children with SpO2 <90%'),
                # Risk of death parameters -----
                ('scaler_on_risk_of_death', 'Multiplicative scaler on the overall risk of death, for the purpose of '
                                            'calibration.'),
                ('base_odds_death_ALRI_age<2mo', 'baseline odds of death from ALRI for young infants aged 0 month and '
                                                 'severe pneumonia (base group)'),
                ('or_death_ALRI_age<2mo_very_severe_pneumonia', 'odds ratio of death from ALRI for young infants with '
                                                                'very severe pneumonia'),
                ('or_death_ALRI_age<2mo_P.jirovecii', 'odds ratio of death from ALRI for young infants with P. '
                                                      'jirovecii infection'),
                ('or_death_ALRI_age<2mo_by_month_increase_in_age', 'odds ratio of death from ALRI for young infants by '
                                                                   '1 month increase in age (1 month olds)'),
                ('base_odds_death_ALRI_age2_59mo', 'baseline odds of death from ALRI for children aged 2 months, male, '
                                                   'no SAM, and non-severe pneumonia classification (base group)'),
                ('or_death_ALRI_age2_59mo_female', 'odds ratio of death from ALRI for children who are female'),
                ('or_death_ALRI_age2_59mo_very_severe_pneumonia', 'odds ratio of death from ALRI for children with '
                                                                  'very severe pneumonia'),
                ('or_death_ALRI_age2_59mo_P.jirovecii', 'odds ratio of death from ALRI for children with P. jirovecii '
                                                        'infection'),
                ('or_death_ALRI_age2_59mo_by_month_increase_in_age', 'odds ratio of death from ALRI by 1 month '
                                                                     'increase in age for 2 to 59 months olds'),
                ('or_death_ALRI_age2_59mo_SAM', 'odds ratio of death from ALRI for children with severe acute '
                                                'malnutrition'),
                ('or_death_ALRI_SpO2<90%', 'odds ratio of death from ALRI for children with oxygen saturation < 90%, '
                                           'base group: SpO2 <=93%'),
                ('or_death_ALRI_SpO2_90_92%', 'odds ratio of death from ALRI for children with oxygen saturation '
                                              'between 09 to 92%, base group: SpO2 <=93%'),
                ('or_death_ALRI_sepsis', 'odds ratio of death from ALRI for children with complication of sepsis '
                                         '(compared to if not)'),
                ('or_death_ALRI_pneumothorax', 'odds ratio of death from ALRI for children with complication of '
                                               'pneumothorax (compared to if not)'),
                # Probability of symptom development -----
                ('prob_cough_in_pneumonia', 'probability of cough in pneumonia'),
                ('prob_difficult_breathing_in_pneumonia', 'probability of difficulty breathing in pneumonia'),
                ('prob_fever_in_pneumonia', 'probability of fever in pneumonia'),
                ('prob_chest_indrawing_in_pneumonia', 'probability of chest indrawing in pneumonia'),
                ('prob_tachypnoea_in_pneumonia', 'probability of tachypnoea in pneumonia'),
                ('prob_danger_signs_in_pneumonia',
                 'probability of any danger sign in pneumonia, including: : unable to drink, convulsions, cyanosis, '
                 'head nodding/bobbing, irritability, abnormally sleepy, lethargy, nasal flaring, grunting'),
                ('prob_cough_in_other_alri', 'probability of cough in bronchiolitis or other alri'),
                ('prob_difficult_breathing_in_other_alri', 'probability of difficulty breathing in bronchiolitis or '
                                                           'other alri'),
                ('prob_fever_in_other_alri', 'probability of fever in bronchiolitis or other alri'),
                ('prob_tachypnoea_in_other_alri', 'probability of tachypnoea in bronchiolitis or other alri'),
                ('prob_chest_indrawing_in_other_alri', 'probability of chest wall indrawing in bronchiolitis or other '
                                                       'alri'),
                ('prob_danger_signs_in_other_alri', 'probability of any danger signs in bronchiolitis or other alri'),
                ('prob_danger_signs_in_sepsis', 'probability of any danger signs in ALRI complicated by sepsis'),
                ('prob_danger_signs_in_SpO2<90%', 'probability of any danger signs in children with SpO2 <90%'),
                ('prob_danger_signs_in_SpO2_90-92%', 'probability of any danger signs in children with SpO2 between '
                                                     '90-92%'),
                ('prob_chest_indrawing_in_SpO2<90%', 'probability of chest indrawing in children with SpO2 <90%'),
                ('prob_chest_indrawing_in_SpO2_90-92%', 'probability of chest indrawing in children with SpO2 between '
                                                        '90-92%'),
                ('prob_cyanosis_in_other_alri', 'probability of cyanosis in bronchiolitis or other alri'),
                # N.B. This is not used
                ('prob_cyanosis_in_pneumonia', 'probability of cyanosis in pneumonia'),
                # N.B. This is not used
                ('prob_cyanosis_in_SpO2<90%', 'probability of cyanosis when SpO2 < 90%'),
                # Parameters governing the effects of vaccine ----------------
                ('rr_Strep_pneum_VT_ALRI_with_PCV13_age<2y', 'relative rate of acquiring S. pneumoniae vaccine-type '
                                                             'Alri for children under 2 years of age immunised wth '
                                                             'PCV13'),
                ('rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y', 'relative rate of acquiring S. pneumoniae vaccine-type '
                                                               'Alri for children aged 2 to 5 immunised wth PCV13'),
                ('rr_all_strains_Strep_pneum_ALRI_with_PCV13', 'relative rate of acquiring S. pneumoniae all types '
                                                               'Alri for children immunised wth PCV13'),
                ('effectiveness_Hib_vaccine_on_Hib_strains', 'effectiveness of Hib vaccine against H. influenzae typ-b '
                                                             'ALRI'),
                ('rr_Hib_ALRI_with_Hib_vaccine', 'relative rate of acquiring H. influenzae type-b Alri for children '
                                                 'immunised wth Hib vaccine'),
            )),
            (Types.INT, (
                # Parameters governing treatment effectiveness and associated behaviours ----------------
                ('days_between_treatment_and_cure', 'number of days between any treatment being given in an HSI and '
                                                    'the cure occurring.'),
            )),
            (Types.REAL, (
                ('tf_1st_line_antibiotic_for_severe_pneumonia', 'Risk of treatment failure for a person with '
                                                                'danger_signs_pneumonia being treated with first '
                                                                'lineintravenous antibiotics'),
                ('rr_tf_1st_line_antibiotics_if_cyanosis',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has the symptom of cyanosis.having that symptom.'),
                ('rr_tf_1st_line_antibiotics_if_SpO2<90%',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has oxygen saturation < 90%.'),
                ('rr_tf_1st_line_antibiotics_if_abnormal_CXR',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has a disease_type of "pneumonia".'),
                ('rr_tf_1st_line_antibiotics_if_MAM',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has un_clinical_acute_malnutrition == "MAM".'),
                ('rr_tf_1st_line_antibiotics_if_SAM',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has un_clinical_acute_malnutrition == "SAM".'),
                ('rr_tf_1st_line_antibiotics_if_HIV/AIDS',
                 'Relative Risk for treatment failure for persons with danger_signs_pneumonia being treated with first '
                 'line intravenous antibiotics if the person has HIV and is not currently being treated.'),
                ('or_mortality_improved_oxygen_systems',
                 'Odds Ratio for the effect of oxygen provision to a person that needs oxygen who receives it, '
                 'compares to a patient who does not. N.B. The inverse of this is used to reflect the increase in odds '
                 'of death for a patient that needs oxygen but does not receive it.'),
                ('tf_3day_amoxicillin_for_fast_breathing_with_SpO2>=90%',
                 'probability of treatment failure by day 6 or relapse by day 14 of 3-day course amoxicillin for '
                 'treating fast-breathing pneumonia'),
                ('tf_3day_amoxicillin_for_chest_indrawing_with_SpO2>=90%',
                 'probability of treatment failure by day 6 or relapse by day 14 of 3-day course amoxicillin for '
                 'treating chest-indrawing pneumonia without hypoxaemia (SpO2>=90%)'),
                ('tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%',
                 'probability of treatment failure by day 6 or relapse by day 14 of 5-day course amoxicillin for '
                 'treating chest-indrawing pneumonia without hypoxaemia (SpO2>=90%)'),
                ('tf_7day_amoxicillin_for_fast_breathing_pneumonia_in_young_infants',
                 'probability of treatment failure by day 6 or relapse by day 14 of 5-day course amoxicillin for '
                 'treating chest-indrawing pneumonia without hypoxaemia (SpO2>=90%)'),
                ('tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2>=90%',
                 'probability of treatment failure by day 2 for oral amoxicillin given to severe pneumonia '
                 '(danger-signs)  without hypoxaemia (SpO2>=93%)'),
                ('tf_oral_amoxicillin_only_for_non_severe_pneumonia_with_SpO2<90%',
                 'probability of treatment failure or relapsefor oral amoxicillin given to non-severe pneumonia '
                 '(fast-breathing or chest-indrawing) with hypoxaemia (SpO2<90%)'),
                ('tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2<90%',
                 'probability of treatment failure or relapsefor oral amoxicillin given to severe pneumonia '
                 '(danger-signs) with hypoxaemia (SpO2<90%)'),
                # N.B. This parameter is not used:
                ('tf_2nd_line_antibiotic_for_severe_pneumonia', 'probability of treatment failure by end of IV therapy '
                                                                'for 2nd line antibiotic either cloxacillin or '
                                                                'ceftriaxone to treat severe pneumonia (danger-signs)'),
                # sensitivities for correct classification by health workers
                ('sensitivity_of_classification_of_fast_breathing_pneumonia_facility_level0',
                 'sensitivity of correct classification and treatment decision by the HSA trained in iCCM, using '
                 'paper-based tools, for fast-breathing pneumonia'),
                ('sensitivity_of_classification_of_danger_signs_pneumonia_facility_level0',
                 'sensitivity of correct classification and referral decision by the HSA trained in iCCM, using '
                 'paper-based tools, for danger-signs pneumonia'),
                ('sensitivity_of_classification_of_non_severe_pneumonia_facility_level1',
                 'sensitivity of correct classification and treatment decision for non-severe pneumonia at facility '
                 'level 1a and 1b'),
                ('sensitivity_of_classification_of_severe_pneumonia_facility_level1',
                 'sensitivity of correct classification and referral decision for severe pneumonia at facility level '
                 '1a and 1b'),
                ('sensitivity_of_classification_of_non_severe_pneumonia_facility_level2',
                 'sensitivity of correct classification and treatment decision for non-severe pneumonia at facility '
                 'level 2'),
                ('sensitivity_of_classification_of_severe_pneumonia_facility_level2',
                 'sensitivity of correct classification and treatment decision for severe pneumonia at facility '
                 'level 2'),
                ('prob_iCCM_severe_pneumonia_treated_as_fast_breathing_pneumonia',
                 'probability of misdiagnosis of iCCM severe pneumonia (with chest-indrawing or danger signs) given '
                 'treatment for non-severe pneumonia (fast-breathing) at facility level O'),
                ('prob_IMCI_severe_pneumonia_treated_as_non_severe_pneumonia',
                 'probability of misdiagnosis of IMCI severe pneumonia (with danger signs) given treatment for '
                 'non-severe pneumonia ( fast-breathing or chest-indrawing) at facility level 1a/1b/2'),
                ('or_care_seeking_perceived_severe_illness', 'The Odds Ratio for healthcare seeking for the symptom of '
                                                             'chest-indrawing'),
            )),
            (Types.CATEGORICAL, (
                ('pulse_oximeter_and_oxygen_is_available', 'Control the availability of the pulse oximeter and oxygen. '
                                                           '"Default" does not over-ride availability; "Yes" forces '
                                                           'them to be available; "No" forces them to not be available',
                 ['Yes', 'No', 'Default']),
            )),
            (Types.REAL, (
                ('prob_for_followup_if_treatment_failure', 'The probability for scheduling a follow-up appointment '
                                                           'following treatment failure'),
            )),
            (Types.INT, (
                # Module configuration parameters -----
                ('main_polling_frequency', 'Frequency of main polling event in months'),
                ('child_age_threshold', 'Maximum age in years for child classification'),
                ('inpatient_bed_days', 'Number of bed days required for inpatient care of ALRI'),
                ('treatment_window_days', 'Buffer window days that ALRI treatment event can be scheduled'),
                ('follow_up_appointment_days', 'Days after which follow-up appointment is scheduled'),
            )),
        ) for key, *spec in specs},
    }

    PROPERTIES = {key: Property(type_, *spec) for key, type_, *spec in (
        # ---- Alri status ----
        ('ri_current_infection_status', Types.BOOL, 'Does the person currently have an infection with a pathogen that '
                                                    'can cause Alri.'),
        # ---- The pathogen which is the attributed cause of Alri ----
        ('ri_primary_pathogen', Types.CATEGORICAL, 'If infected, what is the pathogen with which the person is '
                                                   'currently infected. (np.nan if not infected)', list(all_pathogens)),
        # ---- The bacterial pathogen which is the attributed co-/secondary infection ----
        ('ri_secondary_bacterial_pathogen', Types.CATEGORICAL, 'If infected, is there a secondary bacterial pathogen '
                                                               '(np.nan if none or not applicable)',
         list(pathogens['bacterial'])),
        # ---- The underlying Alri condition ----
        ('ri_disease_type', Types.CATEGORICAL, 'If infected, what disease type is the person currently suffering from.',
         disease_types),
        # ---- The peripheral oxygen saturation level ----
        ('ri_SpO2_level', Types.CATEGORICAL, 'Peripheral oxygen saturation level (Sp02), measure for hypoxaemia',
         ['<90%', '90-92%', '>=93%']),
        # ---- Treatment Status ----
        ('ri_on_treatment', Types.BOOL, 'Is this person currently receiving treatment.'),
        # < --- (N.B. Other properties of the form 'ri_complication_{complication-name}' are added later.) -->
        # ---- Internal variables to schedule onset and deaths due to Alri ----
        ('ri_start_of_current_episode', Types.DATE, 'date of onset of current Alri event (pd.NaT is not infected)'),
        ('ri_scheduled_recovery_date', Types.DATE, '(scheduled) date of recovery from current Alri event (pd.NaT is '
                                                   'not infected or episode is scheduled to end in death)'),
        ('ri_scheduled_death_date', Types.DATE, '(scheduled) date of death caused by current Alri event (pd.NaT is not '
                                                'infected or episode will not cause death)'),
        ('ri_end_of_current_episode', Types.DATE, 'date on which the last episode of Alri is resolved, (including '
                                                  'allowing for the possibility that a cure is scheduled following '
                                                  'onset). This is used to determine when a new episode can begin. '
                                                  'This stops successive episodes interfering with one another.'),
    )}

    def __init__(self, name=None, log_indivdual=None, do_checks=False):
        super().__init__(name)
        self.do_checks = do_checks
        assert (log_indivdual is None or isinstance(log_indivdual, int)) and (not isinstance(log_indivdual, bool))
        self.log_individual = log_indivdual
        self.models = None  # Pointer to where the models will be stored
        self.max_duration_of_episode = None  # Maximum duration of an episode (from infection to recovery)
        self.daly_wts = dict()  # DALY weights
        self.consumables_used_in_hsi = dict()  # Consumables needed
        self.logging_event = None  # Pointer to the logging event used by this module

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        """Setup parameters values used by the module and define symptoms"""
        self.load_parameters_from_dataframe(
            read_csv_files(resourcefilepath / 'ResourceFile_Alri', files='parameter_values')
        )
        self.check_params_read_in_ok()
        self.define_symptoms()

    def check_params_read_in_ok(self):
        """Check that every value has been read-in successfully"""
        for param_name, param_type in self.PARAMETERS.items():
            msg = f'Parameter "{param_name}" is not read in correctly from the resourcefile.'
            assert param_name in self.parameters, msg
            assert param_name is not None, msg
            assert isinstance(self.parameters[param_name], param_type.python_type), msg

    def define_symptoms(self):
        """Define the symptoms that this module will use. (Symptoms are associated with the 'average' healthcare
        seeking, apart from "danger_signs", which is an emergency symptom in children, and "chest_indrawing" which does
        have increased healthcare seeking.)"""
        sm = self.sim.modules['SymptomManager']
        for symptom_name in sorted(self.all_symptoms):
            if symptom_name in sm.generic_symptoms:
                continue
            if symptom_name == 'danger_signs':
                sm.register_symptom(Symptom.emergency(name=symptom_name, which='children'))
            elif symptom_name == 'chest_indrawing':
                sm.register_symptom(Symptom(name=symptom_name, odds_ratio_health_seeking_in_children=self.parameters[
                    'or_care_seeking_perceived_severe_illness']))
            else:
                sm.register_symptom(Symptom(name=symptom_name))

    def pre_initialise_population(self):
        """Define columns for complications at run-time"""
        for complication in self.complications:
            Alri.PROPERTIES[f"ri_complication_{complication}"] = Property(
                Types.BOOL, f"Whether this person has complication {complication}"
            )

    def initialise_population(self, population):
        """Sets that there is no one with Alri at initiation."""
        df = population.props  # a shortcut to the data-frame storing data for individuals
        for cols, value in [*self._no_episode_values.items(), (self._complication_cols, False),
                            ('ri_end_of_current_episode', pd.NaT)]:
            df.loc[df.is_alive, cols] = value

    def initialise_simulation(self, sim):
        """
        Prepares for simulation:
        * Schedules the main polling event
        * Schedules the main logging event
        * Establishes the linear models and other data structures using the parameters that have been read-in
        """
        p = self.parameters

        # Schedule the main polling event (to first occur immediately)
        sim.schedule_event(AlriPollingEvent(self), sim.date)

        # Schedule the main logging event (to first occur in one year)
        self.logging_event = AlriLoggingEvent(self)
        sim.schedule_event(self.logging_event, sim.date + DateOffset(days=364))

        if self.log_individual is not None:
            # Schedule the individual check logging event (to first occur immediately, and to occur every day)
            sim.schedule_event(AlriIndividualLoggingEvent(self), sim.date)

        if self.do_checks:
            # Schedule the event that does checking every day:
            sim.schedule_event(AlriCheckPropertiesEvent(self), sim.date)

        # Generate the model that determine the Natural History of the disease:
        self.models = Models(self)

        # Get DALY weights
        if 'HealthBurden' in self.sim.modules.keys():
            self.daly_wts['daly_non_severe_ALRI'] = self.sim.modules['HealthBurden'].get_daly_weight(sequlae_code=47)
            self.daly_wts['daly_severe_ALRI'] = self.sim.modules['HealthBurden'].get_daly_weight(sequlae_code=46)

        # Define the max episode duration
        self.max_duration_of_episode = DateOffset(
            days=p['max_alri_duration_in_days_without_treatment'] + p['days_between_treatment_and_cure']
        )

        # Look-up and store the consumables that are required for each HSI, and override their availability
        self.look_up_consumables()
        self.over_ride_availability_of_certain_consumables()

    def on_birth(self, mother_id, child_id):
        """Initialise properties for a newborn individual."""
        df = self.sim.population.props
        df.loc[child_id, self._no_episode_values.keys()] = self._no_episode_values.values()
        df.loc[child_id, self._complication_cols] = False
        df.at[child_id, 'ri_end_of_current_episode'] = pd.NaT

    def report_daly_values(self):
        """Report DALY incurred in the population in the last month due to ALRI"""
        df = self.sim.population.props
        who_has = self.sim.modules['SymptomManager'].who_has

        # get the list of people with severe pneumonia: danger signs AND either cough or difficult breathing
        has_danger_signs = set(who_has('danger_signs')) & set(who_has('cough')).union(who_has('difficult_breathing'))

        # get the list of people with non-severe pneumonia
        has_fast_breathing_or_chest_indrawing_but_not_danger_signs = \
            set(who_has('tachypnoea')).union(who_has('chest_indrawing')) - has_danger_signs

        # report the DALYs occurred
        total_daly_values = pd.Series(data=0.0, index=df.index[df.is_alive])
        total_daly_values.loc[sorted(has_danger_signs)] = self.daly_wts['daly_severe_ALRI']
        total_daly_values.loc[sorted(has_fast_breathing_or_chest_indrawing_but_not_danger_signs)] = \
            self.daly_wts['daly_non_severe_ALRI']

        # Split out by pathogen that causes the Alri, and add prefix to label according to the name of the causes of
        # disability declared.
        dummies_for_pathogen = pd.get_dummies(df.loc[total_daly_values.index, 'ri_primary_pathogen'], dtype='float')
        return dummies_for_pathogen.mul(total_daly_values, axis=0).add_prefix('ALRI_')

    def report_summary_stats(self):
        # This reports age- and sex-specific prevalence of ALRI for all individuals
        df = self.sim.population.props
        return {'number_current_ri': get_counts_by_sex_and_age_group(df, 'ri_current_infection_status')}

    def over_ride_availability_of_certain_consumables(self):
        """Over-ride the availability of certain consumables, according the parameter values provided."""
        p = self.parameters
        item_code_pulse_oximeter = list(self.consumables_used_in_hsi['Pulse_oximetry'].keys())
        item_code_oxygen = list(self.consumables_used_in_hsi['Oxygen_Therapy'].keys())
        all_item_codes = list(set(item_code_pulse_oximeter + item_code_oxygen))

        if p['pulse_oximeter_and_oxygen_is_available'] in ('Yes', 'No'):
            over_ride = {
                _item: (1.0 if p['pulse_oximeter_and_oxygen_is_available'] == "Yes" else 0.0)
                for _item in all_item_codes
            }
            self.sim.modules['HealthSystem'].override_availability_of_consumables(over_ride)

    def look_up_consumables(self):
        """Look up and store the consumables item codes used in each of the HSI.
        Dosages by weight: Assuming average weight of 0-5 is 12kg (abstraction). Doses sourced for WHO Pocket book of
        hospital care for children: Second edition 2014"""
        ic = self.sim.modules['HealthSystem'].get_item_code_from_item_name
        cons = self.consumables_used_in_hsi
        amox_tablet = 'Amoxycillin 250mg_1000_CMST'
        amox_suspension = 'Amoxycillin 125mg/5ml suspension, PFR_0.025_CMST'  # 25mg/ml
        ampicillin = 'Ampicillin injection 500mg, PFR_each_CMST'
        gentamicin = 'Gentamicin Sulphate 40mg/ml, 2ml_each_CMST'
        cannula = 'Cannula iv  (winged with injection pot) 16_each_CMST'
        syringe = 'Syringe, Autodisable SoloShot IX '
        oxygen = 'Oxygen, 1000 liters, primarily with oxygen cylinders'

        # Antibiotic therapy -------------------
        # Antibiotics for non-severe pneumonia - oral amoxicillin for 5 days (40mg/kg BD - ((12*40)*2)*5 =4800mg),
        # 3 days (2880mg), or 7 days for young infants only (6720mg); suspension = mg / 25
        cons['Amoxicillin_tablet_or_suspension_5days'] = {ic(amox_tablet): 4800, ic(amox_suspension): 192}
        cons['Amoxicillin_tablet_or_suspension_3days'] = {ic(amox_tablet): 2880, ic(amox_suspension): 115}
        cons['Amoxicillin_tablet_or_suspension_7days'] = {ic(amox_tablet): 6720, ic(amox_suspension): 269}

        # Antibiotic therapy for severe pneumonia - ampicillin package
        # Amp. dose - 50mg/KG QDS 5 days = (50*12)*4)*5 = 12_000mg --> 500mg vial -12_000/500 = 24
        # Gent. dose -7.5mg/kg per day 5 days = (7.5*12)*5 = 450mg --> 80mg/2ml = 450/8 = 6
        cons['1st_line_IV_antibiotics'] = {ic(ampicillin): 24, ic(gentamicin): 6, ic(cannula): 1, ic(syringe): 1}

        # # Antibiotic therapy for severe pneumonia - benzylpenicillin package when ampicillin is not available
        # Benpen dose - 50_000IU/KG QDS 5 days = (50_000*12)*4)*5 = 12_000_000IU = 8g (approx)
        cons['Benzylpenicillin_gentamicin_therapy_for_severe_pneumonia'] = {
            ic('Benzylpenicillin 3g (5MU), PFR_each_CMST'): 8, ic(gentamicin): 6, ic(cannula): 1, ic(syringe): 1}

        # Second line of antibiotics for severe pneumonia, if Staph not suspected
        # Ceft. dose = 80mg/kg per day 5 days = (80*12)*5 = 4800mg (smallest unit is 1g)
        cons['Ceftriaxone_therapy_for_severe_pneumonia'] = {
            ic('Ceftriaxone 1g, PFR_each_CMST'): 1, ic(cannula): 1, ic(syringe): 1}

        # Second line of antibiotics for severe pneumonia, if Staph is suspected
        # Flucox. dose = 50mg/kg QDS 7 days = ((50*12)*4)*7 = 16_800mg; Oral flucox dose. = same
        cons['2nd_line_Antibiotic_therapy_for_severe_staph_pneumonia'] = {
            ic('Flucloxacillin 250mg, vial, PFR_each_CMST'): 16_800, ic(gentamicin): 6, ic(cannula): 1,
            ic(syringe): 1, ic('Flucloxacillin 250mg_100_CMST'): 16_800}

        # First dose of antibiotic before referral -------------------
        # Referral process in iCCM for severe pneumonia, and at health centres for HIV exposed/infected
        cons['First_dose_oral_amoxicillin_for_referral'] = {ic(amox_tablet): 250}

        # Referral process at health centres for severe cases (2 x 500mg vial; assuming single dose of gent.)
        cons['First_dose_IM_antibiotics_for_referral'] = {
            ic(ampicillin): 2, ic(gentamicin): 2, ic(cannula): 1, ic(syringe): 1}

        # Oxygen, pulse oximetry and x-ray -------------------
        # Oxygen for hypoxaemia - 5/l per min (Approx) for 3 days ((24*60)*5)*3
        cons['Oxygen_Therapy'] = {ic(oxygen): 21_600}
        cons['Pulse_oximetry'] = {ic(oxygen): 1}
        cons['X_ray_scan'] = {ic('X-ray'): 1}

        # Optional consumables -------------------
        cons['Paracetamol_tablet'] = {ic('Paracetamol, tablet, 100 mg'): 240}  # 20mg/kg
        cons['Fluid_Maintenance'] = {ic('Tube, nasogastric CH 8_each_CMST'): 1}  # via nasograstric tube
        cons['Inhaled_Brochodilator'] = {ic('Salbutamol sulphate 1mg/ml, 5ml_each_CMST'): 2}

    def end_episode(self, person_id):
        """End the episode infection for a person (i.e. reset all properties to show no current infection or
        complications).
        This is called by AlriNaturalRecoveryEvent and AlriCureEvent.
        NB. 'ri_end_of_current_episode is not reset: this is used to prevent new infections from occurring whilst HSI
        from a previous episode may still be scheduled to occur.
        """
        df = self.sim.population.props

        # Reset properties to show no current infection and remove all existing complications
        df.loc[person_id, self._no_episode_values.keys()] = self._no_episode_values.values()
        df.loc[person_id, self._complication_cols] = False

        # Resolve all the symptoms immediately
        self.sim.modules['SymptomManager'].clear_symptoms(person_id=person_id, disease_module=self)

    def cancel_death_and_schedule_cure(self, person_id):
        """Cancels a scheduled date of death due to Alri for a person, and schedules the CureEvent.
        This is called within do_alri_treatment function.
        Cancelling scheduled death date prior to the scheduling the CureEvent prevent deaths happening
        in the time between a treatment being given and the cure event occurring.
        """
        df = self.sim.population.props
        df.at[person_id, 'ri_scheduled_death_date'] = pd.NaT

        # Determine cure date, update recovery date and schedule the CureEvent
        cure_date = self.sim.date + DateOffset(days=self.parameters['days_between_treatment_and_cure'])
        df.at[person_id, 'ri_scheduled_recovery_date'] = cure_date
        self.sim.schedule_event(AlriCureEvent(self, person_id), cure_date)

    def check_properties(self):
        """This is used in debugging to make sure that the configuration of properties is correct"""
        df = self.sim.population.props

        # identify those who currently have an infection with a pathogen that can cause ALRI:
        curr_inf = df['is_alive'] & df['ri_current_infection_status']
        not_curr_inf = df['is_alive'] & ~df['ri_current_infection_status']

        # For those with no current infection, variables about the current infection should be null
        assert df[['ri_primary_pathogen', 'ri_secondary_bacterial_pathogen', 'ri_disease_type',
                   'ri_start_of_current_episode', 'ri_scheduled_recovery_date', 'ri_scheduled_death_date'
                   ]].loc[not_curr_inf].isna().all().all()

        # For those with no current infection, 'ri_end_of_current_episode' should be null or in the past or within the
        # period for which the episode can last.
        end_of_episode = df.loc[not_curr_inf, 'ri_end_of_current_episode']
        assert (end_of_episode.isna() | (end_of_episode <= self.sim.date) |
                ((end_of_episode - self.sim.date).dt.days <= self.max_duration_of_episode.days)).all()

        # For those with no current infection, there should be no treatment and no complications
        assert not df.loc[not_curr_inf, 'ri_on_treatment'].any()
        assert not df[self._complication_cols].loc[not_curr_inf].any().any()

        # For those with current infection, variables about the current infection should not be null
        assert not df[['ri_primary_pathogen', 'ri_disease_type']].loc[curr_inf].isna().any().any()

        # For those with current infection, dates relating to this episode should make sense
        # - start is in the past and end is in the future
        assert (df.loc[curr_inf, 'ri_start_of_current_episode'] <= self.sim.date).all()
        assert (df.loc[curr_inf, 'ri_end_of_current_episode'] >= self.sim.date).all()

        # - a person has exactly one of a recovery_date _or_ a death_date
        no_recovery_date = df.loc[curr_inf, 'ri_scheduled_recovery_date'].isna()
        no_death_date = df.loc[curr_inf, 'ri_scheduled_death_date'].isna()
        assert ((~no_recovery_date) | (~no_death_date)).all()
        assert (no_recovery_date != no_death_date).all()

        #  If that primary pathogen is bacterial then there should be np.nan for secondary_bacterial_pathogen:
        assert df.loc[
            curr_inf & df['ri_primary_pathogen'].isin(self.pathogens['bacterial']), 'ri_secondary_bacterial_pathogen'
        ].isna().all()

        # There should be consistency between the properties for oxygen saturation and the presence of the complication
        # hypoxaemia
        assert (df.loc[df.is_alive & df['ri_complication_hypoxaemia'], 'ri_SpO2_level'] != '>=93%').all()
        assert (df.loc[df.is_alive & ~df['ri_complication_hypoxaemia'], 'ri_SpO2_level'] == '>=93%').all()

    def do_effects_of_treatment_and_return_outcome(self, person_id, antibiotic_provided: str, oxygen_provided: bool):
        """Helper function that enacts the effects of a treatment to Alri caused by a pathogen.
        It will only do something if the Alri is caused by a pathogen (this module).
        * Prevent any death event that may be scheduled from occurring
        * Returns 'success' if the treatment is successful and 'failure' is it is not successful."""
        df = self.sim.population.props
        person = df.loc[person_id]
        if not person.ri_current_infection_status:
            return

        # Record that the person is now on treatment:
        df.at[person_id, 'ri_on_treatment'] = True
        self.logging_event.new_treated()

        # Gather underlying properties that will affect success of treatment, and determine if the treatment will fail
        symptoms = self.sim.modules['SymptomManager'].has_what(person_id=person_id)
        treatment_fails = self.models.treatment_fails(
            imci_symptom_based_classification=self.get_imci_classification_based_on_symptoms(
                child_is_younger_than_2_months=person.age_exact_years < (2.0 / 12.0), symptoms=symptoms),
            SpO2_level=person.ri_SpO2_level, disease_type=person.ri_disease_type,
            any_complications=len([_c for _c in self.complications if person[f"ri_complication_{_c}"]]) > 0,
            symptoms=symptoms, hiv_infected_and_not_on_art=person.hv_inf and (person.hv_art != "on_VL_suppressed"),
            un_clinical_acute_malnutrition=person.un_clinical_acute_malnutrition,
            antibiotic_provided=antibiotic_provided, oxygen_provided=oxygen_provided)

        # Cancel death (if there is one) if the treatment does not fail (i.e. it works) and return indication of
        # sucesss of failure.
        if not treatment_fails:
            self.cancel_death_and_schedule_cure(person_id)
            return 'success'
        return 'failure'

    def record_sought_care_for_alri(self):
        """Count that the person is seeking care"""
        self.logging_event.new_seeking_care()

    @staticmethod
    def get_imci_classification_based_on_symptoms(child_is_younger_than_2_months: bool, symptoms: list) -> str:
        """Based on age and symptoms, classify WHO-pneumonia severity. This is regarded as the *TRUE* classification
         based on symptoms. It will return one of: {
             'fast_breathing_pneumonia',
             'danger_signs_pneumonia',
             'chest_indrawing_pneumonia,
             'cough_or_cold'
        }."""
        if child_is_younger_than_2_months:
            if ('chest_indrawing' in symptoms) or ('danger_signs' in symptoms):
                return 'danger_signs_pneumonia'
        elif 'danger_signs' in symptoms:
            return 'danger_signs_pneumonia'
        elif 'chest_indrawing' in symptoms:
            return 'chest_indrawing_pneumonia'
        return 'fast_breathing_pneumonia' if 'tachypnoea' in symptoms else 'cough_or_cold'

    @staticmethod
    def _ultimate_treatment_indicated_for_patient(classification_for_treatment_decision, age_exact_years) -> Dict:
        """Return a Dict of the form {'antibiotic_indicated': Tuple[str], 'oxygen_indicated': <>} which expresses what
         the treatment is that the patient _should_ be provided with ultimately (i.e., if consumables are available and
         following an admission to in-patient, if required).
         For the antibiotic indicated, the first in the list is the one for which effectiveness parameters are defined;
         the second is assumed to be a drop-in replacement with the same effectiveness etc., and is used only when the
         first is found to be not available."""
        if classification_for_treatment_decision == 'fast_breathing_pneumonia':
            antibiotic_indicated = ('Amoxicillin_tablet_or_suspension_7days' if age_exact_years < 2.0 / 12.0
                                    else 'Amoxicillin_tablet_or_suspension_3days',)
        elif classification_for_treatment_decision == 'chest_indrawing_pneumonia':
            antibiotic_indicated = ('Amoxicillin_tablet_or_suspension_5days',)
        elif classification_for_treatment_decision == 'danger_signs_pneumonia':
            antibiotic_indicated = ('1st_line_IV_antibiotics',  # <-- First choice antibiotic
                                    'Benzylpenicillin_gentamicin_therapy_for_severe_pneumonia')  # <-- If first n/a
        elif classification_for_treatment_decision == "cough_or_cold":
            antibiotic_indicated = ('',)  # <-- No antibiotic
        else:
            raise ValueError(f'Classification not recognised: {classification_for_treatment_decision}')
        return {'antibiotic_indicated': antibiotic_indicated,
                'oxygen_indicated': classification_for_treatment_decision == 'danger_signs_pneumonia'}

    def do_at_generic_first_appt(
        self,
        person_id: int,
        individual_properties: IndividualProperties,
        symptoms: List[str],
        schedule_hsi_event: HSIEventScheduler,
        facility_level: str,
        **kwargs,
    ) -> None:
        # Action taken when a child (under 5 years old) presents at a generic appointment (emergency or non-emergency)
        # with symptoms of `cough` or `difficult_breathing`.
        p = self.parameters
        if individual_properties["age_years"] <= p['child_age_threshold'] and (
            ("cough" in symptoms) or ("difficult_breathing" in symptoms)
        ):
            self.record_sought_care_for_alri()

            # All persons have an initial out-patient appointment at the current facility level.
            schedule_hsi_event(
                HSI_Alri_Treatment(person_id=person_id, module=self, facility_level=facility_level),
                topen=self.sim.date,
                tclose=self.sim.date + pd.DateOffset(days=p['treatment_window_days']),
                priority=1,
            )

    def do_at_generic_first_appt_emergency(self, **kwargs) -> None:
        # Emergency and non-emergency treatment is identical for alri
        self.do_at_generic_first_appt(**kwargs)


class Models:
    """Helper-class to store all the models that specify the natural history of the Alri disease"""

    def __init__(self, module):
        self.module = module
        self.p = module.parameters
        self.rng = module.rng

        # dict that will hold the linear models for incidence risk for each pathogen
        self.incidence_equations_by_pathogen = dict()

        # set-up the linear models for the incidence risk for each pathogen
        self.make_model_for_acquisition_risk()

    def make_model_for_acquisition_risk(self):
        """"Model for the acquisition of a primary pathogen that can cause ALri.
        For each pathogen, a linear model is returned that is scaled for each the age-groups. It does this by first
        making an unscaled linear model with an intercept of 1.0. Using this, it calculates the resulting mean
        incidence rate for the population (by age-group). It then creates a new linear model with an adjusted age
        effect so that the average incidence in the population (by age-group) matches the target.
        NB. It will not work if there are no persons of that age in the population."""
        p = self.p
        df = self.module.sim.population.props

        def make_linear_model(age_effects):
            """Make the linear model based for a particular pathogen and a particular age-group."""
            age_predictor = Predictor('age_years', conditions_are_mutually_exclusive=True,
                                      conditions_are_exhaustive=True)
            for _age in range(5):
                age_predictor.when(_age, age_effects[_age])
            return LinearModel(
                LinearModelType.MULTIPLICATIVE,
                1.0,
                age_predictor.when('>= 5', 0.0),
                Predictor('li_wood_burn_stove').when(False, p['rr_ALRI_indoor_air_pollution']),
                Predictor().when('(va_measles_all_doses == False) & (age_years >= 1)',
                                 p['rr_ALRI_incomplete_measles_immunisation']),
                Predictor().when('(hv_inf == True) & (hv_art!= "on_VL_suppressed")', p['rr_ALRI_HIV/AIDS']),
                Predictor().when('(nb_breastfeeding_status != "exclusive") & (age_exact_years < 1/6)',
                                 p['rr_ALRI_non_exclusive_breastfeeding'])
            )

        # Mean (by age-group) of the unscaled linear model (which is the same for every pathogen)
        unscaled_mean_by_age = make_linear_model(age_effects={_age: 1.0 for _age in range(5)}).predict(
            df.loc[df.is_alive & (df.age_years < 5)]).groupby(by=df.age_years).mean()

        for patho in self.module.all_pathogens:
            # Unpack target to a dict with keys that match `age_years_exact` = 0, 1, 2, 3, 4
            target_prob_by_age = self.p[f'base_inc_rate_ALRI_by_{patho}']
            _target = {_age: target_prob_by_age[min(_age, 2)] for _age in range(5)}

            # Compute scaling factors for each age-group and make the linear model with them
            _age_effect = (pd.Series(_target) / unscaled_mean_by_age).fillna(1.0).to_dict()
            self.incidence_equations_by_pathogen[patho] = make_linear_model(age_effects=_age_effect)

    def compute_risk_of_acquisition(self, pathogen, df):
        """Compute the risk of a pathogen, using the linear model created and the df provided"""
        p = self.p

        # Run linear model to get baseline risk
        baseline = self.incidence_equations_by_pathogen[pathogen].predict(df)

        # apply the reduced risk of acquisition for those vaccinated
        if pathogen == "Strep_pneumoniae_PCV13":
            baseline.loc[df['va_pneumo_all_doses'] & (df['age_years'] < 2)] \
                *= p['rr_Strep_pneum_VT_ALRI_with_PCV13_age<2y']
            baseline.loc[df['va_pneumo_all_doses'] & (df['age_years'].between(2, 5))] \
                *= p['rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y']
        elif pathogen == "Hib":
            baseline.loc[df['va_hib_all_doses']] *= p['rr_Hib_ALRI_with_Hib_vaccine']

        return baseline

    def determine_disease_type_and_secondary_bacterial_coinfection(self, pathogen, age_exact_years,
                                                                   va_hib_all_doses, va_pneumo_all_doses):
        """Determines:
         * the disease that is caused by infection with this pathogen (from among self.disease_types)
         * if there is a bacterial coinfection associated that will cause the dominant disease.
         Note that the disease_type is 'bacterial_pneumonia' if primary pathogen is viral and there is a secondary
         bacterial coinfection.
         """
        p = self.p

        # Determine the disease type - pneumonia or other_alri
        prob_is_pneumonia = p[f'proportion_pneumonia_in_{pathogen}_ALRI'][0 if age_exact_years < 1.0 else 1]
        disease_type = 'pneumonia' if prob_is_pneumonia > self.rng.random_sample() else 'other_alri'

        # Determine bacterial-coinfection (only possible for viral pneumonia: no bacterial co-infection in primary
        # bacterial or fungal cause, nor in brochiolitis/other_alri)
        bacterial_coinfection = np.nan
        if (pathogen in self.module.pathogens['viral']) and (disease_type == 'pneumonia') and (
            p['prob_viral_pneumonia_bacterial_coinfection'] > self.rng.random_sample()
        ):
            bacterial_coinfection = self.secondary_bacterial_infection(va_hib_all_doses=va_hib_all_doses,
                                                                       va_pneumo_all_doses=va_pneumo_all_doses)

        assert disease_type in self.module.disease_types
        assert bacterial_coinfection in (self.module.pathogens['bacterial'] + [np.nan])

        return disease_type, bacterial_coinfection

    def secondary_bacterial_infection(self, va_hib_all_doses, va_pneumo_all_doses):
        """Determine which specific bacterial pathogen causes a secondary coinfection, or if there is no secondary
        bacterial infection (due to the effects of the pneumococcal vaccine).
        """
        p = self.p

        # get probability of bacterial coinfection with each pathogen
        probs = dict(zip(self.module.pathogens['bacterial'], p['proportion_bacterial_coinfection_pathogen']))

        # Edit the probability that the coinfection will be of `Strep_pneumoniae_PCV13` / `Hib` if the person has had
        # the pneumococcal / hib vaccine:
        if va_pneumo_all_doses:
            probs['Strep_pneumoniae_PCV13'] *= p['rr_Strep_pneum_VT_ALRI_with_PCV13_age2to5y']
        if va_hib_all_doses:
            probs['Hib'] *= p['rr_Hib_ALRI_with_Hib_vaccine']

        # Add in the probability that there is none (to ensure that all probabilities sum to 1.0)
        probs['_none_'] = 1.0 - sum(probs.values())

        # return the random selection of bacterial coinfection (including possibly np.nan for 'none')
        outcome = self.rng.choice(list(probs.keys()), p=list(probs.values()))
        return outcome if outcome != '_none_' else np.nan

    def get_complications_that_onset(self, disease_type, primary_path_is_bacterial, has_secondary_bacterial_inf):
        """Determine the set of complication for this person"""
        p = self.p
        probs = defaultdict(float)

        if disease_type == 'pneumonia':
            # probabilities for local pulmonary complications
            if p['prob_pulmonary_complications_in_pneumonia'] > self.rng.random_sample():
                for c in ['pneumothorax', 'pleural_effusion', 'lung_abscess', 'empyema']:
                    probs[c] += p[f'prob_{c}_in_pulmonary_complicated_pneumonia']

            # probabilities for systemic complications
            if primary_path_is_bacterial or has_secondary_bacterial_inf:
                probs['sepsis'] += p['prob_bacteraemia_in_pneumonia'] * p['prob_progression_to_sepsis_with_bacteraemia']

            probs['hypoxaemia'] += p['prob_hypoxaemia_in_pneumonia']

        elif disease_type == 'other_alri':
            probs['hypoxaemia'] += p['prob_hypoxaemia_in_other_alri']

        # determine which complications are onset:
        return sorted({c for c, p in probs.items() if p > self.rng.random_sample()})

    def get_oxygen_saturation(self, complication_set):
        """Set peripheral oxygen saturation"""
        if 'hypoxaemia' not in complication_set:
            return '>=93%'
        return '<90%' if self.p['proportion_hypoxaemia_with_SpO2<90%'] > self.rng.random_sample() else '90-92%'

    def symptoms_for_disease(self, disease_type) -> set:
        """Determine set of symptom (before complications) for a given instance of disease"""
        assert disease_type in self.module.disease_types
        probs = {
            symptom: self.p[f'prob_{symptom}_in_{disease_type}']
            for symptom in ['cough', 'difficult_breathing', 'cyanosis', 'fever', 'tachypnoea', 'chest_indrawing',
                            'danger_signs']
        }
        # determine which symptoms are onset:
        return {s for s, p in probs.items() if p > self.rng.random_sample()}

    def symptoms_for_complication(self, complication, oxygen_saturation):
        """Determine the set of symptoms that are onset for a person given a complication (using the probability of
        each symptom given the complication, and the oxygen saturation for hypoxaemia)"""
        if complication == 'hypoxaemia' and oxygen_saturation in ('<90%', '90-92%'):
            condition, symptoms = ('SpO2<90%', ['danger_signs', 'chest_indrawing', 'cyanosis']) \
                if oxygen_saturation == '<90%' else ('SpO2_90-92%', ['danger_signs', 'chest_indrawing'])
        elif complication == 'sepsis':
            condition, symptoms = 'sepsis', ['danger_signs']
        else:
            return set()
        return {s for s in symptoms if self.p[f'prob_{s}_in_{condition}'] > self.rng.random_sample()}

    def will_die_of_alri(self, **kwargs) -> bool:
        """Determine if person will die from Alri"""
        return self.prob_die_of_alri(**kwargs) > self.rng.random_sample()

    def prob_die_of_alri(self, age_exact_years: float, sex: str, pathogen: str, disease_type: str, SpO2_level: str,
                         complications: List[str], danger_signs: bool, un_clinical_acute_malnutrition: str) -> float:
        """Returns the probability that such a case of ALRI will be lethal (if untreated)."""
        p = self.p

        # Death does not occur if there are no complications
        if 0 == len(complications):
            return 0.0

        age_in_whole_months = int(np.floor(age_exact_years * 12.0))
        is_under_two_months_old = age_in_whole_months < 2
        _age_ = "age<2mo" if is_under_two_months_old else "age2_59mo"

        # Get baseline odds of death given age (for over two month olds, the age effect is relative to 2 months)
        odds_death = p[f'base_odds_death_ALRI_{_age_}'] * (
            p[f'or_death_ALRI_{_age_}_by_month_increase_in_age'] **
            (age_in_whole_months if is_under_two_months_old else (age_in_whole_months - 2))
        )

        # Modify odds of death based on other factors:
        if danger_signs:
            odds_death *= p[f'or_death_ALRI_{_age_}_very_severe_pneumonia']

        if pathogen == 'P.jirovecii':
            odds_death *= p[f'or_death_ALRI_{_age_}_P.jirovecii']

        if not is_under_two_months_old:
            if sex == 'F':
                odds_death *= p[f'or_death_ALRI_{_age_}_female']
            if un_clinical_acute_malnutrition == 'SAM':
                odds_death *= p[f'or_death_ALRI_{_age_}_SAM']

        if SpO2_level == '<90%':
            odds_death *= p['or_death_ALRI_SpO2<90%']
        elif SpO2_level == '90-92%':
            odds_death *= p['or_death_ALRI_SpO2_90_92%']

        if 'sepsis' in complications:
            odds_death *= p['or_death_ALRI_sepsis']

        if 'pneumothorax' in complications:
            odds_death *= p['or_death_ALRI_pneumothorax']

        # Return the probability of death, with scaling.
        return min(1.0, p['scaler_on_risk_of_death'] * to_prob(odds_death))

    def treatment_fails(self, **kwargs) -> bool:
        """Determine whether a treatment fails or not: Returns `True` if the treatment fails."""
        p_fail = self._prob_treatment_fails(**kwargs)
        assert p_fail is not None, f"no probability of failure is recorded, {kwargs=}"
        return p_fail > self.rng.random_sample()

    def _prob_treatment_fails(self, imci_symptom_based_classification: str, SpO2_level: str, disease_type: str,
                              any_complications: bool, symptoms: List[str], hiv_infected_and_not_on_art: bool,
                              un_clinical_acute_malnutrition: str, antibiotic_provided: str, oxygen_provided: bool
                              ) -> float:
        """Returns the probability of treatment failure. Treatment failures are dependent on the underlying IMCI
        classification by symptom, the need for oxygen (if SpO2 < 90%), and the type of antibiotic therapy (oral vs.
         IV/IM). NB. antibiotic_provided = '' means no antibiotic provided."""

        assert antibiotic_provided in self.module.antibiotics + [''], f"Not recognised {antibiotic_provided=}"

        p = self.p
        needs_oxygen = SpO2_level == "<90%"
        classification = imci_symptom_based_classification

        def _modify_if_needs_but_does_not_get_oxygen(_risk):
            """Increase the risk of treatment failure if a person needs oxygen but does not receive it. The parameter is
             an odds ratio, so to use it with the risk, there has to be conversion between odds and probabilities."""
            if needs_oxygen and not oxygen_provided:
                or_if_does_not_get_oxygen_but_needs_oxygen = 1.0 / p['or_mortality_improved_oxygen_systems']
                return to_prob(to_odds(_risk) * or_if_does_not_get_oxygen_but_needs_oxygen)
            return _risk

        if classification not in self.module.classifications:
            raise ValueError('Unrecognised imci_symptom_based_classification.')

        if classification == 'cough_or_cold':
            if needs_oxygen:
                # Non-severe classifications given oral antibiotics that do need oxygen
                return min(1.0, _modify_if_needs_but_does_not_get_oxygen(
                    p['tf_oral_amoxicillin_only_for_non_severe_pneumonia_with_SpO2<90%']))
            # Treatment cannot 'fail' for a cough_or_cold without complications and no need of oxygen
            return min(1.0, p['tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%'] if any_complications else 0.0)

        if antibiotic_provided == '':
            return 1.0  # If no antibiotic is provided the treatment fails

        if classification == 'danger_signs_pneumonia':
            if antibiotic_provided == '1st_line_IV_antibiotics':
                # danger_signs_pneumonia given 1st line IV antibiotic:
                # Baseline risk of treatment failure (... if oxygen is also provided)
                risk = p['tf_1st_line_antibiotic_for_severe_pneumonia']
                if 'cyanosis' in symptoms:  # The effect of central cyanosis
                    risk *= p['rr_tf_1st_line_antibiotics_if_cyanosis']
                if needs_oxygen:
                    risk *= p['rr_tf_1st_line_antibiotics_if_SpO2<90%']
                if disease_type == 'pneumonia':
                    risk *= p['rr_tf_1st_line_antibiotics_if_abnormal_CXR']
                if hiv_infected_and_not_on_art:  # The effect of HIV
                    risk *= p['rr_tf_1st_line_antibiotics_if_HIV/AIDS']
                if un_clinical_acute_malnutrition == 'MAM':  # The effect of acute malnutrition
                    risk *= p['rr_tf_1st_line_antibiotics_if_MAM']
                elif un_clinical_acute_malnutrition == 'SAM':
                    risk *= p['rr_tf_1st_line_antibiotics_if_SAM']
                # Elevate risk, according to odds ratio "or_if_no_oxygen"
                return min(1.0, _modify_if_needs_but_does_not_get_oxygen(risk))

            if antibiotic_provided not in self.module.antibiotics:
                raise ValueError('Unrecognised antibiotic.')

            # danger_signs_pneumonia given oral antibiotics (probably due to misdiagnosis)
            return min(1.0, _modify_if_needs_but_does_not_get_oxygen(
                p['tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2<90%']) if needs_oxygen
                else p['tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2>=90%'])

        # Classification is fast_breathing_pneumonia or chest_indrawing_pneumonia:
        if needs_oxygen:
            return min(1.0, _modify_if_needs_but_does_not_get_oxygen(
                p['tf_oral_amoxicillin_only_for_non_severe_pneumonia_with_SpO2<90%']))

        # Probabilities of treatment failure for each of the antibiotics for which an effectiveness is specified for
        # this classification
        prob_tf_by_antibiotic = {
            'fast_breathing_pneumonia': {
                'Amoxicillin_tablet_or_suspension_3days': p['tf_3day_amoxicillin_for_fast_breathing_with_SpO2>=90%'],
                'Amoxicillin_tablet_or_suspension_7days':
                    p['tf_7day_amoxicillin_for_fast_breathing_pneumonia_in_young_infants'],
            },
            'chest_indrawing_pneumonia': {
                'Amoxicillin_tablet_or_suspension_5days': p['tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%'],
                'Amoxicillin_tablet_or_suspension_3days': p['tf_3day_amoxicillin_for_chest_indrawing_with_SpO2>=90%'],
            },
        }[classification]

        if antibiotic_provided in prob_tf_by_antibiotic:
            return min(1.0, prob_tf_by_antibiotic[antibiotic_provided])
        elif antibiotic_provided in self.module.antibiotics:
            return min(1.0, min(prob_tf_by_antibiotic.values()))
        raise ValueError('Unrecognised antibiotic.')

# ---------------------------------------------------------------------------------------------------------
#   DISEASE MODULE EVENTS
# ---------------------------------------------------------------------------------------------------------


class AlriPollingEvent(RegularEvent, PopulationScopeEventMixin):
    """This is the main event that runs the acquisition of pathogens that cause Alri.
    It determines who is infected and when and schedules individual IncidentCase events to represent onset.

    A known issue is that Alri events are scheduled based on the risk of current age but occur a short time
    later when the children will be slightly older. This means that when comparing the model output with data, the
    model slightly under-represents incidence among younger age-groups and over-represents incidence among older
    age-groups. This is a small effect when the frequency of the polling event is high."""

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(months=module.parameters['main_polling_frequency']))

    @property
    def fraction_of_year_between_polling_event(self):
        """Return the fraction of a year that elapses between polling event. This is used to adjust the risk of
        infection"""
        return (self.sim.date + self.frequency - self.sim.date) / pd.Timedelta(days=DAYS_IN_YEAR)

    def get_probs_of_acquiring_pathogen(self, interval_as_fraction_of_a_year: float):
        """Return the probability of each person in the dataframe acquiring each pathogen, during the time interval
        specified (as fraction of a year)."""
        df = self.sim.population.props
        m = self.module

        # Compute the incidence rate for each person getting Alri and then convert into a probability
        # getting all children that do not currently have an Alri episode (never had or last episode resolved)
        mask_could_get_new_alri_event = (
            df.is_alive & (df.age_years < m.parameters['child_age_threshold']) & ~df.ri_current_infection_status &
            ((df.ri_end_of_current_episode < self.sim.date) | pd.isnull(df.ri_end_of_current_episode))
        )

        # Compute the incidence rate for each person acquiring Alri
        df_could_get_new_alri_event = df.loc[mask_could_get_new_alri_event]
        inc_of_acquiring_alri = pd.DataFrame(index=df_could_get_new_alri_event.index)
        for pathogen in m.all_pathogens:
            inc_of_acquiring_alri[pathogen] = m.models.compute_risk_of_acquisition(
                pathogen=pathogen, df=df_could_get_new_alri_event)

        return 1 - np.exp(-inc_of_acquiring_alri * interval_as_fraction_of_a_year)

    def get_persons_for_new_alri(self) -> Dict:
        """Returns Dict of the form {<person_id>: <pathogen>} representing the persons who will become infected and with
        what pathogen."""
        # Get probabilities for each person of being infected with each pathogen, and sample to find outcomes (who is
        # infected and with what pathogen):
        probs_of_acquiring_pathogen = self.get_probs_of_acquiring_pathogen(
            interval_as_fraction_of_a_year=self.fraction_of_year_between_polling_event)
        return sample_outcome(probs=probs_of_acquiring_pathogen, rng=self.module.rng)

    def apply(self, population):
        """Determine who will become infected and schedule for them an AlriIncidentCase event"""
        for person_id, pathogen in self.get_persons_for_new_alri().items():
            self.sim.schedule_event(
                event=AlriIncidentCase(module=self.module, person_id=person_id, pathogen=pathogen),
                date=random_date(self.sim.date, self.sim.date + self.frequency - pd.DateOffset(days=1), self.module.rng)
            )


class AlriIncidentCase(Event, IndividualScopeEventMixin):
    """This Event is for the onset of the infection that causes Alri. It is scheduled by the AlriPollingEvent."""

    def __init__(self, module, person_id, pathogen):
        super().__init__(module, person_id=person_id)
        self.pathogen = pathogen

    def determine_nature_of_the_case(self, age_exact_years, sex, pathogen, va_hib_all_doses, va_pneumo_all_doses,
                                     un_clinical_acute_malnutrition) -> Dict:
        """Determine all the characteristics of this case: disease_type, bacterial_coinfection,
        duration_in_days_of_alri, date_of_outcome, episode_end, symptoms, complications, oxygen_saturation, will_die."""
        models = self.module.models
        params = self.module.parameters

        # ----------------- Determine the Alri disease type and bacterial coinfection for this case -----------------
        disease_type, bacterial_coinfection = models.determine_disease_type_and_secondary_bacterial_coinfection(
            age_exact_years=age_exact_years, pathogen=pathogen, va_hib_all_doses=va_hib_all_doses,
            va_pneumo_all_doses=va_pneumo_all_doses)

        # ----------------------- Duration of the Alri event and episode -----------------------
        duration_in_days_of_alri = self.module.rng.randint(1, params['max_alri_duration_in_days_without_treatment'])

        # Date for outcome (either recovery or death) with uncomplicated Alri
        date_of_outcome = self.module.sim.date + DateOffset(days=duration_in_days_of_alri)

        # Define 'episode end' date. This the date when this episode ends. It is the last possible data that any HSI
        # could affect this episode.
        episode_end = date_of_outcome + DateOffset(days=params['days_between_treatment_and_cure'])

        # ----------------------------------- Clinical Symptoms -----------------------------------
        symptoms_for_uncomplicated_disease = models.symptoms_for_disease(disease_type=disease_type)

        # ----------------------------------- Complications  -----------------------------------
        complications = models.get_complications_that_onset(
            disease_type=disease_type, primary_path_is_bacterial=(pathogen in self.module.pathogens['bacterial']),
            has_secondary_bacterial_inf=pd.notnull(bacterial_coinfection))
        oxygen_saturation = models.get_oxygen_saturation(complication_set=complications)

        # The set of symptoms consistent with the set of complications that are onset
        symptoms_for_complications = set()
        for complication in complications:
            symptoms_for_complications.update(
                models.symptoms_for_complication(complication=complication, oxygen_saturation=oxygen_saturation))

        all_symptoms = sorted(symptoms_for_uncomplicated_disease.union(symptoms_for_complications))

        # ----------------------------------- Whether Will Die  -----------------------------------
        will_die = models.will_die_of_alri(
            age_exact_years=age_exact_years, sex=sex, pathogen=pathogen, disease_type=disease_type,
            SpO2_level=oxygen_saturation, complications=complications, danger_signs=('danger_signs' in all_symptoms),
            un_clinical_acute_malnutrition=un_clinical_acute_malnutrition)

        return {'disease_type': disease_type, 'bacterial_coinfection': bacterial_coinfection,
                'duration_in_days_of_alri': duration_in_days_of_alri, 'date_of_outcome': date_of_outcome,
                'episode_end': episode_end, 'symptoms': all_symptoms, 'complications': complications,
                'oxygen_saturation': oxygen_saturation, 'will_die': will_die}

    def apply_characteristics_of_the_case(self, person_id, chars):
        """Update properties of the individual, impose symptoms and schedule events to reflect the characteristics of
        the case."""
        df = self.sim.population.props
        logging_event = self.module.logging_event

        # Update the properties in the dataframe:
        _chars = {
            'ri_current_infection_status': True, 'ri_primary_pathogen': self.pathogen,
            'ri_secondary_bacterial_pathogen': chars['bacterial_coinfection'], 'ri_disease_type': chars['disease_type'],
            'ri_SpO2_level': chars['oxygen_saturation'], 'ri_on_treatment': False,
            'ri_start_of_current_episode': self.sim.date, 'ri_scheduled_recovery_date': pd.NaT,
            'ri_scheduled_death_date': pd.NaT, 'ri_end_of_current_episode': chars['episode_end']}
        df.loc[person_id, _chars.keys()] = _chars.values()
        df.loc[person_id, [f"ri_complication_{_complication}" for _complication in chars['complications']]] = True

        # Impose symptoms
        self.module.sim.modules['SymptomManager'].change_symptom(
            person_id=person_id, symptom_string=chars['symptoms'], add_or_remove='+', disease_module=self.module)

        # Schedule death or recovery event
        event_class, cols_for_outcome_date_and_nat = (
            (AlriDeathEvent, ['ri_scheduled_death_date', 'ri_scheduled_recovery_date']) if chars['will_die']
            else (AlriNaturalRecoveryEvent, ['ri_scheduled_recovery_date', 'ri_scheduled_death_date'])
        )
        self.sim.schedule_event(event_class(self.module, person_id), chars['date_of_outcome'])
        df.loc[person_id, cols_for_outcome_date_and_nat] = [chars['date_of_outcome'], pd.NaT]

        # Log the incident case and the complications to the tracker
        logging_event.new_case(age=df.at[person_id, "age_years"], pathogen=self.pathogen)
        if set(chars['complications']).intersection(['pneumothorax', 'pleural_effusion', 'empyema', 'lung_abscess']):
            logging_event.new_pulmonary_complication_case()
        if 'sepsis' in chars['complications']:
            logging_event.new_systemic_complication_case()
        if 'hypoxaemia' in chars['complications']:
            logging_event.new_hypoxaemic_case()

    def apply(self, person_id):
        """Determines and enacts all the characteristics of the case (symotoms, complications, outcome)"""
        df = self.sim.population.props
        person = get_person_properties(
            df, person_id, ['age_exact_years', 'is_alive', 'sex', 'un_clinical_acute_malnutrition', 'va_hib_all_doses',
                'va_pneumo_all_doses'])

        # The event should not run if the person is not currently alive:
        if not person.is_alive:
            return

        # Get the characteristics of the case, and apply them to this case:
        chars = self.determine_nature_of_the_case(
            pathogen=self.pathogen, sex=person.sex, age_exact_years=person.age_exact_years,
            va_hib_all_doses=person.va_hib_all_doses, va_pneumo_all_doses=person.va_pneumo_all_doses,
            un_clinical_acute_malnutrition=person.un_clinical_acute_malnutrition)
        self.apply_characteristics_of_the_case(person_id=person_id, chars=chars)


class AlriNaturalRecoveryEvent(Event, IndividualScopeEventMixin):
    """This is the Natural Recovery event. It is scheduled by the AlriIncidentCase Event for someone who will recover
    from the infection even if no care received. It calls the 'end_infection' function."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        person = get_person_properties(
            self.sim.population.props, person_id, ['age_years', 'is_alive', 'ri_current_infection_status',
                'ri_primary_pathogen', 'ri_scheduled_death_date', 'ri_scheduled_recovery_date'])

        # Check if person (who is alive) should really recover:
        if person.is_alive and (
            person.ri_current_infection_status and
            (person.ri_scheduled_recovery_date == self.sim.date) and
            pd.isnull(person.ri_scheduled_death_date)
        ):
            # Log the recovery and end the episode:
            self.module.logging_event.new_recovered_case(age=person.age_years, pathogen=person.ri_primary_pathogen)
            self.module.end_episode(person_id=person_id)


class AlriCureEvent(Event, IndividualScopeEventMixin):
    """This is the cure event. It is scheduled by an HSI treatment event. It enacts the actual "cure" of the person
    that is caused (after some delay) by the treatment administered."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        person = get_person_properties(
            self.sim.population.props, person_id, ['age_years', 'is_alive', 'ri_current_infection_status',
                                                   'ri_primary_pathogen'])

        # Check if person (who is alive) should really be cured:
        if person.is_alive and person.ri_current_infection_status:
            # Log the cure and end the episode:
            self.module.logging_event.new_cured_case(age=person.age_years, pathogen=person.ri_primary_pathogen)
            self.module.end_episode(person_id=person_id)


class AlriDeathEvent(Event, IndividualScopeEventMixin):
    """This Event is for the death of someone that is caused by the infection with a pathogen that causes Alri."""

    def __init__(self, module, person_id):
        super().__init__(module, person_id=person_id)

    def apply(self, person_id):
        person = get_person_properties(
            self.sim.population.props, person_id, ['age_years', 'is_alive', 'ri_SpO2_level',
                'ri_current_infection_status', 'ri_primary_pathogen', 'ri_scheduled_death_date',
                'ri_scheduled_recovery_date'])

        # Check if person (who is alive) should really die of Alri:
        if person.is_alive and (
            person.ri_current_infection_status and
            (person.ri_scheduled_death_date == self.sim.date) and
            pd.isnull(person.ri_scheduled_recovery_date)
        ):
            # Do the death, and log the death in the Alri logging system
            pathogen = person.ri_primary_pathogen
            self.module.sim.modules['Demography'].do_death(
                individual_id=person_id, cause='ALRI_' + pathogen, originating_module=self.module)
            self.module.logging_event.new_death(age=person.age_years, pathogen=pathogen,
                                                sp02_level=person.ri_SpO2_level)


# ---------------------------------------------------------------------------------------------------------
# ==================================== HEALTH SYSTEM INTERACTION EVENTS ===================================
# ---------------------------------------------------------------------------------------------------------

class HSI_Alri_Treatment(HSI_Event, IndividualScopeEventMixin):
    """HSI event for treating uncomplicated pneumonia. This event runs for every presentation and represents all the
    interactions with the healthcare system at all the levels."""

    def __init__(self, module: Module, person_id: int, facility_level: str = "0", inpatient: bool = False,
                 is_followup_following_treatment_failure: bool = False):
        super().__init__(module, person_id=person_id)
        self._treatment_id_stub = 'Alri_Pneumonia_Treatment'
        self._facility_levels = ("0", "1a", "1b", "2")  # Health facility levels at which care may be provided
        assert facility_level in self._facility_levels
        self.is_followup_following_treatment_failure = is_followup_following_treatment_failure

        if not inpatient:
            self._as_out_patient(facility_level)
        else:
            self._as_in_patient(facility_level)

        if person_id is not None:
            self._age_exact_years = self.sim.population.props.at[person_id, 'age_exact_years']

    def _as_out_patient(self, facility_level):
        """Cast this HSI as an out-patient appointment."""
        self.TREATMENT_ID = f'{self._treatment_id_stub}_Outpatient'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({
            ('ConWithDCSA' if facility_level == '0' else 'Under5OPD'): 1})
        self.ACCEPTED_FACILITY_LEVEL = facility_level
        assert not self.is_followup_following_treatment_failure, 'Follow-up appointment cannot be an outpatient appt.'

    def _as_in_patient(self, facility_level):
        """Cast this HSI as an in-patient appointment."""
        self.TREATMENT_ID = \
            f'{self._treatment_id_stub}_Inpatient{"_Followup" if self.is_followup_following_treatment_failure else ""}'
        self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
        self.ACCEPTED_FACILITY_LEVEL = facility_level
        self.BEDDAYS_FOOTPRINT = self.make_beddays_footprint(
            {'general_bed': self.module.parameters['inpatient_bed_days']})

    def _schedule_copy(self, facility_level, inpatient, topen, tclose, **kwargs):
        """Schedule a copy of this event (for the same person) with the specified characteristics."""
        self.sim.modules['HealthSystem'].schedule_hsi_event(
            HSI_Alri_Treatment(module=self.module, person_id=self.target, inpatient=inpatient,
                               facility_level=facility_level, **kwargs),
            topen=topen, tclose=tclose, priority=0)

    def _refer_to_next_level_up(self):
        """Schedule this event to occur again today at the next level-up (if there is a next level-up)."""
        idx_of_next_level_up = self._facility_levels.index(self.ACCEPTED_FACILITY_LEVEL) + 1
        if idx_of_next_level_up < len(self._facility_levels):
            self._schedule_copy(
                facility_level=self._facility_levels[idx_of_next_level_up],
                inpatient=self._is_as_in_patient,
                topen=self.sim.date,
                tclose=self.sim.date + pd.DateOffset(days=self.module.parameters['treatment_window_days']))

    def _refer_to_become_inpatient(self):
        """Schedule a copy of this event to occur today at this level as an in-patient appointment, at the higher level
        of the current level and level '1b'."""
        self._schedule_copy(facility_level='1b' if self.ACCEPTED_FACILITY_LEVEL in ('0', '1a', '1b') else '2',
                            inpatient=True, topen=self.sim.date, tclose=self.sim.date + pd.DateOffset(days=1))

    def _schedule_follow_up_following_treatment_failure(self):
        """Schedule a copy of this event to occur as a 'follow-up' appointment at this level
        (if above "0") and as an in-patient."""
        self._schedule_copy(
            facility_level=self.ACCEPTED_FACILITY_LEVEL if self.ACCEPTED_FACILITY_LEVEL != "0" else "1a",
            inpatient=True,
            is_followup_following_treatment_failure=True,
            topen=self.sim.date + pd.DateOffset(days=self.module.parameters['follow_up_appointment_days']),
            tclose=None)

    @property
    def _is_as_in_patient(self):
        """True if this HSI_Event is cast as an in-patient appointment"""
        return 'Inpatient' in self.TREATMENT_ID

    def _get_cons(self, _arg: Union[str, Tuple[str]]) -> bool:
        """Checks availability of group (or groups) of consumables identified by a string (or tuple of strings).
         * If the argument is a string, True is returned if _all_ of the item_codes in that group are available.
         * If the argument is a tuple of strings, True is returned if, for _any_ of the groups identified by the
           strings, _all_ of the item_codes in that group are available. This is suitable if there is a preferred group
           of consumables to use, but one or more 'back-ups' that could be used if the first is not available (the
           groups are checked in turn, until one is found to be available)."""
        if not isinstance(_arg, (str, tuple)):
            raise ValueError("Argument is neither a tuple not a string.")
        return any(self.get_consumables(self.module.consumables_used_in_hsi[item_group_str])
                   for item_group_str in ((_arg,) if isinstance(_arg, str) else _arg))

    def _assess_and_treat(self, age_exact_years, oxygen_saturation, symptoms):
        """This routine is called in every HSI. It classifies the disease of the child and commissions treatment
        accordingly. For in-patients, provide treatments as though classification_for_treatment_decision =
        'danger_signs_pneumonia', as this is the reasonable clinical presumption for in-patients."""
        if not self._is_as_in_patient:
            # Assessment process if not an in-patient:
            classification_for_treatment_decision = self._get_disease_classification_for_treatment_decision(
                age_exact_years=age_exact_years, symptoms=symptoms, oxygen_saturation=oxygen_saturation,
                facility_level=self.ACCEPTED_FACILITY_LEVEL, use_oximeter=self._get_cons('Pulse_oximetry'))
            self._provide_bronchodilator_if_wheeze(facility_level=self.ACCEPTED_FACILITY_LEVEL, symptoms=symptoms)
        else:
            classification_for_treatment_decision = 'danger_signs_pneumonia'  # assumed for sbi for < 2 months

        self._do_action_given_classification(
            classification_for_treatment_decision=classification_for_treatment_decision,
            age_exact_years=age_exact_years, facility_level=self.ACCEPTED_FACILITY_LEVEL)

    def _has_staph_aureus(self):
        """Returns True if the person has Staph. aureus as either primary or secondary infection"""
        return 'Staph_aureus' in self.sim.population.props.loc[
            self.target, ['ri_primary_pathogen', 'ri_secondary_bacterial_pathogen']].to_list()

    def _get_imci_classification_based_on_symptoms(self, child_is_younger_than_2_months: bool, symptoms: list) -> str:
        """Based on age and symptoms, classify WHO-pneumonia severity (see
        `Alri.get_imci_classification_based_on_symptoms`)."""
        return self.module.get_imci_classification_based_on_symptoms(
            child_is_younger_than_2_months=child_is_younger_than_2_months, symptoms=symptoms)

    @staticmethod
    def _get_imci_classification_by_SpO2_measure(oxygen_saturation: bool) -> str:
        """Return classification based on age and oxygen_saturation. It will return one of: {
             'danger_signs_pneumonia',          <-- implies needs oxygen
             ''                                 <-- implies does not need oxygen
        }."""
        return 'danger_signs_pneumonia' if oxygen_saturation == '<90%' else ''

    def _get_classification_given_by_health_worker(self, imci_classification_based_on_symptoms: str,
                                                   facility_level: str) -> str:
        """Determine the classification of the disease that would be given by the health worker at a particular
        facility_level, allowing for the probability of incorrect classification. It will return one of: {
             <the argument provided for `imci_symptom_based_classification`>
             'cough_or_cold',
             'fast_breathing_pneumonia',
             'chest_indrawing_pneumonia'
        }."""
        rand = self.module.rng.random_sample
        rand_choice = self.module.rng.choice
        p = self.module.parameters
        imci_classification = imci_classification_based_on_symptoms

        if facility_level == "0":
            severe_classifications = ('chest_indrawing_pneumonia', 'danger_signs_pneumonia')
            non_severe_classifications = ('fast_breathing_pneumonia',)
            sensitivity_severe = p['sensitivity_of_classification_of_danger_signs_pneumonia_facility_level0']
            sensitivity_non_severe = p['sensitivity_of_classification_of_fast_breathing_pneumonia_facility_level0']
            severe_misclassified_as = 'fast_breathing_pneumonia'
            prob_severe_misclassified_as = p['prob_iCCM_severe_pneumonia_treated_as_fast_breathing_pneumonia']
        elif facility_level in ("1a", "1b", "2"):
            _level = "2" if facility_level == "2" else "1"
            severe_classifications = ('danger_signs_pneumonia',)
            non_severe_classifications = ('fast_breathing_pneumonia', 'chest_indrawing_pneumonia')
            sensitivity_severe = p[f'sensitivity_of_classification_of_severe_pneumonia_facility_level{_level}']
            sensitivity_non_severe = p[f'sensitivity_of_classification_of_non_severe_pneumonia_facility_level{_level}']
            severe_misclassified_as = 'chest_indrawing_pneumonia'
            prob_severe_misclassified_as = p['prob_IMCI_severe_pneumonia_treated_as_non_severe_pneumonia']
        else:
            raise ValueError(f"Facility Level not recognised: {facility_level}")

        if imci_classification in severe_classifications:
            classification = imci_classification if rand() < sensitivity_severe else rand_choice(
                [severe_misclassified_as, 'cough_or_cold'],
                p=[prob_severe_misclassified_as, 1.0 - prob_severe_misclassified_as])
        elif imci_classification in non_severe_classifications:
            classification = imci_classification if rand() < sensitivity_non_severe else 'cough_or_cold'
        elif imci_classification == "cough_or_cold":
            classification = "cough_or_cold"
        else:
            raise ValueError(f'Classification not recognised: {imci_classification}')

        assert classification in self.module.classifications
        return classification

    def _get_disease_classification_for_treatment_decision(self, age_exact_years, symptoms, oxygen_saturation,
                                                           facility_level, use_oximeter) -> str:
        """Returns the classification of disease for the purpose of treatment, which may be based on the results of the
         pulse oximetry (if available) or the health worker's own classification. It will be one of: {
                 'danger_signs_pneumonia',          (symptoms-based assessment OR spO2 assessment): implies need oxygen
                 'fast_breathing_pneumonia',        (symptoms-based assessment)
                 'chest_indrawing_pneumonia',       (symptoms-based assessment)
                 'cough_or_cold'                    (symptoms-based assessment)
         }."""
        if use_oximeter:
            self.add_equipment({'Pulse oximeter'})

        imci_classification_based_on_symptoms = self._get_imci_classification_based_on_symptoms(
            child_is_younger_than_2_months=age_exact_years < (2.0 / 12.0), symptoms=symptoms)

        imci_classification_by_SpO2_measure = self._get_imci_classification_by_SpO2_measure(
            oxygen_saturation=oxygen_saturation)

        hw_assigned_classification = self._get_classification_given_by_health_worker(
            imci_classification_based_on_symptoms=imci_classification_based_on_symptoms,
            facility_level=facility_level)

        # Final classification gives precedence to the spO2 measure if it can be used:
        _classification = imci_classification_by_SpO2_measure \
            if (use_oximeter and (imci_classification_by_SpO2_measure != '')) else hw_assigned_classification

        assert _classification in self.module.classifications
        return _classification

    def _do_action_given_classification(self, classification_for_treatment_decision, age_exact_years, facility_level):
        """Do the actions that are required given a particular classification and the current facility level. This
        entails referrals upwards and/or admission at in-patient, and when at the appropriate level, trying to provide
        the ideal treatment."""
        p = self.module.parameters

        def _try_treatment(antibiotic_indicated: Tuple[str], oxygen_indicated: bool) -> None:
            """Try to provide a `treatment_indicated` and refer to next level if the consumables are not available."""
            if antibiotic_indicated[0] != '':
                antibiotic_available = self._get_cons(antibiotic_indicated)
                antibiotic_provided = antibiotic_indicated[0] if antibiotic_available else ''
            else:
                antibiotic_available = True
                antibiotic_provided = ''

            oxygen_available = self._get_cons('Oxygen_Therapy')
            oxygen_provided = (oxygen_available and oxygen_indicated)

            # If individual is provided with oxygen / intravenous antibiotics, add used equipment
            if oxygen_provided:
                self.add_equipment({'Oxygen cylinder, with regulator', 'Nasal Prongs'})
            if antibiotic_provided in ('1st_line_IV_antibiotics',
                                       'Benzylpenicillin_gentamicin_therapy_for_severe_pneumonia'):
                self.add_equipment({'Infusion pump', 'Drip stand'})

            all_things_needed_available = antibiotic_available and (
                (oxygen_available and oxygen_indicated) or (not oxygen_indicated)
            )

            if (not all_things_needed_available) and (facility_level != '2'):
                # Something that is needed is not available -> Refer up if possible.
                self._refer_to_next_level_up()
            else:
                # Provide treatment with what is available
                treatment_outcome = self.module.do_effects_of_treatment_and_return_outcome(
                    person_id=self.target, antibiotic_provided=antibiotic_provided, oxygen_provided=oxygen_provided)
                if (treatment_outcome == 'failure') and (
                    self.module.rng.rand() < p['prob_for_followup_if_treatment_failure']
                ):
                    self._schedule_follow_up_following_treatment_failure()

        if classification_for_treatment_decision not in self.module.classifications:
            raise KeyError(classification_for_treatment_decision)

        if (classification_for_treatment_decision in ('chest_indrawing_pneumonia', 'danger_signs_pneumonia')) and (
            facility_level == '0'
        ):
            # Provide a consumable (ignoring availability) and refer patient to next level up.
            _ = self._get_cons('First_dose_oral_amoxicillin_for_referral')
            self._refer_to_next_level_up()
        elif (classification_for_treatment_decision == 'danger_signs_pneumonia') and not self._is_as_in_patient:
            _ = self._get_cons('First_dose_IM_antibiotics_for_referral')
            self._refer_to_become_inpatient()
        else:
            _try_treatment(**self.module._ultimate_treatment_indicated_for_patient(
                classification_for_treatment_decision=classification_for_treatment_decision,
                age_exact_years=age_exact_years))

    def _provide_bronchodilator_if_wheeze(self, facility_level, symptoms):
        """Provide bronchodilator if wheeze is among the symptoms"""
        if 'wheeze' in symptoms:
            # n.b. 'Brochodilator_and_Steroids' is never called, see issue 1172
            _ = self._get_cons('Inhaled_Brochodilator' if facility_level == '1a' else 'Brochodilator_and_Steroids')

    def do_on_follow_up_following_treatment_failure(self):
        """Things to do for a patient who is having this HSI following a failure of an earlier treatment.
        A further drug will be used but this will have no effect on the chance of the person dying."""
        if self._get_cons('2nd_line_Antibiotic_therapy_for_severe_staph_pneumonia' if self._has_staph_aureus()
                          else 'Ceftriaxone_therapy_for_severe_pneumonia'):
            self.add_equipment({'Infusion pump', 'Drip stand'})

    def apply(self, person_id, squeeze_factor):
        """Assess and attempt to treat the person."""
        if self.is_followup_following_treatment_failure:
            self.do_on_follow_up_following_treatment_failure()
            return

        # Do nothing if the person is not currently infected and currently experiencing an episode
        person = get_person_properties(
            self.sim.population.props, person_id, ['age_exact_years', 'ri_SpO2_level',
                'ri_current_infection_status', 'ri_end_of_current_episode', 'ri_on_treatment',
                'ri_start_of_current_episode'])
        if not person.ri_current_infection_status and (
            person.ri_start_of_current_episode <= self.sim.date <= person.ri_end_of_current_episode
        ):
            return

        # Do nothing if the persons does not have indicating symptoms, or if the person is already on treatment
        symptoms = self.sim.modules['SymptomManager'].has_what(person_id=person_id)
        if (not {'cough', 'difficult_breathing'}.intersection(symptoms)) or person.ri_on_treatment:
            return self.make_appt_footprint({})

        # If the HSI is at level 0 and is for a child aged less than 2 months, refer to the next level.
        if (self.ACCEPTED_FACILITY_LEVEL == '0') and (person.age_exact_years < 2.0 / 12.0):
            self._refer_to_next_level_up()

        # Attempt treatment:
        self._assess_and_treat(age_exact_years=person.age_exact_years, symptoms=symptoms,
                               oxygen_saturation=person.ri_SpO2_level)

    def never_ran(self):
        """If this event never ran, refer to next level up."""
        self._refer_to_next_level_up()


# ---------------------------------------------------------------------------------------------------------
#   LOGGING EVENTS
# ---------------------------------------------------------------------------------------------------------

class AlriLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """This Event logs the number of incident cases that have occurred since the previous logging event.
    Analysis scripts expect that the frequency of this logging event is once per year."""

    def __init__(self, module):
        # This event to occur every year
        self.repeat = 12
        super().__init__(module, frequency=DateOffset(months=self.repeat))

        # initialise trakcers of incident cases, new recoveries, new treatments and deaths due to ALRI
        age_grps = {**{0: "0", 1: "1", 2: "2-4", 3: "2-4", 4: "2-4"}, **{x: "5+" for x in range(5, 100)}}

        self.trackers = {
            **{k: Tracker(age_grps=age_grps, pathogens=self.module.all_pathogens)
               for k in ('incident_cases', 'recovered_cases', 'cured_cases', 'deaths')},
            **{k: Tracker() for k in ('deaths_among_persons_with_SpO2<90%', 'seeking_care', 'treated',
                                      'pulmonary_complication_cases', 'systemic_complication_cases',
                                      'hypoxaemic_cases')}
        }

    def _add_one(self, tracker, **kwargs):
        self.trackers[tracker].add_one(**kwargs)

    new_case = partialmethod(_add_one, 'incident_cases')
    new_recovered_case = partialmethod(_add_one, 'recovered_cases')
    new_cured_case = partialmethod(_add_one, 'cured_cases')
    new_seeking_care = partialmethod(_add_one, 'seeking_care')
    new_treated = partialmethod(_add_one, 'treated')
    new_pulmonary_complication_case = partialmethod(_add_one, 'pulmonary_complication_cases')
    new_systemic_complication_case = partialmethod(_add_one, 'systemic_complication_cases')
    new_hypoxaemic_case = partialmethod(_add_one, 'hypoxaemic_cases')

    def new_death(self, **kwargs):
        self.trackers['deaths'].add_one(age=kwargs['age'], pathogen=kwargs['pathogen'])
        if kwargs['sp02_level'] == '<90%':
            self.trackers['deaths_among_persons_with_SpO2<90%'].add_one()

    def apply(self, population):
        """
        Log:
        1) Number of new cases, by age-group and by pathogen since the last logging event
        2) Total number of cases, recovery, treatments and deaths since the last logging event
        """
        logger.info(
            key='incidence_count_by_age_and_pathogen',
            data=self.trackers['incident_cases'].report_current_counts(),
            description='Pathogens incident case counts since last logging event'
        )
        logger.info(
            key='event_counts',
            data={k: v.report_current_total() for k, v in self.trackers.items()},
            description='Counts of trackers since last logging event'
        )

        # 3) Reset the trackers
        for tracker in self.trackers.values():
            tracker.reset()


class Tracker:
    """Helper class to be a counter for number of events occurring by age-group and by pathogen."""

    def __init__(self, age_grps: Dict = None, pathogens: List = None):
        """Create and initialise tracker"""
        self.pathogens = [] if pathogens is None else pathogens
        self.age_grps_lookup = {} if age_grps is None else age_grps
        self.unique_age_grps = sorted(set(self.age_grps_lookup.values()))
        self.tracker = None
        self.reset()

    def reset(self):
        """Produce a dict of the form: { <Age-Grp>: {<Pathogen>: <Count>} } if age-groups and pathogens are specified;
        otherwise the tracker is an integer."""
        if self.unique_age_grps and self.pathogens:
            self.tracker = {age: dict(zip(self.pathogens, [0] * len(self.pathogens))) for age in self.unique_age_grps}
        else:
            self.tracker = 0

    def add_one(self, age=None, pathogen=None):
        """Increment counter by one for a specific age and pathogen"""
        if (age is None) and (pathogen is None):
            # increment by one, not specifically by age and pathogen:
            self.tracker += 1
        else:
            # increment by one, specifically by age and pathogen:
            assert age in self.age_grps_lookup, 'Age not recognised'
            assert pathogen in self.pathogens, 'Pathogen not recognised'
            self.tracker[self.age_grps_lookup[age]][pathogen] += 1

    def report_current_counts(self):
        return self.tracker

    def report_current_total(self):
        if not isinstance(self.tracker, int):
            return sum(sum(counts.values()) for counts in self.tracker.values())
        return self.tracker


# ---------------------------------------------------------------------------------------------------------
#   DEBUGGING / TESTING EVENTS
# ---------------------------------------------------------------------------------------------------------

class AlriCheckPropertiesEvent(RegularEvent, PopulationScopeEventMixin):
    """This event runs daily and checks properties are in the right configuration. Only use whilst debugging!"""

    def __init__(self, module):
        super().__init__(module, frequency=DateOffset(days=1))

    def apply(self, population):
        self.module.check_properties()


class AlriIndividualLoggingEvent(RegularEvent, PopulationScopeEventMixin):
    """This Event logs the daily occurrence to a single individual child."""

    def __init__(self, module):
        # This logging event to occur every day
        super().__init__(module, frequency=DateOffset(days=1))
        self.person_id = self.module.log_individual
        assert self.person_id in module.sim.population.props.index, 'The person identified to be logged does not exist.'

    def apply(self, population):
        """Log all properties for this module"""
        if self.person_id is not None:
            df = self.sim.population.props
            logger.info(
                key='log_individual',
                data=df.loc[self.person_id, self.module.PROPERTIES.keys()].to_dict(),
                description='Properties for one person (the first under-five-year-old in the dataframe), each day.'
            )


class AlriPropertiesOfOtherModules(Module):
    """For the purpose of the testing, this module generates the properties upon which the Alri module relies"""

    INIT_DEPENDENCIES = {'Demography'}

    # Though this module provides some properties from NewbornOutcomes we do not list
    # NewbornOutcomes in the ALTERNATIVE_TO set to allow using in conjunction with
    # SimplifiedBirths which can also be used as an alternative to NewbornOutcomes
    ALTERNATIVE_TO = {'Hiv', 'Epi', 'Wasting'}

    PROPERTIES = {key: Property(type_, *spec) for key, type_, *spec in (
        ('hv_inf', Types.BOOL, 'temporary property'),
        ('hv_art', Types.CATEGORICAL, 'temporary property', ['not', 'on_VL_suppressed', 'on_not_VL_suppressed']),
        ('nb_low_birth_weight_status', Types.CATEGORICAL, 'temporary property',
         ['extremely_low_birth_weight', 'very_low_birth_weight', 'low_birth_weight', 'normal_birth_weight']),
        ('nb_breastfeeding_status', Types.CATEGORICAL, 'temporary property', ['none', 'non_exclusive', 'exclusive']),
        ('va_pneumo_all_doses', Types.BOOL, 'temporary property'),
        ('va_hib_all_doses', Types.BOOL, 'temporary property'),
        ('va_measles_all_doses', Types.BOOL, 'temporary property'),
        ('un_clinical_acute_malnutrition', Types.CATEGORICAL, 'temporary property', ['MAM', 'SAM', 'well']),
    )}

    # Values given to the properties at initialisation and at birth
    _default_values = {'hv_inf': False, 'hv_art': 'not', 'nb_low_birth_weight_status': 'normal_birth_weight',
                       'nb_breastfeeding_status': 'non_exclusive', 'va_pneumo_all_doses': False,
                       'va_hib_all_doses': False, 'va_measles_all_doses': False,
                       'un_clinical_acute_malnutrition': 'well'}

    def read_parameters(self, resourcefilepath: Optional[Path] = None):
        pass

    def initialise_population(self, population):
        df = population.props
        for prop, value in self._default_values.items():
            df.loc[df.is_alive, prop] = value

    def initialise_simulation(self, sim):
        pass

    def on_birth(self, mother, child):
        df = self.sim.population.props
        for prop, value in self._default_values.items():
            df.at[child, prop] = value


class AlriIncidentCase_Lethal_DangerSigns_Pneumonia(AlriIncidentCase):
    """This Event can be used for testing and is a drop-in replacement of `AlriIncidentCase`. It always produces an
    infection that will be lethal and should be classified as 'danger_signs_pneumonia'"""

    def apply(self, person_id):
        _apply_characteristics_of_test_case(self, person_id, symptoms=['cough', 'chest_indrawing', 'danger_signs'],
                                            oxygen_saturation="<90%", will_die=True)
        assert 'danger_signs_pneumonia' == self.module.get_imci_classification_based_on_symptoms(
            child_is_younger_than_2_months=self.sim.population.props.at[person_id, 'age_exact_years'] < (2.0 / 12.0),
            symptoms=self.sim.modules['SymptomManager'].has_what(person_id=person_id)
        )


class AlriIncidentCase_NonLethal_Fast_Breathing_Pneumonia(AlriIncidentCase):
    """This Event can be used for testing and is a drop-in replacement of `AlriIncidentCase`. It always produces an
    infection that will be non-lethal and should be classified as a fast_breathing_pneumonia."""

    def apply(self, person_id):
        _apply_characteristics_of_test_case(self, person_id, symptoms=['cough', 'tachypnoea'],
                                            oxygen_saturation=">=93%", will_die=False)
        assert 'fast_breathing_pneumonia' == self.module.get_imci_classification_based_on_symptoms(
            child_is_younger_than_2_months=False,
            symptoms=self.sim.modules['SymptomManager'].has_what(person_id=person_id)
        )


def _apply_characteristics_of_test_case(event, person_id, symptoms, oxygen_saturation, will_die):
    """Apply the characteristics of a pneumonia case with hypoxaemia that lasts 10 days (for the test versions of
    `AlriIncidentCase`)."""
    date = event.module.sim.date
    event.apply_characteristics_of_the_case(
        person_id=person_id,
        chars={
            'disease_type': 'pneumonia',
            'bacterial_coinfection': np.nan,
            'duration_in_days_of_alri': 10,
            'date_of_outcome': date + DateOffset(days=10),
            'episode_end': date + DateOffset(days=10 + event.module.parameters['days_between_treatment_and_cure']),
            'symptoms': symptoms,
            'complications': ['hypoxaemia'],
            'oxygen_saturation': oxygen_saturation,
            'will_die': will_die,
        }
    )


_TREATMENT_FAILURE_PARAMETERS = [
    'tf_1st_line_antibiotic_for_severe_pneumonia',
    'tf_2nd_line_antibiotic_for_severe_pneumonia',
    'tf_3day_amoxicillin_for_fast_breathing_with_SpO2>=90%',
    'tf_3day_amoxicillin_for_chest_indrawing_with_SpO2>=90%',
    'tf_5day_amoxicillin_for_chest_indrawing_with_SpO2>=90%',
    'tf_7day_amoxicillin_for_fast_breathing_pneumonia_in_young_infants',
    'tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2>=90%',
    'tf_oral_amoxicillin_only_for_severe_pneumonia_with_SpO2<90%',
    'tf_oral_amoxicillin_only_for_non_severe_pneumonia_with_SpO2<90%',
]


def _make_hw_diagnosis_perfect(alri_module):
    """Modify the parameters of an instance of the Alri module so that sensitivity of all diagnosis steps is perfect."""
    alri_module.parameters.update({
        f'sensitivity_of_classification_of_{classification}_pneumonia_facility_level{level}': 1.0
        for classification, level in (('fast_breathing', 0), ('danger_signs', 0), ('non_severe', 1), ('severe', 1),
                                      ('non_severe', 2), ('severe', 2))})


def _make_treatment_perfect(alri_module):
    """Modify the parameters of an instance of the Alri module so that treatment is perfectly effective (the
    probability of treatment failure is 0.0)."""
    alri_module.parameters.update(dict.fromkeys(_TREATMENT_FAILURE_PARAMETERS, 0.0))


def _make_treatment_ineffective(alri_module):
    """Modify the parameters of an instance of the Alri module so that treatment is completely ineffective (the
    probability of treatment failure is 1.0)."""
    alri_module.parameters.update(dict.fromkeys(_TREATMENT_FAILURE_PARAMETERS, 1.0))


def _make_treatment_and_diagnosis_perfect(alri_module):
    """Modify the parameters of an instance of the Alri module so that treatment and diagnosis is perfect."""
    _make_hw_diagnosis_perfect(alri_module)
    _make_treatment_perfect(alri_module)


def _make_high_risk_of_death(alri_module):
    """Modify the parameters of an instance of the Alri module so that the risk of death is high."""
    params = alri_module.parameters
    params['base_odds_death_ALRI_age<2mo'] *= 5.0
    params['base_odds_death_ALRI_age2_59mo'] *= 5.0
