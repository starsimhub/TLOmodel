"""
Road traffic injuries (as TLO's `tlo.methods.rti`): each month some people are in a crash (by age, sex and drinking);
a few die on the scene, the rest get one injury in each of 1-8 body regions, with an injury severity score (ISS) and
a maximum AIS (MAIS). Those with an ISS of 5 or more have an emergency symptom, the rest a non-emergency one. Those
who come to a first appointment go on to a medical intervention, which plans each injury's treatment (surgery, a cast,
open-fracture care, healing with time) and schedules it, with pain relief, sutures, burn care and tetanus vaccines.
Each treated injury heals on its own day, when its disability weight is removed; some are permanent. People can die
after treatment (by ISS), or, untreated, a week after the crash (by MAIS).

TLO keeps a person's injury codes in 8 columns, `rt_injury_1`..`rt_injury_8`, each with a day to remove its disability
weight (`rt_date_to_remove_daly_<k>`); they are kept as 8 categorical states and 8 dates. A person has at most one
injury in each body region, so each code is in at most one column, and TLO's lists of injury codes waiting for each
treatment (`rt_injuries_to_cast` etc.) are kept as bitmasks of the columns holding them.
"""
import numpy as np
import pandas as pd
import starsim as ss
from tlo import logging

from tlo.core import Cause, Module, read_pars, resources
from tlo.methods.epilepsy import tlo_rows
from tlo.methods.healthsystem import HSI
from tlo.methods.symptommanager import Symptom

__all__ = ['RTI']

logger = logging.getLogger('tlo.methods.rti')
logger.setLevel(logging.INFO)

COLS = range(8)
REGIONS = ['head', 'face', 'neck', 'thorax', 'abdomen', 'spine', 'upper_ex', 'lower_ex'] # Body regions 1-8, as in the parameter names
# Each injury: code, region, category, AIS, MAIS, and its disability weight untreated and treated (if it changes), in
# TLO's order within each region (which sets the draws); the weights are TLO's `daly_wt_<name>`, '+' for a sum
INJURY_TABLE = """
112 1 1 2 3 unspecified_skull_fracture
113 1 1 3 4 basilar_skull_fracture
133a 1 3 3 4 subarachnoid_hematoma
133b 1 3 3 4 brain_contusion
133c 1 3 3 4 intraventricular_haemorrhage
133d 1 3 3 4 subgaleal_hematoma
134a 1 3 4 5 epidural_hematoma
134b 1 3 4 5 subdural_hematoma
135 1 3 5 6 diffuse_axonal_injury
1101 1 10 1 2 facial_soft_tissue_injury
1114 1 11 4 5 burns_greater_than_20_percent_body_area
211 2 1 1 2 facial_fracture
212 2 1 2 3 facial_fracture
241 2 4 1 2 facial_soft_tissue_injury
2101 2 10 1 2 facial_soft_tissue_injury
2114 2 11 4 5 burns_greater_than_20_percent_body_area
291 2 9 1 2 eye_injury
3101 3 10 1 2 facial_soft_tissue_injury
3113 3 11 3 4 burns_less_than_20_percent_body_area_without_treatment burns_less_than_20_percent_body_area_with_treatment
342 3 4 2 3 neck_internal_bleeding
343 3 4 3 4 neck_internal_bleeding
361 3 6 1 2 neck_internal_bleeding
363 3 6 3 4 neck_internal_bleeding
322 3 2 2 3 neck_dislocation
323 3 2 3 4 neck_dislocation
4101 4 10 1 2 facial_soft_tissue_injury
4113 4 11 3 4 burns_less_than_20_percent_body_area_without_treatment burns_less_than_20_percent_body_area_with_treatment
461 4 6 1 2 chest_wall_bruises_hematoma
463 4 6 3 4 hemothorax
453a 4 5 3 4 diaphragm_rupture
453b 4 5 3 4 lung_contusion
412 4 1 2 3 rib_fracture
414 4 1 4 5 flail_chest
441 4 4 1 2 closed_pneumothorax
442 4 4 2 3 surgical_emphysema
443 4 4 3 4 open_pneumothorax
5101 5 10 1 2 facial_soft_tissue_injury
5113 5 11 3 4 burns_less_than_20_percent_body_area_without_treatment burns_less_than_20_percent_body_area_with_treatment
552 5 5 2 3 abd_internal_organ_injury
553 5 5 3 4 abd_internal_organ_injury
554 5 5 4 5 abd_internal_organ_injury
612 6 1 2 3 vertebrae_fracture
673a 6 7 3 4 spinal_cord_lesion_neck_without_treatment spinal_cord_lesion_neck_with_treatment
673b 6 7 3 4 spinal_cord_lesion_below_neck_without_treatment spinal_cord_lesion_below_neck_with_treatment
674a 6 7 4 5 spinal_cord_lesion_neck_without_treatment spinal_cord_lesion_neck_with_treatment
674b 6 7 4 5 spinal_cord_lesion_below_neck_without_treatment spinal_cord_lesion_below_neck_with_treatment
675a 6 7 5 6 spinal_cord_lesion_neck_without_treatment spinal_cord_lesion_neck_with_treatment
675b 6 7 5 6 spinal_cord_lesion_below_neck_without_treatment spinal_cord_lesion_below_neck_with_treatment
676 6 7 6 6 spinal_cord_lesion_neck_without_treatment spinal_cord_lesion_neck_with_treatment
7101 7 10 1 2 facial_soft_tissue_injury
7113 7 11 3 4 burns_less_than_20_percent_body_area_without_treatment burns_less_than_20_percent_body_area_with_treatment
712a 7 1 2 3 clavicle_scapula_humerus_fracture
712b 7 1 2 3 hand_wrist_fracture_without_treatment hand_wrist_fracture_with_treatment
712c 7 1 2 3 radius_ulna_fracture_short_term_with_without_treatment
722 7 2 2 3 dislocated_shoulder
782a 7 8 2 3 amputated_finger
782b 7 8 2 3 unilateral_arm_amputation_without_treatment unilateral_arm_amputation_with_treatment
782c 7 8 2 3 amputated_thumb
783 7 8 3 4 bilateral_arm_amputation_without_treatment bilateral_arm_amputation_with_treatment
8101 8 10 1 2 facial_soft_tissue_injury
8113 8 11 3 4 burns_less_than_20_percent_body_area_without_treatment burns_less_than_20_percent_body_area_with_treatment
811 8 1 1 2 foot_fracture_short_term_with_without_treatment
813do 8 1 3 4 foot_fracture_short_term_with_without_treatment+facial_soft_tissue_injury
812 8 1 2 3 patella_tibia_fibula_fracture_without_treatment patella_tibia_fibula_fracture_with_treatment
813eo 8 1 3 4 patella_tibia_fibula_fracture_without_treatment+facial_soft_tissue_injury
813a 8 1 3 4 hip_fracture_short_term_with_without_treatment hip_fracture_long_term_with_treatment
813b 8 1 3 4 pelvis_fracture_short_term pelvis_fracture_long_term
813bo 8 1 3 4 pelvis_fracture_short_term+facial_soft_tissue_injury pelvis_fracture_long_term+facial_soft_tissue_injury
813c 8 1 3 4 femur_fracture_short_term
813co 8 1 3 4 femur_fracture_short_term+facial_soft_tissue_injury
822a 8 2 2 3 dislocated_hip
822b 8 2 2 3 dislocated_knee
882 8 8 2 3 amputated_toes
883 8 8 3 4 unilateral_lower_limb_amputation_without_treatment unilateral_lower_limb_amputation_with_treatment
884 8 8 4 5 bilateral_lower_limb_amputation_without_treatment bilateral_lower_limb_amputation_with_treatment
"""
INJURIES = [line.split() for line in INJURY_TABLE.strip().splitlines()]
INJURY_CODES = ['none'] + [r[0] for r in INJURIES] + ['P' + c for c in ['133a', '133b', '133c', '133d', '134a', '134b', '135', '673a', '673b', '674a',
                                                                         '674b', '675a', '675b', '676', '782a', '782b', '782c', '783', '882', '883', '884']]
CODE = {c: i for i, c in enumerate(INJURY_CODES)}
BASE = np.array([CODE[c.lstrip('P')] for c in INJURY_CODES]) # A permanent code's injury
P_CODE = np.array([CODE.get('P' + c, i) for i, c in enumerate(INJURY_CODES)]) # An injury's permanent code (if it has one)
PERMANENT = {'673a', '673b', '674a', '674b', '675a', '675b', '676', '782a', '782b', '782c', '783', '882', '883', '884'} # Weights never removed
DALY_WEIGHTS = ( # The sequelae of TLO's daly_wt_<name> parameters, from 1674 in order
    'unspecified_skull_fracture basilar_skull_fracture epidural_hematoma subdural_hematoma subarachnoid_hematoma brain_contusion '
    'intraventricular_haemorrhage diffuse_axonal_injury subgaleal_hematoma midline_shift facial_fracture facial_soft_tissue_injury eye_injury '
    'neck_soft_tissue_injury neck_internal_bleeding neck_dislocation chest_wall_bruises_hematoma hemothorax lung_contusion diaphragm_rupture '
    'rib_fracture flail_chest chest_wall_laceration closed_pneumothorax open_pneumothorax surgical_emphysema abd_internal_organ_injury '
    'spinal_cord_lesion_neck_with_treatment spinal_cord_lesion_neck_without_treatment spinal_cord_lesion_below_neck_with_treatment '
    'spinal_cord_lesion_below_neck_without_treatment vertebrae_fracture clavicle_scapula_humerus_fracture hand_wrist_fracture_with_treatment '
    'hand_wrist_fracture_without_treatment radius_ulna_fracture_short_term_with_without_treatment radius_ulna_fracture_long_term_without_treatment '
    'dislocated_shoulder amputated_finger amputated_thumb unilateral_arm_amputation_with_treatment unilateral_arm_amputation_without_treatment '
    'bilateral_arm_amputation_with_treatment bilateral_arm_amputation_without_treatment foot_fracture_short_term_with_without_treatment '
    'foot_fracture_long_term_without_treatment patella_tibia_fibula_fracture_with_treatment patella_tibia_fibula_fracture_without_treatment '
    'hip_fracture_short_term_with_without_treatment hip_fracture_long_term_with_treatment hip_fracture_long_term_without_treatment '
    'pelvis_fracture_short_term pelvis_fracture_long_term femur_fracture_short_term femur_fracture_long_term_without_treatment dislocated_hip '
    'dislocated_knee amputated_toes unilateral_lower_limb_amputation_with_treatment unilateral_lower_limb_amputation_without_treatment '
    'bilateral_lower_limb_amputation_with_treatment bilateral_lower_limb_amputation_without_treatment burns_greater_than_20_percent_body_area '
    'burns_less_than_20_percent_body_area_with_treatment burns_less_than_20_percent_body_area_without_treatment').split()


def codes(*names):
    """ A lookup over code indices: which are among these codes (codes TLO lists that don't exist, such as '133', match nothing, as in TLO) """
    return np.isin(np.arange(len(INJURY_CODES)), [CODE[c] for c in names if c in CODE])


def days_table(d):
    """ A lookup over code indices of days (NaN where a code has none) """
    out = np.full(len(INJURY_CODES), np.nan)
    out[[CODE[c] for c in d]] = list(d.values())
    return out


NONE = 0
TBI = codes('133', '133a', '133b', '133c', '133d', '134', '134a', '134b', '135')
SPINE = codes('673', '673a', '673b', '674', '674a', '674b', '675', '675a', '675b', '676')
THORAX = codes('441', '443', '453', '453a', '453b')
AMPUTATION = codes('782', '782a', '782b', '782c', '783', '882', '883', '884')
LACERATION = codes('1101', '2101', '3101', '4101', '5101', '6101', '7101', '8101')
BURN_LIST = ['1114', '2114', '3113', '4113', '5113', '7113', '8113']
BURN = codes(*BURN_LIST)
OPEN_FRACTURE = codes('813bo', '813co', '813do', '813eo')
FRACTURE = codes('712a', '712b', '712c', '811', '812', '813a', '813b', '813c', '822a', '822b') # Treated by casts
SWAPPING = codes('712b', '812', '3113', '4113', '5113', '7113', '8113', '813a', '813b', 'P673a', 'P673b', 'P674a', 'P674b', 'P675a', 'P675b',
                 'P676', 'P782b', 'P783', 'P883', 'P884', '813bo', '813co', '813do', '813eo') # Codes whose weight changes when treated
IMAGING = codes('112', '113', '211', '212', '412', '414', '612', '712a', '712b', '712c', '811', '812', '813a', '813b', '813c', '822a', '822b', '813bo',
                '813co', '813do', '813eo', '673', '674', '675', '676', '322', '323', '722', '342', '343', '441', '443', '453', '133', '134', '135',
                '552', '553', '554', '361', '363', '461', '463')
CT_SCAN = codes('133', '134', '135', '552', '553', '554', '342', '343', '441', '443', '453', '361', '363', '461', '463')
MAJOR_SURGERY = codes('112', '811', '812', '813a', '813b', '813c', '133a', '133b', '133c', '133d', '134a', '134b', '135', '552', '553', '554', '342',
                      '343', '414', '361', '363', '782', '782a', '782b', '782c', '783', '822a', '882', '883', '884', 'P133a', 'P133b', 'P133c', 'P133d',
                      'P134a', 'P134b', 'P135', 'P782a', 'P782b', 'P782c', 'P783', 'P882', 'P883', 'P884')
SPINE_SURGERY = codes('673a', '673b', '674a', '674b', '675a', '675b', '676', 'P673a', 'P673b', 'P674', 'P674a', 'P674b', 'P675', 'P675a', 'P675b', 'P676')
THORACOSCOPY = codes('441', '443', '453', '453a', '453b', '463')
MINOR_SURGERY = codes('211', '212', '291', '241', '322', '323', '722', '811', '812', '813a', '813b', '813c')
INTERNAL_BLEEDING = codes('361', '363', '461', '463', '813bo', '813co', '813do', '813eo')
PAIN = [codes('1114', '2114', '3113', '4113', '5113', '7113', '8113', 'P782', 'P782a', 'P782b', 'P782c', 'P783', 'P882', 'P883', 'P884', '673', '673a',
              '673b', '674', '674a', '674b', '675', '675a', '675b', '676', 'P673', 'P673a', 'P673b', 'P674', 'P674a', 'P674b', 'P675', 'P675a',
              'P675b', 'P676', '552', '553', '554', '463', '453', '453a', '453b', '441', '443'),
        codes('112', '113', '211', '212', '412', '414', '612', '712', '712a', '712b', '712c', '811', '812', '813', '813a', '813b', '813c', '322', '323',
              '722', '822', '822a', '822b', '342', '343', '361', '363', '461', '813bo', '813co', '813do', '813eo'),
        codes('1101', '2101', '3101', '4101', '5101', '7101', '8101', '241', '133', '133a', '133b', '133c', '133d', '134', '134a', '134b', '135', 'P133',
              'P133a', 'P133b', 'P133c', 'P133d', 'P134', 'P134a', 'P134b', 'P135', '291', '442')]
PAIN_LEVELS = ['severe', 'moderate', 'mild']
NO_TREATMENT_DAYS = days_table({'112': 49, '113': 49, '1101': 7, '211': 49, '212': 49, '241': 7, '2101': 7, '291': 7, '342': 42, '343': 42, '361': 7,
                                '363': 14, '322': 42, '323': 42, '3101': 7, '3113': 56, '412': 35, '414': 365, '461': 7, '463': 14, '453a': 84,
                                '453b': 84, '441': 14, '442': 14, '4101': 7, '552': 90, '553': 90, '554': 90, '5101': 7, '5113': 56, '612': 63,
                                '712a': 70, '712b': 70, '722': 84, '7101': 7, '7113': 56, '813do': 240, '811': 70, '812': 70, '813eo': 240,
                                '813bo': 240, '813co': 240, '822a': 60, '822b': 180, '8101': 7, '8113': 56})
HEAL_WITH_TIME_DAYS = days_table({'322': 42, '323': 42, '722': 84, '822a': 60, '112': 49, '113': 49, '412': 35, '612': 63, '812': 63, '813a': 63,
                                  '813b': 63, '813c': 63, '552': 90, '553': 90, '554': 90, '442': 7, '461': 14})
MAJOR_SURGERY_DAYS = days_table({'112': 42, '552': 90, '553': 90, '554': 90, '822a': 270, '811': 63, '812': 63, '813a': 270, '813b': 70, '813c': 120,
                                 '133a': 42, '133b': 42, '133c': 42, '133d': 42, '134a': 42, '134b': 42, '135': 42, '342': 42, '343': 42, '414': 365,
                                 '441': 14, '443': 14, '453a': 42, '453b': 42, '361': 7, '363': 7, '463': 7})
MINOR_SURGERY_DAYS = days_table({'322': 180, '323': 180, '722': 49, '211': 49, '212': 49, '291': 7, '241': 7, '811': 63, '812': 63, '813a': 63,
                                 '813b': 63, '813c': 63})
# The treatment plan options for each injury, in TLO's order: [(chance, plan)], with chances as parameters or numbers
MAJOR, MINOR, CAST, HWT, OPEN = 'major', 'minor', 'cast', 'HWT', 'open'
TBI_PLAN = [('prob_TBI_require_craniotomy', MAJOR), ('1-prob_TBI_require_craniotomy', HWT)]
LAPAROTOMY = [('prob_exploratory_laparotomy', MAJOR), ('1-prob_exploratory_laparotomy', HWT)]
DISLOCATION = [('prob_dislocation_requires_surgery', MINOR), ('1-prob_dislocation_requires_surgery', HWT)]
FEMUR = [('prob_femural_fracture_require_major_surgery', MAJOR), ('prob_femural_fracture_require_minor_surgery', MINOR),
         ('prob_femural_fracture_require_cast', CAST), ('prob_femural_fracture_require_traction', HWT), ('prob_femural_fracture_require_amputation', MAJOR)]
TREATMENT_PLANS = {
    '112': [('prob_depressed_skull_fracture', MAJOR), ('1-prob_depressed_skull_fracture', HWT)], '113': [(1, HWT)], '211': [(1, MINOR)],
    '212': [(1, MINOR)], '412': [(1, HWT)], '414': [(1, MAJOR)],
    '811': [('prob_foot_frac_require_cast', CAST), ('prob_foot_frac_require_maj_surg', MAJOR), ('prob_foot_frac_require_min_surg', MINOR),
            ('prob_foot_frac_require_amp', MAJOR)],
    '812': [('prob_tib_fib_frac_require_cast', CAST), ('prob_tib_fib_frac_require_maj_surg', MAJOR), ('prob_tib_fib_frac_require_min_surg', MINOR),
            ('prob_tib_fib_frac_require_traction', HWT), ('prob_tib_fib_frac_require_amp', MAJOR)],
    '813a': FEMUR, '813c': FEMUR,
    '813b': [('prob_pelvis_fracture_traction', HWT), ('prob_pelvis_frac_major_surgery', MAJOR), ('prob_pelvis_frac_minor_surgery', MINOR),
             ('prob_pelvis_frac_cast', CAST)],
    '813bo': [(1, OPEN)], '813co': [(1, OPEN)], '813do': [(1, OPEN)], '813eo': [(1, OPEN)],
    **{c: TBI_PLAN for c in ['133a', '133b', '133c', '133d', '134a', '134b', '135']}, **{c: LAPAROTOMY for c in ['552', '553', '554']},
    '612': [(1, HWT)], '822a': [('prob_dis_hip_require_maj_surg', MAJOR), ('prob_hip_dis_require_traction', HWT), ('prob_dis_hip_require_cast', CAST)],
    '322': DISLOCATION, '323': DISLOCATION, '722': DISLOCATION, '342': [(1, MAJOR)], '343': [(1, MAJOR)], '442': [(1, HWT)], '361': [(1, MAJOR)],
    '363': [(1, MAJOR)], '461': [(1, HWT)], **{c: [(1, MAJOR)] for c in ['782a', '782b', '782c', '783', '882', '883', '884']}, '291': [(1, MINOR)],
    '241': [(1, MINOR)], '712a': [(1, CAST)], '712b': [(1, CAST)], '712c': [(1, CAST)], '822b': [(1, CAST)],
}
LISTS = {CAST: 'rt_injuries_to_cast', MINOR: 'rt_injuries_for_minor_surgery', MAJOR: 'rt_injuries_for_major_surgery',
         HWT: 'rt_injuries_to_heal_with_time', OPEN: 'rt_injuries_for_open_fracture_treatment'}
CONSUMABLES = dict( # TLO's look_up_consumable_item_codes(), by item name
    shock_treatment_child={"ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 500, 'Dextrose (glucose) 5%, 1000ml_each_CMST': 500,
                           'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Blood, one unit': 2, 'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040},
    shock_treatment_adult={"ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 2000, 'Cannula iv  (winged with injection pot) 18_each_CMST': 1,
                           'Blood, one unit': 2, 'Oxygen, 1000 liters, primarily with oxygen cylinders': 23_040},
    plaster={'Plaster of Paris (POP) 10cm x 7.5cm slab_12_CMST': 1}, bandage={'Bandage, crepe 7.5cm x 1.4m long , when stretched': 200},
    open_fracture_treatment={'Ceftriaxone 1g, PFR_each_CMST': 2, 'Cetrimide 15% + chlorhexidine 1.5% solution.for dilution _5_CMST': 100,
                             'Gauze, absorbent 90cm x 40m_each_CMST': 100, 'Suture pack': 1},
    open_fracture_treatment_additional_if_contaminated={'Metronidazole, injection, 500 mg in 100 ml vial': 3},
    suture_pack={'Suture pack': 1}, cetrimide_chlorhexidine={'Cetrimide 15% + chlorhexidine 1.5% solution.for dilution _5_CMST': 100},
    burn_treatment_per_burn={'Gauze, absorbent 90cm x 40m_each_CMST': 100, 'Cetrimide 15% + chlorhexidine 1.5% solution.for dilution _5_CMST': 100},
    ringers_lactate_for_multiple_burns={"ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 4000},
    tetanus_treatment={'Tetanus toxoid, injection': 1}, pain_management_mild_under_16={'Paracetamol 500mg_1000_CMST': 8000},
    pain_management_mild_above_16={'diclofenac sodium 25 mg, enteric coated_1000_IDA': 300},
    pain_management_moderate={'tramadol HCl 100 mg/2 ml, for injection_100_IDA': 3},
    pain_management_severe={'morphine sulphate 10 mg/ml, 1 ml, injection (nt)_10_IDA': 12},
    surgery={'Halothane (fluothane)_250ml_CMST': 100, 'Chlorhexidine 1.5% solution_5_CMST': 600, 'Scalpel blade size 22 (individually wrapped)_100_CMST': 1,
             'Cannula iv  (winged with injection pot) 18_each_CMST': 1, 'Giving set iv administration + needle 15 drops/ml_each_CMST': 1,
             "ringer's lactate (Hartmann's solution), 1000 ml_12_IDA": 2000, 'Suture pack': 1, 'Gauze, absorbent 90cm x 40m_each_CMST': 100,
             'Pethidine, 50 mg/ml, 2 ml ampoule': 6, 'Ampicillin injection 500mg, PFR_each_CMST': 2, 'Disposables gloves, powder free, 100 pieces per box': 1,
             'surgical face mask, disp., with metal nose piece_50_IDA': 1, 'Syringe, Autodisable SoloShot IX ': 1},
)


class RTI(Module):
    """
    Road traffic injuries: crashes each month, injuries by body region, care at first appointments and the HSIs that
    treat each injury, healing, permanent disability, and deaths on the scene, after treatment and without it
    """
    INIT_DEPENDENCIES = {'HealthBurden', 'SymptomManager'}
    ADDITIONAL_DEPENDENCIES = {'Demography', 'HealthSystem', 'Lifestyle'}
    CAUSES_OF_DEATH = {c: Cause('Transport Injuries', 'Road injuries') for c in
                       ['RTI_death_without_med', 'RTI_death_with_med', 'RTI_unavailable_med', 'RTI_imm_death', 'RTI_death_shock']}
    CAUSES_OF_DISABILITY = {'RTI': Cause('Transport Injuries', 'Road injuries')}
    SYMPTOMS = [Symptom.emergency('severe_trauma')] # And the generic 'injury'
    INJURY_COLUMNS = [f'rt_injury_{k}' for k in range(1, 9)]
    DATE_COLUMNS = [f'rt_date_to_remove_daly_{k}' for k in range(1, 9)]

    def __init__(self, name='rti', path=resources, **kwargs):
        super().__init__(name=name)
        self.define_pars(**read_pars(path / 'ResourceFile_RTI', sheet='parameter_values'))
        self.update_pars(**kwargs)
        self.define_states(
            ss.BoolArr('rt_road_traffic_inc', label='In a crash in this month'),
            ss.CatArr('rt_inj_severity', ['none', 'mild', 'severe'], default='none'),
            *[ss.CatArr(c, INJURY_CODES, default='none') for c in self.INJURY_COLUMNS],
            *[ss.FloatArr(c, label='Day to remove the disability weight of this injury') for c in self.DATE_COLUMNS],
            ss.BoolArr('rt_in_shock'), ss.BoolArr('rt_death_from_shock'),
            *[ss.IntArr(name, default=0, label='TLO list of injury codes, as a bitmask of the injury columns') for name in [*LISTS.values(), 'rt_injuries_left_untreated']],
            ss.IntArr('rt_ISS_score', default=0), ss.BoolArr('rt_perm_disability'), ss.BoolArr('rt_polytrauma'), ss.BoolArr('rt_imm_death'),
            ss.BoolArr('rt_diagnosed'), ss.BoolArr('rt_post_med_death'), ss.BoolArr('rt_no_med_death'), ss.BoolArr('rt_unavailable_med_death'),
            ss.BoolArr('rt_recovery_no_med'), ss.FloatArr('rt_disability', default=0.0), ss.FloatArr('rt_date_inj'), ss.BoolArr('rt_med_int'),
            ss.BoolArr('rt_in_icu_or_hdu'), ss.IntArr('rt_MAIS_military_score', default=0), ss.FloatArr('rt_date_death_no_med'),
            ss.FloatArr('rt_debugging_DALY_wt', default=0.0),
            ss.FloatArr('ti_med_int_queued', label="The place in TLO's queue of the death event after the medical intervention"), # See run_queued()
            ss.FloatArr('ti_med_int_death', label='Day of the check of death after a medical intervention'),
        )
        self.rng = ss.random(name='rti')
        self.rng_normal = ss.normal(name='rti_los')
        self.imaging = HSI_RTI_Imaging_Event(self)
        self.med_int = HSI_RTI_Medical_Intervention(self)
        self.shock = HSI_RTI_Shock_Treatment(self)
        self.cast = HSI_RTI_Fracture_Cast(self)
        self.open_fracture = HSI_RTI_Open_Fracture_Treatment(self)
        self.suture = [HSI_RTI_Suture(self, under5) for under5 in [False, True]] # TLO's footprint is by age when scheduled
        self.burn = HSI_RTI_Burn_Management(self)
        self.tetanus = HSI_RTI_Tetanus_Vaccine(self)
        self.pain = [HSI_RTI_Acute_Pain_Management(self, under5) for under5 in [False, True]]
        self.major = HSI_RTI_Major_Surgeries(self)
        self.minor = HSI_RTI_Minor_Surgeries(self)
        self.totals = dict(mild=0, severe=0, injured=0, on_scene=0, sought_care=0, after_med=0, without_med=0, numerator=0)
        return

    def init_post(self):
        super().init_post()
        p = self.pars
        hb = self.sim.custom.get('healthburden')
        if hb is not None:
            for i, name in enumerate(DALY_WEIGHTS):
                p[f'daly_wt_{name}'] = hb.get_daly_weight(1674 + i)
        weight = lambda names: sum(p.get(f'daly_wt_{n}', 0.0) for n in names.split('+'))
        self.injury_cols = [self[c] for c in self.INJURY_COLUMNS]
        self.date_cols = [self[c] for c in self.DATE_COLUMNS]
        n = len(INJURY_CODES)
        self.region, self.category, self.ais, self.mais = (np.zeros(n, dtype=int) for _ in range(4))
        initial, treated = np.zeros(n), np.zeros(n)
        for code, region, cat, ais, mais, w0, *w1 in INJURIES:
            i = CODE[code]
            self.region[i], self.category[i], self.ais[i], self.mais[i] = int(region), int(cat), int(ais), int(mais)
            initial[i], treated[i] = weight(w0), weight(w1[0] if w1 else w0)
        self.initial_weight = initial[BASE]
        self.swap_weight = (treated - initial)[BASE] # TLO's rti_swap_injury_daly_upon_treatment(), which drops the 'P' of permanent codes
        self.remove_weight = np.where(np.isin(INJURY_CODES, list(PERMANENT)) | (BASE != np.arange(n)), 0.0, -treated) # Never removed if permanent
        # The change in weight of those who survive without care, for injuries that then have a long-term weight
        self.no_care_weight = np.zeros(n)
        for code, short, long in [('712c', 'radius_ulna_fracture_short_term_with_without_treatment', 'radius_ulna_fracture_long_term_without_treatment'),
                                  ('811', 'foot_fracture_short_term_with_without_treatment', 'foot_fracture_long_term_without_treatment'),
                                  ('813a', 'hip_fracture_short_term_with_without_treatment', 'hip_fracture_long_term_without_treatment'),
                                  ('813b', 'pelvis_fracture_short_term', 'pelvis_fracture_long_term'),
                                  ('813c', 'femur_fracture_short_term', 'femur_fracture_long_term_without_treatment')]:
            self.no_care_weight[CODE[code]] = weight(long) - weight(short)
        self.cdf_by_region = {}
        for r in range(1, 9):
            idx = np.array([CODE[c[0]] for c in INJURIES if int(c[1]) == r])
            probs = np.array([p[f'{REGIONS[r - 1]}_prob_{INJURY_CODES[i]}'] for i in idx])
            self.cdf_by_region[r] = (idx, np.cumsum(probs / probs.sum()))
        code = self.sim.healthsystem.get_item_code_from_item_name
        self.items = {k: {code(name): q for name, q in items.items()} for k, items in CONSUMABLES.items()}
        self.end_day = (self.sim.end_date - self.sim.t.start.to_pandas()).days + 1 # TLO's end_date + 1 day: never reached
        self.p_mais = np.array([0.0] + [p[f'prob_death_MAIS{k}'] for k in range(1, 7)])
        months = lambda key: pd.DateOffset(months=int(p[key]))
        self.regular(self.poll, months=int(p.main_polling_frequency), start=months('main_polling_initialisation_delay_months'))
        self.regular(self.recovery, days=int(p.rti_recovery_event_frequency_days), start=months('rti_recovery_initialisation_delay_months'))
        self.regular(self.check_death_no_med, days=int(p.rti_check_death_no_med_event_frequency_days), start=months('rti_check_death_no_med_initialisation_delay_months'))
        self.regular(self.log_summary, months=1, start=pd.DateOffset(months=1))
        return

    # --- Helpers

    def injuries(self, uids):
        """ Each person's injury codes, as indices into INJURY_CODES: (people, 8) """
        return np.column_stack([a[uids] for a in self.injury_cols]) if len(uids) else np.zeros((0, 8), dtype=int)

    def dates(self, uids):
        """ Each person's days to remove the weight of each injury: (people, 8) """
        return np.column_stack([a[uids] for a in self.date_cols]) if len(uids) else np.zeros((0, 8))

    def bits(self, name, uids):
        """ A list property (a bitmask of columns) as (people, 8) booleans """
        return (self[name][uids][:, None] >> np.arange(8)) & 1 == 1

    def set_cols(self, cols, uids, mask, values):
        """ Set the columns where `mask` (people, 8) is true to `values` (one, or (people, 8)) """
        values = np.broadcast_to(values, mask.shape)
        for k in COLS:
            rows = mask[:, k]
            if rows.any():
                cols[k][uids[rows]] = values[rows, k]

    def clear_bits(self, name, uids, mask):
        arr = self[name]
        arr[uids] = arr[uids] & ~(mask.astype(int) << np.arange(8)).sum(axis=1)

    def alive_now(self, uids):
        """ Those alive and not yet dying today (TLO's deaths are at once) """
        ppl = self.sim.people
        return uids[ppl.alive.raw[uids] & (ppl.ti_dead.raw[uids] != self.sim.ti)]

    def schedule(self, hsi, uids, delay=None, **kwargs):
        """ An HSI from tomorrow (TLO's hsi_opening_delay_days) until the end of TLO's window """
        p = self.pars
        delay = p.hsi_opening_delay_days if delay is None else delay
        self.sim.healthsystem.schedule(hsi, uids, topen=self.day + delay, tclose=self.day + p.hsi_schedule_window_days + kwargs.pop('extra', 0), **kwargs)

    def by_age(self, hsis, uids):
        """ Schedule an HSI whose footprint is by age (under 5 or not) when scheduled """
        under5 = self.sim.demography.age_years[uids] < 5
        for i, rows in enumerate([~under5, under5]):
            self.schedule(hsis[i], uids[rows])

    def swap(self, uids, mask):
        """ TLO's rti_swap_injury_daly_upon_treatment(): the treated weights of the injuries in mask (people, 8), for those with any """
        rows = mask.any(axis=1)
        uids, mask = uids[rows], mask[rows]
        if len(uids):
            delta = (self.swap_weight[self.injuries(uids)] * mask).sum(axis=1)
            debug = np.maximum(np.round(self.rt_debugging_DALY_wt[uids] + delta, 4), 0)
            self.rt_debugging_DALY_wt[uids] = debug
            self.rt_disability[uids] = np.minimum(debug, 1)

    def tlo_age_years(self, n):
        """ Age in years of everyone ever, the dead at their age when they died (TLO doesn't update their ages) """
        dem = self.sim.demography
        ages = dem.age_years.raw[:n].astype(float)
        dead = ~np.isnan(dem.date_of_death.raw[:n])
        ages[dead] = np.floor((dem.date_of_death.raw[:n][dead] - 1 - dem.date_of_birth.raw[:n][dead]) / 365.25)
        return ages

    # --- Events

    def run_queued(self, before):
        """ The deaths following a medical intervention (`med_int_deaths()`) that TLO queued before a regular event due today """
        n = self.sim.people.uid.len_used
        due = self.ti_med_int_death.raw[:n]
        self.med_int_deaths(ss.uids(((due < self.day) | ((due == self.day) & (self.ti_med_int_queued.raw[:n] < before))).nonzero()[0]))

    def step(self):
        """ The rest of today's deaths following a medical intervention """
        self.med_int_deaths(ss.uids((self.ti_med_int_death.raw[:self.sim.people.uid.len_used] <= self.day).nonzero()[0]))
        return

    def poll(self):
        """ TLO's RTIPollingEvent: reset those who died of injuries, then this month's crashes, deaths on the scene and injuries """
        p = self.pars
        n = self.sim.people.uid.len_used
        everyone = ss.uids(np.arange(n))
        flags = ['rt_imm_death', 'rt_post_med_death', 'rt_no_med_death', 'rt_death_from_shock', 'rt_unavailable_med_death']
        died = everyone[np.any([self[f].raw[:n] for f in flags], axis=0)]
        # TLO bug (kept to match TLO): rt_death_from_shock is not reset, so those who died of shock are counted as RTI deaths in every later log; fix: reset it too
        for f in [*flags[:3], flags[4], 'rt_med_int', 'rt_in_icu_or_hdu', 'rt_diagnosed', 'rt_polytrauma', 'rt_perm_disability', 'rt_in_shock']:
            self[f][died] = False
        for f in [*LISTS.values(), 'rt_injuries_left_untreated', 'rt_MAIS_military_score']:
            self[f][died] = 0
        for f in ['rt_disability', 'rt_debugging_DALY_wt']:
            self[f][died] = 0.0
        for a in self.injury_cols:
            a[died] = NONE
        for a in [*self.date_cols, self.rt_date_death_no_med]:
            a[died] = np.nan
        self.rt_inj_severity[died] = 'none'
        self.rt_road_traffic_inc.raw[:n] = False

        alive = self.alive_now(self.sim.people.alive.uids)
        # TLO bug (kept to match TLO): rt_med_int and rt_diagnosed are reset only for those who die of injuries, so survivors who were
        # treated are never in a crash again, and those diagnosed never again have symptoms of a new crash; fix: reset them once healed
        cand = alive[~self.rt_imm_death[alive] & ~self.rt_med_int[alive] & (self.rt_inj_severity[alive] == 0)]
        dem = self.sim.demography
        age = dem.age_years[cand]
        prob = np.full(len(cand), p.base_rate_injrti / 12 * (p.intervention_incidence_reduction_factor if 'reduce_incidence' in p.allowed_interventions else 1))
        prob[dem.sex[cand] == dem.sex.code('M')] *= p.rr_injrti_male
        for lo, hi, key in [(0, 4, '04'), (5, 9, '59'), (10, 17, '1017'), (18, 29, '1829'), (30, 39, '3039'), (40, 49, '4049'), (50, 59, '5059'),
                            (60, 69, '6069'), (70, 79, '7079')]:
            prob[(age >= lo) & (age <= hi)] *= p[f'rr_injrti_age{key}']
        prob[self.sim.lifestyle.li_ex_alc[cand]] *= p.rr_injrti_excessalcohol
        crash = cand[prob > self.rng.rvs(cand)]
        self.rt_road_traffic_inc[crash] = True
        self.rt_date_inj[crash] = self.day
        dies = crash[p.imm_death_proportion_rti > self.rng.rvs(crash)]
        self.rt_imm_death[dies] = True
        dem.do_death(dies, 'RTI_imm_death')
        injured = crash[~np.isin(crash, dies)]
        inj = self.assign_injuries(injured)

        shock = crash[INTERNAL_BLEEDING[self.injuries(crash)].any(axis=1)]
        shock = shock[p.prob_bleeding_leads_to_shock > self.rng.rvs(shock)]
        self.rt_in_shock[shock] = True
        logger.info(key='Percent_of_shock_in_rti', data={'Percent_of_shock_in_rti': len(shock) / len(injured) if len(injured) else float('nan')},
                    description='The percentage of those assigned injuries who were also assign the shock property')
        self.rt_date_death_no_med[injured] = self.day + p.days_to_death_without_treatment
        iss = self.rt_ISS_score[injured]
        # TLO's `is_alive & ISS < 15` is `(is_alive & ISS) < 15`, true for all, so everyone is 'mild' before the severe are set (as meant)
        self.rt_inj_severity[injured] = np.where(iss >= 15, self.rt_inj_severity.code('severe'), self.rt_inj_severity.code('mild'))
        self.rt_polytrauma[injured[(self.ais[inj] > 2).sum(axis=1) > 1]] = True # Never reset for the living (as TLO)
        # TLO's rti_assign_daly_weights(): every column's weight, including any left over from an earlier injury
        self.rt_disability[injured] = self.rt_disability[injured] + self.initial_weight[self.injuries(injured)].sum(axis=1)
        self.rt_debugging_DALY_wt[injured] = self.rt_disability[injured]
        self.rt_disability[injured] = np.minimum(self.rt_disability[injured], 1)
        seek = injured[~self.rt_diagnosed[injured]]
        emergency = self.rt_ISS_score[seek] >= p.rt_emergency_care_ISS_score_cut_off
        sm = self.sim.symptommanager
        sm.change_symptom(seek[emergency], 'severe_trauma', '+', self)
        sm.change_symptom(seek[~emergency], 'injury', '+', self)
        return

    def assign_injuries(self, uids):
        """
        TLO's rti_assign_injuries(): for each person, how many body regions are injured, which (without replacement,
        in the order drawn), and an injury in each; their ISS (the sum of squares of the three highest AIS), and MAIS
        """
        p = self.pars
        m = len(uids)
        dist = p.number_of_injured_body_regions_distribution
        cum = np.cumsum(dist[1]) / np.sum(dist[1])
        n_inj = np.array(dist[0])[np.minimum(np.searchsorted(cum, self.rng.rvs(uids, repeats=True), side='right'), len(cum) - 1)]
        loc_p = np.array(p.injury_location_distribution[1], dtype=float)
        keys = -np.log(self.rng.rvs(np.repeat(uids, 8), repeats=True).reshape(m, 8)) / loc_p # Successive draws without replacement, as numpy's choice(replace=False, p=...)
        locs = np.array(p.injury_location_distribution[0])[np.argsort(keys, axis=1)]
        u = self.rng.rvs(np.repeat(uids, 8), repeats=True).reshape(m, 8)
        inj = np.zeros((m, 8), dtype=int)
        for r, (idx, cdf) in self.cdf_by_region.items():
            at = (locs == r) & (np.arange(8) < n_inj[:, None])
            inj[at] = idx[np.minimum(np.searchsorted(cdf, u[at], side='right'), len(cdf) - 1)]
        ais = np.where(inj > 0, self.ais[inj], 0)
        iss = np.sort(ais ** 2, axis=1)[:, -3:].sum(axis=1)
        mais = self.mais[inj].max(axis=1)
        # TLO bug (kept to match TLO): only the columns up to the most injuries of anyone this month are written, so someone in a
        # second crash can keep codes (and weights) from the first in the others; fix: write all 8
        for k in range(n_inj.max() if m else 0):
            self.injury_cols[k][uids] = inj[:, k]
        self.rt_ISS_score[uids] = iss
        self.rt_MAIS_military_score[uids] = mais

        rows, cols = np.nonzero(inj)
        flat = inj[rows, cols]
        n_first = int(n_inj[0]) if m else 0 # TLO bug (kept to match TLO): the number of injuries of the first person only; fix: n_inj.sum()
        # TLO bug (kept to match TLO): the categories are integers compared with strings, so every incidence is 0; fix: compare with integers
        cats = ['inc_amputations', 'inc_burns', 'inc_fractures', 'inc_tbi', 'inc_sci', 'inc_minor', 'inc_other', 'tot_inc_injuries']
        logger.info(key='Inj_category_incidence', data={**{c: 0.0 for c in cats}, 'number_of_injuries': n_first},
                    description='Incidence of each injury grouped as per the GBD definition')
        logger.info(key='Injury_information', description='Relevant information on the injuries from road traffic accidents when they are assigned',
                    data={'Number_of_injuries': n_first, 'Location_of_injuries': self.region[flat].tolist(), 'Injury_category': self.category[flat].tolist(),
                          'Per_injury_severity': [str(a) for a in self.ais[flat]], 'Per_person_injury_severity': iss.tolist(),
                          'Per_person_MAIS_score': mais.tolist(), 'Per_person_severity_category': ['mild' if i < 15 else 'severe' for i in iss]})
        n_lx = codes('811', '813do', '812', '813eo', '813', '813a', '813b', '813bo', '813c', '813co')[flat].sum()
        logger.info(key='Open_fracture_information', description='The proportion of fractures that are open in specific body regions',
                    data={'Proportion_lx_fracture_open': OPEN_FRACTURE[flat].sum() / n_lx if n_lx else float('nan')})
        return inj

    def check_death_no_med(self):
        """
        TLO's RTI_Check_Death_No_Med: a week after the crash (or a failed treatment), death by the highest MAIS of the
        untreated injuries; survivors heal in time without care, some with a long-term weight, some never
        """
        p = self.pars
        n = self.sim.people.uid.len_used
        # TLO bug (kept to match TLO): this also runs for those who have since died of something else, some of whom are then marked as RTI deaths; fix: the living only
        due = ss.uids((self.rt_date_death_no_med.raw[:n] == self.day).nonzero()[0])
        if not len(due):
            return
        inj, dates = self.injuries(due), self.dates(due)
        untreated = (inj != NONE) & np.isnan(dates)
        mais = np.maximum(1, np.where(untreated, self.mais[inj], 0).max(axis=1))
        med = self.rt_med_int[due]
        prob = np.where(med & (mais < p.unavailable_treatment_mortality_mais_cutoff), p.prob_death_non_serious, self.p_mais[mais])
        dies = (self.rng.rvs(due) < prob) & (self.rt_ISS_score[due] > p.consider_death_no_treatment_ISS_cut_off)
        self.rt_no_med_death[due[dies]] = True
        self.sim.demography.do_death(self.alive_now(due[dies]), 'RTI_death_without_med')
        rec, inj, med = due[~dies], inj[~dies], med[~dies]
        self.rt_recovery_no_med[rec] = True
        self.rt_date_death_no_med[rec] = np.nan
        left = self.bits('rt_injuries_left_untreated', rec)
        heal = (inj != NONE) & (~med[:, None] | left) # Those treated: only the injuries deliberately left untreated
        for k in COLS:
            rows = heal[:, k]
            u, c = rec[rows], inj[rows, k]
            debug = self.rt_debugging_DALY_wt[u] + self.no_care_weight[c]
            self.rt_debugging_DALY_wt[u] = debug
            self.rt_disability[u] = np.clip(debug, 0, 1)
            self.date_cols[k][u] = np.where(np.isnan(NO_TREATMENT_DAYS[c]), self.end_day, self.day + NO_TREATMENT_DAYS[c])
        for name in LISTS.values():
            self.clear_bits(name, rec, heal & left)
        return

    def recovery(self):
        """ TLO's RTI_Recovery_Event: injuries due to heal today lose their weight and code, and the symptoms go; once all have healed, no injury """
        n = self.sim.people.uid.len_used
        due = np.any([a.raw[:n] == self.day for a in self.date_cols], axis=0) # Nothing changes for anyone else
        uids = self.alive_now(ss.uids(due.nonzero()[0]))
        dates = self.dates(uids)
        sm = self.sim.symptommanager
        for k in COLS:
            due = dates[:, k] == self.day
            if not due.any():
                continue
            u = uids[due]
            self.date_cols[k][u] = np.nan
            dates[due, k] = np.nan
            u = u[(self.injuries(u) != NONE).any(axis=1)]
            code = self.injury_cols[k][u]
            # TLO's rti_alter_daly_post_treatment()
            debug = np.round(self.rt_debugging_DALY_wt[u] + self.remove_weight[code], 4)
            for _ in range(int((debug < 0).sum())):
                logger.warning(key='warning', data='rt disability < 0 in rti_alter_daly_post_treatment')
            self.rt_disability[u] = np.clip(debug, 0, 1)
            self.rt_debugging_DALY_wt[u] = np.maximum(debug, 0)
            healed = u[BASE[code] == code] # TLO's rti_treated_injuries(): permanent codes stay
            self.injury_cols[k][healed] = NONE
            for s in ['injury', 'severe_trauma']:
                sm.change_symptom(healed, s, '-', self)
        self.rt_inj_severity[uids[np.isnan(dates).all(axis=1)]] = 'none'
        return

    def med_int_deaths(self, uids):
        """
        TLO's RTI_Medical_Intervention_Death_Event, at the end of the stay: death by ISS. Its events are queued when
        the intervention runs, so on a day they come before the regular events queued since (see `run_queued()`)
        """
        if not len(uids):
            return
        p = self.pars
        self.ti_med_int_death[uids] = np.nan
        r = self.rng.rvs(uids, repeats=True)
        iss = self.rt_ISS_score[uids]
        prob = np.select([(iss >= 5) & (iss <= 9), (iss >= 10) & (iss <= 15), (iss >= 16) & (iss <= 24), (iss >= 25) & (iss <= 35)],
                         [p.prob_death_iss_less_than_9, p.prob_death_iss_10_15, p.prob_death_iss_16_24, p.prob_death_iss_25_35], 0.0)
        # TLO bug (kept to match TLO): the last band is ISS 25-75, not 36-75, so ISS 25-35 have two chances with the same draw (and
        # those dying in both are logged twice); fix: range(36, 76)
        n_deaths = (r < prob).astype(int) + ((iss >= 25) & (iss <= 75) & (r < p.prob_death_iss_35_plus))
        dies = uids[n_deaths > 0]
        # TLO bug (kept to match TLO): the event also runs for those who have since died of something else; fix: the living only
        self.rt_post_med_death[dies] = True
        if logger.isEnabledFor(logging.INFO):
            inj = self.injuries(dies)
            names = ['First', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth', 'Seventh', 'Eight']
            for i, uid in enumerate(dies):
                for _ in range(n_deaths[n_deaths > 0][i]):
                    logger.info(key='RTI_Death_Injury_Profile', description='The injury profile of those who have died due to rtis despite medical care',
                                data={'person': int(uid), **{f'{names[k]} injury': INJURY_CODES[inj[i, k]] for k in COLS}})
        self.sim.demography.do_death(self.alive_now(dies), 'RTI_death_with_med')
        return

    def report_daly_values(self):
        return self.rt_disability[self.sim.people.alive.uids]

    # --- First appointments

    def do_at_generic_first_appt(self, uids, hsi):
        self.first_appt(uids[self.sim.symptommanager.has(uids, 'injury')])

    def do_at_generic_first_appt_emergency(self, uids, hsi):
        self.first_appt(uids[self.sim.symptommanager.has(uids, 'severe_trauma')])

    def first_appt(self, uids):
        """ TLO's _common_first_appt_steps(): imaging if needed, diagnosis, then the medical intervention today, and shock treatment """
        uids = uids[~self.rt_diagnosed[uids]]
        inj = self.injuries(uids)
        imaging = uids[IMAGING[inj].any(axis=1)]
        ct = CT_SCAN[self.injuries(imaging)].any(axis=1)
        # TLO moves an imaging HSI that needs a CT scan to level 3 when it runs; here it is scheduled there (see HSI_RTI_Imaging_Event)
        self.schedule(self.imaging, imaging[~ct])
        self.schedule(self.imaging, imaging[ct], level='3', footprint=1)
        self.rt_diagnosed[uids] = True
        self.sim.healthsystem.schedule(self.med_int, uids[(inj != NONE).any(axis=1)], topen=self.day)
        self.schedule(self.shock, uids[self.rt_in_shock[uids]])
        return

    # --- Logging

    def log_summary(self):
        """ TLO's RTI_Logging_Event: monthly summaries, over TLO's whole dataframe (the dead and its empty rows too) """
        ppl = self.sim.people
        n = ppl.uid.len_used
        t = self.totals
        get = lambda name: self[name].raw[:n]
        inc, med, imm, post, no_med = get('rt_road_traffic_inc'), get('rt_med_int'), get('rt_imm_death'), get('rt_post_med_death'), get('rt_no_med_death')
        unavailable, sev = get('rt_unavailable_med_death'), get('rt_inj_severity')
        urban = self.sim.lifestyle.li_urban.raw[:n]
        dem = self.sim.demography
        male = dem.sex.raw[:n] == dem.sex.code('M')
        alive = ppl.alive.raw[:n]
        severe = sev == self.rt_inj_severity.code('severe')
        share = lambda rows: (severe & rows).sum() / rows.sum() if rows.sum() else float('nan')
        t['mild'] += int((inc & (sev == self.rt_inj_severity.code('mild'))).sum())
        t['severe'] += int((inc & severe).sum())
        logger.info(key='injury_severity', description='severity of injuries in simulation',
                    data={'total_mild_injuries': t['mild'], 'total_severe_injuries': t['severe'], 'proportion_severe_rural': share(inc & ~urban),
                          'proportion_severe_urban': share(inc & urban)})
        ages = self.tlo_age_years(n)
        empty = tlo_rows(self.sim) - n # TLO's empty rows, of age 0
        # TLO bug (kept to match TLO): the children 'alive' are all rows under 19, the dead and the empty rows too; fix: the living only
        n_in = int(inc.sum())
        children_in = int((inc & (ages < 19)).sum())
        children = int((ages < 19).sum()) + empty
        n_perm = int((alive & get('rt_perm_disability')).sum())
        n_alive = int(alive.sum())
        n_imm = int((inc & imm).sum())
        died = imm | post | no_med | get('rt_death_from_shock') | unavailable
        n_sought = int((inc & med).sum())
        n_post = int(post.sum())
        t['numerator'] += n_in
        t['injured'] += n_in
        t['on_scene'] += n_imm
        t['sought_care'] += n_sought
        t['after_med'] += n_post
        t['without_med'] += int(no_med.sum())
        m, f = int((inc & male).sum()), int((inc & ~male).sum())
        div = min(m, f)
        rate = lambda k, base: k / ((base - k) / 12) * 100_000 if base - k > 0 else 0.0
        no_care = inc & ~med & ~get('rt_diagnosed')
        logger.info(key='summary_1m', description='Summary of the rti injuries in the last month', data={
            'number involved in a rti': n_in, 'incidence of rti per 100,000': rate(n_in, n_alive),
            'incidence of rti per 100,000 in children': rate(children_in, children), 'incidence of rti death per 100,000': rate(int(died.sum()), n_alive),
            'incidence of death post med per 100,000': rate(n_post, n_alive) if n_alive - n_post > 0 else 0,
            'incidence of prehospital death per 100,000': rate(int(imm.sum()), n_alive),
            'incidence of death on scene per 100,000': imm.sum() / n_alive * 100_000 / 12 if n_alive else 0.0,
            'incidence of death without med per 100,000': rate(int(no_med.sum()), n_alive),
            'incidence of death due to unavailable med per 100,000': rate(int(unavailable.sum()), n_alive),
            'incidence of fractures per 100,000': 0.0, # TLO never counts fractures here
            'number alive': n_alive, 'number immediate deaths': n_imm, 'number deaths post med': n_post, 'number deaths without med': int(no_med.sum()),
            'number deaths unavailable med': int(unavailable.sum()), 'number rti deaths': int(died.sum()), 'number permanently disabled': n_perm,
            'percent of crashes that are fatal': (t['on_scene'] + t['after_med'] + t['without_med']) / t['numerator'] if t['numerator'] else float('nan'),
            'male:female ratio': [m / div, f / div] if div > 0 else [1.0, 0.0],
            'percent sought healthcare': n_sought / (n_in - int(imm.sum())) if n_in - int(imm.sum()) > 0 else float('nan'),
            'percentage died after med': n_post / n_sought if n_sought else float('nan'),
            'percent admitted to ICU or HDU': (med & get('rt_in_icu_or_hdu')).sum() / n_sought if n_sought else float('nan'),
            'cfr_no_med': (no_care & no_med).sum() / no_care.sum() if no_care.sum() else float('nan')})
        alc = self.sim.lifestyle.li_ex_alc.raw[:n]
        logger.info(key='rti_demography', description='Demographics of those in rti', data={
            'males_in_rti': m, 'females_in_rti': f, 'age': ages[inc].astype(int).tolist(), 'male_age': ages[inc & male].astype(int).tolist(),
            'female_age': ages[inc & ~male].astype(int).tolist(), 'percent_related_to_alcohol': (inc & alc).sum() / n_in if n_in else 0.0})
        logger.info(key='model_progression', description='Flows through the rti module', data={
            'total_injured': t['injured'], 'total_died_on_scene': t['on_scene'], 'total_sought_medical_care': t['sought_care'],
            'total_died_after_medical_intervention': t['after_med'], 'total_permanently_disabled': n_perm})
        return

    def report_summary_stats(self):
        alive = self.sim.people.alive.uids
        return {'number_within_last_month': self.count_by_sex_and_age(self.rt_road_traffic_inc[alive])}


# --- HSIs

class RtiHSI(HSI):
    """ An RTI HSI: `info` is the number of times it has run before (TLO's `_number_of_times_this_event_has_run`) """
    FACILITY_LEVEL = '1b'

    def fail(self, uids, info, death_check=True):
        """ Consumables unavailable: again tomorrow (up to TLO's limit), and a check of death without care in a week if none is due """
        m = self.module
        again = info + 1 < m.pars.maximum_number_of_times_HSI_events_should_run
        m.schedule(self, uids[again], info=info[again] + 1)
        if death_check:
            unset = uids[np.isnan(m.rt_date_death_no_med[uids])]
            m.rt_date_death_no_med[unset] = m.day + m.pars.days_to_death_without_treatment

    def cons(self, uids, counts, items):
        """ Consumables whose quantities depend on a count per person, `items(count)` """
        ok = np.zeros(len(uids), dtype=bool)
        for k in np.unique(counts):
            rows = counts == k
            ok[rows] = self.get_consumables(uids[rows], items(int(k)))
        return ok

    def treated(self, uids):
        m = self.module
        m.rt_med_int[uids] = True
        m.rt_date_death_no_med[uids] = np.nan


class HSI_RTI_Imaging_Event(RtiHSI):
    """ X-rays, and a CT scan at level 3 for some injuries; diagnosis """
    TREATMENT_ID = 'Rti_Imaging'
    FOOTPRINTS = [{'DiagRadio': 1}, {'DiagRadio': 1, 'Tomography': 1}]

    def apply(self, uids, info):
        m = self.module
        m.rt_diagnosed[uids] = True
        # The need for a CT scan was found when scheduled; rarely, it has gone (e.g. '135' made permanent as 'P135'), and only the level differs from TLO
        ct = CT_SCAN[m.injuries(uids)].any(axis=1) & (self.level == '3')
        self.add_equipment(uids[ct], {'Computed Tomography (CT machine)', 'CT scanner accessories'})
        self.add_equipment(uids, self.hs.equipment.from_pkg_names('X-ray'))
        return ct.astype(int)


class HSI_RTI_Medical_Intervention(RtiHSI):
    """
    The plan for each injury: surgery, a cast, open-fracture care, or healing with time (given recovery days here),
    the HSIs for each, pain relief, sutures, burn care and tetanus vaccines, and a stay in hospital at the end of which
    death is checked (TLO's `HSI_RTI_Medical_Intervention`)
    """
    TREATMENT_ID = 'Rti_MedicalIntervention'
    FOOTPRINTS = [{'AccidentsandEmerg': 1, 'IPAdmission': 2, 'InpatientDays': k} for k in range(151)] # By the length of stay

    def apply(self, uids, info):
        m, p = self.module, self.module.pars
        hs = self.hs
        # TLO bug (kept to match TLO): the beds are given before apply() draws the length of stay, so everyone gets the 8 days declared; fix: issue after
        beds = hs.beds.issue(uids, hs.beds.footprint_array({'general_bed': 8}))
        inj0 = m.injuries(uids)
        plan = {k: np.zeros((len(uids), 8), dtype=bool) for k in LISTS}
        for code, options in TREATMENT_PLANS.items():
            rows, cols = np.nonzero(inj0 == CODE[code])
            probs = [1 - p[x[2:]] if isinstance(x, str) and x.startswith('1-') else p[x] if isinstance(x, str) else x for x, _ in options]
            choice = np.searchsorted(np.cumsum(probs) / np.sum(probs), m.rng.rvs(uids[rows], repeats=True), side='right')
            for i, (_, what) in enumerate(options):
                at = choice == i
                plan[what][rows[at], cols[at]] = True
        allowed = p.allowed_interventions
        spine, thorax = SPINE[inj0], THORAX[inj0]
        if 'include_spine_surgery' in allowed:
            plan[MAJOR] |= spine
        else: # Permanent
            perm = spine.any(axis=1)
            m.rt_perm_disability[uids[perm]] = True
            m.set_cols(m.injury_cols, uids, spine, P_CODE[inj0])
            m.set_cols(m.date_cols, uids, spine, m.end_day)
        if 'include_thoroscopy' in allowed:
            plan[MAJOR] |= thorax | (inj0 == CODE['463'])
        n_major = plan[MAJOR].sum(axis=1)
        n_minor = plan[MINOR].sum(axis=1)
        for what, name in LISTS.items():
            m[name][uids] = m[name][uids] | (plan[what].astype(int) << np.arange(8)).sum(axis=1)

        los = self.length_of_stay(uids)
        traction = plan[HWT] & np.isin(inj0, [CODE[c] for c in ['812', '813a', '813b', '813c']]) # At most one: all in the lower extremities
        min_los = np.where((traction & (inj0 == CODE['813c'])).any(axis=1), p.femur_fracture_skeletal_traction_mean_los, np.where(traction.any(axis=1), p.other_skeletal_traction_los, 0))
        los = np.maximum(los, min_los).astype(int)
        beds_logged = los.copy() # TLO's BEDDAYS_FOOTPRINT after apply(), which sets whether in-patient equipment is recorded
        icu = m.rt_ISS_score[uids] > p.hdu_cut_off_iss_score
        if icu.any():
            u = uids[icu]
            self.add_equipment(u, {*hs.equipment.from_pkg_names('ICU'), *hs.equipment.from_pkg_names('Emergency'), 'Motorcycle ambulance'})
            # TLO bug (kept to match TLO): a missing comma makes '133d' '134' one code, so '133d' gets the general ICU stay; fix: add the comma
            tbi = np.isin(inj0[icu], [CODE[c] for c in ['133a', '133b', '133c', '134a', '134b', '135']]).any(axis=1)
            days = np.trunc(np.where(tbi, p.mean_tbi_icu_days, p.mean_icu_days) + np.where(tbi, p.sd_tbi_icu_days, p.sd_icu_days) * m.rng_normal.rvs(u, repeats=True))
            beds_logged[icu] = np.maximum(days, 0)
            m.rt_in_icu_or_hdu[u] = True
            for i in range(len(u)):
                logger.info(key='ICU_patients', data={c: INJURY_CODES[inj0[icu][i, k]] for k, c in enumerate(m.INJURY_COLUMNS)}, description='The injuries of ICU patients')

        m.rt_date_death_no_med[uids] = np.nan
        inj = m.injuries(uids) # After any spinal injuries were made permanent
        counted = (inj != NONE) & (inj != CODE['P884']) # TLO counts the categories but the first and last
        go = counted.any(axis=1)
        for k in counted.sum(axis=1)[go]:
            logger.info(key='number_of_injuries_in_hospital', data={'number_of_injuries': int(k)}, description='The number of injuries of people in the healthsystem')
        u, inj, plan = uids[go], inj[go], {k: v[go] for k, v in plan.items()}
        n_major, n_minor, los = n_major[go], n_minor[go], los[go]
        m.rt_med_int[u] = True
        self.heal_with_time(u, inj, plan[HWT])
        self.schedule_treatments(u, inj, plan, n_major, n_minor)
        m.ti_med_int_queued[u] = m.sim.next_in_queue()
        m.ti_med_int_death[u] = m.day + los
        self.add_equipment(uids[beds_logged > 0], hs.in_patient_equipment)
        hs.beds.impose(uids, beds)
        fp = np.full(len(uids), -1)
        fp[go] = los
        return fp

    def length_of_stay(self, uids):
        """ TLO's rti_determine_LOS(): by ISS, a normal draw truncated to whole days, from 0 to the maximum """
        p = self.module.pars
        iss = self.module.rt_ISS_score[uids]
        band = np.searchsorted([4, 9, 16, 25], iss, side='right')
        mean = np.array([p.mean_los_ISS_less_than_4, p.mean_los_ISS_4_to_8, p.mean_los_ISS_9_to_15, p.mean_los_ISS_16_to_24, p.mean_los_ISS_more_than_25])[band]
        sd = np.array([p.sd_los_ISS_less_than_4, p.sd_los_ISS_4_to_8, p.sd_los_ISS_9_to_15, p.sd_los_ISS_16_to_24, p.sd_los_ISS_more_that_25])[band]
        days = np.trunc(mean + sd * self.module.rng_normal.rvs(uids, repeats=True))
        return np.clip(days, 0, p.max_treatment_duration_days)

    def heal_with_time(self, uids, inj, hwt):
        """ Recovery days for the injuries that heal with time; a TBI may instead be permanent """
        m, p = self.module, self.module.pars
        tbi = hwt & TBI[inj]
        other = hwt & ~tbi
        m.set_cols(m.date_cols, uids, other, m.day + np.nan_to_num(HEAL_WITH_TIME_DAYS[inj]))
        rows = tbi.any(axis=1)
        perm = np.zeros(len(uids), dtype=bool)
        perm[rows] = m.rng.rvs(uids[rows], repeats=True) < p.prob_perm_disability_with_treatment_severe_TBI
        m.set_cols(m.injury_cols, uids, tbi & perm[:, None], P_CODE[inj])
        m.set_cols(m.date_cols, uids, tbi & perm[:, None], m.end_day)
        m.set_cols(m.date_cols, uids, tbi & ~perm[:, None], m.days_from_now(months=int(p.non_permanent_tbi_recovery_months)))
        m[LISTS[HWT]][uids] = 0 # None of these swap their weight (the TBIs aren't swapping codes)

    def schedule_treatments(self, uids, inj, plan, n_major, n_minor):
        """ The surgeries (a day apart), and the other treatments for injuries not treated elsewhere (TLO's rti_ask_for_*()) """
        m, p = self.module, self.module.pars
        hs = self.hs
        dates = m.dates(uids)
        blocked = p.blocked_interventions
        for what, hsi, counts, name, codes_ok in [(MAJOR, m.major, n_major, 'Major Surgery', None), (MINOR, m.minor, n_minor, 'Minor Surgery', MINOR_SURGERY)]:
            ok = ~(plan[what] & ~np.isnan(dates)).any(axis=1) # Not if any of these injuries was already treated
            if codes_ok is not None:
                ok &= codes_ok[inj].any(axis=1)
            if name in blocked:
                self.block(uids[(counts > 0) & ok], LISTS[what])
                continue
            for c in range(counts.max() if len(counts) else 0):
                hs.schedule(hsi, uids[ok & (counts > c)], topen=m.day + c, tclose=m.day + p.hsi_schedule_window_days)
        untreated = np.isnan(dates)
        left = m.bits('rt_injuries_left_untreated', uids)
        elsewhere = plan[MINOR] | plan[MAJOR] | plan[OPEN]
        tetanus = LACERATION | BURN
        for which, mask in [('suture', LACERATION[inj]), ('burn', BURN[inj]), ('fracture', FRACTURE[inj] & ~elsewhere), ('tetanus', tetanus[inj]),
                            ('pain', inj != NONE), ('open', OPEN_FRACTURE[inj])]:
            # As TLO: some injury not deliberately left untreated (but for pain), and some untreated, needs this treatment
            want = (mask & untreated).any(axis=1) & ((mask & ~left).any(axis=1) | (which == 'pain'))
            u = uids[want]
            if which == 'suture':
                m.by_age(m.suture, u)
            elif which == 'burn':
                m.schedule(m.burn, u)
            elif which == 'fracture':
                if 'Fracture Casts' in blocked:
                    self.block(u, LISTS[CAST])
                else:
                    m.schedule(m.cast, u)
            elif which == 'tetanus':
                m.schedule(m.tetanus, u)
            elif which == 'pain':
                m.by_age(m.pain, u)
            else: # One for each open fracture, a day apart
                n_open = OPEN_FRACTURE[inj[want]].sum(axis=1)
                for i in range(n_open.max() if len(n_open) else 0):
                    m.schedule(m.open_fracture, u[n_open > i], delay=i, extra=i)

    def block(self, uids, name):
        """ A blocked intervention: its injuries are left untreated, and death without care is checked tomorrow """
        m = self.module
        m.rt_injuries_left_untreated[uids] = m[name][uids]
        m[name][uids] = 0
        m.rt_date_death_no_med[uids] = m.day + m.pars.hsi_opening_delay_days


class HSI_RTI_Shock_Treatment(RtiHSI):
    """ Treatment of hypovolemic shock; untreated shock leads to death """
    TREATMENT_ID = 'Rti_ShockTreatment'
    FOOTPRINTS = [{'AccidentsandEmerg': 1}]

    def did_not_run(self, uids, info):
        self.module.rt_death_from_shock[uids] = True
        self.sim.demography.do_death(uids, 'RTI_death_shock')

    def apply(self, uids, info):
        m = self.module
        child = m.sim.demography.age_years[uids] < 15
        ok = np.zeros(len(uids), dtype=bool)
        ok[child] = self.get_consumables(uids[child], m.items['shock_treatment_child'])
        ok[~child] = self.get_consumables(uids[~child], m.items['shock_treatment_adult'])
        m.rt_in_shock[uids[ok]] = False
        self.add_equipment(uids[ok], {'Infusion pump', 'Drip stand', 'Oxygen cylinder, with regulator', 'Nasal Prongs', 'Anti-shock garment',
                                      *self.hs.equipment.from_pkg_names('Blood Transfusion')})
        self.fail(uids[~ok], info[~ok], death_check=False)
        return ~ok


class HSI_RTI_Fracture_Cast(RtiHSI):
    """ Casts and slings for fractures and dislocations; they heal in 7 weeks """
    TREATMENT_ID = 'Rti_FractureCast'
    FOOTPRINTS = [{'AccidentsandEmerg': 1}]

    def apply(self, uids, info):
        m, p = self.module, self.module.pars
        inj = m.injuries(uids)
        untreated = np.isnan(m.dates(uids))
        n_casts = (untreated & codes('712b', '712c', '811', '812', '813a', '813b', '813c', '822a', '822b')[inj]).sum(axis=1)
        ok = self.cons(uids, n_casts, lambda k: {**{i: k for i in m.items['plaster']}, **m.items['bandage']})
        u, inj, untreated = uids[ok], inj[ok], untreated[ok]
        self.add_equipment(u, {*self.hs.equipment.from_pkg_names('Minor Surgery'), *self.hs.equipment.from_pkg_names('Casting'), 'Crutches, Elbow', 'Crutches, Axillary'})
        elsewhere = m.bits(LISTS[MINOR], u) | m.bits(LISTS[MAJOR], u) | m.bits(LISTS[HWT], u) | m.bits(LISTS[OPEN], u)
        m.swap(u, untreated & codes('712b', '812', '813a', '813b')[inj] & ~elsewhere)
        m.set_cols(m.date_cols, u, m.bits(LISTS[CAST], u), m.day + 7 * p.rti_fracture_cast_recovery_weeks)
        m[LISTS[CAST]][u] = 0
        self.treated(u)
        self.fail(uids[~ok], info[~ok])
        return ~ok


class HSI_RTI_Open_Fracture_Treatment(RtiHSI):
    """ Antibiotics and wound care for an open fracture (and more for a contaminated wound); it heals in 7 months """
    TREATMENT_ID = 'Rti_OpenFractureTreatment'
    FOOTPRINTS = [{'MinorSurg': 1}]

    def apply(self, uids, info):
        m, p = self.module, self.module.pars
        contaminated = p.prob_open_fracture_contaminated > m.rng.rvs(uids)
        ok = self.get_consumables(uids, m.items['open_fracture_treatment'])
        ok[ok & contaminated] = self.get_consumables(uids[ok & contaminated], m.items['open_fracture_treatment_additional_if_contaminated'])
        u = uids[ok]
        self.add_equipment(u, {*self.hs.equipment.from_pkg_names('Major Surgery'), *self.hs.equipment.from_pkg_names('Casting'), 'Crutches, Elbow', 'Crutches, Axillary'})
        listed = m.bits(LISTS[OPEN], u)
        first = listed & (np.cumsum(listed, axis=1) == 1) # TLO treats the first in the list
        m.swap(u, first & (m.injuries(u) == CODE['813bo']))
        m.set_cols(m.date_cols, u, first, m.days_from_now(months=int(p.rti_open_fracture_recovery_months)))
        m.clear_bits(LISTS[OPEN], u, first)
        self.treated(u)
        self.fail(uids[~ok], info[~ok])
        return


class HSI_RTI_Suture(RtiHSI):
    """ Sutures for lacerations, which heal in 2 weeks """
    TREATMENT_ID = 'Rti_Suture'

    def __init__(self, module, under5):
        super().__init__(module)
        self.FOOTPRINTS = [{'Under5OPD' if under5 else 'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        lacerations = LACERATION[m.injuries(uids)]
        ok = self.cons(uids, lacerations.sum(axis=1), lambda k: {**{i: k for i in m.items['suture_pack']}, **m.items['cetrimide_chlorhexidine']})
        m.set_cols(m.date_cols, uids[ok], lacerations[ok], m.day + m.pars.laceration_recovery_days)
        m.rt_date_death_no_med[uids[ok]] = np.nan
        self.fail(uids[~ok], info[~ok])
        return ~ok


class HSI_RTI_Burn_Management(RtiHSI):
    """ Dressings for burns, and fluids for large burns; a day in bed """
    TREATMENT_ID = 'Rti_BurnManagement'
    FOOTPRINTS = [{'MinorSurg': 1}]
    BEDDAYS_FOOTPRINT = {'general_bed': 1}

    def apply(self, uids, info):
        m, p = self.module, self.module.pars
        inj = m.injuries(uids)
        burns = BURN[inj]
        n_burns = burns.sum(axis=1)
        big = codes('7113', '8113', '4113', '5113')[inj].any(axis=1) & (m.rng.rvs(uids) > p.prob_mild_burns)
        fluids = (n_burns > 1) | big
        items = lambda k: {**{i: k // 2 for i in m.items['burn_treatment_per_burn']}, **(m.items['ringers_lactate_for_multiple_burns'] if k % 2 else {})}
        ok = self.cons(uids, 2 * n_burns + fluids, items) # The number of burns, and whether fluids are needed, as one number
        u, inj, burns = uids[ok], inj[ok], burns[ok]
        self.add_equipment(u, {'Cradle, burns'})
        m.rt_med_int[u] = True
        # TLO's rti_find_injury_column() gives the column of the last of its burn codes found, so only that burn gets a recovery day
        rank = np.where(burns, np.searchsorted([CODE[c] for c in BURN_LIST], inj), -1)
        last = burns & (rank == rank.max(axis=1, keepdims=True))
        m.set_cols(m.date_cols, u, last, m.day + 7 * p.rti_burn_recovery_weeks)
        elsewhere = m.bits(LISTS[MAJOR], u) | m.bits(LISTS[MINOR], u) | m.bits(LISTS[CAST], u) | m.bits(LISTS[HWT], u) | m.bits(LISTS[OPEN], u)
        m.swap(u, (inj != NONE) & SWAPPING[inj] & BURN[inj] & ~elsewhere)
        m.rt_date_death_no_med[u] = np.nan
        self.fail(uids[~ok], info[~ok])
        return


class HSI_RTI_Tetanus_Vaccine(RtiHSI):
    """ A tetanus vaccine for those with a laceration or a burn """
    TREATMENT_ID = 'Rti_TetanusVaccine'
    FOOTPRINTS = [{'EPI': 1}]

    def apply(self, uids, info):
        m = self.module
        need = (LACERATION | BURN)[m.injuries(uids)].any(axis=1)
        ok = np.zeros(len(uids), dtype=bool)
        ok[need] = self.get_consumables(uids[need], m.items['tetanus_treatment'])
        self.fail(uids[need & ~ok], info[need & ~ok], death_check=False)
        return ~ok


class HSI_RTI_Acute_Pain_Management(RtiHSI):
    """ Pain relief by the worst pain of any injury: paracetamol or diclofenac for mild pain, tramadol for moderate, morphine for severe """
    TREATMENT_ID = 'Rti_AcutePainManagement'

    def __init__(self, module, under5):
        super().__init__(module)
        self.FOOTPRINTS = [{'Under5OPD' if under5 else 'Over5OPD': 1}]

    def apply(self, uids, info):
        m = self.module
        inj = m.injuries(uids)
        level = np.full(len(uids), -1)
        for i, pain in reversed(list(enumerate(PAIN))):
            level[pain[inj].any(axis=1)] = i
        ok = np.ones(len(uids), dtype=bool)
        log = lambda key, rows, desc: [logger.info(key=key, data={'person': int(u), 'pain level': PAIN_LEVELS[k]}, description=desc)
                                       for u, k in zip(uids[rows], level[rows])]
        log('Requested_Pain_Management', level >= 0, 'Summary of the pain medicine requested by each person')
        for i, key in enumerate(['pain_management_severe', 'pain_management_moderate']):
            ok[level == i] = self.get_consumables(uids[level == i], m.items[key])
        mild = level == 2
        child = mild & (m.sim.demography.age_years[uids] < 16)
        ok[child] = self.get_consumables(uids[child], m.items['pain_management_mild_under_16'])
        adult = mild & ~child
        if adult.any(): # Either medicine will do (TLO draws which to use, which changes nothing)
            ok[adult] = self.get_consumables(uids[adult], m.items['pain_management_mild_above_16']) | self.get_consumables(uids[adult], m.items['pain_management_mild_under_16'])
        log('Successful_Pain_Management', (level >= 0) & ok, 'Pain medicine successfully provided to the person')
        self.fail(uids[~ok], info[~ok], death_check=False)
        return ~ok


class HSI_RTI_Major_Surgeries(RtiHSI):
    """ A major surgery for one of the injuries planned for one, chosen at random; TBIs and amputations stay permanent """
    TREATMENT_ID = 'Rti_MajorSurgeries'
    FOOTPRINTS = [{'MajorSurg': 1}]

    def surgical_codes(self):
        allowed = self.module.pars.allowed_interventions
        return MAJOR_SURGERY | (SPINE_SURGERY if 'include_spine_surgery' in allowed else False) | (THORACOSCOPY if 'include_thoroscopy' in allowed else False)

    def apply(self, uids, info):
        m, p = self.module, self.module.pars
        ok = self.get_consumables(uids, m.items['surgery']) # Asked first, as TLO
        surgical = self.surgical_codes()
        go, col = self.choose(uids, surgical[m.injuries(uids)] & m.bits(LISTS[MAJOR], uids))
        u, k = uids[go & ok], col[go & ok]
        self.add_equipment(u, self.hs.equipment.from_pkg_names('Major Surgery'))
        inj = m.injuries(u)
        code = inj[np.arange(len(u)), k]
        at = np.zeros((len(u), 8), dtype=bool)
        at[np.arange(len(u)), k] = True
        tbi, amp = TBI[code], AMPUTATION[code]
        spine = SPINE[code] & ('include_spine_surgery' in p.allowed_interventions)
        perm = (tbi & (m.rng.rvs(u, repeats=True) < p.prob_perm_disability_with_treatment_severe_TBI)) | amp | spine
        m.rt_perm_disability[u[perm]] = True
        code = np.where(perm, P_CODE[code], code)
        m.set_cols(m.injury_cols, u, at, code[:, None])
        # TLO bug (kept to match TLO): every TBI treated by surgery gets a recovery day after the end, so none heals; fix: only the permanent ones
        m.set_cols(m.date_cols, u, at & (tbi | perm)[:, None], m.end_day)
        dates = m.dates(u)
        m.set_cols(m.date_cols, u, at & ~np.isnan(MAJOR_SURGERY_DAYS[code])[:, None] & np.isnan(dates), (m.day + np.nan_to_num(MAJOR_SURGERY_DAYS[code]))[:, None])
        m.swap(u, at & (SWAPPING & surgical)[code][:, None])
        m.clear_bits(LISTS[MAJOR], u, at)
        m.rt_date_death_no_med[u] = np.nan
        fail = go & ~ok
        self.fail(uids[fail], info[fail])
        return ~(go & ok)

    def choose(self, uids, relevant):
        """ Which of each person's injuries to treat, at random among the relevant (and whether there is one) """
        m = self.module
        n = relevant.sum(axis=1)
        go = n > 0 # TLO asserts this, after giving a blank footprint to those with none of its codes at all
        pick = np.floor(m.rng.rvs(uids, repeats=True) * np.maximum(n, 1)).astype(int)
        col = np.argmax(np.cumsum(relevant, axis=1) > pick[:, None], axis=1)
        return go, col


class HSI_RTI_Minor_Surgeries(HSI_RTI_Major_Surgeries):
    """ A minor surgery for one of the injuries planned for one, chosen at random """
    TREATMENT_ID = 'Rti_MinorSurgeries'
    FOOTPRINTS = [{'MinorSurg': 1}]

    def apply(self, uids, info):
        m = self.module
        go, col = self.choose(uids, MINOR_SURGERY[m.injuries(uids)] & m.bits(LISTS[MINOR], uids))
        ok = np.zeros(len(uids), dtype=bool)
        ok[go] = self.get_consumables(uids[go], m.items['surgery'])
        u, k = uids[ok], col[ok]
        self.add_equipment(u, self.hs.equipment.from_pkg_names('Major Surgery'))
        at = np.zeros((len(u), 8), dtype=bool)
        at[np.arange(len(u)), k] = True
        code = m.injuries(u)[np.arange(len(u)), k]
        m.set_cols(m.date_cols, u, at, (m.day + MINOR_SURGERY_DAYS[code])[:, None])
        # TLO bug (kept to match TLO): the swap of weights excludes the codes still in the minor-surgery list, which includes the one treated, so none swaps; fix: swap it
        m.clear_bits(LISTS[MINOR], u, at)
        self.treated(u)
        self.fail(uids[go & ~ok], info[go & ~ok])
        return ~ok
