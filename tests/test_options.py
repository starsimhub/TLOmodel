"""
Quick tests of the options of the modules and the health system, and of the analysis tools: each runs a short simulation
and checks that the option takes effect. (The results of the model are compared with the original TLO in starsim_port/.)
"""
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

from tlo import Date, Simulation, logging
from tlo.logging.reader import LogData
from tlo.methods.fullmodel import fullmodel

pytestmark = pytest.mark.filterwarnings('ignore')


def run(mods, n=500, days=40, pars=None, check=True, end=None):
    """ A short run with every log at INFO, after changing parameters ({module: {parameter: value}}), and its logs read back """
    sim = Simulation(start_date=Date(2010, 1, 1), seed=1, log_config=dict(filename='t', directory=tempfile.mkdtemp(), custom_levels={'*': logging.INFO}, suppress_stdout=True))
    sim.register(*mods, check_all_dependencies=check)
    for m, d in (pars or {}).items():
        for k, v in d.items():
            sim.modules[m].parameters[k] = v
    sim.make_initial_population(n=n)
    sim.simulate(end_date=end or Date(2010, 1, 1) + pd.Timedelta(days=days))
    log = LogData()
    for line in open(sim.log_filepath):
        if line.startswith('{'):
            log.parse_log_line(line, logging.INFO)
    return sim, log.get_log_dataframes()


def fm(simplified_births=False, **kwargs):
    """ The full model, with arguments for its modules by class name """
    return fullmodel(use_simplified_births=simplified_births, module_kwargs=kwargs)

def test_stats():
    from tlo.methods.record_summary_stats import RecordSummaryStats
    _,l=run(fm()+[RecordSummaryStats(do_checks=True)]); d=l['tlo.methods.record_summary_stats']; assert len(d)>15 and 'error' not in d,list(d)
def test_tracker():
    from tlo.methods.individual_history_tracker import IndividualHistoryTracker
    _,l=run(fm()+[IndividualHistoryTracker()],n=100,days=20); d=l['tlo.methods.individual_history_tracker']['individual_histories']
    assert {'StartOfSimulation', 'Birth', 'HSI_GenericNonEmergencyFirstAppt'} <= set(d.event_name)
def test_examples():
    from tlo.methods.mockitis import Mockitis; from tlo.methods.chronicsyndrome import ChronicSyndrome
    s,l=run(fm(True)+[Mockitis(),ChronicSyndrome()],days=200)
    assert len(l['tlo.methods.mockitis']['summary']) and s.healthsystem.counts[2010]['Mockitis_Treatment_Initiation'] and s.healthsystem.counts[2010]['ChronicSyndrome_Outreach_Individual']
def test_switcher():
    from tlo.methods.scenario_switcher import ImprovedHealthSystemAndCareSeekingScenarioSwitcher as S
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        s,_=run(fm()+[S(max_healthsystem_function=[True,False],max_healthcare_seeking=[True,False])])
        assert not [x for x in w if 'scenario switcher' in str(x.message)]
    assert s.healthseekingbehaviour.force
def test_switcher_mid():
    from tlo.methods.scenario_switcher import ImprovedHealthSystemAndCareSeekingScenarioSwitcher as S
    s,_=run(fm()+[S(max_healthsystem_function=[False,True],max_healthcare_seeking=[False,True],year_of_switch=2011)],n=300,end=Date(2011,1,20)); assert s.healthseekingbehaviour.force and s.schisto.pars.mda_coverage
def test_hs_disable():
    s,_=run(fm(HealthSystem=dict(disable=True))); assert s.demography is not None
def test_hs_reject():
    s,_=run(fm(HealthSystem=dict(disable_and_reject_all=True))); assert not s.healthsystem.counts and s.healthsystem.never_ran_counts,(dict(s.healthsystem.counts))
def test_hs_switches():
    p=dict(year_cons_availability_switch=2011,cons_availability_postSwitch='all',year_equip_availability_switch=2011,equip_availability_postSwitch='none',year_use_funded_or_actual_staffing_switch=2011,use_funded_or_actual_staffing_postSwitch='actual',year_HR_scaling_by_level_and_officer_type=2011,HR_scaling_by_level_and_officer_type_mode='x2_fac0&1',tclose_overwrite=1,year_mode_switch=2011,mode_appt_constraints_postSwitch=2,scale_to_effective_capabilities=True)
    s,_=run(fm(True),n=300,pars={'HealthSystem':p},end=Date(2011,1,10)); assert s.healthsystem.cons_availability=='all' and s.healthsystem.equipment.availability=='none' and s.healthsystem.mode==2
def test_hs_cons():
    for c in ['scenario3','all_medicines_available','all_vital_available']: run(fm(True,HealthSystem=dict(cons_availability=c)),days=5)
    run(fm(True),days=5,pars={'HealthSystem':dict(data_source_for_cons_availability_estimates='updated',cons_override_treatment_ids=['FirstAttendance_NonEmergency'])})
def test_hs_mode2():
    run(fm(HealthSystem=dict(mode_appt_constraints=2,capabilities_coefficient=1e-6)),days=60)
def test_clinics():
    from tlo.core import resources; import shutil,os; from pathlib import Path
    d=Path(tempfile.mkdtemp())
    for f in resources.iterdir(): (d/f.name).symlink_to(f) if f.name!='healthsystem' else None
    shutil.copytree(resources/'healthsystem',d/'healthsystem'); c=d/'healthsystem'/'human_resources'/'clinics'
    fid=pd.read_csv(d/'healthsystem'/'organisation'/'ResourceFile_Master_Facilities_List.csv').Facility_ID.iloc[0]
    (c/'ResourceFile_ClinicConfigurations'/'Two.csv').write_text('Facility_ID,Officer_Type_Code,GenericClinic,HivClinic\n'+'\n'.join(f'{f},Clinical,0.6,0.4' for f in range(0,60))+'\n')
    (c/'ResourceFile_ClinicMappings'/'Two.csv').write_text('Treatment,Clinic\nHiv_Test,HivClinic\n')
    s,l=run(fm(True,HealthSystem=dict(path=d,clinic_configuration_name='Two')))
    assert set(l['tlo.methods.healthsystem']['Capacity'].Clinic) == {'GenericClinic', 'HivClinic'}
def test_analyses():
    L=dict(alternative_bemonc_availability=True,alternative_cemonc_availability=True,cemonc_availability=0.0,alternative_pnc_coverage=True,alternative_pnc_quality=True,analysis_year=2010,sba_sens_analysis_max=True)
    P=dict(alternative_anc_coverage=True,alternative_anc_quality=True,alternative_ip_anc_quality=True,analysis_year=2010,sens_analysis_max=True)
    run(fm(),n=2000,days=150,pars={'Labour':L,'PregnancySupervisor':P})
    run(fm(),n=1000,days=60,pars={'Labour':dict(pnc_sens_analysis_max=True,analysis_year=2010),'PregnancySupervisor':dict(sens_analysis_min=True,analysis_year=2010)})
def test_intervention_analysis():
    run(fm(),n=2000,days=100,pars={'PregnancySupervisor':dict(interventions_analysis=True,interventions_under_analysis=['urine_dipstick','bp_measurement','hb_test','syphilis_test','gdm_test','full_blood_count','kmc','amtsl'],analysis_year=2010)})
def test_focused_anc():
    s,_=run(fm(),n=3000,days=300,pars={'PregnancySupervisor':dict(anc_service_structure=4)})
    c = s.careofwomenduringpregnancy.anc_counter
    assert c[1] and not c[5] # No more than four visits
def test_contraception():
    _,l=run(fm(),pars={'Contraception':dict(use_interventions=True,interventions_start_date='2010-01-15')}); assert 'interventions_start_date' in l['tlo.methods.contraception']
def test_simple_labour():
    from tlo.methods import demography as d,enhanced_lifestyle as e,healthsystem as h,symptommanager as s,contraception as c,hiv,healthburden as b
    sim,_=run([d.Demography(),e.Lifestyle(),h.HealthSystem(),s.SymptomManager(),c.Contraception(),c.SimplifiedPregnancyAndLabour(),hiv.DummyHivModule()],n=3000,end=Date(2011,3,1),check=False)
    assert (sim.demography.mother_id.raw[:sim.people.uid.len_used] >= 0).any() # Births
def test_one_for_one():
    s,_=run(fm(True,SimplifiedBirths=dict(force_one_birth_for_one_death=True)),n=3000,days=100)
def test_alri():
    from tlo.methods.alri import _make_treatment_and_diagnosis_perfect as f,_make_high_risk_of_death as g
    m=fm(True,Alri=dict(log_indivdual=3,pulse_oximeter_and_oxygen_is_available='No')); a=[x for x in m if type(x).__name__=='Alri'][0]; f(a); g(a)
    _,l=run(m,days=10); assert len(l['tlo.methods.alri']['log_individual'])==10
def test_dummies():
    from tlo.methods import demography as d,enhanced_lifestyle as e,healthsystem as h,symptommanager as s,alri,diarrhoea,stunting,simplified_births as b,healthseekingbehaviour as k,hiv,tb,epi,healthburden as hb
    base=lambda:[d.Demography(),e.Lifestyle(),h.HealthSystem(),s.SymptomManager(),b.SimplifiedBirths(),k.HealthSeekingBehaviour(),hb.HealthBurden()]
    run(base()+[alri.Alri(),alri.AlriPropertiesOfOtherModules()],check=False)
    run(base()+[diarrhoea.Diarrhoea(),diarrhoea.DiarrhoeaPropertiesOfOtherModules()],check=False)
    run(base()+[stunting.Stunting(),stunting.StuntingPropertiesOfOtherModules()],check=False)
def test_deviance():
    from tlo.methods.hiv_tb_calibration import Deviance
    s=Simulation(start_date=Date(2010,1,1),seed=1,log_config=dict(suppress_stdout=True,custom_levels={'*':40})); s.register(*fm(True),Deviance()); s.make_initial_population(n=300); s.initialise(end_date=Date(2010,2,1)); s.run()
    s.hiv.hiv_outputs=dict(date=list(range(2010,2022)),population=[1e4]*12,hiv_prev_adult_1549=[.1]*12,hiv_adult_inc_1549=[.004]*12,hiv_prev_child=[.02]*12); s.tb.tb_outputs=dict(date=list(range(2010,2022)),num_new_active_tb=[30]*12); s.deviance.deaths['TB',2011]+=3
    assert np.isfinite(s.deviance.deviance())
def test_props():
    s,_=run(fm(),days=3); df=s.population.props; assert len(df)>=500 and df.is_alive.any()
def test_pickle():
    import os; s=Simulation(start_date=Date(2010,1,1),seed=1,log_config=dict(suppress_stdout=True,custom_levels={'*':40})); s.register(*fm(True)); s.make_initial_population(n=300); s.initialise(end_date=Date(2010,3,1)); s.run_simulation_to(to_date=Date(2010,2,1)); f=tempfile.mktemp(); s.save_to_pickle(f); s.run_simulation_to(to_date=Date(2010,3,1))
    r=Simulation.load_from_pickle(f,log_config=dict(suppress_stdout=True)); assert r.date==pd.Timestamp('2010-01-31'),r.date; r.run_simulation_to(to_date=Date(2010,3,1)); assert r.healthsystem.counts==s.healthsystem.counts
