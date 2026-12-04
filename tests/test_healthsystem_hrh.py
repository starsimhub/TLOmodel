"""
Test whether the system runs under multiple configurations of the healthsystem.

This test file is focussed on controlling the behaviour of the module in allocation its human resources:
 * Mode1
 * Mode 2 (including rescaling and clinics).

(TLO's tests read the detailed log of each HSI, which the port does not write; these read the counts of HSIs run and
never run, by year, which the HealthSystem keeps, or record which people each HSI ran for.)
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import starsim as ss

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.core import resources
from tlo.methods import (
    chronicsyndrome,
    demography,
    enhanced_lifestyle,
    epi,
    healthseekingbehaviour,
    healthsystem,
    hiv,
    mockitis,
    simplified_births,
    symptommanager,
    tb,
)
from tlo.methods.fullmodel import fullmodel
from tlo.methods.healthsystem import HSI

start_date = Date(2010, 1, 1)
end_date = Date(2012, 1, 1)
popsize = 200


def resources_with_files(tmpdir, files: dict) -> Path:
    """ A copy of the resource files (as links), with some files replaced: {path relative to the resources: text} """
    root = Path(tmpdir) / 'resources_copy'
    replaced = {Path(p) for p in files}
    parents = {q for p in replaced for q in p.parents}

    def mirror(src: Path, rel: Path):
        (root / rel).mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            r = rel / f.name
            if r in replaced:
                continue
            if r in parents:
                mirror(f, r)
            else:
                (root / r).symlink_to(f)

    mirror(resources, Path('.'))
    for p, text in files.items():
        (root / p).write_text(text)
    return root


class RecordingHSI(HSI):
    """ An HSI that records the people it ran for """
    TREATMENT_ID = 'HSI_Dummy'
    FACILITY_LEVEL = '1a'
    FOOTPRINTS = [{}]

    def __init__(self, module):
        super().__init__(module)
        self.ran = []

    def apply(self, uids, info):
        self.ran.extend(uids.tolist())


def make_hsi(treatment_id, level, footprint, did_not_run=None):
    class DummyHSIEvent(RecordingHSI):
        TREATMENT_ID = treatment_id
        FACILITY_LEVEL = level
        FOOTPRINTS = [footprint]

        def did_not_run(self, uids, info):
            if did_not_run is not None:
                return np.full(len(uids), did_not_run)
    return DummyHSIEvent


class DummyModule(Module):
    pass


def never_ran(sim):
    return sum(sum(c.values()) for c in sim.healthsystem.never_ran_counts.values())


def ran(sim, treatment_id=None):
    return sum(sum(n for t, n in c.items() if treatment_id in (None, t)) for c in sim.healthsystem.counts.values())


def run_with_mockitis_and_chronicsyndrome(tmpdir, seed, n=popsize, end=end_date, **hs_kwargs):
    sim = Simulation(start_date=start_date, seed=seed, log_config={
        "filename": "log", "directory": tmpdir, "suppress_stdout": True,
        "custom_levels": {"tlo.methods.healthsystem": logging.DEBUG, "tlo.methods.healthsystem.summary": logging.INFO}})
    sim.register(
        demography.Demography(),
        simplified_births.SimplifiedBirths(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(**hs_kwargs),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        mockitis.Mockitis(),
        chronicsyndrome.ChronicSyndrome(),
    )
    sim.make_initial_population(n=n)
    return sim


def mockitis_cured(sim):
    alive = sim.people.alive.uids
    return (sim.mockitis.mi_status[alive] == sim.mockitis.mi_status.code('P')).sum()


@pytest.mark.slow
def test_policy_and_lowest_priority_and_fasttracking_enforced(seed, tmpdir):
    """The priority set by the policy should overwrite the priority the event was scheduled with. If the priority
    is below the lowest one considered, the event will not run (never_ran at tclose). If a TREATMENT_ID
    and a person characteristic warrant it, fast-tracking is enabled."""
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        healthsystem.HealthSystem(
            disable=False,
            randomise_queue=True,
            ignore_priority=False,
            mode_appt_constraints=2,
            policy_name="Test",  # Test policy enforcing lowest_priority_policy
            cons_availability="all",
        ),
        symptommanager.SymptomManager(),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        enhanced_lifestyle.Lifestyle(),
        epi.Epi(),
        hiv.Hiv(),  # (TLO: run_with_checks=False, which the port does not have)
        tb.Tb(),
        DummyModule(),
        check_all_dependencies=False,
    )
    sim.make_initial_population(n=100)
    sim.initialise(end_date=start_date + pd.DateOffset(days=60))
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=5))

    hs = sim.modules["HealthSystem"]
    q = hs.queue
    hsi = RecordingHSI(sim.modules["DummyModule"])
    person = ss.uids([0])
    rng = np.random.default_rng(seed % 2**32)

    def priority_in_queue():
        rows = np.flatnonzero(q.flush().hsi == q.code(hsi, hsi.FACILITY_LEVEL))
        assert len(rows) == 1
        p = int(q.priority[rows[0]])
        q.drop(q.hsi == q.code(hsi, hsi.FACILITY_LEVEL))  # clear it from the queue
        return p

    # Overwrite one of the Treatments with HSI_Dummy, and assign it a policy priority
    rank = hs.priority_rank.rename(index={"Alri_Pneumonia_Treatment_Outpatient": "HSI_Dummy"})
    hs.priority_rank = rank
    rank.loc["HSI_Dummy", "Priority"] = 0

    # Schedule an 'HSI_Dummy' event with priority different from policy one
    hs.schedule(hsi, person, topen=hs.day + rng.integers(1, 30), priority=1)
    assert priority_in_queue() == 0  # Check that the event's priority is the policy one

    # Make
    # i) both policy priority and scheduled priority =2,
    # ii) HSI_Dummy eligible for fast-tracking for tb_diagnosed individuals exclusively,
    # iii) person for whom HSI will be scheduled tb-positive (hence fast-tracking eligible)
    # and check that person is fast-tracked with priority=1
    rank.loc["HSI_Dummy", ["Priority", "FT_if_5orUnder", "FT_if_pregnant", "FT_if_Hivdiagnosed", "FT_if_tbdiagnosed"]] = \
        [2, -1, -1, -1, 1]
    sim.tb.tb_diagnosed[person] = True
    hs.schedule(hsi, person, topen=hs.day + rng.integers(1, 30), priority=2)
    assert priority_in_queue() == 1  # Check that the event priority is the fast tracking one

    # Repeat, but now assigning priority below threshold through policy, to check that the event does not run.
    rank.loc["HSI_Dummy", ["Priority", "FT_if_tbdiagnosed"]] = [7, -1]
    tclose = hs.day + 35
    hs.schedule(hsi, person, topen=hs.day + rng.integers(1, 30), tclose=tclose, priority=1)

    # Check that the event never runs, and is recorded as never having run once its tclose has passed (TLO: on tclose
    # itself, for an HSI below the lowest priority; here, as for any HSI that has not run, on the day after tclose)
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(tclose)))
    assert not hsi.ran
    assert hs.never_ran_counts[2010]["HSI_Dummy"] == 0
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=int(tclose) + 2))
    assert not hsi.ran
    assert hs.never_ran_counts[2010]["HSI_Dummy"] == 1


@pytest.mark.slow
def test_run_in_mode_1_with_capacity(tmpdir, seed):
    # All events should run (Mode 1 -> elastic constraints)
    sim = run_with_mockitis_and_chronicsyndrome(tmpdir, seed, service_availability=["*"], capabilities_coefficient=1.0,
                                                mode_appt_constraints=1)
    sim.simulate(end_date=end_date)

    assert ran(sim) > 0
    assert never_ran(sim) == 0
    # Squeeze factors are always zero (in the log)
    summary = parse_log_file(sim.log_filepath)["tlo.methods.healthsystem.summary"]["HSI_Event"]
    assert all(v == 0.0 for d in summary["squeeze_factor"] for v in d.values())

    # Check that some mockitis cured occurred (though health system)
    assert mockitis_cured(sim) > 0


@pytest.mark.slow
def test_policy_has_no_effect_on_mode1(tmpdir, seed):
    """Events ran in mode 1 should be identical regardless of policy assumed.
    In policy "No Services", have set all HSIs to priority below lowest_priority_considered,
    in mode 1 they should all be scheduled and delivered regardless"""
    output = []
    policy_list = ["Naive", "Test Mode 1", "", "ClinicallyVulnerable"]
    for policy in policy_list:
        sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
        sim.register(*fullmodel(module_kwargs={
            "HealthSystem": {"capabilities_coefficient": 1.0, "mode_appt_constraints": 1, "policy_name": policy}}))
        sim.make_initial_population(n=popsize)
        sim.simulate(end_date=start_date + pd.DateOffset(months=6))  # (TLO: two years)
        output.append((dict(sim.healthsystem.counts), dict(sim.healthsystem.never_ran_counts)))

    assert sum(output[0][0][2010].values()) > 0
    for i in range(1, len(policy_list)):
        assert output[0] == output[i]


@pytest.mark.slow
def test_rescaling_capabilities_based_on_load_factors(tmpdir, seed):
    # Capabilities should increase when a HealthSystem that has low capabilities changes mode with
    # the option `scale_to_effective_capabilities` set to `True`.
    n_sim_initial_population = 1000
    n_pop_2010 = 14.6e6
    # Ensure capabilities are much smaller (1/1000) than expected given initial pop size
    small_capabilities = (n_sim_initial_population / n_pop_2010) / 10000

    sim = run_with_mockitis_and_chronicsyndrome(tmpdir, seed, n=n_sim_initial_population,
                                                capabilities_coefficient=small_capabilities)

    # Define the "switch" from Mode 1 to Mode 1, with the rescaling
    hs_params = sim.modules["HealthSystem"].parameters
    hs_params["mode_appt_constraints"] = 1
    hs_params["mode_appt_constraints_postSwitch"] = 1
    hs_params["year_mode_switch"] = start_date.year + 1
    hs_params["scale_to_effective_capabilities"] = True

    sim.simulate(end_date=end_date)

    output = parse_log_file(sim.log_filepath, level=logging.INFO)
    capacity_by_officer_and_level = output["tlo.methods.healthsystem.summary"]["Capacity_By_FacID_and_Officer"]

    row_2010 = capacity_by_officer_and_level.loc[capacity_by_officer_and_level["date"] == "2010-12-31"].squeeze()
    row_2011 = capacity_by_officer_and_level.loc[capacity_by_officer_and_level["date"] == "2011-12-31"].squeeze()

    # Check that load has significantly reduced in second year, thanks to the significant rescaling of capabilities.
    results = {}
    for col in capacity_by_officer_and_level.columns:
        if col == "date":
            continue
        if not (capacity_by_officer_and_level[col] == 0).any() and ("GenericClinic" in col):
            results[col] = row_2010[col] / row_2011[col] > 10

    assert len(results) > 0
    assert all(results.values())


@pytest.mark.slow
def test_run_in_mode_2_with_capacity(tmpdir, seed):
    # All events should run (Mode 2 -> hard constraints)
    sim = run_with_mockitis_and_chronicsyndrome(tmpdir, seed, service_availability=["*"], capabilities_coefficient=1.0,
                                                mode_appt_constraints=2)
    sim.simulate(end_date=end_date)

    assert ran(sim) > 0
    assert never_ran(sim) == 0
    assert mockitis_cured(sim) > 0


@pytest.mark.slow
@pytest.mark.group2
def test_run_in_mode_2_with_no_capacity(tmpdir, seed):
    # No individual level events (with non-blank footprint) should run. (Mode 2 -> hard constraints)
    sim = run_with_mockitis_and_chronicsyndrome(tmpdir, seed, n=100, service_availability=["*"],
                                                capabilities_coefficient=0.0, mode_appt_constraints=2)
    sim.simulate(end_date=Date(2011, 1, 1))

    output = parse_log_file(sim.log_filepath, level=logging.DEBUG)
    summary = output["tlo.methods.healthsystem.summary"]

    # not any HSI with non-blank footprints ran, but some HSIs did not run
    assert all(d == {} for d in summary["HSI_Event_non_blank_appt_footprint"]["TREATMENT_ID"])
    assert never_ran(sim) > 0
    assert (output["tlo.methods.healthsystem"]["Capacity"]["Frac_Time_Used_Overall"] == 0.0).all()

    # Check that no Mockitis cures occurred (though health system)
    assert np.isnan(sim.mockitis.mi_date_cure.raw[:sim.people.uid.len_used]).all()
    assert mockitis_cured(sim) == 0


def capabilities_with(hs, facility_rows, need, amount):
    """ Today's staff time, with the time of the officers needed (`need` > 0) at some rows set to an amount """
    caps = hs.capabilities_today().copy()
    for row in facility_rows:
        caps[row, need > 0] = amount[row] if isinstance(amount, dict) else amount
    return caps


def test_mode_appt_constraints2_on_healthsystem(seed, tmpdir):
    """Test that mode_appt_constraints=2 leads to correct constraints on number of HSIs that can run,
    in particular:
    - If capabilities required to carry out an hsi at facility have been exhausted for the day, the hsi
      cannot be ran;
    - HSIs with higher priority are ran preferentially;
    - Competition for resources takes place at facility level;
    """
    sim = Simulation(start_date=start_date, seed=seed, log_config=dict(suppress_stdout=True))
    sim.register(
        demography.Demography(),
        healthsystem.HealthSystem(
            capabilities_coefficient=1.0,
            mode_appt_constraints=2,
            ignore_priority=False,
            randomise_queue=True,
            policy_name="",
            use_funded_or_actual_staffing="funded_plus",
        ),
        DummyModule(),
    )
    tot_population = 100
    sim.make_initial_population(n=tot_population)
    sim.initialise(end_date=start_date + pd.DateOffset(days=1))
    hs = sim.healthsystem

    # Split individuals equally across two districts
    uids = sim.people.alive.uids
    assert len(uids) == tot_population
    half = int(tot_population / 2)
    sim.demography.district_of_residence[uids[:half]] = 0
    sim.demography.district_of_residence[uids[half:]] = 1

    # Schedule an identical appointment for all individuals, assigning priority as follows:
    # - In first district, half individuals have priority=0 and half priority=1
    # - In second district, half individuals have priority=2 and half priority=3
    hsi = make_hsi("DummyHSIEvent", "1a", {"MinorSurg": 1})(sim.modules["DummyModule"])
    priority = {}
    for i, uid in enumerate(uids):
        priority[int(uid)] = int(i / half) * 2 + i % 2
        hs.schedule(hsi, [uid], topen=0, tclose=1, priority=priority[int(uid)])

    # Now adjust capabilities available: in each district, the time needed for a quarter of the appointments (in the
    # second district, tuned to be those required to run all priority=2 events under the maximum squeeze allowed for
    # this priority, which currently is zero)
    need = hs.footprint_minutes({"MinorSurg": 1}, "1a")
    rows = hs.rows(hs.facility_ids(uids[[0, half]], "1a"), hsi.TREATMENT_ID)
    caps = capabilities_with(hs, rows, need, 0.0)
    for row in rows:
        caps[row, need > 0] = need[need > 0] * (tot_population / 4)
    hs.capabilities_today = lambda: caps

    # Run the health system for one day
    sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=1))
    n_ran = Counter(priority[u] for u in hsi.ran)

    # Check that some events could run, but not all
    assert len(hsi.ran) < tot_population, "All events ran"
    assert len(hsi.ran) != 0, "No events ran"

    # Within district, check that appointments with higher priority occurred more frequently
    assert n_ran[0] > n_ran[1]
    assert n_ran[2] > n_ran[3]

    # Check that if capabilities ran out in one district, capabilities in different district cannot be accessed
    assert n_ran[2] > n_ran[1]

    # Check that exactly all priority=2 appointments were allowed and no priority=3
    assert (n_ran[2] == int(tot_population / 4)) & (n_ran[3] == 0)


@pytest.mark.slow
def test_run_in_mode_2_with_capacity_with_health_seeking_behaviour(tmpdir, seed):
    # All events should run (Mode 2 -> hard constraints)
    sim = run_with_mockitis_and_chronicsyndrome(tmpdir, seed, service_availability=["*"], capabilities_coefficient=1.0,
                                                mode_appt_constraints=2)
    sim.simulate(end_date=end_date)

    # Check for the occurrence of the GenericFirstAppt which is created by the HSB module
    assert ran(sim, "FirstAttendance_NonEmergency") > 0

    # Check that some mockitis cured occurred (though health system)
    assert mockitis_cured(sim) > 0


def test_mode_2_clinics(seed, tmpdir):
    """Test that clinics work as expected in mode_appt_constraints=2. Specifically:
    - An HSI Event whose treatment id is mapped to a specific clinic runs if corresponding
    clinic capabilities are available;
    - Conversely, if the clinic specific capabilities run out, then the event DOES NOT run even if
    GenericClinic capabilities are available;
    - An event whose treatment id is not mapped to a specific clinic runs if GenericClinic
    capabilities are available;
    - Conversely, an event whose treatment id is not mapped to a specific clinic does not run
    if GenericClinic capabilities are not available;
    """
    tot_population = 100
    hsi_generic = make_hsi("DummyHSIEventGenericClinic", "0", {"ConWithDCSA": 1}, did_not_run=False)
    hsi_clinic1 = make_hsi("DummyHSIEvent", "0", {"ConWithDCSA": 1}, did_not_run=False)

    # The level-0 facility of the first district, where everyone lives: 40% of its DCSA time is in the GenericClinic,
    # and 60% in Clinic1, which gives the treatment 'DummyHSIEvent'
    mfl = pd.read_csv(resources / 'healthsystem' / 'organisation' / 'ResourceFile_Master_Facilities_List.csv')
    first_district = pd.read_csv(resources / 'demography' / 'ResourceFile_Population_2010.csv').sort_values(
        'District_Num').District.iloc[0]
    facility_id = int(mfl.loc[(mfl.District == first_district) & (mfl.Facility_Level == '0'), 'Facility_ID'].iloc[0])
    clinics = 'healthsystem/human_resources/clinics'
    path = resources_with_files(tmpdir, {
        f'{clinics}/ResourceFile_ClinicConfigurations/Default.csv':
            f'Facility_ID,Officer_Type_Code,Clinic1,GenericClinic\n{facility_id},DCSA,0.6,0.4\n',
        f'{clinics}/ResourceFile_ClinicMappings/Default.csv': 'Treatment,Clinic\nDummyHSIEvent,Clinic1\n',
    })

    def create_simulation():
        sim = Simulation(start_date=start_date, seed=0, log_config=dict(suppress_stdout=True))
        sim.register(
            demography.Demography(),
            healthsystem.HealthSystem(
                path=path,
                capabilities_coefficient=1.0,
                mode_appt_constraints=2,
                ignore_priority=False,
                randomise_queue=True,
                policy_name="",
                use_funded_or_actual_staffing="funded_plus",
            ),
            DummyModule(),
        )
        sim.make_initial_population(n=tot_population)
        sim.initialise(end_date=sim.start_date + pd.DateOffset(years=1))
        # Assign the entire population to the first district, so that all events are run in the same facility
        sim.demography.district_of_residence[sim.people.alive.uids] = 0
        module = sim.modules["DummyModule"]
        sim.hsis = {'GenericClinic': hsi_generic(module), 'Clinic1': hsi_clinic1(module)}
        return sim

    def schedule_hsi_events(ngenericclinic, nclinic1, sim):
        alive_ids = sim.people.alive.uids
        for clinic, n_before, n in [('GenericClinic', 0, ngenericclinic), ('Clinic1', ngenericclinic, nclinic1)]:
            for i in range(n):
                person = int(alive_ids[(n_before + i) % len(alive_ids)])
                if i in [1, 3, 5, 7]:  # Schedule some events for the future
                    topen, tclose = sim.healthsystem.day + i, None
                else:
                    topen, tclose = sim.healthsystem.day, sim.healthsystem.day + 1
                sim.healthsystem.schedule(sim.hsis[clinic], [person], topen=topen, tclose=tclose, priority=1)

    def set_capabilities(sim, generic, clinic1):
        """ The DCSA time at the facility in each clinic, as a number of appointments """
        hs = sim.healthsystem
        need = hs.footprint_minutes({"ConWithDCSA": 1}, "0")
        caps = hs.capabilities_today().copy() * 0.0
        for treatment_id, n in [('DummyHSIEventGenericClinic', generic), ('DummyHSIEvent', clinic1)]:
            caps[hs.rows([facility_id], treatment_id)[0], need > 0] = need[need > 0] * n
        hs.capabilities_today = lambda: caps

    def run(sim):
        sim.run_simulation_to(to_date=start_date + pd.DateOffset(days=8))
        return {clinic: len(hsi.ran) for clinic, hsi in sim.hsis.items()}

    sim = create_simulation()
    hs = sim.healthsystem

    ## Test that capabilities are split according the proportion specified for the Facility Id and officer combination
    dcsa = hs.officers.index('DCSA')
    clinic1 = hs.minutes[hs.rows([facility_id], 'DummyHSIEvent')[0], dcsa]
    other_clinic = hs.minutes[hs.rows([facility_id], 'DummyHSIEventGenericClinic')[0], dcsa]
    assert other_clinic > 0
    assert abs(clinic1 / other_clinic - 0.6 / 0.4) < 1e-7, "GenericClinic capabilities are not split correctly"

    ## Test 1: enough capabilities available to run all events
    schedule_hsi_events(50, 50, sim)
    set_capabilities(sim, tot_population, tot_population)
    ran_by_clinic = run(sim)
    assert sum(ran_by_clinic.values()) == tot_population, "All events did not run!!"
    assert ran_by_clinic['Clinic1'] == tot_population // 2, "Unexpected count of Clinic1 events"
    assert ran_by_clinic['GenericClinic'] == tot_population // 2, "Unexpected count of GenericClinic events"

    ## Test 2: Events requiring GenericClinic capabilities do not run if those capabilities are unavailable
    sim = create_simulation()
    schedule_hsi_events(tot_population // 2, tot_population // 2, sim)
    set_capabilities(sim, 0, tot_population)
    ran_by_clinic = run(sim)
    assert ran_by_clinic['Clinic1'] == tot_population // 2, "Unexpected count of Clinic1 events"
    assert ran_by_clinic['GenericClinic'] == 0, "Unexpected count of GenericClinic events"

    ## Test 3: Events requiring Clinic1 capabilities do not run if those capabilities are unavailable
    sim = create_simulation()
    schedule_hsi_events(tot_population // 2, tot_population // 2, sim)
    set_capabilities(sim, tot_population, 0)
    ran_by_clinic = run(sim)
    assert ran_by_clinic['Clinic1'] == 0
    assert ran_by_clinic['GenericClinic'] == tot_population // 2

    ## Test 4: Queue up GenericClinic/Clinic1/GenericClinic/Clinic1; have Clinic1 capabilities run out
    ## and ensure GenericClinic events still run.
    sim = create_simulation()
    schedule_hsi_events(25, 0, sim)
    schedule_hsi_events(0, 25, sim)
    schedule_hsi_events(25, 0, sim)
    schedule_hsi_events(0, 25, sim)
    set_capabilities(sim, tot_population / 2, 0)
    ran_by_clinic = run(sim)
    assert sum(ran_by_clinic.values()) == tot_population // 2, "Unexpected number of events"
    assert ran_by_clinic['Clinic1'] == 0, "No additional NonFungible events ran"
    assert ran_by_clinic['GenericClinic'] == tot_population // 2, "Scheduled GenericClinic events ran"
