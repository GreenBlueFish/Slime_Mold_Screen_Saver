//! Integration tests for task 8.2: the CPU backend's *parallel* per-frame
//! passes must produce EXACTLY the same result as the single-threaded
//! reference pipeline (`sim::pipeline`) over the same `sim_math` on a small
//! grid (R3.1, R3.6).
//!
//! `CpuSimulation::step` runs: clamp_dt → (parallel) sense/steer/move →
//! (delegated) deposit → (delegated) decay → (parallel) diffuse(map→scratch) →
//! swap → frame += 1. That is byte-for-byte the same ordering and arithmetic as
//! `pipeline::step_frame` (clamp_dt → step_agents → deposit → decay → diffuse →
//! swap). These tests lock that equivalence in place so the threading can never
//! silently diverge from the reference.

use slime_mold_screensaver::cpu::CpuSimulation;
use slime_mold_screensaver::settings::Species;
use slime_mold_screensaver::sim::{pipeline, Agent, SimulationEngine, TrailMap, Vec2};

/// A normal frame delta; `clamp_dt(0.016) == 0.016`, so both the sim and the
/// reference see the identical value.
const DT: f32 = 0.016;

/// Build a species with the default parameters, then override the three trail
/// rates so decay/diffuse per-cell species ownership is actually exercised
/// (distinct species must produce distinct per-cell behavior).
fn species_with_rates(deposit: f32, decay: f32, diffuse: f32) -> Species {
    let mut s = Species::default_species();
    s.trail_deposit_weight = deposit;
    s.trail_decay_rate = decay;
    s.trail_diffuse_rate = diffuse;
    s
}

/// A couple of species with clearly different decay/diffuse rates so that the
/// owning-species lookup in decay/diffuse matters.
fn two_distinct_species() -> Vec<Species> {
    vec![
        species_with_rates(0.8, 0.2, 3.0),
        species_with_rates(0.5, 1.5, 6.0),
    ]
}

/// Assert two trail maps are exactly equal (dimensions + both channels,
/// intensity compared with `==` so any bit of divergence fails).
fn assert_maps_eq(a: &TrailMap, b: &TrailMap, ctx: &str) {
    assert_eq!(a.width, b.width, "{ctx}: width differs");
    assert_eq!(a.height, b.height, "{ctx}: height differs");
    assert_eq!(
        a.species, b.species,
        "{ctx}: species channel differs"
    );
    assert_eq!(
        a.intensity.len(),
        b.intensity.len(),
        "{ctx}: intensity length differs"
    );
    for (i, (x, y)) in a.intensity.iter().zip(b.intensity.iter()).enumerate() {
        assert_eq!(x, y, "{ctx}: intensity[{i}] differs: {x} != {y}");
    }
}

/// 1) The reference pipeline is deterministic: running the exact same
///    sequence (step_agents → deposit → decay → diffuse) twice over identical
///    fresh copies yields identical agents and maps. This locks the reference
///    as a stable oracle for the equivalence tests below.
#[test]
fn reference_pipeline_is_deterministic() {
    let species = two_distinct_species();

    // A tiny hand-built scenario: 8x6 grid, a few agents at known positions,
    // headings, and species.
    let make_scenario = || {
        let map = TrailMap::new(8, 6);
        let agents = vec![
            Agent { x: 1.5, y: 1.5, heading: 0.0, species: 0 },
            Agent { x: 4.0, y: 2.0, heading: 1.2, species: 1 },
            Agent { x: 6.5, y: 4.5, heading: 3.0, species: 0 },
            Agent { x: 2.0, y: 5.0, heading: 5.1, species: 1 },
        ];
        (agents, map)
    };

    // Run the reference sequence once.
    let (mut agents_a, mut map_a) = make_scenario();
    let mut scratch_a = map_a.clone();
    pipeline::step_agents(&mut agents_a, &map_a, &species, DT, 0);
    pipeline::deposit(&agents_a, &mut map_a, &species);
    pipeline::decay(&mut map_a, &species, DT);
    pipeline::diffuse(&map_a, &mut scratch_a, &species, DT);
    // scratch_a now holds the diffused result.

    // Run the identical sequence a second time on identical fresh copies.
    let (mut agents_b, mut map_b) = make_scenario();
    let mut scratch_b = map_b.clone();
    pipeline::step_agents(&mut agents_b, &map_b, &species, DT, 0);
    pipeline::deposit(&agents_b, &mut map_b, &species);
    pipeline::decay(&mut map_b, &species, DT);
    pipeline::diffuse(&map_b, &mut scratch_b, &species, DT);

    assert_eq!(agents_a, agents_b, "reference agents must be deterministic");
    assert_maps_eq(&scratch_a, &scratch_b, "reference diffused map");
}

/// 2) THE CORE EQUIVALENCE TEST (R3.1, R3.6): one parallel `CpuSimulation::step`
///    equals one single-threaded `pipeline::step_frame` over the sim's own
///    seeded initial state.
///
/// We cannot set the sim's private initial agents, so we snapshot them through
/// the public getters BEFORE stepping, then drive the reference `step_frame`
/// over those snapshots with `frame = 0` (the sim's first step uses frame 0,
/// incrementing afterwards) and the SAME `species` vec and `dt`.
#[test]
fn cpu_step_equals_reference_step_frame() {
    let species = two_distinct_species();

    let mut sim = CpuSimulation::with_dimensions(
        species.clone(),
        16,
        16,
        120,
        640,
        360,
        0x51_1E_5EED,
    );

    // Snapshot the sim's initial state via the public getters.
    let agents0 = sim.agents().to_vec();
    let map0 = sim.trail_map().clone();
    assert_eq!(sim.frame(), 0, "first step must use frame 0");

    // Parallel path: advance the real backend one frame.
    sim.step(DT);

    // Single-threaded reference over the SAME initial snapshots. `step_frame`
    // does step_agents → deposit → decay → diffuse(map→scratch) → swap, which
    // is exactly what `CpuSimulation::step` does, and it clamps `dt` the same
    // way the sim does, so the results must be identical.
    let mut ragents = agents0;
    let mut rmap = map0.clone();
    let mut rscratch = map0; // any same-sized buffer; step_frame overwrites it
    pipeline::step_frame(&mut ragents, &mut rmap, &mut rscratch, &species, DT, 0);

    assert_eq!(
        sim.agents(),
        ragents.as_slice(),
        "parallel agents must equal the reference agents exactly"
    );
    assert_maps_eq(sim.trail_map(), &rmap, "parallel vs reference trail map");
    assert_eq!(sim.frame(), 1, "frame counter advances after a step");
}

/// 2b) The equivalence must hold across MANY frames, not just the first. Each
///     frame the sim uses `self.frame` for the tie-break seed; we mirror that
///     by passing the frame index to `step_frame`.
#[test]
fn cpu_matches_reference_over_many_frames() {
    let species = two_distinct_species();

    let mut sim = CpuSimulation::with_dimensions(
        species.clone(),
        16,
        12,
        150,
        800,
        600,
        0xABCD_1234,
    );

    // Reference buffers seeded from the sim's initial snapshot.
    let mut ragents = sim.agents().to_vec();
    let mut rmap = sim.trail_map().clone();
    let mut rscratch = rmap.clone();

    for frame in 0..10u32 {
        assert_eq!(sim.frame(), frame, "frame counter tracks the step count");
        sim.step(DT);
        pipeline::step_frame(&mut ragents, &mut rmap, &mut rscratch, &species, DT, frame);

        assert_eq!(
            sim.agents(),
            ragents.as_slice(),
            "agents diverged from reference at frame {frame}"
        );
        assert_maps_eq(
            sim.trail_map(),
            &rmap,
            &format!("trail map at frame {frame}"),
        );
    }
}

/// 3) Multi-step determinism across independent runs: two sims with the SAME
///    seed and params, stepped the same number of times, must end in identical
///    state. This reinforces that the parallel passes are deterministic
///    regardless of thread scheduling (no order-dependent reductions leak out).
#[test]
fn two_runs_same_seed_are_identical() {
    let species = two_distinct_species();

    let mut a =
        CpuSimulation::with_dimensions(species.clone(), 16, 16, 200, 640, 360, 99);
    let mut b =
        CpuSimulation::with_dimensions(species, 16, 16, 200, 640, 360, 99);

    for _ in 0..10 {
        a.step(DT);
        b.step(DT);
    }

    assert_eq!(a.agents(), b.agents(), "identically-seeded agents diverged");
    assert_maps_eq(a.trail_map(), b.trail_map(), "identically-seeded maps diverged");
}

/// 4) Deposit behavior spot-check with a SINGLE agent on a known cell: after
///    one step the map is no longer all-zero, every intensity stays in [0,1],
///    and the deposited cell still carries the agent's species (diffuse
///    forwards the species channel unchanged).
#[test]
fn single_agent_deposits_and_bounds_hold() {
    // One species, generous deposit so the cell is clearly non-zero even after
    // decay/diffuse. decay/diffuse rates kept modest so the deposit survives.
    let species = vec![species_with_rates(0.9, 0.2, 3.0)];

    // 8x6 grid, a single agent. Build the scenario directly against the
    // reference so we know exactly which cell is deposited into, then confirm
    // the observable invariants.
    let mut map = TrailMap::new(8, 6);
    let mut scratch = map.clone();
    // Place the agent squarely inside cell (3, 2). move_and_reflect may nudge
    // it, so we locate the deposited cell from the post-step agent position.
    let mut agents = vec![Agent { x: 3.5, y: 2.5, heading: 0.0, species: 0 }];

    pipeline::step_frame(&mut agents, &mut map, &mut scratch, &species, DT, 0);

    // The map changed from all-zero.
    let any_nonzero = map.intensity.iter().any(|&v| v > 0.0);
    assert!(any_nonzero, "a depositing agent must leave a non-zero trail");

    // All intensities remain within [0, 1].
    for (i, &v) in map.intensity.iter().enumerate() {
        assert!(
            (0.0..=1.0).contains(&v),
            "intensity[{i}] = {v} escaped [0, 1]"
        );
    }

    // The deposited cell (the one the agent occupies after the step) carries
    // the agent's species id (0) in the species channel. diffuse forwards the
    // species channel unchanged, so it still holds the depositor after a full
    // step.
    let a = &agents[0];
    let cx = (a.x as u32).min(map.width - 1);
    let cy = (a.y as u32).min(map.height - 1);
    let idx = map.idx(cx, cy);
    assert_eq!(
        map.species[idx], 0,
        "deposited cell must record the depositing agent's species"
    );
    // And that cell should actually carry trail after the deposit.
    assert!(
        map.intensity[idx] > 0.0,
        "deposited cell intensity should be positive"
    );

    // Touch Vec2 so the import is exercised and the geometry helper stays in
    // sync with the rest of the suite.
    let _ = Vec2::new(a.x, a.y);
}
