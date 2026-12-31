//! CPU backend: the rayon-parallel implementation of [`SimulationEngine`]
//! (R3). Runs the same `sim_math`/`pipeline` rules as the GPU path but at a
//! reduced resolution and agent count (R3.2–R3.4).
//!
//! # Parallelism vs. the reference pipeline
//!
//! The canonical per-frame passes live in [`crate::sim::pipeline`] as
//! single-threaded reference loops; task 8.2 compares this backend's output
//! against them bit-for-bit. To stay correct *and* equal to that reference we
//! parallelize only the passes that are embarrassingly parallel and whose
//! parallel form yields identical values:
//!
//! - **sense → steer → move** (`step`): parallelized with
//!   `agents.par_iter_mut().enumerate()`. Each agent is updated independently
//!   while the trail map is read immutably (it is not mutated in this pass),
//!   so there are no write races. The per-agent body replicates
//!   [`pipeline::step_agents`] exactly, including using the agent index `i`
//!   as the tie-break seed, so the result matches the reference regardless of
//!   thread scheduling.
//! - **deposit**: delegated to the single-threaded [`pipeline::deposit`].
//!   Deposition has write races on shared cells (additive clamped intensity
//!   plus last-writer-wins species), and the reference's semantics depend on
//!   iteration order, so running it single-threaded is the simplest way to
//!   guarantee equality. Deposit is cheap relative to the agent update.
//! - **decay**: delegated to the single-threaded [`pipeline::decay`]. It is
//!   per-cell independent and could be parallelized, but delegating guarantees
//!   identical values with no benefit lost on the critical path.
//! - **diffuse**: parallelized with `par_chunks_mut` over whole rows of the
//!   destination buffer. Diffusion reads `src` and writes `dst`
//!   (double-buffered), so it is race-free, and each row computes exactly the
//!   same 8-neighbour mean as [`pipeline::diffuse_cell`], so the output equals
//!   the reference. The species channel is forwarded unchanged, then the live
//!   map and scratch buffer are swapped.

use rayon::prelude::*;

use crate::settings::{Settings, Species};
use crate::sim::sim_math;
use crate::sim::{pipeline, Agent, RenderTarget, SimulationEngine, SurfaceError, TrailMap, Vec2};

/// Multi-core CPU simulation over the shared trail map (R3.1, R3.2).
///
/// The simulation grid is deliberately the *reduced* CPU resolution from
/// settings (R3.2, R3.3), not the display size — the CPU backend trades
/// fidelity for throughput. The display `width`/`height` are retained for the
/// renderer/display layer to scale the reduced grid up to the surface.
pub struct CpuSimulation {
    /// All agents across every species, flat. The species index on each agent
    /// selects its parameters from [`Self::species`].
    agents: Vec<Agent>,
    /// The live trail map at reduced resolution (R3.2, R3.3).
    map: TrailMap,
    /// Ping-pong destination buffer for the diffuse pass, sized like `map`.
    scratch: TrailMap,
    /// Per-species parameters, cloned from settings (R6.3, R6.5).
    species: Vec<Species>,
    /// Monotonic frame counter feeding the deterministic tie-break (R5.4).
    frame: u32,
    /// Display width in pixels (surface size), kept for the renderer to scale.
    #[allow(dead_code)]
    display_width: u32,
    /// Display height in pixels (surface size), kept for the renderer to scale.
    #[allow(dead_code)]
    display_height: u32,
}

/// A tiny deterministic PRNG (splitmix64) so the CPU backend seeds agents
/// reproducibly from a per-monitor seed (R8.1) without pulling in the `rand`
/// crate. `next_u64` is the canonical splitmix64 step.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)` built from the top 24 bits of a draw.
    #[inline]
    fn next_unit(&mut self) -> f32 {
        // 24 bits of mantissa precision keeps the value exactly in [0, 1).
        let bits = self.next_u64() >> 40; // keep top 24 bits
        (bits as f32) / ((1u32 << 24) as f32)
    }
}

/// Spread `total` agents across `species` proportionally to each species'
/// `agent_count`, preserving relative populations (R6.5). When every species
/// requests zero agents the total is split as evenly as possible. Any rounding
/// remainder is assigned to the first species so the returned counts always sum
/// to exactly `total`.
fn distribute_agents(species: &[Species], total: u32) -> Vec<u32> {
    let n = species.len();
    if n == 0 {
        return Vec::new();
    }

    let configured_total: u64 = species.iter().map(|s| s.agent_count as u64).sum();

    let mut counts: Vec<u32> = if configured_total == 0 {
        // Even split when no species expresses a preference.
        let base = total / n as u32;
        vec![base; n]
    } else {
        // Proportional split using floor division; remainder handled below.
        species
            .iter()
            .map(|s| {
                let share = (s.agent_count as u64) * (total as u64) / configured_total;
                share as u32
            })
            .collect()
    };

    // Assign any remainder (from flooring) to the first species so the sum is
    // exactly `total`.
    let assigned: u64 = counts.iter().map(|&c| c as u64).sum();
    let remainder = (total as u64).saturating_sub(assigned);
    if remainder > 0 {
        counts[0] = counts[0].saturating_add(remainder as u32);
    }

    counts
}

impl CpuSimulation {
    /// Construct a CPU simulation with explicit grid dimensions and total agent
    /// count, bypassing the settings-derived reduced-resolution logic. This is
    /// the deterministic core used by [`SimulationEngine::new`] and is handy for
    /// tests (task 8.2) that need a small, exactly-sized grid.
    ///
    /// `grid_width`/`grid_height` are the trail-map (simulation) dimensions;
    /// `display_width`/`display_height` are the surface size retained for the
    /// renderer. Agents are seeded with uniformly random positions inside the
    /// grid, uniformly random headings in `[0, 2π)`, and species indices drawn
    /// from `distribute_agents`.
    pub fn with_dimensions(
        species: Vec<Species>,
        grid_width: u32,
        grid_height: u32,
        total_agents: u32,
        display_width: u32,
        display_height: u32,
        seed: u64,
    ) -> Self {
        let per_species = distribute_agents(&species, total_agents);

        let mut rng = SplitMix64::new(seed);
        let total: u64 = per_species.iter().map(|&c| c as u64).sum();
        let mut agents: Vec<Agent> = Vec::with_capacity(total as usize);

        let w = grid_width as f32;
        let h = grid_height as f32;
        const TAU: f32 = std::f32::consts::TAU;

        for (species_idx, &count) in per_species.iter().enumerate() {
            for _ in 0..count {
                let x = rng.next_unit() * w;
                let y = rng.next_unit() * h;
                let heading = rng.next_unit() * TAU;
                agents.push(Agent {
                    x,
                    y,
                    heading,
                    species: species_idx as u32,
                });
            }
        }

        let map = TrailMap::new(grid_width, grid_height);
        let scratch = TrailMap::new(grid_width, grid_height);

        CpuSimulation {
            agents,
            map,
            scratch,
            species,
            frame: 0,
            display_width,
            display_height,
        }
    }

    /// Borrow the live trail map (read-only) so the renderer and tests can
    /// inspect the simulation field.
    pub fn trail_map(&self) -> &TrailMap {
        &self.map
    }

    /// Borrow the agent slice (read-only) for inspection in tests.
    pub fn agents(&self) -> &[Agent] {
        &self.agents
    }

    /// The current frame counter (number of completed [`SimulationEngine::step`]
    /// calls).
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// Parallel sense → steer → move pass (R5.1–R5.5, R5.9).
    ///
    /// Mirrors [`pipeline::step_agents`] exactly but spreads agents across cores
    /// with `par_iter_mut().enumerate()`. The map is read immutably, so the
    /// mutation of distinct agents is race-free, and using the index `i` as the
    /// tie-break seed keeps the result identical to the single-threaded
    /// reference.
    fn step_agents_parallel(&mut self, dt: f32) {
        let view = self.map.view();
        let species = &self.species;
        let w = self.map.width as f32;
        let h = self.map.height as f32;
        let frame = self.frame;

        self.agents
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, agent)| {
                let sp = &species[species_at(species, agent.species)];

                let left_dir = agent.heading - sp.sensor_angle;
                let fwd_dir = agent.heading;
                let right_dir = agent.heading + sp.sensor_angle;

                let left_pos = Vec2::new(
                    agent.x + left_dir.cos() * sp.sensor_distance,
                    agent.y + left_dir.sin() * sp.sensor_distance,
                );
                let fwd_pos = Vec2::new(
                    agent.x + fwd_dir.cos() * sp.sensor_distance,
                    agent.y + fwd_dir.sin() * sp.sensor_distance,
                );
                let right_pos = Vec2::new(
                    agent.x + right_dir.cos() * sp.sensor_distance,
                    agent.y + right_dir.sin() * sp.sensor_distance,
                );

                let left = sim_math::sense_sample(&view, left_pos, sp.sensor_size);
                let forward = sim_math::sense_sample(&view, fwd_pos, sp.sensor_size);
                let right = sim_math::sense_sample(&view, right_pos, sp.sensor_size);

                let steered = sim_math::steer(
                    agent.heading,
                    left,
                    forward,
                    right,
                    sp.turn_speed,
                    dt,
                    i as u32,
                    frame,
                );

                let (pos, heading) = sim_math::move_and_reflect(
                    Vec2::new(agent.x, agent.y),
                    steered,
                    sp.move_speed,
                    dt,
                    w,
                    h,
                );

                agent.x = pos.x;
                agent.y = pos.y;
                agent.heading = heading;
            });
    }

    /// Parallel diffuse pass (R5.8), writing `self.scratch` from `self.map`.
    ///
    /// Row-parallel over the destination intensity buffer: each row reads the
    /// 8-neighbour window from `self.map` (clamp-to-edge) and computes the exact
    /// same value as [`pipeline::diffuse`]. `src`/`dst` are distinct buffers so
    /// there are no write races. The species channel is forwarded unchanged.
    /// Returns `true` if diffusion ran (geometry valid), `false` if it was a
    /// no-op so the caller can skip the buffer swap.
    fn diffuse_parallel(&mut self, dt: f32) -> bool {
        let src = &self.map;
        let dst = &mut self.scratch;
        let species = &self.species;

        // Mirror the reference's geometry guards exactly.
        if src.width != dst.width
            || src.height != dst.height
            || src.intensity.len() != dst.intensity.len()
            || dst.species.len() != src.species.len()
            || species.is_empty()
            || src.width == 0
            || src.height == 0
        {
            return false;
        }

        // Species channel is carried forward untouched by diffusion.
        dst.species.copy_from_slice(&src.species);

        let w = src.width as i32;
        let h = src.height as i32;
        let max_x = w - 1;
        let max_y = h - 1;
        let width = src.width as usize;

        dst.intensity
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, out_row)| {
                let y = row as i32;
                for x in 0..w {
                    let mut sum = 0.0f32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = (x + dx).clamp(0, max_x) as u32;
                            let ny = (y + dy).clamp(0, max_y) as u32;
                            sum += src.intensity[src.idx(nx, ny)];
                        }
                    }
                    let neighbor_mean = sum / 8.0;

                    let idx = src.idx(x as u32, y as u32);
                    let owner = species_at(species, src.species[idx]);
                    let rate = species[owner].trail_diffuse_rate;
                    out_row[x as usize] =
                        sim_math::diffuse_cell(src.intensity[idx], neighbor_mean, rate, dt);
                }
            });

        true
    }
}

/// Clamp a species id to a valid index into `species`, returning `0` when the
/// slice is empty — a local copy of the pipeline helper (which is private) so
/// the parallel bodies match the reference's lookup exactly.
#[inline]
fn species_at(species: &[Species], id: u32) -> usize {
    if species.is_empty() {
        0
    } else {
        (id as usize).min(species.len() - 1)
    }
}

impl SimulationEngine for CpuSimulation {
    fn new(cfg: &Settings, width: u32, height: u32, seed: u64) -> Self {
        // The CPU grid is the reduced resolution from settings (R3.2, R3.3),
        // NOT the display size — the CPU backend runs smaller on purpose. The
        // passed display `width`/`height` are retained for the renderer.
        let [grid_w, grid_h] = cfg.global.cpu_reduced_resolution;
        let total_agents = cfg.global.cpu_reduced_agent_count;

        CpuSimulation::with_dimensions(
            cfg.species.clone(),
            grid_w,
            grid_h,
            total_agents,
            width,
            height,
            seed,
        )
    }

    fn step(&mut self, dt: f32) {
        // Clamp dt into the valid simulation range up front (R5, dt ≤ 0.1 s).
        let dt = pipeline::clamp_dt(dt);

        // 1) sense → steer → move: parallel over agents (race-free).
        self.step_agents_parallel(dt);

        // 2) deposit: single-threaded reference (write races otherwise, and the
        //    reference's last-writer/additive-clamped semantics are order
        //    dependent).
        pipeline::deposit(&self.agents, &mut self.map, &self.species);

        // 3) decay: single-threaded reference (per-cell, delegated for exact
        //    equality).
        pipeline::decay(&mut self.map, &self.species, dt);

        // 4) diffuse: parallel over rows into `scratch` (double-buffered,
        //    race-free), then swap so `map` holds the result.
        if self.diffuse_parallel(dt) {
            std::mem::swap(&mut self.map, &mut self.scratch);
        }

        self.frame = self.frame.wrapping_add(1);
    }

    fn render(&mut self, _target: &RenderTarget) -> Result<(), SurfaceError> {
        // Surface/pixel rendering is the renderer/display layer's job
        // (tasks 9 and 13); that layer reads `self.map` (see `trail_map`) to
        // color each cell by its owning species. Nothing to present here yet.
        Ok(())
    }

    fn shutdown(self) {
        // CPU worker threads are rayon's global thread pool, which is torn down
        // with the process; there is nothing to explicitly join here (R1.12 is
        // satisfied by the display/lifecycle teardown). All owned state
        // (agents, trail buffers) drops at the end of this scope.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Species;

    fn species_set(n: usize) -> Vec<Species> {
        (0..n).map(|_| Species::default_species()).collect()
    }

    #[test]
    fn distribute_sums_to_total_when_all_zero() {
        let mut sp = species_set(3);
        for s in &mut sp {
            s.agent_count = 0;
        }
        let counts = distribute_agents(&sp, 100);
        assert_eq!(counts.iter().sum::<u32>(), 100);
        // Even-ish split: 34/33/33 (remainder to first).
        assert_eq!(counts, vec![34, 33, 33]);
    }

    #[test]
    fn distribute_is_proportional_and_exact() {
        let mut sp = species_set(2);
        sp[0].agent_count = 30;
        sp[1].agent_count = 10;
        let counts = distribute_agents(&sp, 40);
        assert_eq!(counts.iter().sum::<u32>(), 40);
        assert_eq!(counts, vec![30, 10]);
    }

    #[test]
    fn seeded_agents_are_in_bounds_and_counted() {
        let sp = species_set(2);
        let sim = CpuSimulation::with_dimensions(sp, 32, 16, 500, 1920, 1080, 0xDEAD_BEEF);
        assert_eq!(sim.agents().len(), 500);
        for a in sim.agents() {
            assert!(a.x >= 0.0 && a.x <= 32.0);
            assert!(a.y >= 0.0 && a.y <= 16.0);
            assert!(a.heading >= 0.0 && a.heading < std::f32::consts::TAU);
            assert!((a.species as usize) < 2);
        }
        assert_eq!(sim.trail_map().width, 32);
        assert_eq!(sim.trail_map().height, 16);
    }

    #[test]
    fn same_seed_is_deterministic() {
        let a = CpuSimulation::with_dimensions(species_set(1), 16, 16, 200, 640, 360, 42);
        let b = CpuSimulation::with_dimensions(species_set(1), 16, 16, 200, 640, 360, 42);
        assert_eq!(a.agents(), b.agents());
    }

    #[test]
    fn step_is_panic_free_and_advances_frame() {
        let mut sim =
            CpuSimulation::with_dimensions(species_set(1), 16, 16, 100, 640, 360, 7);
        assert_eq!(sim.frame(), 0);
        sim.step(0.016);
        assert_eq!(sim.frame(), 1);
        // Positions stay in bounds after a step.
        for a in sim.agents() {
            assert!(a.x >= 0.0 && a.x <= 16.0);
            assert!(a.y >= 0.0 && a.y <= 16.0);
        }
    }
}
