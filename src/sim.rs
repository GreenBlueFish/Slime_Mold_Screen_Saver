//! Simulation core: the backend-agnostic [`SimulationEngine`] contract, the
//! [`Agent`] / trail-map data models, and the pure [`sim_math`] functions
//! shared by both backends (R5, R3.6).
//!
//! Only types and signatures are defined here; the per-frame math bodies land
//! in task 6, the trait/pipeline contract in task 7, and the backends in tasks
//! 8 (CPU) and 11 (GPU).

use crate::settings::Settings;

/// A minimal 2D vector used by the pure math. Kept local so `sim_math` has no
/// external math-crate dependency.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const fn new(x: f32, y: f32) -> Self {
        Vec2 { x, y }
    }
}

/// One simulated particle. Laid out as `{f32 x, f32 y, f32 heading, u32
/// species}` (16 bytes, naturally aligned) so the CPU `Vec<Agent>` and the GPU
/// `array<Agent>` storage buffer share one memory layout (design: Data Models).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agent {
    /// Position in trail-map pixel space.
    pub x: f32,
    pub y: f32,
    /// Direction in radians.
    pub heading: f32,
    /// Index into the species array.
    pub species: u32,
}

/// The double-buffered trail map at render resolution. Each cell stores a trail
/// `intensity` in [0,1] and the `species` id of its most-recent depositor
/// (design: Data Models). On CPU this is parallel `Vec`s indexed row-major.
#[derive(Debug, Clone, Default)]
pub struct TrailMap {
    pub width: u32,
    pub height: u32,
    /// Trail strength per cell, row-major, length `width * height`.
    pub intensity: Vec<f32>,
    /// Most-recent-depositor species id per cell, parallel to `intensity`.
    pub species: Vec<u32>,
}

impl TrailMap {
    /// Allocate a `width × height` trail map with both channels zeroed.
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize) * (height as usize);
        TrailMap {
            width,
            height,
            intensity: vec![0.0; len],
            species: vec![0; len],
        }
    }

    /// Row-major index of cell `(x, y)`: `y * width + x`. Caller ensures the
    /// coordinates are in bounds.
    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    /// Borrow the intensity channel as a [`TrailView`] for the pure sensing math.
    pub fn view(&self) -> TrailView<'_> {
        TrailView {
            width: self.width,
            height: self.height,
            intensity: &self.intensity,
        }
    }
}

/// A read-only view into a trail map's intensity channel, passed to the pure
/// sensing math so it needs no ownership of the map.
#[derive(Debug, Clone, Copy)]
pub struct TrailView<'a> {
    pub width: u32,
    pub height: u32,
    pub intensity: &'a [f32],
}

impl<'a> TrailView<'a> {
    /// Borrow a trail map's intensity channel as a read-only view.
    pub fn from_map(map: &'a TrailMap) -> TrailView<'a> {
        map.view()
    }

    /// Row-major index of cell `(x, y)`: `y * width + x`.
    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }
}

/// Where a backend presents its colored frame. Concrete surface wiring is added
/// alongside the renderer/display layers (tasks 9 and 13); kept opaque here so
/// the trait stays backend-agnostic.
#[derive(Debug)]
pub struct RenderTarget;

/// Errors a `render` call can surface, chiefly a lost/outdated surface so the
/// display manager can drive recovery (R11.2–R11.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceError {
    /// The surface was lost and must be recreated.
    Lost,
    /// The surface is outdated (e.g. resized) and must be reconfigured.
    Outdated,
    /// Out of memory while acquiring the frame.
    OutOfMemory,
    /// Acquiring the next frame timed out.
    Timeout,
}

/// The single contract both backends implement so the renderer, display
/// manager, and lifecycle controller never branch on backend type (R5, R3.6).
///
/// This is the **stable, backend-agnostic contract**. The signatures below are
/// frozen: the CPU backend (task 8) and the GPU backend (task 11) both
/// implement this trait, and the renderer/display/lifecycle layers call through
/// it without ever naming a concrete backend. The per-frame math these engines
/// run lives in [`sim_math`] (pure functions) and the canonical ordering is
/// encoded once in [`pipeline`]; see that module for the sense → steer → move →
/// deposit → decay → diffuse pipeline every backend mirrors.
pub trait SimulationEngine {
    /// Seed agents and the trail map for one display, with a per-monitor RNG
    /// seed for distinct starts (R8.1).
    fn new(cfg: &Settings, width: u32, height: u32, seed: u64) -> Self
    where
        Self: Sized;

    /// Advance one frame: sense → steer → move → deposit → decay → diffuse
    /// (R5.1–R5.9). `dt` is clamped to ≤ 0.1 s by the caller.
    fn step(&mut self, dt: f32);

    /// Produce the colored frame from the trail map (R5.10, R6.6) and present
    /// it to the bound surface.
    fn render(&mut self, target: &RenderTarget) -> Result<(), SurfaceError>;

    /// Release GPU buffers / join CPU threads / drop surfaces (R1.11–R1.13).
    fn shutdown(self)
    where
        Self: Sized;
}

/// Pure, backend-shared per-frame math (R5). The CPU path calls these directly
/// and the GPU WGSL is a transcription of them, so both backends run identical
/// rules. Bodies implemented in task 6; the GPU equivalence is checked in the
/// Property 11 test (task 11.3).
pub mod sim_math {
    use super::{TrailView, Vec2};

    /// Mean intensity over the `size × size` square centered on `pos`, clamped
    /// to map bounds (R5.1). Implemented in task 6.2.
    pub fn sense_sample(map: &TrailView, pos: Vec2, size: u32) -> f32 {
        // Empty map contributes nothing.
        if map.width == 0 || map.height == 0 {
            return 0.0;
        }

        // Guard against a zero window (sensorSize is [1,16], but stay safe).
        let s = if size == 0 { 1 } else { size };

        // Center cell is the cell containing `pos`.
        let cx = pos.x.floor() as i32;
        let cy = pos.y.floor() as i32;
        let half = (s / 2) as i32;

        let max_x = (map.width - 1) as i32;
        let max_y = (map.height - 1) as i32;

        let mut sum = 0.0f32;
        for oy in 0..s {
            // Window coordinate before clamping, then clamp-to-edge.
            let y = (cy - half + oy as i32).clamp(0, max_y) as u32;
            for ox in 0..s {
                let x = (cx - half + ox as i32).clamp(0, max_x) as u32;
                sum += map.intensity[map.idx(x, y)];
            }
        }

        sum / (s * s) as f32
    }

    /// Choose the steered heading from the three sensor samples, with the
    /// forward-tie and left/right-tie rules and `turn * dt` scaling
    /// (R5.2–R5.4). Implemented in tasks 6.3.
    #[allow(clippy::too_many_arguments)]
    pub fn steer(
        heading: f32,
        left: f32,
        forward: f32,
        right: f32,
        turn: f32,
        dt: f32,
        agent_idx: u32,
        frame: u32,
    ) -> f32 {
        // Tolerance for treating samples as equal (ties).
        const TOL: f32 = 1e-4;

        // Rotation magnitude in radians for this frame. Sign convention:
        // left sensor => heading - delta, right sensor => heading + delta.
        let delta = turn * dt;

        // Strongest sensor response of the three.
        let max = left.max(forward).max(right);

        // R5.3 FORWARD-TIE: if forward is tied for the max within TOL (which
        // also covers forward being the sole max or all three equal), keep the
        // heading unchanged.
        if forward >= max - TOL {
            return heading;
        }

        // R5.4 LEFT/RIGHT-ONLY TIE: forward is not tied-for-max here, so left
        // and right are the contenders. If they are tied with each other within
        // TOL, break the tie deterministically per agent/frame.
        if (left - right).abs() <= TOL {
            return if tie_break_left(agent_idx, frame) {
                heading - delta
            } else {
                heading + delta
            };
        }

        // R5.2 Otherwise rotate toward the single strongest side sensor.
        if left > right {
            heading - delta
        } else {
            heading + delta
        }
    }

    /// Advance `pos` by `speed * dt` along `heading`; on leaving bounds clamp to
    /// the nearest boundary point and reflect the heading about the crossed
    /// axis (R5.5, R5.9). Implemented in task 6.4.
    #[allow(clippy::too_many_arguments)]
    pub fn move_and_reflect(
        pos: Vec2,
        heading: f32,
        speed: f32,
        dt: f32,
        w: f32,
        h: f32,
    ) -> (Vec2, f32) {
        // Valid region is [0, w] x [0, h]; guard against non-positive extents.
        let hi_x = if w > 0.0 { w } else { 0.0 };
        let hi_y = if h > 0.0 { h } else { 0.0 };

        // Velocity components for this step.
        let step = speed * dt;
        let mut vx = heading.cos() * step;
        let mut vy = heading.sin() * step;

        // No movement: keep heading, just clamp the current position in-bounds.
        if step == 0.0 {
            let cx = pos.x.clamp(0.0, hi_x);
            let cy = pos.y.clamp(0.0, hi_y);
            return (Vec2::new(cx, cy), heading);
        }

        // Tentative moved position.
        let mut nx = pos.x + vx;
        let mut ny = pos.y + vy;

        // X axis: clamp to the crossed vertical wall and reflect x velocity.
        if nx < 0.0 {
            nx = 0.0;
            vx = -vx;
        } else if nx > hi_x {
            nx = hi_x;
            vx = -vx;
        }

        // Y axis: clamp to the crossed horizontal wall and reflect y velocity.
        if ny < 0.0 {
            ny = 0.0;
            vy = -vy;
        } else if ny > hi_y {
            ny = hi_y;
            vy = -vy;
        }

        // Recompute heading from the (possibly reflected) velocity. Guard the
        // degenerate (0,0) case so atan2 never produces an unexpected result.
        let new_heading = if vx == 0.0 && vy == 0.0 {
            heading
        } else {
            vy.atan2(vx)
        };

        // Final clamp guarantees the returned position is always in-bounds,
        // even against floating-point rounding at the boundary.
        let fx = nx.clamp(0.0, hi_x);
        let fy = ny.clamp(0.0, hi_y);

        (Vec2::new(fx, fy), new_heading)
    }

    /// Decay one cell by `clamp(1 - rate*dt, 0, 1)`, clamped to [0,1] (R5.7).
    /// Implemented in task 6.5.
    pub fn decay_cell(v: f32, rate: f32, dt: f32) -> f32 {
        // Clamp the factor to [0,1] first so decay is monotonic non-increasing
        // for non-negative rate/dt, then clamp the result to guard FP error.
        let factor = (1.0 - rate * dt).clamp(0.0, 1.0);
        (v * factor).clamp(0.0, 1.0)
    }

    /// Move one cell toward its 8-neighbor mean by `rate * dt`, clamped to
    /// [0,1] (R5.8). Implemented in task 6.5.
    pub fn diffuse_cell(center: f32, neighbor_mean: f32, rate: f32, dt: f32) -> f32 {
        // Linear interpolation of center toward neighbor_mean by fraction f,
        // with f clamped to [0,1] and the result clamped to guard FP error.
        let f = (rate * dt).clamp(0.0, 1.0);
        let out = center + (neighbor_mean - center) * f;
        out.clamp(0.0, 1.0)
    }

    /// Deterministic per-agent left/right tie-break: a pure function of
    /// `(agent_idx, frame)` so GPU and CPU agree (R5.4). Implemented in task 6.2.
    pub fn tie_break_left(agent_idx: u32, frame: u32) -> bool {
        // Deterministic pure hash of (agent_idx, frame) so CPU and GPU agree.
        // splitmix64 finalizer applied to the packed inputs.
        let mut h = (agent_idx as u64) | ((frame as u64) << 32);
        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        (h & 1) == 0
    }
}

/// The backend-shared per-frame pipeline (R5.1–R5.9).
///
/// This module is the **single source of truth** for the canonical per-frame
/// ordering — sense → steer → move → deposit → decay → diffuse — expressed as
/// free functions that operate on the CPU-side data models ([`Agent`],
/// [`TrailMap`]) and delegate all arithmetic to the pure [`sim_math`]
/// functions. The CPU backend (task 8) calls these directly; the GPU WGSL
/// compute kernels (task 11) mirror the exact same steps so both backends run
/// identical rules (R3.6). Task 8.2 checks the CPU backend's parallel passes
/// against these single-threaded reference loops.
///
/// Every function here is a straightforward, deterministic loop and guards all
/// indexing: coordinates are clamped to valid cells, empty maps are handled,
/// and out-of-range species ids fall back to a valid index — no path panics.
/// Parallelism is deliberately *not* a concern of this module; these are the
/// reference passes, and the CPU backend is responsible for any threading.
pub mod pipeline {
    use super::sim_math;
    use super::{Agent, TrailMap, Vec2};
    use crate::settings::Species;

    /// Maximum simulation time step, in seconds. `dt` is clamped to this before
    /// stepping so one slow frame cannot make agents jump across the map
    /// (R5, "dt clamped to ≤ 0.1 s").
    pub const MAX_DT: f32 = 0.1;

    /// Clamp a raw frame delta into the valid simulation range `[0, MAX_DT]`.
    ///
    /// Negative deltas and `NaN` both map to `0.0` (no advance); anything above
    /// [`MAX_DT`] is capped. The caller clamps `dt` with this helper *before*
    /// calling any of the stepping passes below, matching the `SimulationEngine`
    /// contract where `step` receives an already-clamped `dt` (R5).
    pub fn clamp_dt(dt: f32) -> f32 {
        // NaN fails every comparison, so test for finiteness first and map any
        // non-finite / negative value to zero, then cap at MAX_DT.
        if !dt.is_finite() || dt <= 0.0 {
            0.0
        } else if dt > MAX_DT {
            MAX_DT
        } else {
            dt
        }
    }

    /// Clamp a species id to a valid index into `species`, returning `0` when
    /// the slice is empty. Keeps every species lookup panic-free.
    #[inline]
    fn species_at(species: &[Species], id: u32) -> usize {
        if species.is_empty() {
            0
        } else {
            (id as usize).min(species.len() - 1)
        }
    }

    /// Sense → steer → move for every agent (R5.1–R5.5, R5.9).
    ///
    /// For each agent (addressed by index so the tie-break seed is stable):
    /// look up its species, sample the three sensors (left / forward / right)
    /// at `sensor_distance` ahead along `heading ± sensor_angle`, steer the
    /// heading from those samples, then advance the position with boundary
    /// reflection. The new `x`, `y`, and `heading` are written back in place.
    ///
    /// `map` is read-only here — deposition into the trail map happens in the
    /// separate [`deposit`] pass so sensing sees a consistent pre-move field.
    pub fn step_agents(
        agents: &mut [Agent],
        map: &TrailMap,
        species: &[Species],
        dt: f32,
        frame: u32,
    ) {
        let view = map.view();

        for (i, agent) in agents.iter_mut().enumerate() {
            let sp = &species[species_at(species, agent.species)];

            // Sensor sample centers: left, forward, and right of the heading.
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

            // Steer toward the strongest sensor (with the documented tie rules).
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

            // Advance and reflect off the map boundary.
            let (pos, heading) = sim_math::move_and_reflect(
                Vec2::new(agent.x, agent.y),
                steered,
                sp.move_speed,
                dt,
                map.width as f32,
                map.height as f32,
            );

            agent.x = pos.x;
            agent.y = pos.y;
            agent.heading = heading;
        }
    }

    /// Deposit pass (R5.6): each agent adds its species'
    /// `trail_deposit_weight` to the intensity of the cell it occupies
    /// (clamped to `[0,1]`) and stamps that cell's species channel with its own
    /// id, so the trail map records the most-recent depositor.
    ///
    /// Agent positions are clamped to valid cell indices before indexing, so
    /// an agent exactly on the far boundary still maps into the last cell.
    pub fn deposit(agents: &[Agent], map: &mut TrailMap, species: &[Species]) {
        if map.width == 0 || map.height == 0 {
            return;
        }
        let max_x = map.width - 1;
        let max_y = map.height - 1;

        for agent in agents {
            // Clamp the (possibly boundary) position into a valid cell.
            let cx = clamp_coord(agent.x, max_x);
            let cy = clamp_coord(agent.y, max_y);
            let idx = map.idx(cx, cy);

            let sp = &species[species_at(species, agent.species)];
            let v = map.intensity[idx] + sp.trail_deposit_weight;
            map.intensity[idx] = v.clamp(0.0, 1.0);
            // Most-recent-depositor wins the species channel for this cell.
            map.species[idx] = agent.species;
        }
    }

    /// Decay pass (R5.7): apply [`sim_math::decay_cell`] to every cell using the
    /// decay rate of the species that owns that cell.
    ///
    /// The owning species id comes from `map.species[i]`; it is clamped to a
    /// valid index (falling back to `species[0]`) so a stale or out-of-range id
    /// never panics.
    pub fn decay(map: &mut TrailMap, species: &[Species], dt: f32) {
        if species.is_empty() {
            return;
        }
        for i in 0..map.intensity.len() {
            let owner = species_at(species, map.species[i]);
            let rate = species[owner].trail_decay_rate;
            map.intensity[i] = sim_math::decay_cell(map.intensity[i], rate, dt);
        }
    }

    /// Diffuse pass (R5.8): for every cell, compute the mean intensity of its 8
    /// neighbors in `src` (clamp-to-edge at the borders), move the center cell
    /// toward that mean via [`sim_math::diffuse_cell`] using the owning
    /// species' diffuse rate, and write the result into `dst.intensity`. The
    /// species channel is forwarded unchanged (`src.species` copied to
    /// `dst.species`).
    ///
    /// This is a ping-pong / double-buffered pass: the caller supplies a `dst`
    /// buffer sized exactly like `src` (same `width`, `height`, and buffer
    /// length). If the dimensions disagree this is a no-op, keeping the pass
    /// panic-free.
    pub fn diffuse(src: &TrailMap, dst: &mut TrailMap, species: &[Species], dt: f32) {
        // Require matching geometry; otherwise do nothing rather than panic.
        if src.width != dst.width
            || src.height != dst.height
            || src.intensity.len() != dst.intensity.len()
            || dst.species.len() != src.species.len()
            || species.is_empty()
        {
            return;
        }
        if src.width == 0 || src.height == 0 {
            return;
        }

        // Species channel is carried forward untouched by diffusion.
        dst.species.copy_from_slice(&src.species);

        let w = src.width as i32;
        let h = src.height as i32;
        let max_x = w - 1;
        let max_y = h - 1;

        for y in 0..h {
            for x in 0..w {
                // Mean of the 8 neighbors, clamp-to-edge at the borders.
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
                dst.intensity[idx] =
                    sim_math::diffuse_cell(src.intensity[idx], neighbor_mean, rate, dt);
            }
        }
    }

    /// Run one whole frame over owned buffers in the canonical order
    /// (R5.1–R5.9): sense → steer → move on `agents` against `map`, then
    /// `deposit` into `map`, then `decay` `map`, then `diffuse` `map` into
    /// `scratch` and swap so `map` holds the result.
    ///
    /// `dt` is clamped with [`clamp_dt`] up front. This convenience orchestrator
    /// is handy for reference/tests; a backend is free to drive the individual
    /// passes itself (e.g. to parallelize them). `scratch` must be sized like
    /// `map` (it is used as the diffusion destination and then swapped in).
    pub fn step_frame(
        agents: &mut [Agent],
        map: &mut TrailMap,
        scratch: &mut TrailMap,
        species: &[Species],
        dt: f32,
        frame: u32,
    ) {
        let dt = clamp_dt(dt);

        step_agents(agents, map, species, dt, frame);
        deposit(agents, map, species);
        decay(map, species, dt);
        diffuse(map, scratch, species, dt);

        // `scratch` now holds the diffused field; swap it in as the live map.
        std::mem::swap(map, scratch);
    }

    /// Clamp a floating-point coordinate to a valid `0..=max` cell index,
    /// mapping `NaN` to `0`. Shared by the deposit pass.
    #[inline]
    fn clamp_coord(v: f32, max: u32) -> u32 {
        if !v.is_finite() || v <= 0.0 {
            0
        } else {
            (v as u32).min(max)
        }
    }
}
