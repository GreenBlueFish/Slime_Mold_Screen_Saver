//! Standalone windowed debug viewer for the slime-mold simulation.
//!
//! Not part of the `.scr` product: this is a developer tool to watch the
//! simulation animate in a resizable window. It can run in two modes:
//!
//! - CPU mode: a viewer-local CPU simulation (built on the real `sim_math` /
//!   `pipeline` reference passes) rendered to an RGBA image and blitted to the
//!   surface via a full-screen textured triangle. All LIVE tuning works here.
//! - GPU mode (default on launch): the on-device compute simulation
//!   (`crate::gpu::GpuSimulation`) presented directly via `shaders/render.wgsl`.
//!   It is fixed-resolution and NOT tunable; press `B` to switch to CPU mode.
//!
//! The window surface, the GPU compute sim, and the GPU present pass all share
//! ONE wgpu device: at bring-up the device/queue are moved into
//! `GpuSimulation::ready_on`, and everything the viewer loop does afterward
//! (surface.configure, create_texture, write_texture, encoders) reaches the
//! device/queue back through `gpu.resident()`. If GPU bring-up fails we rebuild
//! a fresh standalone device for CPU-only operation. Esc or closing quits.
//!
//! Features (CPU mode only):
//! - LIVE parameter tuning for the selected species: edits take effect on the
//!   NEXT frame with no reset (trails are preserved).
//! - In-place agent add/remove (`,` / `.`): grows or shrinks the population
//!   without clearing the field.
//! - Live grid-resolution change (`F` / `G`): rebuilds the trail map at a new
//!   size and rescales existing agent positions; the wgpu source texture is
//!   recreated to match.
//! - Preset save/load to a dedicated folder:
//!   `%APPDATA%\SlimeMoldScreensaver\presets\preset_NN.json`. `S` saves the
//!   current species set to the next free numbered preset (never overwrites);
//!   `L` / `K` cycle forward / backward through saved presets and apply them
//!   live. Presets are SEPARATE from the real screensaver `settings.json`; the
//!   viewer never writes the live config.
//! - Viewer-only saturation-avoidance repulsion toggle (`V`), an experiment that
//!   never touches the shipping engine and is not persisted.
//!
//! Deliberately NO `#![windows_subsystem = "windows"]` here: we want a console
//! so the startup/adapter logs and live-tuning readouts are visible.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, KeyEvent, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowBuilder;

use slime_mold_screensaver::config_dialog;
use slime_mold_screensaver::gpu::GpuSimulation;
use slime_mold_screensaver::renderer::{rainbow_color, render_to_rgba};
use slime_mold_screensaver::settings::{self, GlobalSettings, Settings, Species};
use slime_mold_screensaver::sim::{pipeline, sim_math, Agent, SimulationEngine, TrailMap, Vec2};

/// Default simulation (grid) resolution: the trail map size. The window
/// upscales it with a Linear sampler. Changeable live with F / G (CPU mode).
const DEFAULT_GRID_W: u32 = 1280;
const DEFAULT_GRID_H: u32 = 720;

/// Discrete grid-resolution presets cycled by F (lower) / G (higher). Each is a
/// 16:9 step; lower = smoother/cheaper, higher = sharper/costlier.
const RES_STEPS: [(u32, u32); 6] = [
    (320, 180),
    (480, 270),
    (640, 360),
    (960, 540),
    (1280, 720),
    (1920, 1080),
];

/// Which simulation the viewer is currently displaying. GPU is the on-device
/// compute sim presented via `render.wgsl`; CPU is the viewer-local `ViewSim`
/// with live tuning. `B` toggles between them (GPU only if bring-up succeeded).
enum Mode {
    Gpu,
    Cpu,
}

/// Full-screen-triangle blit shader: samples the source RGBA texture onto the
/// surface. uv.y is oriented so the image is upright (row 0 at the top).
const SHADER: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

/// Build the two distinctly-colored species used by the debug view.
fn debug_species() -> Vec<Species> {
    let mut a = Species::default_species();
    a.color = [0.1, 0.9, 1.0]; // cyan
    a.move_speed = 40.0;
    a.turn_speed = 6.0;
    a.sensor_angle = 0.5;
    a.sensor_distance = 9.0;
    a.sensor_size = 1;
    a.trail_deposit_weight = 1.0;
    a.trail_decay_rate = 0.08;
    a.trail_diffuse_rate = 1.0;
    a.agent_count = 120_000;

    let mut b = Species::default_species();
    b.color = [1.0, 0.4, 0.1]; // orange
    b.move_speed = 55.0;
    b.turn_speed = 6.0;
    b.sensor_angle = 0.7;
    b.sensor_distance = 9.0;
    b.sensor_size = 1;
    b.trail_deposit_weight = 1.0;
    b.trail_decay_rate = 0.10;
    b.trail_diffuse_rate = 1.0;
    b.agent_count = 120_000;

    vec![a, b]
}

/// Sum of every species' agent count, floored at 1.
fn total_agents(species: &[Species]) -> u32 {
    species.iter().map(|s| s.agent_count).sum::<u32>().max(1)
}

/// Build the `Settings` handed to the GPU simulation at bring-up. The GPU sim
/// is fixed-resolution and uses the full configured species set; the reduced
/// resolution / agent-count globals mirror the grid the viewer presents.
fn gpu_settings(species: &[Species], w: u32, h: u32) -> Settings {
    let mut global = GlobalSettings::default();
    global.cpu_reduced_resolution = [w, h];
    global.cpu_reduced_agent_count = total_agents(species);
    Settings {
        global,
        species: species.to_vec(),
        rotation: Vec::new(),
    }
}

/// Print a readable block of the selected species' current parameters.
fn print_params(species: &[Species], selected: usize) {
    let s = &species[selected];
    eprintln!(
        "--- species[{}] of {} ---\n  \
         move_speed={:.3}  turn_speed={:.3}  sensor_angle={:.3}  sensor_distance={:.3}\n  \
         sensor_size={}  trail_deposit_weight={:.3}  trail_decay_rate={:.3}  trail_diffuse_rate={:.3}\n  \
         color=[{:.3}, {:.3}, {:.3}]  agent_count={}",
        selected,
        species.len(),
        s.move_speed,
        s.turn_speed,
        s.sensor_angle,
        s.sensor_distance,
        s.sensor_size,
        s.trail_deposit_weight,
        s.trail_decay_rate,
        s.trail_diffuse_rate,
        s.color[0],
        s.color[1],
        s.color[2],
        s.agent_count,
    );
}

/// Clamp `v` into the inclusive `(min, max)` range tuple from `settings::ranges`.
fn clampf(v: f32, range: (f32, f32)) -> f32 {
    v.clamp(range.0, range.1)
}

/// Canonical splitmix64 step (same constants as `cpu::SplitMix64`).
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A float in `[0, 1)` built from the top 24 bits of a draw.
#[inline]
fn next_unit(state: &mut u64) -> f32 {
    let bits = splitmix64(state) >> 40;
    (bits as f32) / ((1u32 << 24) as f32)
}

/// Clamp a species id to a valid index into `species`, returning 0 for empty.
#[inline]
fn species_at(species: &[Species], id: u32) -> usize {
    if species.is_empty() {
        0
    } else {
        (id as usize).min(species.len() - 1)
    }
}

/// Spread `total` agents across `species` proportionally to each species'
/// `agent_count` (even split when all zero), remainder to the first.
fn distribute_counts(species: &[Species], total: u32) -> Vec<u32> {
    let n = species.len();
    if n == 0 {
        return Vec::new();
    }
    let configured_total: u64 = species.iter().map(|s| s.agent_count as u64).sum();
    let mut counts: Vec<u32> = if configured_total == 0 {
        let base = total / n as u32;
        vec![base; n]
    } else {
        species
            .iter()
            .map(|s| {
                let share = (s.agent_count as u64) * (total as u64) / configured_total;
                share as u32
            })
            .collect()
    };
    let assigned: u64 = counts.iter().map(|&c| c as u64).sum();
    let remainder = (total as u64).saturating_sub(assigned);
    if remainder > 0 {
        counts[0] = counts[0].saturating_add(remainder as u32);
    }
    counts
}

/// The viewer-local CPU simulation. Owns its agents, trail maps, grid size, and
/// a PRNG stream for spawning new agents in place. It reuses the shipping
/// reference passes (`pipeline`, `sim_math`) so it stays faithful to the engine
/// without touching it. All live edits (params, population, resolution) mutate
/// this in place so trails persist across tuning.
struct ViewSim {
    agents: Vec<Agent>,
    map: TrailMap,
    scratch: TrailMap,
    width: u32,
    height: u32,
    frame: u32,
    /// Rolling PRNG state used when spawning additional agents in place.
    rng: u64,
}

impl ViewSim {
    /// Seed agents like `CpuSimulation::with_dimensions`: distribute the total
    /// across species, scatter uniformly in `[0,width] x [0,height]` with a
    /// heading in `[0, 2*pi)`, drawing x, y, heading per agent in that order.
    fn new(species: &[Species], width: u32, height: u32, seed: u64) -> ViewSim {
        let total = total_agents(species);
        let per_species = distribute_counts(species, total);

        let mut state = seed;
        let w = width as f32;
        let h = height as f32;
        const TAU: f32 = std::f32::consts::TAU;

        let sum: u64 = per_species.iter().map(|&c| c as u64).sum();
        let mut agents: Vec<Agent> = Vec::with_capacity(sum as usize);
        for (species_idx, &count) in per_species.iter().enumerate() {
            for _ in 0..count {
                let x = next_unit(&mut state) * w;
                let y = next_unit(&mut state) * h;
                let heading = next_unit(&mut state) * TAU;
                agents.push(Agent {
                    x,
                    y,
                    heading,
                    species: species_idx as u32,
                });
            }
        }

        ViewSim {
            agents,
            map: TrailMap::new(width, height),
            scratch: TrailMap::new(width, height),
            width,
            height,
            frame: 0,
            rng: seed ^ 0x5DEE_CE66_D2A1_1F37,
        }
    }

    /// Grow or shrink the population of `target_species` toward `desired` in
    /// place, preserving existing agents and the trail field. New agents are
    /// scattered uniformly with a random heading; removal drops the tail agents
    /// belonging to that species.
    fn set_species_count(&mut self, target_species: u32, desired: u32, _species: &[Species]) {
        let current = self
            .agents
            .iter()
            .filter(|a| a.species == target_species)
            .count() as u32;

        use std::cmp::Ordering;
        match desired.cmp(&current) {
            Ordering::Greater => {
                let add = desired - current;
                let w = self.width as f32;
                let h = self.height as f32;
                const TAU: f32 = std::f32::consts::TAU;
                self.agents.reserve(add as usize);
                for _ in 0..add {
                    let x = next_unit(&mut self.rng) * w;
                    let y = next_unit(&mut self.rng) * h;
                    let heading = next_unit(&mut self.rng) * TAU;
                    self.agents.push(Agent {
                        x,
                        y,
                        heading,
                        species: target_species,
                    });
                }
            }
            Ordering::Less => {
                let mut remove = (current - desired) as usize;
                // Remove from the tail: drop matching agents scanning backward.
                let mut i = self.agents.len();
                while i > 0 && remove > 0 {
                    i -= 1;
                    if self.agents[i].species == target_species {
                        self.agents.swap_remove(i);
                        remove -= 1;
                    }
                }
            }
            Ordering::Equal => {}
        }
    }

    /// Reconcile the live population to match every species' `agent_count`
    /// after a preset load, in place (no field reset). Species whose count
    /// changed are grown/shrunk; trails are preserved.
    fn set_all_from_species(&mut self, species: &[Species]) {
        for (idx, sp) in species.iter().enumerate() {
            self.set_species_count(idx as u32, sp.agent_count, species);
        }
    }

    /// Resize the grid in place: rebuild the trail maps at the new size and
    /// rescale every agent position from the old grid to the new one, clamping
    /// into bounds. Trails are cleared (they cannot be meaningfully resampled),
    /// but agents and their headings are preserved so the field re-forms
    /// immediately.
    fn resize(&mut self, new_w: u32, new_h: u32) {
        let new_w = new_w.max(1);
        let new_h = new_h.max(1);
        if new_w == self.width && new_h == self.height {
            return;
        }
        let sx = new_w as f32 / self.width as f32;
        let sy = new_h as f32 / self.height as f32;
        let max_x = new_w as f32;
        let max_y = new_h as f32;
        for a in &mut self.agents {
            a.x = (a.x * sx).clamp(0.0, max_x);
            a.y = (a.y * sy).clamp(0.0, max_y);
        }
        self.width = new_w;
        self.height = new_h;
        self.map = TrailMap::new(new_w, new_h);
        self.scratch = TrailMap::new(new_w, new_h);
    }

    /// Advance one frame. When `repulsion` is true, sensor samples above
    /// `repel_threshold` are reflected about the threshold
    /// (`ea = if s > t { 2t - s } else { s }`) so over-saturated cells read as
    /// LESS attractive and agents steer away from dense regions. Deposit / decay
    /// / diffuse reuse the shipping reference passes.
    fn step(&mut self, species: &[Species], dt: f32, repulsion: bool, repel_threshold: f32) {
        let dt = pipeline::clamp_dt(dt);
        let w = self.width as f32;
        let h = self.height as f32;

        {
            let view = self.map.view();
            for (i, agent) in self.agents.iter_mut().enumerate() {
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

                let (eff_left, eff_forward, eff_right) = if repulsion {
                    let repel = |s: f32| -> f32 {
                        if s > repel_threshold {
                            2.0 * repel_threshold - s
                        } else {
                            s
                        }
                    };
                    (repel(left), repel(forward), repel(right))
                } else {
                    (left, forward, right)
                };

                let steered = sim_math::steer(
                    agent.heading,
                    eff_left,
                    eff_forward,
                    eff_right,
                    sp.turn_speed,
                    dt,
                    i as u32,
                    self.frame,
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
            }
        }

        pipeline::deposit(&self.agents, &mut self.map, species);
        pipeline::decay(&mut self.map, species, dt);
        pipeline::diffuse(&self.map, &mut self.scratch, species, dt);
        std::mem::swap(&mut self.map, &mut self.scratch);

        self.frame += 1;
    }

    fn trail_map(&self) -> &TrailMap {
        &self.map
    }
}

/// Resolve the presets directory: `%APPDATA%\SlimeMoldScreensaver\presets`,
/// sitting next to the real `settings.json` but never overlapping it. Falls
/// back to a relative `presets` dir if the config dir can't be resolved.
fn presets_dir() -> PathBuf {
    let base = settings::default_path();
    match base.parent() {
        Some(parent) => parent.join("presets"),
        None => PathBuf::from("presets"),
    }
}

/// List existing preset files (`preset_*.json`) sorted by name, if any.
fn list_presets() -> Vec<PathBuf> {
    let dir = presets_dir();
    let mut out: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.starts_with("preset_") && name.ends_with(".json") {
                    out.push(path);
                }
            }
        }
    }
    out.sort();
    out
}

/// Pick the next free `preset_NN.json` path (two-digit, zero-padded, never
/// overwriting an existing file). Creates the presets dir if needed.
fn next_preset_path() -> PathBuf {
    let dir = presets_dir();
    let _ = std::fs::create_dir_all(&dir);
    for n in 1..=9999u32 {
        let candidate = dir.join(format!("preset_{n:02}.json"));
        if !candidate.exists() {
            return candidate;
        }
    }
    // Pathological fallback: overwrite the first slot.
    dir.join("preset_01.json")
}

/// Build the CPU-blit sampler, bind-group layout, and render pipeline against a
/// device + surface format. Factored out so BOTH the GPU-bring-up device (via
/// the resident) and the CPU-fallback rebuild device can produce identical
/// blit resources without duplicating the descriptor soup.
fn build_blit(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::Sampler) {
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("debug-viewer-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("debug-viewer-blit"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("debug-viewer-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("debug-viewer-pipeline-layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("debug-viewer-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs_main",
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_main",
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
    });

    (pipeline, bind_group_layout, sampler)
}

fn main() {
    // Owned, mutable viewer state: all moved into the event-loop closure.
    let mut species = debug_species();
    let mut selected: usize = 0;
    let mut seed: u64 = 0xC0FFEE;
    // Current grid resolution; index into RES_STEPS tracks the F/G cycle.
    let mut res_idx: usize = RES_STEPS
        .iter()
        .position(|&(w, h)| w == DEFAULT_GRID_W && h == DEFAULT_GRID_H)
        .unwrap_or(RES_STEPS.len() - 1);
    let (mut grid_w, mut grid_h) = RES_STEPS[res_idx];

    // Viewer-only saturation-avoidance repulsion (OFF by default). Not persisted.
    let mut repulsion = false;
    let mut repel_threshold: f32 = 0.5; // 0..1

    let mut sim = ViewSim::new(&species, grid_w, grid_h, seed);
    let mut last = Instant::now();
    // Rainbow animation clock: drives per-species hue cycling for species whose
    // rainbow flag is set. Started once; read as elapsed seconds each frame.
    let rainbow_clock = Instant::now();

    // Preset cycling cursor: -1 = nothing loaded yet.
    let mut preset_cursor: i64 = -1;

    eprintln!(
        "Slime Mold debug viewer: {} agents, {}x{} grid.\n\
         GPU mode is ON at launch (on-device compute sim, FIXED {}x{}, NOT tunable).\n\
         LIVE tuning below is CPU-mode only; edits apply next frame, trails preserved (no reset):\n  \
         B    toggle GPU / CPU mode (GPU = on-device compute, fixed res, non-tunable)\n  \
         1/2  move_speed -5 / +5          3/4  turn_speed -0.5 / +0.5\n  \
         5/6  sensor_angle -0.05 / +0.05  7/8  sensor_distance -1 / +1\n  \
         9/0  trail_decay_rate -0.02 / +0.02\n  \
         -/=  trail_diffuse_rate -0.25 / +0.25   [ / ]  trail_deposit_weight -0.05 / +0.05\n  \
         , / .  agent_count -10k / +10k (in place, no reset)\n  \
         F / G  grid resolution lower / higher (rescales agents, clears trails)\n  \
         V    toggle saturation-avoidance repulsion (viewer-only)\n  \
         ; / '  repel threshold -0.05 / +0.05 (live; only when repulsion ON)\n  \
         Tab  select next species        R    reseed (new random layout)\n  \
         Space restart (clears trails)\n  \
         S    save current species to a NEW numbered preset file\n  \
         L / K  load next / previous saved preset (applied live)\n  \
         Esc / close window  quit\n\
         Presets live in: %APPDATA%\\SlimeMoldScreensaver\\presets\\preset_NN.json\n\
         (presets are SEPARATE from the real screensaver settings.json; the viewer never writes it)",
        total_agents(&species),
        grid_w,
        grid_h,
        grid_w,
        grid_h,
    );
    print_params(&species, selected);

    let event_loop = EventLoop::new().expect("create event loop");
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("Slime Mold - Debug Viewer")
            .with_inner_size(PhysicalSize::new(1280u32, 720u32))
            .build(&event_loop)
            .expect("build window"),
    );

    // wgpu setup. The async block builds the surface, its config, the CPU-blit
    // pipeline/bgl/sampler AND hands back the raw device/queue + adapter limits
    // so the outer code can move device/queue into `GpuSimulation::ready_on`.
    // Requesting the device with the adapter's own limits lets the GPU sim's
    // large storage buffers be allocated up to what the hardware supports.
    let (device, queue, adapter_limits, surface, config, pipeline, bind_group_layout, sampler, surface_format) =
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..Default::default()
            });

            let surface = instance
                .create_surface(window.clone())
                .expect("create surface");

            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .expect("request adapter (no GPU adapter found)");
            eprintln!("GPU adapter: {}", adapter.get_info().name);

            let adapter_limits = adapter.limits();
            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("debug-viewer-device"),
                        required_features: wgpu::Features::empty(),
                        required_limits: adapter_limits.clone(),
                    },
                    None,
                )
                .await
                .expect("request device");

            let caps = surface.get_capabilities(&adapter);
            let surface_format = caps.formats[0];
            let size = window.inner_size();
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: surface_format,
                width: size.width.max(1),
                height: size.height.max(1),
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &config);

            let (pipeline, bind_group_layout, sampler) = build_blit(&device, surface_format);

            (
                device,
                queue,
                adapter_limits,
                surface,
                config,
                pipeline,
                bind_group_layout,
                sampler,
                surface_format,
            )
        });

    // Device-ownership policy (critical; Device/Queue are NOT Clone in 0.19):
    //
    // The surface above was created & configured against `device`. We now MOVE
    // device+queue into `ready_on`; the resident stores them, so the surface
    // remains valid as long as the loop configures it via the resident's
    // device.
    //
    //   * Ok(gpu):  the ONLY device/queue now live inside the resident. Every
    //               later surface.configure / create_texture / write_texture /
    //               encoder reaches them back via the resident's `.device()` /
    //               `.queue()` (see the `(gpu.as_ref(), cpu_device.as_ref())`
    //               match at each use site), which hand out `&Device`/`&Queue`
    //               even while the viewer displays the CPU sim. `cpu_device` /
    //               `cpu_queue` stay None.
    //   * Err(e):   ready_on CONSUMED and dropped device+queue. The viewer
    //               cannot run without a device, so we rebuild a FRESH
    //               standalone device + surface + config + blit for CPU-only
    //               use and store them in `cpu_device` / `cpu_queue` and the
    //               rebound `surface` / `config` / blit bindings. `gpu` stays
    //               None; `B` cannot switch to GPU.
    //
    // Make the surface/config/blit bindings mutable so the Err branch can
    // repoint them at the rebuilt device.
    let mut surface = surface;
    let mut config = config;
    let mut pipeline = pipeline;
    let mut bind_group_layout = bind_group_layout;
    let mut sampler = sampler;

    let gpu_result = GpuSimulation::ready_on(
        device,
        queue,
        adapter_limits,
        &gpu_settings(&species, grid_w, grid_h),
        grid_w,
        grid_h,
        0xC0FFEE,
    );

    // The CPU-fallback device/queue, only `Some` when GPU bring-up failed. When
    // `gpu` is Some these stay None and the resident's device/queue are used
    // everywhere instead.
    let mut cpu_device: Option<wgpu::Device> = None;
    let mut cpu_queue: Option<wgpu::Queue> = None;

    let (mut gpu, mut mode): (Option<GpuSimulation>, Mode) = match gpu_result {
        Ok(g) => {
            eprintln!("GPU mode: on-device compute sim ({grid_w}x{grid_h})");
            (Some(g), Mode::Gpu)
        }
        Err(e) => {
            eprintln!("GPU bringup failed ({e}); starting in CPU mode");
            // Rebuild a fresh device/queue (+ surface/config/blit) for CPU-only
            // operation: the originals were consumed by the failed ready_on.
            let (dev, q, surf, cfg, pl, bgl, smp) = pollster::block_on(async {
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::all(),
                    ..Default::default()
                });
                let surf = instance
                    .create_surface(window.clone())
                    .expect("create surface (cpu rebuild)");
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: Some(&surf),
                        force_fallback_adapter: false,
                    })
                    .await
                    .expect("request adapter (cpu rebuild)");
                let (dev, q) = adapter
                    .request_device(
                        &wgpu::DeviceDescriptor {
                            label: Some("debug-viewer-device-cpu"),
                            required_features: wgpu::Features::empty(),
                            required_limits: wgpu::Limits::default(),
                        },
                        None,
                    )
                    .await
                    .expect("request device (cpu rebuild)");
                let caps = surf.get_capabilities(&adapter);
                let fmt = caps.formats[0];
                let size = window.inner_size();
                let cfg = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: fmt,
                    width: size.width.max(1),
                    height: size.height.max(1),
                    present_mode: wgpu::PresentMode::Fifo,
                    alpha_mode: caps.alpha_modes[0],
                    view_formats: vec![],
                    desired_maximum_frame_latency: 2,
                };
                surf.configure(&dev, &cfg);
                let (pl, bgl, smp) = build_blit(&dev, fmt);
                (dev, q, surf, cfg, pl, bgl, smp)
            });
            // Repoint the loop's resources at the rebuilt CPU device.
            surface = surf;
            config = cfg;
            pipeline = pl;
            bind_group_layout = bgl;
            sampler = smp;
            cpu_device = Some(dev);
            cpu_queue = Some(q);
            (None, Mode::Cpu)
        }
    };

    // Build GPU present resources ONCE if the GPU came up. These bind the
    // resident buffers fresh each present, so they outlive every frame.
    let gpu_present = gpu
        .as_ref()
        .map(|g| g.resident().expect("gpu ready").create_present_resources(surface_format));

    // Build the grid-sized source texture + its bind group for a given size.
    // Returns (texture, bind_group). Called at startup and on every resize.
    let make_src = |device: &wgpu::Device,
                    layout: &wgpu::BindGroupLayout,
                    sampler: &wgpu::Sampler,
                    w: u32,
                    h: u32|
     -> (wgpu::Texture, wgpu::BindGroup) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("debug-viewer-src-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("debug-viewer-bind-group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (tex, bind_group)
    };

    // Build the initial CPU-blit source texture against whichever device is
    // active: the resident's when GPU came up, else the rebuilt CPU device.
    let (mut src_tex, mut bind_group) = {
        let dev: &wgpu::Device = match (gpu.as_ref(), cpu_device.as_ref()) {
            (Some(g), _) => g.resident().expect("gpu ready").device(),
            (None, Some(d)) => d,
            (None, None) => unreachable!("no device available for the viewer"),
        };
        make_src(dev, &bind_group_layout, &sampler, grid_w, grid_h)
    };

    event_loop.set_control_flow(ControlFlow::Poll);

    event_loop
        .run(move |event, elwt| match event {
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => elwt.exit(),

                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(code),
                            state: ElementState::Pressed,
                            ..
                        },
                    ..
                } => {
                    // In GPU mode the sim is fixed-resolution and non-tunable:
                    // only B (mode toggle) and Escape (quit) do anything. Every
                    // other key is a no-op with a one-line hint. Handling this
                    // as an early guard keeps the big tuning `match` CPU-only.
                    if matches!(mode, Mode::Gpu)
                        && !matches!(code, KeyCode::KeyB | KeyCode::Escape)
                    {
                        eprintln!("live tuning is CPU-mode only; press B to switch to CPU");
                        return;
                    }

                    // Whether this key edited a tunable parameter. Param edits
                    // now apply LIVE (next frame) with no reset; we only
                    // re-print the readout.
                    let mut param_changed = true;

                    match code {
                        // Toggle GPU / CPU display mode. Only possible if the
                        // GPU sim came up; otherwise there is nothing to switch
                        // to and we say so.
                        KeyCode::KeyB => {
                            match (gpu.is_some(), &mode) {
                                (true, Mode::Cpu) => {
                                    // Switching to GPU: rebuild the GPU sim from the CURRENT tuned
                                    // species + grid so it reflects CPU-mode edits (fresh field).
                                    gpu.as_mut().unwrap().reinit(
                                        &gpu_settings(&species, grid_w, grid_h),
                                        grid_w,
                                        grid_h,
                                        seed,
                                    );
                                    mode = Mode::Gpu;
                                    eprintln!(
                                        "mode: GPU (rebuilt from current settings, {grid_w}x{grid_h})"
                                    );
                                }
                                (true, Mode::Gpu) => {
                                    mode = Mode::Cpu;
                                    eprintln!("mode: CPU");
                                }
                                (false, _) => {
                                    eprintln!("GPU unavailable (bringup failed at launch)");
                                }
                            }
                            param_changed = false;
                        }
                        KeyCode::Digit1 => {
                            let v = species[selected].move_speed - 5.0;
                            species[selected].move_speed = clampf(v, settings::ranges::MOVE_SPEED);
                        }
                        KeyCode::Digit2 => {
                            let v = species[selected].move_speed + 5.0;
                            species[selected].move_speed = clampf(v, settings::ranges::MOVE_SPEED);
                        }
                        KeyCode::Digit3 => {
                            let v = species[selected].turn_speed - 0.5;
                            species[selected].turn_speed = clampf(v, settings::ranges::TURN_SPEED);
                        }
                        KeyCode::Digit4 => {
                            let v = species[selected].turn_speed + 0.5;
                            species[selected].turn_speed = clampf(v, settings::ranges::TURN_SPEED);
                        }
                        KeyCode::Digit5 => {
                            let v = species[selected].sensor_angle - 0.05;
                            species[selected].sensor_angle =
                                clampf(v, settings::ranges::SENSOR_ANGLE);
                        }
                        KeyCode::Digit6 => {
                            let v = species[selected].sensor_angle + 0.05;
                            species[selected].sensor_angle =
                                clampf(v, settings::ranges::SENSOR_ANGLE);
                        }
                        KeyCode::Digit7 => {
                            let v = species[selected].sensor_distance - 1.0;
                            species[selected].sensor_distance =
                                clampf(v, settings::ranges::SENSOR_DISTANCE);
                        }
                        KeyCode::Digit8 => {
                            let v = species[selected].sensor_distance + 1.0;
                            species[selected].sensor_distance =
                                clampf(v, settings::ranges::SENSOR_DISTANCE);
                        }
                        KeyCode::Digit9 => {
                            let v = species[selected].trail_decay_rate - 0.02;
                            species[selected].trail_decay_rate =
                                clampf(v, settings::ranges::TRAIL_DECAY_RATE);
                        }
                        KeyCode::Digit0 => {
                            let v = species[selected].trail_decay_rate + 0.02;
                            species[selected].trail_decay_rate =
                                clampf(v, settings::ranges::TRAIL_DECAY_RATE);
                        }
                        KeyCode::Minus => {
                            let v = species[selected].trail_diffuse_rate - 0.25;
                            species[selected].trail_diffuse_rate =
                                clampf(v, settings::ranges::TRAIL_DIFFUSE_RATE);
                        }
                        KeyCode::Equal => {
                            let v = species[selected].trail_diffuse_rate + 0.25;
                            species[selected].trail_diffuse_rate =
                                clampf(v, settings::ranges::TRAIL_DIFFUSE_RATE);
                        }
                        KeyCode::BracketLeft => {
                            let v = species[selected].trail_deposit_weight - 0.05;
                            species[selected].trail_deposit_weight =
                                clampf(v, settings::ranges::TRAIL_DEPOSIT_WEIGHT);
                        }
                        KeyCode::BracketRight => {
                            let v = species[selected].trail_deposit_weight + 0.05;
                            species[selected].trail_deposit_weight =
                                clampf(v, settings::ranges::TRAIL_DEPOSIT_WEIGHT);
                        }

                        // agent_count -10k: edit the selected species and apply
                        // the population change IN PLACE (no reset).
                        KeyCode::Comma => {
                            let v = species[selected].agent_count.saturating_sub(10_000);
                            species[selected].agent_count = v.clamp(
                                settings::ranges::AGENT_COUNT.0,
                                settings::ranges::AGENT_COUNT.1,
                            );
                            sim.set_species_count(
                                selected as u32,
                                species[selected].agent_count,
                                &species,
                            );
                        }
                        KeyCode::Period => {
                            let v = species[selected].agent_count.saturating_add(10_000);
                            species[selected].agent_count = v.clamp(
                                settings::ranges::AGENT_COUNT.0,
                                settings::ranges::AGENT_COUNT.1,
                            );
                            sim.set_species_count(
                                selected as u32,
                                species[selected].agent_count,
                                &species,
                            );
                        }

                        // Grid resolution lower (F) / higher (G): resize live.
                        // CPU-only; the GPU sim is fixed-resolution.
                        KeyCode::KeyF => {
                            if res_idx > 0 {
                                res_idx -= 1;
                                let (w, h) = RES_STEPS[res_idx];
                                grid_w = w;
                                grid_h = h;
                                sim.resize(grid_w, grid_h);
                                let dev: &wgpu::Device = match (gpu.as_ref(), cpu_device.as_ref()) {
                                    (Some(g), _) => g.resident().expect("gpu ready").device(),
                                    (None, Some(d)) => d,
                                    (None, None) => unreachable!("no device"),
                                };
                                let rebuilt =
                                    make_src(dev, &bind_group_layout, &sampler, grid_w, grid_h);
                                src_tex = rebuilt.0;
                                bind_group = rebuilt.1;
                                eprintln!("grid resolution: {grid_w}x{grid_h}");
                            } else {
                                eprintln!("grid resolution: {grid_w}x{grid_h} (min)");
                            }
                            param_changed = false;
                        }
                        KeyCode::KeyG => {
                            if res_idx + 1 < RES_STEPS.len() {
                                res_idx += 1;
                                let (w, h) = RES_STEPS[res_idx];
                                grid_w = w;
                                grid_h = h;
                                sim.resize(grid_w, grid_h);
                                let dev: &wgpu::Device = match (gpu.as_ref(), cpu_device.as_ref()) {
                                    (Some(g), _) => g.resident().expect("gpu ready").device(),
                                    (None, Some(d)) => d,
                                    (None, None) => unreachable!("no device"),
                                };
                                let rebuilt =
                                    make_src(dev, &bind_group_layout, &sampler, grid_w, grid_h);
                                src_tex = rebuilt.0;
                                bind_group = rebuilt.1;
                                eprintln!("grid resolution: {grid_w}x{grid_h}");
                            } else {
                                eprintln!("grid resolution: {grid_w}x{grid_h} (max)");
                            }
                            param_changed = false;
                        }

                        KeyCode::KeyV => {
                            repulsion = !repulsion;
                            eprintln!("repulsion: {}", if repulsion { "ON" } else { "OFF" });
                            param_changed = false;
                        }
                        KeyCode::Semicolon => {
                            repel_threshold = (repel_threshold - 0.05).clamp(0.0, 1.0);
                            eprintln!("repel_threshold: {repel_threshold:.3}");
                            param_changed = false;
                        }
                        KeyCode::Quote => {
                            repel_threshold = (repel_threshold + 0.05).clamp(0.0, 1.0);
                            eprintln!("repel_threshold: {repel_threshold:.3}");
                            param_changed = false;
                        }

                        KeyCode::Tab => {
                            selected = (selected + 1) % species.len();
                            print_params(&species, selected);
                            param_changed = false;
                        }

                        // Reseed: full new random layout (explicit reset).
                        KeyCode::KeyR => {
                            seed = seed
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            sim = ViewSim::new(&species, grid_w, grid_h, seed);
                            eprintln!("reseeded: {seed:#x}");
                            param_changed = false;
                        }

                        // Full restart from current seed/params (explicit reset).
                        KeyCode::Space => {
                            sim = ViewSim::new(&species, grid_w, grid_h, seed);
                            eprintln!("restarted");
                            param_changed = false;
                        }

                        // Save the current species set to a NEW numbered preset
                        // file. Never overwrites; never touches settings.json.
                        KeyCode::KeyS => {
                            let out = Settings {
                                global: settings::GlobalSettings::default(),
                                species: species.clone(),
                                rotation: Vec::new(),
                            };
                            let path = next_preset_path();
                            match config_dialog::save_settings_atomic(&path, &out) {
                                Ok(()) => {
                                    eprintln!("Saved preset to {}", path.display());
                                    // Point the cycle cursor at the just-saved file.
                                    let presets = list_presets();
                                    if let Some(idx) =
                                        presets.iter().position(|p| p == &path)
                                    {
                                        preset_cursor = idx as i64;
                                    }
                                }
                                Err(e) => eprintln!("Save FAILED ({e:?}); no preset written"),
                            }
                            if repulsion {
                                eprintln!(
                                    "(note: repulsion is viewer-only and is NOT saved in presets)"
                                );
                            }
                            param_changed = false;
                        }

                        // Load NEXT (L) / PREVIOUS (K) saved preset, applied live.
                        KeyCode::KeyL => {
                            let presets = list_presets();
                            if presets.is_empty() {
                                eprintln!("no presets found in {}", presets_dir().display());
                            } else {
                                preset_cursor =
                                    (preset_cursor + 1).rem_euclid(presets.len() as i64);
                                let path = &presets[preset_cursor as usize];
                                let loaded = settings::load_settings(path);
                                species = loaded.species;
                                selected = selected.min(species.len() - 1);
                                sim.set_all_from_species(&species);
                                eprintln!("loaded preset {}", path.display());
                                print_params(&species, selected);
                            }
                            param_changed = false;
                        }
                        KeyCode::KeyK => {
                            let presets = list_presets();
                            if presets.is_empty() {
                                eprintln!("no presets found in {}", presets_dir().display());
                            } else {
                                preset_cursor =
                                    (preset_cursor - 1).rem_euclid(presets.len() as i64);
                                let path = &presets[preset_cursor as usize];
                                let loaded = settings::load_settings(path);
                                species = loaded.species;
                                selected = selected.min(species.len() - 1);
                                sim.set_all_from_species(&species);
                                eprintln!("loaded preset {}", path.display());
                                print_params(&species, selected);
                            }
                            param_changed = false;
                        }

                        KeyCode::Escape => {
                            elwt.exit();
                            param_changed = false;
                        }

                        _ => {
                            param_changed = false;
                        }
                    }

                    if param_changed {
                        // Live edit: no reset, just show the new readout.
                        print_params(&species, selected);
                    }
                }

                WindowEvent::Resized(new) => {
                    config.width = new.width.max(1);
                    config.height = new.height.max(1);
                    let dev: &wgpu::Device = match (gpu.as_ref(), cpu_device.as_ref()) {
                        (Some(g), _) => g.resident().expect("gpu ready").device(),
                        (None, Some(d)) => d,
                        (None, None) => unreachable!("no device"),
                    };
                    surface.configure(dev, &config);
                }

                WindowEvent::RedrawRequested => {
                    let dt = last.elapsed().as_secs_f32().min(0.1);
                    last = Instant::now();

                    match mode {
                        Mode::Cpu => {
                            sim.step(&species, dt, repulsion, repel_threshold);

                            // Apply rainbow per-species hue cycling for THIS frame
                            // (color only; no effect on the simulation).
                            let elapsed = rainbow_clock.elapsed().as_secs_f32();
                            let any_rainbow = species.iter().any(|s| s.rainbow);
                            let display_species: Vec<Species> = if any_rainbow {
                                species
                                    .iter()
                                    .map(|s| {
                                        let mut c = *s;
                                        c.color = rainbow_color(s, elapsed);
                                        c
                                    })
                                    .collect()
                            } else {
                                species.clone()
                            };

                            let rgba = render_to_rgba(sim.trail_map(), &display_species);

                            // Active device/queue: resident's if GPU is up,
                            // else the rebuilt CPU device/queue.
                            let (dev, q): (&wgpu::Device, &wgpu::Queue) =
                                match (gpu.as_ref(), cpu_device.as_ref(), cpu_queue.as_ref()) {
                                    (Some(g), _, _) => {
                                        let r = g.resident().expect("gpu ready");
                                        (r.device(), r.queue())
                                    }
                                    (None, Some(d), Some(qq)) => (d, qq),
                                    _ => unreachable!("no device/queue for CPU render"),
                                };

                            q.write_texture(
                                wgpu::ImageCopyTexture {
                                    texture: &src_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                &rgba,
                                wgpu::ImageDataLayout {
                                    offset: 0,
                                    bytes_per_row: Some(4 * grid_w),
                                    rows_per_image: Some(grid_h),
                                },
                                wgpu::Extent3d {
                                    width: grid_w,
                                    height: grid_h,
                                    depth_or_array_layers: 1,
                                },
                            );

                            let frame = match surface.get_current_texture() {
                                Ok(f) => f,
                                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                                    surface.configure(dev, &config);
                                    return;
                                }
                                Err(wgpu::SurfaceError::OutOfMemory) => {
                                    elwt.exit();
                                    return;
                                }
                                Err(_) => return,
                            };
                            let view = frame.texture.create_view(&Default::default());

                            let mut encoder =
                                dev.create_command_encoder(&Default::default());
                            {
                                let mut rp =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: None,
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: &view,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rp.set_pipeline(&pipeline);
                                rp.set_bind_group(0, &bind_group, &[]);
                                rp.draw(0..3, 0..1);
                            }
                            q.submit(std::iter::once(encoder.finish()));
                            frame.present();
                        }

                        Mode::Gpu => {
                            // Step FIRST so the &mut borrow of `gpu` ends at
                            // this semicolon; the &self resident() borrows below
                            // (device / present) then do not overlap it.
                            {
                                let g = gpu.as_mut().expect("gpu ready");
                                g.step(dt);
                                // Rainbow parity with the CPU path: re-upload the
                                // per-species params with this frame's cycled
                                // colors so the GPU present shows the rainbow.
                                if species.iter().any(|s| s.rainbow) {
                                    let elapsed = rainbow_clock.elapsed().as_secs_f32();
                                    let display_species: Vec<Species> = species
                                        .iter()
                                        .map(|s| {
                                            let mut c = *s;
                                            c.color = rainbow_color(s, elapsed);
                                            c
                                        })
                                        .collect();
                                    g.upload_species(&display_species);
                                }
                            }

                            let frame = match surface.get_current_texture() {
                                Ok(f) => f,
                                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                                    surface.configure(
                                        gpu.as_ref()
                                            .expect("gpu ready")
                                            .resident()
                                            .expect("gpu ready")
                                            .device(),
                                        &config,
                                    );
                                    return;
                                }
                                Err(wgpu::SurfaceError::OutOfMemory) => {
                                    elwt.exit();
                                    return;
                                }
                                Err(_) => return,
                            };
                            let view = frame.texture.create_view(&Default::default());

                            // Present the resident trail field directly; this
                            // records and submits its own render pass into view.
                            gpu.as_ref()
                                .expect("gpu ready")
                                .resident()
                                .expect("gpu ready")
                                .present(gpu_present.as_ref().expect("gpu present"), &view);
                            frame.present();
                        }
                    }
                }

                _ => {}
            },

            Event::AboutToWait => {
                window.request_redraw();
            }

            _ => {}
        })
        .expect("event loop error");
}
