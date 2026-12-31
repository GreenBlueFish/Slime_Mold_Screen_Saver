//! GPU backend: the wgpu (WGSL compute + render) implementation of
//! [`SimulationEngine`] (R4, R5). Keeps all state resident on the device and
//! ping-pongs the trail buffers (R4.1, R4.3, R4.4, R5, R3.6, R6.5).
//!
//! # Why the two-phase construction
//!
//! The [`SimulationEngine`] trait's `new` is **infallible and synchronous**
//! (`fn new(..) -> Self`), but real wgpu device bring-up is **async and
//! fallible** (`request_adapter` / `request_device` are futures that can return
//! `None`/`Err`). This crate deliberately avoids an executor dependency
//! (no `pollster`), and the headless test/CI environment has no GPU at all, yet
//! `cargo build` / `cargo test` must still compile and run.
//!
//! We resolve this by splitting construction in two:
//!
//! * [`SimulationEngine::new`] only records the config, dimensions, and RNG
//!   seed and parks the engine in [`GpuState::Uninit`]. It touches no device,
//!   so it can never fail and needs no async â€” perfect for the infallible trait
//!   signature and for headless builds.
//! * [`GpuSimulation::create`] is a separate `pub async fn` that performs the
//!   real wgpu setup (instance, adapter, device, queue, buffers, bind-group
//!   layouts, compute pipelines compiled from the WGSL via `include_str!`) and
//!   returns a [`GpuResident`] or a [`GpuInitError`]. The display/lifecycle
//!   layer (task 13) drives it on whatever executor it already owns and installs
//!   the result with [`GpuSimulation::attach`] (or builds the engine in one shot
//!   with [`GpuSimulation::ready`]).
//!
//! While [`GpuState::Uninit`], `step`/`render` are safe no-ops, so the core
//! links and runs with no GPU present. Actual device bring-up and the full
//! per-frame dispatch are exercised at runtime (and by the GPU/CPU equivalence
//! test in task 11.3, which is `#[ignore]`d on machines without a GPU).
//!
//! # What is implemented here vs. deferred
//!
//! Implemented: device/queue acquisition, the resident agent / intensityÃ—2 /
//! speciesÃ—2 storage buffers and the Params uniform, host-side little-endian
//! packing of `Species` and `Params` (no `bytemuck` dependency), the two
//! compute pipelines (`agent_update` @64, `decay_diffuse` @8Ã—8) with their
//! explicit bind-group layouts, agent seeding, backend-max clamping against the
//! adapter's storage-buffer limit (R4.4/R4.5), and the per-frame dispatch with
//! ping-pong swap (`step`).
//!
//! Deferred to the display layer (task 13): surface configuration and the
//! full-screen render pass from `render.wgsl`. There is no surface in the
//! headless core, so `render` returns `Ok(())` here; [`map_surface_error`] is
//! provided so the display layer can translate `wgpu::SurfaceError` into
//! [`SurfaceError`] once a surface is wired.

use std::borrow::Cow;

use crate::settings::{ranges, BackendLimits, Settings};
use crate::sim::pipeline::clamp_dt;
use crate::sim::{RenderTarget, SimulationEngine, SurfaceError};

/// Bytes per [`crate::sim::Agent`] (`{f32 x, f32 y, f32 heading, u32 species}`).
const AGENT_SIZE: u64 = 16;
/// Bytes per GPU `Species` record (12 Ã— 4-byte scalars = 48, a 16-byte multiple
/// so arrays are std430-safe). Must match the flat layout in the WGSL.
const SPECIES_SIZE: u64 = 48;
/// Bytes of the `Params` uniform block (8 Ã— u32/f32 scalars = 32).
const PARAMS_SIZE: u64 = 32;

/// Errors that the fallible, async [`GpuSimulation::create`] can surface. Kept
/// deliberately small; the caller logs/falls back to the CPU backend (R4) on
/// any failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuInitError {
    /// No compatible adapter was found (`request_adapter` returned `None`).
    NoAdapter,
    /// Device creation failed (`request_device` returned an error).
    DeviceRequest(String),
}

impl std::fmt::Display for GpuInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuInitError::NoAdapter => write!(f, "no compatible GPU adapter found"),
            GpuInitError::DeviceRequest(e) => write!(f, "GPU device request failed: {e}"),
        }
    }
}

impl std::error::Error for GpuInitError {}

/// Two-state engine: either parked awaiting device bring-up, or holding the live
/// resident GPU state. See the module docs for why construction is split.
enum GpuState {
    /// Constructed but no device yet; carries the per-monitor RNG seed used to
    /// seed agents once a device is attached.
    Uninit {
        #[allow(dead_code)]
        seed: u64,
    },
    /// Live device + buffers + pipelines. Boxed to keep [`GpuSimulation`] small.
    Ready(Box<GpuResident>),
}

/// GPU simulation driving the wgpu pipelines (R4.1, R4.3).
///
/// Holds the validated config and target dimensions plus a [`GpuState`]. The
/// trait `new` leaves it [`GpuState::Uninit`]; [`GpuSimulation::create`] +
/// [`GpuSimulation::attach`] (or the one-shot [`GpuSimulation::ready`]) move it
/// to [`GpuState::Ready`].
pub struct GpuSimulation {
    cfg: Settings,
    width: u32,
    height: u32,
    state: GpuState,
}

/// All GPU state that must stay resident between frames (R4.1): the device and
/// queue, the ping-pong storage buffers, the Params uniform, the two compute
/// pipelines with their bind-group layouts, and the frame bookkeeping.
///
/// Buffers are allocated once in [`GpuSimulation::create`] and reused every
/// frame â€” nothing is re-created per frame. The two intensity and two species
/// buffers are ping-ponged: each frame one pair is the source (read) and the
/// other the destination (written), then the roles swap for the next frame
/// (mirrors the CPU double-buffering in `pipeline::diffuse`).
pub struct GpuResident {
    device: wgpu::Device,
    queue: wgpu::Queue,

    /// `array<Agent>` â€” `total_agents * 16` bytes, resident and ping-pong-free
    /// (agents are updated in place by `agent_update`).
    agents: wgpu::Buffer,
    /// Two `array<f32>` trail-intensity buffers, ping-ponged per frame.
    intensity: [wgpu::Buffer; 2],
    /// Two `array<u32>` most-recent-depositor-species buffers, ping-ponged.
    species_map: [wgpu::Buffer; 2],
    /// `array<Species>` parameters (one record per species), uploaded once.
    species_params: wgpu::Buffer,
    /// `Params` uniform (width/height/dt/frame/species_count/agent_count).
    params: wgpu::Buffer,

    /// Compute pipeline for `agent_update.wgsl` (`@workgroup_size(64)`).
    agent_pipeline: wgpu::ComputePipeline,
    /// Bind-group layout matching `agent_update`'s six bindings.
    agent_bgl: wgpu::BindGroupLayout,
    /// Compute pipeline for `decay_diffuse.wgsl` (`@workgroup_size(8, 8)`).
    decay_pipeline: wgpu::ComputePipeline,
    /// Bind-group layout matching `decay_diffuse`'s six bindings.
    decay_bgl: wgpu::BindGroupLayout,

    width: u32,
    height: u32,
    /// Live total agent count after backend-max clamping (R4.4).
    total_agents: u32,
    /// Number of valid species (`cfg.species.len()`, 1..=8).
    species_count: u32,
    /// Monotonic frame index, fed to the tie-break hash and Params.
    frame: u32,
    /// Ping-pong read index: the current source buffer is `*[src]`, the
    /// destination is `*[src ^ 1]`. Swapped at the end of each `step`.
    src: usize,
}

/// Render-only GPU objects for presenting the resident trail field to a
/// surface via `shaders/render.wgsl`. Built once by
/// [`GpuResident::create_present_resources`] and owned by the caller (the
/// display layer, task 13); the resident buffers are bound fresh each
/// [`GpuResident::present`] so the pipeline/layout here outlive any one frame.
pub struct PresentResources {
    /// Full-screen-triangle render pipeline (`vs_main`/`fs_main`).
    pipeline: wgpu::RenderPipeline,
    /// Layout for the 4-entry fragment bind group (params + species + the two
    /// final-field storage buffers).
    bgl: wgpu::BindGroupLayout,
}

impl SimulationEngine for GpuSimulation {
    /// Record config/dimensions/seed and park in [`GpuState::Uninit`] (R8.1).
    ///
    /// Intentionally does **no** device work so it matches the infallible trait
    /// signature and compiles/runs with no GPU. Call [`GpuSimulation::create`]
    /// then [`GpuSimulation::attach`] (or [`GpuSimulation::ready`]) to bring the
    /// device up.
    fn new(cfg: &Settings, width: u32, height: u32, seed: u64) -> Self {
        GpuSimulation {
            cfg: cfg.clone(),
            width,
            height,
            state: GpuState::Uninit { seed },
        }
    }

    /// Advance one frame: `agent_update` (senseâ†’steerâ†’moveâ†’deposit) then
    /// `decay_diffuse` (decayâ†’diffuse), with a ping-pong swap (R5.1â€“R5.9).
    ///
    /// No-op while [`GpuState::Uninit`] so the headless core can run without a
    /// device. `dt` is clamped with [`clamp_dt`] exactly like the CPU backend.
    fn step(&mut self, dt: f32) {
        let dt = clamp_dt(dt);
        if let GpuState::Ready(res) = &mut self.state {
            res.step(dt);
        }
    }

    /// Present the colored frame. The full-screen render pass needs a surface,
    /// which is wired by the display layer (task 13); here we return `Ok(())`.
    /// See [`map_surface_error`] for the error translation the display layer
    /// will use once a surface exists.
    fn render(&mut self, _target: &RenderTarget) -> Result<(), SurfaceError> {
        Ok(())
    }

    /// Release resident GPU state (R1.11). Dropping [`GpuResident`] drops the
    /// device, queue, buffers, and pipelines; a final `poll(Wait)` lets any
    /// in-flight submission retire first.
    fn shutdown(self) {
        if let GpuState::Ready(res) = self.state {
            res.device.poll(wgpu::Maintain::Wait);
            drop(res);
        }
    }
}

impl GpuSimulation {
    /// Bring a device up and build all resident state (R4.1, R4.3, R4.4).
    ///
    /// This is the **fallible, async** half of construction (see module docs).
    /// It picks an adapter, requests a device, derives backend limits from the
    /// adapter's `max_storage_buffer_binding_size`, clamps the configured agent
    /// counts to those limits (R4.4/R4.5, logging each clamp), uploads the
    /// species parameters and seeded agents, and compiles the two compute
    /// pipelines from the WGSL. Returns the [`GpuResident`] to install with
    /// [`GpuSimulation::attach`].
    ///
    /// `seed` is the per-monitor RNG seed used to scatter the initial agents.
    pub async fn create(
        cfg: &Settings,
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<GpuResident, GpuInitError> {
        let instance = wgpu::Instance::default();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuInitError::NoAdapter)?;

        // Request a device with the adapter's own limits so our large storage
        // buffers are permitted up to what the hardware actually supports.
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("slime-mold-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter_limits.clone(),
                },
                None,
            )
            .await
            .map_err(|e| GpuInitError::DeviceRequest(e.to_string()))?;

        GpuResident::new(device, queue, &adapter_limits, cfg, width, height, seed)
    }

    /// Install a [`GpuResident`] produced by [`GpuSimulation::create`], moving
    /// the engine to [`GpuState::Ready`]. Replaces any prior resident state.
    pub fn attach(&mut self, resident: GpuResident) {
        self.state = GpuState::Ready(Box::new(resident));
    }

    /// One-shot convenience: construct, bring the device up, and attach. Returns
    /// a fully [`GpuState::Ready`] engine or the [`GpuInitError`] from device
    /// bring-up.
    pub async fn ready(
        cfg: &Settings,
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<Self, GpuInitError> {
        let mut engine = <Self as SimulationEngine>::new(cfg, width, height, seed);
        let resident = Self::create(cfg, width, height, seed).await?;
        engine.attach(resident);
        Ok(engine)
    }

    /// Whether the device has been brought up and resident state installed.
    pub fn is_ready(&self) -> bool {
        matches!(self.state, GpuState::Ready(_))
    }

    /// Borrow the validated config this engine was built from.
    pub fn config(&self) -> &Settings {
        &self.cfg
    }

    /// The trail-map dimensions `(width, height)` this engine targets. Used by
    /// the display layer (task 13) when sizing the surface/render pass.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// One-shot, **synchronous** readiness from an already-acquired device and
    /// queue: build the resident state and attach it, returning a
    /// [`GpuState::Ready`] engine. Mirrors [`GpuSimulation::ready`] but takes a
    /// device/queue/limits the caller already owns (the display layer shares a
    /// surface-compatible device), so no adapter/device request and no async.
    pub fn ready_on(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_limits: wgpu::Limits,
        cfg: &Settings,
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<Self, GpuInitError> {
        let resident = GpuResident::new(device, queue, &adapter_limits, cfg, width, height, seed)?;
        let mut engine = <Self as SimulationEngine>::new(cfg, width, height, seed);
        engine.attach(resident);
        Ok(engine)
    }

    /// Borrow the live [`GpuResident`] when ready, else `None` (still
    /// [`GpuState::Uninit`]). Lets the display layer reach the resident
    /// device/buffers to build and drive the present pass.
    pub fn resident(&self) -> Option<&GpuResident> {
        match &self.state {
            GpuState::Ready(res) => Some(&**res),
            GpuState::Uninit { .. } => None,
        }
    }

    /// Rebuild the live resident from a new config in place (see
    /// [`GpuResident::reinit`]). No-op if not yet ready.
    pub fn reinit(&mut self, cfg: &Settings, width: u32, height: u32, seed: u64) {
        if let GpuState::Ready(res) = &mut self.state {
            res.reinit(cfg, width, height, seed);
        }
    }

    /// Re-upload only the per-species parameters to the live resident (see
    /// [`GpuResident::upload_species`]). No-op if not yet ready.
    pub fn upload_species(&mut self, species: &[crate::settings::Species]) {
        if let GpuState::Ready(res) = &mut self.state {
            res.upload_species(species);
        }
    }
}

impl GpuResident {
    /// Borrow the resident device (display layer wires the surface against it).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the resident queue (display layer submits present work on it).
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The trail-map dimensions `(width, height)` this resident targets.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Rebuild the resident simulation IN PLACE from a new config on the device
    /// this resident already owns: re-derive the backend-max clamp, REALLOCATE
    /// the agent buffer (its size depends on the new total agent count), the two
    /// intensity and two species-map buffers (their size depends on width*height),
    /// and the species-params buffer; re-upload the packed species and freshly
    /// seeded agents; reset frame=0 and src=0. The compute pipelines, bind-group
    /// layouts, device, and queue are UNCHANGED and reused. This lets the viewer
    /// reflect live-tuned params / agent counts / grid size when switching to the
    /// GPU display without tearing the device down.
    pub fn reinit(&mut self, cfg: &Settings, width: u32, height: u32, seed: u64) {
        // --- Backend-max clamp (R4.4, R4.5) ---------------------------------
        // The device was created with the adapter's limits, so device.limits()
        // reflects the same max_storage_buffer_binding_size used in `new`.
        let adapter_limits = self.device.limits();
        let buffer_limit = adapter_limits.max_storage_buffer_binding_size as u64;
        let buffer_cap = (buffer_limit / AGENT_SIZE).min(u32::MAX as u64) as u32;
        let max_total_agents = ranges::TOTAL_AGENTS.1.min(buffer_cap);
        let limits = BackendLimits {
            max_total_agents,
            max_per_species_agents: ranges::TOTAL_AGENTS.1,
            max_resolution_scale: 1.0,
        };
        let (clamped_cfg, _records) =
            crate::settings::clamp_to_backend_max(cfg.clone(), limits);
        let species_count = clamped_cfg.species.len() as u32;
        let total_agents: u64 = clamped_cfg
            .species
            .iter()
            .map(|s| s.agent_count as u64)
            .sum();
        // Guarantee at least one cell/agent of backing so buffer sizes are
        // never zero (wgpu rejects zero-sized buffers).
        let total_agents = total_agents.max(1);
        let cell_count = (width as u64 * height as u64).max(1);
        // --- Storage buffers (reallocated on the owned device) --------------
        let agents = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agents"),
            size: total_agents * AGENT_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Both trail buffers alternate src/dst roles across frames and are the
        // source and destination of the per-frame field copy, so each needs
        // STORAGE | COPY_SRC | COPY_DST.
        let trail_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let make_intensity = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cell_count * 4,
                usage: trail_usage,
                mapped_at_creation: false,
            })
        };
        let make_species_map = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cell_count * 4,
                usage: trail_usage,
                mapped_at_creation: false,
            })
        };
        let intensity = [make_intensity("intensity_a"), make_intensity("intensity_b")];
        let species_map = [
            make_species_map("species_map_a"),
            make_species_map("species_map_b"),
        ];
        let species_params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("species_params"),
            size: (species_count.max(1) as u64) * SPECIES_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // --- Upload species params and seeded agents -----------------------
        self.queue
            .write_buffer(&species_params, 0, &pack_species(&clamped_cfg.species));
        self.queue.write_buffer(
            &agents,
            0,
            &seed_agents(&clamped_cfg, width, height, total_agents as u32, seed),
        );
        // --- Reassign resident state (params uniform, pipelines, bind-group
        // layouts, device and queue are intentionally left intact; step
        // rewrites params each frame from the fields updated below) ----------
        self.agents = agents;
        self.intensity = intensity;
        self.species_map = species_map;
        self.species_params = species_params;
        self.width = width;
        self.height = height;
        self.total_agents = total_agents as u32;
        self.species_count = species_count;
        self.frame = 0;
        self.src = 0;
    }

    /// Re-upload the per-species parameters (colors + behavior) to the resident
    /// species buffer WITHOUT touching agents or the trail field. Used to apply
    /// rainbow colors each frame and to morph between rotation presets that
    /// share the same agent layout. The new species set must have the SAME
    /// number of species the resident was built with (same buffer size); extra
    /// are ignored and missing ones are not expected.
    pub fn upload_species(&mut self, species: &[crate::settings::Species]) {
        // Guard against an oversized slice: the resident buffer only holds
        // `species_count` records, so writing more would overflow it.
        let n = (self.species_count as usize).min(species.len());
        self.queue
            .write_buffer(&self.species_params, 0, &pack_species(&species[..n]));
    }

    /// Build the render-only objects that present the finished trail field to a
    /// surface of `format` via `shaders/render.wgsl` (R5.10, R6.6).
    ///
    /// The bind-group layout mirrors the shader's fragment bindings: `0` the
    /// Params uniform, `1` the `array<Species>` storage, `2` the final
    /// `array<f32>` intensity, `3` the final `array<u32>` owning-species map.
    /// Built once and reused; the buffers themselves are bound per frame in
    /// [`GpuResident::present`].
    pub fn create_present_resources(&self, format: wgpu::TextureFormat) -> PresentResources {
        // render.wgsl bindings (all FRAGMENT):
        //   0 params(uniform) 1 species(ro) 2 intensity(ro) 3 species_id(ro)
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("present_bgl"),
                entries: &[
                    present_uniform_entry(0),
                    present_storage_entry(1),
                    present_storage_entry(2),
                    present_storage_entry(3),
                ],
            });

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("render"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "../shaders/render.wgsl"
                ))),
            });

        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("present_pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "vs_main",
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            });

        PresentResources { pipeline, bgl }
    }

    /// Record and submit one full-screen present pass that draws the finished
    /// trail field (the `src` side after [`step`]) into `target_view`.
    ///
    /// Does **not** acquire or present a surface frame: the caller owns the
    /// surface, gets the texture view, and calls `frame.present()` itself. The
    /// bindings mirror [`GpuResident::create_present_resources`]: `1` the
    /// species records, `2`/`3` the current (`src`) intensity and species-owner
    /// buffers.
    pub fn present(&self, pr: &PresentResources, target_view: &wgpu::TextureView) {
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_bg"),
            layout: &pr.bgl,
            entries: &[
                bind(0, &self.params),
                bind(1, &self.species_params),
                bind(2, &self.intensity[self.src]),
                bind(3, &self.species_map[self.src]),
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("present_encoder"),
            });
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&pr.pipeline);
            rp.set_bind_group(0, &bg, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Build all resident buffers and pipelines on an already-created
    /// device/queue. Factored out of [`GpuSimulation::create`] so the device
    /// acquisition and the (synchronous) resource construction are separable.
    fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_limits: &wgpu::Limits,
        cfg: &Settings,
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<Self, GpuInitError> {
        // --- Backend-max clamp (R4.4, R4.5) ---------------------------------
        // The storage-buffer binding limit caps how many agents fit in the
        // agent buffer (16 bytes each). Derive a total-agents ceiling from it,
        // then clamp the configured counts (logging each clamp).
        let buffer_limit = adapter_limits.max_storage_buffer_binding_size as u64;
        let buffer_cap = (buffer_limit / AGENT_SIZE).min(u32::MAX as u64) as u32;
        let max_total_agents = ranges::TOTAL_AGENTS.1.min(buffer_cap);
        let limits = BackendLimits {
            max_total_agents,
            max_per_species_agents: ranges::TOTAL_AGENTS.1,
            max_resolution_scale: 1.0,
        };
        let (clamped_cfg, _records) =
            crate::settings::clamp_to_backend_max(cfg.clone(), limits);

        let species_count = clamped_cfg.species.len() as u32;
        let total_agents: u64 = clamped_cfg
            .species
            .iter()
            .map(|s| s.agent_count as u64)
            .sum();
        // Guarantee at least one cell/agent of backing so buffer sizes are
        // never zero (wgpu rejects zero-sized buffers).
        let total_agents = total_agents.max(1);
        let cell_count = (width as u64 * height as u64).max(1);

        // --- Storage + uniform buffers (allocated once, resident) -----------
        let agents = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agents"),
            size: total_agents * AGENT_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Both trail buffers alternate src/dst roles across frames and are the
        // source and destination of the per-frame field copy, so each needs
        // STORAGE | COPY_SRC | COPY_DST.
        let trail_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let make_intensity = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cell_count * 4,
                usage: trail_usage,
                mapped_at_creation: false,
            })
        };
        let make_species_map = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cell_count * 4,
                usage: trail_usage,
                mapped_at_creation: false,
            })
        };
        let intensity = [make_intensity("intensity_a"), make_intensity("intensity_b")];
        let species_map = [
            make_species_map("species_map_a"),
            make_species_map("species_map_b"),
        ];

        let species_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("species_params"),
            size: (species_count.max(1) as u64) * SPECIES_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Upload species params and seeded agents -----------------------
        queue.write_buffer(&species_params, 0, &pack_species(&clamped_cfg.species));
        queue.write_buffer(
            &agents,
            0,
            &seed_agents(&clamped_cfg, width, height, total_agents as u32, seed),
        );

        // --- Shader modules -------------------------------------------------
        let agent_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("agent_update"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/agent_update.wgsl"
            ))),
        });
        let decay_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("decay_diffuse"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/decay_diffuse.wgsl"
            ))),
        });

        // --- Bind-group layouts ---------------------------------------------
        // agent_update bindings (see shaders/agent_update.wgsl header):
        //   0 params(uniform) 1 species(ro) 2 agents(rw)
        //   3 intensity_src(ro) 4 intensity_dst(rw) 5 species_dst(rw)
        let agent_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });

        // decay_diffuse bindings (see shaders/decay_diffuse.wgsl header):
        //   0 params(uniform) 1 species(ro) 2 intensity_src(ro)
        //   3 intensity_dst(rw) 4 species_src(ro) 5 species_dst(rw)
        let decay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("decay_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });

        // --- Compute pipelines ----------------------------------------------
        let agent_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("agent_pl"),
            bind_group_layouts: &[&agent_bgl],
            push_constant_ranges: &[],
        });
        let agent_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("agent_update_pipeline"),
            layout: Some(&agent_layout),
            module: &agent_module,
            entry_point: "agent_update",
        });

        let decay_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("decay_pl"),
            bind_group_layouts: &[&decay_bgl],
            push_constant_ranges: &[],
        });
        let decay_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("decay_diffuse_pipeline"),
            layout: Some(&decay_layout),
            module: &decay_module,
            entry_point: "decay_diffuse",
        });

        Ok(GpuResident {
            device,
            queue,
            agents,
            intensity,
            species_map,
            species_params,
            params,
            agent_pipeline,
            agent_bgl,
            decay_pipeline,
            decay_bgl,
            width,
            height,
            total_agents: total_agents as u32,
            species_count,
            frame: 0,
            src: 0,
        })
    }

    /// One frame of GPU work (R5.1â€“R5.9).
    ///
    /// Ordering mirrors the CPU pipeline and the common.wgsl ping-pong note:
    /// 1. Copy the current (post-previous-frame) field `src -> dst` so the
    ///    additive deposit in `agent_update` accumulates on the live field.
    /// 2. `agent_update`: reads `src` (sense), writes agents, deposits into
    ///    `dst` and stamps `species_dst`.
    /// 3. `decay_diffuse`: reads the post-deposit field (bound as its `*_src`
    ///    from our `dst`) and writes the final field back into our `src`
    ///    buffers, so after the swap `src` holds the finished frame.
    ///
    /// Concretely we keep the convention that at the start of a frame `self.src`
    /// is the live field. We deposit into `dst`, diffuse `dst -> src`, then do
    /// NOT swap (the finished field is back in `src`). This keeps one buffer as
    /// the canonical "current field" across frames while still exercising both
    /// allocations as true ping-pong scratch â€” see the binding wiring below.
    fn step(&mut self, dt: f32) {
        let dst = self.src ^ 1;

        // Update the Params uniform for this frame (dt + frame + counts).
        self.queue
            .write_buffer(&self.params, 0, &pack_params(self.width, self.height, dt, self.frame, self.species_count, self.total_agents));

        // --- Bind groups for this frame's src/dst assignment ---------------
        // agent_update: src = read field, dst = deposit target.
        let agent_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("agent_bg"),
            layout: &self.agent_bgl,
            entries: &[
                bind(0, &self.params),
                bind(1, &self.species_params),
                bind(2, &self.agents),
                bind(3, &self.intensity[self.src]),
                bind(4, &self.intensity[dst]),
                bind(5, &self.species_map[dst]),
            ],
        });

        // decay_diffuse: its *_src = the post-deposit field (our dst),
        // its *_dst = the final field (written back into our src).
        let decay_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("decay_bg"),
            layout: &self.decay_bgl,
            entries: &[
                bind(0, &self.params),
                bind(1, &self.species_params),
                bind(2, &self.intensity[dst]),
                bind(3, &self.intensity[self.src]),
                bind(4, &self.species_map[dst]),
                bind(5, &self.species_map[self.src]),
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        // Seed the deposit target with a copy of the live field so the additive
        // deposit accumulates on top (mirrors the CPU `deposit` onto the live
        // map). The species channel is seeded likewise.
        let bytes = (self.width as u64) * (self.height as u64) * 4;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.intensity[self.src],
                0,
                &self.intensity[dst],
                0,
                bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.species_map[self.src],
                0,
                &self.species_map[dst],
                0,
                bytes,
            );
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("agent_update_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.agent_pipeline);
            cpass.set_bind_group(0, &agent_bg, &[]);
            let groups = div_ceil(self.total_agents, 64);
            cpass.dispatch_workgroups(groups.max(1), 1, 1);
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("decay_diffuse_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.decay_pipeline);
            cpass.set_bind_group(0, &decay_bg, &[]);
            let gx = div_ceil(self.width, 8).max(1);
            let gy = div_ceil(self.height, 8).max(1);
            cpass.dispatch_workgroups(gx, gy, 1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        // The finished field is back in `self.src` (decay wrote into it), so the
        // canonical "current field" index is unchanged; `dst` served as scratch.
        self.frame = self.frame.wrapping_add(1);
    }
}

/// Integer ceil-division `ceil(a / b)` for workgroup counts. `b` is a nonzero
/// constant at every call site.
#[inline]
fn div_ceil(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

/// A read-only or read-write storage-buffer bind-group-layout entry for the
/// compute stages. `read_only` picks between `read` and `read_write`.
fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A uniform-buffer bind-group-layout entry (the Params block) for compute.
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A read-only storage-buffer bind-group-layout entry visible to the FRAGMENT
/// stage (the present pass reads the final field; see `shaders/render.wgsl`).
fn present_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A uniform-buffer bind-group-layout entry (the Params block) visible to the
/// FRAGMENT stage for the present pass.
fn present_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A whole-buffer bind-group entry.
fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Translate a `wgpu::SurfaceError` into the backend-agnostic
/// [`SurfaceError`] the display manager drives recovery from (R11.2â€“R11.4).
///
/// Provided here for the display/render layer (task 13) to use once a surface
/// is wired; the headless `render` has no surface and so never calls it.
pub fn map_surface_error(err: wgpu::SurfaceError) -> SurfaceError {
    match err {
        wgpu::SurfaceError::Lost => SurfaceError::Lost,
        wgpu::SurfaceError::Outdated => SurfaceError::Outdated,
        wgpu::SurfaceError::OutOfMemory => SurfaceError::OutOfMemory,
        wgpu::SurfaceError::Timeout => SurfaceError::Timeout,
    }
}

/// Pack the validated species into the flat 48-byte scalar layout the WGSL
/// expects (move_speed, turn_speed, sensor_angle, sensor_distance: f32,
/// sensor_size: u32, trail_deposit_weight, trail_decay_rate, trail_diffuse_rate:
/// f32, color_r/g/b: f32, agent_count: u32). Little-endian, no `bytemuck`.
fn pack_species(species: &[crate::settings::Species]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(species.len() * SPECIES_SIZE as usize);
    for s in species {
        buf.extend_from_slice(&s.move_speed.to_le_bytes());
        buf.extend_from_slice(&s.turn_speed.to_le_bytes());
        buf.extend_from_slice(&s.sensor_angle.to_le_bytes());
        buf.extend_from_slice(&s.sensor_distance.to_le_bytes());
        buf.extend_from_slice(&s.sensor_size.to_le_bytes());
        buf.extend_from_slice(&s.trail_deposit_weight.to_le_bytes());
        buf.extend_from_slice(&s.trail_decay_rate.to_le_bytes());
        buf.extend_from_slice(&s.trail_diffuse_rate.to_le_bytes());
        buf.extend_from_slice(&s.color[0].to_le_bytes());
        buf.extend_from_slice(&s.color[1].to_le_bytes());
        buf.extend_from_slice(&s.color[2].to_le_bytes());
        buf.extend_from_slice(&s.agent_count.to_le_bytes());
    }
    buf
}

/// Pack the `Params` uniform in the flat scalar order the WGSL declares:
/// width, height, dt, frame, species_count, agent_count, _pad0, _pad1.
/// Little-endian, no `bytemuck`.
fn pack_params(
    width: u32,
    height: u32,
    dt: f32,
    frame: u32,
    species_count: u32,
    agent_count: u32,
) -> [u8; PARAMS_SIZE as usize] {
    let mut buf = [0u8; PARAMS_SIZE as usize];
    buf[0..4].copy_from_slice(&width.to_le_bytes());
    buf[4..8].copy_from_slice(&height.to_le_bytes());
    buf[8..12].copy_from_slice(&dt.to_le_bytes());
    buf[12..16].copy_from_slice(&frame.to_le_bytes());
    buf[16..20].copy_from_slice(&species_count.to_le_bytes());
    buf[20..24].copy_from_slice(&agent_count.to_le_bytes());
    // _pad0, _pad1 stay zero.
    buf
}

/// Build the initial agent buffer contents: `total_agents` records in the
/// `#[repr(C)] Agent` layout (`f32 x, f32 y, f32 heading, u32 species`), packed
/// little-endian. Agents are scattered across `width Ã— height` with headings in
/// `[0, 2Ï€)` using a small deterministic splitmix64 PRNG seeded from `seed`, and
/// assigned to species round-robin-weighted by each species' `agent_count` so
/// the per-species populations match the config (R8.1, R6.5).
fn seed_agents(
    cfg: &Settings,
    width: u32,
    height: u32,
    total_agents: u32,
    seed: u64,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(total_agents as usize * AGENT_SIZE as usize);

    // Per-species target populations (already clamped by the caller).
    let counts: Vec<u32> = cfg.species.iter().map(|s| s.agent_count).collect();
    let species_count = counts.len().max(1) as u32;

    // Deterministic splitmix64 stream from the per-monitor seed (R8.1).
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    let mut next = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    // Uniform f32 in [0, 1) from the top 24 bits of a draw.
    let mut unit = || -> f32 { ((next() >> 40) as f32) / ((1u64 << 24) as f32) };

    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let two_pi = std::f32::consts::TAU;

    // Assign species by walking per-species quotas; any rounding remainder
    // falls to species 0 so exactly `total_agents` records are written.
    let mut remaining = counts.clone();
    let mut next_species = |rng_unit: f32| -> u32 {
        // Prefer the first species with remaining quota; fall back to 0.
        if let Some((idx, slot)) = remaining
            .iter_mut()
            .enumerate()
            .find(|(_, c)| **c > 0)
        {
            *slot -= 1;
            idx as u32
        } else {
            // All quotas exhausted (rounding slack): pick uniformly.
            (rng_unit * species_count as f32) as u32 % species_count
        }
    };

    for _ in 0..total_agents {
        let x = unit() * w;
        let y = unit() * h;
        let heading = unit() * two_pi;
        let sp = next_species(unit());

        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
        buf.extend_from_slice(&heading.to_le_bytes());
        buf.extend_from_slice(&sp.to_le_bytes());
    }

    buf
}
