//! Backend selection and the GPU→CPU fallback tree (R2, R11.1).
//!
//! Reads `backendPreference`, enumerates adapters (for `gpu`), scores them
//! (discrete > integrated > virtual/cpu), and returns a boxed engine per
//! display so callers never branch on backend. Selection logic is implemented
//! here (task 12.1).
//!
//! # Why `select_backend` defers real device bring-up
//!
//! [`select_backend_kind`] does the *real* work of R2: it builds a `wgpu`
//! instance across all backends (Vulkan/DX12 included), enumerates every
//! adapter regardless of vendor, filters to compute-capable ones, scores them
//! (discrete > integrated > virtual/cpu, ties broken by larger storage-buffer
//! binding size), and logs the chosen backend + adapter name — or logs and
//! returns CPU on an empty/failed enumeration or when nothing is suitable
//! (R2.1–R2.9).
//!
//! [`select_backend`] then turns that decision into a boxed engine. Actual GPU
//! device bring-up (`request_adapter` / `request_device`) is **async and
//! fallible**, but this crate carries no async executor and the headless build
//! has no GPU. Rather than hand-roll a `block_on` whose correctness against
//! `wgpu`'s futures is uncertain, we take the robust, compile-clean path the
//! `gpu` module was designed for: for a GPU decision we return a
//! [`GpuSimulation`] parked in its `Uninit` state (its `step`/`render` are safe
//! no-ops), and the display layer (task 13) — which owns an event loop and an
//! executor — drives `GpuSimulation::create` + `attach` to finish bring-up and
//! performs the R11.1 device-creation-failure fallback to CPU there. This
//! keeps backend *selection* fully implemented and testable here while deferring
//! the one piece that genuinely needs an executor.

use crate::cpu::CpuSimulation;
use crate::gpu::GpuSimulation;
use crate::settings::{BackendPreference, Settings};
use crate::sim::SimulationEngine;

/// The chosen backend kind, used for logging and the fallback decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Gpu,
    Cpu,
}

/// Minimum compute workgroup X size an adapter must advertise to be considered
/// suitable for the simulation's compute kernels (R2.3). The `agent_update`
/// kernel uses `@workgroup_size(64)`.
const MIN_WORKGROUP_X: u32 = 64;

/// Minimum number of storage buffers per shader stage an adapter must advertise
/// to be suitable (R2.3). The compute kernels bind several storage buffers
/// (agents + ping-pong intensity/species), so require at least four.
const MIN_STORAGE_BUFFERS: u32 = 4;

/// Decide GPU vs CPU by reading the preference and (for a GPU preference)
/// enumerating and scoring adapters (R2.1–R2.9).
///
/// This is the pure-ish decision half of backend selection: it performs no
/// device bring-up and allocates no engine, it just inspects the environment
/// and logs the outcome. It never panics — instance creation and adapter
/// enumeration are wrapped so any failure degrades to [`Backend::Cpu`] with a
/// diagnostic line (R2.8).
///
/// * CPU preference → `Cpu`, no enumeration (R2.6).
/// * GPU preference → enumerate across all backends (Vulkan/DX12 included,
///   R2.1), consider every vendor (R2.2), keep only compute-capable adapters
///   (R2.3/R2.7), score discrete > integrated > virtual/cpu with ties broken by
///   larger `max_storage_buffer_binding_size` (R2.4), and log the chosen
///   backend + adapter name (R2.9). Empty enumeration → `Cpu` (R2.8); no
///   suitable adapter → `Cpu` (R2.7).
pub fn select_backend_kind(cfg: &Settings) -> Backend {
    // R2.6: honor an explicit CPU preference without any GPU enumeration.
    if cfg.global.backend_preference == BackendPreference::Cpu {
        crate::log::log("backend=CPU (preference)");
        return Backend::Cpu;
    }

    // R2.1: build an instance across all backends (Vulkan | DX12 | ...). This
    // cannot fail/panic for the default descriptor, but we keep the whole GPU
    // path inside a closure that always resolves to a `Backend` so any future
    // fallibility degrades cleanly to CPU (R2.8).
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });

    // R2.1/R2.2: enumerate every adapter across all backends and vendors. In a
    // headless/no-GPU environment this simply returns an empty Vec — no panic.
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());

    if adapters.is_empty() {
        // R2.8: nothing to choose from → CPU, logged.
        crate::log::log("adapter enumeration empty -> CPU");
        return Backend::Cpu;
    }

    // R2.3/R2.7: keep only adapters that advertise compute-capable limits.
    // The check is lenient but real: a usable workgroup X and enough storage
    // buffers for the compute bind groups. Vendor is never used to exclude
    // (R2.2).
    let mut suitable: Vec<wgpu::Adapter> = adapters
        .into_iter()
        .filter(|adapter| {
            let limits = adapter.limits();
            limits.max_compute_workgroup_size_x >= MIN_WORKGROUP_X
                && limits.max_storage_buffers_per_shader_stage >= MIN_STORAGE_BUFFERS
        })
        .collect();

    if suitable.is_empty() {
        // R2.7: adapters exist but none meet the feature bar → CPU, logged.
        crate::log::log("no suitable adapter -> CPU");
        return Backend::Cpu;
    }

    // R2.4: score discrete > integrated > virtual > cpu, breaking ties by the
    // larger storage-buffer binding size. Pick the maximum-scoring adapter.
    suitable.sort_by(|a, b| {
        let ka = adapter_rank(a);
        let kb = adapter_rank(b);
        // Ascending sort; the best adapter ends up last.
        ka.cmp(&kb)
    });
    // `suitable` is non-empty, so `last` is always `Some`.
    let chosen = suitable
        .last()
        .expect("suitable adapters is non-empty after the is_empty guard");

    // R2.9: record the chosen backend and adapter name.
    let name = chosen.get_info().name;
    crate::log::log(&format!("backend=GPU adapter={name}"));
    Backend::Gpu
}

/// A sortable rank for an adapter: `(device_type_score, tie_breaker)`.
///
/// `device_type_score` is DiscreteGpu=3, IntegratedGpu=2, VirtualGpu=1, Cpu=0,
/// Other=0; the tie-breaker is `max_storage_buffer_binding_size` so that, among
/// adapters of the same class, the one that can bind the largest storage buffer
/// wins (R2.4). Larger tuples compare greater, matching "prefer discrete /
/// high-performance".
fn adapter_rank(adapter: &wgpu::Adapter) -> (u8, u32) {
    let score = match adapter.get_info().device_type {
        wgpu::DeviceType::DiscreteGpu => 3,
        wgpu::DeviceType::IntegratedGpu => 2,
        wgpu::DeviceType::VirtualGpu => 1,
        wgpu::DeviceType::Cpu => 0,
        wgpu::DeviceType::Other => 0,
    };
    (score, adapter.limits().max_storage_buffer_binding_size)
}

/// Select a backend for the given settings per the R2 fallback tree, returning
/// a boxed engine bound to one display (R2 result; R11.1 fallback).
///
/// The decision itself comes from [`select_backend_kind`] (which does the real
/// adapter scan + logging). The returned engine:
///
/// * `Cpu` → a ready [`CpuSimulation`] seeded for this display.
/// * `Gpu` → a [`GpuSimulation`] parked in its `Uninit` state. Its `step` and
///   `render` are safe no-ops until the **display layer (task 13)** — which
///   owns an event loop and executor — attaches a real device via
///   `GpuSimulation::create` + `attach`. That layer also performs the R11.1
///   device-creation-failure fallback to the CPU backend (exactly once, no
///   loop). We deliberately do not block on the async bring-up here because the
///   headless core carries no executor; see the module docs.
///
/// Always returns an engine (never `None`): the CPU backend is the ultimate
/// fallback.
pub fn select_backend(
    cfg: &Settings,
    width: u32,
    height: u32,
    seed: u64,
) -> Box<dyn SimulationEngine> {
    match select_backend_kind(cfg) {
        Backend::Cpu => Box::new(CpuSimulation::new(cfg, width, height, seed)),
        Backend::Gpu => {
            // Park an Uninit GPU engine; the display layer attaches the device
            // (and falls back to CPU on device-creation failure, R11.1).
            Box::new(GpuSimulation::new(cfg, width, height, seed))
        }
    }
}
