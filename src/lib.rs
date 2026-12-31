//! Slime Mold Screen Saver — library root.
//!
//! The crate is split into a backend-agnostic headless core (argument parsing,
//! settings, pure simulation math, the `SimulationEngine` contract) and a
//! platform layer (wgpu/winit windows, the Win32 preview window and config
//! dialog). Keeping the core in a library target lets the unit and property
//! tests exercise it with no GPU or display, per the design's Testing Strategy.
//!
//! Module layout mirrors the design's component breakdown:
//! - [`entry`]        — command-line parsing into a [`RunMode`].
//! - [`settings`]     — settings schema, defaults, and the validating loader.
//! - [`backend`]      — adapter selection and the GPU→CPU fallback tree.
//! - [`sim`]          — the simulation core: the engine trait, pure math, and
//!   the [`sim::Agent`] / trail-map data models.
//! - [`gpu`]          — the wgpu (WGSL) backend.
//! - [`cpu`]          — the rayon CPU backend.
//! - [`renderer`]     — maps a trail map to a colored frame.
//! - [`display`]      — the winit window/display manager.
//! - [`runtime`]      — the full-screen/preview winit event-loop runtime.
//! - [`lifecycle`]    — the input/lifecycle controller and unified teardown.
//! - [`log`]          — the non-fatal diagnostic logger.
//! - [`config_dialog`]— the settings config dialog.

pub mod backend;
pub mod config_dialog;
pub mod cpu;
pub mod display;
pub mod entry;
pub mod gpu;
pub mod lifecycle;
pub mod log;
pub mod renderer;
pub mod rotation;
pub mod runtime;
pub mod settings;
pub mod sim;

// Re-export the most commonly used public types at the crate root so callers
// (and later tasks) can refer to them without the full module path.
pub use entry::{parse_args, parse_hwnd, RunMode};
pub use settings::{load_settings, Settings};
pub use sim::{Agent, RenderTarget, SimulationEngine, SurfaceError};
