//! `.scr` entry point.
//!
//! Built for the Windows GUI subsystem so no console window appears when the
//! screen-saver subsystem launches the process (R9.1). The attribute is gated
//! on `not(test)` so the test harness — which needs the console subsystem to
//! print results — still builds and links.
#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

use slime_mold_screensaver::{
    config_dialog, display::DisplayManager, parse_args, runtime, settings, RunMode,
};

/// Parse the command line into a [`RunMode`] and dispatch each mode to its
/// entry point (R1.1–R1.6, R1.10, R9.1–R9.5, R10.1).
///
/// The `.scr` subsystem invokes the process with one of a small set of flags;
/// `parse_args` maps the raw argv to a [`RunMode`] (R9.5) and this `main`
/// routes each variant:
///
/// - [`RunMode::FullScreen`] (`/s`, R1.1): load the validated settings, build
///   the full-screen display manager across monitors (R8), and construct the
///   lifecycle controller that owns the shared exit flag (R8.5). The blocking
///   winit event-loop run — which drives rendering until any input sets the
///   exit flag and then runs the deterministic teardown (R10.1) — is the
///   display layer's runtime concern and is marked below; it cannot start in a
///   headless build/test (no display server), so `main` stops at construction
///   there.
/// - [`RunMode::Preview`] (`/p <hwnd>`, R1.2): load settings and build the
///   preview child-window manager against the host HWND. The preview render
///   loop + `IsWindow` destroy-watcher (R1.9) is the same runtime concern.
/// - [`RunMode::Config`] (`/c`, `/c:<hwnd>`, no args, or unknown flag,
///   R1.3–R1.6): show the config dialog, modal to `parent` when present.
/// - [`RunMode::Exit`] (`/p` with a missing/invalid HWND, R1.10): terminate
///   silently — no render, no dialog, no error.
fn main() {
    // Skip argv[0] (the executable path); the subsystem's flags start at [1].
    let args: Vec<String> = std::env::args().skip(1).collect();

    match parse_args(&args) {
        RunMode::FullScreen => {
            // R1.1/R10.1: load the validated settings and run the full-screen
            // screensaver runtime. The runtime owns its own winit event loop,
            // wgpu surface, CPU simulation, and lifecycle controller, and
            // blocks until any qualifying input (key/button press, or cursor
            // movement past the dead-zone after the grace period) sets the exit
            // flag (R1.7/R1.8); it then tears everything down on return.
            //
            // This first version is primary-monitor-only and CPU-backed; the
            // multi-monitor `DisplayManager` path is future work.
            let cfg = settings::load_settings(&settings::default_path());
            runtime::run_fullscreen(&cfg);
        }
        RunMode::Preview(hwnd) => {
            // R1.2: load settings and build the preview child-window manager
            // against the host-supplied HWND, then hand off to the runtime.
            let cfg = settings::load_settings(&settings::default_path());
            let _manager = DisplayManager::launch_preview(&cfg, hwnd);

            // Live preview rendering into the host HWND is not yet implemented;
            // `run_preview` returns immediately (documented no-op) so the `/p`
            // branch does not hang the host settings window (R1.9 future work).
            runtime::run_preview(&cfg, hwnd);
            let _ = &_manager;
        }
        RunMode::Config(parent) => {
            // R1.3–R1.6: show the config dialog, modal to `parent` when a valid
            // parent HWND was supplied (`/c:<hwnd>`), standalone otherwise.
            config_dialog::show_dialog(parent);
        }
        RunMode::Exit => {
            // R1.10: terminate silently — no render, no dialog, no error.
        }
    }
}
