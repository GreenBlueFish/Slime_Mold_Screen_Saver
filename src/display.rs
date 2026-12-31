//! Window/display manager (R1.1–R1.2, R8).
//!
//! Uses winit to create full-screen-per-monitor windows, the preview child
//! window (via a raw window handle), and solid-black blanking surfaces, and
//! drives surface-loss recovery.
//!
//! # What lands in this task (13.1) vs. later
//!
//! This task implements the **pure, unit-testable core** of the display layer:
//! the per-monitor *decision logic* ([`plan_displays`]) that maps a monitor
//! list and a [`MonitorMode`] to a plan describing which monitors
//! simulate (and with which distinct seed) and which stay blank (R8.1, R8.2,
//! R8.4), plus the [`DisplayManager`] shell that holds the computed plan.
//!
//! The actual windowing — building a winit `EventLoop`, enumerating
//! `available_monitors()`, creating one borderless full-screen window + wgpu
//! surface + engine ([`crate::backend::select_backend`]) + renderer per
//! simulating monitor and a black-clear surface per blank monitor — runs only
//! at runtime and cannot execute headlessly (winit needs a display server and
//! `EventLoop::new()` fails without one). That wiring is driven by the
//! lifecycle controller (task 14) and assembled by the `main` entry point
//! (task 17); it deliberately lives behind a runtime method so the crate (and
//! these tests) compile and run with no display. Accordingly this module keeps
//! no winit/raw-window-handle imports yet — they are added with the runtime
//! windowing in task 17/14 — which also avoids unused-import warnings.
//!
//! # What lands in task 13.2 (preview child window)
//!
//! The preview path (`/p <hwnd>`, R1.2) renders into the host-supplied Win32
//! child window. This task implements the **pure, testable** core: the
//! preview render-size helper ([`preview_dimensions`]), the [`PreviewHandle`]
//! wrapper carrying the raw HWND + client dimensions, and the headless-safe
//! [`DisplayManager::launch_preview`] that records the preview intent without
//! touching wgpu or Win32 at construction.
//!
//! The real preview surface — wrapping the raw HWND in a
//! `raw_window_handle::Win32WindowHandle` and creating a `wgpu::Surface`
//! against it (via `Surface::create_surface_unsafe`) at the client-area size,
//! seeding the sim at small scale (R9.4), then polling `IsWindow(hwnd)` to
//! terminate when the host destroys the preview window (R1.9) — runs only at
//! runtime on Windows and is driven by the lifecycle controller (task 14) /
//! `main` wiring (task 17). The `IsWindow` destroy-watcher lives in the
//! [`preview_window_alive`] function, gated behind `cfg(windows)` **and** the
//! `win32-ui` feature (see its docs).

use crate::entry::Hwnd;
use crate::settings::{MonitorMode, Settings};
use crate::sim::SurfaceError;

/// A multiplier applied to a monitor id when deriving its per-monitor RNG seed
/// so adjacent monitors get well-separated seeds (R8.1). Chosen as an odd
/// 64-bit constant (the golden-ratio / SplitMix64 increment) so
/// `base_seed.wrapping_add(id * SEED_STRIDE)` is injective in `id` and spreads
/// seeds across the whole 64-bit range rather than clustering them.
const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

/// Describes one physical monitor the display manager may target. Produced at
/// runtime from winit's `available_monitors()` / `primary_monitor()`, and used
/// directly (and constructed by hand) in tests so the planning logic needs no
/// display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorInfo {
    /// Stable index of this monitor within the enumerated list. Also seeds the
    /// per-monitor RNG derivation so each monitor starts differently (R8.1).
    pub id: usize,
    /// Monitor width in physical pixels.
    pub width: u32,
    /// Monitor height in physical pixels.
    pub height: u32,
    /// Whether this is the OS primary monitor (the only simulating monitor in
    /// `PrimaryOnly` mode with multiple displays, R8.2).
    pub is_primary: bool,
}

/// What a single monitor should do in the computed plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayRole {
    /// Run the simulation on this monitor, seeded with `seed` so each
    /// simulating monitor starts from a distinct state (R8.1, R8.4).
    Simulate { seed: u64 },
    /// Show a solid-black blanking surface (non-primary monitors in
    /// `PrimaryOnly` mode, R8.2).
    Blank,
}

/// One monitor paired with the role the plan assigned it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedDisplay {
    pub monitor: MonitorInfo,
    pub role: DisplayRole,
}

/// Derive a deterministic, per-monitor RNG seed from the base seed and the
/// monitor id so distinct monitors get distinct starts (R8.1).
///
/// `base_seed.wrapping_add(id * SEED_STRIDE)` is injective in `id` (for the
/// ids a real machine produces), so two monitors never collide, and the result
/// is fully deterministic for a given `(base_seed, id)`.
fn seed_for_monitor(base_seed: u64, id: usize) -> u64 {
    base_seed.wrapping_add((id as u64).wrapping_mul(SEED_STRIDE))
}

/// Decide, purely, which monitors simulate (and with which seed) and which stay
/// blank for the given [`MonitorMode`] (R8.1, R8.2, R8.4).
///
/// Rules:
/// - **Single monitor** (`monitors.len() == 1`): that lone display always
///   simulates, regardless of `mode` (R8.4).
/// - **`PerMonitor`** with more than one monitor: every monitor simulates, each
///   with a distinct seed derived from `base_seed` and its id (R8.1).
/// - **`PrimaryOnly`** with more than one monitor: the primary monitor
///   simulates; every non-primary monitor is blanked (R8.2).
///
/// The output preserves input order so the caller can zip it back against the
/// enumerated monitor list. An empty input yields an empty plan.
pub fn plan_displays(
    monitors: &[MonitorInfo],
    mode: MonitorMode,
    base_seed: u64,
) -> Vec<PlannedDisplay> {
    // Single display: always simulate, whatever the mode says (R8.4).
    if monitors.len() == 1 {
        let m = monitors[0];
        return vec![PlannedDisplay {
            monitor: m,
            role: DisplayRole::Simulate {
                seed: seed_for_monitor(base_seed, m.id),
            },
        }];
    }

    monitors
        .iter()
        .map(|&m| {
            let role = match mode {
                // Every monitor simulates with its own distinct seed (R8.1).
                MonitorMode::PerMonitor => DisplayRole::Simulate {
                    seed: seed_for_monitor(base_seed, m.id),
                },
                // Only the primary simulates; the rest are blanked (R8.2).
                MonitorMode::PrimaryOnly => {
                    if m.is_primary {
                        DisplayRole::Simulate {
                            seed: seed_for_monitor(base_seed, m.id),
                        }
                    } else {
                        DisplayRole::Blank
                    }
                }
            };
            PlannedDisplay { monitor: m, role }
        })
        .collect()
}

/// Compute the render size for the preview child window from its reported
/// client-area dimensions (R1.2, R9.4).
///
/// The host screen-saver subsystem hands us the preview control's client-area
/// width/height. We render at the full client size so the preview fills the
/// control, but we clamp each dimension to a minimum of `1` so a momentarily
/// zero-sized client (common while the host is still laying the dialog out)
/// can never produce a zero-sized surface/trail buffer (which would make wgpu
/// texture creation fail). The design calls for seeding "at small scale"
/// (R9.4); the preview control is itself tiny, so the full (clamped) client
/// size already is the small scale — no extra downscale is applied here.
///
/// Pure and display-free, so it is directly unit-testable.
pub fn preview_dimensions(client_width: u32, client_height: u32) -> (u32, u32) {
    (client_width.max(1), client_height.max(1))
}

/// A recorded preview-window intent: the raw host HWND plus the preview
/// control's client dimensions.
///
/// Carries everything the runtime preview surface needs without owning any
/// wgpu/Win32 resource, so it can be constructed and inspected headlessly. At
/// runtime (task 14/17, Windows only) the stored `hwnd` is wrapped in a
/// `raw_window_handle::Win32WindowHandle` to create a `wgpu::Surface`, sized
/// via [`preview_dimensions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewHandle {
    /// The raw Win32 child-window handle supplied on the `/p <hwnd>` command
    /// line (always non-zero; a zero handle is rejected before this is built).
    pub hwnd: Hwnd,
    /// Preview render width in pixels (client width, clamped to >= 1).
    pub width: u32,
    /// Preview render height in pixels (client height, clamped to >= 1).
    pub height: u32,
}

impl PreviewHandle {
    /// Build a preview handle from the raw HWND and reported client dimensions,
    /// clamping the dimensions via [`preview_dimensions`] so they are never
    /// zero.
    pub fn new(hwnd: Hwnd, width: u32, height: u32) -> Self {
        let (width, height) = preview_dimensions(width, height);
        PreviewHandle {
            hwnd,
            width,
            height,
        }
    }
}

/// Report whether the preview window identified by `hwnd` still exists, so the
/// runtime preview loop can terminate when the host destroys it (R1.9).
///
/// # Gating
///
/// The real check calls `IsWindow` from the `windows` crate, but that crate is
/// a Windows-only dependency **and** is pulled in only under the `win32-ui`
/// feature (off by default). This variant is therefore compiled only when both
/// `cfg(windows)` and `feature = "win32-ui"` hold; otherwise the fallback below
/// is used so the default / non-Windows build still compiles.
#[cfg(all(windows, feature = "win32-ui"))]
pub fn preview_window_alive(hwnd: Hwnd) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::IsWindow;

    // SAFETY: `IsWindow` merely tests whether `hwnd` names a live window and
    // never dereferences it, so passing an arbitrary (possibly stale) handle
    // is sound — a destroyed handle simply reports `false`.
    unsafe { IsWindow(HWND(hwnd as _)).as_bool() }
}

/// Fallback destroy-watcher for the default (feature-off) and non-Windows
/// builds, where the `windows` crate / `IsWindow` are unavailable.
///
/// Returns `true` (the window is assumed alive) so the watcher is a no-op that
/// never *falsely* terminates the preview; the real liveness check is wired in
/// only under `cfg(all(windows, feature = "win32-ui"))`.
#[cfg(not(all(windows, feature = "win32-ui")))]
pub fn preview_window_alive(_hwnd: Hwnd) -> bool {
    true
}

/// Report whether a role is the solid-black blanking surface rather than a
/// live simulation. A small convenience over `matches!(role, DisplayRole::Blank)`
/// used by the fallback planner and its tests (R8.2, R8.3).
pub fn is_blank(role: DisplayRole) -> bool {
    matches!(role, DisplayRole::Blank)
}

/// Transform an initial display plan into the graceful-fallback plan to apply
/// when per-monitor initialization failed on one or more displays (R8.3).
///
/// # The decision this encodes
///
/// The *actual* per-display initialization — creating each monitor's winit
/// window + wgpu surface + [`crate::backend::select_backend`] engine + renderer
/// and detecting that one of those steps failed — happens only at runtime in
/// the windowing layer (task 14/17); it cannot run headlessly. This function is
/// the **pure decision** that layer applies once it knows which displays failed:
/// given the plan it originally computed (via [`plan_displays`]) and the ids of
/// the displays whose init failed, it produces the plan the layer should fall
/// back to. Keeping it pure means the fallback rule is unit-tested here with no
/// display server.
///
/// # Rules (R8.3)
///
/// - **No failures** (`failed_ids` empty): the original plan is returned
///   unchanged (cloned). With nothing to recover from, the per-monitor /
///   primary-only plan stands exactly as [`plan_displays`] computed it
///   (R8.1/R8.2 as originally planned).
/// - **Any failure**: fall back to *primary-only* — **exactly** the primary
///   monitor simulates and **every** other monitor is blanked, regardless of
///   the roles the original plan assigned. The primary is the monitor flagged
///   `is_primary`; if none is flagged (shouldn't happen on a real machine) the
///   lowest-`id` monitor is used as the de-facto primary so the simulation
///   always survives on exactly one display.
///
/// # Seed determinism
///
/// The surviving primary keeps its original `Simulate` seed if it already had
/// one; otherwise (it was `Blank` in the original plan) a deterministic seed is
/// derived from its monitor id through the same [`SEED_STRIDE`] folding
/// [`plan_displays`] uses — with no `base_seed` threaded in here, `base_seed`
/// is taken as `0`, which still yields a stable, monitor-id-specific seed. The
/// result is fully deterministic for a given `(plan, failed_ids)`.
///
/// Input order is preserved so the caller can zip the fallback plan back
/// against its monitor/window list.
///
/// # Logging (R8.3)
///
/// Every failed id is logged with the fallback reason, and a single summary
/// line names the surviving primary, so the diagnostic log records both which
/// displays failed and what the screen saver fell back to. Logging is
/// best-effort (see [`crate::log::log`]); this function never terminates for a
/// fallback — it just returns the recovered plan and the caller keeps running.
pub fn apply_init_fallback(plan: &[PlannedDisplay], failed_ids: &[usize]) -> Vec<PlannedDisplay> {
    // No failures: nothing to recover from, hand back the plan as-is (R8.3
    // does not apply; R8.1/R8.2 stand).
    if failed_ids.is_empty() {
        return plan.to_vec();
    }

    // Record each failed display + the fallback reason (R8.3).
    for id in failed_ids {
        crate::log::log(&format!(
            "display {id} failed to initialize; falling back to primary-only"
        ));
    }

    // Pick the surviving primary: the monitor flagged primary, else the
    // lowest-id monitor as a robust de-facto primary (shouldn't be needed on a
    // real machine, but keeps exactly one display simulating).
    let primary_id = plan
        .iter()
        .find(|p| p.monitor.is_primary)
        .map(|p| p.monitor.id)
        .or_else(|| plan.iter().map(|p| p.monitor.id).min());

    // Degenerate: an empty plan has no primary to keep — return it unchanged.
    let Some(primary_id) = primary_id else {
        return Vec::new();
    };

    // Preserve the surviving primary's existing seed if it was already
    // simulating; otherwise derive one deterministically from its id the same
    // way plan_displays does (base_seed = 0 with no base threaded in).
    let primary_seed = plan
        .iter()
        .find(|p| p.monitor.id == primary_id)
        .and_then(|p| match p.role {
            DisplayRole::Simulate { seed } => Some(seed),
            DisplayRole::Blank => None,
        })
        .unwrap_or_else(|| seed_for_monitor(0, primary_id));

    crate::log::log(&format!(
        "fallback plan: simulating primary display {primary_id}, blanking all others"
    ));

    // Exactly the primary simulates (with the preserved/derived seed); every
    // other display is blanked. Input order is preserved.
    plan.iter()
        .map(|&p| {
            let role = if p.monitor.id == primary_id {
                DisplayRole::Simulate { seed: primary_seed }
            } else {
                DisplayRole::Blank
            };
            PlannedDisplay {
                monitor: p.monitor,
                role,
            }
        })
        .collect()
}

/// Owns the computed display plan and, at runtime, every per-display
/// window/surface/engine/renderer instance plus the shared teardown.
///
/// In this task the manager holds the display plan computed from settings;
/// the live winit windows and wgpu surfaces are created when the runtime
/// windowing method runs under the lifecycle controller (task 14) / `main`
/// wiring (task 17). Keeping construction headless-safe means the plan can be
/// computed and inspected with no display server present.
pub struct DisplayManager {
    /// The per-monitor plan driving window/surface creation at runtime. Empty
    /// until a monitor list is available (i.e. when there is no display, as in
    /// tests, it stays empty rather than panicking).
    plan: Vec<PlannedDisplay>,
    /// The preview-window intent, present only when the manager was built for
    /// the `/p <hwnd>` path with a valid (non-zero) handle. `None` for the
    /// full-screen path and for a rejected (zero) preview handle.
    preview: Option<PreviewHandle>,
}

impl DisplayManager {
    /// Launch full-screen instances across monitors per `monitorMode` (R8.1,
    /// R8.2, R8.4).
    ///
    /// Headless-safe construction: this computes and stores the display plan
    /// without spinning up a winit `EventLoop` (which fails with no display
    /// server) so the crate and its tests build and run anywhere. When a
    /// monitor list is available it is obtained at runtime via
    /// [`DisplayManager::plan_from_monitors`]; here, with no event loop yet, the
    /// manager starts with an empty plan.
    ///
    /// The real windowing — enumerating `available_monitors()`, picking the
    /// primary, building one borderless full-screen window + surface + engine
    /// ([`crate::backend::select_backend`], seeded per the plan) + renderer per
    /// simulating monitor and a black-clear surface per blank monitor, then
    /// running the event loop — is driven by the lifecycle controller (task 14)
    /// and assembled by the `main` entry point (task 17).
    pub fn launch_fullscreen(_cfg: &Settings) -> Self {
        // No winit EventLoop here: EventLoop::new() requires a display server
        // and would panic headlessly. The plan is computed from the real
        // monitor list at runtime (task 17/14); until then it is empty.
        DisplayManager {
            plan: Vec::new(),
            preview: None,
        }
    }

    /// Build a [`DisplayManager`] from an already-enumerated monitor list and
    /// settings, computing the plan via [`plan_displays`].
    ///
    /// This is the seam the runtime windowing (task 17/14) calls once it has a
    /// winit `EventLoop` and has converted `available_monitors()` into
    /// [`MonitorInfo`] values (primary flagged via `primary_monitor()`). It is
    /// pure and display-free, so it is directly unit-testable.
    pub fn plan_from_monitors(cfg: &Settings, monitors: &[MonitorInfo], base_seed: u64) -> Self {
        DisplayManager {
            plan: plan_displays(monitors, cfg.global.monitor_mode, base_seed),
            preview: None,
        }
    }

    /// Borrow the computed per-display plan. Empty when constructed with no
    /// monitor list (e.g. headless [`DisplayManager::launch_fullscreen`]).
    pub fn plan(&self) -> &[PlannedDisplay] {
        &self.plan
    }

    /// Launch the preview child window against the given HWND (R1.2, R1.9,
    /// R9.4).
    ///
    /// Headless-safe construction: this only *records* the preview intent (the
    /// HWND plus a default client size, as a [`PreviewHandle`]). It does **not**
    /// create a wgpu surface or spin an event loop here, because surface
    /// creation needs a real GPU + the host window and cannot run in headless
    /// CI.
    ///
    /// The parse layer (`entry::parse_hwnd`) already rejects a zero handle, but
    /// we defensively double-check: a zero `hwnd` yields a manager with **no**
    /// preview intent (`preview == None`) rather than panicking, so a stray
    /// zero can never reach surface creation.
    ///
    /// At runtime on Windows (task 14/17) the stored handle is wrapped in a
    /// `raw_window_handle::Win32WindowHandle` to build a `wgpu::Surface` (via
    /// `Surface::create_surface_unsafe`) at the preview client size (see
    /// [`preview_dimensions`]), the sim is seeded at small scale (R9.4), and
    /// [`preview_window_alive`] is polled so the preview terminates when the
    /// host destroys its window (R1.9). The actual client dimensions are
    /// queried from the host window at that point; until then a minimal
    /// non-zero default is stored.
    pub fn launch_preview(_cfg: &Settings, hwnd: Hwnd) -> Self {
        // Defensive: reject a zero handle (the parse layer already does, R1.10)
        // so it can never reach runtime surface creation.
        let preview = if hwnd == 0 {
            None
        } else {
            // The real client size is queried from the host window at runtime;
            // store a minimal non-zero default here so the recorded intent is
            // always surface-safe.
            Some(PreviewHandle::new(hwnd, 1, 1))
        };
        DisplayManager {
            plan: Vec::new(),
            preview,
        }
    }

    /// Borrow the recorded preview intent, if the manager was built for the
    /// `/p <hwnd>` path with a valid handle. `None` for the full-screen path
    /// and for a rejected (zero) preview handle.
    pub fn preview(&self) -> Option<&PreviewHandle> {
        self.preview.as_ref()
    }
}

/// The maximum number of surface-recreation attempts a lost display gets
/// before the display manager gives up on it and terminates that display only
/// (R11.2, R11.4). After this many consecutive failed recreations the affected
/// display is torn down while the others keep running.
pub const MAX_SURFACE_RECREATE_ATTEMPTS: u32 = 3;

/// The per-attempt time budget, in milliseconds, for a single surface
/// recreation (R11.2). Each real recreation the runtime windowing layer
/// performs must complete within this budget; the pure policy below counts
/// attempts, while the runtime enforces the 2 s wall-clock budget per attempt.
pub const SURFACE_RECREATE_TIMEOUT_MS: u64 = 2000;

/// The decision [`SurfaceRecovery::on_surface_error`] hands back to the runtime
/// windowing layer after a surface error, encoding the surface-loss recovery
/// policy (R11.2–R11.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryOutcome {
    /// A transient error that does not require surface recreation (e.g.
    /// [`SurfaceError::Timeout`], which can be handled by simply reconfiguring
    /// / retrying on the next frame). Keep the display running and consume no
    /// recreation attempt.
    Continue,
    /// The surface was recreated successfully on attempt `attempt` (1-based).
    /// The runtime resumes rendering on that display and the event was logged
    /// (R11.3).
    Recovered { attempt: u32 },
    /// Every one of [`MAX_SURFACE_RECREATE_ATTEMPTS`] recreation attempts
    /// failed. Terminate **this** display only; all other displays keep running
    /// (R11.4). The failure was logged.
    TerminateDisplay,
}

/// Per-display surface-loss recovery tracker and policy driver (R11.2–R11.4).
///
/// # What this is (and is not)
///
/// This is the **pure, unit-testable recovery policy** — the decision and
/// accounting the runtime windowing layer (task 17) drives when a display's
/// wgpu surface reports an error. The *actual* surface recreation (a wgpu
/// `reconfigure` / surface rebuild against the live window, bounded to
/// [`SURFACE_RECREATE_TIMEOUT_MS`] per attempt) is a runtime operation that
/// cannot run headlessly; the layer supplies it as a closure to
/// [`on_surface_error`](Self::on_surface_error). This type decides whether to
/// attempt recreation at all, drives the up-to-[`MAX_SURFACE_RECREATE_ATTEMPTS`]
/// retry loop, logs the recovered / terminated outcomes, and returns the
/// [`RecoveryOutcome`] the layer acts on.
///
/// # How the runtime uses it (task 17, R11.4)
///
/// The windowing layer holds one [`SurfaceRecovery`] per display and calls
/// [`on_surface_error`](Self::on_surface_error) with the reported
/// [`SurfaceError`] and a closure that performs **one** real surface
/// recreation (returning `Ok(())` on success, `Err(())` on failure, within the
/// 2 s per-attempt budget). On [`RecoveryOutcome::Recovered`] it resumes
/// rendering on that display; on [`RecoveryOutcome::Continue`] it just
/// reconfigures next frame; on [`RecoveryOutcome::TerminateDisplay`] it tears
/// down *only* that display's window/surface/engine and leaves every other
/// display simulating (R11.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceRecovery {
    /// How many recreation attempts this tracker has consumed across its
    /// lifetime (incremented once per real `recreate()` call).
    attempts: u32,
    /// The id of the display this tracker guards, used in the diagnostic log
    /// so the records name which display recovered or was terminated.
    display_id: usize,
}

impl SurfaceRecovery {
    /// Build a recovery tracker for the display with the given id, with zero
    /// attempts consumed.
    pub fn new(display_id: usize) -> Self {
        SurfaceRecovery {
            attempts: 0,
            display_id,
        }
    }

    /// The total number of recreation attempts consumed over this tracker's
    /// lifetime.
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    /// The id of the display this tracker guards.
    pub fn display_id(&self) -> usize {
        self.display_id
    }

    /// Drive the surface-loss recovery policy for one surface error and return
    /// the decision the runtime windowing layer should act on (R11.2–R11.4).
    ///
    /// `recreate` is the caller-supplied closure that performs **one** real
    /// surface recreation attempt (the runtime wgpu reconfigure/rebuild),
    /// returning `Ok(())` on success and `Err(())` on failure. Each real
    /// attempt must complete within [`SURFACE_RECREATE_TIMEOUT_MS`] (the
    /// runtime enforces that per-attempt 2 s budget, R11.2); this policy only
    /// counts attempts.
    ///
    /// # Policy
    ///
    /// - **[`SurfaceError::Timeout`]** is treated as transient: acquiring the
    ///   next frame merely timed out and can be retried on the next frame, so
    ///   no recreation is attempted, no attempt is consumed, and
    ///   [`RecoveryOutcome::Continue`] is returned. (Documented choice: a
    ///   timeout does not mean the surface is gone, so recreating it would be
    ///   wasteful.)
    /// - **[`SurfaceError::Lost`]**, **[`SurfaceError::Outdated`]**, and
    ///   **[`SurfaceError::OutOfMemory`]** all mean the surface needs
    ///   recreation. The method calls `recreate()` up to
    ///   [`MAX_SURFACE_RECREATE_ATTEMPTS`] times (each call increments
    ///   `self.attempts`):
    ///   - On the first `Ok(())` it logs `"surface recreated on attempt N"`
    ///     (naming the display) and returns
    ///     [`RecoveryOutcome::Recovered`] with the 1-based attempt number so
    ///     the runtime resumes the simulation on that display (R11.3).
    ///   - If all [`MAX_SURFACE_RECREATE_ATTEMPTS`] attempts fail it logs
    ///     `"surface recreation failed after N attempts; terminating display
    ///     {id}"` and returns [`RecoveryOutcome::TerminateDisplay`] so the
    ///     runtime tears down only this display and the others keep running
    ///     (R11.4).
    ///
    /// Each call handles one distinct loss event with a fresh budget of up to
    /// [`MAX_SURFACE_RECREATE_ATTEMPTS`] recreation attempts.
    pub fn on_surface_error<F: FnMut() -> Result<(), ()>>(
        &mut self,
        err: SurfaceError,
        mut recreate: F,
    ) -> RecoveryOutcome {
        // A timeout is transient: the surface is not gone, so retry next frame
        // without burning a recreation attempt (documented choice, R11.2).
        if matches!(err, SurfaceError::Timeout) {
            return RecoveryOutcome::Continue;
        }

        // Lost / Outdated / OutOfMemory all require recreation. Attempt up to
        // MAX_SURFACE_RECREATE_ATTEMPTS times; the runtime bounds each real
        // attempt to SURFACE_RECREATE_TIMEOUT_MS (R11.2).
        for attempt in 1..=MAX_SURFACE_RECREATE_ATTEMPTS {
            self.attempts = self.attempts.saturating_add(1);
            if recreate().is_ok() {
                crate::log::log(&format!(
                    "display {id}: surface recreated on attempt {attempt}",
                    id = self.display_id,
                ));
                return RecoveryOutcome::Recovered { attempt };
            }
        }

        // All attempts failed: terminate just this display; others keep running
        // (R11.4).
        crate::log::log(&format!(
            "display {id}: surface recreation failed after {max} attempts; terminating display {id}",
            id = self.display_id,
            max = MAX_SURFACE_RECREATE_ATTEMPTS,
        ));
        RecoveryOutcome::TerminateDisplay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a monitor with the given id/primary flag at a fixed 1920×1080.
    fn mon(id: usize, is_primary: bool) -> MonitorInfo {
        MonitorInfo {
            id,
            width: 1920,
            height: 1080,
            is_primary,
        }
    }

    /// Extract the seed from a `Simulate` role, or panic if it is `Blank`.
    fn seed_of(role: DisplayRole) -> u64 {
        match role {
            DisplayRole::Simulate { seed } => seed,
            DisplayRole::Blank => panic!("expected Simulate, got Blank"),
        }
    }

    #[test]
    fn single_monitor_per_monitor_mode_simulates(/* R8.4 */) {
        let monitors = [mon(0, true)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 42);
        assert_eq!(plan.len(), 1);
        assert!(matches!(plan[0].role, DisplayRole::Simulate { .. }));
    }

    #[test]
    fn single_monitor_primary_only_mode_simulates(/* R8.4 */) {
        // Even with a single NON-primary-flagged monitor, a lone display must
        // simulate regardless of mode (R8.4).
        let monitors = [mon(0, false)];
        let plan = plan_displays(&monitors, MonitorMode::PrimaryOnly, 42);
        assert_eq!(plan.len(), 1);
        assert!(matches!(plan[0].role, DisplayRole::Simulate { .. }));
    }

    #[test]
    fn three_monitors_per_monitor_all_simulate_distinct_seeds(/* R8.1 */) {
        let monitors = [mon(0, true), mon(1, false), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 7);
        assert_eq!(plan.len(), 3);
        assert!(plan
            .iter()
            .all(|p| matches!(p.role, DisplayRole::Simulate { .. })));

        // All seeds must be pairwise distinct so each monitor starts differently.
        let seeds: Vec<u64> = plan.iter().map(|p| seed_of(p.role)).collect();
        assert_ne!(seeds[0], seeds[1]);
        assert_ne!(seeds[0], seeds[2]);
        assert_ne!(seeds[1], seeds[2]);
    }

    #[test]
    fn three_monitors_primary_only_blanks_non_primary(/* R8.2 */) {
        // Primary is the middle monitor to prove it is selected by flag, not
        // by position.
        let monitors = [mon(0, false), mon(1, true), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PrimaryOnly, 99);
        assert_eq!(plan.len(), 3);

        assert!(matches!(plan[0].role, DisplayRole::Blank));
        assert!(matches!(plan[1].role, DisplayRole::Simulate { .. }));
        assert!(matches!(plan[2].role, DisplayRole::Blank));

        // Exactly one simulating display, and it is the primary monitor.
        let simulating: Vec<&PlannedDisplay> = plan
            .iter()
            .filter(|p| matches!(p.role, DisplayRole::Simulate { .. }))
            .collect();
        assert_eq!(simulating.len(), 1);
        assert!(simulating[0].monitor.is_primary);
    }

    #[test]
    fn two_monitors_per_monitor_seeds_differ(/* R8.1 */) {
        let monitors = [mon(0, true), mon(1, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 123_456);
        assert_eq!(plan.len(), 2);
        let s0 = seed_of(plan[0].role);
        let s1 = seed_of(plan[1].role);
        assert_ne!(s0, s1, "each monitor must start from a distinct seed");
    }

    #[test]
    fn seeds_are_deterministic_for_same_inputs() {
        let monitors = [mon(0, true), mon(1, false), mon(2, false)];
        let a = plan_displays(&monitors, MonitorMode::PerMonitor, 2024);
        let b = plan_displays(&monitors, MonitorMode::PerMonitor, 2024);
        assert_eq!(a, b, "planning must be deterministic for identical inputs");
    }

    #[test]
    fn empty_monitor_list_yields_empty_plan() {
        let plan = plan_displays(&[], MonitorMode::PerMonitor, 1);
        assert!(plan.is_empty());
    }

    // --- Preview child window (task 13.2) ---------------------------------

    #[test]
    fn preview_dimensions_clamps_zero_to_one(/* R1.2, R9.4 */) {
        // A zero-sized client must never produce a zero-sized buffer.
        assert_eq!(preview_dimensions(0, 0), (1, 1));
        assert_eq!(preview_dimensions(0, 200), (1, 200));
        assert_eq!(preview_dimensions(320, 0), (320, 1));
    }

    #[test]
    fn preview_dimensions_passes_through_normal_sizes() {
        assert_eq!(preview_dimensions(320, 240), (320, 240));
        assert_eq!(preview_dimensions(1, 1), (1, 1));
        assert_eq!(preview_dimensions(1920, 1080), (1920, 1080));
    }

    #[test]
    fn preview_handle_new_clamps_dimensions() {
        let h = PreviewHandle::new(0xABCD, 0, 0);
        assert_eq!(h.hwnd, 0xABCD);
        assert_eq!((h.width, h.height), (1, 1));
    }

    #[test]
    fn launch_preview_zero_hwnd_has_no_intent(/* R1.10 */) {
        let cfg = Settings::default();
        let mgr = DisplayManager::launch_preview(&cfg, 0);
        assert!(mgr.preview().is_none());
        // The preview path never populates the full-screen plan.
        assert!(mgr.plan().is_empty());
    }

    #[test]
    fn launch_preview_valid_hwnd_records_intent(/* R1.2 */) {
        let cfg = Settings::default();
        let mgr = DisplayManager::launch_preview(&cfg, 12_345);
        let preview = mgr.preview().expect("valid hwnd must record a preview");
        assert_eq!(preview.hwnd, 12_345);
        // Dimensions are clamped non-zero defaults until queried at runtime.
        assert!(preview.width >= 1 && preview.height >= 1);
        assert!(mgr.plan().is_empty());
    }

    #[test]
    fn preview_window_alive_is_callable_and_true_by_default() {
        // In the default (win32-ui OFF) build this is the no-op-true fallback,
        // so it must report the window as alive and never falsely terminate.
        assert!(preview_window_alive(12_345));
    }

    // --- Multi-monitor graceful fallback (task 13.3, R8.3) ----------------

    /// Count the simulating displays in a plan.
    fn simulating(plan: &[PlannedDisplay]) -> Vec<&PlannedDisplay> {
        plan.iter()
            .filter(|p| matches!(p.role, DisplayRole::Simulate { .. }))
            .collect()
    }

    #[test]
    fn is_blank_matches_blank_role_only() {
        assert!(is_blank(DisplayRole::Blank));
        assert!(!is_blank(DisplayRole::Simulate { seed: 7 }));
    }

    #[test]
    fn fallback_no_failures_returns_plan_unchanged(/* R8.3 */) {
        // With no init failures there is nothing to recover from: the original
        // per-monitor plan must stand exactly (R8.1/R8.2 as planned).
        let monitors = [mon(0, true), mon(1, false), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 7);
        let fallback = apply_init_fallback(&plan, &[]);
        assert_eq!(fallback, plan);
    }

    #[test]
    fn fallback_one_display_fails_primary_only_others_blank(/* R8.3 */) {
        // 3 monitors, primary = id 1, fail id 2 -> primary (id 1) simulates,
        // ids 0 and 2 blank. Exactly one simulating display, and it is primary.
        let monitors = [mon(0, false), mon(1, true), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 7);
        let fallback = apply_init_fallback(&plan, &[2]);

        assert_eq!(fallback.len(), 3);
        // Order preserved by id.
        assert_eq!(fallback[0].monitor.id, 0);
        assert_eq!(fallback[1].monitor.id, 1);
        assert_eq!(fallback[2].monitor.id, 2);

        assert!(is_blank(fallback[0].role));
        assert!(matches!(fallback[1].role, DisplayRole::Simulate { .. }));
        assert!(is_blank(fallback[2].role));

        let sim = simulating(&fallback);
        assert_eq!(sim.len(), 1, "exactly one display simulates after fallback");
        assert!(sim[0].monitor.is_primary, "the survivor is the primary");
        assert_eq!(sim[0].monitor.id, 1);
    }

    #[test]
    fn fallback_from_all_simulate_collapses_to_primary_only(/* R8.3 */) {
        // Originally every monitor simulates (PerMonitor); one fails -> fall
        // back to primary-only with all others blanked, regardless of the
        // original roles.
        let monitors = [mon(0, false), mon(1, false), mon(2, true), mon(3, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 123);
        assert!(
            plan.iter()
                .all(|p| matches!(p.role, DisplayRole::Simulate { .. })),
            "precondition: every monitor simulates before fallback"
        );

        let fallback = apply_init_fallback(&plan, &[0]);
        let sim = simulating(&fallback);
        assert_eq!(sim.len(), 1);
        assert!(sim[0].monitor.is_primary);
        assert_eq!(sim[0].monitor.id, 2);
        // Every non-primary is blank.
        assert!(fallback
            .iter()
            .filter(|p| !p.monitor.is_primary)
            .all(|p| is_blank(p.role)));
    }

    #[test]
    fn fallback_no_primary_flagged_uses_lowest_id(/* R8.3 edge case */) {
        // No monitor flagged primary: the lowest-id monitor becomes the
        // de-facto primary that simulates; the rest blank.
        let monitors = [mon(2, false), mon(0, false), mon(1, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 55);
        let fallback = apply_init_fallback(&plan, &[2]);

        // Input order preserved (2, 0, 1).
        assert_eq!(fallback[0].monitor.id, 2);
        assert_eq!(fallback[1].monitor.id, 0);
        assert_eq!(fallback[2].monitor.id, 1);

        let sim = simulating(&fallback);
        assert_eq!(sim.len(), 1);
        assert_eq!(sim[0].monitor.id, 0, "lowest id is the de-facto primary");
    }

    #[test]
    fn fallback_primary_keeps_its_original_seed(/* R8.3 */) {
        // The primary that was already Simulate must carry its original seed
        // through the fallback unchanged.
        let monitors = [mon(0, true), mon(1, false), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 9_999);
        let original_primary_seed = seed_of(
            plan.iter()
                .find(|p| p.monitor.is_primary)
                .expect("primary present")
                .role,
        );

        let fallback = apply_init_fallback(&plan, &[1]);
        let survivor = fallback
            .iter()
            .find(|p| matches!(p.role, DisplayRole::Simulate { .. }))
            .expect("one survivor");
        assert_eq!(seed_of(survivor.role), original_primary_seed);
    }

    #[test]
    fn fallback_is_deterministic_for_same_inputs() {
        let monitors = [mon(0, false), mon(1, true), mon(2, false)];
        let plan = plan_displays(&monitors, MonitorMode::PerMonitor, 321);
        let a = apply_init_fallback(&plan, &[0, 2]);
        let b = apply_init_fallback(&plan, &[0, 2]);
        assert_eq!(a, b, "fallback must be deterministic for identical inputs");
    }

    #[test]
    fn fallback_empty_plan_stays_empty() {
        // Degenerate: no monitors at all -> empty fallback, no panic.
        let fallback = apply_init_fallback(&[], &[0]);
        assert!(fallback.is_empty());
    }

    // --- Surface-loss recovery policy (task 13.4, R11.2–R11.4) ------------

    use std::cell::Cell;

    #[test]
    fn constants_have_expected_values(/* R11.2 */) {
        // The policy caps recreation at 3 attempts, each with a 2 s budget.
        assert_eq!(MAX_SURFACE_RECREATE_ATTEMPTS, 3);
        assert_eq!(SURFACE_RECREATE_TIMEOUT_MS, 2000);
    }

    #[test]
    fn lost_recreate_succeeds_first_attempt_recovers(/* R11.3 */) {
        // Surface lost, recreation succeeds immediately -> resume on attempt 1,
        // and exactly one recreation attempt was made.
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(0);
        let outcome = rec.on_surface_error(SurfaceError::Lost, || {
            calls.set(calls.get() + 1);
            Ok(())
        });
        assert_eq!(outcome, RecoveryOutcome::Recovered { attempt: 1 });
        assert_eq!(calls.get(), 1, "recreation attempted exactly once");
        assert_eq!(rec.attempts(), 1);
    }

    #[test]
    fn lost_recreate_fails_once_then_succeeds_recovers_on_second(/* R11.2, R11.3 */) {
        // First recreation fails, the second succeeds -> recover on attempt 2.
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(1);
        let outcome = rec.on_surface_error(SurfaceError::Lost, || {
            calls.set(calls.get() + 1);
            if calls.get() == 1 {
                Err(())
            } else {
                Ok(())
            }
        });
        assert_eq!(outcome, RecoveryOutcome::Recovered { attempt: 2 });
        assert_eq!(calls.get(), 2, "one failed then one successful attempt");
    }

    #[test]
    fn lost_recreate_always_fails_terminates_after_max_attempts(/* R11.4 */) {
        // Every recreation fails -> terminate this display only, and recreation
        // was attempted exactly MAX_SURFACE_RECREATE_ATTEMPTS times.
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(2);
        let outcome = rec.on_surface_error(SurfaceError::Lost, || {
            calls.set(calls.get() + 1);
            Err(())
        });
        assert_eq!(outcome, RecoveryOutcome::TerminateDisplay);
        assert_eq!(
            calls.get(),
            MAX_SURFACE_RECREATE_ATTEMPTS,
            "all attempts consumed before terminating"
        );
        assert_eq!(rec.attempts(), MAX_SURFACE_RECREATE_ATTEMPTS);
    }

    #[test]
    fn timeout_is_transient_continue_without_recreating(/* R11.2 */) {
        // A timeout must not trigger recreation: Continue, recreate() never
        // called, no attempt consumed.
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(3);
        let outcome = rec.on_surface_error(SurfaceError::Timeout, || {
            calls.set(calls.get() + 1);
            Ok(())
        });
        assert_eq!(outcome, RecoveryOutcome::Continue);
        assert_eq!(calls.get(), 0, "timeout never attempts recreation");
        assert_eq!(rec.attempts(), 0);
    }

    #[test]
    fn outdated_triggers_recreation_and_recovers(/* R11.2, R11.3 */) {
        // Outdated is a recreation-needing error: recreating succeeds on the
        // first attempt -> Recovered.
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(4);
        let outcome = rec.on_surface_error(SurfaceError::Outdated, || {
            calls.set(calls.get() + 1);
            Ok(())
        });
        assert_eq!(outcome, RecoveryOutcome::Recovered { attempt: 1 });
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn out_of_memory_triggers_recreation(/* R11.2 */) {
        // OutOfMemory also needs recreation; if it keeps failing the display is
        // terminated after MAX attempts (R11.4).
        let calls = Cell::new(0u32);
        let mut rec = SurfaceRecovery::new(5);
        let outcome = rec.on_surface_error(SurfaceError::OutOfMemory, || {
            calls.set(calls.get() + 1);
            Err(())
        });
        assert_eq!(outcome, RecoveryOutcome::TerminateDisplay);
        assert_eq!(calls.get(), MAX_SURFACE_RECREATE_ATTEMPTS);
    }
}
