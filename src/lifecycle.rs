//! Input/lifecycle controller and unified teardown (R1.7–R1.13, R8.5).
//!
//! Enforces the full-screen startup grace period and mouse dead-zone, watches
//! for key/button/large-mouse-move, and tears down every display instance
//! together via a shared atomic exit flag. Implemented in task 14; this defines
//! the public shape.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Cumulative mouse displacement (px) past which the dead-zone triggers exit
/// after the grace period (R1.7).
pub const DEAD_ZONE_PX: f64 = 10.0;

/// Startup grace period (ms) during which mouse movement is ignored (R1.8).
pub const GRACE_PERIOD_MS: u64 = 1000;

/// A user-input event relevant to termination (R1.7, R1.8).
///
/// This is a backend-agnostic view of the events the winit event loop (task
/// 17) will forward: key presses, mouse-button presses, and cursor motion.
/// Keeping it independent of winit lets the decision logic be unit-tested
/// without a real event loop.
pub enum InputEvent {
    /// A keyboard key was pressed.
    KeyDown,
    /// A mouse button was pressed.
    MouseButtonDown,
    /// The cursor moved to an absolute position, in physical pixels.
    CursorMoved { x: f64, y: f64 },
}

/// Pure decision core for the grace period and mouse dead-zone (R1.7, R1.8).
///
/// Records the cursor position captured at full-screen start and, given an
/// input event plus the time elapsed since that start, decides whether the
/// event should terminate the screensaver. It holds no timers and performs no
/// I/O so the timing/threshold logic is fully unit-testable; the real event
/// loop (task 17) owns the clock and supplies `elapsed_ms`.
pub struct InputMonitor {
    start_x: f64,
    start_y: f64,
    grace_ms: u64,
    dead_zone_px: f64,
}

impl InputMonitor {
    /// Create a monitor anchored at the cursor position recorded when
    /// full-screen mode began. Uses the module-level grace period and
    /// dead-zone constants (R1.7, R1.8).
    pub fn new(start_x: f64, start_y: f64) -> Self {
        InputMonitor {
            start_x,
            start_y,
            grace_ms: GRACE_PERIOD_MS,
            dead_zone_px: DEAD_ZONE_PX,
        }
    }

    /// Decide whether `event`, occurring `elapsed_ms` after full-screen start,
    /// should trigger exit (R1.7, R1.8).
    ///
    /// - Key and mouse-button presses always terminate, even during the grace
    ///   period (R1.7).
    /// - Cursor movement is ignored while still inside the grace period (R1.8).
    /// - After the grace period, cursor movement terminates once cumulative
    ///   displacement from the start position strictly exceeds the dead-zone on
    ///   either axis (R1.7).
    pub fn should_exit_on(&self, event: &InputEvent, elapsed_ms: u64) -> bool {
        match event {
            InputEvent::KeyDown | InputEvent::MouseButtonDown => true,
            InputEvent::CursorMoved { x, y } => {
                if elapsed_ms < self.grace_ms {
                    return false;
                }
                let dx = (x - self.start_x).abs();
                let dy = (y - self.start_y).abs();
                dx > self.dead_zone_px || dy > self.dead_zone_px
            }
        }
    }
}

/// Supervises input and the shared exit flag observed by every display
/// instance. Fields added in task 14.1.
pub struct LifecycleController {
    exit_flag: Arc<AtomicBool>,
}

impl LifecycleController {
    /// Create a controller with a fresh, un-set shared exit flag.
    pub fn new() -> Self {
        LifecycleController {
            exit_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A clonable handle to the shared exit flag so each display loop can
    /// observe termination (R8.5).
    pub fn exit_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.exit_flag)
    }

    /// Request shutdown of all instances (R1.7, R8.5). Full input handling is
    /// implemented in task 14.1.
    pub fn request_exit(&self) {
        self.exit_flag.store(true, Ordering::SeqCst);
    }

    /// Whether exit has been requested.
    pub fn should_exit(&self) -> bool {
        self.exit_flag.load(Ordering::SeqCst)
    }

    /// Bridge the pure decision core to the shared exit flag (R1.7, R1.8,
    /// R8.5): if `monitor` decides `event` (at `elapsed_ms` since full-screen
    /// start) is a termination trigger, request exit for every instance.
    ///
    /// The winit event loop (task 17) constructs one [`InputMonitor`] at
    /// full-screen start — recording the initial cursor position and a
    /// `std::time::Instant` — then, per event, computes `elapsed_ms` from that
    /// `Instant` and calls this method. Because the exit flag is shared across
    /// all displays, input on any single display sets the one flag and so
    /// terminates every display instance together (R8.5).
    pub fn on_input(&self, monitor: &InputMonitor, event: &InputEvent, elapsed_ms: u64) {
        if monitor.should_exit_on(event, elapsed_ms) {
            self.request_exit();
        }
    }

    /// Run the deterministic per-display teardown sequence (R1.11–R1.13) via
    /// [`run_teardown`], so teardown is reachable directly from the controller
    /// that requested exit.
    ///
    /// This is a thin convenience over [`run_teardown`]: it invokes `step_fn`
    /// once per [`TeardownStep`] in [`TEARDOWN_ORDER`]. The runtime layer (task
    /// 17) supplies the closure that performs the real wgpu/thread/window
    /// actions for each step; the order is fixed here so engine/renderer are
    /// released before surfaces and surfaces before windows.
    pub fn teardown<F: FnMut(TeardownStep)>(&self, step_fn: F) {
        run_teardown(step_fn);
    }
}

impl Default for LifecycleController {
    fn default() -> Self {
        LifecycleController::new()
    }
}

/// One step in the deterministic per-display teardown sequence (R1.11–R1.13).
///
/// On exit each display instance is torn down in a fixed order so that GPU work
/// is drained and engine/renderer resources are released *before* the surface,
/// and the surface *before* the window. The ordering is encoded once in
/// [`TEARDOWN_ORDER`] and driven by [`run_teardown`] so the runtime layer
/// (task 17, which owns the real wgpu device/surface and winit window handles)
/// cannot accidentally reorder it.
///
/// Drop-order guarantee: the engine/renderer are dropped as part of
/// [`TeardownStep::DrainGpu`] — strictly before [`TeardownStep::DropSurfaces`],
/// which is strictly before [`TeardownStep::DropWindows`] (R1.11 < R1.13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeardownStep {
    /// (1) Stop issuing new frames so no further GPU submissions are queued.
    StopFrames,
    /// (2) `device.poll(Wait)` to drain outstanding GPU work, then drop all
    /// wgpu buffers/textures/pipelines and the engine/renderer that own them
    /// (R1.11).
    DrainGpu,
    /// (3) Signal and join the rayon/worker threads for CPU instances (R1.12).
    JoinThreads,
    /// (4) Drop every `Surface` (after the engine/renderer are gone).
    DropSurfaces,
    /// (5) Drop every window (after its surface is gone) (R1.13).
    DropWindows,
}

/// The fixed teardown order applied to each display instance on exit
/// (R1.11–R1.13).
///
/// The sequence is: stop frames, drain the GPU and drop engine/renderer
/// resources, join worker threads, drop surfaces, drop windows. Encoding it as
/// a single constant guarantees that engine/renderer (dropped in
/// [`TeardownStep::DrainGpu`]) precede surfaces, and surfaces precede windows,
/// no matter which runtime path performs the real work.
pub const TEARDOWN_ORDER: [TeardownStep; 5] = [
    TeardownStep::StopFrames,
    TeardownStep::DrainGpu,
    TeardownStep::JoinThreads,
    TeardownStep::DropSurfaces,
    TeardownStep::DropWindows,
];

/// Drive the deterministic teardown sequence, invoking `step_fn` exactly once
/// per step in [`TEARDOWN_ORDER`] (R1.11–R1.13).
///
/// The runtime layer (task 17) passes a closure that performs the real action
/// for each [`TeardownStep`]: stop the frame loop, call `device.poll(Wait)` and
/// drop the engine/renderer wgpu resources, signal and join worker threads,
/// drop the surfaces, and finally drop the windows. Centralizing the iteration
/// here keeps the ordering fixed in one place and fully testable without any
/// real GPU/window handles.
pub fn run_teardown<F: FnMut(TeardownStep)>(mut step_fn: F) {
    for step in TEARDOWN_ORDER {
        step_fn(step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Start position used throughout the decision tests.
    const SX: f64 = 500.0;
    const SY: f64 = 400.0;

    #[test]
    fn key_down_exits_during_grace() {
        let m = InputMonitor::new(SX, SY);
        assert!(m.should_exit_on(&InputEvent::KeyDown, 0)); // R1.7
    }

    #[test]
    fn mouse_button_down_exits_during_grace() {
        let m = InputMonitor::new(SX, SY);
        assert!(m.should_exit_on(&InputEvent::MouseButtonDown, 0)); // R1.7
    }

    #[test]
    fn large_move_ignored_during_grace() {
        let m = InputMonitor::new(SX, SY);
        // dx = 100 px but still inside the 1000 ms grace window (R1.8).
        let ev = InputEvent::CursorMoved {
            x: SX + 100.0,
            y: SY,
        };
        assert!(!m.should_exit_on(&ev, 500));
    }

    #[test]
    fn large_move_exits_after_grace() {
        let m = InputMonitor::new(SX, SY);
        let ev = InputEvent::CursorMoved {
            x: SX + 100.0,
            y: SY,
        };
        assert!(m.should_exit_on(&ev, 1500)); // R1.7
    }

    #[test]
    fn small_move_within_dead_zone_after_grace() {
        let m = InputMonitor::new(SX, SY);
        let ev = InputEvent::CursorMoved {
            x: SX + 5.0,
            y: SY + 5.0,
        };
        assert!(!m.should_exit_on(&ev, 1500)); // within DEAD_ZONE_PX (R1.7)
    }

    #[test]
    fn exactly_dead_zone_does_not_exit() {
        let m = InputMonitor::new(SX, SY);
        // Exactly 10 px on X: strictly-greater-than required, so no exit.
        let ev = InputEvent::CursorMoved {
            x: SX + DEAD_ZONE_PX,
            y: SY,
        };
        assert!(!m.should_exit_on(&ev, 1500)); // R1.7
    }

    #[test]
    fn just_past_dead_zone_exits() {
        let m = InputMonitor::new(SX, SY);
        let ev = InputEvent::CursorMoved {
            x: SX + DEAD_ZONE_PX + 0.1,
            y: SY,
        };
        assert!(m.should_exit_on(&ev, 1500)); // R1.7
    }

    #[test]
    fn large_move_on_y_axis_only_exits() {
        let m = InputMonitor::new(SX, SY);
        let ev = InputEvent::CursorMoved {
            x: SX,
            y: SY - 100.0,
        };
        assert!(m.should_exit_on(&ev, 1500)); // either-axis rule (R1.7)
    }

    #[test]
    fn on_input_sets_flag_when_decision_is_exit() {
        let controller = LifecycleController::new();
        let m = InputMonitor::new(SX, SY);
        assert!(!controller.should_exit());
        // A key press is always a trigger and must set the shared flag (R8.5).
        controller.on_input(&m, &InputEvent::KeyDown, 0);
        assert!(controller.should_exit());
    }

    #[test]
    fn on_input_leaves_flag_unset_when_decision_is_no_exit() {
        let controller = LifecycleController::new();
        let m = InputMonitor::new(SX, SY);
        // Movement inside the grace window is not a trigger (R1.8, R8.5).
        let ev = InputEvent::CursorMoved {
            x: SX + 100.0,
            y: SY,
        };
        controller.on_input(&m, &ev, 500);
        assert!(!controller.should_exit());
    }

    // --- Teardown ordering contract (R1.11–R1.13) ---

    #[test]
    fn teardown_order_is_exact_sequence() {
        assert_eq!(
            TEARDOWN_ORDER,
            [
                TeardownStep::StopFrames,
                TeardownStep::DrainGpu,
                TeardownStep::JoinThreads,
                TeardownStep::DropSurfaces,
                TeardownStep::DropWindows,
            ]
        );
    }

    #[test]
    fn run_teardown_invokes_each_step_once_in_order() {
        let mut seen = Vec::new();
        run_teardown(|step| seen.push(step));
        assert_eq!(
            seen,
            vec![
                TeardownStep::StopFrames,
                TeardownStep::DrainGpu,
                TeardownStep::JoinThreads,
                TeardownStep::DropSurfaces,
                TeardownStep::DropWindows,
            ]
        );
    }

    #[test]
    fn engine_drops_before_surface_before_window() {
        // Directly encodes R1.11 < R1.13: engine/renderer resources (drained
        // and dropped in DrainGpu) precede surfaces, which precede windows.
        let idx = |target: TeardownStep| {
            TEARDOWN_ORDER
                .iter()
                .position(|&s| s == target)
                .expect("step present in TEARDOWN_ORDER")
        };
        assert!(idx(TeardownStep::DrainGpu) < idx(TeardownStep::DropSurfaces)); // R1.11
        assert!(idx(TeardownStep::DropSurfaces) < idx(TeardownStep::DropWindows)); // R1.13
    }

    #[test]
    fn controller_teardown_drives_same_order() {
        let controller = LifecycleController::new();
        let mut seen = Vec::new();
        controller.teardown(|step| seen.push(step));
        assert_eq!(seen.as_slice(), &TEARDOWN_ORDER[..]);
    }
}
