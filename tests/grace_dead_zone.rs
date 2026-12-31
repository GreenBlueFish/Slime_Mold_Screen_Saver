// Feature: slime-mold-screensaver, Task 14.3
//
// Focused unit coverage for the startup grace period and mouse dead-zone
// decision logic (R1.7, R1.8). These live in a separate integration test file
// to avoid colliding with the `#[cfg(test)]` module already in
// `src/lifecycle.rs`; `InputMonitor`, `LifecycleController`, and the threshold
// constants are all `pub`, so the pure decision core is fully testable from
// here. Test names use the `r14_3_` prefix so they cannot clash with the
// in-module tests.

use slime_mold_screensaver::lifecycle::{
    InputEvent, InputMonitor, LifecycleController, DEAD_ZONE_PX, GRACE_PERIOD_MS,
};

// Anchor position recorded at full-screen start, reused across cases.
const SX: f64 = 100.0;
const SY: f64 = 100.0;

// --- Grace-period boundary (R1.8): `elapsed_ms < grace_ms` is the grace test ---

#[test]
fn r14_3_large_move_at_one_ms_before_grace_end_does_not_exit() {
    // At GRACE_PERIOD_MS - 1 we are still strictly inside the grace window, so
    // even a far-past-dead-zone move is ignored (R1.8).
    let m = InputMonitor::new(SX, SY);
    let ev = InputEvent::CursorMoved {
        x: SX + 100.0,
        y: SY,
    };
    assert!(!m.should_exit_on(&ev, GRACE_PERIOD_MS - 1));
}

#[test]
fn r14_3_large_move_exactly_at_grace_end_exits() {
    // At exactly GRACE_PERIOD_MS the grace has elapsed (the check is
    // `elapsed_ms < grace_ms`), so a > 10 px move now triggers exit (R1.7).
    let m = InputMonitor::new(SX, SY);
    let ev = InputEvent::CursorMoved {
        x: SX + 100.0,
        y: SY,
    };
    assert!(m.should_exit_on(&ev, GRACE_PERIOD_MS));
}

// --- Key/button presses override the grace period (R1.7) ---

#[test]
fn r14_3_key_press_during_grace_exits() {
    let m = InputMonitor::new(SX, SY);
    // elapsed 0 => deep inside grace, but a key press always terminates (R1.7).
    assert!(m.should_exit_on(&InputEvent::KeyDown, 0));
}

#[test]
fn r14_3_mouse_button_during_grace_exits() {
    let m = InputMonitor::new(SX, SY);
    assert!(m.should_exit_on(&InputEvent::MouseButtonDown, 0));
}

// --- Dead-zone axis independence after grace (R1.7) ---

#[test]
fn r14_3_dead_zone_axis_independence_after_grace() {
    let m = InputMonitor::new(SX, SY);
    let after = GRACE_PERIOD_MS + 500;

    // x only: dx = 11, dy = 0.
    let x_only = InputEvent::CursorMoved {
        x: SX + 11.0,
        y: SY,
    };
    assert!(m.should_exit_on(&x_only, after));

    // y only: dx = 0, dy = 11.
    let y_only = InputEvent::CursorMoved {
        x: SX,
        y: SY + 11.0,
    };
    assert!(m.should_exit_on(&y_only, after));

    // both axes: dx = 11, dy = 11.
    let both = InputEvent::CursorMoved {
        x: SX + 11.0,
        y: SY + 11.0,
    };
    assert!(m.should_exit_on(&both, after));
}

// --- Dead-zone exact boundary after grace: strictly-greater-than 10 px (R1.7) ---

#[test]
fn r14_3_dead_zone_exact_boundary_x_after_grace() {
    let m = InputMonitor::new(SX, SY);
    let after = GRACE_PERIOD_MS + 500;

    // Exactly 10.0 px on x => NOT exit (requires strictly greater than).
    let exact = InputEvent::CursorMoved {
        x: SX + DEAD_ZONE_PX,
        y: SY,
    };
    assert!(!m.should_exit_on(&exact, after));

    // 10.0001 px on x => exit.
    let past = InputEvent::CursorMoved {
        x: SX + DEAD_ZONE_PX + 0.0001,
        y: SY,
    };
    assert!(m.should_exit_on(&past, after));
}

#[test]
fn r14_3_dead_zone_exact_boundary_y_after_grace() {
    let m = InputMonitor::new(SX, SY);
    let after = GRACE_PERIOD_MS + 500;

    // Exactly 10.0 px on y => NOT exit.
    let exact = InputEvent::CursorMoved {
        x: SX,
        y: SY + DEAD_ZONE_PX,
    };
    assert!(!m.should_exit_on(&exact, after));

    // 10.0001 px on y => exit.
    let past = InputEvent::CursorMoved {
        x: SX,
        y: SY + DEAD_ZONE_PX + 0.0001,
    };
    assert!(m.should_exit_on(&past, after));
}

// --- Negative-direction displacement after grace uses absolute magnitude (R1.7) ---

#[test]
fn r14_3_negative_direction_displacement_exits_after_grace() {
    let m = InputMonitor::new(SX, SY);
    let after = GRACE_PERIOD_MS + 500;
    // Move to x = start_x - 20 (dx magnitude 20) => exit regardless of sign.
    let ev = InputEvent::CursorMoved {
        x: SX - 20.0,
        y: SY,
    };
    assert!(m.should_exit_on(&ev, after));
}

// --- Small movement inside the dead-zone after grace (R1.7) ---

#[test]
fn r14_3_small_move_within_dead_zone_after_grace_does_not_exit() {
    let m = InputMonitor::new(SX, SY);
    let after = GRACE_PERIOD_MS + 500;
    // dx = 9.9, dy = 9.9 — both strictly below the 10 px threshold.
    let ev = InputEvent::CursorMoved {
        x: SX + 9.9,
        y: SY + 9.9,
    };
    assert!(!m.should_exit_on(&ev, after));
}

// --- Cumulative-from-start semantics (R1.7) ---

#[test]
fn r14_3_displacement_measured_from_start_not_incrementally() {
    // The monitor is stateless w.r.t. position: each call compares the reported
    // position against the START anchor (100, 100), not against the previous
    // position. So a move to (108, 100) is 8 px from start (no exit), and a
    // later move to (112, 100) is 12 px from start (exit) — the two calls are
    // independent and both measured from the start.
    let m = InputMonitor::new(100.0, 100.0);
    let after = GRACE_PERIOD_MS + 500;

    let near = InputEvent::CursorMoved { x: 108.0, y: 100.0 };
    assert!(!m.should_exit_on(&near, after)); // 8 px from start

    let far = InputEvent::CursorMoved { x: 112.0, y: 100.0 };
    assert!(m.should_exit_on(&far, after)); // 12 px from start
}

// --- LifecycleController.on_input integration (R1.7, R1.8, R8.5) ---

#[test]
fn r14_3_on_input_grace_move_keeps_flag_unset_then_key_sets_and_latches() {
    let controller = LifecycleController::new();
    let m = InputMonitor::new(SX, SY);

    // A large move while still inside the grace window must not set the flag.
    let grace_move = InputEvent::CursorMoved {
        x: SX + 100.0,
        y: SY,
    };
    controller.on_input(&m, &grace_move, GRACE_PERIOD_MS - 1);
    assert!(!controller.should_exit());

    // A key press always triggers, even during grace — the flag is now set.
    controller.on_input(&m, &InputEvent::KeyDown, 0);
    assert!(controller.should_exit());

    // Once set, the flag stays set: a subsequent non-triggering grace move
    // cannot clear it.
    controller.on_input(&m, &grace_move, GRACE_PERIOD_MS - 1);
    assert!(controller.should_exit());
}
