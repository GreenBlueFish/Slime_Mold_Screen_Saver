// Feature: slime-mold-screensaver, Task 13.5
//
// Integration test for surface-loss recovery (Requirements 11.2, 11.3, 11.4).
//
// Validates the pure surface-loss recovery policy exposed by
// `slime_mold_screensaver::display`:
//   - R11.2: on a lost surface, recreate up to MAX_SURFACE_RECREATE_ATTEMPTS
//     (3) times, each bounded by SURFACE_RECREATE_TIMEOUT_MS (2000 ms).
//   - R11.3: on a successful recreation, resume + log, reporting the 1-based
//     attempt on which recovery happened.
//   - R11.4: after all 3 attempts fail, terminate only the affected display
//     and leave the other displays running.
//
// The real surface recreation is a runtime wgpu operation that cannot run
// headlessly, so each test supplies a closure (an `FnMut() -> Result<(),()>`)
// that stands in for it, driven by a captured `Cell<u32>` counter so we can
// assert exactly how many recreation attempts were made.

use std::cell::Cell;

use slime_mold_screensaver::display::{
    RecoveryOutcome, SurfaceRecovery, MAX_SURFACE_RECREATE_ATTEMPTS, SURFACE_RECREATE_TIMEOUT_MS,
};
use slime_mold_screensaver::sim::SurfaceError;

/// A lost surface that fails its first two recreations and succeeds on the
/// third recovers within the three-attempt budget, reporting `attempt: 3`, and
/// never exceeds MAX_SURFACE_RECREATE_ATTEMPTS (R11.2, R11.3).
#[test]
fn lost_surface_recovers_within_three_attempts() {
    let calls = Cell::new(0u32);
    let mut recovery = SurfaceRecovery::new(0);

    let outcome = recovery.on_surface_error(SurfaceError::Lost, || {
        let n = calls.get() + 1;
        calls.set(n);
        // Fail the first two attempts, succeed on the third.
        if n >= 3 {
            Ok(())
        } else {
            Err(())
        }
    });

    assert_eq!(
        outcome,
        RecoveryOutcome::Recovered { attempt: 3 },
        "recreation should succeed on the third attempt"
    );
    assert_eq!(
        calls.get(),
        3,
        "recreate closure should be called exactly three times"
    );
    assert!(
        calls.get() <= MAX_SURFACE_RECREATE_ATTEMPTS,
        "attempts must stay within MAX_SURFACE_RECREATE_ATTEMPTS"
    );
    assert_eq!(
        recovery.attempts(),
        3,
        "tracker should record three consumed attempts"
    );
}

/// A lost surface whose recreation succeeds immediately recovers on attempt 1
/// and makes exactly one recreation call (R11.3).
#[test]
fn lost_surface_recovers_on_first_attempt() {
    let calls = Cell::new(0u32);
    let mut recovery = SurfaceRecovery::new(0);

    let outcome = recovery.on_surface_error(SurfaceError::Lost, || {
        calls.set(calls.get() + 1);
        Ok(())
    });

    assert_eq!(
        outcome,
        RecoveryOutcome::Recovered { attempt: 1 },
        "an immediately successful recreation recovers on attempt 1"
    );
    assert_eq!(
        calls.get(),
        1,
        "recreate closure should be called exactly once"
    );
    assert_eq!(recovery.attempts(), 1);
}

/// A lost surface whose recreation always fails terminates the display after
/// exactly MAX_SURFACE_RECREATE_ATTEMPTS (3) calls — never more — exercising
/// the "up to 3 attempts" bound and per-display teardown (R11.2, R11.4).
#[test]
fn lost_surface_terminates_after_three_failures() {
    let calls = Cell::new(0u32);
    let mut recovery = SurfaceRecovery::new(0);

    let outcome = recovery.on_surface_error(SurfaceError::Lost, || {
        calls.set(calls.get() + 1);
        Err(())
    });

    assert_eq!(
        outcome,
        RecoveryOutcome::TerminateDisplay,
        "three failed recreations must terminate the display"
    );
    assert_eq!(
        calls.get(),
        MAX_SURFACE_RECREATE_ATTEMPTS,
        "recreate closure must be called exactly MAX_SURFACE_RECREATE_ATTEMPTS times, never more"
    );
    assert_eq!(
        recovery.attempts(),
        MAX_SURFACE_RECREATE_ATTEMPTS,
        "tracker should record exactly MAX_SURFACE_RECREATE_ATTEMPTS consumed attempts"
    );
}

/// Terminating one display leaves another running: two independent trackers
/// (display ids 0 and 1) model two displays. Display 0's surface is lost and
/// always fails recreation, so it terminates; display 1 never sees an error and
/// its tracker stays untouched (0 attempts), demonstrating displays are
/// isolated (R11.4 "leave others running").
#[test]
fn other_displays_unaffected_semantics() {
    let mut display0 = SurfaceRecovery::new(0);
    let display1 = SurfaceRecovery::new(1);

    // Display 0 loses its surface and can never recreate it.
    let outcome0 = display0.on_surface_error(SurfaceError::Lost, || Err(()));

    assert_eq!(
        outcome0,
        RecoveryOutcome::TerminateDisplay,
        "display 0 terminates after exhausting its recreation attempts"
    );
    assert_eq!(
        display0.attempts(),
        MAX_SURFACE_RECREATE_ATTEMPTS,
        "display 0 consumed all of its recreation attempts"
    );

    // Display 1 never had an error: its tracker is wholly unaffected by
    // display 0's teardown — it keeps running with zero attempts consumed.
    assert_eq!(
        display1.attempts(),
        0,
        "terminating display 0 must not touch display 1"
    );
    assert_eq!(display1.display_id(), 1);
}

/// A timeout is transient: it yields Continue, attempts no recreation (0 calls),
/// and leaves the display running (R11.2 documented choice).
#[test]
fn timeout_does_not_attempt_recreation() {
    let calls = Cell::new(0u32);
    let mut recovery = SurfaceRecovery::new(0);

    let outcome = recovery.on_surface_error(SurfaceError::Timeout, || {
        calls.set(calls.get() + 1);
        Err(())
    });

    assert_eq!(
        outcome,
        RecoveryOutcome::Continue,
        "a timeout is transient and should not trigger recreation"
    );
    assert_eq!(
        calls.get(),
        0,
        "no recreation should be attempted for a timeout"
    );
    assert_eq!(
        recovery.attempts(),
        0,
        "a timeout consumes no recreation attempts"
    );
}

/// The recreation attempt count is bounded: the policy constants are exactly
/// 3 attempts / 2000 ms, and across a Lost-always-fail scenario the recreate
/// call count equals exactly MAX_SURFACE_RECREATE_ATTEMPTS (R11.2).
#[test]
fn recreate_attempt_count_never_exceeds_max() {
    assert_eq!(
        MAX_SURFACE_RECREATE_ATTEMPTS, 3,
        "the recovery budget is three attempts (R11.2)"
    );
    assert_eq!(
        SURFACE_RECREATE_TIMEOUT_MS, 2000,
        "each recreation attempt is bounded to 2000 ms (R11.2)"
    );

    let calls = Cell::new(0u32);
    let mut recovery = SurfaceRecovery::new(7);

    let outcome = recovery.on_surface_error(SurfaceError::Lost, || {
        calls.set(calls.get() + 1);
        Err(())
    });

    assert_eq!(outcome, RecoveryOutcome::TerminateDisplay);
    assert_eq!(
        calls.get(),
        MAX_SURFACE_RECREATE_ATTEMPTS,
        "the recreate call count must equal MAX_SURFACE_RECREATE_ATTEMPTS exactly"
    );
}
