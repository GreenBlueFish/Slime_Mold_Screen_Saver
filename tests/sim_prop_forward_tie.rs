//! Property-based tests for `sim_math::steer` — the forward-tie rule.
//!
//! Feature: slime-mold-screensaver, Property 10
//! Validates: Requirements 5.3
//!
//! Property 10: Whenever the forward sensor is among those tied for the maximum
//! within tolerance `TOL = 1e-4`, `steer` leaves the heading UNCHANGED.
//!
//! The steer contract (confirmed against `src/sim.rs`):
//!   - `TOL = 1e-4`, `delta = turn * dt`.
//!   - `max = left.max(forward).max(right)`.
//!   - FORWARD-TIE (R5.3): `if forward >= max - TOL { return heading; }` — the
//!     input `heading` is returned with NO arithmetic, so equality is exact.
//!   - Sign convention for the turning branches: left sensor wins =>
//!     `heading - delta`, right sensor wins => `heading + delta`.
//!
//! This lives in its own integration-test crate so it never collides with the
//! unit tests in `src/sim.rs` or other concurrently-authored test files. It
//! exercises the public API only.

use proptest::prelude::*;

use slime_mold_screensaver::sim::sim_math::steer;

/// Mirror of the implementation tolerance so the generators can construct
/// "strictly below by more than TOL" and "within TOL" relationships precisely.
const TOL: f32 = 1e-4;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- (1) Forward is the strict maximum -------------------------------
    // left and right sit strictly below forward by MORE than TOL, so forward is
    // the sole max and trivially satisfies `forward >= max - TOL`. For any
    // heading / turn / dt the heading comes back EXACTLY unchanged (R5.3).
    #[test]
    fn forward_strict_max_unchanged(
        heading in -100.0f32..100.0,
        turn in 0.0f32..50.0,
        dt in 0.0f32..=0.1,
        forward in -10.0f32..10.0,
        left_margin in (2e-4f32)..1.0,
        right_margin in (2e-4f32)..1.0,
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        let left = forward - left_margin;
        let right = forward - right_margin;
        let out = steer(heading, left, forward, right, turn, dt, agent_idx, frame);
        prop_assert_eq!(
            out, heading,
            "forward strict max should leave heading unchanged: left={}, forward={}, right={}, turn={}, dt={}",
            left, forward, right, turn, dt
        );
    }

    // --- (2) All three equal ---------------------------------------------
    // left == forward == right: forward is (tied for) the max, so the heading is
    // returned unchanged regardless of heading / turn / dt (R5.3).
    #[test]
    fn all_three_equal_unchanged(
        heading in -100.0f32..100.0,
        turn in 0.0f32..50.0,
        dt in 0.0f32..=0.1,
        v in -10.0f32..10.0,
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        let out = steer(heading, v, v, v, turn, dt, agent_idx, frame);
        prop_assert_eq!(
            out, heading,
            "all-equal sensors should leave heading unchanged: v={}, turn={}, dt={}",
            v, turn, dt
        );
    }

    // --- (3) Forward tied with exactly one side, the other side lower ----
    // One side is within TOL of forward (`|d| <= TOL`) so forward still
    // satisfies `forward >= max - TOL`; the other side is strictly lower by more
    // than TOL. Covers both the left-tied and right-tied orientations. Heading
    // unchanged (R5.3).
    #[test]
    fn forward_tied_with_one_side_unchanged(
        heading in -100.0f32..100.0,
        turn in 0.0f32..50.0,
        dt in 0.0f32..=0.1,
        v in -10.0f32..10.0,
        // Offset for the tied side, kept strictly inside TOL so that
        // `forward >= max - TOL` holds robustly under f32 rounding even when the
        // tied side is the max. Can be + or -; |d| < TOL.
        d in (-0.9 * TOL)..=(0.9 * TOL),
        low_margin in (2e-4f32)..1.0,
        // Which side is tied with forward.
        tie_left in any::<bool>(),
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        let forward = v;
        let tied = v + d;              // within TOL of forward
        let low = v - low_margin;      // strictly below forward by > TOL
        let (left, right) = if tie_left { (tied, low) } else { (low, tied) };

        let out = steer(heading, left, forward, right, turn, dt, agent_idx, frame);
        prop_assert_eq!(
            out, heading,
            "forward tied with one side should leave heading unchanged: left={}, forward={}, right={}, turn={}, dt={}",
            left, forward, right, turn, dt
        );
    }

    // --- (4) Forward within TOL BELOW the max side -----------------------
    // The max lives on one side with value M; forward = M - e for e in [0, TOL],
    // so forward is below the true max but still within tolerance
    // (`forward >= max - TOL`). The other side is no greater than forward. The
    // forward-tie rule still fires: heading unchanged (R5.3).
    #[test]
    fn forward_within_tol_below_max_unchanged(
        heading in -100.0f32..100.0,
        turn in 0.0f32..50.0,
        dt in 0.0f32..=0.1,
        m in -10.0f32..10.0,
        // `e` kept strictly inside [0, TOL) so `forward = m - e` stays within
        // tolerance of the side max under f32 rounding (boundary `e == TOL` is
        // avoided to keep the property robust rather than rounding-dependent).
        e in 0.0f32..=(0.9 * TOL),
        other_margin in 0.0f32..1.0,
        // Which side carries the max value M.
        max_left in any::<bool>(),
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        let forward = m - e;                 // within TOL below the side max
        let other = forward - other_margin;  // <= forward, so not above the max
        let (left, right) = if max_left { (m, other) } else { (other, m) };

        let out = steer(heading, left, forward, right, turn, dt, agent_idx, frame);
        prop_assert_eq!(
            out, heading,
            "forward within TOL of the side max should leave heading unchanged: left={}, forward={}, right={}, turn={}, dt={}",
            left, forward, right, turn, dt
        );
    }

    // --- (5) Negative control: a genuine non-forward-tie DOES turn -------
    // Forward is strictly below BOTH sides by more than TOL (so the forward-tie
    // rule does NOT fire) and left exceeds right by more than TOL (so the
    // left/right-only-tie rule does NOT fire either). The single strongest side
    // is `left`, so steer rotates left: `heading - turn*dt`. With dt>0 and
    // turn>0 this is a real change, proving the tie constructions above are
    // meaningful — the unchanged result in (1)-(4) is caused by the forward-tie
    // rule and not by a no-op turn.
    #[test]
    fn non_forward_tie_turns_left(
        heading in -100.0f32..100.0,
        turn in 0.01f32..50.0,
        dt in 0.001f32..=0.1,
        left in 0.0f32..10.0,
        lr_gap in (2e-4f32)..1.0,
        fwd_gap in (2e-4f32)..1.0,
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        // right strictly below left; forward strictly below right (hence below
        // both sides) — all by more than TOL.
        let right = left - lr_gap;
        let forward = right - fwd_gap;

        let out = steer(heading, left, forward, right, turn, dt, agent_idx, frame);
        let expected = heading - turn * dt;

        // Exact: the implementation computes `heading - turn*dt` the same way.
        prop_assert_eq!(
            out, expected,
            "non-forward-tie with left strongest should turn left (heading - turn*dt): left={}, forward={}, right={}, turn={}, dt={}",
            left, forward, right, turn, dt
        );
        // And it must genuinely differ from the input heading here.
        prop_assert!(
            out != heading,
            "negative control produced no turn: out={} heading={} (turn={}, dt={})",
            out, heading, turn, dt
        );
    }
}
