//! Property-based test for the deterministic left/right tie-break.
//!
//! Feature: slime-mold-screensaver, Property 9
//! Property 9: The left/right tie-break is a deterministic pure function of
//! `(agent_idx, frame)` — the same inputs always yield the same result,
//! independent of call order or any global state. This is what lets the CPU and
//! GPU backends agree on which way an agent turns when its left and right
//! sensors are tied.
//! Validates: Requirements 5.4
//!
//! This lives in its own integration-test crate (not inside `src/sim.rs`) so it
//! exercises only the public `sim_math` API: `tie_break_left` and `steer`.

use proptest::prelude::*;
use slime_mold_screensaver::sim::sim_math::{steer, tie_break_left};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Property 9 (determinism): `tie_break_left(agent_idx, frame)` returns the
    /// same bool every time it is called, even when interleaved with calls on
    /// unrelated inputs. A pure function has no hidden state, so repeated calls
    /// cannot drift.
    #[test]
    fn tie_break_is_deterministic_under_repetition(
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
        other_idx in any::<u32>(),
        other_frame in any::<u32>(),
    ) {
        let first = tie_break_left(agent_idx, frame);

        // Call four more times, interleaving calls on OTHER inputs to prove the
        // result does not depend on surrounding call history.
        let _ = tie_break_left(other_idx, other_frame);
        let r2 = tie_break_left(agent_idx, frame);
        let _ = tie_break_left(other_frame, other_idx);
        let r3 = tie_break_left(agent_idx, frame);
        let _ = tie_break_left(frame, agent_idx);
        let r4 = tie_break_left(agent_idx, frame);
        let _ = tie_break_left(other_idx.wrapping_add(1), other_frame.wrapping_add(7));
        let r5 = tie_break_left(agent_idx, frame);

        prop_assert_eq!(first, r2);
        prop_assert_eq!(first, r3);
        prop_assert_eq!(first, r4);
        prop_assert_eq!(first, r5);
    }

    /// Property 9 (order-independence): compute the result for one input, run a
    /// batch of calls on other inputs, then recompute — the result is unchanged.
    #[test]
    fn tie_break_is_order_independent(
        i1 in any::<u32>(),
        f1 in any::<u32>(),
        noise in prop::collection::vec((any::<u32>(), any::<u32>()), 0..32),
    ) {
        let a = tie_break_left(i1, f1);

        // A pile of intervening calls with unrelated inputs.
        for (i, f) in &noise {
            let _ = tie_break_left(*i, *f);
        }

        let a2 = tie_break_left(i1, f1);
        prop_assert_eq!(a, a2);
    }

    /// Property 9 (steer under a left/right-only tie): with `forward` strictly
    /// below both side sensors and `left == right`, `steer` must resolve the tie
    /// using `tie_break_left` alone. The result is therefore deterministic across
    /// identical calls, and the turn direction matches `tie_break_left`:
    /// `true` => `heading - turn*dt` (left), `false` => `heading + turn*dt`.
    #[test]
    fn steer_tie_is_deterministic_and_matches_tie_break(
        heading in -100.0f32..100.0f32,
        turn in 0.0f32..10.0f32,
        dt in 1e-3f32..0.1f32,
        agent_idx in any::<u32>(),
        frame in any::<u32>(),
    ) {
        // forward = 0.0, left = right = 0.5 => a clean left/right-only tie that
        // is well outside the 1e-4 forward-tie tolerance.
        let forward = 0.0f32;
        let left = 0.5f32;
        let right = 0.5f32;

        let out1 = steer(heading, left, forward, right, turn, dt, agent_idx, frame);
        let out2 = steer(heading, left, forward, right, turn, dt, agent_idx, frame);

        // Identical inputs => identical output (pure function).
        prop_assert_eq!(out1, out2);

        // The steered heading is one of the two tie outcomes, and WHICH one is
        // dictated by tie_break_left.
        let delta = turn * dt;
        let expected = if tie_break_left(agent_idx, frame) {
            heading - delta
        } else {
            heading + delta
        };
        prop_assert!(
            (out1 - expected).abs() < 1e-4,
            "steer output {} did not match tie_break-selected expected {}",
            out1,
            expected
        );
    }
}

/// Property 9 (distribution sanity): the tie-break is not a constant function —
/// over a range of inputs it produces BOTH `true` and `false`. Not a strict
/// statistical claim, just a guard against a degenerate implementation.
#[test]
fn tie_break_is_not_constant() {
    let mut saw_true = false;
    let mut saw_false = false;

    for agent_idx in 0u32..1000 {
        let frame = agent_idx.wrapping_mul(2_654_435_761); // vary frame too
        if tie_break_left(agent_idx, frame) {
            saw_true = true;
        } else {
            saw_false = true;
        }
        if saw_true && saw_false {
            break;
        }
    }

    assert!(saw_true, "tie_break_left never returned true over 0..1000");
    assert!(saw_false, "tie_break_left never returned false over 0..1000");
}
