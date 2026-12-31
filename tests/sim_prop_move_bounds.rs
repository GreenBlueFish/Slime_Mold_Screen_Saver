//! Property-based tests for `sim_math::move_and_reflect`.
//!
//! Feature: slime-mold-screensaver, Property 8
//! Validates: Requirements 5.5, 5.9
//!
//! Property 8: For ANY starting position within `[0,w] x [0,h]`, any heading,
//! any non-negative speed and dt, and any positive `w,h`, the position returned
//! by `move_and_reflect` is still within `[0,w] x [0,h]` and the returned
//! heading is finite.
//!
//! The function advances `pos` by `speed * dt` along `heading`, clamps to the
//! crossed boundary and reflects the heading on a boundary crossing, and does a
//! final per-axis clamp so the returned position is always in-bounds — even for
//! a single step that overshoots the whole map. It also guards the degenerate
//! `atan2(0, 0)` case by keeping the input heading when the velocity is zero.
//!
//! This lives in its own integration-test crate so it never collides with the
//! unit tests in `src/sim.rs` or with other concurrently-authored test files.
//! It exercises the public API only.

use proptest::prelude::*;

use slime_mold_screensaver::sim::sim_math::move_and_reflect;
use slime_mold_screensaver::sim::Vec2;

/// Shared in-bounds + finiteness check: the returned position lies within
/// `[0,w] x [0,h]` and every returned scalar (x, y, heading) is finite. Factored
/// out so every property uses one source of truth for the Property 8 invariant.
fn assert_in_bounds_and_finite(
    pos: Vec2,
    heading: f32,
    speed: f32,
    dt: f32,
    w: f32,
    h: f32,
    new: Vec2,
    new_heading: f32,
) -> Result<(), TestCaseError> {
    prop_assert!(
        new.x.is_finite() && new.y.is_finite(),
        "returned position not finite: new=({}, {}) for pos=({}, {}), heading={heading}, \
         speed={speed}, dt={dt}, w={w}, h={h}",
        new.x,
        new.y,
        pos.x,
        pos.y
    );
    prop_assert!(
        new_heading.is_finite(),
        "returned heading {new_heading} not finite for pos=({}, {}), heading={heading}, \
         speed={speed}, dt={dt}, w={w}, h={h}",
        pos.x,
        pos.y
    );
    // The implementation does a final per-axis `clamp(0, hi)`, so exact bounds
    // must hold with no epsilon slack.
    prop_assert!(
        new.x >= 0.0 && new.x <= w,
        "new.x = {} out of [0, {w}] for pos=({}, {}), heading={heading}, speed={speed}, dt={dt}, h={h}",
        new.x,
        pos.x,
        pos.y
    );
    prop_assert!(
        new.y >= 0.0 && new.y <= h,
        "new.y = {} out of [0, {h}] for pos=({}, {}), heading={heading}, speed={speed}, dt={dt}, w={w}",
        new.y,
        pos.x,
        pos.y
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- (1) Core bounds -------------------------------------------------
    // Ordinary ranges: an in-bounds start, arbitrary heading, a non-negative
    // speed and a dt within the caller's <= 0.1 s clamp. The returned position
    // must stay in-bounds and the returned heading must be finite (R5.5, R5.9).
    //
    // `pos` is generated as fraction * extent so it is always within
    // `[0,w] x [0,h]` regardless of the generated `w`/`h`.
    #[test]
    fn core_bounds(
        w in 1.0f32..=4000.0,
        h in 1.0f32..=4000.0,
        fx in 0.0f32..=1.0,
        fy in 0.0f32..=1.0,
        heading in -10.0f32..=10.0,
        speed in 0.0f32..=1000.0,
        dt in 0.0f32..=0.1,
    ) {
        let pos = Vec2::new(fx * w, fy * h);
        let (new, new_heading) = move_and_reflect(pos, heading, speed, dt, w, h);
        assert_in_bounds_and_finite(pos, heading, speed, dt, w, h, new, new_heading)?;
    }

    // --- (2) Large-step robustness ---------------------------------------
    // A single step whose magnitude (up to 1e6 * 1.0) vastly exceeds the map.
    // The per-axis final clamp guarantees the result is still inside
    // `[0,w] x [0,h]`, and the heading stays finite (R5.5).
    #[test]
    fn large_step_still_clamped(
        w in 1.0f32..=4000.0,
        h in 1.0f32..=4000.0,
        fx in 0.0f32..=1.0,
        fy in 0.0f32..=1.0,
        heading in -10.0f32..=10.0,
        speed in 0.0f32..=1_000_000.0,
        dt in 0.0f32..=1.0,
    ) {
        let pos = Vec2::new(fx * w, fy * h);
        let (new, new_heading) = move_and_reflect(pos, heading, speed, dt, w, h);
        assert_in_bounds_and_finite(pos, heading, speed, dt, w, h, new, new_heading)?;
    }

    // --- (3) Zero movement -----------------------------------------------
    // When `speed == 0` or `dt == 0` the step is zero, so the no-move fast path
    // returns the input heading unchanged and the input position clamped into
    // bounds. For an already in-bounds input, the position is returned exactly.
    #[test]
    fn zero_movement_preserves_heading_and_position(
        w in 1.0f32..=4000.0,
        h in 1.0f32..=4000.0,
        fx in 0.0f32..=1.0,
        fy in 0.0f32..=1.0,
        heading in -10.0f32..=10.0,
        // Pick one of the two zero-step causes each case.
        zero_speed in any::<bool>(),
        other in 0.0f32..=1000.0,
    ) {
        let pos = Vec2::new(fx * w, fy * h);
        let (speed, dt) = if zero_speed {
            (0.0, other.min(0.1))
        } else {
            (other, 0.0)
        };

        let (new, new_heading) = move_and_reflect(pos, heading, speed, dt, w, h);

        // Fast path keeps the heading exactly.
        prop_assert!(
            new_heading == heading,
            "zero-step heading changed: {new_heading} != {heading} \
             (speed={speed}, dt={dt}, w={w}, h={h})"
        );
        // The in-bounds input position comes back unchanged (clamp is a no-op).
        prop_assert!(
            new == pos,
            "zero-step position changed: new=({}, {}) != pos=({}, {})",
            new.x,
            new.y,
            pos.x,
            pos.y
        );
        assert_in_bounds_and_finite(pos, heading, speed, dt, w, h, new, new_heading)?;
    }

    // --- (4) Starting on a boundary, pointing outward --------------------
    // Start exactly on one of the four walls with a heading aimed out of the
    // map. The clamp-and-reflect path must bring the agent back in-bounds; the
    // result stays inside `[0,w] x [0,h]` with a finite heading (R5.5, R5.9).
    #[test]
    fn boundary_start_outward_stays_in_bounds(
        w in 1.0f32..=4000.0,
        h in 1.0f32..=4000.0,
        // Which wall to start on: 0 = x==0, 1 = x==w, 2 = y==0, 3 = y==h.
        wall in 0u8..=3,
        // Free coordinate along the chosen wall, as a fraction of the extent.
        along in 0.0f32..=1.0,
        speed in 0.0f32..=1000.0,
        dt in 0.0f32..=0.1,
    ) {
        // Place the agent on the wall and aim the heading straight out of it.
        // PI is the outward x-negative direction; 0 is outward x-positive;
        // -PI/2 outward y-negative; PI/2 outward y-positive.
        let pi = std::f32::consts::PI;
        let (pos, heading) = match wall {
            0 => (Vec2::new(0.0, along * h), pi),        // left wall, aim -x
            1 => (Vec2::new(w, along * h), 0.0),         // right wall, aim +x
            2 => (Vec2::new(along * w, 0.0), -pi / 2.0), // bottom wall, aim -y
            _ => (Vec2::new(along * w, h), pi / 2.0),    // top wall, aim +y
        };

        let (new, new_heading) = move_and_reflect(pos, heading, speed, dt, w, h);
        assert_in_bounds_and_finite(pos, heading, speed, dt, w, h, new, new_heading)?;
    }
}
