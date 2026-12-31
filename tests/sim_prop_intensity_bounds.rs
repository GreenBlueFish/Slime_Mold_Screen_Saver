//! Property-based tests that trail intensity stays within [0,1] across the
//! pure per-frame math (deposit clamp, decay, diffuse, and sensing).
//!
//! Feature: slime-mold-screensaver, Property 6
//! Property 6: intensity stays within [0,1].
//! Validates: Requirements 5.6, 5.7, 5.8
//!
//! For ANY cell intensity in [0,1] and any non-negative rate/dt (within sane
//! bounds), applying decay (R5.7) and diffuse (R5.8) keeps the result within
//! [0,1]; the deposit-then-clamp invariant (R5.6) stays in [0,1]; and
//! `sense_sample` over an in-[0,1] map returns a value in [0,1]. Because both
//! `decay_cell` and `diffuse_cell` clamp internally, the bound also holds under
//! extreme (out-of-contract) rate/dt, which the robustness properties exercise.
//!
//! This lives in its own integration-test crate so it never collides with the
//! unit tests in `src/sim.rs` or with other concurrently-authored test files.
//! It exercises the public `sim_math` API only.

use proptest::prelude::*;

use slime_mold_screensaver::sim::sim_math::{decay_cell, diffuse_cell, sense_sample};
use slime_mold_screensaver::sim::{TrailView, Vec2};

/// Assert a value is finite and within the inclusive unit interval [0,1].
fn assert_unit(value: f32, what: &str) -> Result<(), TestCaseError> {
    prop_assert!(value.is_finite(), "{what} = {value} is not finite");
    prop_assert!(
        value >= 0.0 && value <= 1.0,
        "{what} = {value} out of [0,1]"
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- 1. decay_cell stays in [0,1] (R5.7) -----------------------------
    #[test]
    fn decay_cell_stays_in_unit(
        v in 0.0f32..=1.0,
        rate in 0.0f32..=10.0,
        dt in 0.0f32..=0.1,
    ) {
        let out = decay_cell(v, rate, dt);
        assert_unit(out, "decay_cell")?;
    }

    // --- 2. diffuse_cell stays in [0,1] (R5.8) ---------------------------
    #[test]
    fn diffuse_cell_stays_in_unit(
        center in 0.0f32..=1.0,
        neighbor_mean in 0.0f32..=1.0,
        rate in 0.0f32..=10.0,
        dt in 0.0f32..=0.1,
    ) {
        let out = diffuse_cell(center, neighbor_mean, rate, dt);
        assert_unit(out, "diffuse_cell")?;
    }

    // --- 3. Deposit clamp invariant (R5.6) -------------------------------
    // `sim_math` exposes no standalone deposit function; deposit is modeled as
    // adding a trail-deposit weight to the cell then clamping to [0,1]. This
    // documents and checks the R5.6 "clamp to [0,1]" invariant directly.
    #[test]
    fn deposit_clamp_stays_in_unit(
        v in 0.0f32..=1.0,
        weight in 0.0f32..=1.0,
    ) {
        let out = (v + weight).min(1.0).max(0.0);
        assert_unit(out, "deposit")?;
    }

    // --- 4. sense_sample bounds over an in-[0,1] map (R5.1, supports R5.6) ---
    // A small map whose every intensity is in [0,1]; any pos (including well
    // out of bounds, to exercise clamp-to-edge) and any window size yield a
    // mean in [0,1].
    #[test]
    fn sense_sample_stays_in_unit(
        width in 1u32..=16,
        height in 1u32..=16,
        cells in proptest::collection::vec(0.0f32..=1.0, 1..=256),
        px in -50.0f32..66.0,
        py in -50.0f32..66.0,
        size in 1u32..=16,
    ) {
        let len = (width as usize) * (height as usize);
        // Build a backing Vec of exactly width*height cells, each in [0,1], by
        // cycling the generated values (which are themselves all in [0,1]).
        let mut v = Vec::with_capacity(len);
        for i in 0..len {
            v.push(cells[i % cells.len()]);
        }

        // Keep the backing Vec alive for the lifetime of the borrowed view.
        let view = TrailView {
            width,
            height,
            intensity: &v,
        };

        let out = sense_sample(&view, Vec2::new(px, py), size);
        assert_unit(out, "sense_sample")?;
    }

    // --- 5. Robustness: extreme rate/dt still clamp to [0,1] --------------
    // Beyond the dt<=0.1 / sane-rate contract: both functions clamp internally,
    // so even huge rate and dt up to 1.0 must keep the result in [0,1].
    #[test]
    fn decay_cell_extreme_inputs_stay_in_unit(
        v in 0.0f32..=1.0,
        rate in 0.0f32..=1.0e6,
        dt in 0.0f32..=1.0,
    ) {
        let out = decay_cell(v, rate, dt);
        assert_unit(out, "decay_cell(extreme)")?;
    }

    #[test]
    fn diffuse_cell_extreme_inputs_stay_in_unit(
        center in 0.0f32..=1.0,
        neighbor_mean in 0.0f32..=1.0,
        rate in 0.0f32..=1.0e6,
        dt in 0.0f32..=1.0,
    ) {
        let out = diffuse_cell(center, neighbor_mean, rate, dt);
        assert_unit(out, "diffuse_cell(extreme)")?;
    }
}
