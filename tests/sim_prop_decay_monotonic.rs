// Feature: slime-mold-screensaver, Property 7
// Validates: Requirements 5.7
//
//! Property test: trail decay is monotonic non-increasing.
//!
//! `decay_cell(v, rate, dt)` computes `factor = (1 - rate*dt).clamp(0, 1)` and
//! returns `(v * factor).clamp(0, 1)`. Because the factor lives in `[0, 1]` for
//! any non-negative `rate`/`dt`, decay can only lower (or preserve) a cell's
//! intensity and must keep it inside `[0, 1]`. These properties pin that down:
//! the result never exceeds the input, it stays in range and finite, it grows
//! more aggressive as `rate` or `dt` increase, a zero `rate`/`dt` is the
//! identity, and the clamp survives degenerate `rate*dt > 1` inputs.

use proptest::prelude::*;
use slime_mold_screensaver::sim::sim_math::decay_cell;

/// Small tolerance for floating-point rounding when comparing decayed values.
const EPS: f32 = 1e-6;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Core invariant: for any in-range intensity and non-negative rate/dt, the
    /// decayed value never exceeds the input, stays within `[0, 1]`, and is
    /// finite.
    #[test]
    fn prop7_decay_never_increases_and_in_range(
        v in 0.0f32..=1.0,
        rate in 0.0f32..=10.0,
        dt in 0.0f32..=0.1,
    ) {
        let decayed = decay_cell(v, rate, dt);

        prop_assert!(
            decayed.is_finite(),
            "decayed value must be finite: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
        prop_assert!(
            decayed <= v + EPS,
            "decay must not increase intensity: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
        prop_assert!(
            (0.0..=1.0).contains(&decayed),
            "decayed value must stay in [0, 1]: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
    }

    /// Monotonic in `rate`: a larger decay rate removes at least as much
    /// intensity as a smaller one, holding `v` and `dt` fixed.
    #[test]
    fn prop7_larger_rate_decays_at_least_as_much(
        v in 0.0f32..=1.0,
        dt in 0.0f32..=0.1,
        ra in 0.0f32..=10.0,
        rb in 0.0f32..=10.0,
    ) {
        let (rate1, rate2) = if ra <= rb { (ra, rb) } else { (rb, ra) };

        let decayed_low = decay_cell(v, rate1, dt);
        let decayed_high = decay_cell(v, rate2, dt);

        prop_assert!(
            decayed_high <= decayed_low + EPS,
            "larger rate must decay at least as much: v={v}, dt={dt}, \
             rate1={rate1} -> {decayed_low}, rate2={rate2} -> {decayed_high}"
        );
    }

    /// Monotonic in `dt`: a larger time step removes at least as much intensity
    /// as a smaller one, holding `v` and `rate` fixed.
    #[test]
    fn prop7_larger_dt_decays_at_least_as_much(
        v in 0.0f32..=1.0,
        rate in 0.0f32..=10.0,
        da in 0.0f32..=0.1,
        db in 0.0f32..=0.1,
    ) {
        let (dt1, dt2) = if da <= db { (da, db) } else { (db, da) };

        let decayed_low = decay_cell(v, rate, dt1);
        let decayed_high = decay_cell(v, rate, dt2);

        prop_assert!(
            decayed_high <= decayed_low + EPS,
            "larger dt must decay at least as much: v={v}, rate={rate}, \
             dt1={dt1} -> {decayed_low}, dt2={dt2} -> {decayed_high}"
        );
    }

    /// Identity: a zero rate or a zero dt yields `factor == 1`, leaving the
    /// intensity unchanged for any in-range `v`.
    #[test]
    fn prop7_zero_rate_or_zero_dt_is_identity(
        v in 0.0f32..=1.0,
        rate in 0.0f32..=10.0,
        dt in 0.0f32..=0.1,
    ) {
        let zero_rate = decay_cell(v, 0.0, dt);
        let zero_dt = decay_cell(v, rate, 0.0);

        prop_assert!(
            (zero_rate - v).abs() < EPS,
            "zero rate must be identity: v={v}, dt={dt}, result={zero_rate}"
        );
        prop_assert!(
            (zero_dt - v).abs() < EPS,
            "zero dt must be identity: v={v}, rate={rate}, result={zero_dt}"
        );
    }

    /// Robustness: when `rate*dt > 1` the factor clamps to 0, so the result is
    /// pinned to 0 (and therefore in range and never above the input), even for
    /// degenerate rate/dt combinations outside the normal frame budget.
    #[test]
    fn prop7_extreme_rate_dt_clamps_to_zero(
        v in 0.0f32..=1.0,
        rate in 1.5f32..=100.0,
        dt in 1.0f32..=10.0,
    ) {
        // rate >= 1.5 and dt >= 1.0 => rate*dt >= 1.5 > 1 => factor clamps to 0.
        let decayed = decay_cell(v, rate, dt);

        prop_assert!(
            decayed.is_finite(),
            "extreme decayed value must be finite: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
        prop_assert!(
            (0.0..=1.0).contains(&decayed),
            "extreme decayed value must stay in [0, 1]: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
        prop_assert!(
            decayed <= v + EPS,
            "extreme decay must not increase intensity: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
        prop_assert!(
            decayed.abs() < EPS,
            "rate*dt > 1 must clamp the factor to 0: v={v}, rate={rate}, dt={dt}, decayed={decayed}"
        );
    }
}
