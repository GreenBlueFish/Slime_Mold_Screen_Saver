// Feature: slime-mold-screensaver, Task 6.11
// Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.7, 5.8, 5.9
//
// Example-based unit tests for the pure `sim_math` functions. These complement
// the property-based tests with concrete edge cases and exact expected values.

use slime_mold_screensaver::sim::sim_math::{
    decay_cell, diffuse_cell, move_and_reflect, sense_sample, steer, tie_break_left,
};
use slime_mold_screensaver::sim::{TrailView, Vec2};

/// Float approximate-equality helper.
fn approx(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-5, "{a} vs {b}");
}

/// Build a [`TrailView`] over a borrowed intensity slice. The caller keeps the
/// backing `Vec` alive for the duration of the test.
fn view<'a>(width: u32, height: u32, intensity: &'a [f32]) -> TrailView<'a> {
    assert_eq!(intensity.len(), (width as usize) * (height as usize));
    TrailView {
        width,
        height,
        intensity,
    }
}

// ---------------------------------------------------------------------------
// sense_sample (R5.1)
// ---------------------------------------------------------------------------

#[test]
fn sense_sample_uniform_map_returns_uniform_value() {
    // A 4x4 map filled with 0.5. Any pos, any size, must return 0.5.
    let data = vec![0.5f32; 16];
    let v = view(4, 4, &data);

    approx(sense_sample(&v, Vec2::new(1.5, 1.5), 1), 0.5);
    approx(sense_sample(&v, Vec2::new(1.5, 1.5), 3), 0.5);
    approx(sense_sample(&v, Vec2::new(0.0, 0.0), 3), 0.5);
    approx(sense_sample(&v, Vec2::new(3.9, 3.9), 3), 0.5);
}

#[test]
fn sense_sample_size_one_returns_center_cell() {
    // Distinct values in a 3x3 map, row-major (idx = y*width + x):
    //   (0,0)=0.0 (1,0)=0.1 (2,0)=0.2
    //   (0,1)=0.3 (1,1)=0.4 (2,1)=0.5
    //   (0,2)=0.6 (1,2)=0.7 (2,2)=0.8
    let data = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let v = view(3, 3, &data);

    // pos (1.5, 1.5) falls in cell (1,1) => value 0.4.
    approx(sense_sample(&v, Vec2::new(1.5, 1.5), 1), 0.4);
    // pos (2.5, 0.5) falls in cell (2,0) => value 0.2.
    approx(sense_sample(&v, Vec2::new(2.5, 0.5), 1), 0.2);
    // pos (0.5, 2.5) falls in cell (0,2) => value 0.6.
    approx(sense_sample(&v, Vec2::new(0.5, 2.5), 1), 0.6);
}

#[test]
fn sense_sample_out_of_bounds_pos_clamps_to_edge_no_panic() {
    // Same distinct 3x3 map as above.
    let data = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let v = view(3, 3, &data);

    // Far-negative pos clamps the center cell to (0,0). With size 1 that is the
    // top-left corner value 0.0.
    approx(sense_sample(&v, Vec2::new(-1000.0, -1000.0), 1), 0.0);

    // Far-positive pos clamps the center cell to (2,2) => bottom-right 0.8.
    approx(sense_sample(&v, Vec2::new(1000.0, 1000.0), 1), 0.8);

    // A size-3 window centered far off the top-left corner clamps every sample
    // to cell (0,0) => mean is just 0.0 (no panic).
    approx(sense_sample(&v, Vec2::new(-1000.0, -1000.0), 3), 0.0);
}

#[test]
fn sense_sample_empty_map_returns_zero() {
    // width == 0 (and therefore no cells) => 0.0, no indexing.
    let data: Vec<f32> = Vec::new();
    let v = view(0, 0, &data);
    approx(sense_sample(&v, Vec2::new(5.0, 5.0), 3), 0.0);
    approx(sense_sample(&v, Vec2::new(0.0, 0.0), 1), 0.0);
}

#[test]
fn sense_sample_window_larger_than_map_clamps() {
    // 2x2 map with distinct values; mean of all four is 0.25.
    //   (0,0)=0.1 (1,0)=0.2
    //   (0,1)=0.3 (1,1)=0.4  => total 1.0
    let data = vec![0.1f32, 0.2, 0.3, 0.4];
    let v = view(2, 2, &data);

    // A 16x16 window from any interior pos clamps to a 2x2 map. The window is
    // dominated by the clamped edge cells, so the result is a weighted mean of
    // the four values and must stay within their range and not panic.
    let r = sense_sample(&v, Vec2::new(0.5, 0.5), 16);
    assert!(r.is_finite());
    assert!((0.1..=0.4).contains(&r), "mean {r} out of value range");
}

#[test]
fn sense_sample_size_zero_treated_as_one() {
    // size 0 must behave like size 1 (center cell only).
    let data = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let v = view(3, 3, &data);
    // Center cell (1,1) => 0.4 for both size 0 and size 1.
    approx(
        sense_sample(&v, Vec2::new(1.5, 1.5), 0),
        sense_sample(&v, Vec2::new(1.5, 1.5), 1),
    );
    approx(sense_sample(&v, Vec2::new(1.5, 1.5), 0), 0.4);
}

// ---------------------------------------------------------------------------
// steer (R5.2, R5.3, R5.4)
// ---------------------------------------------------------------------------

#[test]
fn steer_all_equal_keeps_heading() {
    // left == forward == right => forward is tied for max => heading unchanged.
    let h = 1.234f32;
    approx(steer(h, 0.5, 0.5, 0.5, 2.0, 0.1, 0, 0), h);
}

#[test]
fn steer_forward_strict_max_keeps_heading() {
    let h = 0.7f32;
    approx(steer(h, 0.2, 0.9, 0.3, 2.0, 0.1, 7, 42), h);
}

#[test]
fn steer_forward_tied_with_left_keeps_heading() {
    // forward tied with left for the max, right lower => forward among max =>
    // heading unchanged (forward-tie rule wins before the left/right tie rule).
    let h = -0.3f32;
    approx(steer(h, 0.8, 0.8, 0.2, 2.0, 0.1, 3, 9), h);
}

#[test]
fn steer_left_strict_max_turns_negative() {
    // left strictly strongest, forward not tied for max => heading - turn*dt.
    let h = 0.0f32;
    let turn = 2.0f32;
    let dt = 0.1f32;
    approx(steer(h, 0.9, 0.2, 0.3, turn, dt, 0, 0), h - turn * dt);
}

#[test]
fn steer_right_strict_max_turns_positive() {
    // right strictly strongest, forward not tied for max => heading + turn*dt.
    let h = 0.0f32;
    let turn = 2.0f32;
    let dt = 0.1f32;
    approx(steer(h, 0.3, 0.2, 0.9, turn, dt, 0, 0), h + turn * dt);
}

#[test]
fn steer_left_right_tie_above_forward_uses_tie_break() {
    // left == right, both strictly above forward => deterministic tie-break
    // decides the sign. Assert the result matches tie_break_left exactly.
    let h = 0.5f32;
    let turn = 2.0f32;
    let dt = 0.1f32;
    let delta = turn * dt;

    for &(idx, frame) in &[(0u32, 0u32), (1, 0), (0, 1), (7, 42), (123, 456)] {
        let expected = if tie_break_left(idx, frame) {
            h - delta
        } else {
            h + delta
        };
        approx(steer(h, 0.8, 0.2, 0.8, turn, dt, idx, frame), expected);
    }
}

#[test]
fn steer_within_tolerance_tie_treated_as_forward_tie() {
    // forward = 0.5, left = 0.5 + 5e-5 is within TOL (1e-4) of forward, so
    // forward counts as tied-for-max => heading unchanged.
    let h = 0.25f32;
    approx(steer(h, 0.5 + 5e-5, 0.5, 0.2, 2.0, 0.1, 0, 0), h);
}

#[test]
fn steer_zero_turn_delta_keeps_heading() {
    // turn * dt == 0 => no rotation regardless of which side is strongest.
    let h = 1.1f32;
    // Left strongest but dt = 0.
    approx(steer(h, 0.9, 0.1, 0.2, 2.0, 0.0, 0, 0), h);
    // Right strongest but turn = 0.
    approx(steer(h, 0.1, 0.1, 0.9, 0.0, 0.1, 0, 0), h);
}

// ---------------------------------------------------------------------------
// move_and_reflect (R5.5, R5.9)
// ---------------------------------------------------------------------------

#[test]
fn move_and_reflect_inside_bounds_no_reflection() {
    // heading 0 => +x (east). From (50,50) move 10 => (60,50), heading ~0.
    let (p, h) = move_and_reflect(Vec2::new(50.0, 50.0), 0.0, 10.0, 1.0, 100.0, 100.0);
    approx(p.x, 60.0);
    approx(p.y, 50.0);
    approx(h, 0.0);
}

#[test]
fn move_and_reflect_right_wall_clamps_and_flips_x() {
    // From (95,50) heading 0, speed 100 => would reach x=195, clamp to 100 and
    // flip the x velocity so the new x-direction points west (cos(h) < 0).
    let (p, h) = move_and_reflect(Vec2::new(95.0, 50.0), 0.0, 100.0, 1.0, 100.0, 100.0);
    approx(p.x, 100.0);
    approx(p.y, 50.0);
    assert!(h.cos() < 0.0, "x-direction not reflected: cos({h}) = {}", h.cos());
}

#[test]
fn move_and_reflect_top_wall_clamps_and_flips_y() {
    // heading PI/2 => +y. From (50,95) speed 100 => would reach y=195, clamp to
    // 100 and flip the y velocity so the new y-direction is negative.
    let (p, h) = move_and_reflect(
        Vec2::new(50.0, 95.0),
        std::f32::consts::FRAC_PI_2,
        100.0,
        1.0,
        100.0,
        100.0,
    );
    approx(p.y, 100.0);
    approx(p.x, 50.0);
    assert!(h.sin() < 0.0, "y-direction not reflected: sin({h}) = {}", h.sin());
}

#[test]
fn move_and_reflect_zero_speed_keeps_pos_and_heading() {
    // Zero speed => position only clamped (already in-bounds) and heading kept.
    let h0 = 0.9f32;
    let (p, h) = move_and_reflect(Vec2::new(42.0, 17.0), h0, 0.0, 1.0, 100.0, 100.0);
    approx(p.x, 42.0);
    approx(p.y, 17.0);
    approx(h, h0);
}

#[test]
fn move_and_reflect_corner_overshoot_stays_in_bounds() {
    // From (99,99) heading 45deg with a big speed, both axes overshoot and must
    // clamp to the far corner (100,100); the result stays in-bounds.
    let (p, h) = move_and_reflect(
        Vec2::new(99.0, 99.0),
        std::f32::consts::FRAC_PI_4,
        1000.0,
        1.0,
        100.0,
        100.0,
    );
    approx(p.x, 100.0);
    approx(p.y, 100.0);
    assert!((0.0..=100.0).contains(&p.x));
    assert!((0.0..=100.0).contains(&p.y));
    // Both velocity components flipped => new direction points back inward.
    assert!(h.cos() < 0.0 && h.sin() < 0.0, "corner not reflected inward: {h}");
}

// ---------------------------------------------------------------------------
// decay_cell (R5.7)
// ---------------------------------------------------------------------------

#[test]
fn decay_cell_no_decay_cases() {
    // rate 0 => factor 1 => value unchanged.
    approx(decay_cell(1.0, 0.0, 0.1), 1.0);
    // dt 0 => factor 1 => value unchanged.
    approx(decay_cell(0.73, 0.5, 0.0), 0.73);
}

#[test]
fn decay_cell_partial_decay() {
    // factor = 1 - 0.5*0.1 = 0.95 => 1.0 * 0.95 = 0.95.
    approx(decay_cell(1.0, 0.5, 0.1), 0.95);
}

#[test]
fn decay_cell_factor_clamps_to_zero() {
    // 1 - 100*1 = -99 clamps to 0 => 0.0.
    approx(decay_cell(1.0, 100.0, 1.0), 0.0);
}

#[test]
fn decay_cell_zero_input_stays_zero() {
    approx(decay_cell(0.0, 0.5, 0.1), 0.0);
    approx(decay_cell(0.0, 100.0, 1.0), 0.0);
}

// ---------------------------------------------------------------------------
// diffuse_cell (R5.8)
// ---------------------------------------------------------------------------

#[test]
fn diffuse_cell_halfway_toward_neighbor() {
    // rate*dt = 5*0.1 = 0.5 => move halfway from 0.0 toward 1.0 => 0.5.
    approx(diffuse_cell(0.0, 1.0, 5.0, 0.1), 0.5);
}

#[test]
fn diffuse_cell_equal_neighbor_no_change() {
    // center == neighbor_mean => unchanged regardless of fraction.
    approx(diffuse_cell(0.4, 0.4, 5.0, 0.1), 0.4);
    approx(diffuse_cell(0.4, 0.4, 100.0, 1.0), 0.4);
}

#[test]
fn diffuse_cell_fraction_clamps_to_one() {
    // rate*dt = 100 clamps to 1 => result equals the neighbor mean.
    approx(diffuse_cell(0.2, 0.8, 100.0, 1.0), 0.8);
}

#[test]
fn diffuse_cell_zero_rate_keeps_center() {
    // rate 0 => fraction 0 => center unchanged.
    approx(diffuse_cell(0.37, 0.9, 0.0, 0.1), 0.37);
}

// ---------------------------------------------------------------------------
// tie_break_left (R5.4)
// ---------------------------------------------------------------------------

#[test]
fn tie_break_left_is_deterministic() {
    // Same inputs => same output every time.
    for &(idx, frame) in &[(0u32, 0u32), (1, 2), (7, 42), (999, 1000)] {
        let a = tie_break_left(idx, frame);
        let b = tie_break_left(idx, frame);
        assert_eq!(a, b, "non-deterministic for ({idx},{frame})");
    }
}

#[test]
fn tie_break_left_is_not_constant() {
    // Over a small range it must produce both true and false (it is a hash, not
    // a constant), so neither branch of the tie-break is dead.
    let mut saw_true = false;
    let mut saw_false = false;
    for frame in 0..100u32 {
        if tie_break_left(0, frame) {
            saw_true = true;
        } else {
            saw_false = true;
        }
    }
    assert!(saw_true, "tie_break_left never returned true over 0..100");
    assert!(saw_false, "tie_break_left never returned false over 0..100");
}
