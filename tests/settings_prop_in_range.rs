//! Property-based tests for the validating settings loader.
//!
//! Feature: slime-mold-screensaver, Property 1
//! Property 1: Settings validation yields in-range, fully-populated settings.
//! Validates: Requirements 7.5, 7.6, 7.7, 7.8, 6.1, 6.2, 6.4, 6.7, 4.2, 3.3, 3.4, 3.5
//!
//! For ANY arbitrary raw settings input (completely arbitrary strings, as well
//! as structured JSON objects with random/missing/wrong-typed/out-of-range
//! fields and species arrays of varying length), the `Settings` returned by
//! `load_settings` has every field present and within its documented range, and
//! `species.len()` is within `1..=8`.
//!
//! This lives in its own integration-test crate so it never collides with the
//! unit tests in `src/settings.rs` or with other concurrently-authored test
//! files. It exercises the public API only.
//!
//! The loader takes a `&Path`, so each case writes its generated contents to a
//! unique temp file under `std::env::temp_dir()` (keyed on pid + an atomic
//! counter so parallel proptest cases never clash), calls `load_settings` on it,
//! then best-effort removes the file. The real `%APPDATA%` config is never
//! touched: `default_path()` is never called and only temp paths are used.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use proptest::prelude::*;
use serde_json::{json, Value};

use slime_mold_screensaver::settings::{
    self, ranges, BackendPreference, MonitorMode, Settings, Species,
};

/// Monotonic per-process counter so each generated temp file has a unique name
/// even across parallel proptest worker threads.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Build a unique temp path for one test case under the OS temp directory.
fn unique_temp_path() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!("slime_settings_prop_{}_{}.json", std::process::id(), n);
    std::env::temp_dir().join(name)
}

/// Write `contents` to a fresh temp file, run the loader, remove the file
/// (best-effort), and return the validated `Settings`.
fn load_from_contents(contents: &str) -> Settings {
    let path = unique_temp_path();
    std::fs::write(&path, contents).expect("temp settings file must be writable");
    let settings = settings::load_settings(&path);
    let _ = std::fs::remove_file(&path);
    settings
}

/// Assert an `f32` lies within an inclusive `(min, max)` range and is finite.
fn assert_f32_in(value: f32, range: (f32, f32), field: &str) -> Result<(), TestCaseError> {
    prop_assert!(
        value.is_finite(),
        "{field} = {value} is not finite"
    );
    prop_assert!(
        value >= range.0 && value <= range.1,
        "{field} = {value} out of range [{}, {}]",
        range.0,
        range.1
    );
    Ok(())
}

/// Assert a `u32` lies within an inclusive `(min, max)` range.
fn assert_u32_in(value: u32, range: (u32, u32), field: &str) -> Result<(), TestCaseError> {
    prop_assert!(
        value >= range.0 && value <= range.1,
        "{field} = {value} out of range [{}, {}]",
        range.0,
        range.1
    );
    Ok(())
}

/// The core Property 1 assertion: every field present and in range, species
/// count within 1..=8, all f32s finite. Factored out so every generator strategy
/// shares one source of truth.
fn assert_valid_settings(s: &Settings) -> Result<(), TestCaseError> {
    // Species count within 1..=8 (R6.1, R6.2, R6.7).
    let (count_min, count_max) = ranges::SPECIES_COUNT;
    prop_assert!(
        s.species.len() >= count_min && s.species.len() <= count_max,
        "species.len() = {} not within {count_min}..={count_max}",
        s.species.len()
    );

    // Global scalar fields (R4.2, R3.3, R3.4, R3.5).
    assert_f32_in(
        s.global.resolution_scale,
        ranges::RESOLUTION_SCALE,
        "global.resolution_scale",
    )?;
    assert_u32_in(
        s.global.cpu_reduced_resolution[0],
        ranges::CPU_REDUCED_WIDTH,
        "global.cpu_reduced_resolution[0]",
    )?;
    assert_u32_in(
        s.global.cpu_reduced_resolution[1],
        ranges::CPU_REDUCED_HEIGHT,
        "global.cpu_reduced_resolution[1]",
    )?;
    assert_u32_in(
        s.global.cpu_reduced_agent_count,
        ranges::CPU_REDUCED_AGENT_COUNT,
        "global.cpu_reduced_agent_count",
    )?;

    // Enum fields are always one of their variants by type; assert reachability
    // so the match is exercised and both arms are considered valid.
    match s.global.backend_preference {
        BackendPreference::Gpu | BackendPreference::Cpu => {}
    }
    match s.global.monitor_mode {
        MonitorMode::PerMonitor | MonitorMode::PrimaryOnly => {}
    }

    // Per-species fields (R6.4).
    for (idx, sp) in s.species.iter().enumerate() {
        assert_species_valid(idx, sp)?;
    }

    Ok(())
}

/// Validate one species' fields against their documented ranges.
fn assert_species_valid(idx: usize, sp: &Species) -> Result<(), TestCaseError> {
    assert_f32_in(sp.move_speed, ranges::MOVE_SPEED, &format!("species[{idx}].move_speed"))?;
    assert_f32_in(sp.turn_speed, ranges::TURN_SPEED, &format!("species[{idx}].turn_speed"))?;
    assert_f32_in(
        sp.sensor_angle,
        ranges::SENSOR_ANGLE,
        &format!("species[{idx}].sensor_angle"),
    )?;
    assert_f32_in(
        sp.sensor_distance,
        ranges::SENSOR_DISTANCE,
        &format!("species[{idx}].sensor_distance"),
    )?;
    assert_u32_in(
        sp.sensor_size,
        ranges::SENSOR_SIZE,
        &format!("species[{idx}].sensor_size"),
    )?;
    assert_f32_in(
        sp.trail_deposit_weight,
        ranges::TRAIL_DEPOSIT_WEIGHT,
        &format!("species[{idx}].trail_deposit_weight"),
    )?;
    assert_f32_in(
        sp.trail_decay_rate,
        ranges::TRAIL_DECAY_RATE,
        &format!("species[{idx}].trail_decay_rate"),
    )?;
    assert_f32_in(
        sp.trail_diffuse_rate,
        ranges::TRAIL_DIFFUSE_RATE,
        &format!("species[{idx}].trail_diffuse_rate"),
    )?;
    for (c, channel) in sp.color.iter().enumerate() {
        assert_f32_in(
            *channel,
            ranges::COLOR_CHANNEL,
            &format!("species[{idx}].color[{c}]"),
        )?;
    }
    assert_u32_in(
        sp.agent_count,
        ranges::AGENT_COUNT,
        &format!("species[{idx}].agent_count"),
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Generators.
//
// We want three overlapping sources of "arbitrary raw input":
//   (a) completely arbitrary strings — most are invalid JSON, so the loader
//       returns defaults, which must still be valid (R7.4).
//   (b) structured global objects with per-field values that are sometimes in
//       range, sometimes out of range, sometimes wrong-typed, sometimes missing
//       (R7.5, R7.6, R7.7).
//   (c) species arrays of length 0..12 — exercising the 0 -> default-set branch
//       (R6.7), the 1..=8 passthrough (R6.1), and the >8 clamp (R6.2), with
//       each species field independently randomized/wrong-typed/missing.
// ---------------------------------------------------------------------------

/// A JSON value that is sometimes a number (in or out of range), sometimes a
/// wrong type (string / bool), and sometimes absent (`Value::Null` stands in
/// for "field omitted" — the loader treats null and missing identically).
fn arb_number_field() -> impl Strategy<Value = Value> {
    prop_oneof![
        // Plausible, likely in-range numbers.
        (-10.0f64..300.0).prop_map(|n| json!(n)),
        // Wildly out-of-range magnitudes (both signs).
        (-1.0e9f64..1.0e9).prop_map(|n| json!(n)),
        // Non-finite-ish extreme integers.
        any::<i64>().prop_map(|n| json!(n)),
        // Wrong type: a string.
        "[a-z]{0,6}".prop_map(Value::String),
        // Wrong type: a boolean.
        any::<bool>().prop_map(Value::Bool),
        // Missing / null.
        Just(Value::Null),
    ]
}

/// A JSON value for a `u32`-typed field, with similar in/out/wrong-type mix.
fn arb_uint_field() -> impl Strategy<Value = Value> {
    prop_oneof![
        (0u64..100_000).prop_map(|n| json!(n)),
        any::<u64>().prop_map(|n| json!(n)),
        // Negative numbers are invalid for u32 fields.
        (-1_000_000i64..0).prop_map(|n| json!(n)),
        "[a-z]{0,6}".prop_map(Value::String),
        any::<bool>().prop_map(Value::Bool),
        Just(Value::Null),
    ]
}

/// A JSON value for a `[f32; N]` array field: sometimes a correct-length array,
/// sometimes wrong length, sometimes wrong type, sometimes missing.
fn arb_array_field(len: usize) -> impl Strategy<Value = Value> {
    prop_oneof![
        proptest::collection::vec(arb_number_field(), len).prop_map(Value::Array),
        // Wrong length (0..=len+2).
        proptest::collection::vec(arb_number_field(), 0..=(len + 2)).prop_map(Value::Array),
        "[a-z]{0,6}".prop_map(Value::String),
        any::<f64>().prop_map(|n| json!(n)),
        Just(Value::Null),
    ]
}

/// A randomized `global` object. Keys are sometimes present, sometimes not; when
/// present, values are drawn from the mixed strategies above. `backendPreference`
/// and `monitorMode` are sometimes valid strings, sometimes garbage.
fn arb_global() -> impl Strategy<Value = Value> {
    (
        arb_number_field(),
        prop_oneof![
            Just(json!("gpu")),
            Just(json!("cpu")),
            "[a-z]{0,6}".prop_map(Value::String),
            Just(Value::Null),
        ],
        prop_oneof![
            Just(json!("perMonitor")),
            Just(json!("primaryOnly")),
            "[a-z]{0,6}".prop_map(Value::String),
            Just(Value::Null),
        ],
        arb_array_field(2),
        arb_uint_field(),
    )
        .prop_map(
            |(resolution_scale, backend, monitor, cpu_res, cpu_agents)| {
                json!({
                    "resolutionScale": resolution_scale,
                    "backendPreference": backend,
                    "monitorMode": monitor,
                    "cpuReducedResolution": cpu_res,
                    "cpuReducedAgentCount": cpu_agents,
                })
            },
        )
}

/// A randomized single species object with each field independently mixed.
fn arb_species() -> impl Strategy<Value = Value> {
    prop_oneof![
        // Mostly: an object with a random set of fields.
        (
            arb_number_field(),
            arb_number_field(),
            arb_number_field(),
            arb_number_field(),
            arb_uint_field(),
            arb_number_field(),
            arb_number_field(),
            arb_number_field(),
            arb_array_field(3),
            arb_uint_field(),
        )
            .prop_map(
                |(
                    move_speed,
                    turn_speed,
                    sensor_angle,
                    sensor_distance,
                    sensor_size,
                    deposit,
                    decay,
                    diffuse,
                    color,
                    agent_count,
                )| {
                    json!({
                        "moveSpeed": move_speed,
                        "turnSpeed": turn_speed,
                        "sensorAngle": sensor_angle,
                        "sensorDistance": sensor_distance,
                        "sensorSize": sensor_size,
                        "trailDepositWeight": deposit,
                        "trailDecayRate": decay,
                        "trailDiffuseRate": diffuse,
                        "color": color,
                        "agentCount": agent_count,
                    })
                },
            ),
        // Occasionally: a non-object entry (wrong type) -> default species.
        Just(json!("not-an-object")),
        Just(Value::Null),
        Just(json!(42)),
    ]
}

/// A structured settings document: random global + a species array whose length
/// ranges over 0..12 so we hit the empty -> default-set, in-range, and >8 clamp
/// branches.
fn arb_structured_doc() -> impl Strategy<Value = String> {
    (
        arb_global(),
        proptest::collection::vec(arb_species(), 0..12),
    )
        .prop_map(|(global, species)| {
            json!({
                "global": global,
                "species": species,
            })
            .to_string()
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- (a) Completely arbitrary strings --------------------------------
    // Most are invalid JSON; the loader must fall back to valid defaults and
    // never produce an out-of-range or under/over-populated Settings.
    #[test]
    fn arbitrary_string_yields_valid_settings(raw in ".*") {
        let settings = load_from_contents(&raw);
        assert_valid_settings(&settings)?;
    }

    // --- (b)+(c) Structured JSON with randomized fields and species array --
    // Random global fields (in/out/wrong-type/missing) and a species array of
    // length 0..12 exercising the 0 -> default, passthrough, and >8 clamp paths.
    #[test]
    fn structured_doc_yields_valid_settings(doc in arb_structured_doc()) {
        let settings = load_from_contents(&doc);
        assert_valid_settings(&settings)?;
    }

    // --- Arbitrary JSON values at the top level --------------------------
    // Feed valid-but-structurally-wrong JSON (arrays, scalars, objects with
    // unexpected shapes) to confirm the loader still returns valid Settings.
    #[test]
    fn arbitrary_json_value_yields_valid_settings(
        shape in prop_oneof![
            arb_global().prop_map(|g| json!({ "global": g })),
            arb_species().prop_map(|s| json!({ "species": [s] })),
            Just(json!([])),
            Just(json!(0)),
            Just(json!("string")),
            arb_global(),
        ],
    ) {
        let settings = load_from_contents(&shape.to_string());
        assert_valid_settings(&settings)?;
    }
}
