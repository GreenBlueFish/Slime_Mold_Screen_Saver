//! Property-based test: the settings validator reaches a fixed point.
//!
//! Feature: slime-mold-screensaver, Property 2
//! Property 2: For ANY raw settings input, validating it once and then
//! validating the serialized result again produces an equal `Settings` value —
//! validation is idempotent (reaches a fixed point).
//! Validates: Requirements 7.5, 7.6, 7.7
//!
//! This lives in its own integration-test crate so it never collides with the
//! `#[cfg(test)]` unit tests inside `src/settings.rs`. It exercises the public
//! API only (`load_settings`), and it never touches the real `%APPDATA%`
//! location: every case reads and writes unique files under the OS temp dir.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use proptest::prelude::*;
use serde_json::{json, Value};
use slime_mold_screensaver::settings::{load_settings, Settings};

/// Process-wide counter so concurrently-running proptest cases never share a
/// temp path. Combined with the process id it yields a unique file name.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Build a fresh, unique temp path. The file does not yet exist; the caller
/// writes to it. Using only `std::env::temp_dir()` keeps us far away from the
/// real settings location resolved by `settings::default_path()`.
fn unique_temp_path() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!(
        "slime_mold_settings_idem_{}_{}.json",
        std::process::id(),
        n
    );
    std::env::temp_dir().join(name)
}

/// Write `contents` to a brand-new unique temp file and `load_settings` from it.
/// The temp file is removed best-effort afterwards.
fn load_from_contents(contents: &str) -> Settings {
    let path = unique_temp_path();
    std::fs::write(&path, contents).expect("write temp settings file");
    let settings = load_settings(&path);
    let _ = std::fs::remove_file(&path);
    settings
}

// --- Generators ----------------------------------------------------------

/// A JSON value that ranges over the interesting shapes a field might take:
/// missing is modelled by `Null`, plus wrong types and out-of-range numbers.
fn arb_json_scalar() -> impl Strategy<Value = Value> {
    prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::Bool),
        // In-range-ish and wildly out-of-range floats, plus non-finite handled
        // by the validator. Keep finite here; the validator clamps ranges.
        (-100.0f64..2000.0).prop_map(|f| json!(f)),
        (0u64..20_000_000).prop_map(|u| json!(u)),
        ".*".prop_map(Value::String),
    ]
}

/// A randomized "global" object: each key independently present/absent and of a
/// random (possibly wrong) type, so the validator must default-fill and clamp.
fn arb_global() -> impl Strategy<Value = Value> {
    (
        arb_json_scalar(),
        prop_oneof![Just(json!("gpu")), Just(json!("cpu")), ".*".prop_map(Value::String)],
        prop_oneof![
            Just(json!("perMonitor")),
            Just(json!("primaryOnly")),
            ".*".prop_map(Value::String)
        ],
        prop::collection::vec(0u64..10000, 0..4),
        arb_json_scalar(),
    )
        .prop_map(|(scale, backend, monitor, res, agents)| {
            json!({
                "resolutionScale": scale,
                "backendPreference": backend,
                "monitorMode": monitor,
                "cpuReducedResolution": res,
                "cpuReducedAgentCount": agents,
            })
        })
}

/// A randomized single-species object with every field present but of random
/// type/range, exercising per-field defaulting and clamping (R6.4).
fn arb_species() -> impl Strategy<Value = Value> {
    (
        (
            arb_json_scalar(),
            arb_json_scalar(),
            arb_json_scalar(),
            arb_json_scalar(),
            arb_json_scalar(),
        ),
        (
            arb_json_scalar(),
            arb_json_scalar(),
            arb_json_scalar(),
            prop::collection::vec(-1.0f64..2.0, 0..5),
            arb_json_scalar(),
        ),
    )
        .prop_map(
            |(
                (mv, turn, angle, dist, size),
                (deposit, decay, diffuse, color, agents),
            )| {
                json!({
                    "moveSpeed": mv,
                    "turnSpeed": turn,
                    "sensorAngle": angle,
                    "sensorDistance": dist,
                    "sensorSize": size,
                    "trailDepositWeight": deposit,
                    "trailDecayRate": decay,
                    "trailDiffuseRate": diffuse,
                    "color": color,
                    "agentCount": agents,
                })
            },
        )
}

/// A full structured settings document: optional global, species array of
/// length 0..12 (deliberately spanning the empty case and the >8 clamp).
fn arb_structured_doc() -> impl Strategy<Value = String> {
    (
        prop::option::of(arb_global()),
        prop::collection::vec(arb_species(), 0..12),
    )
        .prop_map(|(global, species)| {
            let mut obj = serde_json::Map::new();
            if let Some(g) = global {
                obj.insert("global".to_string(), g);
            }
            obj.insert("species".to_string(), Value::Array(species));
            serde_json::to_string(&Value::Object(obj)).expect("serialize structured doc")
        })
}

/// The full input space: arbitrary raw bytes/strings (most of which fail to
/// parse and fall back to defaults) OR structured JSON documents.
fn arb_input() -> impl Strategy<Value = String> {
    prop_oneof![
        // Arbitrary text — usually unparseable, exercising the parse-failure
        // default path.
        ".*",
        arb_structured_doc(),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- Property 2: validation reaches a fixed point --------------------
    // Validate ANY input once, serialize the strict result, then validate that
    // serialized JSON again. The second validation must be a no-op: s1 == s2.
    #[test]
    fn validation_is_idempotent(input in arb_input()) {
        let s1 = load_from_contents(&input);

        // The "serialized result": a strict, already-valid Settings written
        // back out as JSON (camelCase serde field names).
        let serialized = serde_json::to_string(&s1).expect("serialize validated settings");

        let s2 = load_from_contents(&serialized);

        // Re-validating an already-validated value changes nothing.
        prop_assert_eq!(s1, s2);
    }
}
