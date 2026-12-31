//! Example-based unit tests for the validating settings loader
//! (`settings::load_settings`) covering concrete loader edge cases.
//!
//! Feature: slime-mold-screensaver, Task 4.6
//! Requirements: 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 6.2, 6.4, 6.7, 3.3, 3.4, 3.5, 4.2
//!
//! These are deliberately example-based (not property-based). Expected values
//! are matched to the actual implementation in `src/settings.rs`:
//! - A missing file is seeded with defaults and `Settings::default()` returned.
//! - Unparseable JSON or an fs error folds to `Settings::default()`.
//! - The loader only reads the `global` and `species` top-level keys; anything
//!   missing, wrong-typed, or out of range is replaced with the documented
//!   default (and logged) rather than rejected.
//! - 0 species -> exactly one default species; > 8 species -> the first 8.
//!
//! Each test writes its fixture to a UNIQUE temp path so the suite is safe to
//! run in parallel, and best-effort deletes the file afterward. Note test #1
//! relies on `load_settings` writing a defaults file to the (temp) path, so a
//! temp path — never the real `%APPDATA%` default_path — is used throughout.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use slime_mold_screensaver::settings::{
    self, load_settings, ranges, BackendPreference, GlobalSettings, MonitorMode, Settings, Species,
};

/// Per-process monotonic counter so each temp fixture path is unique even when
/// tests run concurrently on the same process id.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temp file path guard that best-effort deletes the file on drop. Using a
/// guard (rather than an explicit call) means the file is cleaned up even if an
/// assertion panics mid-test.
struct TempPath {
    path: PathBuf,
}

impl TempPath {
    /// Build a unique temp path: `<temp_dir>/slime_settings_<pid>_<n>.json`.
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("slime_settings_{}_{}.json", std::process::id(), n);
        TempPath {
            path: std::env::temp_dir().join(name),
        }
    }

    /// Write `contents` to the temp path, creating/overwriting it.
    fn write(&self, contents: &str) {
        std::fs::write(&self.path, contents).expect("failed to write temp settings fixture");
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        // Best-effort cleanup; ignore errors (file may never have been created).
        let _ = std::fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// 1. Nonexistent path -> Settings::default() and a defaults file is seeded.
//    (R7.2)
// ---------------------------------------------------------------------------

#[test]
fn nonexistent_path_returns_defaults() {
    let tmp = TempPath::new();
    // Ensure the file does not exist before the call.
    let _ = std::fs::remove_file(tmp.path());
    assert!(
        !tmp.path().exists(),
        "precondition: fixture path must not exist yet"
    );

    let got = load_settings(tmp.path());

    assert_eq!(
        got,
        Settings::default(),
        "missing file must yield Settings::default()"
    );
    // The loader seeds a defaults file at the path (R7.2).
    assert!(
        tmp.path().exists(),
        "load_settings should seed a defaults file when the path is missing"
    );
    // And that seeded file round-trips back to defaults.
    let reloaded = load_settings(tmp.path());
    assert_eq!(
        reloaded,
        Settings::default(),
        "the seeded defaults file must reload as Settings::default()"
    );
}

// ---------------------------------------------------------------------------
// 2. Empty file / invalid JSON -> Settings::default(). (R7.4)
// ---------------------------------------------------------------------------

#[test]
fn invalid_json_returns_defaults() {
    let tmp = TempPath::new();
    tmp.write("not json {{{");

    let got = load_settings(tmp.path());

    assert_eq!(
        got,
        Settings::default(),
        "unparseable JSON must fold to Settings::default()"
    );
}

#[test]
fn empty_file_returns_defaults() {
    let tmp = TempPath::new();
    tmp.write("");

    let got = load_settings(tmp.path());

    assert_eq!(
        got,
        Settings::default(),
        "an empty file is not valid JSON and must fold to defaults"
    );
}

// ---------------------------------------------------------------------------
// 3. Valid JSON but missing fields -> all defaults; empty species -> one
//    default species. (R6.7, R7.5)
// ---------------------------------------------------------------------------

#[test]
fn empty_object_returns_all_defaults() {
    let tmp = TempPath::new();
    tmp.write("{}");

    let got = load_settings(tmp.path());

    assert_eq!(
        got,
        Settings::default(),
        "`{{}}` has no global/species keys, so every field defaults"
    );
}

#[test]
fn empty_global_and_species_returns_defaults() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global":{},"species":[]}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global,
        GlobalSettings::default(),
        "empty global object -> all global defaults"
    );
    assert_eq!(
        got.species.len(),
        1,
        "empty species array -> exactly one default species (R6.7)"
    );
    assert_eq!(
        got.species[0],
        Species::default_species(),
        "the single species must be the built-in default species"
    );
}

// ---------------------------------------------------------------------------
// 4. {"species": []} (zero species) -> one default species. (R6.7)
// ---------------------------------------------------------------------------

#[test]
fn zero_species_yields_one_default_species() {
    let tmp = TempPath::new();
    tmp.write(r#"{"species": []}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.species.len(),
        1,
        "zero species must become exactly one default species (R6.7)"
    );
    assert_eq!(got.species[0], Species::default_species());
    // Global was absent entirely -> all global defaults.
    assert_eq!(got.global, GlobalSettings::default());
}

// ---------------------------------------------------------------------------
// 5. More than 8 species -> clamped to exactly 8. (R6.2)
// ---------------------------------------------------------------------------

#[test]
fn more_than_eight_species_clamped_to_eight() {
    let tmp = TempPath::new();
    // 10 minimal (empty) species objects; each empty object -> default species.
    let species: Vec<String> = (0..10).map(|_| "{}".to_string()).collect();
    let json = format!(r#"{{"species": [{}]}}"#, species.join(","));
    tmp.write(&json);

    let got = load_settings(tmp.path());

    let (_min, max) = ranges::SPECIES_COUNT;
    assert_eq!(max, 8, "sanity: the documented max species count is 8");
    assert_eq!(
        got.species.len(),
        8,
        "10 species must clamp to exactly 8 (R6.2)"
    );
    for (i, s) in got.species.iter().enumerate() {
        assert_eq!(
            *s,
            Species::default_species(),
            "clamped species[{i}] came from an empty object, so it is the default species"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Out-of-range global resolutionScale -> default 1.0. (R7.7 / R4.2)
// ---------------------------------------------------------------------------

#[test]
fn resolution_scale_above_max_defaults() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"resolutionScale": 5.0}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.resolution_scale, ranges::RESOLUTION_SCALE_DEFAULT,
        "resolutionScale=5.0 is above the max 1.0 and must default to 1.0 (R4.2)"
    );
    assert_eq!(
        got.global.resolution_scale, 1.0,
        "the documented default resolutionScale is 1.0"
    );
}

#[test]
fn resolution_scale_below_min_defaults() {
    let tmp = TempPath::new();
    // 0.05 is below the documented min of 0.1.
    tmp.write(r#"{"global": {"resolutionScale": 0.05}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.resolution_scale, ranges::RESOLUTION_SCALE_DEFAULT,
        "resolutionScale=0.05 is below the min 0.1 and must default to 1.0 (R4.2)"
    );
}

// ---------------------------------------------------------------------------
// 7. Wrong-typed global field -> default. (R7.6)
// ---------------------------------------------------------------------------

#[test]
fn resolution_scale_wrong_type_defaults() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"resolutionScale": "big"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.resolution_scale, ranges::RESOLUTION_SCALE_DEFAULT,
        "a string resolutionScale is not a number and must default to 1.0 (R7.6)"
    );
}

// ---------------------------------------------------------------------------
// 8. Out-of-range per-species field -> default for that field; valid sibling
//    fields in the same species preserved. (R6.4)
// ---------------------------------------------------------------------------

#[test]
fn species_sensor_size_out_of_range_defaults_other_fields_kept() {
    let tmp = TempPath::new();
    // sensorSize=999 is above max 16 -> default 1. moveSpeed=123.0 is within
    // [0, 1000] and must be preserved as-is.
    tmp.write(
        r#"{"species": [{"sensorSize": 999, "moveSpeed": 123.0, "turnSpeed": 7.5}]}"#,
    );

    let got = load_settings(tmp.path());

    assert_eq!(got.species.len(), 1, "one species in, one species out");
    let s = &got.species[0];
    assert_eq!(
        s.sensor_size, ranges::SENSOR_SIZE_DEFAULT,
        "sensorSize=999 is out of range and must default to {} (R6.4)",
        ranges::SENSOR_SIZE_DEFAULT
    );
    assert_eq!(s.sensor_size, 1, "documented default sensor_size is 1");
    assert_eq!(
        s.move_speed, 123.0,
        "a valid in-range moveSpeed must be preserved exactly"
    );
    assert_eq!(
        s.turn_speed, 7.5,
        "a valid in-range turnSpeed must be preserved exactly"
    );
    // A field we did not specify falls back to its default silently.
    assert_eq!(
        s.agent_count, ranges::AGENT_COUNT_DEFAULT,
        "an absent agentCount defaults"
    );
}

#[test]
fn species_in_range_move_speed_kept() {
    let tmp = TempPath::new();
    tmp.write(r#"{"species": [{"moveSpeed": 123.0}]}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.species[0].move_speed, 123.0,
        "moveSpeed=123.0 is within [0, 1000] and must be kept as-is"
    );
}

// ---------------------------------------------------------------------------
// 9. backendPreference / monitorMode parsing. (R3.3, R3.4, R3.5)
// ---------------------------------------------------------------------------

#[test]
fn invalid_backend_preference_defaults_to_gpu() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"backendPreference": "quantum"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.backend_preference,
        BackendPreference::Gpu,
        "an unrecognized backendPreference must default to Gpu (R3.3)"
    );
}

#[test]
fn valid_backend_preference_cpu_parses() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"backendPreference": "cpu"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.backend_preference,
        BackendPreference::Cpu,
        "backendPreference=\"cpu\" must parse to Cpu (R3.4)"
    );
}

#[test]
fn invalid_monitor_mode_defaults_to_per_monitor() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"monitorMode": "sideways"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.monitor_mode,
        MonitorMode::PerMonitor,
        "an unrecognized monitorMode must default to PerMonitor (R3.5)"
    );
}

#[test]
fn valid_monitor_mode_primary_only_parses() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"monitorMode": "primaryOnly"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.monitor_mode,
        MonitorMode::PrimaryOnly,
        "monitorMode=\"primaryOnly\" must parse to PrimaryOnly (R3.5)"
    );
}

// ---------------------------------------------------------------------------
// 10. cpuReducedResolution shape handling. (R7.6, R4.2)
// ---------------------------------------------------------------------------

#[test]
fn cpu_reduced_resolution_wrong_shape_array_defaults() {
    let tmp = TempPath::new();
    // A one-element array is not a [width, height] pair -> default [640, 360].
    tmp.write(r#"{"global": {"cpuReducedResolution": [640]}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.cpu_reduced_resolution,
        ranges::CPU_REDUCED_RESOLUTION_DEFAULT,
        "a one-element cpuReducedResolution is not a pair and must default"
    );
    assert_eq!(
        got.global.cpu_reduced_resolution,
        [640, 360],
        "documented default cpuReducedResolution is [640, 360]"
    );
}

#[test]
fn cpu_reduced_resolution_wrong_type_defaults() {
    let tmp = TempPath::new();
    tmp.write(r#"{"global": {"cpuReducedResolution": "x"}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.cpu_reduced_resolution,
        ranges::CPU_REDUCED_RESOLUTION_DEFAULT,
        "a string cpuReducedResolution must default to [640, 360]"
    );
}

#[test]
fn cpu_reduced_resolution_valid_pair_kept() {
    let tmp = TempPath::new();
    // [800, 600] is within width [160, 7680] and height [90, 4320].
    tmp.write(r#"{"global": {"cpuReducedResolution": [800, 600]}}"#);

    let got = load_settings(tmp.path());

    assert_eq!(
        got.global.cpu_reduced_resolution,
        [800, 600],
        "a valid [width, height] pair must be kept as-is"
    );
}

// ---------------------------------------------------------------------------
// 11. A fully-valid complete settings file -> loaded exactly as written. (R7.5)
// ---------------------------------------------------------------------------

#[test]
fn fully_valid_two_species_file_loads_as_written() {
    let tmp = TempPath::new();
    tmp.write(
        r#"{
            "global": {
                "resolutionScale": 0.5,
                "backendPreference": "cpu",
                "monitorMode": "primaryOnly",
                "cpuReducedResolution": [1280, 720],
                "cpuReducedAgentCount": 12345
            },
            "species": [
                {
                    "moveSpeed": 42.0,
                    "turnSpeed": 3.0,
                    "sensorAngle": 0.4,
                    "sensorDistance": 10.0,
                    "sensorSize": 2,
                    "trailDepositWeight": 0.8,
                    "trailDecayRate": 0.3,
                    "trailDiffuseRate": 2.0,
                    "color": [1.0, 0.0, 0.0],
                    "agentCount": 2000000
                },
                {
                    "moveSpeed": 90.0,
                    "turnSpeed": 5.0,
                    "sensorAngle": 0.6,
                    "sensorDistance": 12.0,
                    "sensorSize": 3,
                    "trailDepositWeight": 0.9,
                    "trailDecayRate": 0.4,
                    "trailDiffuseRate": 2.5,
                    "color": [0.0, 0.5, 1.0],
                    "agentCount": 3000000
                }
            ]
        }"#,
    );

    let got = load_settings(tmp.path());

    // Global spot-checks.
    assert_eq!(got.global.resolution_scale, 0.5, "resolutionScale kept");
    assert_eq!(
        got.global.backend_preference,
        BackendPreference::Cpu,
        "backendPreference kept"
    );
    assert_eq!(
        got.global.monitor_mode,
        MonitorMode::PrimaryOnly,
        "monitorMode kept"
    );
    assert_eq!(
        got.global.cpu_reduced_resolution,
        [1280, 720],
        "cpuReducedResolution kept"
    );
    assert_eq!(
        got.global.cpu_reduced_agent_count, 12345,
        "cpuReducedAgentCount kept"
    );

    // Species spot-checks, including both colors.
    assert_eq!(got.species.len(), 2, "both species loaded");

    let s0 = &got.species[0];
    assert_eq!(s0.move_speed, 42.0, "species[0].moveSpeed kept");
    assert_eq!(s0.sensor_size, 2, "species[0].sensorSize kept");
    assert_eq!(s0.color, [1.0, 0.0, 0.0], "species[0].color kept");
    assert_eq!(s0.agent_count, 2_000_000, "species[0].agentCount kept");

    let s1 = &got.species[1];
    assert_eq!(s1.move_speed, 90.0, "species[1].moveSpeed kept");
    assert_eq!(s1.sensor_size, 3, "species[1].sensorSize kept");
    assert_eq!(s1.color, [0.0, 0.5, 1.0], "species[1].color kept");
    assert_eq!(s1.agent_count, 3_000_000, "species[1].agentCount kept");

    // The fully-valid file must survive a round-trip through the loader.
    let expected = Settings {
        global: GlobalSettings {
            resolution_scale: 0.5,
            backend_preference: BackendPreference::Cpu,
            monitor_mode: MonitorMode::PrimaryOnly,
            cpu_reduced_resolution: [1280, 720],
            cpu_reduced_agent_count: 12345,
        },
        species: vec![
            Species {
                move_speed: 42.0,
                turn_speed: 3.0,
                sensor_angle: 0.4,
                sensor_distance: 10.0,
                sensor_size: 2,
                trail_deposit_weight: 0.8,
                trail_decay_rate: 0.3,
                trail_diffuse_rate: 2.0,
                color: [1.0, 0.0, 0.0],
                agent_count: 2_000_000,
            },
            Species {
                move_speed: 90.0,
                turn_speed: 5.0,
                sensor_angle: 0.6,
                sensor_distance: 12.0,
                sensor_size: 3,
                trail_deposit_weight: 0.9,
                trail_decay_rate: 0.4,
                trail_diffuse_rate: 2.5,
                color: [0.0, 0.5, 1.0],
                agent_count: 3_000_000,
            },
        ],
    };
    assert_eq!(
        got, expected,
        "a fully-valid file must load exactly as written"
    );

    // Keep `settings` import meaningful: default_path is public and infallible,
    // but we must NOT load from it in tests. Just confirm it resolves to a
    // settings.json path without touching the real file.
    let real = settings::default_path();
    assert_eq!(
        real.file_name().and_then(|s| s.to_str()),
        Some("settings.json"),
        "default_path resolves to settings.json (not loaded here)"
    );
}
