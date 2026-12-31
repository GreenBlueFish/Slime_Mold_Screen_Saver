//! Property-based test for the settings JSON round-trip.
//!
//! Feature: slime-mold-screensaver, Property 3
//! Property 3: Settings round-trip through JSON — for ANY already-valid
//! `Settings` value, serializing it to JSON and loading it back SHALL produce
//! an equal `Settings` value.
//! Validates: Requirements 7.1, 7.9
//!
//! This lives in its own integration-test crate (not inside `src/settings.rs`)
//! so it never collides with the plain `#[cfg(test)]` unit tests and exercises
//! only the public API (`load_settings` + the public schema types/ranges).
//!
//! Float-generation approach
//! -------------------------
//! `Settings` and `Species` compare float fields with `PartialEq` (exact `==`).
//! To keep the round-trip equality *deterministically* exact, every `f32` field
//! is generated as `integer / 1000.0` within its documented range rather than as
//! an arbitrary finite `f32`. Values of this shape are short decimals that
//! serde_json formats and re-parses back to the identical `f32` bit pattern, so
//! `serialize -> load_settings -> ==` holds for every generated case without
//! relying on serde_json's general f32 formatting being bit-exact.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use proptest::prelude::*;
// Import only the loader and schema types we actually use. We deliberately do
// NOT import or call `settings::default_path()` so the real `%APPDATA%`
// settings file is never read or written by this test.
use slime_mold_screensaver::settings::{
    load_settings, ranges, BackendPreference, GlobalSettings, MonitorMode, Settings, Species,
};

/// Generate an in-range `f32` as `integer / 1000.0` so it round-trips through
/// JSON exactly. `range` is the inclusive `(min, max)` documented bound.
fn nice_f32(range: (f32, f32)) -> impl Strategy<Value = f32> {
    let (lo, hi) = range;
    // Work in integer milli-units to avoid generating floats that only *almost*
    // land in range after division. Clamp the endpoints back into range to be
    // safe against rounding at the extremes.
    let lo_milli = (lo * 1000.0).ceil() as i64;
    let hi_milli = (hi * 1000.0).floor() as i64;
    (lo_milli..=hi_milli).prop_map(move |m| {
        let v = (m as f32) / 1000.0;
        v.clamp(lo, hi)
    })
}

/// Generate a valid `[f32; 3]` color, each channel in `COLOR_CHANNEL`.
fn color_strategy() -> impl Strategy<Value = [f32; 3]> {
    (
        nice_f32(ranges::COLOR_CHANNEL),
        nice_f32(ranges::COLOR_CHANNEL),
        nice_f32(ranges::COLOR_CHANNEL),
    )
        .prop_map(|(r, g, b)| [r, g, b])
}

/// Generate one already-valid `Species`: every field lands in its documented
/// range, so a correct `load_settings` must return it unchanged.
fn species_strategy() -> impl Strategy<Value = Species> {
    (
        nice_f32(ranges::MOVE_SPEED),
        nice_f32(ranges::TURN_SPEED),
        nice_f32(ranges::SENSOR_ANGLE),
        nice_f32(ranges::SENSOR_DISTANCE),
        ranges::SENSOR_SIZE.0..=ranges::SENSOR_SIZE.1,
        nice_f32(ranges::TRAIL_DEPOSIT_WEIGHT),
        nice_f32(ranges::TRAIL_DECAY_RATE),
        nice_f32(ranges::TRAIL_DIFFUSE_RATE),
        color_strategy(),
        ranges::AGENT_COUNT.0..=ranges::AGENT_COUNT.1,
    )
        .prop_map(
            |(
                move_speed,
                turn_speed,
                sensor_angle,
                sensor_distance,
                sensor_size,
                trail_deposit_weight,
                trail_decay_rate,
                trail_diffuse_rate,
                color,
                agent_count,
            )| Species {
                move_speed,
                turn_speed,
                sensor_angle,
                sensor_distance,
                sensor_size,
                trail_deposit_weight,
                trail_decay_rate,
                trail_diffuse_rate,
                color,
                agent_count,
            },
        )
}

/// Generate an already-valid `GlobalSettings`.
fn global_strategy() -> impl Strategy<Value = GlobalSettings> {
    let backend = prop_oneof![
        Just(BackendPreference::Gpu),
        Just(BackendPreference::Cpu),
    ];
    let monitor = prop_oneof![
        Just(MonitorMode::PerMonitor),
        Just(MonitorMode::PrimaryOnly),
    ];
    (
        nice_f32(ranges::RESOLUTION_SCALE),
        backend,
        monitor,
        ranges::CPU_REDUCED_WIDTH.0..=ranges::CPU_REDUCED_WIDTH.1,
        ranges::CPU_REDUCED_HEIGHT.0..=ranges::CPU_REDUCED_HEIGHT.1,
        ranges::CPU_REDUCED_AGENT_COUNT.0..=ranges::CPU_REDUCED_AGENT_COUNT.1,
    )
        .prop_map(
            |(resolution_scale, backend_preference, monitor_mode, w, h, cpu_reduced_agent_count)| {
                GlobalSettings {
                    resolution_scale,
                    backend_preference,
                    monitor_mode,
                    cpu_reduced_resolution: [w, h],
                    cpu_reduced_agent_count,
                }
            },
        )
}

/// Generate an already-valid `Settings`: valid global block plus a species
/// vector whose length is in the documented `1..=8`.
fn settings_strategy() -> impl Strategy<Value = Settings> {
    let (min, max) = ranges::SPECIES_COUNT;
    (
        global_strategy(),
        proptest::collection::vec(species_strategy(), min..=max),
    )
        .prop_map(|(global, species)| Settings { global, species })
}

/// Unique temp path under the OS temp dir. Never uses `settings::default_path()`
/// so the real `%APPDATA%` settings file is never read or written.
fn unique_temp_path() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!(
        "slime_mold_roundtrip_{}_{}.json",
        std::process::id(),
        n
    );
    std::env::temp_dir().join(name)
}

proptest! {
    // Default is 256; comfortably above the required >= 100 iterations.
    #![proptest_config(ProptestConfig::with_cases(256))]

    // For ANY already-valid Settings, serialize -> write -> load_settings
    // reproduces the exact same value (no substitution, no clamping, no loss).
    #[test]
    fn settings_round_trip_through_json(s in settings_strategy()) {
        let json = serde_json::to_string_pretty(&s)
            .expect("already-valid Settings must serialize");

        let path = unique_temp_path();
        std::fs::write(&path, &json).expect("write temp settings file");

        let loaded = load_settings(&path);

        // Best-effort cleanup; a leftover temp file must not fail the property.
        let _ = std::fs::remove_file(&path);

        prop_assert_eq!(s, loaded);
    }
}
