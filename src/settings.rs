//! Settings schema, defaults, and the validating loader (R7, R4, R6, R3).
//!
//! This module defines the strict, always-valid [`Settings`] value the rest of
//! the system consumes, a loosely-typed [`RawSettings`] intermediate used only
//! during loading, and the documented per-field ranges/defaults as constants.
//! The validating loader body is implemented in tasks 3 and 4; the types and
//! signatures are defined here so the loader, config dialog, and engines can
//! compile against them.

use std::path::{Path, PathBuf};

use directories::BaseDirs;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Which backend the user prefers; `gpu` enumerates adapters, `cpu` skips it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendPreference {
    Gpu,
    Cpu,
}

/// How the display manager spans monitors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MonitorMode {
    PerMonitor,
    PrimaryOnly,
}

/// Per-species simulation parameters (R6). Each species owns its own color and
/// agent count and is simulated concurrently in the shared trail field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Species {
    pub move_speed: f32,
    pub turn_speed: f32,
    pub sensor_angle: f32,
    pub sensor_distance: f32,
    pub sensor_size: u32,
    pub trail_deposit_weight: f32,
    pub trail_decay_rate: f32,
    pub trail_diffuse_rate: f32,
    pub color: [f32; 3],
    pub agent_count: u32,
    pub rainbow: bool,
    pub rainbow_speed: f32,
}

/// Global, non-per-species options.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GlobalSettings {
    pub resolution_scale: f32,
    pub backend_preference: BackendPreference,
    pub monitor_mode: MonitorMode,
    pub cpu_reduced_resolution: [u32; 2],
    pub cpu_reduced_agent_count: u32,
}

/// The strict, fully-valid settings value produced by [`load_settings`]. Every
/// field is guaranteed present and in range, so the rest of the system never
/// re-checks ranges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub global: GlobalSettings,
    pub species: Vec<Species>,
    /// Optional preset-rotation playlist (R-rotation). Empty means no rotation.
    /// `#[serde(default)]` keeps old files without this field loadable.
    #[serde(default)]
    pub rotation: Vec<RotationEntry>,
}

/// Loosely-typed intermediate: every field optional, used only while loading so
/// missing/wrong-typed values can be folded into defaults with logging. Filled
/// out in task 3.1 / 4.1.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawSettings {
    #[serde(default)]
    pub global: Option<serde_json::Value>,
    #[serde(default)]
    pub species: Option<serde_json::Value>,
    #[serde(default)]
    pub rotation: Option<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Documented ranges and defaults (design: Settings Schema / Default Values).
// Encoded as constants so the loader (task 4) and config dialog (task 16)
// share one source of truth.
// ---------------------------------------------------------------------------

/// Inclusive `[min, max]` default-and-range constants.
pub mod ranges {
    // Global
    pub const RESOLUTION_SCALE: (f32, f32) = (0.1, 1.0);
    pub const RESOLUTION_SCALE_DEFAULT: f32 = 1.0;

    pub const CPU_REDUCED_WIDTH: (u32, u32) = (160, 7680);
    pub const CPU_REDUCED_HEIGHT: (u32, u32) = (90, 4320);
    pub const CPU_REDUCED_RESOLUTION_DEFAULT: [u32; 2] = [640, 360];

    pub const CPU_REDUCED_AGENT_COUNT: (u32, u32) = (0, 10_000_000);
    pub const CPU_REDUCED_AGENT_COUNT_DEFAULT: u32 = 50_000;

    // Per-species
    pub const MOVE_SPEED: (f32, f32) = (0.0, 1000.0);
    pub const MOVE_SPEED_DEFAULT: f32 = 60.0;

    pub const TURN_SPEED: (f32, f32) = (0.0, 50.0);
    pub const TURN_SPEED_DEFAULT: f32 = 6.0;

    pub const SENSOR_ANGLE: (f32, f32) = (0.0, std::f32::consts::PI);
    pub const SENSOR_ANGLE_DEFAULT: f32 = 0.5;

    pub const SENSOR_DISTANCE: (f32, f32) = (0.0, 256.0);
    pub const SENSOR_DISTANCE_DEFAULT: f32 = 9.0;

    pub const SENSOR_SIZE: (u32, u32) = (1, 16);
    pub const SENSOR_SIZE_DEFAULT: u32 = 1;

    pub const TRAIL_DEPOSIT_WEIGHT: (f32, f32) = (0.0, 1.0);
    pub const TRAIL_DEPOSIT_WEIGHT_DEFAULT: f32 = 1.0;

    pub const TRAIL_DECAY_RATE: (f32, f32) = (0.0, 10.0);
    pub const TRAIL_DECAY_RATE_DEFAULT: f32 = 0.2;

    pub const TRAIL_DIFFUSE_RATE: (f32, f32) = (0.0, 10.0);
    pub const TRAIL_DIFFUSE_RATE_DEFAULT: f32 = 3.0;

    pub const COLOR_CHANNEL: (f32, f32) = (0.0, 1.0);
    pub const COLOR_DEFAULT: [f32; 3] = [1.0, 1.0, 1.0];

    pub const AGENT_COUNT: (u32, u32) = (0, 10_000_000);
    pub const AGENT_COUNT_DEFAULT: u32 = 1_000_000;

    // Species array
    pub const SPECIES_COUNT: (usize, usize) = (1, 8);

    /// Total agents across all species supported on GPU (R4.4).
    pub const TOTAL_AGENTS: (u32, u32) = (1_000_000, 20_000_000);
    // Per-species rainbow cycling
    pub const RAINBOW_SPEED: (f32, f32) = (0.0, 10.0);
    pub const RAINBOW_SPEED_DEFAULT: f32 = 0.1; // full hue sweep every 10s
    pub const RAINBOW_DEFAULT: bool = false;
    // Preset-rotation playlist
    pub const ROTATION_MINUTES: (f32, f32) = (0.1, 1440.0);
    pub const ROTATION_MINUTES_DEFAULT: f32 = 5.0;
}

/// One entry in the screensaver preset-rotation playlist: the preset file
/// name (resolved against the presets dir) and how long to hold it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RotationEntry {
    pub preset: String,
    pub minutes: f32,
}

impl Species {
    /// The built-in default species (one entry) used when the file configures
    /// zero species (R6.7).
    pub fn default_species() -> Self {
        Species {
            move_speed: ranges::MOVE_SPEED_DEFAULT,
            turn_speed: ranges::TURN_SPEED_DEFAULT,
            sensor_angle: ranges::SENSOR_ANGLE_DEFAULT,
            sensor_distance: ranges::SENSOR_DISTANCE_DEFAULT,
            sensor_size: ranges::SENSOR_SIZE_DEFAULT,
            trail_deposit_weight: ranges::TRAIL_DEPOSIT_WEIGHT_DEFAULT,
            trail_decay_rate: ranges::TRAIL_DECAY_RATE_DEFAULT,
            trail_diffuse_rate: ranges::TRAIL_DIFFUSE_RATE_DEFAULT,
            color: ranges::COLOR_DEFAULT,
            agent_count: ranges::AGENT_COUNT_DEFAULT,
            rainbow: ranges::RAINBOW_DEFAULT,
            rainbow_speed: ranges::RAINBOW_SPEED_DEFAULT,
        }
    }
}

impl Default for GlobalSettings {
    fn default() -> Self {
        GlobalSettings {
            resolution_scale: ranges::RESOLUTION_SCALE_DEFAULT,
            backend_preference: BackendPreference::Gpu,
            monitor_mode: MonitorMode::PerMonitor,
            cpu_reduced_resolution: ranges::CPU_REDUCED_RESOLUTION_DEFAULT,
            cpu_reduced_agent_count: ranges::CPU_REDUCED_AGENT_COUNT_DEFAULT,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            global: GlobalSettings::default(),
            species: vec![Species::default_species()],
            rotation: Vec::new(),
        }
    }
}

/// Application subdirectory under the roaming config dir (`%APPDATA%`).
const APP_DIR: &str = "SlimeMoldScreensaver";
/// Settings file name.
const SETTINGS_FILE: &str = "settings.json";

/// Resolve `%APPDATA%\SlimeMoldScreensaver\settings.json` (R7.1).
///
/// On Windows `BaseDirs::config_dir()` maps to `FOLDERID_RoamingAppData`
/// (`%APPDATA%`). If the config directory cannot be resolved (e.g. no valid
/// home directory) this falls back to a relative `settings.json` so the
/// signature stays infallible.
pub fn default_path() -> PathBuf {
    match BaseDirs::new() {
        Some(base) => base.config_dir().join(APP_DIR).join(SETTINGS_FILE),
        None => PathBuf::from(SETTINGS_FILE),
    }
}

/// Load, validate, clamp, and default-fill the settings file into an
/// always-valid [`Settings`] (R7, R4, R6, R3).
///
/// The returned value always has every field present and in range and
/// `species.len()` in `1..=8`. Any structural, type, or range problem in the
/// file is folded into the documented default for that field and logged via
/// [`crate::log::log`]; logging is strictly best-effort and never fatal.
pub fn load_settings(path: &Path) -> Settings {
    // Step 1: read the file text (R7.1).
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            // File absent: seed it with a defaults file, best-effort (R7.2).
            write_default_file(path);
            return Settings::default();
        }
        Err(err) => {
            // Other fs error: keep defaults in memory (R7.3, R11.6).
            crate::log::log(&format!(
                "settings: failed to read {}: {err}; using defaults",
                path.display()
            ));
            return Settings::default();
        }
    };

    // Step 2: parse the text as loosely-typed JSON (R7.4).
    let raw: RawSettings = match serde_json::from_str(&text) {
        Ok(raw) => raw,
        Err(err) => {
            crate::log::log(&format!(
                "settings: failed to parse {}: {err}; using defaults",
                path.display()
            ));
            return Settings::default();
        }
    };

    // Step 3: validate/substitute each field into a strict Settings.
    Settings {
        global: validate_global(raw.global.as_ref()),
        species: validate_species(raw.species.as_ref()),
        rotation: validate_rotation(raw.rotation.as_ref()),
    }
}

/// Write a defaults JSON file to `path`, best-effort (R7.2, R7.3). Creates the
/// parent directory if needed. Any failure is logged and swallowed.
fn write_default_file(path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    match serde_json::to_string_pretty(&Settings::default()) {
        Ok(json) => {
            if let Err(err) = std::fs::write(path, json) {
                crate::log::log(&format!(
                    "settings: failed to write defaults to {}: {err}",
                    path.display()
                ));
            }
        }
        Err(err) => {
            crate::log::log(&format!("settings: failed to serialize defaults: {err}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Per-field validation helpers. Each reads a loosely-typed JSON value, checks
// presence/type/range, and substitutes the documented default (logging the
// rejected value) when anything is wrong (R7.5, R7.6, R7.7, R6.4).
// ---------------------------------------------------------------------------

/// Read, type-check, and range-check an `f32` field. Absent -> default silently;
/// wrong type or out of range -> default + log the rejected value.
fn valid_f32(v: Option<&Value>, range: (f32, f32), default: f32, field: &str) -> f32 {
    match v {
        None | Some(Value::Null) => default,
        Some(val) => match val.as_f64() {
            Some(n) => {
                let n = n as f32;
                if n.is_finite() && n >= range.0 && n <= range.1 {
                    n
                } else {
                    crate::log::log(&format!(
                        "settings: {field}={val} out of range [{}, {}]; using default {default}",
                        range.0, range.1
                    ));
                    default
                }
            }
            None => {
                crate::log::log(&format!(
                    "settings: {field}={val} is not a number; using default {default}"
                ));
                default
            }
        },
    }
}

/// Read, type-check, and range-check a `u32` field. Absent -> default silently;
/// wrong type or out of range -> default + log the rejected value.
fn valid_u32(v: Option<&Value>, range: (u32, u32), default: u32, field: &str) -> u32 {
    match v {
        None | Some(Value::Null) => default,
        Some(val) => match val.as_u64() {
            Some(n) if n <= u32::MAX as u64 => {
                let n = n as u32;
                if n >= range.0 && n <= range.1 {
                    n
                } else {
                    crate::log::log(&format!(
                        "settings: {field}={val} out of range [{}, {}]; using default {default}",
                        range.0, range.1
                    ));
                    default
                }
            }
            _ => {
                crate::log::log(&format!(
                    "settings: {field}={val} is not a valid unsigned integer; using default {default}"
                ));
                default
            }
        },
    }
}

/// Validate the global settings object, folding each field into a default on
/// absence/wrong-type/out-of-range (R7.5, R7.6, R7.7, R4.2, R3.3, R3.4, R3.5).
fn validate_global(raw: Option<&Value>) -> GlobalSettings {
    // If the whole `global` object is absent or not an object, every field
    // falls back to its default. We still run per-field validation against an
    // empty lookup so the logic is uniform.
    let obj = raw.and_then(Value::as_object);
    let get = |key: &str| -> Option<&Value> { obj.and_then(|o| o.get(key)) };

    if raw.is_some() && obj.is_none() {
        crate::log::log("settings: global is not an object; using global defaults");
    }

    let default = GlobalSettings::default();

    // resolutionScale: out-of-range or missing -> default 1.0 and log (R4.2).
    let resolution_scale = valid_f32(
        get("resolutionScale"),
        ranges::RESOLUTION_SCALE,
        default.resolution_scale,
        "global.resolutionScale",
    );

    // backendPreference: "gpu" | "cpu" (serde rename_all = lowercase).
    let backend_preference = match get("backendPreference") {
        None | Some(Value::Null) => default.backend_preference,
        Some(val) => match val.as_str() {
            Some("gpu") => BackendPreference::Gpu,
            Some("cpu") => BackendPreference::Cpu,
            _ => {
                crate::log::log(&format!(
                    "settings: global.backendPreference={val} invalid; using default gpu"
                ));
                default.backend_preference
            }
        },
    };

    // monitorMode: "perMonitor" | "primaryOnly" (serde rename_all = camelCase).
    let monitor_mode = match get("monitorMode") {
        None | Some(Value::Null) => default.monitor_mode,
        Some(val) => match val.as_str() {
            Some("perMonitor") => MonitorMode::PerMonitor,
            Some("primaryOnly") => MonitorMode::PrimaryOnly,
            _ => {
                crate::log::log(&format!(
                    "settings: global.monitorMode={val} invalid; using default perMonitor"
                ));
                default.monitor_mode
            }
        },
    };

    // cpuReducedResolution: [width, height], each checked against its range.
    let cpu_reduced_resolution = {
        let [def_w, def_h] = default.cpu_reduced_resolution;
        match get("cpuReducedResolution") {
            None | Some(Value::Null) => default.cpu_reduced_resolution,
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let w = valid_u32(
                    arr.first(),
                    ranges::CPU_REDUCED_WIDTH,
                    def_w,
                    "global.cpuReducedResolution[0]",
                );
                let h = valid_u32(
                    arr.get(1),
                    ranges::CPU_REDUCED_HEIGHT,
                    def_h,
                    "global.cpuReducedResolution[1]",
                );
                [w, h]
            }
            Some(val) => {
                crate::log::log(&format!(
                    "settings: global.cpuReducedResolution={val} is not a [width, height] array; using default {def_w}x{def_h}"
                ));
                default.cpu_reduced_resolution
            }
        }
    };

    let cpu_reduced_agent_count = valid_u32(
        get("cpuReducedAgentCount"),
        ranges::CPU_REDUCED_AGENT_COUNT,
        default.cpu_reduced_agent_count,
        "global.cpuReducedAgentCount",
    );

    GlobalSettings {
        resolution_scale,
        backend_preference,
        monitor_mode,
        cpu_reduced_resolution,
        cpu_reduced_agent_count,
    }
}

/// Validate the species array (R6.1, R6.2, R6.4, R6.7).
///
/// - 0 valid entries (absent, null, non-array, or empty array) -> the built-in
///   default species set (R6.7).
/// - count > 8 -> keep the first 8 and log the clamp (R6.2).
/// - count 1..=8 -> use as given (R6.1), each field validated (R6.4).
fn validate_species(raw: Option<&Value>) -> Vec<Species> {
    let arr = match raw {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => Some(arr),
        Some(val) => {
            crate::log::log(&format!(
                "settings: species={val} is not an array; using default species set"
            ));
            None
        }
    };

    let arr = match arr {
        Some(arr) if !arr.is_empty() => arr,
        _ => {
            // Absent, empty, or non-array -> built-in default set (R6.7).
            return vec![Species::default_species()];
        }
    };

    let (_min, max) = ranges::SPECIES_COUNT;
    let effective = if arr.len() > max {
        crate::log::log(&format!(
            "settings: species count {} exceeds maximum {max}; keeping the first {max}",
            arr.len()
        ));
        max
    } else {
        arr.len()
    };

    arr.iter()
        .take(effective)
        .enumerate()
        .map(|(idx, val)| validate_one_species(idx, val))
        .collect()
}

/// Validate a single species object, defaulting+logging any missing, wrong-typed
/// or out-of-range field, tagged with its index (R6.4).
fn validate_one_species(idx: usize, raw: &Value) -> Species {
    let obj = raw.as_object();
    if obj.is_none() {
        crate::log::log(&format!(
            "settings: species[{idx}]={raw} is not an object; using default species"
        ));
        return Species::default_species();
    }
    let get = |key: &str| -> Option<&Value> { obj.and_then(|o| o.get(key)) };

    let field = |name: &str| format!("species[{idx}].{name}");

    let color = {
        let def = ranges::COLOR_DEFAULT;
        match get("color") {
            None | Some(Value::Null) => def,
            Some(Value::Array(arr)) if arr.len() == 3 => {
                let r = valid_f32(arr.first(), ranges::COLOR_CHANNEL, def[0], &field("color[0]"));
                let g = valid_f32(arr.get(1), ranges::COLOR_CHANNEL, def[1], &field("color[1]"));
                let b = valid_f32(arr.get(2), ranges::COLOR_CHANNEL, def[2], &field("color[2]"));
                [r, g, b]
            }
            Some(val) => {
                crate::log::log(&format!(
                    "settings: species[{idx}].color={val} is not an [r, g, b] array; using default {def:?}"
                ));
                def
            }
        }
    };

    Species {
        move_speed: valid_f32(
            get("moveSpeed"),
            ranges::MOVE_SPEED,
            ranges::MOVE_SPEED_DEFAULT,
            &field("moveSpeed"),
        ),
        turn_speed: valid_f32(
            get("turnSpeed"),
            ranges::TURN_SPEED,
            ranges::TURN_SPEED_DEFAULT,
            &field("turnSpeed"),
        ),
        sensor_angle: valid_f32(
            get("sensorAngle"),
            ranges::SENSOR_ANGLE,
            ranges::SENSOR_ANGLE_DEFAULT,
            &field("sensorAngle"),
        ),
        sensor_distance: valid_f32(
            get("sensorDistance"),
            ranges::SENSOR_DISTANCE,
            ranges::SENSOR_DISTANCE_DEFAULT,
            &field("sensorDistance"),
        ),
        sensor_size: valid_u32(
            get("sensorSize"),
            ranges::SENSOR_SIZE,
            ranges::SENSOR_SIZE_DEFAULT,
            &field("sensorSize"),
        ),
        trail_deposit_weight: valid_f32(
            get("trailDepositWeight"),
            ranges::TRAIL_DEPOSIT_WEIGHT,
            ranges::TRAIL_DEPOSIT_WEIGHT_DEFAULT,
            &field("trailDepositWeight"),
        ),
        trail_decay_rate: valid_f32(
            get("trailDecayRate"),
            ranges::TRAIL_DECAY_RATE,
            ranges::TRAIL_DECAY_RATE_DEFAULT,
            &field("trailDecayRate"),
        ),
        trail_diffuse_rate: valid_f32(
            get("trailDiffuseRate"),
            ranges::TRAIL_DIFFUSE_RATE,
            ranges::TRAIL_DIFFUSE_RATE_DEFAULT,
            &field("trailDiffuseRate"),
        ),
        color,
        agent_count: valid_u32(
            get("agentCount"),
            ranges::AGENT_COUNT,
            ranges::AGENT_COUNT_DEFAULT,
            &field("agentCount"),
        ),
        rainbow: match get("rainbow") {
            None | Some(Value::Null) => ranges::RAINBOW_DEFAULT,
            Some(val) => match val.as_bool() {
                Some(b) => b,
                None => {
                    crate::log::log(&format!(
                        "settings: species[{idx}].rainbow={val} is not a bool; using default false"
                    ));
                    ranges::RAINBOW_DEFAULT
                }
            },
        },
        rainbow_speed: valid_f32(
            get("rainbowSpeed"),
            ranges::RAINBOW_SPEED,
            ranges::RAINBOW_SPEED_DEFAULT,
            &field("rainbowSpeed"),
        ),
    }
}

/// Validate the optional preset-rotation playlist. Absent / null / not-an-array
/// yields an empty playlist (logging only when present-but-wrong-type). Each
/// array element must be an object with a string `preset` and a numeric
/// `minutes`; a missing/invalid `minutes` defaults to
/// [`ranges::ROTATION_MINUTES_DEFAULT`] (with a log) and every accepted value is
/// clamped to [`ranges::ROTATION_MINUTES`]. Non-object elements and entries
/// without a usable `preset` are skipped with a log.
fn validate_rotation(raw: Option<&Value>) -> Vec<RotationEntry> {
    let arr = match raw {
        None | Some(Value::Null) => return Vec::new(),
        Some(Value::Array(arr)) => arr,
        Some(val) => {
            crate::log::log(&format!(
                "settings: rotation={val} is not an array; using empty rotation"
            ));
            return Vec::new();
        }
    };
    let (min, max) = ranges::ROTATION_MINUTES;
    let mut out: Vec<RotationEntry> = Vec::with_capacity(arr.len());
    for (idx, elem) in arr.iter().enumerate() {
        let obj = match elem.as_object() {
            Some(obj) => obj,
            None => {
                crate::log::log(&format!(
                    "settings: rotation[{idx}]={elem} is not an object; skipping"
                ));
                continue;
            }
        };
        let preset = match obj.get("preset").and_then(Value::as_str) {
            Some(s) => s.to_string(),
            None => {
                crate::log::log(&format!(
                    "settings: rotation[{idx}].preset is missing or not a string; skipping entry"
                ));
                continue;
            }
        };
        // `minutes`: missing or non-numeric -> default + log; otherwise clamp
        // into the supported hold-time range.
        let minutes = match obj.get("minutes") {
            None | Some(Value::Null) => {
                crate::log::log(&format!(
                    "settings: rotation[{idx}].minutes is missing; using default {}",
                    ranges::ROTATION_MINUTES_DEFAULT
                ));
                ranges::ROTATION_MINUTES_DEFAULT
            }
            Some(val) => match val.as_f64() {
                Some(n) if (n as f32).is_finite() => (n as f32).clamp(min, max),
                _ => {
                    crate::log::log(&format!(
                        "settings: rotation[{idx}].minutes={val} is not a valid number; using default {}",
                        ranges::ROTATION_MINUTES_DEFAULT
                    ));
                    ranges::ROTATION_MINUTES_DEFAULT
                }
            },
        };
        out.push(RotationEntry { preset, minutes });
    }
    out
}

// ---------------------------------------------------------------------------
// Backend-max clamp-on-exceed (R4.4, R4.5).
//
// This is deliberately SEPARATE from `load_settings` / `validate_*`: file
// validation does default-on-invalid (R7.6/R7.7), whereas a value that is
// itself valid but merely EXCEEDS what the selected backend can run is clamped
// down to the supported maximum at engine start (R4.5). These helpers are pure
// (aside from best-effort `crate::log::log` calls) so they are directly
// testable.
// ---------------------------------------------------------------------------

/// A single clamp-on-exceed record (R4.5): which field was clamped, its
/// original configured value, and the backend-maximum value applied.
#[derive(Debug, Clone, PartialEq)]
pub struct ClampRecord {
    pub field: String,
    pub original: f64,
    pub clamped: f64,
}

/// Backend limits used to clamp configured values that exceed what the selected
/// backend supports (R4.4, R4.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackendLimits {
    /// Maximum total agents summed across all species the backend can run.
    pub max_total_agents: u32,
    /// Maximum per-species agent count.
    pub max_per_species_agents: u32,
    /// Maximum resolution scale (normally 1.0).
    pub max_resolution_scale: f32,
}

/// Clamp any configured value that EXCEEDS the backend maximum down to that
/// maximum, returning the adjusted [`Settings`] and a record of every clamp
/// performed (R4.4, R4.5). Values already within range are left unchanged and
/// produce no record. Each clamp is also logged via [`crate::log::log`].
///
/// # Reduction strategy for the total-agents cap
///
/// After per-species clamping, if the SUM of all `species.agent_count` still
/// exceeds `limits.max_total_agents`, agent counts are reduced so the total
/// equals the maximum. The reduction is **greedy from the last species**: we
/// walk species from the end toward the front, removing as much as needed from
/// each (down to zero) until the running total no longer exceeds the cap. This
/// is deterministic, never increases any value, and leaves earlier species
/// untouched when a single trailing reduction suffices. A single `"totalAgents"`
/// record captures the original pre-reduction total and the clamped total.
pub fn clamp_to_backend_max(
    mut settings: Settings,
    limits: BackendLimits,
) -> (Settings, Vec<ClampRecord>) {
    let mut records: Vec<ClampRecord> = Vec::new();

    // 1) Per-species agent count: clamp any species that exceeds the per-species
    //    maximum down to that maximum (never increases a value in range).
    for (i, species) in settings.species.iter_mut().enumerate() {
        if species.agent_count > limits.max_per_species_agents {
            let original = species.agent_count;
            let clamped = limits.max_per_species_agents;
            species.agent_count = clamped;
            let field = format!("species[{i}].agentCount");
            crate::log::log(&format!(
                "settings: {field}={original} exceeds backend max {clamped}; clamping"
            ));
            records.push(ClampRecord {
                field,
                original: original as f64,
                clamped: clamped as f64,
            });
        }
    }

    // 2) Resolution scale: clamp when it exceeds the backend maximum.
    if settings.global.resolution_scale > limits.max_resolution_scale {
        let original = settings.global.resolution_scale;
        let clamped = limits.max_resolution_scale;
        settings.global.resolution_scale = clamped;
        crate::log::log(&format!(
            "settings: global.resolutionScale={original} exceeds backend max {clamped}; clamping"
        ));
        records.push(ClampRecord {
            field: "global.resolutionScale".to_string(),
            original: original as f64,
            clamped: clamped as f64,
        });
    }

    // 3) Total agents across all species: if the (post per-species-clamp) sum
    //    exceeds the backend total maximum, reduce greedily from the last
    //    species until the running total equals the maximum.
    let original_total: u64 = settings
        .species
        .iter()
        .map(|s| s.agent_count as u64)
        .sum();
    let max_total = limits.max_total_agents as u64;
    if original_total > max_total {
        // Amount we must remove in total.
        let mut excess = original_total - max_total;
        for species in settings.species.iter_mut().rev() {
            if excess == 0 {
                break;
            }
            let have = species.agent_count as u64;
            let take = excess.min(have);
            species.agent_count = (have - take) as u32;
            excess -= take;
        }
        // By construction `excess` is now 0, so the new total equals max_total.
        crate::log::log(&format!(
            "settings: totalAgents={original_total} exceeds backend max {max_total}; clamping"
        ));
        records.push(ClampRecord {
            field: "totalAgents".to_string(),
            original: original_total as f64,
            clamped: max_total as f64,
        });
    }

    (settings, records)
}
