// Feature: slime-mold-screensaver, Task 16.3
//! Integration tests for the config dialog's atomic save (R7.9, R7.10).
//!
//! These exercise the public save path exactly as the config dialog uses it:
//! `config_dialog::save_settings_atomic` writes ALL current settings as valid
//! JSON via a temp-file-then-atomic-rename, and a saved file round-trips back
//! through `settings::load_settings` unchanged (R7.9). On a write/rename
//! failure the previous file on disk is retained (R7.10).
//!
//! Every test uses a UNIQUE path under `std::env::temp_dir()` so the real
//! `%APPDATA%\SlimeMoldScreensaver\settings.json` (i.e. `settings::default_path()`)
//! is never touched, and cleans up its temp files afterward.

use slime_mold_screensaver::config_dialog::{save_settings_atomic, SaveError};
use slime_mold_screensaver::settings::{self, BackendPreference, MonitorMode, Settings};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide counter so paths minted within one test run never collide even
/// if two are requested within the same nanosecond.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Build a unique temp path under the OS temp dir. The name blends the process
/// id, a nanosecond stamp, and a monotonic counter so parallel tests and
/// repeated runs within a process stay distinct. Never returns a real settings
/// location.
fn unique_temp_path(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!(
        "slime_mold_cfg_save_test_{}_{}_{}_{}.json",
        label,
        std::process::id(),
        nanos,
        seq
    );
    std::env::temp_dir().join(name)
}

/// A Settings value that visibly differs from `Settings::default()` across
/// global and per-species fields, so a round-trip proves the SAVED values are
/// read back (not freshly-defaulted ones).
fn modified_settings() -> Settings {
    let mut s = Settings::default();
    s.global.resolution_scale = 0.5;
    s.global.backend_preference = BackendPreference::Cpu;
    s.global.monitor_mode = MonitorMode::PrimaryOnly;
    s.species[0].color = [0.2, 0.4, 0.6];
    s.species[0].agent_count = 4321;
    s
}

/// R7.9 — a saved file is valid JSON the loader reads back unchanged.
///
/// Save a modified Settings, then load it back and assert full equality plus a
/// spot-check of each modified field. This confirms the dialog writes ALL
/// current values as valid JSON that `load_settings` accepts without
/// substituting any defaults.
#[test]
fn save_round_trips_through_loader() {
    let path = unique_temp_path("roundtrip");
    let expected = modified_settings();

    let result = save_settings_atomic(&path, &expected);
    assert_eq!(result, Ok(()), "save of a valid Settings should succeed");

    let loaded = settings::load_settings(&path);
    assert_eq!(
        loaded, expected,
        "loaded settings must equal the saved (modified) settings, not defaults"
    );

    // Spot-check the specific fields we changed from the defaults.
    assert_eq!(loaded.global.resolution_scale, 0.5);
    assert_eq!(loaded.global.backend_preference, BackendPreference::Cpu);
    assert_eq!(loaded.global.monitor_mode, MonitorMode::PrimaryOnly);
    assert_eq!(loaded.species[0].color, [0.2, 0.4, 0.6]);
    assert_eq!(loaded.species[0].agent_count, 4321);

    let _ = std::fs::remove_file(&path);
}

/// R7.9 — the serialized form is valid JSON whose top level is an object with
/// the expected `global` and `species` keys.
#[test]
fn saved_file_is_valid_json_object() {
    let path = unique_temp_path("validjson");
    assert_eq!(save_settings_atomic(&path, &modified_settings()), Ok(()));

    let text = std::fs::read_to_string(&path).expect("saved file should exist and be readable");
    let value: serde_json::Value =
        serde_json::from_str(&text).expect("saved file must parse as valid JSON");

    assert!(value.is_object(), "top-level JSON must be an object");
    assert!(
        value.get("global").is_some(),
        "saved JSON must contain a \"global\" key"
    );
    assert!(
        value.get("species").is_some(),
        "saved JSON must contain a \"species\" key"
    );

    let _ = std::fs::remove_file(&path);
}

/// R7.9 — a successful save overwrites whatever was previously at the path.
///
/// Write Settings A (defaults) first, then Settings B (modified) to the SAME
/// path; reload and assert the file now holds B, not A.
#[test]
fn save_overwrites_previous_contents() {
    let path = unique_temp_path("overwrite");

    let settings_a = Settings::default();
    assert_eq!(save_settings_atomic(&path, &settings_a), Ok(()));
    assert_eq!(settings::load_settings(&path), settings_a);

    let settings_b = modified_settings();
    assert_eq!(save_settings_atomic(&path, &settings_b), Ok(()));

    let reloaded = settings::load_settings(&path);
    assert_eq!(
        reloaded, settings_b,
        "second save must overwrite the first file's contents"
    );
    assert_ne!(
        reloaded, settings_a,
        "the overwritten file must no longer equal the original contents"
    );

    let _ = std::fs::remove_file(&path);
}

/// R7.10 — on a save failure, the previously-saved file is retained unchanged.
///
/// Approach (documented, portable): first save a known-good Settings A to a
/// real temp file `good.json` so a valid file exists on disk. Then attempt a
/// second save to a path whose PARENT is that `good.json` FILE — i.e.
/// `good.json/child.json`. A regular file cannot act as a directory, so both
/// the best-effort `create_dir_all` and the temp-file write inside that
/// non-directory parent fail; `save_settings_atomic` reports an error WITHOUT
/// ever touching the original `good.json`.
///
/// We assert the error is `SaveError::Write` (the temp-write-into-a-non-dir
/// path), but keep it lenient — accepting either `Write` or `Rename` — so the
/// test stays robust across platforms where the specific failure surfaces
/// differently. The essential R7.10 guarantee is that `good.json` still holds
/// Settings A afterward.
#[test]
fn save_failure_retains_previous_file() {
    let good_path = unique_temp_path("good");

    // 1) Establish a valid previous file: Settings A on disk.
    let settings_a = modified_settings();
    assert_eq!(save_settings_atomic(&good_path, &settings_a), Ok(()));
    assert_eq!(settings::load_settings(&good_path), settings_a);

    // 2) Force a failure: target a path whose parent is the regular file
    //    `good.json`. Treating a file as a directory cannot succeed, so the
    //    save must fail. Settings B differs from A so, were the save to somehow
    //    corrupt the original, the reload below would catch it.
    let failing_path = good_path.join("child.json");
    let settings_b = Settings::default();
    let result = save_settings_atomic(&failing_path, &settings_b);

    assert!(
        result.is_err(),
        "saving into a path whose parent is a regular file must fail; got {result:?}"
    );
    // Prefer the specific variant but tolerate either for cross-platform safety.
    assert!(
        matches!(result, Err(SaveError::Write) | Err(SaveError::Rename)),
        "a forced save failure should be a Write or Rename error; got {result:?}"
    );

    // 3) The key R7.10 assertion: the original file is untouched.
    assert!(
        good_path.exists(),
        "the previously-saved file must still exist after a failed save"
    );
    let reloaded = settings::load_settings(&good_path);
    assert_eq!(
        reloaded, settings_a,
        "a failed save must leave the previous file's contents unchanged"
    );
    assert_ne!(
        reloaded, settings_b,
        "the failed save's new contents must NOT have landed in the original file"
    );

    let _ = std::fs::remove_file(&good_path);
}

/// R7.10 (atomicity) — successive saves leave no stray `*.tmp` sidecar.
///
/// The atomic save writes to a temp sidecar beside the target and then renames
/// it over the target, so after a successful save no temp artifact should
/// linger. We perform 3 successive saves to the same path and, after each,
/// assert the target exists and reloads. After the final save we scan the temp
/// directory for any file whose name starts with the target's file name and
/// ends with `.tmp` (config_dialog names the sidecar `<file>.<pid>.tmp`) and
/// assert none remain. Scanning by prefix+suffix keeps the check robust to the
/// exact sidecar naming scheme.
#[test]
fn multiple_saves_leave_no_tmp_artifacts() {
    let path = unique_temp_path("notmp");
    let dir = path.parent().expect("temp path has a parent directory");
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("temp path has a file name")
        .to_string();

    let variants = [Settings::default(), modified_settings(), {
        let mut s = modified_settings();
        s.species[0].agent_count = 9999;
        s
    }];

    for (i, settings_v) in variants.iter().enumerate() {
        assert_eq!(
            save_settings_atomic(&path, settings_v),
            Ok(()),
            "save #{i} should succeed"
        );
        assert!(path.exists(), "target must exist after save #{i}");
        assert_eq!(
            &settings::load_settings(&path),
            settings_v,
            "reload after save #{i} must match what was written"
        );
    }

    // After the final save, no `<base_name>...tmp` sidecar should remain.
    let mut lingering: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name != base_name && name.starts_with(&base_name) && name.ends_with(".tmp") {
                    lingering.push(name.to_string());
                }
            }
        }
    }
    assert!(
        lingering.is_empty(),
        "no temp sidecar should linger after successful saves; found: {lingering:?}"
    );

    let _ = std::fs::remove_file(&path);
}
