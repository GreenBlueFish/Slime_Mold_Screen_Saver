//! Config dialog with atomic save (R1.3–R1.5, R7.9, R7.10).
//!
//! Opens a native settings dialog (standalone for `/c`/no-arg, modal to the
//! parent for `/c:<hwnd>`), edits the validated settings, and on Save writes to
//! a temp file then atomically renames over `settings.json`. The UI itself is
//! platform-specific (Win32/egui) and cannot run headlessly, so this module
//! implements the testable core — the atomic save in [`save_settings_atomic`] —
//! fully, and keeps [`show_dialog`] as a thin, documented shell that loads the
//! current settings and hands off to the native dialog.

use std::path::Path;

use crate::entry::Hwnd;
use crate::settings::{self, Settings};

/// Errors a save can surface so the dialog can show an error and log it (R7.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveError {
    /// Serializing the settings or writing the temp file failed. The previous
    /// `settings.json` (if any) is left untouched.
    Write,
    /// The atomic rename of the temp file over `settings.json` failed. The temp
    /// file is removed best-effort and the previous file is left untouched.
    Rename,
}

/// Atomically write `settings` to `path` as valid JSON (R7.9, R7.10).
///
/// The write is crash-safe on the same volume: `settings` is serialized to a
/// uniquely-named temp file in the SAME directory as `path`, then the temp file
/// is atomically renamed over `path`. Same-directory placement guarantees the
/// rename stays on one volume, so on success `path` flips from its old contents
/// to the new contents in a single step with no truncated intermediate state.
///
/// On any failure the previous contents of `path` are retained (R7.10):
/// - A serialize or temp-write failure returns [`SaveError::Write`] and never
///   touches `path`.
/// - A rename failure returns [`SaveError::Rename`], removes the temp file
///   best-effort, and leaves `path` unchanged.
///
/// Every failure is logged via [`crate::log::log`] (best-effort, never fatal).
///
/// # Validation
///
/// Callers MUST pass an already-validated [`Settings`] — i.e. one produced by
/// [`settings::load_settings`] or built/clamped through the same strict schema,
/// which the config dialog does before calling here. [`Settings`] is the strict,
/// always-in-range type, so no file-style validation is re-run here; serializing
/// it yields a JSON document that [`settings::load_settings`] reads back without
/// substituting any defaults (R7.9).
pub fn save_settings_atomic(path: &Path, settings: &Settings) -> Result<(), SaveError> {
    // Serialize first so a (practically impossible) serialize failure never
    // leaves a temp file behind and never touches the original file.
    let json = match serde_json::to_string_pretty(settings) {
        Ok(json) => json,
        Err(err) => {
            crate::log::log(&format!(
                "config: failed to serialize settings for {}: {err}; previous file retained",
                path.display()
            ));
            return Err(SaveError::Write);
        }
    };

    // Best-effort create of the parent directory. Ignore any error — it may
    // already exist, or creation may be denied, in which case the temp write
    // below fails and is reported as a Write error.
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    // Temp sidecar in the SAME directory as `path` so the rename is a same-volume
    // atomic operation. Include the PID to avoid collisions between concurrent
    // saves. Falls back to a plain ".tmp" suffix if `path` has no file name.
    let temp_path = temp_sidecar_path(path);

    // Write the full JSON to the temp file. On failure, DO NOT touch the
    // original file (R7.10): report Write and return.
    if let Err(err) = std::fs::write(&temp_path, json.as_bytes()) {
        crate::log::log(&format!(
            "config: failed to write temp file {}: {err}; previous file retained",
            temp_path.display()
        ));
        // Best-effort cleanup in case a partial file was created.
        let _ = std::fs::remove_file(&temp_path);
        return Err(SaveError::Write);
    }

    // Atomically rename the temp file over `path`. On failure, remove the temp
    // file best-effort and leave the original unchanged (R7.10): report Rename.
    if let Err(err) = std::fs::rename(&temp_path, path) {
        crate::log::log(&format!(
            "config: failed to rename {} over {}: {err}; previous file retained",
            temp_path.display(),
            path.display()
        ));
        let _ = std::fs::remove_file(&temp_path);
        return Err(SaveError::Rename);
    }

    Ok(())
}

/// Build the temp sidecar path for an atomic save: `<path>.<pid>.tmp` in the
/// same directory as `path`. Including the process id avoids collisions between
/// concurrent saves while keeping the file beside its target so the subsequent
/// rename stays on one volume.
fn temp_sidecar_path(path: &Path) -> std::path::PathBuf {
    let pid = std::process::id();
    match path.file_name() {
        Some(name) => {
            let mut file_name = name.to_os_string();
            file_name.push(format!(".{pid}.tmp"));
            path.with_file_name(file_name)
        }
        // No file name component (e.g. a bare directory): fall back to a plain
        // sidecar so we still write somewhere adjacent.
        None => path.with_file_name(format!("settings.json.{pid}.tmp")),
    }
}

/// How the config dialog should be presented relative to a parent window
/// (R1.3–R1.5). The native UI layer reads this to decide whether to create a
/// standalone top-level window or a child modal to an existing window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogModality {
    /// A standalone top-level dialog, owned by nothing (R1.3 for `/c`, R1.5 for
    /// no-arg).
    Standalone,
    /// A dialog modal to the given parent window handle (R1.4 for `/c:<hwnd>`).
    ModalTo(Hwnd),
}

/// Map an optional parent window handle to the dialog's presentation mode
/// (R1.3–R1.5).
///
/// - `None` -> [`DialogModality::Standalone`]: `/c` and the no-arg launch open a
///   standalone configuration window (R1.3, R1.5).
/// - `Some(0)` -> [`DialogModality::Standalone`]: a zero handle is not a valid
///   window, so rather than failing we degrade gracefully to standalone.
/// - `Some(hwnd)` with `hwnd != 0` -> [`DialogModality::ModalTo(hwnd)`]: the
///   `/c:<hwnd>` form is modal to the supplied parent (R1.4).
pub fn modality_for(parent: Option<Hwnd>) -> DialogModality {
    match parent {
        Some(hwnd) if hwnd != 0 => DialogModality::ModalTo(hwnd),
        _ => DialogModality::Standalone,
    }
}

/// Normalize a settings value assembled by the UI into one guaranteed to satisfy
/// the species-count invariant before it is written (R7.9).
///
/// [`Settings`] is already the strict, always-in-range type produced by
/// [`settings::load_settings`], so every numeric field is in range by
/// construction and is NOT re-validated here. The one invariant a UI could still
/// violate while assembling an in-memory value is the species-array count, so
/// this defensively enforces the documented `1..=8` bound
/// ([`settings::ranges::SPECIES_COUNT`]):
///
/// - empty `species` -> exactly one built-in default species (R6.7), matching
///   the loader's behaviour for a zero-species file.
/// - more than 8 species -> truncated to the first 8 (R6.2).
/// - 1..=8 species -> returned unchanged.
///
/// The UI calls this immediately before [`save_from_dialog`] so the written file
/// always satisfies R7.9's range and count guarantees.
pub fn normalize_for_save(settings: &Settings) -> Settings {
    let (_min, max) = settings::ranges::SPECIES_COUNT;
    let mut normalized = settings.clone();
    if normalized.species.is_empty() {
        normalized.species = vec![settings::Species::default_species()];
    } else if normalized.species.len() > max {
        normalized.species.truncate(max);
    }
    normalized
}

/// Save `settings` from the dialog's Save button, surfacing a user-facing error
/// indication on failure (R7.9, R7.10).
///
/// This wraps [`save_settings_atomic`]: on success it logs a short confirmation
/// and returns `Ok(())`; on failure it logs a clear, user-facing message
/// (naming the reason and stating the previous settings are kept) and returns
/// the [`SaveError`] so the UI layer can present it.
///
/// Callers should first run [`normalize_for_save`] so the written file satisfies
/// R7.9's guarantees. The previous `settings.json` is retained on any error by
/// [`save_settings_atomic`]'s contract.
///
/// The Win32/egui layer treats a returned `Err` as the trigger to show a modal
/// error dialog (message box) to the user (R7.10); this headless-safe helper
/// models that "error indication" as the logged message plus the returned error,
/// so the behaviour is testable without a display.
pub fn save_from_dialog(path: &Path, settings: &Settings) -> Result<(), SaveError> {
    match save_settings_atomic(path, settings) {
        Ok(()) => {
            crate::log::log(&format!("config: settings saved to {}", path.display()));
            Ok(())
        }
        Err(err) => {
            let reason = match err {
                SaveError::Write => "could not write the settings file",
                SaveError::Rename => "could not replace the settings file",
            };
            crate::log::log(&format!(
                "config: Failed to save settings: {reason}; previous settings kept"
            ));
            Err(err)
        }
    }
}

/// Show the config dialog. `parent` makes it modal to that window (R1.4); `None`
/// is a standalone top-level dialog (R1.3, R1.5).
///
/// This loads the current validated [`Settings`] from
/// [`settings::default_path`] and hands off to the native dialog, which lets the
/// user edit the global and per-species fields and, on Save, calls
/// [`save_settings_atomic`] to write them back (R7.9, R7.10).
///
/// The native Win32/egui window is platform-specific and cannot run headlessly,
/// so the default build loads the current settings and returns without opening a
/// window; the real UI is wired behind a platform feature later. The function is
/// panic-free and never blocks on or requires a display.
pub fn show_dialog(parent: Option<Hwnd>) {
    // Load the current, already-validated settings the dialog will edit. Loading
    // is infallible and never panics; a missing/invalid file yields defaults.
    let settings = settings::load_settings(&settings::default_path());

    // `parent` selects modality: `Some(hwnd != 0)` makes the dialog modal to
    // that window (R1.4); `None` or a zero handle is a standalone top-level
    // dialog (R1.3, R1.5).
    let modality = modality_for(parent);

    #[cfg(all(windows, feature = "win32-ui"))]
    {
        // The native dialog is created here: construct the window according to
        // `modality` (a child modal to the parent for `DialogModality::ModalTo`,
        // or a standalone top-level window for `DialogModality::Standalone`),
        // bind the loaded `settings` to editable fields, and on Save normalize
        // then persist the edited value:
        //
        //     let edited = /* fields collected from the UI */;
        //     let to_save = normalize_for_save(&edited);
        //     if save_from_dialog(&settings::default_path(), &to_save).is_err() {
        //         // show a modal error message box (R7.10); previous file kept.
        //     }
        //
        // Not built by default because it requires a display.
        let _ = &settings;
        let _ = modality;
    }

    // Default build: settings are loaded and the presentation mode is computed
    // and ready for the UI layer; return without opening a window so headless
    // builds and tests stay display-free.
    let _ = settings;
    let _ = modality;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{self, Settings};
    use std::path::PathBuf;

    /// Build a unique temp path under the OS temp dir so tests never touch the
    /// real `%APPDATA%` settings file. The name includes the pid and a label so
    /// parallel tests don't collide.
    fn unique_temp_path(label: &str) -> PathBuf {
        let name = format!(
            "slime_mold_cfg_test_{}_{}_{}.json",
            label,
            std::process::id(),
            // A nanosecond stamp keeps repeated runs within a process distinct.
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        std::env::temp_dir().join(name)
    }

    /// A Settings that visibly differs from the defaults so round-trips prove we
    /// read back the SAVED values, not freshly-defaulted ones.
    fn modified_settings() -> Settings {
        let mut s = Settings::default();
        s.global.resolution_scale = 0.5;
        s.species[0].color = [0.25, 0.5, 0.75];
        s.species[0].agent_count = 1234;
        s
    }

    #[test]
    fn save_then_load_round_trips_modified_settings() {
        // R7.9: a saved file is valid JSON the loader reads back unchanged.
        let path = unique_temp_path("roundtrip");
        let expected = modified_settings();

        let result = save_settings_atomic(&path, &expected);
        assert_eq!(result, Ok(()), "save should succeed");

        let loaded = settings::load_settings(&path);
        assert_eq!(
            loaded, expected,
            "loaded settings must equal the saved (modified) settings, not defaults"
        );
        // Prove the modified fields specifically survived the trip.
        assert_eq!(loaded.global.resolution_scale, 0.5);
        assert_eq!(loaded.species[0].color, [0.25, 0.5, 0.75]);
        assert_eq!(loaded.species[0].agent_count, 1234);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_overwrites_existing_file() {
        // R7.9: a successful save replaces whatever was there before.
        let path = unique_temp_path("overwrite");

        // Seed with defaults first.
        let defaults = Settings::default();
        assert_eq!(save_settings_atomic(&path, &defaults), Ok(()));
        let first = settings::load_settings(&path);
        assert_eq!(first, defaults);

        // Now overwrite with modified settings and confirm the new values win.
        let modified = modified_settings();
        assert_eq!(save_settings_atomic(&path, &modified), Ok(()));
        let second = settings::load_settings(&path);
        assert_eq!(
            second, modified,
            "second save must overwrite the first file's contents"
        );
        assert_ne!(second, defaults);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_leaves_no_temp_sidecar() {
        // R7.10 atomicity sanity: the temp sidecar is consumed by the rename, so
        // no leftover `.tmp` file remains for this path after a successful save.
        let path = unique_temp_path("notmp");
        let sidecar = temp_sidecar_path(&path);

        assert_eq!(save_settings_atomic(&path, &modified_settings()), Ok(()));
        assert!(
            !sidecar.exists(),
            "temp sidecar {} should not remain after a successful save",
            sidecar.display()
        );
        assert!(path.exists(), "the target file should exist after save");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&sidecar);
    }

    #[test]
    fn written_file_is_valid_json() {
        // R7.9: the serialized form is valid JSON that parses as an object.
        let path = unique_temp_path("validjson");
        assert_eq!(save_settings_atomic(&path, &modified_settings()), Ok(()));

        let text = std::fs::read_to_string(&path).expect("file should exist and be readable");
        let value: serde_json::Value =
            serde_json::from_str(&text).expect("saved file must be valid JSON");
        assert!(value.is_object(), "top-level JSON must be an object");
        assert!(value.get("global").is_some(), "must contain a global object");
        assert!(value.get("species").is_some(), "must contain a species array");

        let _ = std::fs::remove_file(&path);
    }

    // ---- Task 16.2: modality mapping (R1.3–R1.5) -------------------------

    #[test]
    fn modality_none_is_standalone() {
        // R1.3 / R1.5: `/c` and the no-arg launch open a standalone dialog.
        assert_eq!(modality_for(None), DialogModality::Standalone);
    }

    #[test]
    fn modality_zero_handle_degrades_to_standalone() {
        // A zero handle is not a valid window, so it degrades to standalone
        // rather than failing.
        assert_eq!(modality_for(Some(0)), DialogModality::Standalone);
    }

    #[test]
    fn modality_nonzero_handle_is_modal_to_parent() {
        // R1.4: `/c:<hwnd>` is modal to the supplied parent window.
        assert_eq!(modality_for(Some(123)), DialogModality::ModalTo(123));
    }

    // ---- Task 16.2: pre-save normalization (R7.9) ------------------------

    #[test]
    fn normalize_empty_species_yields_one_default() {
        // R6.7 / R7.9: a UI that assembled zero species gets exactly one
        // built-in default species before the file is written.
        let mut s = Settings::default();
        s.species.clear();
        assert!(s.species.is_empty());

        let normalized = normalize_for_save(&s);
        assert_eq!(normalized.species.len(), 1);
        assert_eq!(normalized.species[0], settings::Species::default_species());
    }

    #[test]
    fn normalize_too_many_species_truncates_to_eight() {
        // R6.2 / R7.9: more than 8 species is truncated to the first 8.
        let mut s = Settings::default();
        s.species = vec![settings::Species::default_species(); 10];
        assert_eq!(s.species.len(), 10);

        let normalized = normalize_for_save(&s);
        assert_eq!(normalized.species.len(), 8);
    }

    #[test]
    fn normalize_in_range_species_unchanged() {
        // R7.9: an in-range species count (1..=8) is returned unchanged.
        let mut s = Settings::default();
        s.species = vec![settings::Species::default_species(); 3];

        let normalized = normalize_for_save(&s);
        assert_eq!(normalized.species.len(), 3);
        assert_eq!(normalized, s);
    }

    // ---- Task 16.2: save-with-feedback wrapper (R7.9, R7.10) -------------

    #[test]
    fn save_from_dialog_success_round_trips() {
        // R7.9: the success path writes a file the loader reads back unchanged.
        let path = unique_temp_path("from_dialog_ok");
        let expected = modified_settings();

        let result = save_from_dialog(&path, &expected);
        assert_eq!(result, Ok(()), "save_from_dialog should succeed");

        let loaded = settings::load_settings(&path);
        assert_eq!(
            loaded, expected,
            "loaded settings must equal the saved settings via save_from_dialog"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_from_dialog_error_when_parent_is_a_file() {
        // R7.10: saving under a path whose parent is a regular file cannot
        // create the temp sidecar, so the save fails and the error is surfaced
        // (and logged) rather than panicking. The previous file is untouched.
        let parent_file = unique_temp_path("from_dialog_parent_file");
        // Create a regular file where a directory would be required.
        std::fs::write(&parent_file, b"not a directory").expect("seed parent file");

        // A target "inside" that file: its parent component is the regular file.
        let target = parent_file.join("settings.json");

        let result = save_from_dialog(&target, &modified_settings());
        assert!(
            result.is_err(),
            "saving under a file-as-directory path should fail, got {result:?}"
        );

        let _ = std::fs::remove_file(&parent_file);
    }
}
