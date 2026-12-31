//! Non-fatal diagnostic logger (R2.8–R2.9, R11.6, R7.3).
//!
//! Append-only writes to `%APPDATA%\SlimeMoldScreensaver\screensaver.log`. Every
//! failure — resolving the path, creating the directory, opening the file, or
//! writing the line — is swallowed so a logging error can never panic, unwrap,
//! or propagate to a caller (R11.6). The loader, backend selector, engines, and
//! display manager all call [`log`]; a disk/permission problem there must not
//! terminate or disrupt the current operation.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use directories::BaseDirs;

/// Application subdirectory under the roaming config dir (`%APPDATA%`).
const APP_DIR: &str = "SlimeMoldScreensaver";
/// Diagnostic log file name.
const LOG_FILE: &str = "screensaver.log";

/// Resolve the diagnostic log path (R7.3, R11.6).
///
/// On Windows this is `%APPDATA%\SlimeMoldScreensaver\screensaver.log`
/// (`BaseDirs::config_dir()` maps to `FOLDERID_RoamingAppData`). Returns
/// `None` when the config directory cannot be resolved (e.g. no valid home
/// directory), so callers can treat logging as unavailable rather than failing.
pub fn log_path() -> Option<PathBuf> {
    let base = BaseDirs::new()?;
    Some(base.config_dir().join(APP_DIR).join(LOG_FILE))
}

/// Back-compat alias kept for callers that referenced the earlier name.
/// Falls back to a relative path if the config dir cannot be resolved so the
/// return type stays infallible; prefer [`log_path`] when you need to know
/// whether resolution succeeded.
pub fn default_log_path() -> PathBuf {
    log_path().unwrap_or_else(|| PathBuf::from(LOG_FILE))
}

/// Record one diagnostic line, prefixed with a coarse UNIX-seconds timestamp.
///
/// Appends `"<seconds> <message>\n"` to the log file, creating the parent
/// directory and the file if missing. This is strictly best-effort: if the
/// path cannot be resolved, the directory cannot be created, the file cannot be
/// opened, or the write fails, the error is swallowed and the call returns
/// normally. It never panics and never propagates an error (R11.6).
pub fn log(message: &str) {
    // Resolve the path; give up silently if the config dir is unavailable.
    let Some(path) = log_path() else {
        return;
    };

    // Best-effort create of the parent directory. Ignore any error (it may
    // already exist, or creation may be denied — either way we try the open).
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    // Coarse timestamp: seconds since the UNIX epoch. If the clock is set
    // before the epoch we simply log 0 rather than failing.
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // Append-and-create; swallow any open error.
    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) else {
        return;
    };

    // Swallow any write error — a failed diagnostic write is never fatal.
    let _ = writeln!(file, "{secs} {message}");
}
