//! Command-line parsing into a [`RunMode`] (R1.1–R1.6, R1.10, R9.5).
//!
//! The actual R1 mapping logic is implemented in task 2; this module defines
//! the public shape (`RunMode`, `parse_args`, `parse_hwnd`) so the entry point
//! and later tasks can compile against it.

/// A raw Win32 window handle passed by the screen-saver subsystem.
///
/// Kept as a plain integer at the parsing boundary so the pure argument logic
/// has no platform dependency; the display layer wraps it in a real handle.
pub type Hwnd = u64;

/// The run mode the `.scr` process was launched in, derived from the command
/// line per the R1 mapping table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// `/s` — run the simulation full-screen across displays (R1.1).
    FullScreen,
    /// `/p <hwnd>` — render into the preview child window (R1.2).
    Preview(Hwnd),
    /// `/c`, `/c:<hwnd>`, no args, or unknown flag — show the config dialog.
    /// `Some(hwnd)` makes the dialog modal to that parent (R1.3–R1.6).
    Config(Option<Hwnd>),
    /// `/p` with a missing or invalid HWND — terminate silently (R1.10).
    Exit,
}

/// Map a command line to a [`RunMode`] per the R1 table.
///
/// The leading flag is normalized to lowercase and both the glued (`/c:12345`,
/// `/p:12345`) and separate-token (`/p 12345`) HWND forms are recognized.
///
/// - no args           -> `Config(None)`  (R1.5)
/// - `/c`              -> `Config(None)`  (R1.3)
/// - `/c:<hwnd>`       -> `Config(parse_hwnd(..))`; an invalid HWND degrades to
///   `Config(None)` rather than `Exit`, since config must still appear (R1.4).
/// - `/s`              -> `FullScreen`     (R1.1)
/// - `/p <hwnd>`       -> `Preview(h)` or `Exit` if missing/invalid (R1.2, R1.10)
/// - `/p:<hwnd>`       -> `Preview(h)` or `Exit` if invalid
/// - anything else     -> `Config(None)`   (R1.6, R9.5)
pub fn parse_args(args: &[String]) -> RunMode {
    let first = match args.first() {
        Some(token) => token.to_ascii_lowercase(),
        None => return RunMode::Config(None), // R1.5
    };

    if first == "/c" {
        return RunMode::Config(None); // R1.3
    }
    if let Some(rest) = first.strip_prefix("/c:") {
        // R1.4 best-effort: an invalid HWND degrades to a non-modal config
        // dialog rather than exiting — config must still appear.
        return RunMode::Config(parse_hwnd_str(rest));
    }
    if first == "/s" {
        return RunMode::FullScreen; // R1.1
    }
    if first == "/p" {
        // Separate-token form: `/p 12345` (R1.2, R1.10).
        return match parse_hwnd(args.get(1)) {
            Some(h) => RunMode::Preview(h),
            None => RunMode::Exit,
        };
    }
    if let Some(rest) = first.strip_prefix("/p:") {
        // Glued form: `/p:12345`.
        return match parse_hwnd_str(rest) {
            Some(h) => RunMode::Preview(h),
            None => RunMode::Exit,
        };
    }

    RunMode::Config(None) // R1.6, R9.5
}

/// Parse a window-handle token, accepting decimal and `0x`-prefixed hex and
/// rejecting zero, empty, or non-numeric input (R1.4, R1.10).
///
/// The public signature takes `Option<&String>` because `lib.rs` re-exports it
/// and the `/p <hwnd>` form supplies the HWND as a borrowed owned token; it
/// delegates to [`parse_hwnd_str`] so the glued (`/c:123`, `/p:123`) and
/// separate-token forms share one hwnd-parsing routine.
pub fn parse_hwnd(token: Option<&String>) -> Option<Hwnd> {
    parse_hwnd_str(token?.as_str())
}

/// Shared HWND parsing for a raw string slice. Accepts decimal (`"12345"`) and
/// `0x`-prefixed hex (`"0x1A2B"`, case-insensitive prefix). Rejects the empty
/// string, non-numeric text, out-of-range values, and zero (a zero handle is
/// invalid), returning `None` in every rejected case.
fn parse_hwnd_str(token: &str) -> Option<Hwnd> {
    let value = match token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
    {
        Some(hex) => Hwnd::from_str_radix(hex, 16).ok()?,
        None => token.parse::<Hwnd>().ok()?,
    };

    // A zero handle is not a valid window; reject it (R1.4, R1.10).
    if value == 0 {
        None
    } else {
        Some(value)
    }
}
