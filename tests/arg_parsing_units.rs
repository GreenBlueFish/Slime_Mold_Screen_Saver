//! Example-based unit tests for the command-line argument parser
//! (`parse_args` / `parse_hwnd`) covering concrete R1 edge cases.
//!
//! Feature: slime-mold-screensaver, Task 2.3
//! Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.5
//!
//! These are deliberately example-based (not property-based); the property
//! test lives in a separate file (`tests/arg_parsing_proptest.rs`). Expected
//! values here are matched to the actual implementation in `src/entry.rs`:
//! a zero HWND is invalid, an invalid `/c:` HWND degrades to `Config(None)`
//! (config must still appear), and an invalid/missing `/p` HWND yields `Exit`.

use slime_mold_screensaver::entry::{parse_args, parse_hwnd, RunMode};

/// Build an owned `Vec<String>` from string-slice literals so we can pass a
/// `&[String]` to `parse_args` (which takes borrowed owned tokens, mirroring
/// `std::env::args().collect()`).
fn args(tokens: &[&str]) -> Vec<String> {
    tokens.iter().map(|t| t.to_string()).collect()
}

// --- No-args and config flag (R1.5, R1.3) -------------------------------

#[test]
fn empty_args_is_config_none() {
    // R1.5: no arguments -> config dialog, non-modal.
    assert_eq!(parse_args(&args(&[])), RunMode::Config(None));
}

#[test]
fn config_flag_is_config_none() {
    // R1.3: `/c` -> config dialog, non-modal.
    assert_eq!(parse_args(&args(&["/c"])), RunMode::Config(None));
}

#[test]
fn config_flag_uppercase_is_config_none() {
    // Leading flag is normalized to lowercase, so `/C` behaves like `/c`.
    assert_eq!(parse_args(&args(&["/C"])), RunMode::Config(None));
}

// --- Full-screen flag (R1.1) --------------------------------------------

#[test]
fn fullscreen_flag_lowercase() {
    // R1.1: `/s` -> full-screen.
    assert_eq!(parse_args(&args(&["/s"])), RunMode::FullScreen);
}

#[test]
fn fullscreen_flag_uppercase() {
    // Case-insensitive leading flag: `/S` -> full-screen.
    assert_eq!(parse_args(&args(&["/S"])), RunMode::FullScreen);
}

#[test]
fn fullscreen_ignores_trailing_args() {
    // Extra trailing tokens after `/s` are ignored.
    assert_eq!(parse_args(&args(&["/s", "extra"])), RunMode::FullScreen);
}

// --- Config with glued HWND (R1.4) --------------------------------------

#[test]
fn config_glued_decimal_hwnd_is_modal() {
    // `/c:12345` -> modal config parented to that window.
    assert_eq!(
        parse_args(&args(&["/c:12345"])),
        RunMode::Config(Some(12345))
    );
}

#[test]
fn config_glued_hex_hwnd_is_modal() {
    // `/c:0x1A2B` -> hex HWND parsed to its decimal value.
    assert_eq!(
        parse_args(&args(&["/c:0x1A2B"])),
        RunMode::Config(Some(0x1A2B))
    );
}

#[test]
fn config_glued_zero_hwnd_degrades_to_config_none() {
    // R1.4 best-effort: a zero handle is invalid, but config must still
    // appear, so it degrades to a non-modal `Config(None)` (not `Exit`).
    assert_eq!(parse_args(&args(&["/c:0"])), RunMode::Config(None));
}

#[test]
fn config_glued_nonnumeric_hwnd_degrades_to_config_none() {
    // Invalid (non-numeric) HWND after `/c:` -> non-modal config.
    assert_eq!(parse_args(&args(&["/c:notanum"])), RunMode::Config(None));
}

#[test]
fn config_glued_empty_hwnd_degrades_to_config_none() {
    // Empty HWND after `/c:` -> non-modal config.
    assert_eq!(parse_args(&args(&["/c:"])), RunMode::Config(None));
}

// --- Preview with separate-token and glued HWND (R1.2) ------------------

#[test]
fn preview_separate_decimal_hwnd() {
    // R1.2: `/p 12345` -> preview into that child window.
    assert_eq!(
        parse_args(&args(&["/p", "12345"])),
        RunMode::Preview(12345)
    );
}

#[test]
fn preview_separate_hex_hwnd() {
    // `/p 0x1a2b` -> hex HWND parsed to its decimal value.
    assert_eq!(
        parse_args(&args(&["/p", "0x1a2b"])),
        RunMode::Preview(0x1A2B)
    );
}

#[test]
fn preview_glued_decimal_hwnd() {
    // `/p:12345` -> preview (glued form).
    assert_eq!(parse_args(&args(&["/p:12345"])), RunMode::Preview(12345));
}

// --- Preview with missing/invalid HWND -> Exit (R1.10) ------------------

#[test]
fn preview_missing_hwnd_is_exit() {
    // R1.10: `/p` with no HWND token -> silent exit.
    assert_eq!(parse_args(&args(&["/p"])), RunMode::Exit);
}

#[test]
fn preview_zero_hwnd_is_exit() {
    // Zero is an invalid handle -> exit.
    assert_eq!(parse_args(&args(&["/p", "0"])), RunMode::Exit);
}

#[test]
fn preview_nonnumeric_hwnd_is_exit() {
    // Non-numeric HWND token -> exit.
    assert_eq!(parse_args(&args(&["/p", "abc"])), RunMode::Exit);
}

#[test]
fn preview_glued_zero_hwnd_is_exit() {
    // `/p:0` -> exit (zero invalid).
    assert_eq!(parse_args(&args(&["/p:0"])), RunMode::Exit);
}

#[test]
fn preview_glued_empty_hwnd_is_exit() {
    // `/p:` -> exit (empty invalid).
    assert_eq!(parse_args(&args(&["/p:"])), RunMode::Exit);
}

// --- Unknown flags -> Config(None) (R1.6, R9.5) -------------------------

#[test]
fn unknown_slash_flag_is_config_none() {
    assert_eq!(parse_args(&args(&["/x"])), RunMode::Config(None));
}

#[test]
fn unknown_double_dash_flag_is_config_none() {
    assert_eq!(parse_args(&args(&["--help"])), RunMode::Config(None));
}

#[test]
fn unknown_garbage_token_is_config_none() {
    assert_eq!(parse_args(&args(&["garbage"])), RunMode::Config(None));
}

// --- parse_hwnd direct (R1.4, R1.10) ------------------------------------

#[test]
fn parse_hwnd_decimal() {
    let s = "12345".to_string();
    assert_eq!(parse_hwnd(Some(&s)), Some(12345));
}

#[test]
fn parse_hwnd_hex() {
    let s = "0xFF".to_string();
    assert_eq!(parse_hwnd(Some(&s)), Some(255));
}

#[test]
fn parse_hwnd_zero_is_none() {
    // A zero handle is not a valid window.
    let s = "0".to_string();
    assert_eq!(parse_hwnd(Some(&s)), None);
}

#[test]
fn parse_hwnd_empty_is_none() {
    let s = "".to_string();
    assert_eq!(parse_hwnd(Some(&s)), None);
}

#[test]
fn parse_hwnd_decimal_point_is_none() {
    // Non-integer numeric text is rejected.
    let s = "12.5".to_string();
    assert_eq!(parse_hwnd(Some(&s)), None);
}

#[test]
fn parse_hwnd_negative_is_none() {
    // Negative values do not parse into an unsigned handle.
    let s = "-1".to_string();
    assert_eq!(parse_hwnd(Some(&s)), None);
}

#[test]
fn parse_hwnd_none_is_none() {
    assert_eq!(parse_hwnd(None), None);
}
