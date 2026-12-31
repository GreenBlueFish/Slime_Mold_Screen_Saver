//! Property-based tests for command-line argument parsing.
//!
//! Feature: slime-mold-screensaver, Property 5
//! Property 5: Argument parsing maps every command line to the correct run mode.
//! Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.5
//!
//! These live in a separate integration-test crate (not inside `src/entry.rs`)
//! so they never collide with the plain `#[cfg(test)]` unit tests that task 2.3
//! adds to `entry.rs`. They exercise the public API only.

use proptest::prelude::*;
use slime_mold_screensaver::entry::{parse_args, parse_hwnd, RunMode};

/// Convenience: build an owned `Vec<String>` from string slices, matching the
/// `&[String]` slice `parse_args` expects.
fn args(tokens: &[&str]) -> Vec<String> {
    tokens.iter().map(|s| s.to_string()).collect()
}

/// Randomly re-case each ASCII letter in `s`. Used to prove the leading flag is
/// matched case-insensitively (the implementation lowercases the whole token).
fn mixed_case(s: &str, mask: &[bool]) -> String {
    s.chars()
        .enumerate()
        .map(|(i, c)| {
            if mask.get(i).copied().unwrap_or(false) {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

proptest! {
    // Default is 256 cases; keep it (well above the required >= 100).
    #![proptest_config(ProptestConfig::with_cases(256))]

    // --- Totality (R1.6, R9.5) -------------------------------------------
    // For ANY arbitrary argument vector, parse_args never panics and always
    // returns some RunMode. The match asserts exhaustiveness/totality.
    #[test]
    fn parse_args_is_total(raw in proptest::collection::vec(".*", 0..6)) {
        let mode = parse_args(&raw);
        match mode {
            RunMode::FullScreen
            | RunMode::Preview(_)
            | RunMode::Config(_)
            | RunMode::Exit => {}
        }
    }

    // --- /s -> FullScreen (R1.1) -----------------------------------------
    #[test]
    fn slash_s_is_fullscreen(case in proptest::collection::vec(any::<bool>(), 2)) {
        let flag = mixed_case("/s", &case);
        prop_assert_eq!(parse_args(&args(&[&flag])), RunMode::FullScreen);
    }

    // --- /p <hwnd> and /p:<hwnd> -> Preview (R1.2) -----------------------
    #[test]
    fn slash_p_valid_hwnd_is_preview(
        h in 1u64..=u64::MAX,
        case in proptest::collection::vec(any::<bool>(), 2),
    ) {
        let flag = mixed_case("/p", &case);

        // Separate-token decimal form: `/p 12345`.
        prop_assert_eq!(
            parse_args(&args(&[&flag, &h.to_string()])),
            RunMode::Preview(h)
        );

        // Glued decimal form: `/p:12345`.
        let glued = format!("{}:{}", flag, h);
        prop_assert_eq!(parse_args(&args(&[&glued])), RunMode::Preview(h));

        // Hex handle via the separate token (args[1] is not lowercased, but
        // `0x`/`0X` and hex digits are both accepted).
        prop_assert_eq!(
            parse_args(&args(&[&flag, &format!("0x{:x}", h)])),
            RunMode::Preview(h)
        );
    }

    // --- /p with missing/invalid hwnd -> Exit (R1.10) --------------------
    #[test]
    fn slash_p_invalid_hwnd_is_exit(
        case in proptest::collection::vec(any::<bool>(), 2),
        junk in "[A-Za-z_][A-Za-z0-9_]*",
    ) {
        let flag = mixed_case("/p", &case);

        // `/p` alone (missing hwnd).
        prop_assert_eq!(parse_args(&args(&[&flag])), RunMode::Exit);

        // `/p 0` (zero handle is invalid).
        prop_assert_eq!(parse_args(&args(&[&flag, "0"])), RunMode::Exit);

        // `/p <non-numeric>`.
        prop_assert_eq!(parse_args(&args(&[&flag, &junk])), RunMode::Exit);

        // Glued invalid: `/p:0` and `/p:<non-numeric>`.
        prop_assert_eq!(parse_args(&args(&[&format!("{}:0", flag)])), RunMode::Exit);
        prop_assert_eq!(
            parse_args(&args(&[&format!("{}:{}", flag, junk)])),
            RunMode::Exit
        );
    }

    // --- /c and /c:<hwnd> -> Config (R1.3, R1.4) -------------------------
    #[test]
    fn slash_c_maps_to_config(
        h in 1u64..=u64::MAX,
        case in proptest::collection::vec(any::<bool>(), 2),
        junk in "[A-Za-z_][A-Za-z0-9_]*",
    ) {
        let flag = mixed_case("/c", &case);

        // `/c` -> Config(None).
        prop_assert_eq!(parse_args(&args(&[&flag])), RunMode::Config(None));

        // `/c:<valid>` -> Config(Some(h)).
        prop_assert_eq!(
            parse_args(&args(&[&format!("{}:{}", flag, h)])),
            RunMode::Config(Some(h))
        );

        // `/c:<invalid>` degrades to Config(None) (NOT Exit) — config must
        // still appear: `/c:0` and `/c:<non-numeric>`.
        prop_assert_eq!(
            parse_args(&args(&[&format!("{}:0", flag)])),
            RunMode::Config(None)
        );
        prop_assert_eq!(
            parse_args(&args(&[&format!("{}:{}", flag, junk)])),
            RunMode::Config(None)
        );
    }

    // --- no args -> Config(None) (R1.5) ----------------------------------
    #[test]
    fn empty_args_is_config_none(_dummy in any::<bool>()) {
        prop_assert_eq!(parse_args(&args(&[])), RunMode::Config(None));
    }

    // --- unknown flag -> Config(None) (R1.6, R9.5) -----------------------
    // Filter out anything that could accidentally match a known flag once the
    // leading token is lowercased (/s, /p, /c and their glued forms).
    #[test]
    fn unknown_flag_is_config_none(
        token in ".*".prop_filter(
            "must not be a known flag",
            |s| {
                let l = s.to_ascii_lowercase();
                !(l == "/s"
                    || l == "/p"
                    || l == "/c"
                    || l.starts_with("/s")
                    || l.starts_with("/p")
                    || l.starts_with("/c"))
            },
        ),
    ) {
        prop_assert_eq!(parse_args(&args(&[&token])), RunMode::Config(None));
    }

    // --- parse_hwnd round-trips (R1.4, R1.10) ----------------------------
    #[test]
    fn parse_hwnd_round_trips(h in 1u64..=u64::MAX) {
        // Decimal round-trip.
        prop_assert_eq!(parse_hwnd(Some(&h.to_string())), Some(h));
        // Lowercase hex round-trip.
        prop_assert_eq!(parse_hwnd(Some(&format!("0x{:x}", h))), Some(h));
        // Uppercase hex digits round-trip too (prefix may be `0X`).
        prop_assert_eq!(parse_hwnd(Some(&format!("0X{:X}", h))), Some(h));
    }

    // --- parse_hwnd rejects zero / non-numeric / None --------------------
    #[test]
    fn parse_hwnd_rejects_invalid(junk in "[A-Za-z_][A-Za-z0-9_]*") {
        // Zero handle is invalid.
        prop_assert_eq!(parse_hwnd(Some(&"0".to_string())), None);
        prop_assert_eq!(parse_hwnd(Some(&"0x0".to_string())), None);
        // Non-numeric text.
        prop_assert_eq!(parse_hwnd(Some(&junk)), None);
        // Missing token.
        prop_assert_eq!(parse_hwnd(None), None);
    }
}
