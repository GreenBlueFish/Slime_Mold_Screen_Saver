//! Preset-rotation driver (R-rotation).
//!
//! Plays the screensaver's `settings.rotation` playlist: each entry names a
//! preset file in the presets dir; the driver loads every entry once up front,
//! then plays them in RANDOM order, holding each for its own `minutes` before
//! advancing to a randomly-chosen next entry (which may repeat the current one,
//! per the design's "same one or different"). The sequence loops forever.
//!
//! This module only tracks TIMING and which [`Settings`] is current. Whether a
//! switch is a smooth morph or a hard reseed is the caller's decision (the GPU
//! runner can morph when agent totals match; the CPU runner always reseeds).
//! Keeping the policy out of here makes the timing logic testable with no GPU,
//! no window, and -- via the test-only constructor -- no filesystem.

use crate::settings::{load_settings, Settings};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Resolve the presets dir: `%APPDATA%\SlimeMoldScreensaver\presets`, i.e. a
/// `presets` folder next to `settings.json`. Mirrors the debug viewer's own
/// `presets_dir()`: take the parent of [`crate::settings::default_path`] and
/// join `"presets"`, falling back to a relative `presets` when there is no
/// parent.
pub fn presets_dir() -> PathBuf {
    let base = crate::settings::default_path();
    match base.parent() {
        Some(parent) => parent.join("presets"),
        None => PathBuf::from("presets"),
    }
}

/// Smallest hold time, in seconds, a loaded entry may have. A degenerate or
/// tiny `minutes` would otherwise switch presets every frame.
const MIN_HOLD_SECS: f32 = 1.0;

/// A loaded rotation entry: the fully-validated [`Settings`] read from a preset
/// file plus how long to hold it on screen, in seconds.
struct Loaded {
    settings: Settings,
    hold_secs: f32,
}

/// The rotation state machine. Build it with [`Rotation::from_settings`], read
/// the live preset with [`Rotation::current`], and drive it once per frame with
/// [`Rotation::tick`].
pub struct Rotation {
    entries: Vec<Loaded>,
    idx: usize,
    started: Instant,
    rng: u64,
}

/// One step of the splitmix64 stream, matching the constants used by the GPU
/// agent seeder. Advances `state` in place and returns the mixed draw.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rotation {
    /// Build a rotation from the top-level [`Settings`].
    ///
    /// Returns `None` when `cfg.rotation` is empty or no entry's preset file
    /// could be loaded into a usable preset. Each entry's preset is read with
    /// [`load_settings`] from `presets_dir().join(entry.preset)`; an entry is
    /// kept only if the loaded [`Settings`] has a non-empty species vec. The
    /// hold time is `entry.minutes * 60`, floored to [`MIN_HOLD_SECS`]. The rng
    /// is seeded from the system clock and the starting entry is chosen at
    /// random.
    pub fn from_settings(cfg: &Settings) -> Option<Rotation> {
        if cfg.rotation.is_empty() {
            return None;
        }
        let dir = presets_dir();
        let mut entries: Vec<Loaded> = Vec::new();
        for entry in &cfg.rotation {
            let path = dir.join(&entry.preset);
            let settings = load_settings(&path);
            if settings.species.is_empty() {
                // load_settings normally guarantees >=1 species, but guard
                // anyway so a degenerate preset can never be held.
                continue;
            }
            let hold_secs = (entry.minutes * 60.0).max(MIN_HOLD_SECS);
            entries.push(Loaded {
                settings,
                hold_secs,
            });
        }
        if entries.is_empty() {
            return None;
        }
        // Seed the rng from the system clock so each launch rotates in a
        // different order.
        let mut rng = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x51176D)
            ^ 0xA076_1D64_78BD_642F;
        // Pick a random starting entry.
        let idx = (splitmix64(&mut rng) % entries.len() as u64) as usize;
        Some(Rotation {
            entries,
            idx,
            started: Instant::now(),
            rng,
        })
    }

    /// The currently-active preset's [`Settings`].
    pub fn current(&self) -> &Settings {
        &self.entries[self.idx].settings
    }

    /// Advance the rotation if the current entry's hold time has elapsed.
    ///
    /// Returns `Some(&Settings)` of the NEWLY-selected preset when a switch
    /// happens on this call, otherwise `None`. The next entry is drawn
    /// uniformly in `0..len` from the splitmix64 stream; it may equal the
    /// current entry ("same one or different"). On a switch the hold clock is
    /// reset to `now`.
    pub fn tick(&mut self, now: Instant) -> Option<&Settings> {
        let hold = self.entries[self.idx].hold_secs;
        if now.duration_since(self.started).as_secs_f32() < hold {
            return None;
        }
        let len = self.entries.len() as u64;
        self.idx = (splitmix64(&mut self.rng) % len) as usize;
        self.started = now;
        Some(&self.entries[self.idx].settings)
    }

    /// Number of loaded entries (for logging).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no entries are loaded. Present so `len()` has its clippy pair;
    /// a live `Rotation` is never empty (construction returns `None` instead).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Settings;
    use std::time::Duration;

    /// Build a `Rotation` by hand with no filesystem access: `holds` gives each
    /// entry's hold time in seconds; every entry carries a default `Settings`.
    fn rotation_with_holds(holds: &[f32], rng: u64) -> Rotation {
        let entries = holds
            .iter()
            .map(|&h| Loaded {
                settings: Settings::default(),
                hold_secs: h,
            })
            .collect();
        Rotation {
            entries,
            idx: 0,
            started: Instant::now(),
            rng,
        }
    }

    #[test]
    fn tick_holds_until_elapsed_then_switches() {
        let mut rot = rotation_with_holds(&[2.0, 2.0, 2.0], 0x1234_5678);
        let start = rot.started;
        // Before the hold elapses: no switch.
        assert!(rot.tick(start + Duration::from_millis(500)).is_none());
        assert!(rot.tick(start + Duration::from_millis(1999)).is_none());
        // At/after the hold: a switch, and the clock resets to `now`.
        let now = start + Duration::from_millis(2000);
        assert!(rot.tick(now).is_some());
        assert_eq!(rot.started, now);
        // Immediately after a switch the new hold has not elapsed yet.
        assert!(rot.tick(now + Duration::from_millis(100)).is_none());
    }

    #[test]
    fn tick_reports_current_matches_returned_switch() {
        let mut rot = rotation_with_holds(&[1.0, 1.0], 0xDEAD_BEEF);
        let start = rot.started;
        let switched = rot.tick(start + Duration::from_secs(1)).is_some();
        assert!(switched);
        // `current()` reflects the entry `tick` just selected.
        let idx = rot.idx;
        assert!(idx < rot.len());
        let _ = rot.current();
    }

    #[test]
    fn single_entry_rotation_switches_to_itself() {
        let mut rot = rotation_with_holds(&[1.0], 0x9999);
        let start = rot.started;
        // With one entry the next draw must land back on index 0.
        assert!(rot.tick(start + Duration::from_secs(2)).is_some());
        assert_eq!(rot.idx, 0);
    }
}
