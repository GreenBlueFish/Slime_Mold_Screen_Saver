//! Renderer: maps a trail map to a colored frame (R5.10, R6.6, R8.2).
//!
//! Colors each cell by `species[cell.species].color * cell.intensity`
//! (most-recent depositor owns the color) and presents to the bound surface;
//! also provides a solid-black blanking path for non-primary/failed displays.
//!
//! This module holds the **backend-agnostic, CPU-side mapping** from a trail
//! map to an RGBA8 pixel buffer. It is deliberately pure and free of any GPU or
//! windowing dependency so it can be unit-tested directly and reused by the CPU
//! backend's software present path. Wiring the resulting bytes to an actual
//! surface is the display layer's job (task 13); the GPU render pass that does
//! the same mapping on the device lives in the WGSL shaders (task 11).

use crate::settings::Species;
use crate::sim::{RenderTarget, SurfaceError, TrailMap};

/// Clamp a species id to a valid index into `species`.
///
/// Returns `None` only when `species` is empty; otherwise an out-of-range id
/// saturates to the last valid index so every lookup stays panic-free.
#[inline]
fn species_index(species: &[Species], id: u32) -> Option<usize> {
    if species.is_empty() {
        None
    } else {
        Some((id as usize).min(species.len() - 1))
    }
}

/// Map `channel` in `[0,1]` to an 8-bit value with rounding (R5.10/R6.6).
#[inline]
fn channel_to_u8(channel: f32) -> u8 {
    (channel.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The displayed color of one trail cell (R5.10, R6.6).
///
/// Returns `species[clamp(species_id)].color` scaled by `intensity`, with
/// `intensity` clamped to `[0,1]` and each output channel clamped to `[0,1]`.
/// An out-of-range `species_id` saturates to the last species; an empty
/// `species` slice yields black (`[0,0,0]`). This function never panics.
pub fn color_cell(intensity: f32, species_id: u32, species: &[Species]) -> [f32; 3] {
    let Some(i) = species_index(species, species_id) else {
        return [0.0, 0.0, 0.0];
    };
    // NaN intensity folds to 0 via clamp's documented NaN-to-min behavior is
    // not guaranteed, so coerce non-finite intensity to 0 explicitly.
    let t = if intensity.is_finite() {
        intensity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let c = species[i].color;
    [
        (c[0] * t).clamp(0.0, 1.0),
        (c[1] * t).clamp(0.0, 1.0),
        (c[2] * t).clamp(0.0, 1.0),
    ]
}

/// Convert an HSV hue in turns `[0,1)` (0=red, 1/3=green, 2/3=blue) at full
/// saturation and value to linear RGB in `[0,1]`. Used by the rainbow species
/// feature to turn elapsed time into a cycling color.
pub fn hue_to_rgb(hue_turns: f32) -> [f32; 3] {
    // Wrap into [0,1) then scale to the six 60-degree HSV sectors.
    let h = hue_turns.rem_euclid(1.0) * 6.0;
    let sector = h.floor() as i32;
    // Fractional position within the current sector drives the ramping channel.
    let f = h - sector as f32;
    // S = V = 1, so the rising edge is `f` and the falling edge is `1 - f`.
    let up = f;
    let down = 1.0 - f;
    match sector {
        0 => [1.0, up, 0.0],
        1 => [down, 1.0, 0.0],
        2 => [0.0, 1.0, up],
        3 => [0.0, down, 1.0],
        4 => [up, 0.0, 1.0],
        // sector 5 (and any fallback from rounding at h == 6.0) -> red->magenta.
        _ => [1.0, 0.0, down],
    }
}

/// Given elapsed seconds and a species, return the color to display THIS frame:
/// if `species.rainbow` is true, the hue advances at `rainbow_speed` sweeps/sec
/// (`hue = elapsed * rainbow_speed`, wrapped); otherwise the species' fixed
/// `color` is returned unchanged.
pub fn rainbow_color(species: &crate::settings::Species, elapsed_secs: f32) -> [f32; 3] {
    if species.rainbow {
        hue_to_rgb(elapsed_secs * species.rainbow_speed)
    } else {
        species.color
    }
}

/// Render a whole [`TrailMap`] into a row-major RGBA8 pixel buffer (R5.10,
/// R6.6).
///
/// Produces exactly `map.width * map.height * 4` bytes. Each cell is colored
/// via [`color_cell`] using its intensity and most-recent-depositor species
/// id; each `f32` channel is mapped to `u8` with rounding and alpha is a solid
/// `255`. An empty map (zero width or height, or empty channels) yields an
/// empty `Vec`. Indexing is bounded to the shorter of the two channel lengths,
/// so mismatched buffers never panic.
pub fn render_to_rgba(map: &TrailMap, species: &[Species]) -> Vec<u8> {
    let cells = (map.width as usize) * (map.height as usize);
    if cells == 0 {
        return Vec::new();
    }

    // Guard against any channel being shorter than the declared geometry so a
    // malformed map degrades gracefully instead of panicking.
    let available = map.intensity.len().min(map.species.len());

    let mut out = vec![0u8; cells * 4];
    for i in 0..cells {
        let (intensity, species_id) = if i < available {
            (map.intensity[i], map.species[i])
        } else {
            (0.0, 0)
        };
        let rgb = color_cell(intensity, species_id, species);
        let o = i * 4;
        out[o] = channel_to_u8(rgb[0]);
        out[o + 1] = channel_to_u8(rgb[1]);
        out[o + 2] = channel_to_u8(rgb[2]);
        out[o + 3] = 255;
    }
    out
}

/// A solid-black (zero-luminance) RGBA8 frame of `width * height` pixels
/// (R8.2).
///
/// Every pixel is `(0, 0, 0, 255)`. Used by the blanking path for
/// non-primary/failed displays; the display layer presents these bytes to its
/// surface (task 13).
pub fn black_frame(width: u32, height: u32) -> Vec<u8> {
    let cells = (width as usize) * (height as usize);
    let mut out = vec![0u8; cells * 4];
    // Only the alpha channel is non-zero.
    for px in out.chunks_exact_mut(4) {
        px[3] = 255;
    }
    out
}

/// Produces colored frames for any engine's render target and owns the blanking
/// render path.
///
/// The frame-building itself is the pure [`render_to_rgba`] / [`black_frame`]
/// mapping above; `Renderer` is the backend-agnostic entry the display manager
/// calls. It carries no GPU/pipeline state yet because the surface wiring is
/// the display layer's responsibility (task 13).
pub struct Renderer;

impl Renderer {
    /// Create a renderer. No device/surface state is held here; the display
    /// layer owns the surface it presents to (task 13).
    pub fn new() -> Self {
        Renderer
    }

    /// Present a black (zero-luminance) frame for blanking (R8.2).
    ///
    /// The pixel bytes for the blank frame are produced by [`black_frame`]; the
    /// actual surface present is performed by the display layer (task 13), so
    /// with no surface wired here this is a no-op by design and never fails.
    pub fn blank(&mut self, _target: &RenderTarget) {}

    /// Produce the colored frame from a trail map (R5.10, R6.6).
    ///
    /// Computes the RGBA8 frame via [`render_to_rgba`]. This is the
    /// backend-agnostic entry the display manager calls after each simulation
    /// step; copying the resulting bytes onto an actual surface is the display
    /// layer's job (task 13), so this currently always returns `Ok(())` and
    /// never surfaces an error.
    pub fn render(
        &mut self,
        map: &TrailMap,
        species: &[Species],
        _target: &RenderTarget,
    ) -> Result<(), SurfaceError> {
        let _frame = render_to_rgba(map, species);
        Ok(())
    }
}

impl Default for Renderer {
    fn default() -> Self {
        Renderer::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Species;

    /// Build a species with the given color; other fields are irrelevant to the
    /// renderer so they take the built-in defaults.
    fn species_with_color(color: [f32; 3]) -> Species {
        Species {
            color,
            ..Species::default_species()
        }
    }

    #[test]
    fn color_cell_zero_intensity_is_black() {
        let species = [species_with_color([1.0, 0.0, 0.0])];
        assert_eq!(color_cell(0.0, 0, &species), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn color_cell_full_intensity_is_species_color() {
        let species = [species_with_color([1.0, 0.0, 0.0])];
        assert_eq!(color_cell(1.0, 0, &species), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn color_cell_half_intensity_scales_each_channel() {
        let species = [species_with_color([1.0, 0.6, 0.2])];
        let got = color_cell(0.5, 0, &species);
        assert!((got[0] - 0.5).abs() < 1e-6);
        assert!((got[1] - 0.3).abs() < 1e-6);
        assert!((got[2] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn color_cell_out_of_range_species_clamps_to_last() {
        let species = [
            species_with_color([1.0, 0.0, 0.0]),
            species_with_color([0.0, 0.0, 1.0]),
        ];
        // id 99 saturates to the last species (index 1) -> blue.
        assert_eq!(color_cell(1.0, 99, &species), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn color_cell_empty_species_is_black() {
        let species: [Species; 0] = [];
        assert_eq!(color_cell(1.0, 0, &species), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn color_cell_clamps_intensity_above_one() {
        let species = [species_with_color([1.0, 1.0, 1.0])];
        assert_eq!(color_cell(5.0, 0, &species), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn render_to_rgba_two_cell_two_species_known_bytes() {
        // 2x1 map: cell 0 = species 0 (red) at full intensity, cell 1 =
        // species 1 (blue) at half intensity.
        let species = [
            species_with_color([1.0, 0.0, 0.0]),
            species_with_color([0.0, 0.0, 1.0]),
        ];
        let map = TrailMap {
            width: 2,
            height: 1,
            intensity: vec![1.0, 0.5],
            species: vec![0, 1],
        };
        let bytes = render_to_rgba(&map, &species);
        // 2 cells * 4 bytes = 8 bytes.
        assert_eq!(bytes.len(), 8);
        // Cell 0: red at full -> (255, 0, 0, 255).
        assert_eq!(&bytes[0..4], &[255, 0, 0, 255]);
        // Cell 1: blue at 0.5 -> (0, 0, round(0.5*255)=128, 255).
        assert_eq!(&bytes[4..8], &[0, 0, 128, 255]);
    }

    #[test]
    fn render_to_rgba_empty_map_is_empty() {
        let species = [species_with_color([1.0, 1.0, 1.0])];
        let map = TrailMap {
            width: 0,
            height: 0,
            intensity: Vec::new(),
            species: Vec::new(),
        };
        assert!(render_to_rgba(&map, &species).is_empty());
    }

    #[test]
    fn render_to_rgba_all_zero_intensity_is_black_opaque() {
        let species = [species_with_color([1.0, 1.0, 1.0])];
        let map = TrailMap {
            width: 3,
            height: 2,
            intensity: vec![0.0; 6],
            species: vec![0; 6],
        };
        let bytes = render_to_rgba(&map, &species);
        assert_eq!(bytes.len(), 3 * 2 * 4);
        for px in bytes.chunks_exact(4) {
            assert_eq!(px, &[0, 0, 0, 255]);
        }
    }

    #[test]
    fn black_frame_has_correct_length_and_opaque_black() {
        let bytes = black_frame(4, 3);
        assert_eq!(bytes.len(), 4 * 3 * 4);
        for px in bytes.chunks_exact(4) {
            assert_eq!(px, &[0, 0, 0, 255]);
        }
    }

    #[test]
    fn render_entry_returns_ok() {
        let species = [species_with_color([1.0, 1.0, 1.0])];
        let map = TrailMap {
            width: 1,
            height: 1,
            intensity: vec![0.5],
            species: vec![0],
        };
        let mut r = Renderer::new();
        assert!(r.render(&map, &species, &RenderTarget).is_ok());
    }

    #[test]
    fn hue_to_rgb_zero_is_red() {
        let c = hue_to_rgb(0.0);
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!(c[1].abs() < 1e-6);
        assert!(c[2].abs() < 1e-6);
    }

    #[test]
    fn hue_to_rgb_third_is_green() {
        let c = hue_to_rgb(1.0 / 3.0);
        assert!(c[0].abs() < 1e-6);
        assert!((c[1] - 1.0).abs() < 1e-6);
        assert!(c[2].abs() < 1e-6);
    }

    #[test]
    fn rainbow_color_non_rainbow_returns_fixed_color() {
        let species = species_with_color([0.25, 0.5, 0.75]);
        // rainbow defaults to false, so the fixed color is returned regardless
        // of elapsed time.
        assert_eq!(rainbow_color(&species, 123.4), [0.25, 0.5, 0.75]);
    }

    #[test]
    fn rainbow_color_rainbow_at_zero_is_red() {
        let mut species = species_with_color([0.0, 0.0, 1.0]);
        species.rainbow = true;
        species.rainbow_speed = 0.1;
        let c = rainbow_color(&species, 0.0);
        // At elapsed 0 the hue is 0 -> red, not the fixed blue color.
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!(c[1].abs() < 1e-6);
        assert!(c[2].abs() < 1e-6);
    }
}
