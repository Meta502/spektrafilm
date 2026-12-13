//! Canonical-2048 pixel semantics for formerly pixel-valued optical controls.
//!
//! Spec #51 keeps the 35 mm virtual-long-edge convention and treats legacy
//! pixel-valued scanner/Grain controls as canonical 2048-reference pixels. The
//! conversion anchors their calibrated 2048 response without rewriting stored
//! Recipes: at a 2048 long edge the scale is exactly 1.

pub const CANONICAL_LONG_EDGE: usize = 2048;

/// Physical pitch of a canonical 2048-long-edge frame in micrometres.
pub fn canonical_reference_pitch_um(film_format_mm: f64) -> f64 {
    film_format_mm * 1000.0 / CANONICAL_LONG_EDGE as f64
}

/// Multiplier converting a canonical-2048 pixel value to the current pitch.
///
/// Returns 1.0 when the pitch is unknown (for example an injected LUT bake that
/// has not run `preprocess`), preserving the historical pixel value.
pub fn canonical_pixel_scale(pixel_size_um: f64, film_format_mm: f64) -> f64 {
    if !(pixel_size_um.is_finite() && pixel_size_um > 0.0) {
        return 1.0;
    }
    canonical_reference_pitch_um(film_format_mm) / pixel_size_um
}

/// Convert one stored canonical-2048 pixel value to current pixel units.
pub fn canonical_pixels_to_current(value: f64, pixel_size_um: f64, film_format_mm: f64) -> f64 {
    value * canonical_pixel_scale(pixel_size_um, film_format_mm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_anchor_and_scaling() {
        let pitch = canonical_reference_pitch_um(35.0);
        assert!((canonical_pixel_scale(pitch, 35.0) - 1.0).abs() < 1e-12);
        assert!((canonical_pixel_scale(35_000.0 / 3072.0, 35.0) - 1.5).abs() < 1e-9);
        assert!((canonical_pixel_scale(35_000.0 / 1024.0, 35.0) - 0.5).abs() < 1e-9);
        assert_eq!(canonical_pixel_scale(0.0, 35.0), 1.0);
        assert!((canonical_pixel_scale(3_500.0 / 2048.0, 3.5) - 1.0).abs() < 1e-12);
    }
}
