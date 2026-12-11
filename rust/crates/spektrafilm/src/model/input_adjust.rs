//! Per-pixel grade of the incoming scene image.
//!
//! The grade is applied after metering and before the negative is exposed. It
//! works in the input colour space's linear light so that film, halation and
//! grain respond to the graded scene rather than to a post-development look.
//! The identity settings are a strict no-op: callers short-circuit them so the
//! existing pipeline stays bit-exact.

use rayon::prelude::*;

use crate::color::find_rgb_space;
use crate::color::transfer::decode_rgb;
use crate::error::Result;
use crate::image::RgbImage;
use crate::params::InputAdjustParams;

/// 18% middle grey in linear light, matching the auto-exposure and print
/// balance reference used elsewhere in the pipeline.
pub const MIDGREY_LINEAR: f64 = 0.184;

/// Relative luminance coefficients of the input colour space.
pub fn luminance_weights(color_space: &str) -> Result<[f64; 3]> {
    let space = find_rgb_space(color_space)?;
    let mut weights = space.matrix_rgb_to_xyz[1];
    let total: f64 = weights.iter().sum();
    if total != 0.0 {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    Ok(weights)
}

/// Decode the input image in place to linear light when its values are
/// CCTF-encoded.
pub fn decode_to_linear_in_place(
    image: &mut RgbImage,
    color_space: &str,
    apply_cctf_decoding: bool,
) -> Result<()> {
    if !apply_cctf_decoding {
        return Ok(());
    }
    let space = find_rgb_space(color_space)?;
    let Some(decoding) = space.cctf_decoding else {
        return Ok(());
    };
    image.data.par_chunks_exact_mut(3).for_each(|pixel| {
        let decoded = decode_rgb([pixel[0], pixel[1], pixel[2]], Some(decoding));
        pixel.copy_from_slice(&decoded);
    });
    Ok(())
}

/// Apply brightness, contrast and saturation in linear light.
///
/// Returns immediately when every control is at its identity value.
pub fn apply_input_adjust(
    image: &mut RgbImage,
    adjust: &InputAdjustParams,
    color_space: &str,
    apply_cctf_decoding: bool,
) -> Result<()> {
    if adjust.is_identity() {
        return Ok(());
    }

    decode_to_linear_in_place(image, color_space, apply_cctf_decoding)?;
    let weights = luminance_weights(color_space)?;
    let contrast = adjust.contrast;
    let saturation = adjust.saturation;
    let brightness = 2.0_f64.powf(adjust.brightness_ev);

    image.data.par_chunks_exact_mut(3).for_each(|pixel| {
        let mut rgb = [pixel[0], pixel[1], pixel[2]];

        if saturation != 1.0 {
            let luma = rgb[0] * weights[0] + rgb[1] * weights[1] + rgb[2] * weights[2];
            for value in &mut rgb {
                // Negative light is unphysical and would make the power
                // contrast undefined below.
                *value = (luma + saturation * (*value - luma)).max(0.0);
            }
        }

        if contrast != 1.0 {
            for value in &mut rgb {
                let ratio = value.max(0.0) / MIDGREY_LINEAR;
                *value = MIDGREY_LINEAR * ratio.powf(contrast);
            }
        }

        if brightness != 1.0 {
            for value in &mut rgb {
                *value *= brightness;
            }
        }

        pixel.copy_from_slice(&rgb);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel_adjust(adjust: &InputAdjustParams, color_space: &str, rgb: [f64; 3]) -> [f64; 3] {
        let mut image = RgbImage::new(1, 1, rgb.to_vec()).unwrap();
        apply_input_adjust(&mut image, adjust, color_space, false).unwrap();
        [image.data[0], image.data[1], image.data[2]]
    }

    #[test]
    fn identity_is_a_no_op() {
        let adjust = InputAdjustParams::default();
        let input = [0.12, 0.34, 0.56];
        assert_eq!(pixel_adjust(&adjust, "sRGB", input), input);
    }

    #[test]
    fn brightness_is_an_exposure_multiplier() {
        let adjust = InputAdjustParams {
            brightness_ev: 1.0,
            ..InputAdjustParams::default()
        };
        let out = pixel_adjust(&adjust, "sRGB", [0.1, 0.2, 0.3]);
        for (actual, expected) in out.iter().zip([0.2, 0.4, 0.6]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn contrast_leaves_midgrey_untouched() {
        let adjust = InputAdjustParams {
            contrast: 1.7,
            ..InputAdjustParams::default()
        };
        let out = pixel_adjust(&adjust, "sRGB", [MIDGREY_LINEAR; 3]);
        for value in out {
            assert!((value - MIDGREY_LINEAR).abs() < 1e-12);
        }
    }

    #[test]
    fn saturation_preserves_neutral_grey() {
        let adjust = InputAdjustParams {
            saturation: 0.3,
            ..InputAdjustParams::default()
        };
        let out = pixel_adjust(&adjust, "sRGB", [0.25, 0.25, 0.25]);
        for value in out {
            assert!((value - 0.25).abs() < 1e-12);
        }
    }

    #[test]
    fn zero_saturation_uses_input_space_luminance() {
        let adjust = InputAdjustParams {
            saturation: 0.0,
            ..InputAdjustParams::default()
        };
        let out = pixel_adjust(&adjust, "sRGB", [1.0, 0.0, 0.0]);
        // Rec.709 red luminance coefficient.
        assert!((out[0] - 0.2126).abs() < 1e-9);
        assert!((out[1] - 0.2126).abs() < 1e-9);
        assert!((out[2] - 0.2126).abs() < 1e-9);
    }
}
