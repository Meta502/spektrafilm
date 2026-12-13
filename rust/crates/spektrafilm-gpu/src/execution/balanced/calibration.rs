//! Host-side scanner black/white calibration for MobileBalanced.
//!
//! This mirrors the scalar reference service and the unified reference's
//! device-pack kernels: measured (not fitted or morphed) curves define the
//! reference levels, and only the resulting affine Y correction plus the
//! matching exposure correction reach the frame.  The computations are tiny
//! 1x1 references, so they run once per recipe on the host and never allocate
//! a frame-sized buffer or read one back.

use spektrafilm::color::find_rgb_space;
use spektrafilm::color::transfer::decode_scalar;
use spektrafilm::error::{Error, Result};
use spektrafilm::generated_data::CMFS;
use spektrafilm::image::RgbImage;
use spektrafilm::model::color_filters::DichroicFilters;
use spektrafilm::model::conversions::{density_to_light, light_to_xyz};
use spektrafilm::model::density_curves::interp_value;
use spektrafilm::model::develop::{compute_density_spectral, develop_simple};
use spektrafilm::model::illuminants::standard_illuminant;
use spektrafilm::profile::Profile;
use spektrafilm::runtime::services::{EnlargerService, SpectralLUTService};
use spektrafilm::runtime::stages::FilmingStage;
use spektrafilm::RuntimePhotoParams;

#[derive(Clone, Copy, Debug)]
pub(super) struct ScannerCalibration {
    /// Affine Y correction `y' = clamp(m * y + q, 0, 1)`.
    pub m: f32,
    pub q: f32,
    /// Linear exposure correction applied in the film-exposure domain.
    pub film_exposure: f32,
    /// Linear exposure correction applied after the enlarger exposure.
    pub print_exposure: f32,
}

impl ScannerCalibration {
    pub(super) fn xyz_active(&self) -> bool {
        self.m != 1.0 || self.q != 0.0
    }
}

fn decode_level(level: f64) -> f64 {
    let space = find_rgb_space("sRGB").expect("sRGB space");
    decode_scalar(level, space.cctf_decoding)
}

fn correction_function(
    black_correction: bool,
    white_correction: bool,
    black_level: f64,
    white_level: f64,
    y_black: f64,
    y_white: f64,
) -> (f64, f64, f64) {
    let mut white = white_level;
    let mut black = black_level;
    if black_correction && !white_correction {
        white = y_white;
    }
    if white_correction && !black_correction {
        black = y_black;
    }
    let m = (white - black) / (y_white - y_black + 1e-10);
    let q = black - m * y_black;
    (m, q, (0.184 - q) / m)
}

fn curve_average(profile: &Profile) -> Vec<f64> {
    profile
        .data
        .density_curves
        .iter()
        .map(|row| (row[0] + row[1] + row[2]) / 3.0)
        .collect()
}

fn density_min_average(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// `ScanCalc::cmy_to_log_xyz` for one pixel.
fn log_xyz(profile: &Profile, cmy: [f64; 3]) -> Result<[f64; 3]> {
    let mut image = RgbImage::zeros(1, 1);
    image.set_pixel(0, 0, cmy);
    let density = compute_density_spectral(
        &profile.data.channel_density,
        &image,
        Some(&profile.data.base_density),
    );
    let illuminant = standard_illuminant(&profile.info.viewing_illuminant)?;
    let normalization: f64 = illuminant
        .iter()
        .enumerate()
        .map(|(index, value)| value * CMFS[index][1])
        .sum();
    let light = density_to_light(&density, &illuminant);
    let xyz = light_to_xyz(&light);
    Ok([
        (xyz.data[0] / normalization).max(0.0).max(1e-10).log10(),
        (xyz.data[1] / normalization).max(0.0).max(1e-10).log10(),
        (xyz.data[2] / normalization).max(0.0).max(1e-10).log10(),
    ])
}

fn reference_exposure_correction(profile: &Profile, midgray_corrected: f64, positive: bool) -> f64 {
    let density_midgray = -0.184_f64.log10();
    let density_midgray_corrected = -midgray_corrected.log10();
    let averages = curve_average(profile);
    let density_min_av = density_min_average(&profile.data.base_density);
    let exposure = &profile.data.log_exposure;
    if positive {
        let neg_curve: Vec<f64> = averages.iter().map(|value| -value).collect();
        let le_mid_corrected = -interp_value(
            -(density_midgray_corrected - density_min_av),
            &neg_curve,
            exposure,
        );
        let le_mid = -interp_value(-(density_midgray - density_min_av), &neg_curve, exposure);
        1.0 / 10.0f64.powf(le_mid_corrected - le_mid)
    } else {
        let le_mid_corrected = interp_value(
            density_midgray_corrected - density_min_av,
            &averages,
            exposure,
        );
        let le_mid = interp_value(density_midgray - density_min_av, &averages, exposure);
        10.0f64.powf(le_mid_corrected - le_mid)
    }
}

fn positive_calibration(parameters: &RuntimePhotoParams) -> Result<ScannerCalibration> {
    let film = &parameters.film;
    let max = spektrafilm::runtime::stages::nanmax_columns(&film.data.density_curves);
    let y_black = 10.0f64.powf(log_xyz(film, max)?[1]);
    let y_white = 10.0f64.powf(log_xyz(film, [0.0; 3])?[1]);
    let black_level = decode_level(parameters.scanner.black_level);
    let white_level = decode_level(parameters.scanner.white_level);
    let (m, q, midgray_corrected) = correction_function(
        parameters.scanner.black_correction,
        parameters.scanner.white_correction,
        black_level,
        white_level,
        y_black,
        y_white,
    );
    let exposure = reference_exposure_correction(film, midgray_corrected, true);
    Ok(ScannerCalibration {
        m: m as f32,
        q: q as f32,
        film_exposure: exposure as f32,
        print_exposure: 1.0,
    })
}

fn filtered_illuminant(value: f64, cc: [f64; 3], dichroic: &[[f64; 3]; 81], band: usize) -> f64 {
    let mut result = value;
    for channel in 0..3 {
        let filter_transmittance = 10.0f64.powf(-cc[channel] / 100.0);
        let base = dichroic[band][channel];
        result *= 1.0 - (1.0 - base) * (1.0 - filter_transmittance);
    }
    result
}

fn negative_reference_raw(
    parameters: &RuntimePhotoParams,
    enlarger: &EnlargerService,
    cmy: [f64; 3],
) -> Result<[f64; 3]> {
    let film = &parameters.film;
    let print = &parameters.print;
    let sensitivity: Vec<Vec<f64>> = print
        .data
        .log_sensitivity
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| {
                    if value.is_nan() {
                        0.0
                    } else {
                        10.0f64.powf(*value)
                    }
                })
                .collect()
        })
        .collect();
    let light_source = standard_illuminant(&parameters.enlarger.illuminant)?;
    let midgray = enlarger
        .density_spectral_midgray
        .as_ref()
        .ok_or_else(|| Error::Internal("missing print midgray density".to_string()))?
        .data
        .clone();
    let compensated = enlarger
        .density_spectral_midgray_comp
        .as_ref()
        .map(|spectrum| spectrum.data.clone())
        .unwrap_or_else(|| midgray.clone());
    let filters = DichroicFilters::new("custom")?;
    let mut dichroic = [[0.0f64; 3]; 81];
    for band in 0..81 {
        dichroic[band] = filters.filters[band];
    }
    let filter_cc = [
        parameters.enlarger.c_filter_neutral,
        parameters.enlarger.m_filter_neutral + parameters.enlarger.m_filter_shift,
        parameters.enlarger.y_filter_neutral + parameters.enlarger.y_filter_shift,
    ];
    let preflash_cc = [
        parameters.enlarger.c_filter_neutral,
        parameters.enlarger.m_filter_neutral + parameters.enlarger.preflash_m_filter_shift,
        parameters.enlarger.y_filter_neutral + parameters.enlarger.preflash_y_filter_shift,
    ];
    let preflash_exposure = parameters.enlarger.preflash_exposure;
    let mut image = RgbImage::zeros(1, 1);
    image.set_pixel(0, 0, cmy);
    let film_density = compute_density_spectral(
        &film.data.channel_density,
        &image,
        Some(&film.data.base_density),
    );
    let mut raw = [0.0f64; 3];
    let mut midgray_raw = [0.0f64; 3];
    let mut compensated_raw = [0.0f64; 3];
    let mut preflash_raw = [0.0f64; 3];
    for band in 0..81 {
        let illuminant = filtered_illuminant(light_source[band], filter_cc, &dichroic, band);
        let density = film_density.data[band];
        let transmitted = |density: f64, illuminant: f64| {
            let value = (-density * std::f64::consts::LN_10).exp() * illuminant;
            if value.is_nan() {
                0.0
            } else {
                value
            }
        };
        let film_light = transmitted(density, illuminant);
        let midgray_light = transmitted(midgray[band], illuminant);
        let compensated_light = transmitted(compensated[band], illuminant);
        let mut preflash_light = 0.0;
        if preflash_exposure > 0.0 {
            let preflash_illuminant =
                filtered_illuminant(light_source[band], preflash_cc, &dichroic, band);
            preflash_light = transmitted(film.data.base_density[band], preflash_illuminant);
        }
        for channel in 0..3 {
            let s = sensitivity[band][channel];
            raw[channel] += film_light * s;
            midgray_raw[channel] += midgray_light * s;
            compensated_raw[channel] += compensated_light * s;
            preflash_raw[channel] += preflash_light * s;
        }
    }
    let exposure_factor = |values: [f64; 3]| {
        let safe = values.map(|value| value.max(1e-10));
        1.0 / ((safe[0].ln() + safe[1].ln() + safe[2].ln()) / 3.0).exp()
    };
    let factor = exposure_factor(midgray_raw);
    let compensated_factor = exposure_factor(compensated_raw);
    let normalize = parameters.enlarger.normalize_print_exposure;
    let compensate = parameters.enlarger.print_exposure_compensation;
    let correction = if compensate && !normalize {
        compensated_factor / factor
    } else if compensate && normalize {
        compensated_factor
    } else if normalize {
        factor
    } else {
        1.0
    };
    Ok([
        (raw[0] * correction + preflash_raw[0] * preflash_exposure)
            .max(0.0)
            .max(1e-10)
            .log10(),
        (raw[1] * correction + preflash_raw[1] * preflash_exposure)
            .max(0.0)
            .max(1e-10)
            .log10(),
        (raw[2] * correction + preflash_raw[2] * preflash_exposure)
            .max(0.0)
            .max(1e-10)
            .log10(),
    ])
}

fn negative_calibration(parameters: &RuntimePhotoParams) -> Result<ScannerCalibration> {
    let film = &parameters.film;
    let print = &parameters.print;
    let filming = FilmingStage {
        film: parameters.film.clone(),
        film_render: parameters.film_render.clone(),
        camera: parameters.camera.clone(),
        io: parameters.io.clone(),
        settings: parameters.settings.clone(),
        input_adjust: parameters.input_adjust.clone(),
        rng_seed: 0,
        micro_seed: 0,
        highlight_max: None,
    };
    let mut lut = SpectralLUTService::new(parameters.settings.lut_resolution);
    let mut enlarger = EnlargerService::new(parameters.enlarger.clone());
    filming.compute_density_spectral_midgray_to_balance_print(&mut lut, &mut enlarger)?;

    let bounds_min: [f64; 3] = parameters.film_render.grain.density_min.map(|value| -value);
    let bounds_max = spektrafilm::runtime::stages::nanmax_columns(&film.data.density_curves);
    let mut y = [0.0f64; 2];
    for (index, reference) in [bounds_min, bounds_max].into_iter().enumerate() {
        let log_raw = negative_reference_raw(parameters, &enlarger, reference)?;
        let mut raw_image = RgbImage::zeros(1, 1);
        raw_image.set_pixel(0, 0, log_raw);
        let cmy = develop_simple(
            &raw_image,
            &print.data.log_exposure,
            &print.data.density_curves,
            1.0,
        );
        let log = log_xyz(print, [cmy.data[0], cmy.data[1], cmy.data[2]])?;
        y[index] = 10.0f64.powf(log[1]);
    }
    let black_level = decode_level(parameters.scanner.black_level);
    let white_level = decode_level(parameters.scanner.white_level);
    let (m, q, midgray_corrected) = correction_function(
        parameters.scanner.black_correction,
        parameters.scanner.white_correction,
        black_level,
        white_level,
        y[0],
        y[1],
    );
    let exposure = reference_exposure_correction(print, midgray_corrected, false);
    Ok(ScannerCalibration {
        m: m as f32,
        q: q as f32,
        film_exposure: 1.0,
        print_exposure: exposure as f32,
    })
}

/// Compute the calibration pack for the reference lifetimes Balanced models.
///
/// `None` means the controls are inert: either both flags are off, a negative
/// film scan (the reference service returns early), or calibrated positive
/// paper printing (the unified reference explicitly does not model it). The
/// last case stays uncalibrated rather than inventing a different look.
pub(super) fn compute(parameters: &RuntimePhotoParams) -> Result<Option<ScannerCalibration>> {
    if !parameters.scanner.black_correction && !parameters.scanner.white_correction {
        return Ok(None);
    }
    if parameters.io.scan_film {
        if parameters.film.is_positive() {
            return Ok(Some(positive_calibration(parameters)?));
        }
        return Ok(None);
    }
    if parameters.print.is_negative() {
        return Ok(Some(negative_calibration(parameters)?));
    }
    // Calibrated positive-paper printing. The unified reference rejects this
    // combination, but the scalar service still applies the affine with its
    // default references (y_black = 0, y_white = 1) and neither exposure
    // correction, so mirror that here instead of silently dropping the flags.
    let black_level = decode_level(parameters.scanner.black_level);
    let white_level = decode_level(parameters.scanner.white_level);
    let (m, q, _) = correction_function(
        parameters.scanner.black_correction,
        parameters.scanner.white_correction,
        black_level,
        white_level,
        0.0,
        1.0,
    );
    Ok(Some(ScannerCalibration {
        m: m as f32,
        q: q as f32,
        film_exposure: 1.0,
        print_exposure: 1.0,
    }))
}
