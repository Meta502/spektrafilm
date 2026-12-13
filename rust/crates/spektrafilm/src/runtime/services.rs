use crate::color::find_rgb_space;
use crate::color::transfer::decode_scalar;
use crate::error::{Error, Result};
use crate::image::{RgbImage, SpectralImage};
use crate::model::color_filters::color_enlarger;
use crate::model::density_curves::interp_value;
use crate::model::develop::develop_simple;
use crate::model::illuminants::standard_illuminant;
use crate::params::{EnlargerParams, IOParams, InputGamutCompressSpec};
use crate::profile::Profile;
use crate::util::crop_resize::{crop_image, crop_origin, rescale, small_preview};
use crate::util::gamut_compression::compress_rgb;
use crate::util::lut::compute_with_lut;
use crate::util::spectral_upsampling::{compute_hanatos2025_tc_lut, HanatosAdaptation};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiffusionRadiusOverride {
    pub camera: Option<usize>,
    pub enlarger: Option<usize>,
}

pub struct ResizingService {
    pub io: IOParams,
    pub film_format_mm: f64,
    pub pixel_size_um: Option<f64>,
    /// Absolute position of this frame's first pixel centre in the output
    /// pixel grid, used by absolute-coordinate stochastic fields.
    pub origin_px: [f64; 2],
    /// Full-frame camera/enlarger diffusion radii, threaded into tiled workers
    /// so an expanded edge tile cannot shrink the physical PSF.
    pub diffusion_radius_override: DiffusionRadiusOverride,
}

impl ResizingService {
    pub fn new(io: IOParams, film_format_mm: f64) -> Self {
        Self {
            io,
            film_format_mm,
            pixel_size_um: None,
            origin_px: [0.0, 0.0],
            diffusion_radius_override: DiffusionRadiusOverride::default(),
        }
    }

    pub fn crop_and_rescale(&mut self, image: &RgbImage) -> RgbImage {
        let max_dim = image.width.max(image.height) as f64;
        self.pixel_size_um = Some(self.film_format_mm * 1000.0 / max_dim);
        let mut origin = [0.0f64; 2];
        let mut out = image.clone();
        if self.io.crop {
            let offset = crop_origin(&out, self.io.crop_center, self.io.crop_size);
            origin = [offset[0] as f64, offset[1] as f64];
            out = crop_image(&out, self.io.crop_center, self.io.crop_size);
        }
        if self.io.upscale_factor != 1.0 {
            self.pixel_size_um = Some(self.pixel_size_um.unwrap() / self.io.upscale_factor);
            origin[0] *= self.io.upscale_factor;
            origin[1] *= self.io.upscale_factor;
            out = rescale(&out, self.io.upscale_factor);
        }
        self.origin_px = origin;
        out
    }

    /// Crop/rescale an owned image so the input buffer can be released as
    /// soon as the resized output exists.
    pub fn crop_and_rescale_owned(&mut self, image: RgbImage) -> RgbImage {
        let max_dim = image.width.max(image.height) as f64;
        self.pixel_size_um = Some(self.film_format_mm * 1000.0 / max_dim);
        let mut origin = [0.0f64; 2];
        let mut out = if self.io.crop {
            let offset = crop_origin(&image, self.io.crop_center, self.io.crop_size);
            origin = [offset[0] as f64, offset[1] as f64];
            crop_image(&image, self.io.crop_center, self.io.crop_size)
        } else {
            image
        };
        if self.io.upscale_factor != 1.0 {
            self.pixel_size_um = Some(self.pixel_size_um.unwrap() / self.io.upscale_factor);
            origin[0] *= self.io.upscale_factor;
            origin[1] *= self.io.upscale_factor;
            out = rescale(&out, self.io.upscale_factor);
        }
        self.origin_px = origin;
        out
    }

    pub fn small_preview(&self, image: &RgbImage) -> RgbImage {
        small_preview(image, 256)
    }
}

pub struct SpectralLUTService {
    pub lut_resolution: usize,
    pub hanatos2025_adaptation: Option<HanatosAdaptation>,
    pub input_gamut_compress: InputGamutCompressSpec,
    filming_tc_lut: Option<Vec<f64>>,
    cached_sensitivity: Option<Vec<Vec<f64>>>,
    enlarger_lut: Option<Vec<f64>>,
    enlarger_test: Option<RgbImage>,
    scanner_lut: Option<Vec<f64>>,
    scanner_test: Option<RgbImage>,
}

impl SpectralLUTService {
    pub fn new(lut_resolution: usize) -> Self {
        Self {
            lut_resolution,
            hanatos2025_adaptation: None,
            input_gamut_compress: InputGamutCompressSpec::default(),
            filming_tc_lut: None,
            cached_sensitivity: None,
            enlarger_lut: None,
            enlarger_test: None,
            scanner_lut: None,
            scanner_test: None,
        }
    }

    pub fn set_hanatos2025_adaptation(&mut self, adaptation: HanatosAdaptation) {
        self.hanatos2025_adaptation = Some(adaptation);
        self.filming_tc_lut = None;
        self.cached_sensitivity = None;
    }

    pub fn set_input_gamut_compress(&mut self, spec: InputGamutCompressSpec) {
        if spec != self.input_gamut_compress {
            self.input_gamut_compress = spec;
            self.filming_tc_lut = None;
            self.cached_sensitivity = None;
        }
    }

    pub fn get_filming_tc_lut(&mut self, sensitivity: &[Vec<f64>]) -> Result<&[f64]> {
        let same = self
            .cached_sensitivity
            .as_ref()
            .is_some_and(|s| s == sensitivity);
        if self.filming_tc_lut.is_none() || !same {
            let adaptation = self
                .hanatos2025_adaptation
                .clone()
                .ok_or_else(|| Error::Internal("Hanatos adaptation not configured".to_string()))?;
            self.filming_tc_lut = Some(compute_hanatos2025_tc_lut(
                sensitivity,
                &adaptation,
                Some(&self.input_gamut_compress),
            )?);
            self.cached_sensitivity = Some(sensitivity.to_vec());
        }
        Ok(self.filming_tc_lut.as_ref().unwrap())
    }

    fn test_values() -> RgbImage {
        let mut img = RgbImage::zeros(2, 2);
        let vals = [
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]],
        ];
        for y in 0..2 {
            for x in 0..2 {
                img.set_pixel(x, y, vals[y][x]);
            }
        }
        img
    }

    pub fn spectral_compute_enlarger<F>(
        &mut self,
        cmy_data: &RgbImage,
        spectral_calculation: &F,
        data_min: [f64; 3],
        data_max: [f64; 3],
        use_lut: bool,
    ) -> RgbImage
    where
        F: Fn(&RgbImage) -> RgbImage,
    {
        if !use_lut {
            return spectral_calculation(cmy_data);
        }
        let test = spectral_calculation(&Self::test_values());
        if let (Some(lut), Some(prev)) = (&self.enlarger_lut, &self.enlarger_test) {
            if prev == &test {
                return compute_with_lut(
                    cmy_data,
                    spectral_calculation,
                    data_min,
                    data_max,
                    self.lut_resolution,
                    Some(lut),
                )
                .output;
            }
        }
        let result = compute_with_lut(
            cmy_data,
            spectral_calculation,
            data_min,
            data_max,
            self.lut_resolution,
            None,
        );
        self.enlarger_lut = Some(result.lut);
        self.enlarger_test = Some(test);
        result.output
    }

    pub fn spectral_compute_scanner<F>(
        &mut self,
        cmy_data: &RgbImage,
        spectral_calculation: &F,
        data_min: [f64; 3],
        data_max: [f64; 3],
        use_lut: bool,
    ) -> RgbImage
    where
        F: Fn(&RgbImage) -> RgbImage,
    {
        if !use_lut {
            return spectral_calculation(cmy_data);
        }
        let test = spectral_calculation(&Self::test_values());
        if let (Some(lut), Some(prev)) = (&self.scanner_lut, &self.scanner_test) {
            if prev == &test {
                return compute_with_lut(
                    cmy_data,
                    spectral_calculation,
                    data_min,
                    data_max,
                    self.lut_resolution,
                    Some(lut),
                )
                .output;
            }
        }
        let result = compute_with_lut(
            cmy_data,
            spectral_calculation,
            data_min,
            data_max,
            self.lut_resolution,
            None,
        );
        self.scanner_lut = Some(result.lut);
        self.scanner_test = Some(test);
        result.output
    }
}

pub struct EnlargerService {
    pub density_spectral_midgray: Option<SpectralImage>,
    pub density_spectral_midgray_comp: Option<SpectralImage>,
    pub print_exposure_compensation: bool,
    pub params: EnlargerParams,
}

impl EnlargerService {
    pub fn new(params: EnlargerParams) -> Self {
        Self {
            density_spectral_midgray: None,
            density_spectral_midgray_comp: None,
            print_exposure_compensation: params.print_exposure_compensation,
            params,
        }
    }

    fn filter_cc(&self, m_shift: f64, y_shift: f64) -> [f64; 3] {
        [
            self.params.c_filter_neutral,
            self.params.m_filter_neutral + m_shift,
            self.params.y_filter_neutral + y_shift,
        ]
    }

    pub fn enlarger_filtered_illuminant(&self, light: &[f64; 81]) -> [f64; 81] {
        color_enlarger(
            light,
            self.filter_cc(self.params.m_filter_shift, self.params.y_filter_shift),
        )
    }

    pub fn enlarger_neutral_illuminant(&self, light: &[f64; 81]) -> [f64; 81] {
        color_enlarger(light, self.filter_cc(0.0, 0.0))
    }

    pub fn preflash_filtered_illuminant(&self, light: &[f64; 81]) -> [f64; 81] {
        color_enlarger(
            light,
            self.filter_cc(
                self.params.preflash_m_filter_shift,
                self.params.preflash_y_filter_shift,
            ),
        )
    }
}

fn remove_srgb_cctf(y: f64) -> f64 {
    let space = find_rgb_space("sRGB").expect("sRGB space");
    decode_scalar(y, space.cctf_decoding)
}

pub struct ColorReferenceService {
    pub film: Profile,
    pub print: Profile,
    scan_film: bool,
    output_color_space: String,
    output_cctf_encoding: bool,
    black_correction: bool,
    white_correction: bool,
    black_level: f64,
    white_level: f64,
    pub y_black: Option<f64>,
    pub y_white: Option<f64>,
    pub log_raw_print_black: Option<RgbImage>,
    pub log_raw_print_white: Option<RgbImage>,
}

impl ColorReferenceService {
    pub fn new(
        film: Profile,
        print: Profile,
        black_correction: bool,
        white_correction: bool,
        black_level: f64,
        white_level: f64,
        io: &IOParams,
    ) -> Self {
        Self {
            film,
            print,
            scan_film: io.scan_film,
            output_color_space: io.output_color_space.clone(),
            output_cctf_encoding: io.output_cctf_encoding,
            black_correction,
            white_correction,
            black_level: remove_srgb_cctf(black_level),
            white_level: remove_srgb_cctf(white_level),
            y_black: None,
            y_white: None,
            log_raw_print_black: None,
            log_raw_print_white: None,
        }
    }

    fn update_cmy_black_white_references(&mut self, in_print: bool) -> Result<()> {
        if !self.black_correction && !self.white_correction {
            return Ok(());
        }
        if self.scan_film && self.film.is_negative() {
            return Ok(());
        }
        if self.scan_film && self.film.is_positive() && !in_print {
            let max = nanmax_columns(&self.film.data.density_curves);
            let mut black = RgbImage::zeros(1, 1);
            black.set_pixel(0, 0, max);
            let white = RgbImage::zeros(1, 1);
            let lb = self.cmy_to_log_xyz(&black)?;
            let lw = self.cmy_to_log_xyz(&white)?;
            self.y_black = Some(10.0_f64.powf(lb.data[1]));
            self.y_white = Some(10.0_f64.powf(lw.data[1]));
        } else if !self.scan_film && self.print.is_negative() && in_print {
            let black = self
                .log_raw_print_black
                .clone()
                .unwrap_or_else(|| RgbImage::zeros(1, 1));
            let white = self
                .log_raw_print_white
                .clone()
                .unwrap_or_else(|| RgbImage::zeros(1, 1));
            let cmy_black = develop_simple(
                &black,
                &self.print.data.log_exposure,
                &self.print.data.density_curves,
                1.0,
            );
            let cmy_white = develop_simple(
                &white,
                &self.print.data.log_exposure,
                &self.print.data.density_curves,
                1.0,
            );
            let lb = self.cmy_to_log_xyz(&cmy_black)?;
            let lw = self.cmy_to_log_xyz(&cmy_white)?;
            self.y_black = Some(10.0_f64.powf(lb.data[1]));
            self.y_white = Some(10.0_f64.powf(lw.data[1]));
        }
        Ok(())
    }

    /// Callable used by the scanning stage and by black/white reference
    /// updates.  Mirrors `ScanningStage._return_callable_cmy_to_log_xyz`.
    pub fn cmy_to_log_xyz(&self, density_cmy: &RgbImage) -> Result<RgbImage> {
        use crate::model::conversions::{density_to_light, illuminant_xyz, light_to_xyz};
        let (channel_density, base_density, illum_name) = if self.scan_film {
            (
                &self.film.data.channel_density,
                &self.film.data.base_density,
                &self.film.info.viewing_illuminant,
            )
        } else {
            (
                &self.print.data.channel_density,
                &self.print.data.base_density,
                &self.print.info.viewing_illuminant,
            )
        };
        let illum = standard_illuminant(illum_name)?;
        let norm: f64 = illum
            .iter()
            .enumerate()
            .map(|(i, v)| v * crate::generated_data::CMFS[i][1])
            .sum();
        let density = crate::model::develop::compute_density_spectral(
            channel_density,
            density_cmy,
            Some(base_density),
        );
        let light = density_to_light(&density, &illum);
        let mut xyz = light_to_xyz(&light);
        for px in xyz.data.chunks_exact_mut(3) {
            for c in 0..3 {
                px[c] = (px[c] / norm).max(0.0);
                px[c] = (px[c] + 1e-10).log10();
            }
        }
        let _ = illuminant_xyz(&illum);
        Ok(xyz)
    }

    fn correction_function(&self) -> (f64, f64, f64) {
        let mut white = self.white_level;
        let mut black = self.black_level;
        if self.black_correction && !self.white_correction {
            white = self.y_white.unwrap_or(white);
        }
        if self.white_correction && !self.black_correction {
            black = self.y_black.unwrap_or(black);
        }
        let mut m = 1.0;
        let mut q = 0.0;
        if self.black_correction || self.white_correction {
            let yb = self.y_black.unwrap_or(0.0);
            let yw = self.y_white.unwrap_or(1.0);
            m = (white - black) / (yw - yb + 1e-10);
            q = black - m * yb;
        }
        let midgray = (0.184 - q) / m;
        (m, q, midgray)
    }

    fn clipped_correction(&self, y: f64, m: f64, q: f64) -> f64 {
        (m * y + q).clamp(0.0, 1.0)
    }

    pub fn black_white_filming_exposure_correction(&mut self) -> Result<f64> {
        if !self.black_correction && !self.white_correction {
            return Ok(1.0);
        }
        if self.film.is_negative() {
            return Ok(1.0);
        }
        if self.scan_film && self.film.is_positive() {
            let density_midgray = -0.184_f64.log10();
            self.update_cmy_black_white_references(false)?;
            let (m, q, midgray_corrected) = self.correction_function();
            let _ = self.clipped_correction(0.0, m, q);
            let density_midgray_corrected = -midgray_corrected.log10();
            let mut curve_av = Vec::with_capacity(self.film.data.density_curves.len());
            for row in &self.film.data.density_curves {
                curve_av.push((row[0] + row[1] + row[2]) / 3.0);
            }
            let density_min_av = self.film.data.base_density.iter().sum::<f64>()
                / self.film.data.base_density.len() as f64;
            let le = &self.film.data.log_exposure;
            let neg_curve: Vec<f64> = curve_av.iter().map(|v| -v).collect();
            let x1: Vec<f64> = curve_av.iter().map(|v| -(v)).collect();
            let _ = x1;
            let le_mid_corr = -interp_value(
                -(density_midgray_corrected - density_min_av),
                &neg_curve,
                le,
            );
            let le_mid = -interp_value(-(density_midgray - density_min_av), &neg_curve, le);
            let exposure_correction = 10.0_f64.powf(le_mid_corr - le_mid);
            return Ok(1.0 / exposure_correction);
        }
        Ok(1.0)
    }

    pub fn black_white_printing_exposure_correction(&mut self) -> Result<f64> {
        if !self.black_correction && !self.white_correction {
            return Ok(1.0);
        }
        if self.print.is_negative() {
            let density_midgray = -0.184_f64.log10();
            self.update_cmy_black_white_references(true)?;
            let (m, q, midgray_corrected) = self.correction_function();
            let _ = self.clipped_correction(0.0, m, q);
            let density_midgray_corrected = -midgray_corrected.log10();
            let mut curve_av = Vec::with_capacity(self.print.data.density_curves.len());
            for row in &self.print.data.density_curves {
                curve_av.push((row[0] + row[1] + row[2]) / 3.0);
            }
            let density_min_av = self.print.data.base_density.iter().sum::<f64>()
                / self.print.data.base_density.len() as f64;
            let le = &self.print.data.log_exposure;
            let le_mid_corr =
                interp_value(density_midgray_corrected - density_min_av, &curve_av, le);
            let le_mid = interp_value(density_midgray - density_min_av, &curve_av, le);
            let exposure_correction = 10.0_f64.powf(le_mid_corr - le_mid);
            return Ok(exposure_correction);
        }
        Ok(1.0)
    }

    pub fn black_white_xyz_correction(&mut self, xyz: &mut RgbImage) -> Result<()> {
        if !self.black_correction && !self.white_correction {
            return Ok(());
        }
        if self.scan_film && self.film.is_negative() {
            return Ok(());
        }
        let (m, q, _) = self.correction_function();
        xyz.data.par_chunks_exact_mut(3).for_each(|px| {
            let y = px[1];
            let corrected = self.clipped_correction(y, m, q);
            let scale = corrected / (y + 1e-10);
            px[0] *= scale;
            px[1] = corrected;
            px[2] *= scale;
        });
        Ok(())
    }

    pub fn compress_output(
        &self,
        rgb: &RgbImage,
        spec: &crate::params::OutputGamutCompressSpec,
    ) -> Result<RgbImage> {
        compress_rgb(rgb, spec, &self.output_color_space)
    }

    pub fn output_cctf_encoding(&self) -> bool {
        self.output_cctf_encoding
    }
}

fn nanmax_columns(curves: &[Vec<f64>]) -> [f64; 3] {
    let mut out = [f64::NEG_INFINITY; 3];
    for row in curves {
        for c in 0..3 {
            if !row[c].is_nan() && row[c] > out[c] {
                out[c] = row[c];
            }
        }
    }
    out
}
