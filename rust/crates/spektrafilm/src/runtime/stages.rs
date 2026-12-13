use crate::color::transfer::encode_rgb;
use crate::color::{
    find_rgb_space, illuminant_xy_from_spectrum, rgb_to_xyz, xyz_to_xy, XyzToRgbTransform,
};
use crate::error::{Error, Result};
use crate::generated_data::CMFS;
use crate::image::{RgbImage, SpectralImage};
use crate::model::color_filters::compute_band_pass_filter;
use crate::model::conversions::{density_to_light, illuminant_xyz, light_to_xyz};
use crate::model::develop::{
    compute_density_spectral, develop, develop_print_morph, develop_simple,
};
use crate::model::diffusion::{
    apply_diffusion_filter_um, apply_diffusion_filter_um_with_radius, apply_gaussian_blur,
    apply_gaussian_blur_um, apply_halation_um, apply_unsharp_mask, boost_highlights_with_max,
};
use crate::model::glare::add_glare;
use crate::model::illuminants::standard_illuminant;
use crate::model::input_adjust::apply_input_adjust;
use crate::params::*;
use crate::profile::Profile;
use crate::runtime::services::{
    ColorReferenceService, EnlargerService, ResizingService, SpectralLUTService,
};
use crate::util::autoexposure::measure_autoexposure_ev;
use crate::util::gamut_compression::compress_rgb;
use crate::util::optical_scale::canonical_pixel_scale;
use crate::util::spectral_upsampling::{rgb_to_raw_hanatos2025, rgb_to_raw_mallett2019};
use rayon::prelude::*;

fn apply_diffusion_at_full_frame_radius(
    image: &RgbImage,
    params: &DiffusionFilterParams,
    pixel_size_um: f64,
    radius: Option<usize>,
) -> RgbImage {
    match radius {
        Some(radius) => apply_diffusion_filter_um_with_radius(image, params, pixel_size_um, radius),
        None => apply_diffusion_filter_um(image, params, pixel_size_um),
    }
}

pub fn nanmax_columns(curves: &[Vec<f64>]) -> [f64; 3] {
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

pub fn nanmin_columns(curves: &[Vec<f64>]) -> [f64; 3] {
    let mut out = [f64::INFINITY; 3];
    for row in curves {
        for c in 0..3 {
            if !row[c].is_nan() && row[c] < out[c] {
                out[c] = row[c];
            }
        }
    }
    out
}

pub struct FilmingStage {
    pub film: Profile,
    pub film_render: FilmRenderingParams,
    pub camera: CameraParams,
    pub io: IOParams,
    pub settings: SettingsParams,
    pub input_adjust: InputAdjustParams,
    pub rng_seed: u64,
    /// Frame-stable seed for absolute-coordinate smooth fields. Tiles keep the
    /// same value so the field does not change at tile boundaries.
    pub micro_seed: u64,
    pub highlight_max: Option<f64>,
}

impl FilmingStage {
    pub fn auto_exposure(&self, image: &RgbImage, resize: &ResizingService) -> Result<RgbImage> {
        if !self.camera.auto_exposure {
            return Ok(image.clone());
        }
        let small = resize.small_preview(image);
        let ev = measure_autoexposure_ev(
            &small,
            &self.io.input_color_space,
            self.io.input_cctf_decoding,
            &self.camera.auto_exposure_method,
        )?;
        let factor = 2.0_f64.powf(ev);
        let mut out = image.clone();
        for v in &mut out.data {
            *v *= factor;
        }
        Ok(out)
    }

    /// Apply the auto-exposure factor in place, avoiding a full-image copy.
    pub fn auto_exposure_in_place(
        &self,
        image: &mut RgbImage,
        resize: &ResizingService,
    ) -> Result<()> {
        if !self.camera.auto_exposure {
            return Ok(());
        }
        let small = resize.small_preview(image);
        let ev = measure_autoexposure_ev(
            &small,
            &self.io.input_color_space,
            self.io.input_cctf_decoding,
            &self.camera.auto_exposure_method,
        )?;
        let factor = 2.0_f64.powf(ev);
        image.data.par_iter_mut().for_each(|v| *v *= factor);
        Ok(())
    }

    fn rgb_to_film_raw(
        &self,
        rgb: &RgbImage,
        lut: &mut SpectralLUTService,
        color_space: &str,
        apply_cctf_decoding: bool,
    ) -> Result<RgbImage> {
        let mut sensitivity: Vec<Vec<f64>> = self
            .film
            .data
            .log_sensitivity
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| if v.is_nan() { 0.0 } else { 10.0_f64.powf(*v) })
                    .collect()
            })
            .collect();
        if self.camera.filter_uv[0] > 0.0 || self.camera.filter_ir[0] > 0.0 {
            let illum = standard_illuminant(&self.film.info.reference_illuminant)?;
            let band = compute_band_pass_filter(self.camera.filter_uv, self.camera.filter_ir);
            let mut norm = [0.0; 3];
            let mut denom = [0.0; 3];
            for l in 0..81 {
                for c in 0..3 {
                    norm[c] += sensitivity[l][c] * band[l] * illum[l];
                    denom[c] += sensitivity[l][c] * illum[l];
                }
            }
            for l in 0..81 {
                for c in 0..3 {
                    let n = if denom[c] != 0.0 {
                        norm[c] / denom[c]
                    } else {
                        1.0
                    };
                    sensitivity[l][c] *= band[l] / n;
                }
            }
        }
        match self.settings.rgb_to_raw_method.as_str() {
            "hanatos2025" => {
                let tc_lut = lut.get_filming_tc_lut(&sensitivity)?;
                rgb_to_raw_hanatos2025(
                    rgb,
                    &sensitivity,
                    color_space,
                    apply_cctf_decoding,
                    &self.film.info.reference_illuminant,
                    Some(tc_lut),
                )
            }
            "mallett2019" => rgb_to_raw_mallett2019(
                rgb,
                &sensitivity,
                color_space,
                apply_cctf_decoding,
                &self.film.info.reference_illuminant,
            ),
            other => Err(Error::InvalidParameter(format!(
                "Unsupported rgb_to_raw method: {other}"
            ))),
        }
    }

    pub fn expose(
        &self,
        image: &RgbImage,
        resize: &ResizingService,
        lut: &mut SpectralLUTService,
        color_ref: &mut ColorReferenceService,
    ) -> Result<RgbImage> {
        // Grade the scene in linear light first. When every control is at its
        // identity value this branch is skipped and the original input goes
        // straight to the spectral upsampler, keeping old recipes bit-exact.
        let identity = self.input_adjust.is_identity();
        let mut graded = if identity { None } else { Some(image.clone()) };
        if let Some(input) = graded.as_mut() {
            apply_input_adjust(
                input,
                &self.input_adjust,
                &self.io.input_color_space,
                self.io.input_cctf_decoding,
            )?;
        }
        let input = graded.as_ref().unwrap_or(image);
        let mut raw = self.rgb_to_film_raw(
            input,
            lut,
            &self.io.input_color_space,
            if identity {
                self.io.input_cctf_decoding
            } else {
                false
            },
        )?;
        let exp = 2.0_f64.powf(self.camera.exposure_compensation_ev);
        raw.data.par_iter_mut().for_each(|v| *v *= exp);
        raw = boost_highlights_with_max(
            &raw,
            self.film_render.halation.boost_ev,
            self.film_render.halation.boost_range,
            self.film_render.halation.protect_ev,
            0.184,
            self.highlight_max,
        );
        let pixel_size = resize.pixel_size_um.unwrap_or(1.0);
        raw = apply_diffusion_at_full_frame_radius(
            &raw,
            &self.camera.diffusion_filter,
            pixel_size,
            resize.diffusion_radius_override.camera,
        );
        raw = apply_gaussian_blur_um(&raw, self.camera.lens_blur_um, pixel_size);
        raw = apply_halation_um(&raw, &self.film_render.halation, pixel_size);
        let corr = color_ref.black_white_filming_exposure_correction()?;
        let mut out = raw;
        out.data.par_iter_mut().for_each(|v| {
            *v *= corr;
            *v = (v.max(0.0) + 1e-10).log10();
        });
        Ok(out)
    }

    pub fn develop(&self, log_raw: &RgbImage, resize: &ResizingService) -> RgbImage {
        develop(
            log_raw,
            resize.pixel_size_um.unwrap_or(1.0),
            &self.film.data.log_exposure,
            &self.film.data.density_curves,
            &self.film.data.density_curves_layers,
            &self.film_render.dir_couplers,
            &self.film_render.grain,
            &self.film.info.kind,
            self.film_render.density_curve_gamma,
            false,
            self.settings.use_fast_stats,
            self.rng_seed,
            self.micro_seed,
            self.camera.film_format_mm,
            resize.origin_px,
        )
    }

    pub fn compute_density_spectral_midgray_to_balance_print(
        &self,
        lut: &mut SpectralLUTService,
        enlarger: &mut EnlargerService,
    ) -> Result<()> {
        let mut rgb_midgray = RgbImage::zeros(1, 1);
        rgb_midgray.set_pixel(0, 0, [0.184; 3]);
        let mid = self.simple_rgb_to_density_spectral(&rgb_midgray, lut)?;
        let comp = if enlarger.print_exposure_compensation {
            let factor = 2.0_f64.powf(self.camera.exposure_compensation_ev);
            let mut rgb_comp = RgbImage::zeros(1, 1);
            rgb_comp.set_pixel(0, 0, [0.184 * factor; 3]);
            Some(self.simple_rgb_to_density_spectral(&rgb_comp, lut)?)
        } else {
            None
        };
        enlarger.density_spectral_midgray = Some(mid);
        enlarger.density_spectral_midgray_comp = comp;
        Ok(())
    }

    fn simple_rgb_to_density_spectral(
        &self,
        rgb: &RgbImage,
        lut: &mut SpectralLUTService,
    ) -> Result<SpectralImage> {
        let raw = self.rgb_to_film_raw(rgb, lut, "sRGB", false)?;
        let mut log_raw = raw;
        for v in &mut log_raw.data {
            *v = (*v + 1e-10).log10();
        }
        let density_cmy = develop_simple(
            &log_raw,
            &self.film.data.log_exposure,
            &self.film.data.density_curves,
            self.film_render.density_curve_gamma,
        );
        Ok(compute_density_spectral(
            &self.film.data.channel_density,
            &density_cmy,
            Some(&self.film.data.base_density),
        ))
    }
}

pub struct PrintingStage {
    pub film: Profile,
    pub film_render: FilmRenderingParams,
    pub print: Profile,
    pub print_render: PrintRenderingParams,
    pub enlarger: EnlargerParams,
    pub settings: SettingsParams,
}

impl PrintingStage {
    pub fn expose(
        &self,
        cmy_film_density: &RgbImage,
        lut: &mut SpectralLUTService,
        enlarger: &mut EnlargerService,
        resize: &ResizingService,
        color_ref: &mut ColorReferenceService,
    ) -> Result<RgbImage> {
        let density_min = self.film_render.grain.density_min;
        let mut black = RgbImage::zeros(1, 1);
        black.set_pixel(0, 0, [-density_min[0], -density_min[1], -density_min[2]]);
        let white_vals = nanmax_columns(&self.film.data.density_curves);
        let mut white = RgbImage::zeros(1, 1);
        white.set_pixel(0, 0, white_vals);
        color_ref.log_raw_print_black = Some(self.film_cmy_to_print_log_raw(&black, enlarger)?);
        color_ref.log_raw_print_white = Some(self.film_cmy_to_print_log_raw(&white, enlarger)?);

        let calc = |img: &RgbImage| self.film_cmy_to_print_log_raw(img, enlarger).unwrap();
        let log_raw_print = lut.spectral_compute_enlarger(
            cmy_film_density,
            &calc,
            [-density_min[0], -density_min[1], -density_min[2]],
            white_vals,
            self.settings.use_enlarger_lut,
        );
        let mut raw = log_raw_print;
        let print_exposure = self.enlarger.print_exposure;
        raw.data.par_iter_mut().for_each(|v| {
            *v = 10.0_f64.powf(*v);
            *v *= print_exposure;
        });
        let corr = color_ref.black_white_printing_exposure_correction()?;
        raw.data.par_iter_mut().for_each(|v| *v *= corr);
        raw = apply_diffusion_at_full_frame_radius(
            &raw,
            &self.enlarger.diffusion_filter,
            resize.pixel_size_um.unwrap_or(1.0),
            resize.diffusion_radius_override.enlarger,
        );
        raw.data
            .par_iter_mut()
            .for_each(|v| *v = (v.max(0.0) + 1e-10).log10());
        Ok(raw)
    }

    pub fn develop(&self, log_raw: &RgbImage) -> RgbImage {
        develop_print_morph(
            log_raw,
            &self.print.data.log_exposure,
            &self.print.data.density_curves_model,
            &self.print_render.density_curves_morph,
            &self.print.info.kind,
        )
    }

    fn film_cmy_to_print_log_raw(
        &self,
        cmy_film_density: &RgbImage,
        enlarger: &EnlargerService,
    ) -> Result<RgbImage> {
        let sensitivity: Vec<Vec<f64>> = self
            .print
            .data
            .log_sensitivity
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| if v.is_nan() { 0.0 } else { 10.0_f64.powf(*v) })
                    .collect()
            })
            .collect();
        let light_source = standard_illuminant(&self.enlarger.illuminant)?;
        let density = compute_density_spectral(
            &self.film.data.channel_density,
            cmy_film_density,
            Some(&self.film.data.base_density),
        );
        let print_illuminant = enlarger.enlarger_filtered_illuminant(&light_source);
        let light = density_to_light(&density, &print_illuminant);
        let mut raw = RgbImage::zeros(light.width, light.height);
        for p in 0..light.width * light.height {
            let spec = light.spectrum(p);
            for c in 0..3 {
                let mut s = 0.0;
                for l in 0..81 {
                    s += spec[l] * sensitivity[l][c];
                }
                raw.data[p * 3 + c] = s;
            }
        }
        let factor =
            self.compute_exposure_factor_midgray(&sensitivity, &print_illuminant, enlarger)?;
        for v in &mut raw.data {
            *v *= factor;
        }
        if self.enlarger.preflash_exposure > 0.0 {
            let preflash_illum = enlarger.preflash_filtered_illuminant(&light_source);
            let base = self.film.data.base_density.clone();
            let density_base = crate::image::SpectralImage {
                width: 1,
                height: 1,
                data: base,
            };
            let light_pre = density_to_light(&density_base, &preflash_illum);
            let mut preflash = [0.0; 3];
            for c in 0..3 {
                let mut s = 0.0;
                for l in 0..81 {
                    s += light_pre.spectrum(0)[l] * sensitivity[l][c];
                }
                preflash[c] = s * self.enlarger.preflash_exposure;
            }
            for px in raw.data.chunks_exact_mut(3) {
                for c in 0..3 {
                    px[c] += preflash[c];
                }
            }
        }
        for v in &mut raw.data {
            *v = (v.max(0.0) + 1e-10).log10();
        }
        Ok(raw)
    }

    fn compute_exposure_factor_midgray(
        &self,
        sensitivity: &[Vec<f64>],
        print_illuminant: &[f64; 81],
        enlarger: &EnlargerService,
    ) -> Result<f64> {
        let mid = enlarger
            .density_spectral_midgray
            .as_ref()
            .ok_or_else(|| Error::Internal("missing midgray density".to_string()))?;
        let factor = exposure_factor(sensitivity, print_illuminant, mid);
        let factor_comp = match &enlarger.density_spectral_midgray_comp {
            Some(d) => exposure_factor(sensitivity, print_illuminant, d),
            None => 1.0,
        };
        Ok(
            if self.enlarger.print_exposure_compensation && !self.enlarger.normalize_print_exposure
            {
                factor_comp / factor
            } else if self.enlarger.normalize_print_exposure
                && self.enlarger.print_exposure_compensation
            {
                factor_comp
            } else if self.enlarger.normalize_print_exposure
                && !self.enlarger.print_exposure_compensation
            {
                factor
            } else {
                1.0
            },
        )
    }
}

fn exposure_factor(
    sensitivity: &[Vec<f64>],
    print_illuminant: &[f64; 81],
    density_spectral_midgray: &SpectralImage,
) -> f64 {
    let light = density_to_light(density_spectral_midgray, print_illuminant);
    let spec = light.spectrum(0);
    let mut raw = [0.0; 3];
    for c in 0..3 {
        let mut s = 0.0;
        for l in 0..81 {
            s += spec[l] * sensitivity[l][c];
        }
        raw[c] = s.max(1e-10);
    }
    let geomean = ((raw[0].ln() + raw[1].ln() + raw[2].ln()) / 3.0).exp();
    1.0 / geomean
}

pub struct ScanningStage {
    pub film: Profile,
    pub film_render: FilmRenderingParams,
    pub print: Profile,
    pub print_render: PrintRenderingParams,
    pub scanner: ScannerParams,
    pub io: IOParams,
    pub settings: SettingsParams,
    pub rng_seed: u64,
    pub film_format_mm: f64,
}

impl ScanningStage {
    pub fn scan(
        &self,
        density_channels: &RgbImage,
        lut: &mut SpectralLUTService,
        color_ref: &mut ColorReferenceService,
        pixel_size_um: f64,
    ) -> Result<RgbImage> {
        let mut rgb = self.density_to_rgb(density_channels, lut, color_ref)?;
        rgb = self.apply_blur_and_unsharp(&rgb, pixel_size_um);
        self.apply_cctf_encoding(&rgb)
    }

    fn density_to_rgb(
        &self,
        density_channels: &RgbImage,
        lut: &mut SpectralLUTService,
        color_ref: &mut ColorReferenceService,
    ) -> Result<RgbImage> {
        let (density_min, density_max, scan_illuminant) = if self.io.scan_film {
            (
                [
                    -self.film_render.grain.density_min[0],
                    -self.film_render.grain.density_min[1],
                    -self.film_render.grain.density_min[2],
                ],
                nanmax_columns(&self.film.data.density_curves),
                standard_illuminant(&self.film.info.viewing_illuminant)?,
            )
        } else {
            (
                nanmin_columns(&self.print.data.density_curves),
                nanmax_columns(&self.print.data.density_curves),
                standard_illuminant(&self.print.info.viewing_illuminant)?,
            )
        };
        let norm: f64 = scan_illuminant
            .iter()
            .enumerate()
            .map(|(i, v)| v * CMFS[i][1])
            .sum();
        let scan_for_calc = ScanCalc {
            film: self.film.clone(),
            print: self.print.clone(),
            scan_film: self.io.scan_film,
        };
        let calc = |img: &RgbImage| scan_for_calc.cmy_to_log_xyz(img).unwrap();
        let log_xyz = lut.spectral_compute_scanner(
            density_channels,
            &calc,
            density_min,
            density_max,
            self.settings.use_scanner_lut,
        );
        let mut xyz = log_xyz;
        xyz.data.par_iter_mut().for_each(|v| *v = 10.0_f64.powf(*v));
        color_ref.black_white_xyz_correction(&mut xyz)?;
        let ill_xyz = illuminant_xyz(&scan_illuminant);
        let ill_xyz = [ill_xyz[0] / norm, ill_xyz[1] / norm, ill_xyz[2] / norm];
        let ill_xy = xyz_to_xy(ill_xyz);
        let glare = if self.io.scan_film {
            None
        } else {
            Some(&self.print_render.glare)
        };
        if let Some(g) = glare {
            add_glare(&mut xyz, ill_xyz, g, self.rng_seed);
        }
        let transform =
            XyzToRgbTransform::new(&self.io.output_color_space, Some(ill_xy), Some("CAT02"))?;
        let mut rgb = RgbImage::zeros(xyz.width, xyz.height);
        rgb.data
            .par_chunks_exact_mut(3)
            .zip(xyz.data.par_chunks_exact(3))
            .for_each(|(dst, px)| {
                dst.copy_from_slice(&transform.apply([px[0], px[1], px[2]]));
            });
        compress_rgb(
            &rgb,
            &self.io.output_gamut_compress,
            &self.io.output_color_space,
        )
    }

    fn apply_blur_and_unsharp(&self, rgb: &RgbImage, pixel_size_um: f64) -> RgbImage {
        // Scanner lens blur and unsharp radius are stored as canonical-2048
        // reference pixels. Convert through the effective physical pitch so the
        // 2048 response is anchored; the unsharp gain is unchanged.
        let scale = canonical_pixel_scale(pixel_size_um, self.film_format_mm);
        let mut out = apply_gaussian_blur(rgb, self.scanner.lens_blur * scale);
        let [sigma, amount] = self.scanner.unsharp_mask;
        let sigma = sigma * scale;
        if sigma > 0.0 && amount > 0.0 {
            out = apply_unsharp_mask(&out, sigma, amount);
        }
        out
    }

    fn apply_cctf_encoding(&self, rgb: &RgbImage) -> Result<RgbImage> {
        if !self.io.output_cctf_encoding {
            return Ok(rgb.clone());
        }
        let space = find_rgb_space(&self.io.output_color_space)?;
        let mut out = rgb.clone();
        out.data.par_chunks_exact_mut(3).for_each(|px| {
            let v = encode_rgb([px[0], px[1], px[2]], space.cctf_encoding);
            px.copy_from_slice(&v);
        });
        Ok(out)
    }
}

pub struct ScanCalc {
    pub film: Profile,
    pub print: Profile,
    pub scan_film: bool,
}

impl ScanCalc {
    pub fn cmy_to_log_xyz(&self, density_cmy: &RgbImage) -> Result<RgbImage> {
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
        let norm: f64 = illum.iter().enumerate().map(|(i, v)| v * CMFS[i][1]).sum();
        let density = compute_density_spectral(channel_density, density_cmy, Some(base_density));
        let light = density_to_light(&density, &illum);
        let mut xyz = light_to_xyz(&light);
        for px in xyz.data.chunks_exact_mut(3) {
            for c in 0..3 {
                px[c] = (px[c] / norm).max(0.0);
                px[c] = (px[c] + 1e-10).log10();
            }
        }
        Ok(xyz)
    }
}

/// Convenience for callers that only have a profile pair.
pub fn cmy_to_log_xyz(
    film: &Profile,
    print: &Profile,
    scan_film: bool,
    density: &RgbImage,
) -> Result<RgbImage> {
    ScanCalc {
        film: film.clone(),
        print: print.clone(),
        scan_film,
    }
    .cmy_to_log_xyz(density)
}

/// Helper mirroring `_normalized_coords` for tests.
pub fn normalized_coords(width: usize, height: usize) -> (Vec<f64>, Vec<f64>) {
    let max_dim = width.max(height) as f64;
    (
        (0..width)
            .map(|i| (i as f64 / width as f64 - 0.5) * (width as f64 / max_dim))
            .collect(),
        (0..height)
            .map(|i| (i as f64 / height as f64 - 0.5) * (height as f64 / max_dim))
            .collect(),
    )
}

pub fn _unused_imports(_: &[f64], _: &[f64]) {
    let _ = rgb_to_xyz;
    let _ = illuminant_xy_from_spectrum;
}
