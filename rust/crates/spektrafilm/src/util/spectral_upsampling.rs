use std::sync::OnceLock;

use crate::color::{find_rgb_space, illuminant_xy_from_spectrum, RgbToXyzTransform, RgbTransform};
use crate::error::Result;
use crate::generated_data::{
    HANATOS_SPECTRA_LUT_DIMS, HANATOS_SPECTRA_LUT_F32, MALLETT2019_BASIS, SPECTRAL_WAVELENGTHS,
};
use crate::image::RgbImage;
use crate::model::illuminants::standard_illuminant;
use crate::params::InputGamutCompressSpec;
use crate::profile::ProfileData;
use crate::util::fast_interp_lut::{apply_lut_cubic_2d, mitchell};
use crate::util::gamut_compression::remap_tc_lut_for_compression;
use rayon::prelude::*;

pub const HANATOS_LUT_SIZE: usize = 192;
pub const HANATOS_LUT_BANDS: usize = 81;

#[derive(Clone)]
pub struct HanatosAdaptation {
    pub window_params: Vec<f64>,
    pub surface_params: Vec<Vec<f64>>,
    pub spectral_gaussian_blur: f64,
    pub reference_illuminant: String,
    pub apply_window: bool,
    pub apply_surface: bool,
}

impl HanatosAdaptation {
    pub fn from_profile(data: &ProfileData, reference: &str) -> Self {
        Self {
            window_params: data.hanatos2025_adaptation_window_params.clone(),
            surface_params: data.hanatos2025_adaptation_surface_params.clone(),
            spectral_gaussian_blur: 0.0,
            reference_illuminant: reference.to_string(),
            apply_window: true,
            apply_surface: true,
        }
    }

    pub fn disabled(reference: &str) -> Self {
        Self {
            window_params: Vec::new(),
            surface_params: Vec::new(),
            spectral_gaussian_blur: 0.0,
            reference_illuminant: reference.to_string(),
            apply_window: false,
            apply_surface: false,
        }
    }
}

fn spectra_lut() -> &'static Vec<f64> {
    static LUT: OnceLock<Vec<f64>> = OnceLock::new();
    LUT.get_or_init(|| {
        let bytes = HANATOS_SPECTRA_LUT_F32;
        let n = bytes.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let b = [
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ];
            out.push(f32::from_le_bytes(b) as f64);
        }
        out
    })
}

#[inline]
pub fn tri2quad(tc: [f64; 2]) -> [f64; 2] {
    let tx = tc[0];
    let ty = tc[1];
    let y = ty / (1.0 - tx).max(1e-10);
    let x = ((1.0 - tx) * (1.0 - tx)).clamp(0.0, 1.0);
    [x, y.clamp(0.0, 1.0)]
}

#[inline]
pub fn quad2tri(xy: [f64; 2]) -> [f64; 2] {
    let x = xy[0];
    let y = xy[1];
    let tx = 1.0 - x.sqrt();
    let ty = y * x.sqrt();
    [tx, ty]
}

fn illuminant_to_xy(label: &str) -> Result<[f64; 2]> {
    let illu = standard_illuminant(label)?;
    Ok(illuminant_xy_from_spectrum(&illu))
}

pub fn rgb_to_tc_b(
    rgb: &RgbImage,
    color_space: &str,
    apply_cctf_decoding: bool,
    reference_illuminant: &str,
) -> Result<(Vec<[f64; 2]>, Vec<f64>)> {
    let illu_xy = illuminant_to_xy(reference_illuminant)?;
    let space = find_rgb_space(color_space)?;
    let decoding = if apply_cctf_decoding {
        space.cctf_decoding
    } else {
        None
    };
    let transform = RgbToXyzTransform::new(color_space, Some(illu_xy), Some("CAT16"))?;
    let pairs: Vec<([f64; 2], f64)> = rgb
        .data
        .par_chunks_exact(3)
        .map(|px| {
            let decoded = crate::color::transfer::decode_rgb([px[0], px[1], px[2]], decoding);
            let xyz = transform.apply(decoded);
            let b = xyz[0] + xyz[1] + xyz[2];
            let b = if b.is_nan() { 0.0 } else { b };
            let safe = b.max(1e-10);
            let xy = [xyz[0] / safe, xyz[1] / safe];
            (tri2quad(xy), b)
        })
        .collect();
    Ok(pairs.into_iter().unzip())
}

fn eval_erf4_window(params: &[f64]) -> Vec<[f64; 3]> {
    let (c_uv, sigma_uv, c_ir, sigma_ir) = (
        params.first().copied().unwrap_or(0.0),
        params.get(1).copied().unwrap_or(1.0),
        params.get(2).copied().unwrap_or(780.0),
        params.get(3).copied().unwrap_or(1.0),
    );
    let mut out = Vec::with_capacity(81);
    for wl in SPECTRAL_WAVELENGTHS {
        let uv = 0.5 * (1.0 + libm::erf((wl - c_uv) / (sigma_uv * std::f64::consts::SQRT_2)));
        let ir = 0.5 * (1.0 - libm::erf((wl - c_ir) / (sigma_ir * std::f64::consts::SQRT_2)));
        let v = uv * ir;
        out.push([v, v, v]);
    }
    out
}

fn locked_logistic_rising(x: &[f64], mu: f64, sigma: f64, nu: f64) -> Vec<f64> {
    let nu = nu.max(1e-5);
    let s = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    let k = (2.0 * nu * s) / (1.0 - 2.0_f64.powf(-nu));
    let nu_log2 = nu * std::f64::consts::LN_2;
    let log_q = if nu_log2 > 50.0 {
        nu_log2 + (-(-nu_log2).exp()).ln_1p()
    } else {
        nu_log2.exp_m1().ln()
    };
    x.iter()
        .map(|xv| {
            let exponent = (-k * (xv - mu)).clamp(-500.0, 500.0);
            let log_denom = logaddexp(0.0, log_q + exponent);
            (-(1.0 / nu) * log_denom).exp()
        })
        .collect()
}

fn logaddexp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m.is_infinite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn eval_logiflex8_window(params: &[f64]) -> Vec<[f64; 3]> {
    let p = |i: usize, d: f64| params.get(i).copied().unwrap_or(d);
    let (c_uv_base, sigma_uv, c_ir_base, sigma_ir) = (p(0, 0.0), p(1, 1.0), p(2, 780.0), p(3, 1.0));
    let (c_uv_b, c_ir_r, nu_uv, nu_ir) = (p(4, c_uv_base), p(5, c_ir_base), p(6, 1.0), p(7, 1.0));
    let wl: Vec<f64> = SPECTRAL_WAVELENGTHS.to_vec();
    let cuv = [c_uv_base, c_uv_base, c_uv_b];
    let cir = [c_ir_r, c_ir_base, c_ir_base];
    let mut edge_uv = [[0.0; 3]; 81];
    let mut edge_ir = [[0.0; 3]; 81];
    for c in 0..3 {
        let uv = locked_logistic_rising(&wl, cuv[c], sigma_uv, nu_uv);
        let ir = locked_logistic_rising(&wl, cir[c], sigma_ir, nu_ir);
        for i in 0..81 {
            edge_uv[i][c] = uv[i];
            edge_ir[i][c] = 1.0 - ir[i];
        }
    }
    (0..81)
        .map(|i| {
            [
                edge_uv[i][0] * edge_ir[i][0],
                edge_uv[i][1] * edge_ir[i][1],
                edge_uv[i][2] * edge_ir[i][2],
            ]
        })
        .collect()
}

fn eval_window(params: &[f64]) -> Vec<[f64; 3]> {
    // The reference defaults to the 4-parameter erf model.  Packs fitted with
    // the 8-parameter logiflex model are detected by parameter count.
    if params.len() >= 8 {
        eval_logiflex8_window(params)
    } else {
        eval_erf4_window(params)
    }
}

fn poly2d_deg4(tc: [f64; 2], params: &[f64], center: [f64; 2]) -> f64 {
    let x = tc[0] - center[0];
    let y = tc[1] - center[1];
    let x2 = x * x;
    let y2 = y * y;
    let xy = x * y;
    let x3 = x2 * x;
    let y3 = y2 * y;
    let c = |i: usize| params.get(i).copied().unwrap_or(0.0);
    c(1) * x
        + c(2) * y
        + c(3) * x2
        + c(4) * y2
        + c(5) * xy
        + c(6) * x3
        + c(7) * y3
        + c(8) * (x2 * y)
        + c(9) * (x * y2)
        + c(10) * (x2 * x2)
        + c(11) * (y2 * y2)
        + c(12) * (x3 * y)
        + c(13) * (x2 * y2)
        + c(14) * (x * y3)
}

fn hanika_sigmoid(z: f64, max_val: f64) -> f64 {
    z / (1.0 + (z / max_val).powi(2)).sqrt()
}

fn eval_poly4_surface(params: &[Vec<f64>], illuminant_xy: [f64; 2]) -> Vec<f64> {
    let size = HANATOS_LUT_SIZE;
    let center = tri2quad(illuminant_xy);
    let mut out = vec![0.0; size * size * 3];
    for ch in 0..3 {
        let p = params.get(ch).cloned().unwrap_or_default();
        for i in 0..size {
            let tx = i as f64 / (size - 1) as f64;
            for j in 0..size {
                let ty = j as f64 / (size - 1) as f64;
                let raw = poly2d_deg4([tx, ty], &p, center);
                out[(i * size + j) * 3 + ch] = hanika_sigmoid(raw, 2.0);
            }
        }
    }
    out
}

fn reflect_band(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let n_i = n as isize;
    if i >= 0 && i < n_i {
        return i as usize;
    }
    if i < 0 {
        return reflect_band(-i - 1, n);
    }
    if i >= n_i {
        return reflect_band(2 * n_i - 1 - i, n);
    }
    i as usize
}

fn gaussian_blur_spectral(lut: &mut [f64], sigma: f64) {
    if sigma <= 0.0 {
        return;
    }
    let truncate = 4.0;
    let radius = (truncate * sigma + 0.5) as usize;
    let mut kernel = vec![0.0; 2 * radius + 1];
    let mut total = 0.0;
    for i in 0..kernel.len() {
        let x = i as f64 - radius as f64;
        let v = (-0.5 * (x / sigma).powi(2)).exp();
        kernel[i] = v;
        total += v;
    }
    for v in &mut kernel {
        *v /= total;
    }
    let bands = HANATOS_LUT_BANDS;
    let n = lut.len() / bands;
    let mut tmp = vec![0.0; lut.len()];
    for p in 0..n {
        for b in 0..bands {
            let mut s = 0.0;
            for k in 0..kernel.len() {
                let src = b as isize + k as isize - radius as isize;
                let idx = reflect_band(src, bands);
                s += lut[p * bands + idx] * kernel[k];
            }
            tmp[p * bands + b] = s;
        }
    }
    lut.copy_from_slice(&tmp);
}

/// Port of `compute_hanatos2025_tc_lut`.
pub fn compute_hanatos2025_tc_lut(
    sensitivity: &[Vec<f64>],
    adaptation: &HanatosAdaptation,
    gamut_compress: Option<&InputGamutCompressSpec>,
) -> Result<Vec<f64>> {
    let size = HANATOS_LUT_SIZE;
    let mut spectra = spectra_lut().clone();
    if adaptation.spectral_gaussian_blur > 0.0 {
        gaussian_blur_spectral(&mut spectra, adaptation.spectral_gaussian_blur);
    }
    let mut raw_lut = vec![0.0; size * size * 3];
    if adaptation.apply_window {
        let window = eval_window(&adaptation.window_params);
        let illu = standard_illuminant(&adaptation.reference_illuminant)?;
        let mut norm = [0.0; 3];
        let mut denom = [0.0; 3];
        for l in 0..81 {
            for c in 0..3 {
                norm[c] += sensitivity[l][c] * illu[l] * window[l][c];
                denom[c] += sensitivity[l][c] * illu[l];
            }
        }
        let mut window = window;
        for l in 0..81 {
            for c in 0..3 {
                window[l][c] /= if denom[c] != 0.0 {
                    norm[c] / denom[c]
                } else {
                    1.0
                };
            }
        }
        for i in 0..size {
            for j in 0..size {
                let spec = &spectra[(i * size + j) * 81..(i * size + j) * 81 + 81];
                for c in 0..3 {
                    let mut s = 0.0;
                    for l in 0..81 {
                        s += spec[l] * sensitivity[l][c] * window[l][c];
                    }
                    raw_lut[(i * size + j) * 3 + c] = s;
                }
            }
        }
    } else {
        for i in 0..size {
            for j in 0..size {
                let spec = &spectra[(i * size + j) * 81..(i * size + j) * 81 + 81];
                for c in 0..3 {
                    let mut s = 0.0;
                    for l in 0..81 {
                        s += spec[l] * sensitivity[l][c];
                    }
                    raw_lut[(i * size + j) * 3 + c] = s;
                }
            }
        }
    }

    if adaptation.apply_surface {
        let xy = illuminant_to_xy(&adaptation.reference_illuminant)?;
        let surface = eval_poly4_surface(&adaptation.surface_params, xy);
        for (v, s) in raw_lut.iter_mut().zip(surface) {
            *v *= 2.0_f64.powf(s);
        }
    }

    if let Some(spec) = gamut_compress {
        if spec.active {
            let ref_xy = illuminant_to_xy(&adaptation.reference_illuminant)?;
            raw_lut = remap_tc_lut_for_compression(&raw_lut, ref_xy, spec)?;
        }
    }
    Ok(raw_lut)
}

pub struct HanatosTcLut {
    pub lut: Vec<f64>,
}

pub fn rgb_to_raw_hanatos2025(
    rgb: &RgbImage,
    sensitivity: &[Vec<f64>],
    color_space: &str,
    apply_cctf_decoding: bool,
    reference_illuminant: &str,
    tc_lut: Option<&[f64]>,
) -> Result<RgbImage> {
    let (tc, b) = rgb_to_tc_b(rgb, color_space, apply_cctf_decoding, reference_illuminant)?;
    let owned;
    let lut = match tc_lut {
        Some(l) => l,
        None => {
            owned = compute_hanatos2025_tc_lut(
                sensitivity,
                &HanatosAdaptation::disabled(reference_illuminant),
                None,
            )?;
            &owned
        }
    };
    let mut raw = apply_lut_cubic_2d(lut, &tc, rgb.width, rgb.height);
    for (i, px) in raw.data.chunks_exact_mut(3).enumerate() {
        for c in 0..3 {
            px[c] *= b[i];
        }
    }
    Ok(raw)
}

pub fn rgb_to_raw_mallett2019(
    rgb: &RgbImage,
    sensitivity: &[Vec<f64>],
    color_space: &str,
    apply_cctf_decoding: bool,
    reference_illuminant: &str,
) -> Result<RgbImage> {
    let illuminant = standard_illuminant(reference_illuminant)?;
    let srgb = crate::color::find_rgb_space("sRGB")?;
    let transform = RgbTransform::new(
        color_space,
        "sRGB",
        Some("CAT02"),
        apply_cctf_decoding,
        false,
    )?;
    let mut basis_illu = [[0.0; 3]; 81];
    for l in 0..81 {
        for k in 0..3 {
            basis_illu[l][k] = MALLETT2019_BASIS[l][k] * illuminant[l];
        }
    }
    let mut m = [[0.0; 3]; 3];
    for l in 0..81 {
        for k in 0..3 {
            for c in 0..3 {
                m[k][c] += basis_illu[l][k] * sensitivity[l][c];
            }
        }
    }
    let mut midgray = [0.0; 3];
    for l in 0..81 {
        for c in 0..3 {
            midgray[c] += illuminant[l] * 0.184 * sensitivity[l][c];
        }
    }
    let _ = srgb;
    let mut out = RgbImage::zeros(rgb.width, rgb.height);
    out.data
        .par_chunks_exact_mut(3)
        .zip(rgb.data.par_chunks_exact(3))
        .for_each(|(dst, px)| {
            let lrgb = transform.apply([px[0], px[1], px[2]]);
            for c in 0..3 {
                let v = lrgb[0] * m[0][c] + lrgb[1] * m[1][c] + lrgb[2] * m[2][c];
                dst[c] = if v.is_nan() { 0.0 } else { v / midgray[1] };
            }
        });
    Ok(out)
}

pub fn rgb_to_smooth_spectrum(
    rgb: &RgbImage,
    color_space: &str,
    apply_cctf_decoding: bool,
    reference_illuminant: &str,
) -> Result<Vec<f64>> {
    let (tc, b) = rgb_to_tc_b(rgb, color_space, apply_cctf_decoding, reference_illuminant)?;
    let size = HANATOS_LUT_SIZE;
    let lut = spectra_lut();
    let mut out = Vec::with_capacity(tc.len() * 81);
    for (p, t) in tc.iter().enumerate() {
        let x = t[0];
        let y = t[1];
        for l in 0..81 {
            // Bilinear sample of the spectra LUT at (x, y).
            let fx = x * (size - 1) as f64;
            let fy = y * (size - 1) as f64;
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(size - 1);
            let y1 = (y0 + 1).min(size - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let v00 = lut[(x0 * size + y0) * 81 + l];
            let v10 = lut[(x1 * size + y0) * 81 + l];
            let v01 = lut[(x0 * size + y1) * 81 + l];
            let v11 = lut[(x1 * size + y1) * 81 + l];
            let v = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
            out.push(v * b[p]);
        }
    }
    Ok(out)
}

pub fn _mitchell_weight(t: f64) -> f64 {
    mitchell(t)
}

pub fn _load_hanatos_lut_dims() -> [usize; 3] {
    HANATOS_SPECTRA_LUT_DIMS
}
