use crate::image::RgbImage;
use crate::params::{DiffusionFilterParams, HalationParams};
use crate::util::fast_gaussian_filter::{
    fast_exponential_filter, fast_gaussian_filter, fast_gaussian_filter_masked,
    fast_gaussian_filter_scalar, gaussian_filter_channel,
};
use rayon::prelude::*;

pub fn apply_unsharp_mask(image: &RgbImage, sigma: f64, amount: f64) -> RgbImage {
    let blurred = fast_gaussian_filter_scalar(image, sigma, 3.0);
    let mut out = image.clone();
    for i in 0..out.data.len() {
        out.data[i] = image.data[i] + amount * (image.data[i] - blurred.data[i]);
    }
    out
}

pub fn apply_gaussian_blur(image: &RgbImage, sigma: f64) -> RgbImage {
    if sigma > 0.0 {
        fast_gaussian_filter_scalar(image, sigma, 3.0)
    } else {
        image.clone()
    }
}

pub fn apply_gaussian_blur_um(image: &RgbImage, sigma_um: f64, pixel_size_um: f64) -> RgbImage {
    if sigma_um <= 0.0 {
        return image.clone();
    }
    let sigma = sigma_um / pixel_size_um;
    if sigma > 0.0 {
        fast_gaussian_filter_scalar(image, sigma, 3.0)
    } else {
        image.clone()
    }
}

pub fn boost_highlights(
    x: &RgbImage,
    boost_ev: f64,
    boost_range: f64,
    protect_ev: f64,
    midgray: f64,
) -> RgbImage {
    boost_highlights_with_max(x, boost_ev, boost_range, protect_ev, midgray, None)
}

/// Highlight boost with an optional globally-computed maximum.  Tiled callers
/// pass the full-frame maximum so each tile sees the same normalization.
pub fn boost_highlights_with_max(
    x: &RgbImage,
    boost_ev: f64,
    boost_range: f64,
    protect_ev: f64,
    midgray: f64,
    max_override: Option<f64>,
) -> RgbImage {
    if boost_ev == 0.0 {
        return x.clone();
    }
    let max_raw =
        max_override.unwrap_or_else(|| x.data.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if max_raw == 0.0 {
        return RgbImage::zeros(x.width, x.height);
    }
    let raw_x0 = (midgray * 2.0_f64.powf(protect_ev)).clamp(0.0, max_raw);
    if raw_x0 == max_raw {
        return x.clone();
    }
    let a = 28.0_f64.powf(1.0 - boost_range);
    let x0 = raw_x0 / max_raw;
    let denom = (a * (1.0 - x0)).exp() - a * (1.0 - x0) - 1.0;
    let k = (2.0_f64.powf(boost_ev) - 1.0) / denom;
    let inv = 1.0 / max_raw;
    let scale = k * max_raw;
    let mut out = x.clone();
    out.data.par_iter_mut().for_each(|v| {
        if *v > raw_x0 {
            let dx = (*v - raw_x0) * inv;
            *v += scale * ((a * dx).exp() - a * dx - 1.0);
        }
    });
    out
}

pub fn apply_halation_um(raw: &RgbImage, h: &HalationParams, pixel_size_um: f64) -> RgbImage {
    if !h.active {
        return raw.clone();
    }
    let mut out = raw.clone();
    let s_amount = h.scatter_amount;
    let s_scale = h.scatter_spatial_scale;
    let w_s = h.scatter_tail_weight;
    let sigma_c = [
        h.scatter_core_um[0] * s_scale / pixel_size_um,
        h.scatter_core_um[1] * s_scale / pixel_size_um,
        h.scatter_core_um[2] * s_scale / pixel_size_um,
    ];
    let lambda_t = [
        h.scatter_tail_um[0] * s_scale / pixel_size_um,
        h.scatter_tail_um[1] * s_scale / pixel_size_um,
        h.scatter_tail_um[2] * s_scale / pixel_size_um,
    ];
    if s_amount > 0.0 && (sigma_c.iter().any(|v| *v > 0.0) || lambda_t.iter().any(|v| *v > 0.0)) {
        let core = fast_gaussian_filter(
            &out,
            [
                sigma_c[0].max(1e-6),
                sigma_c[1].max(1e-6),
                sigma_c[2].max(1e-6),
            ],
            3.0,
        );
        let tail = fast_exponential_filter(
            &out,
            [
                lambda_t[0].max(1e-6),
                lambda_t[1].max(1e-6),
                lambda_t[2].max(1e-6),
            ],
            3,
            3.0,
        );
        out.data
            .par_chunks_exact_mut(3)
            .zip(core.data.par_chunks_exact(3))
            .zip(tail.data.par_chunks_exact(3))
            .for_each(|((dst, c), t)| {
                for ch in 0..3 {
                    let scattered = (1.0 - w_s[ch]) * c[ch] + w_s[ch] * t[ch];
                    dst[ch] = (1.0 - s_amount) * dst[ch] + s_amount * scattered;
                }
            });
    }

    let h_amount = h.halation_amount;
    let h_scale = h.halation_spatial_scale;
    let a_tot = [
        h.halation_strength[0] * h_amount,
        h.halation_strength[1] * h_amount,
        h.halation_strength[2] * h_amount,
    ];
    let sigma_h = [
        h.halation_first_sigma_um[0] * h_scale / pixel_size_um,
        h.halation_first_sigma_um[1] * h_scale / pixel_size_um,
        h.halation_first_sigma_um[2] * h_scale / pixel_size_um,
    ];
    let n = h.halation_n_bounces;
    let rho = h.halation_bounce_decay;
    if n >= 1 && a_tot.iter().any(|v| *v > 0.0) && sigma_h.iter().any(|v| *v > 0.0) {
        let mut decay = Vec::with_capacity(n);
        for k in 1..=n {
            decay.push(rho.powi((k as i32) - 1));
        }
        let total: f64 = decay.iter().sum();
        for d in &mut decay {
            *d /= total;
        }
        let active = [a_tot[0] != 0.0, a_tot[1] != 0.0, a_tot[2] != 0.0];
        let mut halation_blur = RgbImage::zeros(out.width, out.height);
        for (k, wk) in (1..=n).zip(decay.iter()) {
            let sqrt_k = (k as f64).sqrt();
            let sigma = [
                (sigma_h[0] * sqrt_k).max(1e-6),
                (sigma_h[1] * sqrt_k).max(1e-6),
                (sigma_h[2] * sqrt_k).max(1e-6),
            ];
            let blur = fast_gaussian_filter_masked(&out, sigma, active, 3.0);
            halation_blur
                .data
                .par_iter_mut()
                .zip(blur.data.par_iter())
                .for_each(|(a, b)| *a += wk * b);
        }
        out.data
            .par_iter_mut()
            .zip(halation_blur.data.par_iter())
            .enumerate()
            .for_each(|(i, (v, blur))| *v += a_tot[i % 3] * *blur);
        if h.halation_renormalize {
            out.data.par_iter_mut().enumerate().for_each(|(i, v)| {
                *v /= 1.0 + a_tot[i % 3];
            });
        }
    }
    out
}

#[derive(Clone, Debug)]
struct Group {
    lambda_um: f64,
    spread: f64,
    n_components: usize,
    alpha: f64,
}

#[derive(Clone, Debug)]
struct Family {
    core: Group,
    halo: Group,
    bloom: Group,
    w_c: f64,
    w_h: f64,
    w_b: f64,
    warmth_base: f64,
}

/// The closed set of admitted Diffusion families, in validation order.
pub const DIFFUSION_FAMILIES: [&str; 4] =
    ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"];

/// Whether `name` is an admitted Diffusion family.
pub fn is_diffusion_family(name: &str) -> bool {
    family(name).is_some()
}

fn family(name: &str) -> Option<Family> {
    let (core, halo, bloom, w_c, w_h, w_b, warmth) = match name {
        "glimmerglass" => (
            (10.0, 1.5, 2, 3.0),
            (50.0, 2.0, 3, 3.0),
            (260.0, 2.5, 4, 3.2),
            0.60,
            0.30,
            0.10,
            0.0,
        ),
        "black_pro_mist" => (
            (16.0, 1.5, 2, 3.0),
            (95.0, 2.0, 3, 3.0),
            (380.0, 2.5, 4, 3.5),
            0.40,
            0.47,
            0.13,
            0.65,
        ),
        "pro_mist" => (
            (14.0, 1.5, 2, 3.0),
            (150.0, 2.0, 3, 3.0),
            (650.0, 2.5, 4, 2.9),
            0.28,
            0.42,
            0.30,
            0.40,
        ),
        "cinebloom" => (
            (20.0, 1.5, 2, 3.0),
            (200.0, 2.0, 3, 3.0),
            (1000.0, 2.5, 4, 2.5),
            0.22,
            0.30,
            0.48,
            0.85,
        ),
        _ => return None,
    };
    let g = |v: (f64, f64, usize, f64)| Group {
        lambda_um: v.0,
        spread: v.1,
        n_components: v.2,
        alpha: v.3,
    };
    Some(Family {
        core: g(core),
        halo: g(halo),
        bloom: g(bloom),
        w_c,
        w_h,
        w_b,
        warmth_base: warmth,
    })
}

fn resolve_family(name: &str, p: &DiffusionFilterParams) -> Option<Family> {
    let mut f = family(name)?;
    let ci = p.core_intensity.max(0.0);
    let hi = p.halo_intensity.max(0.0);
    let bi = p.bloom_intensity.max(0.0);
    let total = f.w_c * ci + f.w_h * hi + f.w_b * bi;
    if total > 0.0 {
        f.w_c = f.w_c * ci / total;
        f.w_h = f.w_h * hi / total;
        f.w_b = f.w_b * bi / total;
    }
    f.core.lambda_um *= p.core_size.max(1e-6);
    f.halo.lambda_um *= p.halo_size.max(1e-6);
    f.bloom.lambda_um *= p.bloom_size.max(1e-6);
    Some(f)
}

fn expand_group(g: &Group, bloom: bool) -> (Vec<f64>, Vec<f64>) {
    let n = g.n_components.max(1);
    if n == 1 || g.spread <= 1.0 {
        return (vec![g.lambda_um], vec![1.0]);
    }
    let log_lo = (g.lambda_um / g.spread).ln();
    let log_hi = (g.lambda_um * g.spread).ln();
    let mut lambdas = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        lambdas.push((log_lo + t * (log_hi - log_lo)).exp());
    }
    let mut weights: Vec<f64> = if bloom {
        lambdas.iter().map(|l| l.powf(2.0 - g.alpha)).collect()
    } else {
        vec![1.0; n]
    };
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }
    (lambdas, weights)
}

const HALO_AXIS: [f64; 3] = [1.30, 0.15, -1.45];

fn halo_channel_weights(weights: &[f64], warmth: f64) -> [[f64; 4]; 3] {
    let n = weights.len();
    let mut out = [[0.0; 4]; 3];
    if n < 2 {
        for c in 0..3 {
            for k in 0..n {
                out[c][k] = weights[k];
            }
        }
        return out;
    }
    let warmth = warmth.clamp(-1.5, 1.5);
    let mut g = Vec::with_capacity(n);
    for i in 0..n {
        g.push(-1.0 + 2.0 * i as f64 / (n - 1) as f64);
    }
    let wsum: f64 = weights.iter().sum();
    let gavg: f64 = g.iter().zip(weights).map(|(a, b)| a * b).sum::<f64>() / wsum;
    for v in &mut g {
        *v -= gavg;
    }
    let target: f64 = weights.iter().sum();
    for c in 0..3 {
        let mut raw: Vec<f64> = weights
            .iter()
            .zip(&g)
            .map(|(w, gg)| (w * (1.0 + warmth * HALO_AXIS[c] * gg)).max(0.0))
            .collect();
        let s: f64 = raw.iter().sum();
        if s > 0.0 {
            for (o, v) in out[c].iter_mut().zip(&raw) {
                *o = v * (target / s);
            }
        } else {
            for (o, v) in out[c].iter_mut().zip(weights) {
                *o = *v;
            }
        }
        // Keep the scratch allocation from being optimized away awkwardly.
        raw.clear();
    }
    out
}

fn exp_sum(r: f64, lambdas: &[f64], weights: &[f64]) -> f64 {
    let mut total = 0.0;
    for (w, l) in weights.iter().zip(lambdas) {
        let l = l.max(1e-6);
        total += w * (-r / l).exp() / (2.0 * std::f64::consts::PI * l * l);
    }
    total
}

fn strength_to_scatter(strength: f64, family: &str) -> f64 {
    if strength <= 0.0 {
        return 0.0;
    }
    let breaks: [f64; 5] = [0.125, 0.25, 0.5, 1.0, 2.0];
    let values = [0.10, 0.20, 0.35, 0.55, 0.75];
    let x = strength.clamp(1e-6, f64::MAX).log2();
    let lb: Vec<f64> = breaks.iter().map(|v| v.log2()).collect();
    let mut base = values[values.len() - 1];
    for i in 0..lb.len() - 1 {
        if x >= lb[i] && x <= lb[i + 1] {
            let t = (x - lb[i]) / (lb[i + 1] - lb[i]);
            base = values[i] + t * (values[i + 1] - values[i]);
            break;
        }
    }
    if x < lb[0] {
        base = values[0];
    }
    let gain = match family {
        "glimmerglass" => 0.65,
        "black_pro_mist" => 0.75,
        "pro_mist" => 1.05,
        "cinebloom" => 1.00,
        _ => 1.0,
    };
    (base * gain).clamp(0.0, 0.99)
}

/// Immutable, precomputed sampler for the unnormalised diffusion PSF shape.
///
/// Family resolution, component expansion, wavelength scaling and chromatic
/// halo weights are shared by every tap. Strength is deliberately excluded:
/// it controls how the finished PSF is mixed, not the PSF itself.
#[derive(Clone, Debug)]
pub struct DiffusionPsfSampler {
    core_lambdas: Vec<f64>,
    core_weights: Vec<f64>,
    core_weight: f64,
    halo_lambdas: Vec<f64>,
    halo_weights: [[f64; 4]; 3],
    halo_weight: f64,
    bloom_lambdas: Vec<f64>,
    bloom_weights: Vec<f64>,
    bloom_weight: f64,
}

impl DiffusionPsfSampler {
    pub fn new(p: &DiffusionFilterParams, family_name: &str, pixel_size_um: f64) -> Option<Self> {
        let f = resolve_family(family_name, p)?;
        let (core_l, core_w) = expand_group(&f.core, false);
        let (halo_l, halo_w) = expand_group(&f.halo, false);
        let (bloom_l, bloom_w) = expand_group(&f.bloom, true);
        let warmth = f.warmth_base + p.halo_warmth;
        let halo_ch = halo_channel_weights(&halo_w, warmth);
        let scale = p.spatial_scale.max(1e-6);
        let core_l: Vec<f64> = core_l.iter().map(|v| v * scale / pixel_size_um).collect();
        let halo_l: Vec<f64> = halo_l.iter().map(|v| v * scale / pixel_size_um).collect();
        let bloom_l: Vec<f64> = bloom_l.iter().map(|v| v * scale / pixel_size_um).collect();

        Some(Self {
            core_lambdas: core_l,
            core_weights: core_w,
            core_weight: f.w_c,
            halo_lambdas: halo_l,
            halo_weights: halo_ch,
            halo_weight: f.w_h,
            bloom_lambdas: bloom_l,
            bloom_weights: bloom_w,
            bloom_weight: f.w_b,
        })
    }

    /// Samples the unnormalised per-channel two-dimensional exponential sum.
    pub fn sample(&self, dx: f64, dy: f64) -> [f64; 3] {
        let r = (dx * dx + dy * dy).sqrt();
        let core = self.core_weight * exp_sum(r, &self.core_lambdas, &self.core_weights);
        let bloom = self.bloom_weight * exp_sum(r, &self.bloom_lambdas, &self.bloom_weights);
        std::array::from_fn(|c| {
            let halo = self.halo_weight
                * exp_sum(
                    r,
                    &self.halo_lambdas,
                    &self.halo_weights[c][..self.halo_lambdas.len()],
                );
            core + halo + bloom
        })
    }
}

pub fn diffusion_psf(
    radius: usize,
    p: &DiffusionFilterParams,
    family_name: &str,
    pixel_size_um: f64,
) -> Option<Vec<RgbImage>> {
    let sampler = DiffusionPsfSampler::new(p, family_name, pixel_size_um)?;

    let size = 2 * radius + 1;
    let mut psf = vec![RgbImage::zeros(size, size); 3];
    for y in 0..size {
        for x in 0..size {
            let dx = x as f64 - radius as f64;
            let dy = y as f64 - radius as f64;
            let samples = sampler.sample(dx, dy);
            for c in 0..3 {
                psf[c].set_pixel(x, y, [samples[c], 0.0, 0.0]);
            }
        }
    }
    // Normalise each channel and store as a single-channel image for
    // convolution convenience.
    for c in 0..3 {
        let total: f64 = psf[c].data.iter().step_by(3).sum();
        for v in psf[c].data.iter_mut().step_by(3) {
            *v /= total;
        }
    }
    Some(psf)
}

pub fn convolve_same_reflect(image: &RgbImage, psf: &RgbImage, radius: usize) -> RgbImage {
    use rustfft::{num_complex::Complex, FftPlanner};
    let w = image.width + 2 * radius;
    let h = image.height + 2 * radius;
    let ksize = 2 * radius + 1;

    // Reflect-pad the input, exactly as the Python implementation does.
    let mut padded = RgbImage::zeros(w, h);
    for y in 0..h {
        for x in 0..w {
            let sx = reflect_index(x as isize - radius as isize, image.width);
            let sy = reflect_index(y as isize - radius as isize, image.height);
            padded.set_pixel(x, y, image.pixel(sx, sy));
        }
    }

    // Linear convolution size.
    let fft_w = (w + ksize - 1).next_power_of_two();
    let fft_h = (h + ksize - 1).next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(fft_w);
    let ifft = planner.plan_fft_inverse(fft_w);
    let fft_cols = planner.plan_fft_forward(fft_h);
    let ifft_cols = planner.plan_fft_inverse(fft_h);

    // Kernel in the same layout, centered at its middle tap.
    let psf_vals: Vec<f64> = psf.data.iter().step_by(3).copied().collect();
    let mut kernel = vec![Complex::new(0.0, 0.0); fft_w * fft_h];
    for y in 0..ksize {
        for x in 0..ksize {
            // Shift the kernel so its centre tap sits at the origin of the
            // circular convolution buffer.  The subsequent crop at `radius`
            // then aligns with scipy's `fftconvolve(..., mode="same")`.
            let yy = (y as isize - radius as isize).rem_euclid(fft_h as isize) as usize;
            let xx = (x as isize - radius as isize).rem_euclid(fft_w as isize) as usize;
            kernel[yy * fft_w + xx] = Complex::new(psf_vals[y * ksize + x], 0.0);
        }
    }
    // 2-D FFT of the kernel.
    {
        let mut row = vec![Complex::new(0.0, 0.0); fft_w];
        for y in 0..fft_h {
            row.copy_from_slice(&kernel[y * fft_w..(y + 1) * fft_w]);
            fft.process(&mut row);
            kernel[y * fft_w..(y + 1) * fft_w].copy_from_slice(&row);
        }
        let mut col = vec![Complex::new(0.0, 0.0); fft_h];
        for x in 0..fft_w {
            for y in 0..fft_h {
                col[y] = kernel[y * fft_w + x];
            }
            fft_cols.process(&mut col);
            for y in 0..fft_h {
                kernel[y * fft_w + x] = col[y];
            }
        }
    }

    let mut crops = [
        RgbImage::zeros(image.width, image.height),
        RgbImage::zeros(image.width, image.height),
        RgbImage::zeros(image.width, image.height),
    ];
    let mut chunk = vec![Complex::new(0.0, 0.0); fft_w * fft_h];
    for c in 0..3 {
        chunk.fill(Complex::new(0.0, 0.0));
        for y in 0..h {
            for x in 0..w {
                chunk[y * fft_w + x] = Complex::new(padded.data[(y * w + x) * 3 + c], 0.0);
            }
        }
        // 2-D FFT of the padded input.
        {
            let mut row = vec![Complex::new(0.0, 0.0); fft_w];
            for y in 0..fft_h {
                row.copy_from_slice(&chunk[y * fft_w..(y + 1) * fft_w]);
                fft.process(&mut row);
                chunk[y * fft_w..(y + 1) * fft_w].copy_from_slice(&row);
            }
            let mut col = vec![Complex::new(0.0, 0.0); fft_h];
            for x in 0..fft_w {
                for y in 0..fft_h {
                    col[y] = chunk[y * fft_w + x];
                }
                fft_cols.process(&mut col);
                for y in 0..fft_h {
                    chunk[y * fft_w + x] = col[y];
                }
            }
        }
        for (a, b) in chunk.iter_mut().zip(&kernel) {
            *a *= *b;
        }
        // Inverse 2-D FFT.
        {
            let mut row = vec![Complex::new(0.0, 0.0); fft_w];
            for y in 0..fft_h {
                row.copy_from_slice(&chunk[y * fft_w..(y + 1) * fft_w]);
                ifft.process(&mut row);
                chunk[y * fft_w..(y + 1) * fft_w].copy_from_slice(&row);
            }
            let mut col = vec![Complex::new(0.0, 0.0); fft_h];
            for x in 0..fft_w {
                for y in 0..fft_h {
                    col[y] = chunk[y * fft_w + x];
                }
                ifft_cols.process(&mut col);
                for y in 0..fft_h {
                    chunk[y * fft_w + x] = col[y];
                }
            }
        }
        let norm = 1.0 / (fft_w * fft_h) as f64;
        for y in 0..image.height {
            for x in 0..image.width {
                let v = chunk[(y + radius) * fft_w + (x + radius)].re * norm;
                crops[c].set_pixel(x, y, [v, 0.0, 0.0]);
            }
        }
    }
    let mut out = RgbImage::zeros(image.width, image.height);
    for y in 0..image.height {
        for x in 0..image.width {
            out.set_pixel(
                x,
                y,
                [
                    crops[0].pixel(x, y)[0],
                    crops[1].pixel(x, y)[0],
                    crops[2].pixel(x, y)[0],
                ],
            );
        }
    }
    out
}

fn reflect_index(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let n_i = n as isize;
    if i >= 0 && i < n_i {
        return i as usize;
    }
    if i < 0 {
        return reflect_index(-i - 1, n);
    }
    if i >= n_i {
        return reflect_index(2 * n_i - 1 - i, n);
    }
    i as usize
}

/// Intrinsic 8-lambda PSF radius in pixels, before the documented small-image
/// support cap. Returns 0 when the filter is inactive.
pub fn diffusion_filter_intrinsic_radius_px(
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
) -> usize {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return 0;
    }
    let Some(f) = resolve_family(&p.filter_family, p) else {
        return 0;
    };
    if strength_to_scatter(p.strength, &p.filter_family) <= 0.0 {
        return 0;
    }
    let bloom_max_lambda_px =
        f.bloom.lambda_um * f.bloom.spread.max(1.0) * p.spatial_scale / pixel_size_um;
    (8.0 * bloom_max_lambda_px).max(5.0).ceil() as usize
}

/// Radius in pixels of the diffusion PSF, or 0 when the filter is inactive.
/// The tiled engine uses this to size overlap halos without duplicating the
/// family/bloom calculations. The small-image cap keeps the retained target
/// consistent with the scalar Reference; tiled execution forwards this
/// complete-frame radius so an expanded tile cannot shrink it further.
pub fn diffusion_filter_halo_px(
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    width: usize,
    height: usize,
) -> usize {
    let radius = diffusion_filter_intrinsic_radius_px(p, pixel_size_um);
    if radius == 0 {
        return 0;
    }
    radius.min((width.min(height) / 2).saturating_sub(1).max(1))
}

/// Scatter fraction used by the diffusion filter.
pub fn diffusion_filter_scatter(strength: f64, family: &str) -> f64 {
    strength_to_scatter(strength, family)
}

/// Representative Gaussian sigmas (in micrometres) and weights for the three
/// diffusion groups.  The exact CPU model uses exponential PSFs; the GPU
/// backend approximates each group with a separable Gaussian, so these values
/// are the nearest Gaussian scale for each group.
pub fn diffusion_filter_gaussian_groups(
    family_name: &str,
    spatial_scale: f64,
) -> Option<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    let f = family(family_name)?;
    let scale = spatial_scale.max(1e-6);
    Some((
        [f.core.lambda_um * scale; 3],
        [f.halo.lambda_um * scale; 3],
        [f.bloom.lambda_um * scale; 3],
        [f.w_c, f.w_h, f.w_b],
    ))
}

pub fn apply_diffusion_filter_um(
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
) -> RgbImage {
    let radius = diffusion_filter_halo_px(p, pixel_size_um, image.width, image.height);
    apply_diffusion_filter_um_with_radius(image, p, pixel_size_um, radius)
}

/// Same as [`apply_diffusion_filter_um`] but with an explicit full-frame PSF
/// radius. Tiled execution passes the full-frame radius so an expanded tile
/// (especially at an image edge) cannot shrink the physical support and change
/// the filter. Zero or inapplicable requests remain an exact identity.
pub fn apply_diffusion_filter_um_with_radius(
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    radius: usize,
) -> RgbImage {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 || radius == 0 {
        return image.clone();
    }
    let p_s = strength_to_scatter(p.strength, &p.filter_family);
    if p_s <= 0.0 {
        return image.clone();
    }
    let Some(psf) = diffusion_psf(radius, p, &p.filter_family, pixel_size_um) else {
        return image.clone();
    };
    let blurred: Vec<RgbImage> = (0..3)
        .map(|c| convolve_same_reflect(image, &psf[c], radius))
        .collect();
    let mut out = image.clone();
    out.data
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(pixel, dst)| {
            for c in 0..3 {
                let i = pixel * 3 + c;
                dst[c] = (1.0 - p_s) * image.data[i] + p_s * blurred[c].data[i];
            }
        });
    out
}

/// Utility used by grain blur and other callers that only have a 2-D buffer.
pub fn blur_channel(input: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    gaussian_filter_channel(input, width, height, sigma, 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_diffusion_psf(
        radius: usize,
        p: &DiffusionFilterParams,
        family_name: &str,
        pixel_size_um: f64,
    ) -> Option<Vec<RgbImage>> {
        let f = resolve_family(family_name, p)?;
        let (core_l, core_w) = expand_group(&f.core, false);
        let (halo_l, halo_w) = expand_group(&f.halo, false);
        let (bloom_l, bloom_w) = expand_group(&f.bloom, true);
        let warmth = f.warmth_base + p.halo_warmth;
        let halo_ch = halo_channel_weights(&halo_w, warmth);
        let scale = p.spatial_scale.max(1e-6);
        let core_l: Vec<f64> = core_l.iter().map(|v| v * scale / pixel_size_um).collect();
        let halo_l: Vec<f64> = halo_l.iter().map(|v| v * scale / pixel_size_um).collect();
        let bloom_l: Vec<f64> = bloom_l.iter().map(|v| v * scale / pixel_size_um).collect();

        let size = 2 * radius + 1;
        let mut psf = vec![RgbImage::zeros(size, size); 3];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f64 - radius as f64;
                let dy = y as f64 - radius as f64;
                let r = (dx * dx + dy * dy).sqrt();
                let core = f.w_c * exp_sum(r, &core_l, &core_w);
                let bloom = f.w_b * exp_sum(r, &bloom_l, &bloom_w);
                for c in 0..3 {
                    let halo = f.w_h * exp_sum(r, &halo_l, &halo_ch[c][..halo_l.len()]);
                    psf[c].set_pixel(x, y, [core + halo + bloom, 0.0, 0.0]);
                }
            }
        }
        for c in 0..3 {
            let total: f64 = psf[c].data.iter().step_by(3).sum();
            for v in psf[c].data.iter_mut().step_by(3) {
                *v /= total;
            }
        }
        Some(psf)
    }

    #[test]
    fn sampler_driven_psf_matches_legacy_behavior_exactly() {
        let p = DiffusionFilterParams {
            spatial_scale: 0.85,
            halo_warmth: -0.25,
            core_intensity: 0.3,
            core_size: 1.2,
            halo_intensity: 0.8,
            halo_size: 0.7,
            bloom_intensity: 1.4,
            bloom_size: 0.6,
            ..DiffusionFilterParams::default()
        };
        let radius = 4;
        let actual = diffusion_psf(radius, &p, "black_pro_mist", 5.7).unwrap();
        let expected = legacy_diffusion_psf(radius, &p, "black_pro_mist", 5.7).unwrap();
        for c in 0..3 {
            assert_eq!(actual[c].data, expected[c].data);
        }

        let sampler = DiffusionPsfSampler::new(&p, "black_pro_mist", 5.7).unwrap();
        let size = 2 * radius + 1;
        for c in 0..3 {
            let total: f64 = (0..size)
                .flat_map(|y| (0..size).map(move |x| (x, y)))
                .map(|(x, y)| sampler.sample(x as f64 - radius as f64, y as f64 - radius as f64)[c])
                .sum();
            for y in 0..size {
                for x in 0..size {
                    let raw = sampler.sample(x as f64 - radius as f64, y as f64 - radius as f64);
                    let i = (y * size + x) * 3;
                    assert_eq!(actual[c].data[i], raw[c] / total);
                    assert_eq!(actual[c].data[i + 1..i + 3], [0.0, 0.0]);
                }
            }
        }
    }

    #[test]
    fn sampler_shape_excludes_strength_and_rejects_unknown_families() {
        let p = DiffusionFilterParams::default();
        let low = DiffusionPsfSampler::new(&p, "cinebloom", 4.0).unwrap();
        let high = DiffusionPsfSampler::new(
            &DiffusionFilterParams {
                strength: 2.0,
                ..p.clone()
            },
            "cinebloom",
            4.0,
        )
        .unwrap();
        assert_eq!(low.sample(0.75, -1.25), high.sample(0.75, -1.25));
        assert!(DiffusionPsfSampler::new(&p, "unknown", 4.0).is_none());
    }
}
