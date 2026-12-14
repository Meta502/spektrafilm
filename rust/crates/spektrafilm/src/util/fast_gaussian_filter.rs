//! Port of `spektrafilm.utils.fast_gaussian_filter`.

use crate::image::RgbImage;
use rayon::prelude::*;

/// Fixed support/error budget for the continuous Gaussian response.
pub const GAUSSIAN_SUPPORT_TRUNCATE: f64 = 4.5;

fn reflect(i: isize, n: usize) -> usize {
    let n_i = n as isize;
    if i >= 0 && i < n_i {
        return i as usize;
    }
    if i >= -n_i && i < 0 {
        return (-i - 1) as usize;
    }
    if i >= n_i && i < 2 * n_i {
        return (2 * n_i - 1 - i) as usize;
    }
    let period = 2 * n_i;
    let mut j = i % period;
    if j < 0 {
        j += period;
    }
    if j >= n_i {
        j = period - 1 - j;
    }
    j as usize
}

fn gaussian_kernel_1d(sigma: f64, truncate: f64) -> (Vec<f64>, usize) {
    // Area-integrated 1-D Gaussian: each tap is the integral of the continuous
    // Gaussian over the pixel footprint, Phi((i+0.5)/sigma) - Phi((i-0.5)/sigma).
    // The kernel is unit-sum over a fixed support; the omitted 2-D tail at
    // truncate=4.5 is ~4e-5 and is a declared fixed error budget.
    let radius = (truncate * sigma + 0.5) as usize;
    let size = 2 * radius + 1;
    let inv = 1.0 / (sigma * std::f64::consts::SQRT_2);
    let mut kernel = vec![0.0; size];
    let mut total = 0.0;
    for i in 0..size {
        let x = i as f64 - radius as f64;
        let hi = 0.5 * (1.0 + libm::erf((x + 0.5) * inv));
        let lo = 0.5 * (1.0 + libm::erf((x - 0.5) * inv));
        let v = hi - lo;
        kernel[i] = v;
        total += v;
    }
    for v in &mut kernel {
        *v /= total;
    }
    (kernel, radius)
}

fn fir_2d(image: &[f64], width: usize, height: usize, kernel: &[f64], radius: usize) -> Vec<f64> {
    let mut tmp = vec![0.0; image.len()];
    // Vertical pass: every output row is independent.
    tmp.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for k in 0..=2 * radius {
            let w = kernel[k];
            let yy = reflect(y as isize + k as isize - radius as isize, height);
            let src = &image[yy * width..(yy + 1) * width];
            for x in 0..width {
                row[x] += src[x] * w;
            }
        }
    });
    // Horizontal pass: every output row is independent.
    let mut out = vec![0.0; image.len()];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let src = &tmp[y * width..(y + 1) * width];
        for x in 0..width {
            let mut s = 0.0;
            for k in 0..=2 * radius {
                let xx = reflect(x as isize + k as isize - radius as isize, width);
                s += src[xx] * kernel[k];
            }
            row[x] = s;
        }
    });
    out
}

/// Build the shared area-integrated 1-D Gaussian kernel (reflect boundaries).
///
/// Exposed so the GPU Balanced planner uses exactly the same physical taps as
/// the scalar Reference instead of a point-sampled or recursive approximation.
pub fn gaussian_kernel_area(sigma: f64, truncate: f64) -> (Vec<f64>, usize) {
    gaussian_kernel_1d(sigma, truncate)
}

/// One continuous Gaussian response with reflect boundaries.
///
/// `truncate` is a minimum support in sigma units, clamped up to the shared
/// 4.5-sigma budget. There is no pixel-domain FIR/IIR switch: the old recursive
/// branch changed the physical response and used sample-replication edges.
pub fn gaussian_filter_channel(
    image: &[f64],
    width: usize,
    height: usize,
    sigma: f64,
    truncate: f64,
) -> Vec<f64> {
    if sigma <= 0.0 {
        return image.to_vec();
    }
    let support = truncate.max(GAUSSIAN_SUPPORT_TRUNCATE);
    let (kernel, radius) = gaussian_kernel_1d(sigma, support);
    fir_2d(image, width, height, &kernel, radius)
}

pub fn fast_gaussian_filter(image: &RgbImage, sigma: [f64; 3], truncate: f64) -> RgbImage {
    let mut out = RgbImage::zeros(image.width, image.height);
    for ch in 0..3 {
        let input = image.channel(ch);
        let filtered =
            gaussian_filter_channel(&input, image.width, image.height, sigma[ch], truncate);
        out.set_channel(ch, &filtered);
    }
    out
}

/// Filter only selected channels.  Unselected channels stay zero, which lets
/// callers skip work for channels with a zero effect (for example the blue
/// halation channel on stocks that have no blue halation).
pub fn fast_gaussian_filter_masked(
    image: &RgbImage,
    sigma: [f64; 3],
    active: [bool; 3],
    truncate: f64,
) -> RgbImage {
    let mut out = RgbImage::zeros(image.width, image.height);
    for ch in 0..3 {
        if !active[ch] {
            continue;
        }
        let input = image.channel(ch);
        let filtered =
            gaussian_filter_channel(&input, image.width, image.height, sigma[ch], truncate);
        out.set_channel(ch, &filtered);
    }
    out
}

pub fn fast_gaussian_filter_scalar(image: &RgbImage, sigma: f64, truncate: f64) -> RgbImage {
    fast_gaussian_filter(image, [sigma, sigma, sigma], truncate)
}

const EXP_FITS_2: [(f64, f64); 2] = [(0.6235, 0.9401), (0.3765, 2.5177)];
const EXP_FITS_3: [(f64, f64); 3] = [(0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684)];

pub fn fast_exponential_filter(
    image: &RgbImage,
    decay: [f64; 3],
    n_gaussians: usize,
    truncate: f64,
) -> RgbImage {
    let fits: &[(f64, f64)] = match n_gaussians {
        2 => &EXP_FITS_2,
        3 => &EXP_FITS_3,
        _ => panic!("unsupported gaussian fit count {n_gaussians}"),
    };
    let mut result = RgbImage::zeros(image.width, image.height);
    for (amp, ratio) in fits {
        let sigma = [ratio * decay[0], ratio * decay[1], ratio * decay[2]];
        let component = fast_gaussian_filter(image, sigma, truncate);
        for (r, v) in result.data.iter_mut().zip(&component.data) {
            *r += amp * v;
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Legacy filter selection (pre-#53), retained only for the deferred DIR
// operator (#57) and Print glare (#62). The revised camera-lens, scanner and
// Grain filters always use the continuous area-integrated FIR above; DIR keeps
// its historical IIR branch above 3 px so 4096 development does not regress to
// a 4.5-sigma FIR tail. This is an explicit scope exception, not a continuous
// physical response claim for DIR.
// ---------------------------------------------------------------------------

fn gaussian_kernel_point(sigma: f64, truncate: f64) -> (Vec<f64>, usize) {
    let radius = (truncate * sigma + 0.5) as usize;
    let size = 2 * radius + 1;
    let mut kernel = vec![0.0; size];
    let mut total = 0.0;
    for i in 0..size {
        let x = i as f64 - radius as f64;
        let v = (-0.5 * (x / sigma).powi(2)).exp();
        kernel[i] = v;
        total += v;
    }
    for v in &mut kernel {
        *v /= total;
    }
    (kernel, radius)
}

/// Point-sampled legacy kernel exposed for the Balanced legacy filter plan.
pub fn gaussian_kernel_point_sampled(sigma: f64, truncate: f64) -> (Vec<f64>, usize) {
    gaussian_kernel_point(sigma, truncate)
}

fn yvv_coeffs(sigma: f64) -> (f64, f64, f64, f64) {
    let q = if sigma >= 2.5 {
        0.98711 * sigma - 0.96330
    } else {
        3.97156 - 4.14554 * (1.0 - 0.26891 * sigma).sqrt()
    };
    let q2 = q * q;
    let q3 = q2 * q;
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
    let b2 = -(1.4281 * q2 + 1.26661 * q3);
    let b3 = 0.422205 * q3;
    let bb = 1.0 - (b1 + b2 + b3) / b0;
    (bb, b1 / b0, b2 / b0, b3 / b0)
}

fn iir_horizontal(
    image: &[f64],
    width: usize,
    _height: usize,
    c: (f64, f64, f64, f64),
) -> Vec<f64> {
    let (b, b1, b2, b3) = c;
    let mut out = vec![0.0; image.len()];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let base = y * width;
        let x0 = image[base];
        let (mut w1, mut w2, mut w3) = (x0, x0, x0);
        for x in 0..width {
            let w = b * image[base + x] + b1 * w1 + b2 * w2 + b3 * w3;
            row[x] = w;
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        let xn = row[width - 1];
        let (mut y1, mut y2, mut y3) = (xn, xn, xn);
        for x in (0..width).rev() {
            let y = b * row[x] + b1 * y1 + b2 * y2 + b3 * y3;
            row[x] = y;
            y3 = y2;
            y2 = y1;
            y1 = y;
        }
    });
    out
}

/// A raw pointer that lets rayon workers write disjoint columns of the same
/// output buffer. Each worker owns exactly one `x` column, so the writes never
/// alias.
#[derive(Clone, Copy)]
struct SendPtr(*mut f64);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn iir_vertical(image: &[f64], width: usize, height: usize, c: (f64, f64, f64, f64)) -> Vec<f64> {
    let (b, b1, b2, b3) = c;
    let mut out = vec![0.0; image.len()];
    let out_ptr = SendPtr(out.as_mut_ptr());
    const X_BLOCK: usize = 32;
    let blocks: Vec<usize> = (0..width).step_by(X_BLOCK).collect();
    blocks.into_par_iter().for_each(|x0| {
        let x1 = (x0 + X_BLOCK).min(width);
        let n = x1 - x0;
        let ptr = out_ptr;
        let mut s1 = vec![0.0; n];
        let mut s2 = vec![0.0; n];
        let mut s3 = vec![0.0; n];
        for i in 0..n {
            let v = image[x0 + i];
            s1[i] = v;
            s2[i] = v;
            s3[i] = v;
        }
        for y in 0..height {
            let base = y * width + x0;
            for i in 0..n {
                let x = base + i;
                let w = b * image[x] + b1 * s1[i] + b2 * s2[i] + b3 * s3[i];
                unsafe {
                    *ptr.0.add(x) = w;
                }
                s3[i] = s2[i];
                s2[i] = s1[i];
                s1[i] = w;
            }
        }
        let last = (height - 1) * width + x0;
        for i in 0..n {
            let v = unsafe { *ptr.0.add(last + i) };
            s1[i] = v;
            s2[i] = v;
            s3[i] = v;
        }
        for y in (0..height).rev() {
            let base = y * width + x0;
            for i in 0..n {
                let x = base + i;
                let current = unsafe { *ptr.0.add(x) };
                let v = b * current + b1 * s1[i] + b2 * s2[i] + b3 * s3[i];
                unsafe {
                    *ptr.0.add(x) = v;
                }
                s3[i] = s2[i];
                s2[i] = s1[i];
                s1[i] = v;
            }
        }
    });
    out
}

/// Pre-#53 Gaussian selection for the deferred DIR operator.
pub fn gaussian_filter_channel_legacy(
    image: &[f64],
    width: usize,
    height: usize,
    sigma: f64,
    truncate: f64,
) -> Vec<f64> {
    if sigma <= 0.0 {
        return image.to_vec();
    }
    if sigma >= 3.0 {
        let c = yvv_coeffs(sigma);
        let tmp = iir_horizontal(image, width, height, c);
        return iir_vertical(&tmp, width, height, c);
    }
    let (kernel, radius) = gaussian_kernel_point(sigma, truncate);
    fir_2d(image, width, height, &kernel, radius)
}

pub fn fast_gaussian_filter_legacy(image: &RgbImage, sigma: [f64; 3], truncate: f64) -> RgbImage {
    let mut out = RgbImage::zeros(image.width, image.height);
    for ch in 0..3 {
        let input = image.channel(ch);
        let filtered =
            gaussian_filter_channel_legacy(&input, image.width, image.height, sigma[ch], truncate);
        out.set_channel(ch, &filtered);
    }
    out
}

pub fn fast_exponential_filter_legacy(
    image: &RgbImage,
    decay: [f64; 3],
    n_gaussians: usize,
    truncate: f64,
) -> RgbImage {
    let fits: &[(f64, f64)] = match n_gaussians {
        2 => &EXP_FITS_2,
        3 => &EXP_FITS_3,
        _ => panic!("unsupported gaussian fit count {n_gaussians}"),
    };
    let mut result = RgbImage::zeros(image.width, image.height);
    for (amp, ratio) in fits {
        let sigma = [ratio * decay[0], ratio * decay[1], ratio * decay[2]];
        let component = fast_gaussian_filter_legacy(image, sigma, truncate);
        for (r, v) in result.data.iter_mut().zip(&component.data) {
            *r += amp * v;
        }
    }
    result
}
