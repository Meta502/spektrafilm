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
