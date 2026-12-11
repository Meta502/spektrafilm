use crate::image::RgbImage;

/// Per-pixel 1-D interpolation, matching the Numba `fast_interp` helper.
#[inline]
pub fn interp_value(x: f64, xa: &[f64], y: &[f64]) -> f64 {
    let k = xa.len();
    if x <= xa[0] {
        return y[0];
    }
    if x >= xa[k - 1] {
        return y[k - 1];
    }
    let mut idx = xa.partition_point(|v| *v <= x);
    if idx == 0 {
        idx = 1;
    }
    let low = idx - 1;
    let dx = xa[low + 1] - xa[low];
    let t = if dx != 0.0 { (x - xa[low]) / dx } else { 0.0 };
    y[low] + t * (y[low + 1] - y[low])
}

/// Interpolate log exposure to CMY density for every pixel.
pub fn interpolate_exposure_to_density(
    log_exposure_rgb: &RgbImage,
    density_curves: &[Vec<f64>],
    log_exposure: &[f64],
    gamma_factor: [f64; 3],
) -> RgbImage {
    let n = log_exposure.len();
    let mut axes = vec![vec![0.0; n]; 3];
    for ch in 0..3 {
        for i in 0..n {
            axes[ch][i] = log_exposure[i] / gamma_factor[ch];
        }
    }
    let mut ys = vec![vec![0.0; n]; 3];
    for ch in 0..3 {
        for i in 0..n {
            ys[ch][i] = density_curves[i][ch];
        }
    }
    let mut out = log_exposure_rgb.clone();
    out.map_pixels_mut(|px| {
        let mut o = [0.0; 3];
        for ch in 0..3 {
            o[ch] = interp_value(px[ch], &axes[ch], &ys[ch]);
        }
        o
    });
    out
}

/// Layout: `out[pixel][channel][sublayer]`.
pub fn interp_density_cmy_layers(
    density_cmy: &RgbImage,
    density_curves: &[Vec<f64>],
    density_curves_layers: &[Vec<Vec<f64>>],
    positive_film: bool,
) -> Vec<[[f64; 3]; 3]> {
    let n = density_curves.len();
    let mut out = vec![[[0.0; 3]; 3]; density_cmy.width * density_cmy.height];
    let mut xa = vec![vec![0.0; n]; 3];
    let mut yvals = vec![vec![vec![0.0; n]; 3]; 3]; // [channel][layer][point]
    for ch in 0..3 {
        for i in 0..n {
            xa[ch][i] = if positive_film {
                -density_curves[i][ch]
            } else {
                density_curves[i][ch]
            };
        }
        for layer in 0..3 {
            for i in 0..n {
                yvals[ch][layer][i] = density_curves_layers[i][layer][ch];
            }
        }
    }
    for (p, px) in density_cmy.data.chunks_exact(3).enumerate() {
        for ch in 0..3 {
            let x = if positive_film { -px[ch] } else { px[ch] };
            for layer in 0..3 {
                out[p][ch][layer] = interp_value(x, &xa[ch], &yvals[ch][layer]);
            }
        }
    }
    out
}

pub fn parametric_density_curves_model(
    log_exposure: &[f64],
    gamma: [f64; 3],
    log_exposure_0: [f64; 3],
    density_max: [f64; 3],
    toe_size: [f64; 3],
    shoulder_size: [f64; 3],
) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(log_exposure.len());
    for l in log_exposure {
        let mut row = [0.0; 3];
        for i in 0..3 {
            let g = gamma[i];
            let loge0 = log_exposure_0[i];
            let dmax = density_max[i];
            let ts = toe_size[i];
            let ss = shoulder_size[i];
            row[i] = g * ts * (1.0 + 10.0_f64.powf((l - loge0) / ts)).log10()
                - g * ss * (1.0 + 10.0_f64.powf((l - loge0 - dmax / g) / ss)).log10();
        }
        out.push(row);
    }
    out
}
