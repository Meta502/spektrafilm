use crate::image::RgbImage;
use crate::model::density_curves::{interp_value, interpolate_exposure_to_density};
use crate::params::DirCouplersParams;
use crate::util::fast_gaussian_filter::{
    fast_exponential_filter_legacy, fast_gaussian_filter_legacy,
};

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

pub fn compute_dir_couplers_matrix(p: &DirCouplersParams) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        m[i][i] = p.gamma_samelayer_rgb[i] * p.inhibition_samelayer;
    }
    m[0][1] = p.gamma_interlayer_r_to_gb[0];
    m[0][2] = p.gamma_interlayer_r_to_gb[1];
    m[1][0] = p.gamma_interlayer_g_to_rb[0];
    m[1][2] = p.gamma_interlayer_g_to_rb[1];
    m[2][0] = p.gamma_interlayer_b_to_rg[0];
    m[2][1] = p.gamma_interlayer_b_to_rg[1];
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                m[i][j] *= p.inhibition_interlayer;
            }
        }
    }
    m
}

pub fn compute_density_curves_before_dir_couplers(
    density_curves: &[Vec<f64>],
    log_exposure: &[f64],
    matrix: [[f64; 3]; 3],
    positive: bool,
) -> Vec<[f64; 3]> {
    let n = density_curves.len();
    let max = nanmax_columns(density_curves);
    let silver: Vec<[f64; 3]> = density_curves
        .iter()
        .map(|r| {
            if positive {
                [max[0] - r[0], max[1] - r[1], max[2] - r[2]]
            } else {
                [r[0], r[1], r[2]]
            }
        })
        .collect();
    let mut corr = vec![[0.0; 3]; n];
    for i in 0..n {
        for j in 0..3 {
            corr[i][j] = silver[i][0] * matrix[0][j]
                + silver[i][1] * matrix[1][j]
                + silver[i][2] * matrix[2][j];
        }
    }
    let mut log0 = vec![[0.0; 3]; n];
    for i in 0..n {
        for c in 0..3 {
            log0[i][c] = log_exposure[i] - corr[i][c];
        }
    }
    let mut out = vec![[0.0; 3]; n];
    for c in 0..3 {
        let xa: Vec<f64> = log0.iter().map(|r| r[c]).collect();
        if positive {
            let ya: Vec<f64> = density_curves.iter().map(|r| -r[c]).collect();
            for i in 0..n {
                out[i][c] = -interp_value(log_exposure[i], &xa, &ya);
            }
        } else {
            let ya: Vec<f64> = density_curves.iter().map(|r| r[c]).collect();
            for i in 0..n {
                out[i][c] = interp_value(log_exposure[i], &xa, &ya);
            }
        }
    }
    out
}

pub fn compute_exposure_correction_dir_couplers(
    log_raw: &RgbImage,
    density_cmy: &RgbImage,
    density_max: [f64; 3],
    matrix: [[f64; 3]; 3],
    diffusion_size_pixel: f64,
    diffusion_tail_size_pixel: f64,
    diffusion_exp_tail_weight: f64,
    high_exposure_couplers_shift: f64,
    positive: bool,
) -> RgbImage {
    let mut silver = density_cmy.clone();
    if positive {
        for i in 0..silver.data.len() {
            silver.data[i] = density_max[i % 3] - silver.data[i];
        }
    }
    if high_exposure_couplers_shift != 0.0 {
        for v in &mut silver.data {
            *v += high_exposure_couplers_shift * v.powi(2);
        }
    }
    let mut corr = RgbImage::zeros(log_raw.width, log_raw.height);
    for i in 0..silver.data.len() / 3 {
        let s = [
            silver.data[i * 3],
            silver.data[i * 3 + 1],
            silver.data[i * 3 + 2],
        ];
        for c in 0..3 {
            corr.data[i * 3 + c] = s[0] * matrix[0][c] + s[1] * matrix[1][c] + s[2] * matrix[2][c];
        }
    }
    if diffusion_size_pixel > 0.0 {
        // DIR is deferred (#57); keep its pre-#53 recursive large-sigma
        // selection so 4096 development does not run a 4.5-sigma FIR tail.
        let g = fast_gaussian_filter_legacy(&corr, [diffusion_size_pixel; 3], 3.0);
        let e = fast_exponential_filter_legacy(&corr, [diffusion_tail_size_pixel; 3], 3, 3.0);
        for i in 0..corr.data.len() {
            corr.data[i] = (1.0 - diffusion_exp_tail_weight) * g.data[i]
                + e.data[i] * diffusion_exp_tail_weight;
        }
    }
    let mut out = log_raw.clone();
    for i in 0..out.data.len() {
        out.data[i] -= corr.data[i];
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn apply_density_correction_dir_couplers(
    density_cmy: &RgbImage,
    log_raw: &RgbImage,
    pixel_size_um: f64,
    log_exposure: &[f64],
    density_curves: &[Vec<f64>],
    p: &DirCouplersParams,
    profile_type: &str,
    gamma_factor: f64,
) -> RgbImage {
    if !p.active {
        return density_cmy.clone();
    }
    let positive = profile_type == "positive";
    let mut matrix = compute_dir_couplers_matrix(p);
    for i in 0..3 {
        for j in 0..3 {
            matrix[i][j] *= p.amount;
        }
    }
    let curves0 =
        compute_density_curves_before_dir_couplers(density_curves, log_exposure, matrix, positive);
    let density_max = nanmax_columns(density_curves);
    let (diff_px, tail_px) = if p.diffusion_size_um > 0.0 {
        (
            p.diffusion_size_um / pixel_size_um,
            p.diffusion_tail_um / pixel_size_um,
        )
    } else {
        (0.0, 0.0)
    };
    let log_raw0 = compute_exposure_correction_dir_couplers(
        log_raw,
        density_cmy,
        density_max,
        matrix,
        diff_px,
        tail_px,
        p.diffusion_tail_weight,
        0.0,
        positive,
    );
    let curves0_vec: Vec<Vec<f64>> = curves0.iter().map(|r| r.to_vec()).collect();
    interpolate_exposure_to_density(&log_raw0, &curves0_vec, log_exposure, [gamma_factor; 3])
}
