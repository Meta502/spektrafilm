use crate::image::RgbImage;
use crate::util::fast_interp_lut::{apply_lut_3d, PchipLut};
use rayon::prelude::*;

fn as_channel_bounds(bounds: [f64; 3]) -> [f64; 3] {
    bounds
}

pub fn create_lut_3d<F>(function: &F, xmin: [f64; 3], xmax: [f64; 3], steps: usize) -> Vec<f64>
where
    F: Fn(&RgbImage) -> RgbImage,
{
    let xmin = as_channel_bounds(xmin);
    let xmax = as_channel_bounds(xmax);
    let mut axis = vec![vec![0.0; steps]; 3];
    for c in 0..3 {
        for i in 0..steps {
            axis[c][i] = xmin[c] + (xmax[c] - xmin[c]) * i as f64 / (steps - 1) as f64;
        }
    }
    let mut input = RgbImage::zeros(steps, steps * steps);
    for i in 0..steps {
        for j in 0..steps {
            for k in 0..steps {
                input.set_pixel(k, i * steps + j, [axis[0][i], axis[1][j], axis[2][k]]);
            }
        }
    }
    let output = function(&input);
    // output layout: [i][j][k][channel]
    output.data
}

pub struct LutResult {
    pub output: RgbImage,
    pub lut: Vec<f64>,
}

pub fn compute_with_lut<F>(
    data: &RgbImage,
    function: &F,
    xmin: [f64; 3],
    xmax: [f64; 3],
    steps: usize,
    lut: Option<&[f64]>,
) -> LutResult
where
    F: Fn(&RgbImage) -> RgbImage,
{
    let lut_owned;
    let lut_ref = match lut {
        Some(l) => l,
        None => {
            lut_owned = create_lut_3d(function, xmin, xmax, steps);
            &lut_owned
        }
    };
    let mut normalized = data.clone();
    normalized
        .data
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, value)| {
            let c = i % 3;
            *value = (data.data[i] - xmin[c]) / (xmax[c] - xmin[c]);
        });
    let output = apply_lut_3d(lut_ref, &normalized, "pchip");
    LutResult {
        output,
        lut: lut_ref.to_vec(),
    }
}

pub fn prepare_pchip(lut: &[f64]) -> PchipLut {
    PchipLut::prepare(lut)
}
