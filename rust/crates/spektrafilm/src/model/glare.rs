use crate::image::RgbImage;
use crate::params::GlareParams;
use crate::util::fast_gaussian_filter::gaussian_filter_channel;
use crate::util::fast_stats::{fast_lognormal_from_mean_std, seeded};

pub fn add_glare(xyz: &mut RgbImage, illuminant_xyz: [f64; 3], glare: &GlareParams, rng_seed: u64) {
    if glare.active && glare.percent > 0.0 {
        let amount = compute_random_glare_amount(
            glare.percent,
            glare.roughness,
            glare.blur,
            xyz.width,
            xyz.height,
            rng_seed,
        );
        for (i, v) in xyz.data.iter_mut().enumerate() {
            *v += amount[i / 3] * illuminant_xyz[i % 3];
        }
    }
}

pub fn compute_random_glare_amount(
    amount: f64,
    roughness: f64,
    blur: f64,
    width: usize,
    height: usize,
    rng_seed: u64,
) -> Vec<f64> {
    let n = width * height;
    let mean = vec![amount; n];
    let std = vec![roughness * amount; n];
    let mut rng = seeded(rng_seed);
    let mut random_glare = fast_lognormal_from_mean_std(&mean, &std, &mut rng);
    random_glare = gaussian_filter_channel(&random_glare, width, height, blur, 3.0);
    for v in &mut random_glare {
        *v /= 100.0;
    }
    random_glare
}
