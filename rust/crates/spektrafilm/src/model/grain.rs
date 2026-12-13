use crate::image::RgbImage;
use crate::model::density_curves::interp_value;
use crate::model::microstructure;
use crate::params::GrainParams;
use crate::util::fast_gaussian_filter::gaussian_filter_channel;
use crate::util::fast_stats::{fast_binomial_in_place, fast_poisson, seeded, Rng64};
use crate::util::optical_scale::canonical_pixels_to_current;
use rayon::prelude::*;

fn nanmax(values: &[f64]) -> f64 {
    values
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NEG_INFINITY, f64::max)
}

pub fn layer_particle_model(
    density: &[f64],
    density_max: f64,
    n_particles_per_pixel: f64,
    grain_uniformity: f64,
    seed: Option<u64>,
    _blur_particle: f64,
    _use_fast_stats: bool,
) -> Vec<f64> {
    let mut rng: Rng64 = seeded(seed.unwrap_or(0));
    let mut p: Vec<f64> = density
        .par_iter()
        .map(|d| (d / density_max).clamp(1e-6, 1.0 - 1e-6))
        .collect();
    let od_particle = density_max / n_particles_per_pixel;
    // The saturation values are only needed to form lambda and the final
    // scaling; recomputing the cheap expression avoids a full f64 buffer.
    let lam: Vec<f64> = p
        .par_iter()
        .map(|v| {
            let saturation = 1.0 - v * grain_uniformity * (1.0 - 1e-6);
            n_particles_per_pixel / saturation
        })
        .collect();
    let seeds = fast_poisson(&lam, &mut rng);
    drop(lam);
    let grain = fast_binomial_in_place(seeds, &p, &mut rng);
    // Reuse the p buffer for the result, avoiding another full f64 array per
    // concurrent layer.
    p.par_iter_mut().enumerate().for_each(|(i, value)| {
        let saturation = 1.0 - *value * grain_uniformity * (1.0 - 1e-6);
        *value = grain[i] as f64 * od_particle * saturation;
    });
    p
}

fn layer_particle_model_2d(
    density: &[f64],
    width: usize,
    height: usize,
    density_max: f64,
    n_particles_per_pixel: f64,
    grain_uniformity: f64,
    seed: Option<u64>,
    blur_particle: f64,
    use_fast_stats: bool,
) -> Vec<f64> {
    let out = layer_particle_model(
        density,
        density_max,
        n_particles_per_pixel,
        grain_uniformity,
        seed,
        blur_particle,
        use_fast_stats,
    );
    if blur_particle > 0.0 {
        let od = density_max / n_particles_per_pixel;
        let sigma = blur_particle * od.sqrt();
        gaussian_filter_channel(&out, width, height, sigma, 3.0)
    } else {
        out
    }
}

pub fn apply_grain_to_density(
    density_cmy: &RgbImage,
    pixel_size_um: f64,
    particle_area_um2: f64,
    particle_scale: [f64; 3],
    density_min: [f64; 3],
    density_max_curves: [f64; 3],
    grain_uniformity: [f64; 3],
    grain_blur: f64,
    n_sub_layers: usize,
    fixed_seed: Option<u64>,
) -> RgbImage {
    let pixel_area = pixel_size_um * pixel_size_um;
    let mut density = density_cmy.clone();
    for i in 0..density.data.len() {
        density.data[i] += density_min[i % 3];
    }
    let mut out = RgbImage::zeros(density.width, density.height);
    let n_sub = n_sub_layers.max(1);
    for ch in 0..3 {
        let particle_area = particle_area_um2 * particle_scale[ch];
        let mut n_particles = pixel_area / particle_area;
        if n_sub > 1 {
            n_particles /= n_sub as f64;
        }
        let input = density.channel(ch);
        let mut acc = vec![0.0; input.len()];
        for sl in 0..n_sub {
            let seed = fixed_seed.unwrap_or(0) + ch as u64 * 17 + sl as u64 * 10;
            let g = layer_particle_model_2d(
                &input,
                density.width,
                density.height,
                density_max_curves[ch] + density_min[ch],
                n_particles,
                grain_uniformity[ch],
                Some(seed),
                0.0,
                false,
            );
            for (a, v) in acc.iter_mut().zip(g) {
                *a += v;
            }
        }
        for a in &mut acc {
            *a /= n_sub as f64;
        }
        for (a, v) in acc.iter_mut().zip(&input) {
            *a -= density_min[ch];
            let _ = v;
        }
        out.set_channel(ch, &acc);
    }
    if grain_blur > 0.0 {
        out = fast_blur(&out, grain_blur);
    }
    out
}

fn fast_blur(image: &RgbImage, sigma: f64) -> RgbImage {
    let mut out = image.clone();
    for ch in 0..3 {
        let input = image.channel(ch);
        let filtered = gaussian_filter_channel(&input, image.width, image.height, sigma, 3.0);
        out.set_channel(ch, &filtered);
    }
    out
}

fn add_micro_structure(
    density: &mut RgbImage,
    micro_structure: [f64; 2],
    pixel_size_um: f64,
    seed: u64,
    origin_px: [f64; 2],
) {
    // One shared scalar physical-band field for every density channel. The
    // field is keyed by absolute film coordinates and stable band identities;
    // a tile or crop is the corresponding region of the complete frame. There
    // is no hard subpixel or blur activation gate.
    let factor = microstructure::synthesize(
        density.width,
        density.height,
        micro_structure,
        pixel_size_um,
        seed,
        origin_px,
    );
    for (index, value) in density.data.iter_mut().enumerate() {
        *value *= factor[index / 3];
    }
}

pub fn apply_grain_to_density_layers(
    density_cmy_layers: &[[[f64; 3]; 3]],
    width: usize,
    height: usize,
    density_max_layers: [[f64; 3]; 3],
    pixel_size_um: f64,
    particle_area_um2: f64,
    particle_scale: [f64; 3],
    particle_scale_layers: [f64; 3],
    density_min: [f64; 3],
    grain_uniformity: [f64; 3],
    grain_blur: f64,
    grain_blur_dye_clouds_um: f64,
    grain_micro_structure: [f64; 2],
    use_fast_stats: bool,
    origin_px: [f64; 2],
) -> RgbImage {
    let total: [f64; 3] = {
        let mut t = [0.0; 3];
        for ch in 0..3 {
            t[ch] = (0..3).map(|sl| density_max_layers[sl][ch]).sum();
        }
        t
    };
    let mut fractions = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            fractions[sl][ch] = if total[ch] != 0.0 {
                density_max_layers[sl][ch] / total[ch]
            } else {
                0.0
            };
        }
    }
    let mut min_layers = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            min_layers[sl][ch] = fractions[sl][ch] * density_min[ch];
        }
    }
    let mut max_layers = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            max_layers[sl][ch] = density_max_layers[sl][ch] + min_layers[sl][ch];
        }
    }
    let pixel_area = pixel_size_um * pixel_size_um;
    let mut layers: Vec<[[f64; 3]; 3]> = density_cmy_layers.to_vec();
    for p in &mut layers {
        for ch in 0..3 {
            for sl in 0..3 {
                p[ch][sl] += min_layers[sl][ch];
            }
        }
    }
    let mut out = RgbImage::zeros(width, height);
    for ch in 0..3 {
        let mut acc = vec![0.0; width * height];
        for sl in 0..3 {
            let particle_area = particle_area_um2 * particle_scale[ch] * particle_scale_layers[sl];
            let n_particles = pixel_area * fractions[sl][ch] / particle_area;
            let column: Vec<f64> = layers.iter().map(|p| p[ch][sl]).collect();
            let seed = sl as u64 * 17 + ch as u64 * 101;
            let g = layer_particle_model_2d(
                &column,
                width,
                height,
                max_layers[sl][ch],
                n_particles,
                grain_uniformity[ch],
                Some(seed),
                grain_blur_dye_clouds_um,
                use_fast_stats,
            );
            for (a, v) in acc.iter_mut().zip(g) {
                *a += v;
            }
        }
        out.set_channel(ch, &acc);
    }
    add_micro_structure(&mut out, grain_micro_structure, pixel_size_um, 0, origin_px);
    for i in 0..out.data.len() {
        out.data[i] -= density_min[i % 3];
    }
    if grain_blur > 0.0 {
        out = fast_blur(&out, grain_blur);
    }
    out
}

fn interp_layer_plane(
    density_cmy: &RgbImage,
    channel: usize,
    axes: &[f64],
    values: &[f64],
    positive_film: bool,
    min_layer: f64,
) -> Vec<f64> {
    let mut plane = vec![0.0; density_cmy.width * density_cmy.height];
    plane.par_iter_mut().enumerate().for_each(|(p, out)| {
        let raw = density_cmy.data[p * 3 + channel];
        let x = if positive_film { -raw } else { raw };
        *out = interp_value(x, axes, values) + min_layer;
    });
    plane
}

/// Streaming variant of [`apply_grain_to_density_layers`].  It generates one
/// density-layer plane at a time instead of materializing a nine-value struct
/// per pixel, and distributes the three independent colour channels across
/// rayon workers.  The interpolation and particle seeds are unchanged, so the
/// result is identical to the array-based version.
#[allow(clippy::too_many_arguments)]
fn apply_grain_to_density_layers_streamed(
    density_cmy: &RgbImage,
    density_curves: &[Vec<f64>],
    density_curves_layers: &[Vec<Vec<f64>>],
    positive_film: bool,
    density_max_layers: [[f64; 3]; 3],
    pixel_size_um: f64,
    particle_area_um2: f64,
    particle_scale: [f64; 3],
    particle_scale_layers: [f64; 3],
    density_min: [f64; 3],
    grain_uniformity: [f64; 3],
    grain_blur: f64,
    grain_blur_dye_clouds_um: f64,
    grain_micro_structure: [f64; 2],
    use_fast_stats: bool,
    rng_seed: u64,
    micro_seed: u64,
    origin_px: [f64; 2],
) -> RgbImage {
    let total: [f64; 3] = {
        let mut t = [0.0; 3];
        for ch in 0..3 {
            t[ch] = (0..3).map(|sl| density_max_layers[sl][ch]).sum();
        }
        t
    };
    let mut fractions = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            fractions[sl][ch] = if total[ch] != 0.0 {
                density_max_layers[sl][ch] / total[ch]
            } else {
                0.0
            };
        }
    }
    let mut min_layers = [[0.0; 3]; 3];
    let mut max_layers = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            min_layers[sl][ch] = fractions[sl][ch] * density_min[ch];
            max_layers[sl][ch] = density_max_layers[sl][ch] + min_layers[sl][ch];
        }
    }

    // Curve axes are tiny and shared by every pixel.
    let n = density_curves.len();
    let mut axes = vec![vec![0.0; n]; 3];
    let mut yvals = vec![vec![vec![0.0; n]; 3]; 3];
    for ch in 0..3 {
        for i in 0..n {
            axes[ch][i] = if positive_film {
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

    let pixel_area = pixel_size_um * pixel_size_um;
    let width = density_cmy.width;
    let height = density_cmy.height;

    // Each (channel, sublayer) is independent: it owns its RNG seed and
    // interpolation curve.  Running six to nine of them at once fills the
    // cores without materialising a nine-layer struct per pixel.  Large
    // images use fewer concurrent layers to keep peak memory bounded.
    let pixels = width * height;
    let max_parallel = if pixels > 8_000_000 { 3 } else { 9 };
    let jobs: Vec<(usize, usize)> = (0..3)
        .flat_map(|ch| (0..3).map(move |sl| (ch, sl)))
        .collect();
    let mut channels = vec![vec![0.0; pixels]; 3];
    for chunk in jobs.chunks(max_parallel) {
        let results: Vec<((usize, usize), Vec<f64>)> = chunk
            .par_iter()
            .map(|&(ch, sl)| {
                let particle_area =
                    particle_area_um2 * particle_scale[ch] * particle_scale_layers[sl];
                let n_particles = pixel_area * fractions[sl][ch] / particle_area;
                let plane = interp_layer_plane(
                    density_cmy,
                    ch,
                    &axes[ch],
                    &yvals[ch][sl],
                    positive_film,
                    min_layers[sl][ch],
                );
                let seed = rng_seed.wrapping_add(sl as u64 * 17 + ch as u64 * 101);
                let g = layer_particle_model_2d(
                    &plane,
                    width,
                    height,
                    max_layers[sl][ch],
                    n_particles,
                    grain_uniformity[ch],
                    Some(seed),
                    grain_blur_dye_clouds_um,
                    use_fast_stats,
                );
                ((ch, sl), g)
            })
            .collect();
        for (job, values) in results {
            let acc = &mut channels[job.0];
            for (a, v) in acc.iter_mut().zip(values) {
                *a += v;
            }
        }
    }

    let mut out = RgbImage::zeros(width, height);
    for (ch, values) in channels.iter().enumerate() {
        out.set_channel(ch, values);
    }
    add_micro_structure(
        &mut out,
        grain_micro_structure,
        pixel_size_um,
        micro_seed,
        origin_px,
    );
    out.data.par_chunks_exact_mut(3).for_each(|px| {
        px[0] -= density_min[0];
        px[1] -= density_min[1];
        px[2] -= density_min[2];
    });
    if grain_blur > 0.0 {
        out = fast_blur(&out, grain_blur);
    }
    out
}

/// Maximum effective dye-cloud Gaussian sigma in current pixels.
///
/// The dye-cloud sigma is the stored blur parameter times the
/// density/particle-count relationship (`sqrt(od_particle)`), exactly as the
/// scientific layered model uses it. Planners and tile-halo derivations must use
/// this effective value, never the named blur parameter alone.
pub fn max_dye_cloud_sigma_px(
    grain: &GrainParams,
    pixel_size_um: f64,
    density_curves_layers: &[Vec<Vec<f64>>],
) -> f64 {
    if !grain.active
        || !grain.sublayers_active
        || !(grain.blur_dye_clouds_um.is_finite() && grain.blur_dye_clouds_um > 0.0)
        || !(pixel_size_um.is_finite() && pixel_size_um > 0.0)
    {
        return 0.0;
    }
    let mut max_layers = [[0.0f64; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            let values: Vec<f64> = density_curves_layers
                .iter()
                .map(|row| row[ch][sl])
                .collect();
            max_layers[sl][ch] = nanmax(&values);
        }
    }
    let mut total = [0.0f64; 3];
    for ch in 0..3 {
        total[ch] = (0..3).map(|sl| max_layers[sl][ch]).sum();
    }
    let pixel_area = pixel_size_um * pixel_size_um;
    let mut best = 0.0f64;
    for ch in 0..3 {
        for sl in 0..3 {
            let fraction = if total[ch] != 0.0 {
                max_layers[sl][ch] / total[ch]
            } else {
                0.0
            };
            let minimum = fraction * grain.density_min[ch];
            let maximum = max_layers[sl][ch] + minimum;
            let particle_area = grain.particle_area_um2
                * grain.particle_scale[ch]
                * grain.particle_scale_layers[sl];
            let particles = pixel_area * fraction / particle_area;
            if particles > 0.0 && maximum > 0.0 {
                let sigma = grain.blur_dye_clouds_um * (maximum / particles).sqrt();
                if sigma.is_finite() && sigma > best {
                    best = sigma;
                }
            }
        }
    }
    best
}

pub fn apply_grain(
    density_cmy: &RgbImage,
    pixel_size_um: f64,
    grain: &GrainParams,
    density_curves: &[Vec<f64>],
    density_curves_layers: &[Vec<Vec<f64>>],
    profile_type: &str,
    bypass_grain: bool,
    use_fast_stats: bool,
    rng_seed: u64,
    micro_seed: u64,
    film_format_mm: f64,
    origin_px: [f64; 2],
) -> RgbImage {
    if !grain.active || bypass_grain {
        return density_cmy.clone();
    }
    // Stored grain.blur is a canonical-2048 reference pixel value. Convert it
    // through the effective physical pitch so the 2048 response is anchored.
    let grain_blur = canonical_pixels_to_current(grain.blur, pixel_size_um, film_format_mm);
    if !grain.sublayers_active {
        let density_max = [
            nanmax(&density_curves.iter().map(|r| r[0]).collect::<Vec<_>>()),
            nanmax(&density_curves.iter().map(|r| r[1]).collect::<Vec<_>>()),
            nanmax(&density_curves.iter().map(|r| r[2]).collect::<Vec<_>>()),
        ];
        return apply_grain_to_density(
            density_cmy,
            pixel_size_um,
            grain.particle_area_um2,
            grain.particle_scale,
            grain.density_min,
            density_max,
            grain.uniformity,
            grain_blur,
            grain.n_sub_layers,
            Some(rng_seed),
        );
    }
    let mut max_layers = [[0.0; 3]; 3];
    for sl in 0..3 {
        for ch in 0..3 {
            let mut vals = Vec::with_capacity(density_curves_layers.len());
            for row in density_curves_layers {
                vals.push(row[ch][sl]);
            }
            max_layers[sl][ch] = nanmax(&vals);
        }
    }
    apply_grain_to_density_layers_streamed(
        density_cmy,
        density_curves,
        density_curves_layers,
        profile_type == "positive",
        max_layers,
        pixel_size_um,
        grain.particle_area_um2,
        grain.particle_scale,
        grain.particle_scale_layers,
        grain.density_min,
        grain.uniformity,
        grain_blur,
        grain.blur_dye_clouds_um,
        grain.micro_structure,
        use_fast_stats,
        rng_seed,
        micro_seed,
        origin_px,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layered_curves(value: f64) -> Vec<Vec<Vec<f64>>> {
        vec![vec![vec![value; 3]; 3]; 4]
    }

    #[test]
    fn dye_cloud_support_uses_the_effective_density_relationship() {
        let grain = GrainParams {
            active: true,
            sublayers_active: true,
            blur_dye_clouds_um: 1.0,
            micro_structure: [0.0, 0.0],
            ..GrainParams::default()
        };
        let curves = layered_curves(2.0);
        let fine = max_dye_cloud_sigma_px(&grain, 1.0, &curves);
        let coarse = max_dye_cloud_sigma_px(&grain, 8.0, &curves);
        // At fine pitch each pixel holds fewer particles, so the effective
        // dye-cloud sigma exceeds the named blur parameter.
        assert!(
            fine > 1.0,
            "effective sigma {fine} should exceed the named 1.0"
        );
        assert!(fine > coarse);
        // od_particle is inversely proportional to pixel area, so the effective
        // sigma scales as 1 / pixel_size.
        assert!(
            (coarse / fine - 0.125).abs() < 0.02,
            "1/pixel-size scaling: fine={fine}, coarse={coarse}"
        );
    }

    #[test]
    fn dye_cloud_support_is_zero_without_the_layered_model() {
        let mut grain = GrainParams {
            active: true,
            sublayers_active: true,
            blur_dye_clouds_um: 1.0,
            ..GrainParams::default()
        };
        let curves = layered_curves(2.0);
        assert_eq!(max_dye_cloud_sigma_px(&grain, 1.0, &curves) > 0.0, true);
        grain.blur_dye_clouds_um = 0.0;
        assert_eq!(max_dye_cloud_sigma_px(&grain, 1.0, &curves), 0.0);
        grain.blur_dye_clouds_um = 1.0;
        grain.sublayers_active = false;
        assert_eq!(max_dye_cloud_sigma_px(&grain, 1.0, &curves), 0.0);
    }

    #[test]
    fn micro_structure_is_one_shared_scalar_field() {
        let mut density = RgbImage::filled(32, 32, [0.6, 0.6, 0.6]);
        add_micro_structure(&mut density, [0.5, 2000.0], 4.0, 7, [0.0, 0.0]);
        for pixel in density.data.chunks_exact(3) {
            assert!((pixel[0] - pixel[1]).abs() < 1e-12);
            assert!((pixel[1] - pixel[2]).abs() < 1e-12);
        }
        assert!(density.data.iter().any(|value| (*value - 0.6).abs() > 1e-9));
    }

    #[test]
    fn micro_structure_seed_is_configured_and_zero_amplitude_is_bypass() {
        let base = RgbImage::filled(24, 24, [0.5, 0.5, 0.5]);
        let mut a = base.clone();
        add_micro_structure(&mut a, [0.5, 2000.0], 4.0, 1, [0.0, 0.0]);
        let mut b = base.clone();
        add_micro_structure(&mut b, [0.5, 2000.0], 4.0, 1, [0.0, 0.0]);
        let mut c = base.clone();
        add_micro_structure(&mut c, [0.5, 2000.0], 4.0, 2, [0.0, 0.0]);
        assert_eq!(a.data, b.data);
        assert_ne!(a.data, c.data);
        let mut zero = base.clone();
        add_micro_structure(&mut zero, [0.5, 0.0], 4.0, 1, [0.0, 0.0]);
        assert_eq!(zero.data, base.data);
    }
}
