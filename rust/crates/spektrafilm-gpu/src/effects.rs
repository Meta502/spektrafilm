//! GPU approximations of the spatial and stochastic pipeline stages.
//!
//! The pointwise stages remain exact via baked LUTs.  The CPU reference uses
//! recursive Young-van Vliet and exponential filters; here we use separable
//! Gaussian passes with representative scales.  Grain uses a stateless
//! counter-based Poisson/binomial sampler.  These are tolerance-compatible
//! approximations, not bit-identical to the CPU stream.

use spektrafilm::error::Result;
use spektrafilm::model::diffusion::{diffusion_filter_gaussian_groups, diffusion_filter_scatter};
use spektrafilm::params::{
    DiffusionFilterParams, DirCouplersParams, GlareParams, HalationParams, RuntimePhotoParams,
    ScannerParams,
};

use crate::graph::ComputeGraph;
use crate::pipeline::{GpuPipeline, GrainGpuParams};

// Scratch buffers 2..7 are reserved for effect internals.  The main pipeline
// uses 0/1 for its ping-pong working images.
const S0: usize = 2;
const S1: usize = 3;
const S2: usize = 4;
const S3: usize = 5;
const S4: usize = 6;
const S5: usize = 7;

fn f32x3(v: [f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// Camera/enlarger diffusion filter approximation.
pub(crate) fn apply_diffusion(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
) -> Result<()> {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    let scatter = diffusion_filter_scatter(p.strength, &p.filter_family);
    if scatter <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    let Some((core_um, halo_um, bloom_um, weights)) =
        diffusion_filter_gaussian_groups(&p.filter_family, p.spatial_scale)
    else {
        return pipe.record_copy(graph, src, dst);
    };
    let px = pixel_size_um.max(1e-9);
    let core = f32x3(core_um.map(|v| v / px));
    let halo = f32x3(halo_um.map(|v| v / px));
    let bloom = f32x3(bloom_um.map(|v| v / px));
    pipe.record_blur(graph, src, S3, S0, core, 3.0)?;
    pipe.record_blur(graph, src, S3, S1, halo, 3.0)?;
    pipe.record_blur(graph, src, S3, S2, bloom, 3.0)?;
    let s = scatter as f32;
    let w = f32x3(weights);
    pipe.record_combine(
        graph,
        dst,
        src,
        S0,
        S1,
        S2,
        [[1.0 - s; 3], [s * w[0]; 3], [s * w[1]; 3], [s * w[2]; 3]],
    )
}

/// Halation approximation built from Gaussian core/tail blurs and bounces.
pub(crate) fn apply_halation(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    h: &HalationParams,
    pixel_size_um: f64,
) -> Result<()> {
    if !h.active {
        return pipe.record_copy(graph, src, dst);
    }
    let px = pixel_size_um.max(1e-9);
    let s_amount = h.scatter_amount as f32;
    let core = f32x3(h.scatter_core_um.map(|v| v * h.scatter_spatial_scale / px));
    let tail = f32x3(h.scatter_tail_um.map(|v| v * h.scatter_spatial_scale / px));
    let tail_w = f32x3(h.scatter_tail_weight);

    let mut current = src;
    if s_amount > 0.0 && (core.iter().any(|v| *v > 0.0) || tail.iter().any(|v| *v > 0.0)) {
        pipe.record_blur(graph, src, S3, S0, core, 3.0)?;
        pipe.record_blur(graph, src, S3, S1, tail, 3.0)?;
        pipe.record_combine(
            graph,
            S2,
            src,
            S0,
            S1,
            src,
            [
                [1.0 - s_amount; 3],
                [
                    s_amount * (1.0 - tail_w[0]),
                    s_amount * (1.0 - tail_w[1]),
                    s_amount * (1.0 - tail_w[2]),
                ],
                [
                    s_amount * tail_w[0],
                    s_amount * tail_w[1],
                    s_amount * tail_w[2],
                ],
                [0.0; 3],
            ],
        )?;
        current = S2;
    }

    let a_tot = [
        (h.halation_strength[0] * h.halation_amount) as f32,
        (h.halation_strength[1] * h.halation_amount) as f32,
        (h.halation_strength[2] * h.halation_amount) as f32,
    ];
    let sigma_h = f32x3(
        h.halation_first_sigma_um
            .map(|v| v * h.halation_spatial_scale / px),
    );
    let n = h.halation_n_bounces;
    if n >= 1 && a_tot.iter().any(|v| *v > 0.0) && sigma_h.iter().any(|v| *v > 0.0) {
        let mut decay: Vec<f32> = (1..=n)
            .map(|k| h.halation_bounce_decay.powi(k as i32 - 1) as f32)
            .collect();
        let total: f32 = decay.iter().sum();
        if total > 0.0 {
            for d in &mut decay {
                *d /= total;
            }
        }
        // Zero the accumulator.
        pipe.record_combine(graph, S4, current, current, current, current, [[0.0; 3]; 4])?;
        let mut acc = S4;
        let mut tmp = S3;
        for (k, wk) in (1..=n).zip(decay.iter()) {
            let scale = (k as f64).sqrt() as f32;
            let sigma = [sigma_h[0] * scale, sigma_h[1] * scale, sigma_h[2] * scale];
            pipe.record_blur(graph, current, tmp, S5, sigma, 3.0)?;
            let next_acc = if acc == S4 { S3 } else { S4 };
            pipe.record_combine(
                graph,
                next_acc,
                acc,
                S5,
                acc,
                acc,
                [[1.0; 3], [*wk; 3], [0.0; 3], [0.0; 3]],
            )?;
            acc = next_acc;
            tmp = if tmp == S3 { S4 } else { S3 };
        }
        let renorm = if h.halation_renormalize {
            [
                1.0 / (1.0 + a_tot[0]),
                1.0 / (1.0 + a_tot[1]),
                1.0 / (1.0 + a_tot[2]),
            ]
        } else {
            [1.0; 3]
        };
        pipe.record_combine(
            graph,
            dst,
            current,
            acc,
            current,
            current,
            [
                renorm,
                [
                    renorm[0] * a_tot[0],
                    renorm[1] * a_tot[1],
                    renorm[2] * a_tot[2],
                ],
                [0.0; 3],
                [0.0; 3],
            ],
        )?;
        return Ok(());
    }
    if current == dst {
        return Ok(());
    }
    pipe.record_copy(graph, current, dst)
}

/// Subtle density-domain approximation of the DIR-coupler diffusion.
pub(crate) fn apply_coupler_diffusion(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    p: &DirCouplersParams,
    pixel_size_um: f64,
) -> Result<()> {
    if !p.active || p.diffusion_size_um <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    let px = pixel_size_um.max(1e-9);
    let sigma_g = [p.diffusion_size_um as f32 / px as f32; 3];
    let sigma_t = [p.diffusion_tail_um as f32 / px as f32; 3];
    pipe.record_blur(graph, src, S3, S0, sigma_g, 3.0)?;
    pipe.record_blur(graph, src, S3, S1, sigma_t, 3.0)?;
    let amount = (0.02 * p.amount.clamp(0.0, 1.0)) as f32;
    let w = p.diffusion_tail_weight as f32;
    pipe.record_combine(
        graph,
        dst,
        src,
        S0,
        S1,
        src,
        [
            [1.0 - amount; 3],
            [amount * (1.0 - w); 3],
            [amount * w; 3],
            [0.0; 3],
        ],
    )
}

/// Scanner lens blur followed by an unsharp mask.
pub(crate) fn apply_scanner(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    s: &ScannerParams,
) -> Result<()> {
    let lens = s.lens_blur;
    let [sigma, amount] = s.unsharp_mask;
    if lens <= 0.0 && (sigma <= 0.0 || amount <= 0.0) {
        return pipe.record_copy(graph, src, dst);
    }
    let lensed = if lens > 0.0 {
        pipe.record_blur(graph, src, S2, S0, [lens as f32; 3], 3.0)?;
        S0
    } else {
        src
    };
    if sigma > 0.0 && amount > 0.0 {
        pipe.record_blur(graph, lensed, S2, S1, [sigma as f32; 3], 3.0)?;
        let a = amount as f32;
        pipe.record_combine(
            graph,
            dst,
            lensed,
            S1,
            lensed,
            lensed,
            [[1.0 + a; 3], [-a; 3], [0.0; 3], [0.0; 3]],
        )
    } else if lensed == dst {
        Ok(())
    } else {
        pipe.record_copy(graph, lensed, dst)
    }
}

fn nanmax_column(curves: &[Vec<f64>], ch: usize) -> f64 {
    curves
        .iter()
        .map(|row| row[ch])
        .filter(|v| !v.is_nan())
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Grain in CMY density space, followed by the optional grain blur.
pub(crate) fn apply_grain(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    params: &RuntimePhotoParams,
    pixel_size_um: f64,
    seed: u64,
) -> Result<()> {
    let g = &params.film_render.grain;
    if !g.active || g.particle_area_um2 <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    let curves = &params.film.data.density_curves;
    let density_max = [
        nanmax_column(curves, 0) + g.density_min[0],
        nanmax_column(curves, 1) + g.density_min[1],
        nanmax_column(curves, 2) + g.density_min[2],
    ];
    let pixel_area = (pixel_size_um * pixel_size_um) as f32;
    if pixel_area <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    let grain = GrainGpuParams {
        seed,
        pixel_area,
        particle_area: g.particle_area_um2 as f32,
        n_sub_layers: g.n_sub_layers.max(1) as u32,
        density_min: f32x3(g.density_min),
        density_max: f32x3(density_max),
        particle_scale: f32x3(g.particle_scale),
        grain_uniformity: f32x3(g.uniformity),
    };
    pipe.record_grain(graph, src, S0, &grain)?;
    let mut current = S0;
    let micro_blur_px = (g.micro_structure[0] / pixel_size_um) as f32;
    let micro_sigma = (g.micro_structure[1] * 0.001 / pixel_size_um) as f32;
    if micro_sigma > 0.05 {
        pipe.record_micro_field(graph, S1, micro_sigma, seed)?;
        let field = if micro_blur_px > 0.4 {
            pipe.record_blur(graph, S1, S2, S3, [micro_blur_px; 3], 3.0)?;
            S3
        } else {
            S1
        };
        pipe.record_micro_apply(graph, S0, field, S4, f32x3(g.density_min))?;
        current = S4;
    }
    if g.blur > 0.0 {
        pipe.record_blur(graph, current, S5, dst, [g.blur as f32; 3], 3.0)
    } else {
        pipe.record_copy(graph, current, dst)
    }
}

/// Random glare field added to the final RGB image.
pub(crate) fn apply_glare(
    pipe: &mut GpuPipeline,
    graph: &mut ComputeGraph<'_>,
    src: usize,
    dst: usize,
    g: &GlareParams,
    seed: u64,
) -> Result<()> {
    if !g.active || g.percent <= 0.0 {
        return pipe.record_copy(graph, src, dst);
    }
    pipe.record_glare(
        graph,
        src,
        S0,
        S1,
        S2,
        dst,
        g.percent as f32,
        g.roughness as f32,
        g.blur as f32,
        seed,
    )
}
