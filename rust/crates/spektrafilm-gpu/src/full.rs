//! Full GPU pipeline: segmented pointwise LUTs plus GPU spatial effects.

use std::sync::Arc;

use spektrafilm::error::{Error, Result};
use spektrafilm::image::RgbImage;
use spektrafilm::params::{
    RuntimePhotoParams, TAP_CMY_FILM, TAP_CMY_PRINT, TAP_LOG_E_FILM, TAP_LOG_E_PRINT, TAP_RGB_IN,
    TAP_RGB_OUT, TAP_RGB_PRE,
};
use spektrafilm::runtime::params_builder::digest_params;
use spektrafilm::runtime::process::Simulator;
use spektrafilm::util::crop_resize::resize_for_preview;

use crate::backend::GpuOptions;
use crate::bake::{bake_segment_with, LutDomain, Shaper};
use crate::context::GpuContext;
use crate::effects::{
    apply_coupler_diffusion, apply_diffusion, apply_glare, apply_grain, apply_halation,
    apply_scanner,
};
use crate::graph::ComputeGraph;
use crate::pipeline::GpuPipeline;

fn pointwise_params(params: &RuntimePhotoParams) -> RuntimePhotoParams {
    let mut pointwise = params.clone();
    pointwise.debug.deactivate_spatial_effects = true;
    pointwise.debug.deactivate_stochastic_effects = true;
    digest_params(&pointwise)
}

fn image_range(image: &RgbImage) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for px in image.data.as_chunks::<3>().0 {
        for (c, value) in px.iter().enumerate() {
            let v = *value as f32;
            if v.is_finite() {
                min[c] = min[c].min(v);
                max[c] = max[c].max(v);
            }
        }
    }
    for c in 0..3 {
        if !min[c].is_finite() || !max[c].is_finite() {
            min[c] = 0.0;
            max[c] = 1.0;
        }
    }
    (min, max)
}

fn domain_from_image(image: &RgbImage) -> LutDomain {
    let (mut min, mut max) = image_range(image);
    for c in 0..3 {
        let span = (max[c] - min[c]).max(1e-3);
        min[c] -= span * 0.10;
        max[c] += span * 0.10;
    }
    LutDomain::linear(min, max)
}

fn input_domain(image: &RgbImage) -> LutDomain {
    let (_, max) = image_range(image);
    let max = max.iter().copied().fold(0.0f32, f32::max).max(1.0) * 1.05;
    LutDomain::Log(Shaper::new(max, 0.01))
}

fn taps_supported(params: &RuntimePhotoParams) -> bool {
    let inject_ok = params
        .taps
        .inject
        .as_deref()
        .is_none_or(|t| t == TAP_RGB_IN || t == TAP_RGB_PRE);
    let collect_ok = params
        .taps
        .collect
        .as_deref()
        .is_none_or(|t| t == TAP_RGB_OUT);
    inject_ok && collect_ok && params.debug.return_film_log_raw != Some(true)
}

fn to_f32(image: &RgbImage) -> Vec<f32> {
    image.data.iter().map(|v| *v as f32).collect()
}

fn to_image(values: Vec<f32>, width: usize, height: usize) -> Result<RgbImage> {
    RgbImage::new(width, height, values.into_iter().map(f64::from).collect())
}

/// Run the full pipeline on the GPU.  Pointwise segments are baked from the
/// CPU reference; spatial and stochastic stages use GPU compute passes.
pub(crate) fn gpu_effects(
    context: &Arc<GpuContext>,
    image: &RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<RgbImage> {
    if !taps_supported(params) {
        return Err(Error::Unsupported(
            "the GPU effects pipeline does not support custom inject/collect taps".to_string(),
        ));
    }
    if params.film_render.halation.boost_ev != 0.0 {
        return Err(Error::Unsupported(
            "the GPU effects pipeline requires halation.boost_ev = 0 because the \
             highlight maximum is a full-frame raw statistic"
                .to_string(),
        ));
    }
    let pointwise = pointwise_params(params);
    let mut simulator = Simulator::new(pointwise.clone())?;
    let preprocessed = simulator.preprocess_owned(image.clone())?;
    let pixel_size_um = simulator.pixel_size_um().unwrap_or(1.0);
    let (width, height) = (preprocessed.width, preprocessed.height);
    let scan_film = params.io.scan_film;

    // Estimate intermediate ranges from a small pointwise preview.  The LUT
    // domains only need to cover the values that actually occur; a margin is
    // added so the full-resolution image is not clipped.
    let preview = resize_for_preview(&preprocessed, 192);
    let log_film_preview = simulator.process_between(&preview, TAP_RGB_PRE, TAP_LOG_E_FILM)?;
    let cmy_film_preview =
        simulator.process_between(&log_film_preview, TAP_LOG_E_FILM, TAP_CMY_FILM)?;

    let size = options.bake.size.clamp(17, 97);
    let lut_a = bake_segment_with(
        &mut simulator,
        TAP_RGB_PRE,
        TAP_LOG_E_FILM,
        input_domain(&preprocessed),
        size,
    )?;
    let lut_b = bake_segment_with(
        &mut simulator,
        TAP_LOG_E_FILM,
        TAP_CMY_FILM,
        domain_from_image(&log_film_preview),
        size,
    )?;

    let (lut_c, lut_d, lut_e, lut_scan) = if scan_film {
        let rgb_preview =
            simulator.process_between(&cmy_film_preview, TAP_CMY_FILM, TAP_RGB_OUT)?;
        let lut_scan = bake_segment_with(
            &mut simulator,
            TAP_CMY_FILM,
            TAP_RGB_OUT,
            domain_from_image(&cmy_film_preview),
            size,
        )?;
        let _ = rgb_preview;
        (None, None, None, Some(lut_scan))
    } else {
        let log_print_preview =
            simulator.process_between(&cmy_film_preview, TAP_CMY_FILM, TAP_LOG_E_PRINT)?;
        let cmy_print_preview =
            simulator.process_between(&log_print_preview, TAP_LOG_E_PRINT, TAP_CMY_PRINT)?;
        let lut_c = bake_segment_with(
            &mut simulator,
            TAP_CMY_FILM,
            TAP_LOG_E_PRINT,
            domain_from_image(&cmy_film_preview),
            size,
        )?;
        let lut_d = bake_segment_with(
            &mut simulator,
            TAP_LOG_E_PRINT,
            TAP_CMY_PRINT,
            domain_from_image(&log_print_preview),
            size,
        )?;
        let lut_e = bake_segment_with(
            &mut simulator,
            TAP_CMY_PRINT,
            TAP_RGB_OUT,
            domain_from_image(&cmy_print_preview),
            size,
        )?;
        (Some(lut_c), Some(lut_d), Some(lut_e), None)
    };

    let mut pipe = GpuPipeline::new(Arc::clone(context), width, height)?;
    pipe.upload(0, &to_f32(&preprocessed))?;
    // The fixed effects need at most 49 operations; each halation bounce adds
    // one two-dispatch blur and one combine. Leave headroom for future passes.
    let graph_capacity = 64usize
        .saturating_add(3usize.saturating_mul(params.film_render.halation.halation_n_bounces));
    let mut graph = ComputeGraph::new(context, graph_capacity)?;

    let mut cur = 0usize;
    let mut nxt = 1usize;
    macro_rules! swap {
        () => {{
            std::mem::swap(&mut cur, &mut nxt);
        }};
    }

    // Camera-side effects.  These are applied to the linear input RGB rather
    // than to the exposed raw buffer; the visual response is the same but the
    // spectral channel scaling is approximated.
    apply_diffusion(
        &mut pipe,
        &mut graph,
        cur,
        nxt,
        &params.camera.diffusion_filter,
        pixel_size_um,
    )?;
    swap!();
    if params.camera.lens_blur_um > 0.0 {
        let sigma = (params.camera.lens_blur_um / pixel_size_um) as f32;
        pipe.record_blur(&mut graph, cur, 2, nxt, [sigma; 3], 3.0)?;
        swap!();
    }
    apply_halation(
        &mut pipe,
        &mut graph,
        cur,
        nxt,
        &params.film_render.halation,
        pixel_size_um,
    )?;
    swap!();

    pipe.record_apply_lut(&mut graph, cur, nxt, &lut_a)?;
    swap!();
    pipe.record_apply_lut(&mut graph, cur, nxt, &lut_b)?;
    swap!();

    apply_coupler_diffusion(
        &mut pipe,
        &mut graph,
        cur,
        nxt,
        &params.film_render.dir_couplers,
        pixel_size_um,
    )?;
    swap!();
    apply_grain(&mut pipe, &mut graph, cur, nxt, params, pixel_size_um, 0)?;
    swap!();

    if scan_film {
        pipe.record_apply_lut(&mut graph, cur, nxt, &lut_scan.unwrap())?;
        swap!();
    } else {
        pipe.record_apply_lut(&mut graph, cur, nxt, &lut_c.unwrap())?;
        swap!();
        apply_diffusion(
            &mut pipe,
            &mut graph,
            cur,
            nxt,
            &params.enlarger.diffusion_filter,
            pixel_size_um,
        )?;
        swap!();
        pipe.record_apply_lut(&mut graph, cur, nxt, &lut_d.unwrap())?;
        swap!();
        pipe.record_apply_lut(&mut graph, cur, nxt, &lut_e.unwrap())?;
        swap!();
        // The CPU path adds glare before the scanner blur/unsharp pass.
        apply_glare(
            &mut pipe,
            &mut graph,
            cur,
            nxt,
            &params.print_render.glare,
            0,
        )?;
        swap!();
    }

    apply_scanner(&mut pipe, &mut graph, cur, nxt, &params.scanner)?;
    swap!();

    graph.finish()?;
    let values = pipe.download(cur)?;
    to_image(values, width, height)
}
