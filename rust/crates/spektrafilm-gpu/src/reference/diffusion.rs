//! Device-only, full-PSF diffusion convolution differential tests.
//!
//! The shader constructs every geometric-lambda exponential component, applies
//! custom group weights/sizes and per-channel warmth redistribution, sum-
//! normalizes the truncated grids, reflect-pads the frame, and performs complete
//! linear convolution with radix-2 Stockham row/column transforms. The host only
//! resolves transport parameters and uploads the frame. A direct discrete GPU
//! convolution is retained as an independent FFT correctness oracle, never as a
//! production substitution. Only final interleaved RGB is read back.
//!
//! Stockham requires power-of-two lengths. Each axis uses
//! `next_power_of_two(padded + kernel - 1)`, exactly the Rust reference's full
//! linear-convolution padding rule; rounding therefore changes workspace only,
//! never taps or truncation. Larger workspaces are rejected before allocation,
//! rather than spilling convolution or image statistics to the CPU.

use super::*;
use spektrafilm::error::{Error, Result};
use spektrafilm::model::diffusion::{
    apply_diffusion_filter_um, diffusion_filter_halo_px, diffusion_filter_scatter,
};
use spektrafilm::params::DiffusionFilterParams;

const DIFFUSION_SHADER: &str = include_str!("diffusion.wgsl");
const DIFFUSION_BINDING_COUNT: usize = 7;
const DIFFUSION_TOLERANCE: f64 = 2e-4;

const OP_SETUP: u32 = 0;
const OP_FFT_ROWS: u32 = 1;
const OP_FFT_COLUMNS: u32 = 2;
const OP_MULTIPLY: u32 = 3;
const OP_CROP: u32 = 4;
const OP_DIRECT: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DiffusionParams {
    image: [u32; 4],
    fft: [u32; 4],
    control: [u32; 4],
    scales: [f32; 4],
    knobs0: [f32; 4],
    knobs1: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DiffusionParams>() == 96);

#[derive(Clone, Copy)]
struct DiffusionPass {
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    transform_psf: bool,
}

fn pass(
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    transform_psf: bool,
) -> DiffusionPass {
    DiffusionPass {
        operation,
        half_span,
        source_side,
        inverse,
        transform_psf,
    }
}

#[derive(Clone, Copy, Debug)]
struct DiffusionPlan {
    family: u32,
    radius: usize,
    scatter: f64,
    fft_width: usize,
    fft_height: usize,
    log_width: u32,
    log_height: u32,
    complex_bytes: u64,
    image_bytes: u64,
    total_bytes: u64,
}

fn family_id(name: &str) -> Option<u32> {
    match name {
        "glimmerglass" => Some(0),
        "black_pro_mist" => Some(1),
        "pro_mist" => Some(2),
        "cinebloom" => Some(3),
        _ => None,
    }
}

impl DiffusionPlan {
    fn new(
        width: usize,
        height: usize,
        p: &DiffusionFilterParams,
        pixel_size_um: f64,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidParameter(
                "diffusion input has zero width or height".to_string(),
            ));
        }
        if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "diffusion pixel size must be finite and positive, got {pixel_size_um}"
            )));
        }
        let family = family_id(&p.filter_family).ok_or_else(|| {
            Error::Unsupported(format!(
                "unknown diffusion family {:?}; full custom family definitions are not accepted by the reflected FFT reference",
                p.filter_family
            ))
        })?;
        let scatter = diffusion_filter_scatter(p.strength, &p.filter_family);
        let radius = diffusion_filter_halo_px(p, pixel_size_um, width, height);
        if radius == 0 || scatter <= 0.0 {
            return Err(Error::InvalidParameter(
                "an inactive diffusion filter must use its exact input bypass".to_string(),
            ));
        }
        let unsupported = || {
            Error::Unsupported(format!(
                "reflected diffusion workspace for {width}x{height}, radius {radius}, exceeds addressable linear-convolution limits"
            ))
        };
        let diameter = radius
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(unsupported)?;
        let padding = radius.checked_mul(2).ok_or_else(unsupported)?;
        let padded_width = width.checked_add(padding).ok_or_else(unsupported)?;
        let padded_height = height.checked_add(padding).ok_or_else(unsupported)?;
        let linear_width = padded_width
            .checked_add(diameter - 1)
            .ok_or_else(unsupported)?;
        let linear_height = padded_height
            .checked_add(diameter - 1)
            .ok_or_else(unsupported)?;
        let fft_width = linear_width
            .checked_next_power_of_two()
            .ok_or_else(unsupported)?;
        let fft_height = linear_height
            .checked_next_power_of_two()
            .ok_or_else(unsupported)?;
        if fft_width > i32::MAX as usize
            || fft_height > i32::MAX as usize
            || padded_width > i32::MAX as usize
            || padded_height > i32::MAX as usize
        {
            return Err(unsupported());
        }
        let fft_samples = fft_width
            .checked_mul(fft_height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(unsupported)?;
        let complex_bytes = (fft_samples as u64)
            .checked_mul(2 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(unsupported)?;
        let image_samples = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(unsupported)?;
        let image_bytes = (image_samples as u64)
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(unsupported)?;
        let total_bytes = complex_bytes
            .checked_mul(4)
            .and_then(|v| v.checked_add(image_bytes.checked_mul(2)?))
            .ok_or_else(unsupported)?;
        let fft_width_u32 = u32::try_from(fft_width).map_err(|_| unsupported())?;
        let fft_height_u32 = u32::try_from(fft_height).map_err(|_| unsupported())?;
        if fft_height_u32.checked_mul(3).is_none() || fft_width_u32.checked_mul(3).is_none() {
            return Err(unsupported());
        }
        Ok(Self {
            family,
            radius,
            scatter,
            fft_width,
            fft_height,
            log_width: fft_width.trailing_zeros(),
            log_height: fft_height.trailing_zeros(),
            complex_bytes,
            image_bytes,
            total_bytes,
        })
    }

    fn validate_memory(self, per_buffer_limit: u64, aggregate_limit: u64) -> Result<Self> {
        if self.complex_bytes > per_buffer_limit || self.total_bytes > aggregate_limit {
            return Err(Error::Unsupported(format!(
                "reflected FFT diffusion needs four {}-byte complex planes and {} bytes total; limits are {} per plane and {} aggregate",
                self.complex_bytes, self.total_bytes, per_buffer_limit, aggregate_limit
            )));
        }
        Ok(self)
    }

    fn shader_params(
        self,
        width: usize,
        height: usize,
        p: &DiffusionFilterParams,
        pixel_size_um: f64,
        pass: DiffusionPass,
    ) -> DiffusionParams {
        DiffusionParams {
            image: [
                width as u32,
                height as u32,
                self.radius as u32,
                pass.operation,
            ],
            fft: [
                self.fft_width as u32,
                self.fft_height as u32,
                pass.half_span,
                pass.source_side,
            ],
            control: [
                u32::from(pass.inverse),
                self.family,
                u32::from(pass.transform_psf),
                0,
            ],
            scales: [
                pixel_size_um as f32,
                p.spatial_scale as f32,
                self.scatter as f32,
                p.halo_warmth as f32,
            ],
            knobs0: [
                p.core_intensity as f32,
                p.halo_intensity as f32,
                p.bloom_intensity as f32,
                p.core_size as f32,
            ],
            knobs1: [p.halo_size as f32, p.bloom_size as f32, 0.0, 0.0],
        }
    }

    fn fft_dispatches(self) -> usize {
        2 * (self.log_width + self.log_height) as usize + 3
    }
}

fn upload_parameters(
    context: &GpuContext,
    value: &DiffusionParams,
) -> Result<std::sync::Arc<GpuBuffer>> {
    let buffer = std::sync::Arc::new(context.buffer(
        std::mem::size_of::<DiffusionParams>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    buffer.write(value)?;
    Ok(buffer)
}

fn complex_buffer(context: &GpuContext, bytes: u64) -> Result<std::sync::Arc<GpuBuffer>> {
    Ok(std::sync::Arc::new(
        context.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?,
    ))
}

struct DiffusionRun {
    samples: Vec<f32>,
    report: crate::graph::ExecutionReport,
    operation_count: usize,
}

fn gpu_diffusion_run(
    context: &GpuContext,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    direct_oracle: bool,
) -> Result<DiffusionRun> {
    let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return Err(Error::InvalidParameter(
            "gpu_diffusion_run requires an active nonzero diffusion request".to_string(),
        ));
    }
    let plan = DiffusionPlan::new(image.width, image.height, p, pixel_size_um)?
        .validate_memory(context.max_band_bytes(), context.max_buffer_size())?;
    let kernel = Kernel::new_conforming(
        context,
        if direct_oracle {
            "reference-diffusion-direct-oracle"
        } else {
            "reference-diffusion-reflected-stockham"
        },
        DIFFUSION_SHADER,
        DIFFUSION_BINDING_COUNT,
    )?;
    let input = std::sync::Arc::new(
        context.buffer(plan.image_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?,
    );
    input.write_raw(&input_values)?;
    let output = complex_buffer(context, plan.image_bytes)?;
    let signal_a = complex_buffer(context, plan.complex_bytes)?;
    let signal_b = complex_buffer(context, plan.complex_bytes)?;
    let psf_a = complex_buffer(context, plan.complex_bytes)?;
    let psf_b = complex_buffer(context, plan.complex_bytes)?;
    let operation_count = if direct_oracle {
        2
    } else {
        plan.fft_dispatches()
    };
    let mut graph = ComputeGraph::new(context, operation_count)?;
    let dispatch = |graph: &mut ComputeGraph,
                    pass: DiffusionPass,
                    dispatch_size: (usize, usize)|
     -> Result<()> {
        let parameters = upload_parameters(
            context,
            &plan.shader_params(image.width, image.height, p, pixel_size_um, pass),
        )?;
        graph.dispatch(
            &kernel,
            &[
                &parameters,
                &input,
                &output,
                &signal_a,
                &signal_b,
                &psf_a,
                &psf_b,
            ],
            dispatch_size.0,
            dispatch_size.1,
        )
    };
    dispatch(&mut graph, pass(OP_SETUP, 0, 0, false, false), (3, 1))?;
    if direct_oracle {
        dispatch(
            &mut graph,
            pass(OP_DIRECT, 0, 0, false, false),
            (image.width, image.height),
        )?;
    } else {
        let mut source_side = 0u32;
        for (operation, stages, dimension, lines) in [
            (OP_FFT_ROWS, plan.log_width, plan.fft_width, plan.fft_height),
            (
                OP_FFT_COLUMNS,
                plan.log_height,
                plan.fft_height,
                plan.fft_width,
            ),
        ] {
            for stage in 0..stages {
                let half_span = (dimension / 2) >> stage;
                dispatch(
                    &mut graph,
                    pass(operation, half_span as u32, source_side, false, true),
                    (dimension / 2, lines * 3),
                )?;
                source_side ^= 1;
            }
        }
        dispatch(
            &mut graph,
            pass(OP_MULTIPLY, 0, source_side, false, false),
            (plan.fft_width, plan.fft_height),
        )?;
        for (operation, stages, dimension, lines) in [
            (OP_FFT_ROWS, plan.log_width, plan.fft_width, plan.fft_height),
            (
                OP_FFT_COLUMNS,
                plan.log_height,
                plan.fft_height,
                plan.fft_width,
            ),
        ] {
            for stage in 0..stages {
                let half_span = (dimension / 2) >> stage;
                dispatch(
                    &mut graph,
                    pass(operation, half_span as u32, source_side, true, false),
                    (dimension / 2, lines * 3),
                )?;
                source_side ^= 1;
            }
        }
        dispatch(
            &mut graph,
            pass(OP_CROP, 0, source_side, true, false),
            (image.width, image.height),
        )?;
    }
    assert_eq!(graph.operation_count(), operation_count);
    let report = graph.finish()?;
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, operation_count);
    assert_eq!(report.dispatches, operation_count);
    assert_eq!(report.copies, 0);
    let mut samples = vec![0.0; image.data.len()];
    output.read_f32(&mut samples)?;
    Ok(DiffusionRun {
        samples,
        report,
        operation_count,
    })
}

fn gpu_diffusion(
    context: &GpuContext,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
) -> Result<Vec<f32>> {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        // Exact short-circuit from the reference; this is transport conversion,
        // not a CPU convolution fallback.
        return Ok(image.data.iter().map(|value| *value as f32).collect());
    }
    if family_id(&p.filter_family).is_none() {
        return Err(Error::Unsupported(format!(
            "unknown diffusion family {:?}; refusing to substitute representative Gaussians",
            p.filter_family
        )));
    }
    Ok(gpu_diffusion_run(context, image, p, pixel_size_um, false)?.samples)
}

fn configured(family: &str, strength: f64) -> DiffusionFilterParams {
    DiffusionFilterParams {
        active: true,
        filter_family: family.to_string(),
        strength,
        spatial_scale: 0.075,
        halo_warmth: 0.0,
        core_intensity: 1.0,
        core_size: 1.0,
        halo_intensity: 1.0,
        halo_size: 1.0,
        bloom_intensity: 1.0,
        bloom_size: 1.0,
    }
}

fn diverse_rgb(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            ((pixel * 43 + 7) % 127) as f64 / 91.0 - 0.08,
            ((pixel * 29 + 19) % 113) as f64 / 137.0 + 0.015,
            ((pixel * 61 + 3) % 109) as f64 / 83.0 - 0.12,
        ]
    })
}

fn assert_diffusion_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: output length");
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "{label}: non-finite GPU output"
    );
    let mut max_abs = 0.0f64;
    let mut worst = 0usize;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > max_abs {
            max_abs = error;
            worst = index;
        }
    }
    eprintln!("{label}: max_abs={max_abs:.9e} at component {worst}");
    assert!(
        max_abs <= DIFFUSION_TOLERANCE,
        "{label}: component {worst}: expected {}, got {}, max_abs={max_abs}",
        expected[worst],
        actual[worst]
    );
}

fn check_cpu(
    context: &GpuContext,
    label: &str,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
) -> Vec<f32> {
    let expected = apply_diffusion_filter_um(image, p, pixel_size_um);
    let actual = gpu_diffusion(context, image, p, pixel_size_um).unwrap();
    assert_diffusion_close(label, &actual, &expected.data);
    actual
}

#[test]
fn diffusion_shader_compiles_as_vulkan_11_spirv() {
    let words =
        crate::context::compile_vulkan_11_conforming(DIFFUSION_SHADER, "reference-diffusion")
            .unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
    assert_eq!((words[1] >> 8) & 0xff, 3);
}

#[test]
fn full_linear_workspace_is_power_of_two_and_oversize_is_explicitly_unsupported() {
    let p = configured("cinebloom", 1.0);
    let plan = DiffusionPlan::new(17, 13, &p, 120.0).unwrap();
    assert!(plan.fft_width.is_power_of_two());
    assert!(plan.fft_height.is_power_of_two());
    assert!(plan.fft_width >= (17 + 2 * plan.radius) + (2 * plan.radius + 1) - 1);
    assert!(plan.fft_height >= (13 + 2 * plan.radius) + (2 * plan.radius + 1) - 1);
    let error = plan.validate_memory(1024, 4096).unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)), "{error}");

    let huge = DiffusionPlan::new(1_000_000, 1_000_000, &p, 1.0).unwrap();
    let error = huge
        .validate_memory(64 * 1024 * 1024, 512 * 1024 * 1024)
        .unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)), "{error}");
    let mut unknown = p;
    unknown.filter_family = "full_custom_unregistered".to_string();
    assert!(matches!(
        DiffusionPlan::new(17, 13, &unknown, 120.0),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn stockham_fft_matches_direct_convolution_and_cpu_for_custom_warm_rgb() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping diffusion FFT oracle test");
        return;
    };
    let image = diverse_rgb(19, 15);
    let mut p = configured("pro_mist", 0.375);
    p.spatial_scale = 0.10125;
    p.halo_warmth = 1.85;
    p.core_intensity = 0.35;
    p.halo_intensity = 2.1;
    p.bloom_intensity = 0.7;
    p.core_size = 0.55;
    p.halo_size = 1.7;
    p.bloom_size = 0.035;
    let expected = apply_diffusion_filter_um(&image, &p, 240.0);
    let fft = gpu_diffusion_run(&context, &image, &p, 240.0, false).unwrap();
    let direct = gpu_diffusion_run(&context, &image, &p, 240.0, true).unwrap();
    assert_diffusion_close(
        "custom pro_mist direct versus CPU",
        &direct.samples,
        &expected.data,
    );
    assert_diffusion_close(
        "custom pro_mist FFT versus CPU",
        &fft.samples,
        &expected.data,
    );
    let direct_f64: Vec<f64> = direct.samples.iter().map(|value| *value as f64).collect();
    assert_diffusion_close(
        "Stockham versus direct discrete convolution",
        &fft.samples,
        &direct_f64,
    );
    assert_eq!(fft.report.frame_submissions, 1);
    assert_eq!(fft.report.copies, 0);
    assert_eq!(direct.operation_count, 2);
    assert!(fft.operation_count > direct.operation_count);
}

#[test]
fn centre_border_and_corner_impulses_match_reflection_and_crop() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping diffusion impulse test");
        return;
    };
    for (label, x, y, rgb, family) in [
        ("centre", 8, 6, [1.0, 0.45, 0.12], "black_pro_mist"),
        ("top-left border", 0, 0, [0.18, 1.0, 0.63], "pro_mist"),
        (
            "bottom-right border",
            16,
            12,
            [0.75, 0.08, 1.2],
            "cinebloom",
        ),
    ] {
        let mut image = RgbImage::zeros(17, 13);
        image.set_pixel(x, y, rgb);
        check_cpu(&context, label, &image, &configured(family, 0.7), 190.0);
    }
}

#[test]
fn noncapped_eight_lambda_truncation_matches_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping diffusion truncation test");
        return;
    };
    let image = diverse_rgb(25, 21);
    let mut p = configured("cinebloom", 0.85);
    p.spatial_scale = 0.3;
    p.halo_warmth = -0.4;
    // 2500 um * 0.3 / 1000 um * 8 = 6 px, below the 9 px image cap.
    assert_eq!(DiffusionPlan::new(25, 21, &p, 1000.0).unwrap().radius, 6);
    check_cpu(
        &context,
        "noncapped radius = ceil(8 * outer bloom lambda)",
        &image,
        &p,
        1000.0,
    );
}

#[test]
fn every_family_and_strength_interpolation_is_distinct_and_matches_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping diffusion family test");
        return;
    };
    let mut impulse = RgbImage::zeros(21, 17);
    impulse.set_pixel(10, 8, [0.9, 0.7, 1.1]);
    let mut family_outputs = Vec::new();
    for (family, strength) in [
        ("glimmerglass", 0.09),
        ("black_pro_mist", 0.375),
        ("pro_mist", 1.25),
        ("cinebloom", 3.0),
    ] {
        let mut params = configured(family, strength);
        params.spatial_scale = 4.0;
        let actual = check_cpu(&context, family, &impulse, &params, 220.0);
        for previous in &family_outputs {
            let difference = actual
                .iter()
                .zip(previous)
                .map(|(a, b): (&f32, &f32)| (*a - *b).abs())
                .fold(0.0f32, f32::max);
            assert!(difference > 1e-6, "{family}: families are not distinct");
        }
        family_outputs.push(actual);
    }
}

#[test]
fn zero_total_fallback_all_custom_knobs_flat_energy_and_zero_active_match_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping diffusion custom/fallback test");
        return;
    };
    let image = diverse_rgb(17, 15);
    let mut fallback = configured("cinebloom", 1.0);
    fallback.core_intensity = 0.0;
    fallback.halo_intensity = -2.0;
    fallback.bloom_intensity = 0.0;
    fallback.core_size = 0.000001;
    fallback.halo_size = 0.4;
    fallback.bloom_size = 0.025;
    fallback.halo_warmth = -2.7;
    check_cpu(
        &context,
        "zero-total intensity retains family weights and applies sizes",
        &image,
        &fallback,
        260.0,
    );

    let mut custom = configured("glimmerglass", 2.0);
    custom.core_intensity = 3.0;
    custom.halo_intensity = 0.0;
    custom.bloom_intensity = 0.25;
    custom.core_size = 0.45;
    custom.halo_size = 2.5;
    custom.bloom_size = 0.01;
    custom.halo_warmth = 1.3;
    check_cpu(
        &context,
        "zero-active halo and independent custom knobs",
        &image,
        &custom,
        210.0,
    );

    let flat = RgbImage::filled(15, 13, [0.184, 0.37, 0.82]);
    check_cpu(
        &context,
        "normalized per-channel flat-field energy",
        &flat,
        &configured("black_pro_mist", 1.0),
        190.0,
    );

    for (label, p) in [
        ("inactive", DiffusionFilterParams::default()),
        ("zero strength", {
            let mut p = configured("cinebloom", 1.0);
            p.strength = 0.0;
            p
        }),
        ("zero spatial scale", {
            let mut p = configured("cinebloom", 1.0);
            p.spatial_scale = 0.0;
            p
        }),
    ] {
        let actual = gpu_diffusion(&context, &image, &p, 200.0).unwrap();
        for (actual, expected) in actual.iter().zip(&image.data) {
            assert_eq!(
                *actual, *expected as f32,
                "{label}: bypass changed a sample"
            );
        }
    }
}
