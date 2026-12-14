//! Device-resident highlight boost, exact halation and DIR reference slices.
//!
//! Spatial convolutions use the completed `filters.wgsl` implementation
//! verbatim: normalized FIR below sigma 3, Young-van Vliet otherwise, and the
//! literal three-Gaussian exponential fit. Each public test run records one
//! `ComputeGraph`, submits once and downloads only its final image. The sole
//! statistic capture is the explicitly test-only post-submit highlight maximum.
//! CPU reference functions are evaluated solely as differential oracles.

use super::*;

use std::sync::Arc;

use spektrafilm::model::diffusion::{apply_halation_um, boost_highlights_with_max};
use spektrafilm::{DirCouplersParams, HalationParams};

const FILTER_SHADER: &str = include_str!("filters.wgsl");
const BOOST_SHADER: &str = include_str!("halation_boost.wgsl");
const COMPOSE_SHADER: &str = include_str!("halation_compose.wgsl");
const DIR_SHADER: &str = include_str!("halation_dir.wgsl");

const FILTER_COEFFICIENT_BYTES: u64 = 4096;
const TOLERANCE: f64 = 2e-4;

const OP_SETUP: u32 = 0;
const OP_FIR_VERTICAL: u32 = 1;
const OP_FIR_HORIZONTAL: u32 = 2;
const OP_IIR_HORIZONTAL: u32 = 3;
const OP_IIR_VERTICAL: u32 = 4;
const OP_EXPONENTIAL_ACCUMULATE: u32 = 5;

const OP_COPY: u32 = 0;
const OP_SCATTER: u32 = 1;
const OP_ACCUMULATE_BOUNCE: u32 = 2;
const OP_FINAL_HALATION: u32 = 3;

const OP_DIR_COPY: u32 = 0;
const OP_DIR_CURVE_MAXIMA: u32 = 1;
const OP_DIR_BUILD_CURVES: u32 = 2;
const OP_DIR_INITIAL_PROJECT: u32 = 3;
const OP_DIR_REDEVELOP: u32 = 4;
const DIR_POSITIVE: u32 = 1;
const DIR_DIFFUSION: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HalationFilterParams {
    width: u32,
    height: u32,
    operation: u32,
    component: u32,
    sigma: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<HalationFilterParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct BoostParams {
    width: u32,
    height: u32,
    operation: u32,
    _padding: u32,
    controls: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<BoostParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ComposeParams {
    width: u32,
    height: u32,
    operation: u32,
    bounce_index: u32,
    scatter_amount: f32,
    bounce_decay: f32,
    bounce_count: u32,
    flags: u32,
    scatter_tail_weight: [f32; 4],
    halation_strength: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ComposeParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DirParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    matrix_donor: [[f32; 4]; 3],
    diffusion: [f32; 4],
    curve: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DirParams>() == 112);

fn zero_frame(context: &GpuContext, samples: usize) -> Arc<GpuBuffer> {
    storage(context, &vec![0.0; samples])
}

fn filter_coefficients(context: &GpuContext) -> Arc<GpuBuffer> {
    Arc::new(
        context
            .buffer(
                FILTER_COEFFICIENT_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    )
}

struct FilterPass<'a> {
    context: &'a GpuContext,
    kernel: &'a Kernel,
    width: usize,
    height: usize,
    source: &'a Arc<GpuBuffer>,
    scratch: &'a Arc<GpuBuffer>,
    destination: &'a Arc<GpuBuffer>,
    coefficients: &'a Arc<GpuBuffer>,
    accumulator: &'a Arc<GpuBuffer>,
    /// DIR (#57) is deferred and keeps its pre-#53 FIR/IIR selection; halation
    /// tests stay on the continuous area-integrated FIR.
    legacy: bool,
}

impl FilterPass<'_> {
    fn dispatch(
        &self,
        graph: &mut ComputeGraph,
        operation: u32,
        component: u32,
        sigma: [f64; 3],
        dispatch_size: (usize, usize),
    ) {
        let parameters = params(
            self.context,
            &HalationFilterParams {
                width: self.width as u32,
                height: self.height as u32,
                operation,
                component,
                sigma: [
                    sigma[0] as f32,
                    sigma[1] as f32,
                    sigma[2] as f32,
                    if self.legacy { -3.0 } else { 3.0 },
                ],
            },
        );
        graph
            .dispatch(
                self.kernel,
                &[
                    &parameters,
                    self.source,
                    self.scratch,
                    self.destination,
                    self.coefficients,
                    self.accumulator,
                ],
                dispatch_size.0,
                dispatch_size.1,
            )
            .unwrap();
    }

    fn gaussian(&self, graph: &mut ComputeGraph, sigma: [f64; 3], component: u32) {
        let mut dispatches = vec![
            (OP_SETUP, (3, 1)),
            (OP_FIR_VERTICAL, (self.width, self.height)),
            (OP_FIR_HORIZONTAL, (self.width, self.height)),
        ];
        if self.legacy {
            dispatches.push((OP_IIR_HORIZONTAL, (1, self.height)));
            dispatches.push((OP_IIR_VERTICAL, (self.width, 1)));
        }
        for (operation, dispatch_size) in dispatches {
            self.dispatch(graph, operation, component, sigma, dispatch_size);
        }
    }

    fn exponential(&self, graph: &mut ComputeGraph, decay: [f64; 3]) {
        for component in 0..3 {
            self.gaussian(graph, decay, component);
            self.dispatch(
                graph,
                OP_EXPONENTIAL_ACCUMULATE,
                component,
                decay,
                (self.width, self.height),
            );
        }
    }
}

fn compose_parameters(
    width: usize,
    height: usize,
    operation: u32,
    bounce: usize,
    halation: &HalationParams,
    total_strength: [f64; 3],
) -> ComposeParams {
    ComposeParams {
        width: width as u32,
        height: height as u32,
        operation,
        bounce_index: bounce as u32,
        scatter_amount: halation.scatter_amount as f32,
        bounce_decay: halation.halation_bounce_decay as f32,
        bounce_count: halation.halation_n_bounces as u32,
        flags: u32::from(halation.halation_renormalize),
        scatter_tail_weight: [
            halation.scatter_tail_weight[0] as f32,
            halation.scatter_tail_weight[1] as f32,
            halation.scatter_tail_weight[2] as f32,
            0.0,
        ],
        halation_strength: [
            total_strength[0] as f32,
            total_strength[1] as f32,
            total_strength[2] as f32,
            0.0,
        ],
    }
}

fn finish_image(
    graph: ComputeGraph,
    output: &GpuBuffer,
    samples: usize,
) -> (Vec<f32>, crate::graph::ExecutionReport) {
    let expected_operations = graph.operation_count();
    let report = graph.finish().unwrap();
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, expected_operations);
    assert_eq!(report.dispatches, expected_operations);
    assert_eq!(report.copies, 0);
    let mut image = vec![0.0; samples];
    output.read_f32(&mut image).unwrap();
    (image, report)
}

#[allow(clippy::too_many_arguments)]
fn gpu_boost(
    context: &GpuContext,
    kernel: &Kernel,
    image: &RgbImage,
    boost_ev: f64,
    boost_range: f64,
    protect_ev: f64,
    midgray: f64,
    capture_max_for_test: bool,
) -> (Vec<f32>, Option<f32>, crate::graph::ExecutionReport) {
    let samples = image.data.len();
    let values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    let raw = storage(context, &values);
    let boosted = zero_frame(context, samples);
    let state = storage(context, &[0.0; 8]);
    let mut graph = ComputeGraph::new(context, 2).unwrap();
    for (operation, dispatch) in [(0u32, (1, 1)), (1, (image.width, image.height))] {
        let parameters = params(
            context,
            &BoostParams {
                width: image.width as u32,
                height: image.height as u32,
                operation,
                _padding: 0,
                controls: [
                    boost_ev as f32,
                    boost_range as f32,
                    protect_ev as f32,
                    midgray as f32,
                ],
            },
        );
        graph
            .dispatch(
                kernel,
                &[&parameters, &raw, &boosted, &state],
                dispatch.0,
                dispatch.1,
            )
            .unwrap();
    }
    let (image, report) = finish_image(graph, &boosted, samples);
    let maximum = if capture_max_for_test {
        // Test-only capture: this is after submission and final image readback,
        // never a host scalar round-trip used to configure the boost pass.
        let mut state_values = [0.0f32; 8];
        state.read_f32(&mut state_values).unwrap();
        Some(state_values[0])
    } else {
        None
    };
    (image, maximum, report)
}

fn gpu_halation(
    context: &GpuContext,
    filter_kernel: &Kernel,
    compose_kernel: &Kernel,
    image: &RgbImage,
    halation: &HalationParams,
    pixel_size_um: f64,
) -> (Vec<f32>, crate::graph::ExecutionReport) {
    let samples = image.data.len();
    let values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    let raw = storage(context, &values);
    let scratch = zero_frame(context, samples);
    let core = zero_frame(context, samples);
    let tail_temporary = zero_frame(context, samples);
    let tail = zero_frame(context, samples);
    let scattered = zero_frame(context, samples);
    let bounce_blur = zero_frame(context, samples);
    let bounce_accumulator = zero_frame(context, samples);
    let output = zero_frame(context, samples);
    let coefficients = filter_coefficients(context);
    let total_strength = halation
        .halation_strength
        .map(|value| value * halation.halation_amount);
    let bounce_count = halation.halation_n_bounces;
    let mut graph = ComputeGraph::new(context, 32 + 6 * bounce_count).unwrap();

    let compose = |graph: &mut ComputeGraph,
                   operation: u32,
                   bounce: usize,
                   base: &Arc<GpuBuffer>,
                   first: &Arc<GpuBuffer>,
                   second: &Arc<GpuBuffer>,
                   destination: &Arc<GpuBuffer>| {
        let parameters = params(
            context,
            &compose_parameters(
                image.width,
                image.height,
                operation,
                bounce,
                halation,
                total_strength,
            ),
        );
        graph
            .dispatch(
                compose_kernel,
                &[&parameters, base, first, second, destination],
                image.width,
                image.height,
            )
            .unwrap();
    };

    if !halation.active {
        compose(&mut graph, OP_COPY, 0, &raw, &core, &tail, &output);
        return finish_image(graph, &output, samples);
    }

    let scatter_core = halation
        .scatter_core_um
        .map(|value| value * halation.scatter_spatial_scale / pixel_size_um);
    let scatter_tail = halation
        .scatter_tail_um
        .map(|value| value * halation.scatter_spatial_scale / pixel_size_um);
    let scatter_active = halation.scatter_amount > 0.0
        && (scatter_core.iter().any(|value| *value > 0.0)
            || scatter_tail.iter().any(|value| *value > 0.0));
    if scatter_active {
        FilterPass {
            context,
            kernel: filter_kernel,
            width: image.width,
            height: image.height,
            source: &raw,
            scratch: &scratch,
            destination: &core,
            coefficients: &coefficients,
            accumulator: &tail,
            legacy: false,
        }
        .gaussian(&mut graph, scatter_core.map(|value| value.max(1e-6)), 3);
        FilterPass {
            context,
            kernel: filter_kernel,
            width: image.width,
            height: image.height,
            source: &raw,
            scratch: &scratch,
            destination: &tail_temporary,
            coefficients: &coefficients,
            accumulator: &tail,
            legacy: false,
        }
        .exponential(&mut graph, scatter_tail.map(|value| value.max(1e-6)));
        compose(&mut graph, OP_SCATTER, 0, &raw, &core, &tail, &scattered);
    }
    let scattered_source = if scatter_active { &scattered } else { &raw };

    let first_sigma = halation
        .halation_first_sigma_um
        .map(|value| value * halation.halation_spatial_scale / pixel_size_um);
    let halation_active = bounce_count >= 1
        && total_strength.iter().any(|value| *value > 0.0)
        && first_sigma.iter().any(|value| *value > 0.0);
    if halation_active {
        for bounce in 1..=bounce_count {
            let width_scale = (bounce as f64).sqrt();
            FilterPass {
                context,
                kernel: filter_kernel,
                width: image.width,
                height: image.height,
                source: scattered_source,
                scratch: &scratch,
                destination: &bounce_blur,
                coefficients: &coefficients,
                accumulator: &tail,
                legacy: false,
            }
            .gaussian(
                &mut graph,
                first_sigma.map(|value| (value * width_scale).max(1e-6)),
                3,
            );
            compose(
                &mut graph,
                OP_ACCUMULATE_BOUNCE,
                bounce,
                scattered_source,
                &bounce_blur,
                &bounce_accumulator,
                &bounce_accumulator,
            );
        }
        compose(
            &mut graph,
            OP_FINAL_HALATION,
            0,
            scattered_source,
            &bounce_blur,
            &bounce_accumulator,
            &output,
        );
    } else {
        compose(
            &mut graph,
            OP_COPY,
            0,
            scattered_source,
            &core,
            &tail,
            &output,
        );
    }
    finish_image(graph, &output, samples)
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn gpu_dir(
    context: &GpuContext,
    filter_kernel: &Kernel,
    dir_kernel: &Kernel,
    log_image: &RgbImage,
    pixel_size_um: f64,
    log_exposure: &[f64],
    density_curves: &[Vec<f64>],
    couplers: &DirCouplersParams,
    profile_type: &str,
    gamma: f64,
) -> (Vec<f32>, crate::graph::ExecutionReport) {
    let samples = log_image.data.len();
    let point_count = log_exposure.len();
    let mut axes = Vec::with_capacity(point_count * 3);
    let mut curves = Vec::with_capacity(point_count * 3);
    for channel in 0..3 {
        for (row, exposure) in log_exposure.iter().enumerate() {
            axes.push((exposure / gamma) as f32);
            curves.push(density_curves[row][channel] as f32);
        }
    }
    let axes = storage(context, &axes);
    let curves = storage(context, &curves);
    let pre_dir_curves = zero_frame(context, point_count * 3 + 4);
    let initial = zero_frame(context, samples);
    let correction = zero_frame(context, samples);
    let gaussian = zero_frame(context, samples);
    let exponential = zero_frame(context, samples);
    let output = zero_frame(context, samples);
    let scratch = zero_frame(context, samples);
    let coefficients = filter_coefficients(context);

    let mut matrix = compute_dir_couplers_matrix(couplers);
    for row in &mut matrix {
        for value in row {
            *value *= couplers.amount;
        }
    }
    let (diffusion, tail) = if couplers.diffusion_size_um > 0.0 {
        (
            couplers.diffusion_size_um / pixel_size_um,
            couplers.diffusion_tail_um / pixel_size_um,
        )
    } else {
        (0.0, 0.0)
    };
    let flags = if profile_type == "positive" {
        DIR_POSITIVE
    } else {
        0
    } | if diffusion > 0.0 { DIR_DIFFUSION } else { 0 };

    // The inactive reference is an identity on its initial-density argument.
    // Supplying that argument lets the strict no-op test avoid conflating
    // identity semantics with f32 initial-curve interpolation.
    let input_values: Vec<f32> = if couplers.active {
        log_image.data.iter().map(|value| *value as f32).collect()
    } else {
        interpolate_exposure_to_density(log_image, density_curves, log_exposure, [gamma; 3])
            .data
            .iter()
            .map(|value| *value as f32)
            .collect()
    };
    let input = storage(context, &input_values);
    let mut graph = ComputeGraph::new(context, 32).unwrap();
    let dispatch_dir = |graph: &mut ComputeGraph, operation: u32, dispatch_size: (usize, usize)| {
        let parameters = params(
            context,
            &DirParams {
                width: log_image.width as u32,
                height: log_image.height as u32,
                point_count: point_count as u32,
                operation,
                flags,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                matrix_donor: matrix.map(|row| [row[0] as f32, row[1] as f32, row[2] as f32, 0.0]),
                diffusion: [
                    diffusion as f32,
                    tail as f32,
                    couplers.diffusion_tail_weight as f32,
                    // This is the literal zero supplied by
                    // apply_density_correction_dir_couplers's active caller.
                    0.0,
                ],
                curve: [(1.0 / gamma) as f32, 0.0, 0.0, 0.0],
            },
        );
        graph
            .dispatch(
                dir_kernel,
                &[
                    &parameters,
                    &input,
                    &axes,
                    &curves,
                    &pre_dir_curves,
                    &initial,
                    &correction,
                    &gaussian,
                    &exponential,
                    &output,
                ],
                dispatch_size.0,
                dispatch_size.1,
            )
            .unwrap();
    };

    if !couplers.active {
        dispatch_dir(&mut graph, OP_DIR_COPY, (log_image.width, log_image.height));
        return finish_image(graph, &output, samples);
    }

    dispatch_dir(&mut graph, OP_DIR_CURVE_MAXIMA, (1, 1));
    dispatch_dir(&mut graph, OP_DIR_BUILD_CURVES, (point_count, 3));
    dispatch_dir(
        &mut graph,
        OP_DIR_INITIAL_PROJECT,
        (log_image.width, log_image.height),
    );
    if diffusion > 0.0 {
        FilterPass {
            context,
            kernel: filter_kernel,
            width: log_image.width,
            height: log_image.height,
            source: &correction,
            scratch: &scratch,
            destination: &gaussian,
            coefficients: &coefficients,
            accumulator: &exponential,
            legacy: true,
        }
        .gaussian(&mut graph, [diffusion; 3], 3);
        FilterPass {
            context,
            kernel: filter_kernel,
            width: log_image.width,
            height: log_image.height,
            source: &correction,
            scratch: &scratch,
            // Initial density is dead after projection; reuse it as the tail
            // component destination while retaining the separate Gaussian.
            destination: &initial,
            coefficients: &coefficients,
            accumulator: &exponential,
            legacy: true,
        }
        .exponential(&mut graph, [tail; 3]);
    }
    dispatch_dir(
        &mut graph,
        OP_DIR_REDEVELOP,
        (log_image.width, log_image.height),
    );
    finish_image(graph, &output, samples)
}

fn target_rgb(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        let quantize = |value: f64| (value as f32) as f64;
        [
            quantize(((pixel * 37 + 11) % 113) as f64 / 83.0),
            quantize(((pixel * 53 + 7) % 107) as f64 / 97.0 + 0.015),
            quantize(((pixel * 29 + 19) % 109) as f64 / 101.0 + 0.03),
        ]
    })
}

fn target_log_rgb(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        (0..3)
            .map(|channel| {
                let index = pixel * 3 + channel;
                (-3.45 + (index % 73) as f64 * 0.082 + channel as f64 * 0.015625) as f32 as f64
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    })
}

fn max_error(label: &str, actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: output length");
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "{label}: non-finite output"
    );
    let mut maximum = 0.0f64;
    let mut worst = 0usize;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > maximum {
            maximum = error;
            worst = index;
        }
    }
    eprintln!("{label}: max_abs={maximum:.9e} at sample {worst}");
    maximum
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) {
    let maximum = max_error(label, actual, expected);
    assert!(
        maximum <= TOLERANCE,
        "{label}: expected {}, got {}, max_abs={maximum}",
        expected[0],
        actual[0]
    );
}

fn normalized_stock_curves(photo: &spektrafilm::RuntimePhotoParams) -> Vec<Vec<f64>> {
    let mut minima = [f64::INFINITY; 3];
    for row in &photo.film.data.density_curves {
        for channel in 0..3 {
            minima[channel] = minima[channel].min(row[channel]);
        }
    }
    photo
        .film
        .data
        .density_curves
        .iter()
        .map(|row| {
            (0..3)
                .map(|channel| row[channel] - minima[channel])
                .collect()
        })
        .collect()
}

#[test]
fn halation_shaders_compile_as_vulkan_11_spirv() {
    for (label, shader) in [
        ("reference-halation-boost", BOOST_SHADER),
        ("reference-halation-compose", COMPOSE_SHADER),
        ("reference-halation-dir", DIR_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(shader, label).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn raw_highlight_boost_uses_device_max_and_matches_curve_special_cases() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping highlight boost test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-halation-boost", BOOST_SHADER, 4).unwrap();
    let image = target_rgb(8, 5);
    for (label, boost_ev, range, protect) in [
        ("raw boost", 0.8, 0.3, 0.25),
        ("zero boost strict identity", 0.0, 0.3, 0.25),
        ("threshold at max strict identity", 1.1, 0.45, 20.0),
        ("wide exponential reconstruction", 0.45, 0.75, -2.0),
    ] {
        let expected = boost_highlights_with_max(&image, boost_ev, range, protect, 0.184, None);
        let (actual, maximum, report) = gpu_boost(
            &context, &kernel, &image, boost_ev, range, protect, 0.184, true,
        );
        let raw_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let expected_max = raw_values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(maximum, Some(expected_max), "{label}: device maximum");
        assert_eq!(report.dispatches, 2);
        assert_close(label, &actual, &expected.data);
        if boost_ev == 0.0 || protect == 20.0 {
            assert_eq!(actual, raw_values, "{label}: bitwise identity");
        }
    }

    let zeros = RgbImage::zeros(3, 2);
    let expected = boost_highlights_with_max(&zeros, 1.0, 0.3, 0.0, 0.184, None);
    let (actual, maximum, _) = gpu_boost(&context, &kernel, &zeros, 1.0, 0.3, 0.0, 0.184, true);
    assert_eq!(maximum, Some(0.0));
    assert_eq!(actual, vec![0.0; zeros.data.len()]);
    assert_close("zero raw maximum", &actual, &expected.data);
}

#[test]
fn exact_scatter_core_and_exponential_tail_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping halation scatter test");
        return;
    };
    let filters =
        Kernel::new_conforming(&context, "reference-halation-filters", FILTER_SHADER, 6).unwrap();
    let compose =
        Kernel::new_conforming(&context, "reference-halation-compose", COMPOSE_SHADER, 5).unwrap();
    for (label, pixel_size) in [("mixed FIR/YVV scatter", 1.0), ("scaled scatter", 1.75)] {
        let image = target_rgb(11, 7);
        let halation = HalationParams {
            scatter_amount: 0.65,
            scatter_spatial_scale: 1.2,
            scatter_core_um: [0.5, 2.5, 3.5],
            scatter_tail_um: [0.75, 1.8, 4.5],
            scatter_tail_weight: [0.1, 0.55, 0.9],
            halation_n_bounces: 0,
            halation_strength: [0.0; 3],
            ..HalationParams::default()
        };
        let expected = apply_halation_um(&image, &halation, pixel_size);
        let (actual, report) =
            gpu_halation(&context, &filters, &compose, &image, &halation, pixel_size);
        assert_eq!(report.dispatches, 17);
        assert_close(label, &actual, &expected.data);
    }
}

#[test]
fn multi_bounce_is_same_source_normalized_decay_with_both_renormalization_modes() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping multi-bounce test");
        return;
    };
    let filters =
        Kernel::new_conforming(&context, "reference-halation-filters", FILTER_SHADER, 6).unwrap();
    let compose =
        Kernel::new_conforming(&context, "reference-halation-compose", COMPOSE_SHADER, 5).unwrap();
    let image = target_rgb(9, 7);
    for (label, bounces, decay, renormalize, scatter) in [
        ("zero bounces", 0, 0.5, false, false),
        ("one bounce", 1, 0.5, false, true),
        ("three bounces no renormalization", 3, 0.55, false, true),
        ("four bounces renormalized", 4, 0.4, true, true),
        ("zero rho normalized first bounce", 3, 0.0, true, false),
    ] {
        let halation = HalationParams {
            scatter_amount: if scatter { 0.35 } else { 0.0 },
            scatter_core_um: [0.5, 2.5, 3.25],
            scatter_tail_um: [0.8, 2.0, 5.0],
            scatter_tail_weight: [0.2, 0.6, 0.85],
            halation_strength: [0.3, 0.05, 0.0],
            halation_amount: 0.8,
            halation_first_sigma_um: [2.5, 3.0, 0.5],
            halation_n_bounces: bounces,
            halation_bounce_decay: decay,
            halation_renormalize: renormalize,
            ..HalationParams::default()
        };
        let expected = apply_halation_um(&image, &halation, 1.0);
        let (actual, report) = gpu_halation(&context, &filters, &compose, &image, &halation, 1.0);
        assert_eq!(report.frame_submissions, 1);
        assert_close(label, &actual, &expected.data);
    }

    let inactive = HalationParams {
        active: false,
        ..HalationParams::default()
    };
    let expected = apply_halation_um(&image, &inactive, 1.0);
    let (actual, report) = gpu_halation(&context, &filters, &compose, &image, &inactive, 1.0);
    assert_eq!(report.dispatches, 1);
    assert_eq!(
        actual,
        image
            .data
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>()
    );
    eprintln!("inactive halation: bitwise identity, one dispatch");
    assert_eq!(expected.data, image.data);
}

#[test]
fn dir_matches_negative_positive_stock_curves_diffusion_amount_and_strict_noop() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping DIR test");
        return;
    };
    let filters =
        Kernel::new_conforming(&context, "reference-halation-filters", FILTER_SHADER, 6).unwrap();
    let dir = Kernel::new_conforming(&context, "reference-halation-dir", DIR_SHADER, 10).unwrap();
    let log_image = target_log_rgb(7, 4);
    for (label, stock, amount, diffusion_um, tail_um, tail_weight) in [
        (
            "negative FIR/exponential DIR",
            "kodak_portra_400",
            0.75,
            10.0,
            30.0,
            0.2,
        ),
        (
            "negative YVV/exponential DIR",
            "kodak_portra_400",
            1.15,
            12.0,
            32.0,
            0.1,
        ),
        (
            "negative pointwise DIR",
            "kodak_portra_400",
            1.0,
            0.0,
            0.0,
            0.0,
        ),
        (
            "positive FIR/exponential DIR",
            "fujifilm_velvia_100",
            0.65,
            10.0,
            30.0,
            0.2,
        ),
        (
            "positive pointwise DIR",
            "fujifilm_velvia_100",
            1.1,
            0.0,
            0.0,
            0.0,
        ),
        (
            "positive zero amount",
            "fujifilm_velvia_100",
            0.0,
            10.0,
            30.0,
            0.2,
        ),
    ] {
        let photo = init_params(stock, "kodak_portra_endura").unwrap();
        let normalized = normalized_stock_curves(&photo);
        let mut couplers = photo.film_render.dir_couplers.clone();
        couplers.active = true;
        couplers.amount = amount;
        couplers.diffusion_size_um = diffusion_um;
        couplers.diffusion_tail_um = tail_um;
        couplers.diffusion_tail_weight = tail_weight;
        let pixel_size_um = 4.0;
        let gamma = photo.film_render.density_curve_gamma;
        let initial = interpolate_exposure_to_density(
            &log_image,
            &normalized,
            &photo.film.data.log_exposure,
            [gamma; 3],
        );
        let expected = apply_density_correction_dir_couplers(
            &initial,
            &log_image,
            pixel_size_um,
            &photo.film.data.log_exposure,
            &normalized,
            &couplers,
            &photo.film.info.kind,
            gamma,
        );
        let (actual, report) = gpu_dir(
            &context,
            &filters,
            &dir,
            &log_image,
            pixel_size_um,
            &photo.film.data.log_exposure,
            &normalized,
            &couplers,
            &photo.film.info.kind,
            gamma,
        );
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.dispatches, if diffusion_um > 0.0 { 27 } else { 4 });
        assert_close(label, &actual, &expected.data);
    }

    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let normalized = normalized_stock_curves(&photo);
    let mut inactive = photo.film_render.dir_couplers.clone();
    inactive.active = false;
    let gamma = photo.film_render.density_curve_gamma;
    let initial = interpolate_exposure_to_density(
        &log_image,
        &normalized,
        &photo.film.data.log_exposure,
        [gamma; 3],
    );
    let expected = apply_density_correction_dir_couplers(
        &initial,
        &log_image,
        4.0,
        &photo.film.data.log_exposure,
        &normalized,
        &inactive,
        &photo.film.info.kind,
        gamma,
    );
    let (actual, report) = gpu_dir(
        &context,
        &filters,
        &dir,
        &log_image,
        4.0,
        &photo.film.data.log_exposure,
        &normalized,
        &inactive,
        &photo.film.info.kind,
        gamma,
    );
    let initial_f32: Vec<f32> = initial.data.iter().map(|value| *value as f32).collect();
    assert_eq!(report.dispatches, 1);
    assert_eq!(actual, initial_f32, "inactive DIR must be bitwise identity");
    assert_eq!(expected.data, initial.data);
    eprintln!("inactive DIR: bitwise identity, one dispatch");
}
