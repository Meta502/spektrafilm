//! Device-only differential tests for the literal reference spatial filters.
//!
//! Small sigmas use normalized FIR taps in vertical-then-horizontal order;
//! large sigmas use Young-van Vliet forward/backward recurrences in
//! horizontal-then-vertical order, using the reference's standard `truncate=3`.
//! A setup dispatch creates all coefficients. Filtering and the three-component
//! exponential mixture each finish in one
//! `ComputeGraph`, with only the final image read back.
//!
//! Each recursive row/column is intentionally serial within one invocation.
//! This is a correctness baseline, not a claim that dependent workgroup-wide
//! recurrences are fast. No production filtering API or effects approximation
//! is replaced here.

use super::*;
use spektrafilm::util::fast_gaussian_filter::{fast_exponential_filter, fast_gaussian_filter};

const FILTER_SHADER: &str = include_str!("filters.wgsl");
const FILTER_COEFFICIENT_BYTES: u64 = 320;
const FILTER_TOLERANCE: f64 = 2e-4;

const OP_SETUP: u32 = 0;
const OP_FIR_VERTICAL: u32 = 1;
const OP_FIR_HORIZONTAL: u32 = 2;
const OP_IIR_HORIZONTAL: u32 = 3;
const OP_IIR_VERTICAL: u32 = 4;
const OP_ACCUMULATE: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct FilterParams {
    width: u32,
    height: u32,
    operation: u32,
    component: u32,
    sigma: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FilterParams>() == 32);

struct FilterBuffers {
    input: std::sync::Arc<GpuBuffer>,
    scratch: std::sync::Arc<GpuBuffer>,
    destination: std::sync::Arc<GpuBuffer>,
    coefficients: std::sync::Arc<GpuBuffer>,
    accumulator: std::sync::Arc<GpuBuffer>,
}

impl FilterBuffers {
    fn new(context: &GpuContext, image: &RgbImage) -> Self {
        let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let samples = image.data.len();
        let bytes = samples as u64 * 4;
        let uninitialized = || {
            std::sync::Arc::new(
                context
                    .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap(),
            )
        };
        Self {
            input: storage(context, &input_values),
            scratch: uninitialized(),
            destination: uninitialized(),
            coefficients: std::sync::Arc::new(
                context
                    .buffer(
                        FILTER_COEFFICIENT_BYTES,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap(),
            ),
            // The mixture accumulator is the only initialized intermediate.
            // Neither image statistics nor filter coefficients come from host.
            accumulator: storage(context, &vec![0.0; samples]),
        }
    }

    fn resources<'a>(
        &'a self,
        parameters: &'a std::sync::Arc<GpuBuffer>,
    ) -> [&'a std::sync::Arc<GpuBuffer>; 6] {
        [
            parameters,
            &self.input,
            &self.scratch,
            &self.destination,
            &self.coefficients,
            &self.accumulator,
        ]
    }
}

struct FilterJob<'a> {
    context: &'a GpuContext,
    kernel: &'a Kernel,
    buffers: &'a FilterBuffers,
    image: &'a RgbImage,
    sigma: [f64; 3],
    truncate: f64,
}

impl FilterJob<'_> {
    fn dispatch(
        &self,
        graph: &mut ComputeGraph,
        operation: u32,
        component: u32,
        dispatch_size: (usize, usize),
    ) {
        let parameters = params(
            self.context,
            &FilterParams {
                width: self.image.width as u32,
                height: self.image.height as u32,
                operation,
                component,
                sigma: [
                    self.sigma[0] as f32,
                    self.sigma[1] as f32,
                    self.sigma[2] as f32,
                    self.truncate as f32,
                ],
            },
        );
        graph
            .dispatch(
                self.kernel,
                &self.buffers.resources(&parameters),
                dispatch_size.0,
                dispatch_size.1,
            )
            .unwrap();
    }

    fn enqueue_gaussian(&self, graph: &mut ComputeGraph, component: u32) {
        for (operation, dispatch_size) in [
            (OP_SETUP, (3, 1)),
            (OP_FIR_VERTICAL, (self.image.width, self.image.height)),
            (OP_FIR_HORIZONTAL, (self.image.width, self.image.height)),
            // These two launches have one active invocation per row/column.
            (OP_IIR_HORIZONTAL, (1, self.image.height)),
            (OP_IIR_VERTICAL, (self.image.width, 1)),
        ] {
            self.dispatch(graph, operation, component, dispatch_size);
        }
    }
}

fn finish_final_image(
    graph: ComputeGraph,
    output: &GpuBuffer,
    sample_count: usize,
    expected_dispatches: usize,
) -> Vec<f32> {
    assert_eq!(graph.operation_count(), expected_dispatches);
    let report = graph.finish().unwrap();
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, expected_dispatches);
    assert_eq!(report.dispatches, expected_dispatches);
    assert_eq!(report.copies, 0);
    let mut actual = vec![0.0; sample_count];
    output.read_f32(&mut actual).unwrap();
    actual
}

fn gpu_gaussian(
    context: &GpuContext,
    kernel: &Kernel,
    image: &RgbImage,
    sigma: [f64; 3],
    truncate: f64,
) -> Vec<f32> {
    assert_eq!(
        truncate, 3.0,
        "the reference FIR table is sized for truncate=3"
    );
    let buffers = FilterBuffers::new(context, image);
    let job = FilterJob {
        context,
        kernel,
        buffers: &buffers,
        image,
        sigma,
        truncate,
    };
    let mut graph = ComputeGraph::new(context, 5).unwrap();
    // Component 3 selects ratio=1. Component 0..3 are reserved for the
    // exponential mixture, whose amplitudes and widths remain in WGSL.
    job.enqueue_gaussian(&mut graph, 3);
    finish_final_image(graph, &buffers.destination, image.data.len(), 5)
}

fn gpu_exponential(
    context: &GpuContext,
    kernel: &Kernel,
    image: &RgbImage,
    decay: [f64; 3],
    truncate: f64,
) -> Vec<f32> {
    assert_eq!(
        truncate, 3.0,
        "the reference FIR table is sized for truncate=3"
    );
    let buffers = FilterBuffers::new(context, image);
    let job = FilterJob {
        context,
        kernel,
        buffers: &buffers,
        image,
        sigma: decay,
        truncate,
    };
    let mut graph = ComputeGraph::new(context, 18).unwrap();
    for component in 0..3 {
        job.enqueue_gaussian(&mut graph, component);
        job.dispatch(
            &mut graph,
            OP_ACCUMULATE,
            component,
            (image.width, image.height),
        );
    }
    finish_final_image(graph, &buffers.accumulator, image.data.len(), 18)
}

fn assert_filter_close(label: &str, actual: &[f32], expected: &[f64]) {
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
        max_abs <= FILTER_TOLERANCE,
        "{label}: component {worst}: expected {}, got {}, max_abs={max_abs}",
        expected[worst],
        actual[worst]
    );
}

fn check_gaussian(
    context: &GpuContext,
    kernel: &Kernel,
    label: &str,
    image: &RgbImage,
    sigma: [f64; 3],
) {
    let expected = fast_gaussian_filter(image, sigma, 3.0);
    let actual = gpu_gaussian(context, kernel, image, sigma, 3.0);
    assert_filter_close(label, &actual, &expected.data);
}

fn synthetic_rgb(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            ((pixel * 37 + 11) % 113) as f64 / 100.0 - 0.06,
            ((pixel * 53 + 7) % 107) as f64 / 100.0 - 0.03,
            ((pixel * 29 + 19) % 109) as f64 / 100.0 - 0.04,
        ]
    })
}

#[test]
fn filter_shader_compiles_as_vulkan_11_spirv() {
    let words =
        crate::context::compile_vulkan_11_conforming(FILTER_SHADER, "reference-filters").unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
    assert_eq!((words[1] >> 8) & 0xff, 3);
}

#[test]
fn fir_impulses_edges_flat_fields_and_odd_rgb_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping FIR reference test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-filters", FILTER_SHADER, 6).unwrap();

    let mut impulse = RgbImage::zeros(9, 7);
    impulse.set_pixel(4, 3, [1.0, 0.5, 0.25]);
    check_gaussian(
        &context,
        &kernel,
        "odd RGB impulse sigma=.5",
        &impulse,
        [0.5; 3],
    );
    check_gaussian(
        &context,
        &kernel,
        "odd RGB impulse sigma=2.5",
        &impulse,
        [2.5; 3],
    );

    let edge = RgbImage::from_fn(11, 5, |x, y| {
        let high = f64::from(x >= 5 || y == 4);
        [high, 1.0 - high, if x == 5 { 0.75 } else { 0.125 }]
    });
    check_gaussian(
        &context,
        &kernel,
        "edges sigma around .5 and 2.5",
        &edge,
        [0.499, 0.5, 2.5],
    );

    let flat = RgbImage::filled(13, 3, [0.184, 0.37, 0.82]);
    check_gaussian(
        &context,
        &kernel,
        "mixed FIR flat field",
        &flat,
        [0.5, 1.25, 2.999],
    );
    check_gaussian(
        &context,
        &kernel,
        "odd RGB/per-channel/zero",
        &synthetic_rgb(13, 9),
        [0.0, 0.75, 2.5],
    );
}

#[test]
fn iir_and_tiny_repeated_reflection_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping IIR/tiny reference test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-filters", FILTER_SHADER, 6).unwrap();

    let rgb = synthetic_rgb(13, 9);
    check_gaussian(&context, &kernel, "IIR sigma=3", &rgb, [3.0; 3]);
    check_gaussian(&context, &kernel, "IIR sigma>7", &rgb, [7.25; 3]);
    check_gaussian(
        &context,
        &kernel,
        "per-channel sigma around 3",
        &rgb,
        [2.999, 3.0, 3.001],
    );
    check_gaussian(
        &context,
        &kernel,
        "FIR/IIR/zero per-channel",
        &rgb,
        [0.5, 3.0, 8.125],
    );
    check_gaussian(
        &context,
        &kernel,
        "all modes with zero bypass",
        &rgb,
        [0.0, 2.5, 7.5],
    );
    check_gaussian(
        &context,
        &kernel,
        "RGB flat large sigma",
        &RgbImage::filled(9, 5, [0.184, 0.37, 0.82]),
        [3.0, 7.25, 12.0],
    );

    for (width, height) in [(1, 1), (1, 4), (3, 1), (2, 2), (3, 5)] {
        let image = synthetic_rgb(width, height);
        check_gaussian(
            &context,
            &kernel,
            &format!("tiny {width}x{height} repeated FIR reflection"),
            &image,
            [2.5; 3],
        );
        check_gaussian(
            &context,
            &kernel,
            &format!("tiny {width}x{height} IIR"),
            &image,
            [3.5; 3],
        );
    }
}

#[test]
fn three_gaussian_exponential_mixture_matches_reference_in_one_graph() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping exponential reference test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-filters", FILTER_SHADER, 6).unwrap();
    for (label, image, decay) in [
        (
            "odd RGB mixed exponential",
            synthetic_rgb(11, 7),
            [0.75, 1.8, 4.5],
        ),
        (
            "exponential flat field",
            RgbImage::filled(9, 5, [0.184, 0.37, 0.82]),
            [0.5, 2.0, 7.0],
        ),
        ("tiny exponential", synthetic_rgb(2, 3), [1.0, 3.0, 8.0]),
    ] {
        let expected = fast_exponential_filter(&image, decay, 3, 3.0);
        let actual = gpu_exponential(&context, &kernel, &image, decay, 3.0);
        assert_filter_close(label, &actual, &expected.data);
    }
}
