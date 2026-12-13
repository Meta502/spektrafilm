//! Independent B1/B2 stochastic reference models and device-only differential tests.
//!
//! The implemented distribution model is exactly the requested fast one:
//! sub-threshold Knuth Poisson, normal Poisson at lambda >= 30, direct binomial
//! below 25 trials, normal binomial for variance > 10, and finite-distribution
//! inversion otherwise. Normal/lognormal draws use Box--Muller and the reference
//! mean/std-to-log-space conversion. These are deterministic distributional
//! models, not claims of NumPy/SciPy stream identity.
//!
//! `gamma_beta` and the full SciPy (`use_fast_stats = false`) branches fail
//! explicitly in [`validate_stochastic_branch`]. No random loop has a hidden
//! iteration cap. Every image operation remains on the device; only a completed
//! output image is read back. The already validated FIR/Young--van Vliet shader
//! is dispatched directly for all Gaussian stages.

use super::*;

const FILTER_SHADER: &str = include_str!("filters.wgsl");
const FILTER_COEFFICIENT_BYTES: u64 = 4096;

const OP_RNG: u32 = 0;
const OP_NORMAL: u32 = 1;
const OP_LOGNORMAL: u32 = 2;
const OP_POISSON: u32 = 3;
const OP_BINOMIAL: u32 = 4;
const OP_SINGLE_GRAIN: u32 = 5;
const OP_LAYER_GENERATE: u32 = 6;
const OP_LAYER_ACCUMULATE: u32 = 7;
const OP_MICRO: u32 = 8;
const OP_LAYER_FINISH: u32 = 9;
const OP_GLARE_FIELD: u32 = 10;
const OP_GLARE_ADD: u32 = 11;
const OP_COPY: u32 = 12;
const OP_CLEAR: u32 = 13;

const OP_FILTER_SETUP: u32 = 0;
const OP_FILTER_FIR_VERTICAL: u32 = 1;
const OP_FILTER_FIR_HORIZONTAL: u32 = 2;
const OP_FILTER_IIR_HORIZONTAL: u32 = 3;
const OP_FILTER_IIR_VERTICAL: u32 = 4;

/// Validation shared by both grain entry points. Keeping this check explicit is
/// preferable to silently running the fast model under a different distribution.
fn validate_stochastic_branch(method: &str, use_fast_stats: bool) -> Result<(), String> {
    if method != "poisson_binomial" {
        return Err(if method == "gamma_beta" {
            "gamma_beta grain is not implemented in the B1/B2 stochastic reference; refusing to substitute Poisson-binomial".to_string()
        } else {
            format!(
                "unknown grain distribution {method:?}; refusing to substitute Poisson-binomial"
            )
        });
    }
    if !use_fast_stats {
        return Err(
            "full SciPy Poisson/binomial sampling (use_fast_stats=false) is not implemented; refusing to substitute the fast distributions"
                .to_string(),
        );
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct StochasticParams {
    width: u32,
    height: u32,
    operation: u32,
    mode: u32,
    seed_lo: u32,
    seed_hi: u32,
    channel: u32,
    sublayer: u32,
    point_count: u32,
    n_sub_layers: u32,
    positive_film: u32,
    flags: u32,
    pixel_size_um: f32,
    particle_area_um2: f32,
    dye_blur: f32,
    micro_band_cell0: f32,
    grain_blur: f32,
    micro_band_cell1: f32,
    scalar_a: f32,
    scalar_b: f32,
    micro_band_amp0: f32,
    micro_band_amp1: f32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    micro_pad0: f32,
    micro_pad1: f32,
    micro_pad2: f32,
    density_min: [f32; 4],
    density_max: [f32; 4],
    particle_scale: [f32; 4],
    particle_scale_layers: [f32; 4],
    uniformity: [f32; 4],
    illuminant_xyz: [f32; 4],
    density_max_layers: [[f32; 4]; 3],
    distribution: u32,
    watchdog: u32,
    _statistics_padding: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<StochasticParams>() == 272);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GaussianParams {
    width: u32,
    height: u32,
    operation: u32,
    component: u32,
    sigma: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianParams>() == 32);

fn base_params(width: usize, height: usize, operation: u32, seed: u64) -> StochasticParams {
    StochasticParams {
        width: width as u32,
        height: height as u32,
        operation,
        seed_lo: seed as u32,
        seed_hi: (seed >> 32) as u32,
        ..StochasticParams::default()
    }
}

fn xyz4(values: [f32; 3]) -> [f32; 4] {
    [values[0], values[1], values[2], 0.0]
}

struct DeviceBuffers {
    input: std::sync::Arc<GpuBuffer>,
    work_a: std::sync::Arc<GpuBuffer>,
    work_b: std::sync::Arc<GpuBuffer>,
    accumulated: std::sync::Arc<GpuBuffer>,
    output: std::sync::Arc<GpuBuffer>,
    curves: std::sync::Arc<GpuBuffer>,
    filter_scratch: std::sync::Arc<GpuBuffer>,
    filter_coefficients: std::sync::Arc<GpuBuffer>,
    filter_accumulator: std::sync::Arc<GpuBuffer>,
}

impl DeviceBuffers {
    fn new(context: &GpuContext, image: &[f32], curve_values: &[f32]) -> Self {
        assert!(!image.is_empty() && image.len().is_multiple_of(3));
        let bytes = std::mem::size_of_val(image) as u64;
        let uninitialized = || {
            std::sync::Arc::new(
                context
                    .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap(),
            )
        };
        Self {
            input: storage(context, image),
            work_a: uninitialized(),
            work_b: uninitialized(),
            accumulated: uninitialized(),
            output: uninitialized(),
            curves: storage(context, curve_values),
            filter_scratch: uninitialized(),
            filter_coefficients: std::sync::Arc::new(
                context
                    .buffer(
                        FILTER_COEFFICIENT_BYTES,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap(),
            ),
            // Its initialization is host-uploaded zeroes only. Every actual
            // image/filter coefficient is generated and transformed on-device.
            filter_accumulator: storage(context, &vec![0.0; image.len()]),
        }
    }
}

struct Harness {
    // Fields drop in declaration order: pipelines must be destroyed before the
    // Vulkan device/context that owns them.
    stochastic: Kernel,
    filter: Kernel,
    context: GpuContext,
}

impl Harness {
    fn new() -> Option<Self> {
        Self::with_workgroup([8, 8])
    }

    fn with_workgroup(workgroup_size: [u32; 2]) -> Option<Self> {
        let context = GpuContext::new()?;
        let stochastic = Kernel::new_conforming_indexed(
            &context,
            "reference-stochastic",
            &stochastic_shader_with_full_statistics(),
            7,
            workgroup_size,
        )
        .unwrap();
        let filter =
            Kernel::new_conforming(&context, "reference-stochastic-filter", FILTER_SHADER, 6)
                .unwrap();
        Some(Self {
            context,
            stochastic,
            filter,
        })
    }

    fn buffers(&self, image: &[f32]) -> DeviceBuffers {
        DeviceBuffers::new(&self.context, image, &[0.0; 4])
    }

    fn dispatch(
        &self,
        graph: &mut ComputeGraph,
        buffers: &DeviceBuffers,
        parameters: StochasticParams,
    ) {
        let uniform = params(&self.context, &parameters);
        graph
            .dispatch(
                &self.stochastic,
                &[
                    &uniform,
                    &buffers.input,
                    &buffers.work_a,
                    &buffers.work_b,
                    &buffers.accumulated,
                    &buffers.output,
                    &buffers.curves,
                ],
                usize::try_from(parameters.width).unwrap(),
                usize::try_from(parameters.height).unwrap(),
            )
            .unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_gaussian(
        &self,
        graph: &mut ComputeGraph,
        buffers: &DeviceBuffers,
        input: &std::sync::Arc<GpuBuffer>,
        destination: &std::sync::Arc<GpuBuffer>,
        width: usize,
        height: usize,
        sigma: f64,
    ) {
        assert!(sigma > 0.0 && sigma.is_finite());
        for (operation, dispatch_size) in [
            (OP_FILTER_SETUP, (3, 1)),
            (OP_FILTER_FIR_VERTICAL, (width, height)),
            (OP_FILTER_FIR_HORIZONTAL, (width, height)),
        ] {
            let parameters = params(
                &self.context,
                &GaussianParams {
                    width: width as u32,
                    height: height as u32,
                    operation,
                    // Component 3 selects the exact single-Gaussian ratio.
                    component: 3,
                    sigma: [sigma as f32, sigma as f32, sigma as f32, 4.5],
                },
            );
            graph
                .dispatch(
                    &self.filter,
                    &[
                        &parameters,
                        input,
                        &buffers.filter_scratch,
                        destination,
                        &buffers.filter_coefficients,
                        &buffers.filter_accumulator,
                    ],
                    dispatch_size.0,
                    dispatch_size.1,
                )
                .unwrap();
        }
    }

    fn finish(
        &self,
        graph: ComputeGraph,
        final_buffer: &GpuBuffer,
        sample_count: usize,
    ) -> Vec<f32> {
        let expected_dispatches = graph.operation_count();
        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, expected_dispatches);
        assert_eq!(report.dispatches, expected_dispatches);
        assert_eq!(report.copies, 0);
        let mut result = vec![0.0; sample_count];
        // No setup, intermediate field, histogram or distribution readback exists.
        final_buffer.read_f32(&mut result).unwrap();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn raw(
        &self,
        width: usize,
        height: usize,
        operation: u32,
        a: f32,
        b: f32,
        seed: u64,
        sublayer: u32,
    ) -> Vec<f32> {
        let image = vec![0.0; width * height * 3];
        let buffers = self.buffers(&image);
        let mut parameters = base_params(width, height, operation, seed);
        parameters.scalar_a = a;
        parameters.scalar_b = b;
        parameters.sublayer = sublayer;
        let mut graph = ComputeGraph::new(&self.context, 1).unwrap();
        self.dispatch(&mut graph, &buffers, parameters);
        self.finish(graph, &buffers.output, image.len())
    }

    fn rng_words(
        &self,
        width: usize,
        height: usize,
        effect_flag: u32,
        sublayer: u32,
        draw: u32,
        seed: u64,
    ) -> Vec<u32> {
        let image = vec![0.0; width * height * 3];
        let buffers = self.buffers(&image);
        let mut parameters = base_params(width, height, OP_RNG, seed);
        parameters.flags = effect_flag;
        parameters.sublayer = sublayer;
        parameters.mode = draw;
        let mut graph = ComputeGraph::new(&self.context, 1).unwrap();
        self.dispatch(&mut graph, &buffers, parameters);
        self.finish(graph, &buffers.output, image.len())
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }
}

#[derive(Clone)]
struct SingleConfig {
    density_min: [f32; 3],
    density_max_curves: [f32; 3],
    particle_area_um2: f32,
    particle_scale: [f32; 3],
    uniformity: [f32; 3],
    pixel_size_um: f32,
    n_sub_layers: u32,
    grain_blur: f64,
    seed: u64,
}

impl Default for SingleConfig {
    fn default() -> Self {
        Self {
            density_min: [0.03, 0.06, 0.04],
            density_max_curves: [2.2, 2.0, 2.4],
            particle_area_um2: 0.2,
            particle_scale: [1.0, 0.8, 3.0],
            uniformity: [0.98, 0.97, 0.96],
            pixel_size_um: 10.0,
            n_sub_layers: 3,
            grain_blur: 0.0,
            seed: 0x1234_5678_9abc_def0,
        }
    }
}

fn run_single(harness: &Harness, image: &RgbImage, config: &SingleConfig) -> Vec<f32> {
    validate_stochastic_branch("poisson_binomial", true).unwrap();
    let input: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    let buffers = harness.buffers(&input);
    let mut parameters = base_params(image.width, image.height, OP_SINGLE_GRAIN, config.seed);
    parameters.n_sub_layers = config.n_sub_layers.max(1);
    parameters.pixel_size_um = config.pixel_size_um;
    parameters.particle_area_um2 = config.particle_area_um2;
    parameters.grain_blur = config.grain_blur as f32;
    parameters.density_min = xyz4(config.density_min);
    parameters.density_max = xyz4([
        config.density_min[0] + config.density_max_curves[0],
        config.density_min[1] + config.density_max_curves[1],
        config.density_min[2] + config.density_max_curves[2],
    ]);
    parameters.particle_scale = xyz4(config.particle_scale);
    parameters.uniformity = xyz4(config.uniformity);

    let final_blur = config.grain_blur > 0.0;
    let mut graph = ComputeGraph::new(&harness.context, 1 + usize::from(final_blur) * 5).unwrap();
    harness.dispatch(&mut graph, &buffers, parameters);
    if final_blur {
        harness.enqueue_gaussian(
            &mut graph,
            &buffers,
            &buffers.output,
            &buffers.work_b,
            image.width,
            image.height,
            config.grain_blur,
        );
    }
    if final_blur {
        harness.finish(graph, &buffers.work_b, input.len())
    } else {
        harness.finish(graph, &buffers.output, input.len())
    }
}

#[derive(Clone)]
struct LayeredConfig {
    density_min: [f32; 3],
    density_max_layers: [[f32; 3]; 3],
    particle_area_um2: f32,
    particle_scale: [f32; 3],
    particle_scale_layers: [f32; 3],
    uniformity: [f32; 3],
    pixel_size_um: f32,
    dye_blur_um: f64,
    grain_blur: f64,
    micro_blur_um: f64,
    micro_sigma_nm: f32,
    positive_film: bool,
    seed: u64,
}

impl Default for LayeredConfig {
    fn default() -> Self {
        Self {
            density_min: [0.03, 0.06, 0.04],
            density_max_layers: [[0.9, 0.5, 0.3], [0.8, 0.9, 0.7], [0.5, 0.8, 1.4]],
            particle_area_um2: 0.2,
            particle_scale: [1.0, 0.8, 3.0],
            particle_scale_layers: [3.0, 1.0, 0.3],
            uniformity: [0.98, 0.97, 0.96],
            pixel_size_um: 10.0,
            dye_blur_um: 0.0,
            grain_blur: 0.0,
            micro_blur_um: 0.0,
            micro_sigma_nm: 0.0,
            positive_film: false,
            seed: 0x1234_5678_9abc_def0,
        }
    }
}

struct LayerTables {
    values: Vec<f32>,
    point_count: usize,
}

impl LayerTables {
    fn new(curves: &[[f32; 3]], layers: &[[[f32; 3]; 3]]) -> Self {
        assert_eq!(curves.len(), layers.len());
        assert!(curves.len() >= 2);
        let mut values = Vec::with_capacity(curves.len() * 3 * 4);
        for (point, point_layers) in curves.iter().zip(layers) {
            for channel in 0..3 {
                values.push(point[channel]);
                for sublayer_values in point_layers {
                    values.push(sublayer_values[channel]);
                }
            }
        }
        Self {
            values,
            point_count: curves.len(),
        }
    }
}

fn run_layered(
    harness: &Harness,
    image: &RgbImage,
    tables: &LayerTables,
    config: &LayeredConfig,
) -> Vec<f32> {
    validate_stochastic_branch("poisson_binomial", true).unwrap();
    let input: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    let buffers = DeviceBuffers::new(&harness.context, &input, &tables.values);
    let mut parameters = base_params(image.width, image.height, OP_CLEAR, config.seed);
    parameters.point_count = tables.point_count as u32;
    parameters.positive_film = u32::from(config.positive_film);
    parameters.pixel_size_um = config.pixel_size_um;
    parameters.particle_area_um2 = config.particle_area_um2;
    parameters.dye_blur = config.dye_blur_um as f32;
    let micro = spektrafilm::model::microstructure::bands(
        [config.micro_blur_um, f64::from(config.micro_sigma_nm)],
        config.pixel_size_um as f64,
    );
    let gpu = micro.gpu_values();
    parameters.micro_band_cell0 = gpu.band_cell_um[0];
    parameters.micro_band_cell1 = gpu.band_cell_um[1];
    parameters.micro_band_amp0 = gpu.band_amplitude[0];
    parameters.micro_band_amp1 = gpu.band_amplitude[1];
    parameters.micro_variance = gpu.variance;
    parameters.micro_log_sigma = gpu.log_sigma;
    parameters.micro_inv_std = gpu.inv_std;
    parameters.grain_blur = config.grain_blur as f32;
    parameters.density_min = xyz4(config.density_min);
    parameters.particle_scale = xyz4(config.particle_scale);
    parameters.particle_scale_layers = xyz4(config.particle_scale_layers);
    parameters.uniformity = xyz4(config.uniformity);
    for sublayer in 0..3 {
        parameters.density_max_layers[sublayer] = xyz4(config.density_max_layers[sublayer]);
    }

    let active_micro = micro.active();
    let final_blur = config.grain_blur > 0.0;
    let active_dye_layers = (0..3)
        .flat_map(|channel| (0..3).map(move |sublayer| (channel, sublayer)))
        .filter(|(channel, sublayer)| layered_dye_sigma(config, *channel, *sublayer).is_some())
        .count();
    let capacity =
        20 + active_dye_layers * 5 + usize::from(active_micro) + usize::from(final_blur) * 5;
    let mut graph = ComputeGraph::new(&harness.context, capacity).unwrap();

    parameters.operation = OP_CLEAR;
    harness.dispatch(&mut graph, &buffers, parameters);
    for channel in 0..3 {
        for sublayer in 0..3 {
            parameters.operation = OP_LAYER_GENERATE;
            parameters.channel = channel as u32;
            parameters.sublayer = sublayer as u32;
            parameters.flags = 0;
            harness.dispatch(&mut graph, &buffers, parameters);
            let blurred = layered_dye_sigma(config, channel, sublayer).is_some();
            if let Some(sigma) = layered_dye_sigma(config, channel, sublayer) {
                harness.enqueue_gaussian(
                    &mut graph,
                    &buffers,
                    &buffers.work_a,
                    &buffers.work_b,
                    image.width,
                    image.height,
                    sigma,
                );
            }
            parameters.operation = OP_LAYER_ACCUMULATE;
            parameters.flags = u32::from(blurred);
            harness.dispatch(&mut graph, &buffers, parameters);
        }
    }

    parameters.operation = OP_MICRO;
    parameters.channel = 0;
    parameters.sublayer = 0;
    parameters.flags = 0;
    if active_micro {
        harness.dispatch(&mut graph, &buffers, parameters);
    }
    parameters.operation = OP_LAYER_FINISH;
    parameters.flags = 0;
    harness.dispatch(&mut graph, &buffers, parameters);

    if final_blur {
        harness.enqueue_gaussian(
            &mut graph,
            &buffers,
            &buffers.output,
            &buffers.work_b,
            image.width,
            image.height,
            config.grain_blur,
        );
        harness.finish(graph, &buffers.work_b, input.len())
    } else {
        harness.finish(graph, &buffers.output, input.len())
    }
}

/// Active-source semantics: no um-to-pixel division is performed here.
fn layered_dye_sigma(config: &LayeredConfig, channel: usize, sublayer: usize) -> Option<f64> {
    if config.dye_blur_um <= 0.0 {
        return None;
    }
    let total: f32 = (0..3)
        .map(|layer| config.density_max_layers[layer][channel])
        .sum();
    let fraction = config.density_max_layers[sublayer][channel] / total;
    let particles = config.pixel_size_um * config.pixel_size_um * fraction
        / (config.particle_area_um2
            * config.particle_scale[channel]
            * config.particle_scale_layers[sublayer]);
    let maximum =
        config.density_max_layers[sublayer][channel] + fraction * config.density_min[channel];
    Some(config.dye_blur_um * f64::from(maximum / particles).sqrt())
}

fn run_micro_field(
    harness: &Harness,
    width: usize,
    height: usize,
    pixel_size_um: f32,
    blur_um: f32,
    sigma_nm: f32,
    seed: u64,
) -> Vec<f32> {
    let image = vec![0.0; width * height * 3];
    let buffers = harness.buffers(&image);
    let mut parameters = base_params(width, height, OP_MICRO, seed);
    parameters.pixel_size_um = pixel_size_um;
    let micro = spektrafilm::model::microstructure::bands(
        [blur_um as f64, sigma_nm as f64],
        pixel_size_um as f64,
    );
    let gpu = micro.gpu_values();
    parameters.micro_band_cell0 = gpu.band_cell_um[0];
    parameters.micro_band_cell1 = gpu.band_cell_um[1];
    parameters.micro_band_amp0 = gpu.band_amplitude[0];
    parameters.micro_band_amp1 = gpu.band_amplitude[1];
    parameters.micro_variance = gpu.variance;
    parameters.micro_log_sigma = gpu.log_sigma;
    parameters.micro_inv_std = gpu.inv_std;
    let mut graph = ComputeGraph::new(&harness.context, 1).unwrap();
    harness.dispatch(&mut graph, &buffers, parameters);
    harness.finish(graph, &buffers.work_a, image.len())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlareSurface {
    Print,
    FilmScan,
}

#[allow(clippy::too_many_arguments)]
fn run_glare(
    harness: &Harness,
    xyz: &RgbImage,
    surface: GlareSurface,
    active: bool,
    percent: f32,
    roughness: f32,
    blur: f64,
    illuminant_xyz: [f32; 3],
    seed: u64,
) -> Vec<f32> {
    let input: Vec<f32> = xyz.data.iter().map(|value| *value as f32).collect();
    let buffers = harness.buffers(&input);
    let enabled = surface == GlareSurface::Print && active && percent > 0.0;
    let blurred = enabled && blur > 0.0;
    let mut graph = ComputeGraph::new(
        &harness.context,
        if enabled {
            2 + usize::from(blurred) * 5
        } else {
            1
        },
    )
    .unwrap();
    if !enabled {
        let parameters = base_params(xyz.width, xyz.height, OP_COPY, seed);
        harness.dispatch(&mut graph, &buffers, parameters);
        return harness.finish(graph, &buffers.output, input.len());
    }
    let mut parameters = base_params(xyz.width, xyz.height, OP_GLARE_FIELD, seed);
    parameters.scalar_a = percent;
    parameters.scalar_b = roughness;
    parameters.illuminant_xyz = xyz4(illuminant_xyz);
    harness.dispatch(&mut graph, &buffers, parameters);
    if blurred {
        harness.enqueue_gaussian(
            &mut graph,
            &buffers,
            &buffers.work_a,
            &buffers.work_b,
            xyz.width,
            xyz.height,
            blur,
        );
    }
    parameters.operation = OP_GLARE_ADD;
    parameters.flags = u32::from(blurred);
    harness.dispatch(&mut graph, &buffers, parameters);
    harness.finish(graph, &buffers.output, input.len())
}

// CPU mirror used only to validate the counter mapping and Philox arithmetic,
// never to produce host-side grain, microstructure or glare intermediate images.
fn cpu_philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let product0 = 0xd251_1f53u64 * u64::from(counter[0]);
        let product1 = 0xcd9e_8d57u64 * u64::from(counter[2]);
        counter = [
            (product1 >> 32) as u32 ^ counter[1] ^ key[0],
            product1 as u32,
            (product0 >> 32) as u32 ^ counter[3] ^ key[1],
            product0 as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e37_79b9);
        key[1] = key[1].wrapping_add(0xbb67_ae85);
    }
    counter
}

fn cpu_random_u32(
    seed: u64,
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> u32 {
    let block = cpu_philox4x32_10(
        [
            effect,
            ((channel & 0xffff) << 16) | (sublayer & 0xffff),
            pixel,
            draw >> 2,
        ],
        [seed as u32, (seed >> 32) as u32],
    );
    block[(draw & 3) as usize]
}

const EFFECT_TEST_RNG: u32 = 0x5445_5354;
const EFFECT_GRAIN_POISSON: u32 = 0x4752_504f;
const EFFECT_MICRO: u32 = 0x4d49_4352;
const EFFECT_GLARE: u32 = 0x474c_4152;

fn channel_values(values: &[f32], channel: usize) -> Vec<f64> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| f64::from(pixel[channel]))
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn variance(values: &[f64]) -> f64 {
    let average = mean(values);
    values
        .iter()
        .map(|value| {
            let delta = value - average;
            delta * delta
        })
        .sum::<f64>()
        / values.len() as f64
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mean_a = mean(a);
    let mean_b = mean(b);
    let mut numerator = 0.0;
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for (a, b) in a.iter().zip(b) {
        let da = a - mean_a;
        let db = b - mean_b;
        numerator += da * db;
        sum_a += da * da;
        sum_b += db * db;
    }
    numerator / (sum_a * sum_b).sqrt()
}

fn high_frequency_energy(values: &[f32], width: usize, height: usize) -> f64 {
    let mut total = 0.0;
    let mut count = 0usize;
    for channel in 0..3 {
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let at = |x: usize, y: usize| f64::from(values[(y * width + x) * 3 + channel]);
                let difference =
                    4.0 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1);
                total += difference * difference;
                count += 1;
            }
        }
    }
    total / count as f64
}

#[test]
fn stochastic_shader_and_shared_exact_filter_compile() {
    let stochastic = stochastic_shader_with_full_statistics();
    for (label, source) in [
        ("reference-stochastic", stochastic.as_str()),
        ("reference-stochastic-filter", FILTER_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, label).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn incomplete_stochastic_distribution_branches_are_rejected() {
    validate_stochastic_branch("poisson_binomial", true).unwrap();
    let gamma = validate_stochastic_branch("gamma_beta", true).unwrap_err();
    assert!(gamma.contains("gamma_beta") && gamma.contains("refusing"));
    let scipy = validate_stochastic_branch("poisson_binomial", false).unwrap_err();
    assert!(scipy.contains("use_fast_stats=false") && scipy.contains("refusing"));
    assert!(validate_stochastic_branch("mystery", true)
        .unwrap_err()
        .contains("unknown grain distribution"));
}

#[test]
fn philox_standard_zero_vector_and_wide_products() {
    assert_eq!(
        cpu_philox4x32_10([0; 4], [0; 2]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
    );
    assert_eq!(
        cpu_philox4x32_10([1; 4], [0; 2]),
        [0x5576_fb54, 0x369b_833c, 0x94fb_83e5, 0x1ef1_023d],
    );
}

fn test_effect(flag: u32) -> u32 {
    match flag {
        1 => EFFECT_MICRO,
        2 => EFFECT_GLARE,
        3 => EFFECT_GRAIN_POISSON,
        _ => EFFECT_TEST_RNG,
    }
}

fn words_as_uniform(words: &[u32], channel: usize) -> Vec<f64> {
    words
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| f64::from(pixel[channel] >> 8) / 16_777_216.0)
        .collect()
}

#[test]
fn counter_rng_matches_device_keys_and_same_seed_exactly() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping stochastic RNG test");
        return;
    };
    let (width, height, seed) = (19, 7, 0xfedc_ba98_7654_3210);
    let words = harness.rng_words(width, height, 0, 2, 37, seed);
    for pixel in 0..(width * height) {
        for channel in 0..3 {
            let expected =
                cpu_random_u32(seed, EFFECT_TEST_RNG, channel as u32, 2, pixel as u32, 37);
            assert_eq!(
                words[pixel * 3 + channel],
                expected,
                "pixel={pixel}, channel={channel}"
            );
        }
    }
    assert_eq!(words, harness.rng_words(width, height, 0, 2, 37, seed));
    assert_ne!(words, harness.rng_words(width, height, 0, 1, 37, seed));
    assert_ne!(words, harness.rng_words(width, height, 0, 2, 37, seed ^ 1));

    let effects = [
        harness.rng_words(64, 64, 0, 0, 4, seed),
        harness.rng_words(64, 64, 1, 0, 4, seed),
        harness.rng_words(64, 64, 2, 0, 4, seed),
        harness.rng_words(64, 64, 3, 0, 4, seed),
    ];
    for (flag, actual) in effects.iter().enumerate() {
        for pixel in 0..64 * 64 {
            for channel in 0..3 {
                assert_eq!(
                    actual[pixel * 3 + channel],
                    cpu_random_u32(
                        seed,
                        test_effect(flag as u32),
                        channel as u32,
                        0,
                        pixel as u32,
                        4
                    ),
                );
            }
        }
    }
    for left in 0..effects.len() {
        for right in left + 1..effects.len() {
            assert_ne!(effects[left], effects[right]);
            let a = words_as_uniform(&effects[left], 0);
            let b = words_as_uniform(&effects[right], 0);
            let correlation = correlation(&a, &b);
            assert!(
                correlation.abs() < 0.08,
                "effect streams {left}/{right} unexpectedly correlate: {correlation}",
            );
        }
    }
}

#[test]
fn global_indexed_workgroup_specialization_preserves_exact_rng_streams() {
    let Some(baseline) = Harness::new() else {
        return;
    };
    let (width, height, seed) = (19usize, 7usize, 0xfedc_ba98_7654_3210);
    for workgroup_size in [[16u32, 4], [16, 8], [8, 16], [16, 16]] {
        if workgroup_size[0] * workgroup_size[1]
            > baseline.context.max_compute_workgroup_invocations()
            || workgroup_size[0] > baseline.context.max_compute_workgroup_size_x()
            || workgroup_size[1] > baseline.context.max_compute_workgroup_size_y()
        {
            continue;
        }
        let Some(specialized) = Harness::with_workgroup(workgroup_size) else {
            continue;
        };
        for effect in 0..4 {
            assert_eq!(
                specialized.rng_words(width, height, effect, 2, 37, seed),
                baseline.rng_words(width, height, effect, 2, 37, seed),
                "workgroup {workgroup_size:?}, effect {effect}"
            );
        }
    }
}

fn assert_moments(
    label: &str,
    values: &[f64],
    expected_mean: f64,
    expected_std: f64,
    mean_tolerance: f64,
    std_tolerance: f64,
) {
    let actual_mean = mean(values);
    let actual_std = variance(values).sqrt();
    eprintln!(
        "{label}: n={} mean={actual_mean:.7} std={actual_std:.7}",
        values.len()
    );
    assert!(
        actual_mean.is_finite() && actual_std.is_finite(),
        "{label}: non-finite moments"
    );
    assert!(
        (actual_mean - expected_mean).abs() <= mean_tolerance,
        "{label}: expected mean {expected_mean} ± {mean_tolerance}, got {actual_mean}",
    );
    assert!(
        (actual_std - expected_std).abs() <= std_tolerance,
        "{label}: expected std {expected_std} ± {std_tolerance}, got {actual_std}",
    );
}

fn assert_sample_mean(label: &str, actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "{label}: non-finite output"
    );
    let actual_mean = mean(actual);
    let expected_mean = mean(expected);
    eprintln!(
        "{label}: expected mean={expected_mean:.7}, actual mean={actual_mean:.7}, actual std={:.7}",
        variance(actual).sqrt()
    );
    assert!(
        (actual_mean - expected_mean).abs() <= tolerance,
        "{label}: expected mean {expected_mean} ± {tolerance}, got {actual_mean}",
    );
}

fn binomial_probabilities(n: u32, p: f64) -> Vec<f64> {
    let mut result = vec![0.0; n as usize + 1];
    result[0] = (1.0 - p).powi(n as i32);
    for k in 0..n as usize {
        result[k + 1] = result[k] * (n as usize - k) as f64 / (k + 1) as f64 * p / (1.0 - p);
    }
    result
}

#[test]
fn normal_and_lognormal_cover_moments_histograms_channels_and_sublayers() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping normal/lognormal GPU test");
        return;
    };
    let seed = 0x0123_4567_89ab_cdef;
    let normal = harness.raw(192, 192, OP_NORMAL, 0.35, 1.2, seed, 0);
    assert_eq!(normal, harness.raw(192, 192, OP_NORMAL, 0.35, 1.2, seed, 0));
    for channel in 0..3 {
        let values = channel_values(&normal, channel);
        assert_moments("Box-Muller normal", &values, 0.35, 1.2, 0.035, 0.04);
        let average = mean(&values);
        let mut third = 0.0;
        let mut fourth = 0.0;
        let variance: f64 = values
            .iter()
            .map(|value| (value - average).powi(2))
            .sum::<f64>()
            / values.len() as f64;
        for value in values {
            let standardized = (value - average) / variance.sqrt();
            third += standardized.powi(3);
            fourth += standardized.powi(4);
        }
        third /= 192.0 * 192.0;
        fourth = fourth / (192.0 * 192.0) - 3.0;
        assert!(third.abs() < 0.09, "normal skewness {third}");
        assert!(fourth.abs() < 0.24, "normal excess kurtosis {fourth}");
    }
    assert!(correlation(&channel_values(&normal, 0), &channel_values(&normal, 1)).abs() < 0.025);
    let other_sublayer = harness.raw(192, 192, OP_NORMAL, 0.35, 1.2, seed, 1);
    assert!(
        correlation(
            &channel_values(&normal, 0),
            &channel_values(&other_sublayer, 0)
        )
        .abs()
            < 0.025
    );

    let (linear_mean, linear_std) = (2.0f64, 0.75f64);
    let lognormal = harness.raw(
        192,
        192,
        OP_LOGNORMAL,
        linear_mean as f32,
        linear_std as f32,
        seed,
        0,
    );
    let sigma2 = (1.0 + linear_std * linear_std / (linear_mean * linear_mean)).ln();
    let mu = linear_mean.ln() - 0.5 * sigma2;
    for channel in 0..3 {
        let values = channel_values(&lognormal, channel);
        assert_moments(
            "fast lognormal",
            &values,
            linear_mean,
            linear_std,
            0.045,
            0.065,
        );
        let sorted_count = values.len() as f64;
        let median_fraction =
            values.iter().filter(|value| **value < mu.exp()).count() as f64 / sorted_count;
        let sigma_shape = sigma2.sqrt();
        let upper_fraction = values
            .iter()
            .filter(|value| **value < (mu + sigma_shape).exp())
            .count() as f64
            / sorted_count;
        assert!(
            (median_fraction - 0.5).abs() < 0.014,
            "lognormal median histogram {median_fraction}"
        );
        assert!(
            (upper_fraction - 0.841_344_746).abs() < 0.014,
            "lognormal +sigma histogram {upper_fraction}"
        );
    }
    // The real microstructure draw has the same distribution but its own key.
    let micro = run_micro_field(&harness, 192, 192, 10.0, 0.0, 1350.3906, seed);
    assert_moments(
        "microstructure lognormal",
        &channel_values(&micro, 0),
        1.0,
        0.135_039_062_5,
        0.012,
        0.012,
    );
    assert!(
        correlation(&channel_values(&micro, 0), &channel_values(&micro, 1)) > 0.99,
        "microstructure must be one shared scalar field",
    );
}

#[test]
fn physical_band_microstructure_is_one_shared_field_with_physical_covariance() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping microstructure band test");
        return;
    };
    let (width, height) = (256usize, 256usize);
    let pitch = 10.0f32;
    let blur_um = 20.0f32;
    let output = run_micro_field(&harness, width, height, pitch, blur_um, 3000.0, 0x51ab_cdef);

    // One scalar field: every density channel receives exactly the same value.
    let red = channel_values(&output, 0);
    for channel in 1..3 {
        assert_eq!(red, channel_values(&output, channel));
    }

    // Resolved clumping: the physical-band covariance follows the Gaussian
    // response of the area-integrated model at the output pitch.
    let m = mean(&red);
    let var = variance(&red);
    let mut covariance = 0.0;
    let mut count = 0.0;
    for y in 0..height {
        for x in 0..width - 1 {
            covariance += (red[y * width + x] - m) * (red[y * width + x + 1] - m);
            count += 1.0;
        }
    }
    let measured = covariance / count / var;
    let expected = (-(f64::from(pitch) * f64::from(pitch))
        / (4.0 * f64::from(blur_um) * f64::from(blur_um)))
    .exp();
    assert!(
        (measured - expected).abs() < 0.1,
        "lag covariance {measured} vs expected {expected}"
    );
}

#[test]
fn exact_fast_poisson_branches_match_moments_and_knuth_histograms() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Poisson GPU test");
        return;
    };
    let seed = 0x8877_6655_4433_2211;
    for lambda in [0.2f32, 7.5, 30.0, 100.0] {
        let values = harness.raw(160, 160, OP_POISSON, lambda, 0.0, seed, 0);
        assert_eq!(
            values,
            harness.raw(160, 160, OP_POISSON, lambda, 0.0, seed, 0)
        );
        for channel in 0..3 {
            let channel_values = channel_values(&values, channel);
            let tolerance = f64::from(lambda).sqrt() * 0.025 + 0.025;
            assert_moments(
                &format!("fast Poisson lambda={lambda} ch={channel}"),
                &channel_values,
                f64::from(lambda),
                f64::from(lambda).sqrt(),
                tolerance,
                tolerance * 1.5,
            );
        }
        if lambda < 30.0 {
            let channel_values = channel_values(&values, 0);
            for k in 0..=2 {
                let fraction = channel_values
                    .iter()
                    .filter(|value| **value == f64::from(k))
                    .count() as f64
                    / channel_values.len() as f64;
                let expected = (-f64::from(lambda)).exp() * f64::from(lambda).powi(k)
                    / (1..=k).map(f64::from).product::<f64>();
                assert!(
                    (fraction - expected).abs() < 0.012,
                    "lambda={lambda} P({k}): expected {expected}, got {fraction}"
                );
            }
        }
    }
    let lambda = 7.5;
    let layer0 = harness.raw(160, 160, OP_POISSON, lambda, 0.0, seed, 0);
    let layer1 = harness.raw(160, 160, OP_POISSON, lambda, 0.0, seed, 1);
    assert!(correlation(&channel_values(&layer0, 0), &channel_values(&layer1, 0)).abs() < 0.03);
    assert!(correlation(&channel_values(&layer0, 0), &channel_values(&layer0, 1)).abs() < 0.03);
}

#[test]
fn exact_fast_binomial_direct_inversion_and_normal_branches_match_moments_and_histograms() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping binomial GPU test");
        return;
    };
    let seed = 0x1357_9bdf_2468_ace0;
    for (label, n, p) in [
        ("direct", 12u32, 0.3f32),
        ("inversion", 40, 0.1),
        ("normal", 100, 0.5),
    ] {
        let values = harness.raw(160, 160, OP_BINOMIAL, n as f32, p, seed, 0);
        assert_eq!(
            values,
            harness.raw(160, 160, OP_BINOMIAL, n as f32, p, seed, 0)
        );
        let expected_mean = f64::from(n) * f64::from(p);
        let expected_std = (f64::from(n) * f64::from(p) * (1.0 - f64::from(p))).sqrt();
        for channel in 0..3 {
            assert_moments(
                &format!("{label} binomial ch={channel}"),
                &channel_values(&values, channel),
                expected_mean,
                expected_std,
                if label == "normal" { 0.20 } else { 0.10 },
                if label == "normal" { 0.22 } else { 0.10 },
            );
        }
        if label == "direct" {
            let probabilities = binomial_probabilities(n, f64::from(p));
            let values = channel_values(&values, 0);
            for k in [0usize, 3, 6, 9] {
                let fraction = values.iter().filter(|value| **value == k as f64).count() as f64
                    / values.len() as f64;
                assert!(
                    (fraction - probabilities[k]).abs() < 0.015,
                    "binomial P({k}): expected {}, got {fraction}",
                    probabilities[k]
                );
            }
        }
    }
}

fn expected_single_value(density: f64, channel: usize, config: &SingleConfig) -> f64 {
    let minimum = f64::from(config.density_min[channel]);
    let maximum = minimum + f64::from(config.density_max_curves[channel]);
    let density = density + minimum;
    let probability = (density / maximum).clamp(1.0e-6, 1.0 - 1.0e-6);
    // E[B(Poisson(N/saturation), p)] * (D/N) * saturation = D.
    // Uniformity/saturation changes granularity, not this compensated mean.
    probability * maximum - minimum
}

#[test]
fn single_density_grain_averages_repetitions_and_honors_area_saturation_and_continuous_blur() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping single-density grain test");
        return;
    };
    let image = RgbImage::from_fn(144, 128, |x, y| {
        let base = 0.3 + ((x * 37 + y * 19) % 241) as f64 / 180.0;
        [base, 0.25 + base * 0.88, 0.35 + base * 0.93]
    });
    let config = SingleConfig::default();
    let output = run_single(&harness, &image, &config);
    assert_eq!(output, run_single(&harness, &image, &config));
    let mut residuals = [Vec::new(), Vec::new(), Vec::new()];
    for channel in 0..3 {
        let mut expected = Vec::with_capacity(image.width * image.height);
        let mut actual = Vec::with_capacity(image.width * image.height);
        for (pixel, source) in image.data.as_chunks::<3>().0.iter().enumerate() {
            expected.push(expected_single_value(source[channel], channel, &config));
            actual.push(f64::from(output[pixel * 3 + channel]));
        }
        assert_sample_mean(
            &format!("single-density grain ch={channel}"),
            &actual,
            &expected,
            0.008,
        );
        residuals[channel] = actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| actual - expected)
            .collect();
    }
    for channel in 1..3 {
        assert!(
            correlation(&residuals[0], &residuals[channel]).abs() < 0.02,
            "grain channels share a random stream",
        );
    }

    let one_layer = SingleConfig {
        n_sub_layers: 1,
        ..config.clone()
    };
    let one_output = run_single(&harness, &image, &one_layer);
    assert_ne!(
        output, one_output,
        "sublayer keys/repetitions had no effect"
    );
    for channel in 0..3 {
        let values = channel_values(&one_output, channel);
        let expected = image
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| expected_single_value(pixel[channel], channel, &one_layer))
            .collect::<Vec<_>>();
        assert!((mean(&values) - mean(&expected)).abs() < 0.008);
    }

    let constant = RgbImage::filled(48, 40, [0.9, 1.1, 0.8]);
    let unblurred = run_single(
        &harness,
        &constant,
        &SingleConfig {
            grain_blur: 0.0,
            ..config.clone()
        },
    );
    let at_threshold = run_single(
        &harness,
        &constant,
        &SingleConfig {
            grain_blur: 0.4,
            ..config.clone()
        },
    );
    let blurred = run_single(
        &harness,
        &constant,
        &SingleConfig {
            grain_blur: 0.85,
            ..config.clone()
        },
    );
    assert_ne!(
        unblurred, at_threshold,
        "any positive single-density blur must be applied continuously"
    );
    assert_ne!(unblurred, blurred);
    let before = high_frequency_energy(&unblurred, constant.width, constant.height);
    let at_threshold_energy = high_frequency_energy(&at_threshold, constant.width, constant.height);
    let after = high_frequency_energy(&blurred, constant.width, constant.height);
    eprintln!(
        "single grain high-frequency energy before={before:.6e}, \
         at 0.4={at_threshold_energy:.6e}, after={after:.6e}"
    );
    assert!(
        at_threshold_energy < before * 0.999,
        "the 0.4 px case must no longer be an exact bypass"
    );
    assert!(
        at_threshold_energy > after,
        "the 0.4 px case must be weaker than the 0.85 px case"
    );
    assert!(
        after < before * 0.7,
        "final grain blur did not use the Gaussian stage"
    );
}

fn layered_test_tables() -> LayerTables {
    LayerTables::new(
        &[
            [0.0, 0.1, 0.2],
            [0.6, 0.8, 0.9],
            [1.3, 1.5, 1.7],
            [2.1, 2.2, 2.5],
        ],
        &[
            [[0.0; 3]; 3],
            [[0.18, 0.10, 0.06], [0.16, 0.16, 0.12], [0.10, 0.20, 0.26]],
            [[0.48, 0.25, 0.16], [0.45, 0.44, 0.34], [0.28, 0.46, 0.70]],
            [[0.9, 0.5, 0.3], [0.8, 0.9, 0.7], [0.5, 0.8, 1.4]],
        ],
    )
}

fn expected_layered_samples(
    image: &RgbImage,
    tables: &LayerTables,
    config: &LayeredConfig,
) -> Vec<[f64; 3]> {
    image
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| {
            let mut result = [0.0; 3];
            for channel in 0..3 {
                let total_max: f64 = (0..3)
                    .map(|sublayer| f64::from(config.density_max_layers[sublayer][channel]))
                    .sum();
                let x = if config.positive_film {
                    -pixel[channel]
                } else {
                    pixel[channel]
                };
                let mut axes = Vec::with_capacity(tables.point_count);
                let mut layer_values: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
                for point in 0..tables.point_count {
                    let base = (point * 3 + channel) * 4;
                    let axis = f64::from(tables.values[base]);
                    axes.push(if config.positive_film { -axis } else { axis });
                    for sublayer in 0..3 {
                        layer_values[sublayer].push(f64::from(tables.values[base + 1 + sublayer]));
                    }
                }
                for sublayer in 0..3 {
                    let fraction =
                        f64::from(config.density_max_layers[sublayer][channel]) / total_max;
                    let minimum = fraction * f64::from(config.density_min[channel]);
                    let maximum = f64::from(config.density_max_layers[sublayer][channel]) + minimum;
                    let density = interp_value(x, &axes, &layer_values[sublayer]) + minimum;
                    let probability = (density / maximum).clamp(1.0e-6, 1.0 - 1.0e-6);
                    // Saturation cancels against the compensated Poisson rate
                    // in the mean; it still controls particle-count variance.
                    result[channel] += probability * maximum;
                }
                result[channel] -= f64::from(config.density_min[channel]);
            }
            result
        })
        .collect()
}

#[test]
fn layered_grain_interpolates_sums_nine_sublayers_and_subtracts_total_minimum() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping layered grain test");
        return;
    };
    let tables = layered_test_tables();
    let config = LayeredConfig::default();
    let image = RgbImage::from_fn(128, 112, |x, y| {
        let base = 0.2 + ((x * 31 + y * 17) % 223) as f64 / 160.0;
        [base, 0.25 + 0.92 * base, 0.35 + 0.9 * base]
    });
    let output = run_layered(&harness, &image, &tables, &config);
    assert_eq!(output, run_layered(&harness, &image, &tables, &config));
    let expected = expected_layered_samples(&image, &tables, &config);
    let mut residuals = [Vec::new(), Vec::new(), Vec::new()];
    for channel in 0..3 {
        let actual = channel_values(&output, channel);
        let expected_channel = expected
            .iter()
            .map(|pixel| pixel[channel])
            .collect::<Vec<_>>();
        assert_sample_mean(
            &format!("nine-pass summed layered grain ch={channel}"),
            &actual,
            &expected_channel,
            0.009,
        );
        residuals[channel] = actual
            .iter()
            .zip(expected_channel)
            .map(|(actual, expected)| actual - expected)
            .collect();
    }
    for channel in 1..3 {
        assert!(correlation(&residuals[0], &residuals[channel]).abs() < 0.025);
    }

    let micro_config = LayeredConfig {
        micro_sigma_nm: 2000.0, // sigma=.2 > .05 at 10 um pixels
        ..config.clone()
    };
    let micro_output = run_layered(&harness, &image, &tables, &micro_config);
    assert_eq!(
        micro_output,
        run_layered(&harness, &image, &tables, &micro_config)
    );
    let mut micro_residuals = [Vec::new(), Vec::new(), Vec::new()];
    for channel in 0..3 {
        let actual = channel_values(&micro_output, channel);
        let expected_channel = expected
            .iter()
            .map(|pixel| pixel[channel])
            .collect::<Vec<_>>();
        // Mean-one lognormal clumping preserves the analytic layered mean while
        // adding variance. Averaging instead of summing nine passes fails here.
        assert!((mean(&actual) - mean(&expected_channel)).abs() < 0.02);
        micro_residuals[channel] = actual
            .iter()
            .zip(expected_channel)
            .map(|(actual, expected)| actual - expected)
            .collect();
    }
    for channel in 1..3 {
        // The shared micro factor is diluted by independent particle noise, but
        // it must dominate the common component instead of being channel-local.
        let shared = correlation(&micro_residuals[0], &micro_residuals[channel]);
        assert!(
            shared > 0.7,
            "microstructure must be one shared scalar field; got {shared}",
        );
    }
}

#[test]
fn layered_dye_cloud_and_final_blur_follow_their_active_contracts() {
    let direct = layered_dye_sigma(
        &LayeredConfig {
            dye_blur_um: 2.0,
            ..LayeredConfig::default()
        },
        0,
        0,
    )
    .unwrap();
    let total: f32 = (0..3)
        .map(|layer| LayeredConfig::default().density_max_layers[layer][0])
        .sum();
    let fraction = LayeredConfig::default().density_max_layers[0][0] / total;
    let particles = 10.0f32 * 10.0 * fraction / (0.2 * 1.0 * 3.0);
    let expected = 2.0
        * f64::from(
            (LayeredConfig::default().density_max_layers[0][0] + fraction * 0.03) / particles,
        )
        .sqrt();
    assert!((direct - expected).abs() < 1.0e-12);
    assert!(
        (direct - expected / 10.0).abs() > 0.1,
        "test must distinguish the forbidden pixel conversion"
    );

    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping layered blur GPU test");
        return;
    };
    let tables = layered_test_tables();
    let image = RgbImage::filled(56, 48, [1.0, 1.1, 1.25]);
    let config = LayeredConfig::default();
    let baseline = run_layered(&harness, &image, &tables, &config);
    let dyed = run_layered(
        &harness,
        &image,
        &tables,
        &LayeredConfig {
            // Exercise a resolvable per-layer sigma; small dye values are
            // correctly almost identity for the high-particle sublayers.
            dye_blur_um: 12.0,
            ..config.clone()
        },
    );
    assert_ne!(baseline, dyed);
    let before = high_frequency_energy(&baseline, image.width, image.height);
    let after_dye = high_frequency_energy(&dyed, image.width, image.height);
    eprintln!("layered high-frequency energy baseline={before:.6e}, dye={after_dye:.6e}");
    assert!(
        after_dye < before * 0.7,
        "dye-cloud blur did not smooth sublayers before summation"
    );

    let final_blurred = run_layered(
        &harness,
        &image,
        &tables,
        &LayeredConfig {
            grain_blur: 0.8,
            ..config.clone()
        },
    );
    let after_final = high_frequency_energy(&final_blurred, image.width, image.height);
    assert!(
        after_final < before * 0.7,
        "layered grain blur must run for every positive value"
    );

    let micro_base = LayeredConfig {
        micro_sigma_nm: 2500.0,
        micro_blur_um: 0.0,
        ..config.clone()
    };
    let micro_unblurred = run_layered(&harness, &image, &tables, &micro_base);
    let micro_at_threshold = run_layered(
        &harness,
        &image,
        &tables,
        &LayeredConfig {
            micro_blur_um: 4.0,
            ..micro_base.clone()
        },
    );
    let micro_blurred = run_layered(
        &harness,
        &image,
        &tables,
        &LayeredConfig {
            micro_blur_um: 9.0,
            ..micro_base
        },
    );
    // The former 0.4-pixel blur gate is gone: a sub-pixel physical clumping
    // blur is a valid field and changes the output continuously.
    assert_ne!(micro_unblurred, micro_at_threshold);
    assert_ne!(micro_at_threshold, micro_blurred);
    let energy_unblurred = high_frequency_energy(&micro_unblurred, image.width, image.height);
    let energy_blurred = high_frequency_energy(&micro_blurred, image.width, image.height);
    assert!(
        energy_blurred < energy_unblurred,
        "a larger physical clumping blur must remove high-frequency energy"
    );
}

#[test]
fn print_glare_is_one_lognormal_xyz_field_and_film_scan_is_a_strict_bypass() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping print-glare XYZ test");
        return;
    };
    let xyz = RgbImage::filled(144, 128, [0.025, 0.041, 0.063]);
    let illuminant = [0.95047, 1.0, 1.08883];
    let seed = 0xdead_beef_0123_4567;
    let output = run_glare(
        &harness,
        &xyz,
        GlareSurface::Print,
        true,
        0.65,
        0.35,
        0.0,
        illuminant,
        seed,
    );
    assert_eq!(
        output,
        run_glare(
            &harness,
            &xyz,
            GlareSurface::Print,
            true,
            0.65,
            0.35,
            0.0,
            illuminant,
            seed
        ),
    );
    let mut amounts = Vec::with_capacity(xyz.width * xyz.height);
    for (pixel, source) in xyz.data.as_chunks::<3>().0.iter().enumerate() {
        let mut scalar = [0.0f32; 3];
        for channel in 0..3 {
            let delta = output[pixel * 3 + channel] - source[channel] as f32;
            scalar[channel] = delta / illuminant[channel];
        }
        assert!(scalar[0] > 0.0);
        assert!(
            (scalar[0] - scalar[1]).abs() < 1.0e-7,
            "glare became independent per XYZ channel"
        );
        assert!(
            (scalar[0] - scalar[2]).abs() < 2.0e-7,
            "glare became independent per XYZ channel"
        );
        amounts.push(f64::from(scalar[0]));
    }
    assert_moments(
        "print glare amount/100",
        &amounts,
        0.0065,
        0.35 * 0.0065,
        0.00016,
        0.00020,
    );
    let sigma2 = (1.0f64 + 0.35 * 0.35).ln();
    let median = 0.0065 * (-0.5 * sigma2).exp();
    let below_median =
        amounts.iter().filter(|value| **value < median).count() as f64 / amounts.len() as f64;
    assert!(
        (below_median - 0.5).abs() < 0.014,
        "glare lognormal histogram {below_median}"
    );

    let blurred = run_glare(
        &harness,
        &xyz,
        GlareSurface::Print,
        true,
        0.65,
        0.35,
        0.85,
        illuminant,
        seed,
    );
    assert!(
        high_frequency_energy(&blurred, xyz.width, xyz.height)
            < high_frequency_energy(&output, xyz.width, xyz.height) * 0.7
    );
    let deterministic_roughness = run_glare(
        &harness,
        &xyz,
        GlareSurface::Print,
        true,
        0.65,
        0.0,
        0.0,
        illuminant,
        seed,
    );
    for (pixel, source) in xyz.data.as_chunks::<3>().0.iter().enumerate() {
        for channel in 0..3 {
            let expected = source[channel] as f32 + 0.0065 * illuminant[channel];
            assert!((deterministic_roughness[pixel * 3 + channel] - expected).abs() < 1.0e-7);
        }
    }

    let input_f32 = xyz
        .data
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();
    let film = run_glare(
        &harness,
        &xyz,
        GlareSurface::FilmScan,
        true,
        0.65,
        0.35,
        0.85,
        illuminant,
        seed,
    );
    assert_eq!(
        film, input_f32,
        "film scan must not generate or add print glare"
    );
    let inactive = run_glare(
        &harness,
        &xyz,
        GlareSurface::Print,
        false,
        0.65,
        0.35,
        0.0,
        illuminant,
        seed,
    );
    assert_eq!(inactive, input_f32);
    assert_ne!(
        output, input_f32,
        "active print glare must precede XYZ-to-RGB conversion"
    );
}
