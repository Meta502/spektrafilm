use spektrafilm::color::{chromatic_adaptation_matrix, find_rgb_space, xyz_to_xy};
use spektrafilm::error::Result;
use spektrafilm::generated_data::{CMFS, MALLETT2019_BASIS};
use spektrafilm::model::color_filters::{compute_band_pass_filter, DichroicFilters};
use spektrafilm::model::conversions::illuminant_xyz;
use spektrafilm::model::illuminants::standard_illuminant;
use spektrafilm::model::input_adjust::luminance_weights;
use spektrafilm::model::microstructure;
use spektrafilm::params::RuntimePhotoParams;

use crate::reference::{cctf_id, shader_matrix};

use super::calibration::ScannerCalibration;
use super::{require, unsupported};

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TableLayout {
    pub offsets: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BaseParams {
    pub width: u32,
    pub height: u32,
    pub point_count: u32,
    pub operation: u32,
    pub grade: [f32; 4],
    pub luminance_weights: [f32; 4],
    pub exposure: [f32; 4],
    pub input_matrix: [[f32; 4]; 3],
    pub adaptation_matrix: [[f32; 4]; 3],
    pub output_matrix: [[f32; 4]; 3],
    pub mallett_matrix: [[f32; 4]; 3],
    pub midgray_divisor: [f32; 4],
    pub layout: TableLayout,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GrainParams {
    pub width: u32,
    pub height: u32,
    pub repetitions: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub channel: u32,
    pub sublayer: u32,
    pub draw: u32,
    pub pixel_size_um: f32,
    pub particle_area_um2: f32,
    pub reserved0: f32,
    pub reserved1: f32,
    pub density_min: [f32; 4],
    pub density_max: [f32; 4],
    pub particle_scale: [f32; 4],
    pub uniformity: [f32; 4],
}

/// Per-dispatch uniform for the layered grain shader. `operation` selects the
/// generate/accumulate/micro/finish branch; the remaining fields are the static
/// part of one channel/layer pass. `density_min` is the vec4-aligned tail so the
/// shared struct can also carry the finish pass.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GrainLayerParams {
    pub width: u32,
    pub height: u32,
    pub operation: u32,
    pub channel: u32,
    pub sublayer: u32,
    pub positive: u32,
    pub point_count: u32,
    pub overwrite: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub micro_active: u32,
    pub micro_blurred: u32,
    pub pixel_size_um: f32,
    pub particle_area_um2: f32,
    pub particles: f32,
    pub fraction: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub uniformity: f32,
    pub micro_sigma: f32,
    pub micro_variance: f32,
    pub micro_log_sigma: f32,
    pub micro_inv_std: f32,
    pub micro_band_amp0: f32,
    pub micro_band_amp1: f32,
    pub micro_band_cell0: f32,
    pub micro_band_cell1: f32,
    pub micro_band_pad: f32,
    pub density_min: [f32; 4],
}

pub(super) const GRAIN_LAYER_GENERATE: u32 = 0;
pub(super) const GRAIN_LAYER_ACCUMULATE: u32 = 1;
pub(super) const GRAIN_LAYER_FINISH: u32 = 3;

/// Host-side preparation for the three-layer grain model.
pub(super) struct LayeredGrain {
    /// `[channel][layer][point]`, raw layer densities (no minimum added).
    pub layer_curves: Vec<f32>,
    /// `[channel][point]`, film density curve minus its channel minimum.
    pub axes: Vec<f32>,
    /// One static uniform per channel-major `(channel, layer)` pass.
    pub generate: Vec<GrainLayerParams>,
    pub accumulate: Vec<GrainLayerParams>,
    pub finish: GrainLayerParams,
    /// Per `(channel, layer)` dye-cloud filter sigma in pixels, if active.
    pub dye_sigmas: Vec<Option<f64>>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct OutputParams {
    pub width: u32,
    pub height: u32,
    pub film_point_count: u32,
    pub print_point_count: u32,
    /// Selects the exact non-uniform print-curve lattice search. The uniform
    /// branch keeps the original index arithmetic bit-identical.
    pub curve_search: u32,
    /// Alignment padding to the next sixteen-byte uniform member.
    pub curve_search_padding: [u32; 3],
    pub filter_cc: [f32; 4],
    pub preflash_cc_exposure: [f32; 4],
    pub print_exposure: [f32; 4],
    pub output_matrix: [[f32; 4]; 3],
    pub cat_matrix: [[f32; 4]; 3],
    pub controls: [f32; 4],
    pub layout: TableLayout,
}

pub(super) struct HostTables {
    pub values: Vec<f32>,
    pub layout: TableLayout,
}

impl HostTables {
    pub(super) fn frame_bytes(&self) -> u64 {
        std::mem::size_of_val(self.values.as_slice()) as u64
    }
}

fn pushed(tables: &mut Vec<f32>, values: impl IntoIterator<Item = f32>) {
    tables.extend(values);
}

fn vec4(values: [f64; 3]) -> [f32; 4] {
    [values[0] as f32, values[1] as f32, values[2] as f32, 0.0]
}

pub(super) fn fitted_print_curves(parameters: &RuntimePhotoParams) -> Vec<[f64; 3]> {
    spektrafilm::model::morph_curves::apply_print_curves_morph(
        &parameters.print.data.log_exposure,
        &parameters.print.data.density_curves_model,
        &parameters.print_render.density_curves_morph,
        &parameters.print.info.kind,
    )
}

/// True when the stored print log-exposure axes form the uniform lattice the
/// original output shader interpolates by index. Colour `cdfs` papers use an
/// exact lattice; the monochrome `norm_cdfs` paper stores rounded axes, so the
/// shader falls back to the exact binary search.
pub(super) fn print_lattice_is_uniform(axes: &[f64]) -> bool {
    if axes.len() < 2 {
        return false;
    }
    let step = (axes[axes.len() - 1] - axes[0]) / (axes.len() - 1) as f64;
    let tolerance = step.abs() * 1e-6;
    axes.iter()
        .enumerate()
        .all(|(index, axis)| (*axis - (axes[0] + step * index as f64)).abs() <= tolerance)
}

pub(super) fn input_transfer_id(parameters: &RuntimePhotoParams) -> Result<u32> {
    if !parameters.io.input_cctf_decoding {
        return Ok(0);
    }
    let space = find_rgb_space(&parameters.io.input_color_space)?;
    transfer_id(space.cctf_decoding, "input")
}

fn transfer_id(name: Option<&str>, direction: &str) -> Result<u32> {
    match name {
        None | Some("linear_function") => Ok(0),
        Some(name) => {
            let id = cctf_id(Some(name));
            require(
                id != 0,
                match direction {
                    "input" => "input CCTF has no bounded implementation",
                    _ => "output CCTF has no bounded implementation",
                },
            )?;
            Ok(id)
        }
    }
}

fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = a[row][0] * b[0][col] + a[row][1] * b[1][col] + a[row][2] * b[2][col];
        }
    }
    out
}

pub(super) fn base_params(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
    operation: u32,
    layout: TableLayout,
    calibration: Option<&ScannerCalibration>,
) -> Result<BaseParams> {
    let mut sensitivity: Vec<Vec<f64>> = parameters
        .film
        .data
        .log_sensitivity
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| {
                    if value.is_nan() {
                        0.0
                    } else {
                        10.0f64.powf(*value)
                    }
                })
                .collect()
        })
        .collect();
    let reference_illuminant = standard_illuminant(&parameters.film.info.reference_illuminant)?;
    // UV/IR band-pass filtering is baked into the recovery basis exactly as
    // `FilmingStage::rgb_to_film_raw` does for mallett2019. The filter divides
    // by the filtered/denominator ratio per channel before the basis
    // integration, so no per-pixel band loop is needed here.
    if parameters.camera.filter_uv[0] > 0.0 || parameters.camera.filter_ir[0] > 0.0 {
        let band =
            compute_band_pass_filter(parameters.camera.filter_uv, parameters.camera.filter_ir);
        let mut norm = [0.0f64; 3];
        let mut denom = [0.0f64; 3];
        for band_index in 0..81 {
            for channel in 0..3 {
                norm[channel] += sensitivity[band_index][channel]
                    * band[band_index]
                    * reference_illuminant[band_index];
                denom[channel] +=
                    sensitivity[band_index][channel] * reference_illuminant[band_index];
            }
        }
        for band_index in 0..81 {
            for channel in 0..3 {
                let normalization = if denom[channel] != 0.0 {
                    norm[channel] / denom[channel]
                } else {
                    1.0
                };
                sensitivity[band_index][channel] *= band[band_index] / normalization;
            }
        }
    }
    let mut mallett_matrix = [[0.0; 3]; 3];
    let mut midgray = [0.0; 3];
    for band in 0..81 {
        for basis in 0..3 {
            for channel in 0..3 {
                mallett_matrix[basis][channel] += MALLETT2019_BASIS[band][basis]
                    * reference_illuminant[band]
                    * sensitivity[band][channel];
            }
        }
        for channel in 0..3 {
            midgray[channel] += reference_illuminant[band] * 0.184 * sensitivity[band][channel];
        }
    }
    let input_space = find_rgb_space(&parameters.io.input_color_space)?;
    let linear_srgb = find_rgb_space("sRGB")?;
    let adaptation =
        chromatic_adaptation_matrix(input_space.whitepoint, linear_srgb.whitepoint, "CAT02")?;
    let weights = luminance_weights(&parameters.io.input_color_space)?;
    let input_transfer = if parameters.io.input_cctf_decoding {
        transfer_id(input_space.cctf_decoding, "input")?
    } else {
        0
    };
    let adjustment = &parameters.input_adjust;
    // Black/white calibration multiplies linear film exposure before the log
    // and curve lookup, matching the scalar filming stage. Positive stocks
    // scan the film, so this is the only exposure point that branch uses.
    let film_exposure = if operation == 0 || operation == 2 {
        calibration
            .map(|calibration| calibration.film_exposure as f64)
            .unwrap_or(1.0)
    } else {
        1.0
    };
    // Fold `output_matrix * adaptation_matrix * input_matrix` once in f64 on
    // the host so `base.wgsl` runs a single 3x3 matmul per pixel.
    let combined_color = mul_mat3(
        &linear_srgb.matrix_xyz_to_rgb,
        &mul_mat3(&adaptation, &input_space.matrix_rgb_to_xyz),
    );
    Ok(BaseParams {
        width: u32::try_from(width).map_err(|_| unsupported("width exceeds u32 indexing"))?,
        height: u32::try_from(height).map_err(|_| unsupported("height exceeds u32 indexing"))?,
        point_count: parameters.film.data.log_exposure.len() as u32,
        operation,
        grade: [
            adjustment.saturation as f32,
            adjustment.contrast as f32,
            2.0f32.powf(adjustment.brightness_ev as f32),
            f32::from_bits(input_transfer),
        ],
        luminance_weights: vec4(weights),
        exposure: [
            2.0f32.powf(parameters.camera.exposure_compensation_ev as f32) * film_exposure as f32,
            u8::from(parameters.io.input_cctf_decoding && !adjustment.is_identity()) as f32,
            u8::from(parameters.io.input_cctf_decoding && adjustment.is_identity()) as f32,
            0.0,
        ],
        input_matrix: shader_matrix(combined_color),
        adaptation_matrix: shader_matrix(adaptation),
        output_matrix: shader_matrix(linear_srgb.matrix_xyz_to_rgb),
        mallett_matrix: shader_matrix(mallett_matrix),
        midgray_divisor: [midgray[1] as f32, 0.0, 0.0, 0.0],
        layout,
    })
}

/// Normalized scan illuminant XYZ for the active scan surface.
///
/// Positive stocks are scanned on the film itself; negative stocks are scanned
/// through the print. Print glare adds this same illuminant, so both the output
/// transform and the glare stage must derive it from one owner.
pub(super) fn scan_illuminant_xyz(parameters: &RuntimePhotoParams) -> Result<(f64, [f64; 3])> {
    let scan_profile = if parameters.io.scan_film {
        &parameters.film
    } else {
        &parameters.print
    };
    let scan_illuminant = standard_illuminant(&scan_profile.info.viewing_illuminant)?;
    let normalization = 1.0
        / scan_illuminant
            .iter()
            .enumerate()
            .map(|(index, value)| value * CMFS[index][1])
            .sum::<f64>();
    Ok((
        normalization,
        illuminant_xyz(&scan_illuminant).map(|value| value * normalization),
    ))
}

pub(super) fn output_params(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
    layout: TableLayout,
    calibration: Option<&ScannerCalibration>,
) -> Result<OutputParams> {
    let (normalization, illuminant) = scan_illuminant_xyz(parameters)?;
    let illuminant_xy = xyz_to_xy(illuminant);
    let output_space = find_rgb_space(&parameters.io.output_color_space)?;
    let adaptation = if illuminant_xy == output_space.whitepoint {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        chromatic_adaptation_matrix(illuminant_xy, output_space.whitepoint, "CAT02")?
    };
    let output_transfer = if parameters.io.output_cctf_encoding {
        transfer_id(output_space.cctf_encoding, "output")?
    } else {
        0
    };
    Ok(OutputParams {
        width: width as u32,
        height: height as u32,
        film_point_count: parameters.film.data.log_exposure.len() as u32,
        print_point_count: parameters.print.data.log_exposure.len() as u32,
        curve_search: u32::from(!print_lattice_is_uniform(
            &parameters.print.data.log_exposure,
        )),
        curve_search_padding: [0; 3],
        filter_cc: [
            parameters.enlarger.c_filter_neutral as f32,
            (parameters.enlarger.m_filter_neutral + parameters.enlarger.m_filter_shift) as f32,
            (parameters.enlarger.y_filter_neutral + parameters.enlarger.y_filter_shift) as f32,
            0.0,
        ],
        preflash_cc_exposure: [
            parameters.enlarger.c_filter_neutral as f32,
            (parameters.enlarger.m_filter_neutral + parameters.enlarger.preflash_m_filter_shift)
                as f32,
            (parameters.enlarger.y_filter_neutral + parameters.enlarger.preflash_y_filter_shift)
                as f32,
            parameters.enlarger.preflash_exposure as f32,
        ],
        print_exposure: [
            (parameters.enlarger.print_exposure
                * calibration
                    .map(|calibration| calibration.print_exposure as f64)
                    .unwrap_or(1.0)) as f32,
            u8::from(parameters.enlarger.normalize_print_exposure) as f32,
            u8::from(parameters.enlarger.print_exposure_compensation) as f32,
            f32::from_bits(output_transfer),
        ],
        output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
        cat_matrix: shader_matrix(adaptation),
        controls: [
            normalization as f32,
            u8::from(illuminant_xy != output_space.whitepoint) as f32,
            0.0,
            0.0,
        ],
        layout,
    })
}

pub(super) fn tables(parameters: &RuntimePhotoParams) -> Result<HostTables> {
    let film_points = parameters.film.data.log_exposure.len();
    require(
        parameters.film.data.density_curves.len() == film_points
            && parameters
                .film
                .data
                .density_curves
                .iter()
                .all(|row| row.len() == 3),
        "film profile curves must be RGB and complete",
    )?;
    require(
        parameters.film.data.channel_density.len() == 81
            && parameters.film.data.base_density.len() == 81
            && parameters.print.data.log_sensitivity.len() == 81
            && parameters.print.data.channel_density.len() == 81
            && parameters.print.data.base_density.len() == 81,
        "profiles require complete 81-band spectral tables",
    )?;
    let gamma = parameters.film_render.density_curve_gamma;
    let model = &parameters.print.data.density_curves_model;
    require(
        model.centers.len() == 3
            && model.amplitudes.len() == 3
            && model.sigmas.len() == 3
            && model.centers.iter().all(|row| row.len() == 3)
            && model.amplitudes.iter().all(|row| row.len() == 3)
            && model.sigmas.iter().all(|row| row.len() == 3),
        "the bounded print model requires three RGB channels and three layers",
    )?;
    require(
        gamma.is_finite() && gamma > 0.0,
        "film density-curve gamma must be finite and positive",
    )?;
    let mut minima = [f64::INFINITY; 3];
    for row in &parameters.film.data.density_curves {
        for channel in 0..3 {
            minima[channel] = minima[channel].min(row[channel]);
        }
    }
    let mut values = Vec::new();
    let mut offsets = [0u32; 16];
    offsets[0] = values.len() as u32;
    for channel in 0..3 {
        pushed(
            &mut values,
            parameters
                .film
                .data
                .log_exposure
                .iter()
                .map(|exposure| (exposure / gamma) as f32),
        );
        let _ = channel;
    }
    offsets[1] = values.len() as u32;
    for channel in 0..3 {
        pushed(
            &mut values,
            parameters
                .film
                .data
                .density_curves
                .iter()
                .map(|row| (row[channel] - minima[channel]) as f32),
        );
    }
    offsets[2] = values.len() as u32;
    for channel in 0..3 {
        pushed(
            &mut values,
            parameters
                .film
                .data
                .density_curves
                .iter()
                .map(|row| row[channel] as f32),
        );
    }
    macro_rules! spectral {
        ($slot:expr, $data:expr) => {{
            offsets[$slot] = values.len() as u32;
            pushed(&mut values, $data.into_iter().map(|value| value as f32));
        }};
    }
    spectral!(3, parameters.film.data.channel_density.concat());
    spectral!(4, parameters.film.data.base_density.clone());
    spectral!(
        5,
        parameters
            .print
            .data
            .log_sensitivity
            .concat()
            .into_iter()
            .map(|value| if value.is_nan() {
                0.0
            } else {
                10.0f64.powf(value)
            })
            .collect::<Vec<_>>()
    );
    spectral!(6, standard_illuminant(&parameters.enlarger.illuminant)?);
    let filters = DichroicFilters::new("custom")?;
    spectral!(7, filters.filters.concat());
    offsets[8] = values.len() as u32;
    pushed(
        &mut values,
        parameters
            .print
            .data
            .log_exposure
            .iter()
            .map(|value| *value as f32),
    );
    offsets[9] = values.len() as u32;
    // The print curve interpolation is selected at draw time: exact uniform
    // index arithmetic for `cdfs` papers, and an exact-axis binary search for
    // the rounded `norm_cdfs` monochrome paper. Both consume these stored axes.
    let print_curves = fitted_print_curves(parameters);
    for channel in 0..3 {
        pushed(
            &mut values,
            print_curves.iter().map(|row| row[channel] as f32),
        );
    }
    spectral!(10, parameters.print.data.channel_density.concat());
    spectral!(11, parameters.print.data.base_density.clone());
    spectral!(
        12,
        standard_illuminant(&parameters.print.info.viewing_illuminant)?
    );
    spectral!(
        13,
        CMFS.iter()
            .flat_map(|response| response.map(|value| value as f32))
    );
    Ok(HostTables {
        values,
        layout: TableLayout { offsets },
    })
}

pub(super) fn pixel_size_um(parameters: &RuntimePhotoParams, width: usize, height: usize) -> f64 {
    parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64
}

pub(super) fn grain_params(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
    seed: u64,
) -> Result<GrainParams> {
    let grain = &parameters.film_render.grain;
    let mut maxima = [f64::NEG_INFINITY; 3];
    for row in &parameters.film.data.density_curves {
        for channel in 0..3 {
            maxima[channel] = maxima[channel].max(row[channel]);
        }
    }
    let density_min = grain.density_min;
    let minima =
        parameters
            .film
            .data
            .density_curves
            .iter()
            .fold([f64::INFINITY; 3], |mut minima, row| {
                for channel in 0..3 {
                    minima[channel] = minima[channel].min(row[channel]);
                }
                minima
            });
    let density_max = [
        grain.density_min[0] + maxima[0] - minima[0],
        grain.density_min[1] + maxima[1] - minima[1],
        grain.density_min[2] + maxima[2] - minima[2],
    ];
    require(
        grain.particle_area_um2.is_finite()
            && grain.particle_area_um2 > 0.0
            && grain
                .particle_scale
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
            && grain
                .uniformity
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
        "grain requires finite positive particle parameters",
    )?;
    Ok(GrainParams {
        width: width as u32,
        height: height as u32,
        repetitions: grain.n_sub_layers.max(1) as u32,
        seed_lo: seed as u32,
        seed_hi: (seed >> 32) as u32,
        channel: 0,
        sublayer: 0,
        draw: 0,
        pixel_size_um: pixel_size_um(parameters, width, height) as f32,
        particle_area_um2: grain.particle_area_um2 as f32,
        reserved0: 0.0,
        reserved1: 0.0,
        density_min: vec4(density_min),
        density_max: vec4(density_max),
        particle_scale: vec4(grain.particle_scale),
        uniformity: vec4(grain.uniformity),
    })
}

fn nanmax(values: impl Iterator<Item = f64>) -> f64 {
    values
        .filter(|value| !value.is_nan())
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Prepare the scalar three-layer grain model for the bounded GPU path.
///
/// This is the host side of `apply_grain_to_density_layers_streamed`: normalized
/// density-curve axes, raw per-layer curves, fractions/minima/maxima from the raw
/// layer maxima, and the dye-cloud/microstructure filter geometry. It returns
/// `None` for the single-layer model, which keeps the existing `grain.wgsl` path.
pub(super) fn layered_grain(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
    seed: u64,
) -> Result<Option<LayeredGrain>> {
    let grain = &parameters.film_render.grain;
    if !grain.active || !grain.sublayers_active {
        return Ok(None);
    }
    let point_count = parameters.film.data.log_exposure.len();
    let curves = &parameters.film.data.density_curves;
    let layers = &parameters.film.data.density_curves_layers;
    require(
        curves.len() == point_count && layers.len() == point_count && point_count > 0,
        "layered grain requires a complete density-curve table",
    )?;
    require(
        layers
            .iter()
            .all(|row| row.len() == 3 && row.iter().all(|channel| channel.len() == 3)),
        "layered grain requires RGB × three-sublayer density curves",
    )?;
    require(
        grain.particle_area_um2.is_finite()
            && grain.particle_area_um2 > 0.0
            && grain
                .particle_scale
                .iter()
                .chain(grain.particle_scale_layers.iter())
                .all(|value| value.is_finite() && *value > 0.0)
            && grain
                .uniformity
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
        "layered grain requires finite positive particle parameters",
    )?;
    let pixel_size = pixel_size_um(parameters, width, height);
    let pixel_area = pixel_size * pixel_size;
    let minima = curves.iter().fold([f64::INFINITY; 3], |mut minima, row| {
        for channel in 0..3 {
            minima[channel] = minima[channel].min(row[channel]);
        }
        minima
    });
    let mut maxima = [[f64::NEG_INFINITY; 3]; 3];
    for (layer, channel_maxima) in maxima.iter_mut().enumerate() {
        for (channel, maximum) in channel_maxima.iter_mut().enumerate() {
            *maximum = nanmax(layers.iter().map(|row| row[layer][channel]));
        }
    }
    let mut totals = [0.0f64; 3];
    for channel in 0..3 {
        totals[channel] = (0..3).map(|layer| maxima[layer][channel]).sum();
    }

    let mut axes = vec![0.0f32; 3 * point_count];
    let mut layer_curves = vec![0.0f32; 9 * point_count];
    for channel in 0..3 {
        for point in 0..point_count {
            axes[channel * point_count + point] = (curves[point][channel] - minima[channel]) as f32;
        }
        for layer in 0..3 {
            for point in 0..point_count {
                layer_curves[(channel * 3 + layer) * point_count + point] =
                    layers[point][layer][channel] as f32;
            }
        }
    }

    let positive = u32::from(parameters.film.is_positive());
    let density_min = [
        grain.density_min[0] as f32,
        grain.density_min[1] as f32,
        grain.density_min[2] as f32,
        0.0,
    ];
    let pixel_size_um = pixel_size as f32;
    let particle_area_um2 = grain.particle_area_um2 as f32;
    let mut generate = Vec::with_capacity(9);
    let mut accumulate = Vec::with_capacity(9);
    let mut dye_sigmas = Vec::with_capacity(9);
    for channel in 0..3 {
        for layer in 0..3 {
            let fraction = if totals[channel] != 0.0 {
                maxima[layer][channel] / totals[channel]
            } else {
                0.0
            };
            let minimum = fraction * grain.density_min[channel];
            let maximum = maxima[layer][channel] + minimum;
            let particles = pixel_area * fraction
                / (grain.particle_area_um2
                    * grain.particle_scale[channel]
                    * grain.particle_scale_layers[layer]);
            let common = GrainLayerParams {
                width: width as u32,
                height: height as u32,
                operation: GRAIN_LAYER_GENERATE,
                channel: channel as u32,
                sublayer: layer as u32,
                positive,
                point_count: point_count as u32,
                overwrite: u32::from(layer == 0),
                seed_lo: seed as u32,
                seed_hi: (seed >> 32) as u32,
                micro_active: 0,
                micro_blurred: 0,
                pixel_size_um,
                particle_area_um2,
                particles: particles as f32,
                fraction: fraction as f32,
                minimum: minimum as f32,
                maximum: maximum as f32,
                uniformity: grain.uniformity[channel] as f32,
                micro_sigma: 0.0,
                micro_variance: 0.0,
                micro_log_sigma: 0.0,
                micro_inv_std: 0.0,
                micro_band_amp0: 0.0,
                micro_band_amp1: 0.0,
                micro_band_cell0: 0.0,
                micro_band_cell1: 0.0,
                micro_band_pad: 0.0,
                density_min,
            };
            generate.push(common);
            accumulate.push(GrainLayerParams {
                operation: GRAIN_LAYER_ACCUMULATE,
                ..common
            });
            let sigma = if grain.blur_dye_clouds_um > 0.0 {
                let sigma = grain.blur_dye_clouds_um * (maximum / particles).sqrt();
                (sigma.is_finite() && sigma > 0.0).then_some(sigma)
            } else {
                None
            };
            dye_sigmas.push(sigma);
        }
    }

    let micro = microstructure::bands(grain.micro_structure, pixel_size);
    let micro_active = micro.active();
    let gpu = micro.gpu_values();
    let finish = GrainLayerParams {
        width: width as u32,
        height: height as u32,
        operation: GRAIN_LAYER_FINISH,
        channel: 0,
        sublayer: 0,
        positive,
        point_count: point_count as u32,
        overwrite: 0,
        seed_lo: seed as u32,
        seed_hi: (seed >> 32) as u32,
        micro_active: u32::from(micro_active),
        micro_blurred: 0,
        pixel_size_um,
        particle_area_um2,
        particles: 0.0,
        fraction: 0.0,
        minimum: 0.0,
        maximum: 0.0,
        uniformity: 0.0,
        micro_sigma: 0.0,
        micro_variance: gpu.variance,
        micro_log_sigma: gpu.log_sigma,
        micro_inv_std: gpu.inv_std,
        micro_band_amp0: gpu.band_amplitude[0],
        micro_band_amp1: gpu.band_amplitude[1],
        micro_band_cell0: gpu.band_cell_um[0],
        micro_band_cell1: gpu.band_cell_um[1],
        micro_band_pad: 0.0,
        density_min,
    };
    Ok(Some(LayeredGrain {
        layer_curves,
        axes,
        generate,
        accumulate,
        finish,
        dye_sigmas,
    }))
}
