// Balanced three-layer grain.
//
// One kernel with a per-dispatch operation uniform: generate one channel/layer
// stochastic density plane, accumulate it into the shared accumulation plane,
// generate the microstructure clumping field, and finish the summed layers.
// The dye-cloud and microstructure blurs are sequenced by the host with the
// shared `spatial_filter.wgsl` kernel, so this shader keeps only pointwise work.
//
// The particle model is the scalar `layer_particle_model_2d` Poisson-thinning
// mean/variance, the same exact-thinning construction as `grain.wgsl`. The
// interpolation reproduces `interp_value`'s right-biased binary search over the
// normalized density-curve axes, with positive stocks negating both the input
// density and the axes.

struct GrainLayerParams {
    width: u32,
    height: u32,
    operation: u32,
    channel: u32,

    sublayer: u32,
    positive: u32,
    point_count: u32,
    overwrite: u32,

    seed_lo: u32,
    seed_hi: u32,
    micro_active: u32,
    micro_blurred: u32,

    pixel_size_um: f32,
    particle_area_um2: f32,
    particles: f32,
    fraction: f32,

    minimum: f32,
    maximum: f32,
    uniformity: f32,
    micro_sigma: f32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    micro_band_amp0: f32,
    micro_band_amp1: f32,
    micro_band_cell0: f32,
    micro_band_cell1: f32,
    micro_band_pad: f32,

    density_min: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: GrainLayerParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> work_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> accumulated: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read> layer_curves: array<f32>;
@group(0) @binding(6) var<storage, read> axes: array<f32>;
@group(0) @binding(7) var<storage, read> tile_origin: array<u32>;

const OP_LAYER_GENERATE: u32 = 0u;
const OP_LAYER_ACCUMULATE: u32 = 1u;
const OP_MICRO: u32 = 2u;
const OP_LAYER_FINISH: u32 = 3u;
const OP_LAYER_GENERATE_AND_ACCUMULATE: u32 = 4u;

const EFFECT_GRAIN: u32 = 0x47524149u;
const EFFECT_MICRO: u32 = 0x4d494352u;
const MAX_BALANCED_DRAWS: u32 = 128u;
// Largest f32 integer at or below u32::MAX, not the rounded 2^32 value.
const MAX_BALANCED_COUNT: f32 = 4294967040.0;
const TWO_PI: f32 = 6.2831853071795864769;
const INV_2_24: f32 = 0.000000059604644775390625;

fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p0 = a0 * b0; let p1 = a0 * b1; let p2 = a1 * b0; let p3 = a1 * b1;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    return vec2<u32>(p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u), (middle << 16u) | (p0 & 0xffffu));
}

fn philox(counter_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var counter = counter_in;
    var key = key_in;
    for (var round = 0u; round < 10u; round += 1u) {
        let product0 = mulhilo(0xd2511f53u, counter.x);
        let product1 = mulhilo(0xcd9e8d57u, counter.z);
        counter = vec4<u32>(product1.x ^ counter.y ^ key.x, product1.y, product0.x ^ counter.w ^ key.y, product0.y);
        key += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return counter;
}

fn philox_block(effect: u32, channel: u32, sublayer: u32, pixel: u32, block_index: u32) -> vec4<u32> {
    let coordinates = ((channel & 0xffffu) << 16u) | (sublayer & 0xffffu);
    return philox(
        vec4<u32>(effect, coordinates, pixel, block_index),
        vec2<u32>(params.seed_lo, params.seed_hi),
    );
}

fn uniform_from_u32(word: u32) -> f32 {
    return (f32(word >> 8u) + 0.5) * INV_2_24;
}

fn normal_draw_zero(effect: u32, channel: u32, sublayer: u32, pixel: u32) -> f32 {
    let block = philox_block(effect, channel, sublayer, pixel, 0u);
    let u1 = uniform_from_u32(block.x);
    let u2 = uniform_from_u32(block.y);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

// Exact Poisson-thinning mean/variance, matching grain.wgsl's bounded model.
fn balanced_poisson(lambda: f32, channel: u32, sublayer: u32, pixel: u32, valid: ptr<function, bool>) -> u32 {
    if (!finite_value(lambda)) {
        *valid = false;
        return 0u;
    }
    if (lambda <= 0.0) { return 0u; }
    if (lambda > MAX_BALANCED_COUNT) {
        *valid = false;
        return 0u;
    }
    if (lambda < 30.0) {
        let limit = exp(-lambda);
        var product = 1.0;
        var block = vec4<u32>(0u);
        for (var draw = 0u; draw < MAX_BALANCED_DRAWS; draw += 1u) {
            let lane = draw & 3u;
            if (lane == 0u) {
                block = philox_block(EFFECT_GRAIN, channel, sublayer, pixel, draw >> 2u);
            }
            product *= uniform_from_u32(block[lane]);
            if (product <= limit) { return draw; }
        }
        *valid = false;
        return 0u;
    }
    let z = normal_draw_zero(EFFECT_GRAIN, channel, sublayer, pixel);
    let estimate = max(0.0, lambda + sqrt(lambda) * z);
    if (!finite_value(estimate) || estimate > MAX_BALANCED_COUNT) {
        *valid = false;
        return 0u;
    }
    return u32(round(estimate));
}

fn axis_at(channel: u32, point: u32) -> f32 {
    let value = axes[channel * params.point_count + point];
    return select(value, -value, params.positive != 0u);
}

fn layer_value(channel: u32, layer: u32, point: u32) -> f32 {
    return layer_curves[(channel * 3u + layer) * params.point_count + point];
}

// Right-biased `interp_value`: exact binary search for the first `axis > x`,
// then linear interpolation inside the previous interval.
fn interp_layer(x: f32, channel: u32, layer: u32) -> f32 {
    let count = params.point_count;
    let first_axis = axis_at(channel, 0u);
    if (x <= first_axis) {
        return layer_value(channel, layer, 0u);
    }
    let last_axis = axis_at(channel, count - 1u);
    if (x >= last_axis) {
        return layer_value(channel, layer, count - 1u);
    }
    var left = 0u;
    var right = count;
    for (var step = 0u; step < 8u; step += 1u) {
        if (left >= right) { break; }
        let middle = left + (right - left) / 2u;
        if (axis_at(channel, middle) <= x) {
            left = middle + 1u;
        } else {
            right = middle;
        }
    }
    var index = left;
    if (index == 0u) { index = 1u; }
    let low = index - 1u;
    let low_axis = axis_at(channel, low);
    let high_axis = axis_at(channel, low + 1u);
    let span = high_axis - low_axis;
    let t = select(0.0, (x - low_axis) / span, span != 0.0);
    let low_value = layer_value(channel, layer, low);
    let high_value = layer_value(channel, layer, low + 1u);
    return low_value + t * (high_value - low_value);
}

fn particle_density(
    density: f32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    valid: ptr<function, bool>,
) -> f32 {
    let probability = clamp(density / params.maximum, 1.0e-6, 1.0 - 1.0e-6);
    let saturation = 1.0 - probability * params.uniformity * (1.0 - 1.0e-6);
    // Fold the thinning probability into the Poisson mean, matching the
    // bounded single-layer model (`grain.wgsl`) and preserving the density mean.
    let lambda = params.particles * probability / saturation;
    let developed = balanced_poisson(lambda, channel, sublayer, pixel, valid);
    return f32(developed) * (params.maximum / params.particles) * saturation;
}

// Physical-band Microstructure. One scalar field shared by all channels;
// lattice cells use the full-frame absolute pixel (tile origin included).
// Balanced admits no crop/upscale, so this is the absolute film coordinate. Two linear value-noise bands carry the Gaussian clumping
// covariance, with weights fitted host-side against the area-integrated model.
fn micro_cell_normal(ix: i32, iy: i32, band: u32) -> f32 {
    let key = (bitcast<u32>(ix) * 0x9E3779B1u)
        ^ (bitcast<u32>(iy) * 0x85EBCA77u)
        ^ (band * 0x27D4EB2Du);
    return normal_draw_zero(EFFECT_MICRO, band, 0u, key);
}

fn micro_value_noise(x_um: f32, y_um: f32, cell_um: f32, band: u32) -> f32 {
    let cx = x_um / cell_um;
    let cy = y_um / cell_um;
    let ix = i32(floor(cx));
    let iy = i32(floor(cy));
    let fx = cx - f32(ix);
    let fy = cy - f32(iy);
    let n00 = micro_cell_normal(ix, iy, band);
    let n10 = micro_cell_normal(ix + 1, iy, band);
    let n01 = micro_cell_normal(ix, iy + 1, band);
    let n11 = micro_cell_normal(ix + 1, iy + 1, band);
    let top = n00 + fx * (n10 - n00);
    let bottom = n01 + fx * (n11 - n01);
    return top + fy * (bottom - top);
}

fn micro_factor(x_um: f32, y_um: f32) -> f32 {
    if (params.micro_active == 0u || !(params.micro_variance > 0.0)) {
        return 1.0;
    }
    var z = params.micro_band_amp0 * micro_value_noise(x_um, y_um, params.micro_band_cell0, 0u);
    z += params.micro_band_amp1 * micro_value_noise(x_um, y_um, params.micro_band_cell1, 1u);
    let log_sigma = params.micro_log_sigma;
    return exp(-0.5 * log_sigma * log_sigma + log_sigma * params.micro_inv_std * z);
}

fn write_scalar(pixel: u32, value: f32) {
    work_a[pixel] = value;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let pixel = local_pos.y * params.width + local_pos.x;
    let rng_pixel = absolute.y * params.width + absolute.x;
    let base = pixel * 3u;

    if (params.operation == OP_LAYER_GENERATE
        || params.operation == OP_LAYER_GENERATE_AND_ACCUMULATE) {
        let channel = params.channel;
        let sublayer = params.sublayer;
        let raw = input[base + channel];
        let x = select(raw, -raw, params.positive != 0u);
        var out_value = bitcast<f32>(0x7fc00000u);
        if (finite_value(x)) {
            let density = interp_layer(x, channel, sublayer) + params.minimum;
            var valid = true;
            let value = particle_density(density, channel, sublayer, rng_pixel, &valid);
            if (valid
                && params.particles > 0.0 && finite_value(params.particles)
                && params.maximum > 0.0 && finite_value(params.maximum)
                && finite_value(value)) {
                out_value = value;
            }
        }
        if (params.operation == OP_LAYER_GENERATE_AND_ACCUMULATE) {
            let index = base + channel;
            if (params.overwrite != 0u) {
                accumulated[index] = out_value;
            } else {
                accumulated[index] = accumulated[index] + out_value;
            }
        } else {
            write_scalar(pixel, out_value);
        }
        return;
    }

    if (params.operation == OP_LAYER_ACCUMULATE) {
        let value = work_a[pixel];
        let index = base + params.channel;
        if (params.overwrite != 0u) {
            accumulated[index] = value;
        } else {
            accumulated[index] = accumulated[index] + value;
        }
        return;
    }

    if (params.operation == OP_MICRO) {
        let x_um = (f32(absolute.x) + 0.5) * params.pixel_size_um;
        let y_um = (f32(absolute.y) + 0.5) * params.pixel_size_um;
        work_a[pixel] = micro_factor(x_um, y_um);
        return;
    }

    if (params.operation == OP_LAYER_FINISH) {
        var micro = 1.0;
        if (params.micro_active != 0u) {
            let x_um = (f32(absolute.x) + 0.5) * params.pixel_size_um;
            let y_um = (f32(absolute.y) + 0.5) * params.pixel_size_um;
            micro = micro_factor(x_um, y_um);
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var value = accumulated[base + channel];
            if (params.micro_active != 0u) {
                value *= micro;
            }
            output[base + channel] = value - params.density_min[channel];
        }
        return;
    }
}
