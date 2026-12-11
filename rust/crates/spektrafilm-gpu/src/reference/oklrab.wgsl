// Output transform with Oklrab C_max lookup. Oklrab changes only the
// lightness coordinate used by the table; chroma and hue remain Oklab's a/b.
struct OutputParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    output_matrix: mat3x3<f32>,
    cat_matrix: mat3x3<f32>,
    knee: vec4<f32>,
    cctf: vec4<f32>,
    rgb_to_xyz: mat3x3<f32>,
    oklab_m2_inverse: mat3x3<f32>,
    oklab_m1_inverse: mat3x3<f32>,
    lightness: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OutputParams;
@group(0) @binding(1) var<storage, read> input_log_xyz: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var<storage, read> cmax_table: array<f32>;

const LOG10: f32 = 2.302585092994046;
const PI: f32 = 3.14159265358979323846;
const OKLRAB_K1: f32 = 0.206;
const OKLRAB_K2: f32 = 0.03;
const OKLRAB_K3: f32 = (1.0 + OKLRAB_K1) / (1.0 + OKLRAB_K2);

fn oklab_l_to_oklrab_lr(l: f32) -> f32 {
    let t = OKLRAB_K3 * l - OKLRAB_K1;
    return 0.5 * (t + sqrt(t * t + 4.0 * OKLRAB_K2 * OKLRAB_K3 * l));
}

fn oklrab_cmax_lookup(lightness_lr: f32, hue: f32) -> f32 {
    let lr = clamp(lightness_lr, 0.02, 1.0);
    let h_index = (hue + PI) / (2.0 * PI / 720.0);
    let h_floor = floor(h_index);
    let h_lo = u32(i32(h_floor) % 720 + 720) % 720u;
    let h_hi = (h_lo + 1u) % 720u;
    let h_fraction = h_index - h_floor;
    let l_index = (lr - 0.02) / (1.0 - 0.02) * 63.0;
    let l_lo = u32(clamp(i32(floor(l_index)), 0, 62));
    let l_hi = l_lo + 1u;
    let l_fraction = l_index - floor(l_index);
    let v00 = cmax_table[l_lo * 720u + h_lo];
    let v01 = cmax_table[l_lo * 720u + h_hi];
    let v10 = cmax_table[l_hi * 720u + h_lo];
    let v11 = cmax_table[l_hi * 720u + h_hi];
    return max(
        v00 * (1.0 - l_fraction) * (1.0 - h_fraction)
            + v01 * (1.0 - l_fraction) * h_fraction
            + v10 * l_fraction * (1.0 - h_fraction)
            + v11 * l_fraction * h_fraction,
        1e-9,
    );
}

fn reinhard_parameters(d: f32, threshold: f32, limit: f32, power: f32) -> f32 {
    if (d > threshold) {
        let scale = limit - threshold;
        let x = (d - threshold) / scale;
        return threshold + scale * x / pow(1.0 + pow(x, power), 1.0 / power);
    }
    return d;
}

fn reinhard_knee(d: f32) -> f32 {
    let threshold = params.knee.x;
    let limit = params.knee.y;
    let power = params.knee.z;
    if (d > threshold) {
        let scale = limit - threshold;
        let x = (d - threshold) / scale;
        return threshold + scale * x / pow(1.0 + pow(x, power), 1.0 / power);
    }
    return d;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    var xyz = vec3<f32>(input_log_xyz[base], input_log_xyz[base + 1u], input_log_xyz[base + 2u]);
    if ((params.flags & 2u) != 0u) {
        xyz = vec3<f32>(
            exp(input_log_xyz[base] * LOG10),
            exp(input_log_xyz[base + 1u] * LOG10),
            exp(input_log_xyz[base + 2u] * LOG10),
        );
    }
    if ((params.flags & 1u) != 0u) {
        xyz = params.cat_matrix * xyz;
    }
    var result = params.output_matrix * xyz;
    if ((params.flags & 8u) != 0u) {
        let lab = xyz_to_oklab(params.rgb_to_xyz * result);
        var lightness = lab.x;
        if ((params.flags & 32u) != 0u) {
            lightness = reinhard_parameters(
                lightness / params.lightness.w,
                params.lightness.x,
                params.lightness.y,
                params.lightness.z,
            ) * params.lightness.w;
        }
        let lightness_lr = oklab_l_to_oklrab_lr(lightness);
        let chroma = sqrt(lab.y * lab.y + lab.z * lab.z);
        let hue = atan2(lab.z, lab.y);
        let cmax = oklrab_cmax_lookup(lightness_lr, hue);
        let compressed = reinhard_knee(chroma / cmax) * cmax;
        result = params.output_matrix * oklab_to_xyz(
            vec3<f32>(lightness, compressed * cos(hue), compressed * sin(hue)),
            params.oklab_m2_inverse,
            params.oklab_m1_inverse,
        );
    }
    if ((params.flags & 4u) != 0u) {
        let ach = max(result.x, max(result.y, result.z));
        if (ach > 1e-12) {
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let distance = (ach - result[channel]) / ach;
                result[channel] = ach * (1.0 - reinhard_knee(distance));
            }
        }
    }
    let cctf = bitcast<u32>(params.cctf.x);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_rgb[base + channel] = encode_component(result[channel], cctf);
    }
}
