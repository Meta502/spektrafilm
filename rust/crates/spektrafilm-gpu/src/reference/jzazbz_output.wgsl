// Reference JzAzBz output gamut compression from linear RGB to linear RGB.

struct JzOutputParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    rgb_to_xyz: mat3x3<f32>,
    xyz_to_rgb: mat3x3<f32>,
    xyz_to_lms: mat3x3<f32>,
    lms_to_xyz: mat3x3<f32>,
    izazbz_to_lms_p: mat3x3<f32>,
    knee: vec4<f32>,
    lightness: vec4<f32>,
    grid: vec4<f32>,
    rgb_to_xyz_residual: mat3x3<f32>,
    xyz_to_rgb_residual: mat3x3<f32>,
    xyz_to_lms_residual: mat3x3<f32>,
    lms_to_xyz_residual: mat3x3<f32>,
    izazbz_to_lms_p_residual: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> params: JzOutputParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var<storage, read> cmax_table: array<f32>;

fn jz_cmax_lookup(lightness: f32, hue: f32) -> f32 {
    let l = clamp(lightness, params.grid.x, params.grid.y);
    let h_index = (hue - params.grid.z) / (params.grid.w / 720.0);
    let h_floor = floor(h_index);
    let h_lo = u32(i32(h_floor) % 720 + 720) % 720u;
    let h_hi = (h_lo + 1u) % 720u;
    let h_fraction = h_index - h_floor;
    let l_index = (l - params.grid.x) / (params.grid.y - params.grid.x) * 63.0;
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

fn jz_reinhard(value: f32, threshold: f32, limit: f32, power: f32) -> f32 {
    if (value > threshold) {
        let scale = limit - threshold;
        let x = (value - threshold) / scale;
        return threshold + scale * x / pow(1.0 + pow(x, power), 1.0 / power);
    }
    return value;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    jz_checkpoint_index = gid.y * params.width + gid.x;
    let base = jz_checkpoint_index * 3u;
    let rgb = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    var jab = jz_accurate_xyz_to_jab(
        rgb,
        params.rgb_to_xyz,
        params.rgb_to_xyz_residual,
        params.xyz_to_lms,
        params.xyz_to_lms_residual,
    );
    if ((params.flags & 1u) != 0u) {
        jab.x = jz_reinhard(
            jab.x / params.lightness.w,
            params.lightness.x,
            params.lightness.y,
            params.lightness.z,
        ) * params.lightness.w;
    }
    let chroma = sqrt(jab.y * jab.y + jab.z * jab.z);
    let hue = atan2(jab.z, jab.y);
    let cmax = jz_cmax_lookup(jab.x, hue);
    let compressed = jz_reinhard(
        chroma / cmax,
        params.knee.x,
        params.knee.y,
        params.knee.z,
    ) * cmax;
    let jab_new = vec3<f32>(jab.x, compressed * cos(hue), compressed * sin(hue));
    let xyz_new = jz_accurate_jab_to_xyz_unit(
        jab_new,
        params.lms_to_xyz,
        params.lms_to_xyz_residual,
        params.izazbz_to_lms_p,
        params.izazbz_to_lms_p_residual,
    );
    let result = jz_accurate_xyz_to_rgb(xyz_new, params.xyz_to_rgb, params.xyz_to_rgb_residual);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_rgb[base + channel] = result[channel];
    }
}
