// Compress linear output RGB in CAM16-UCS using the device-resident C_max table.

@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var<storage, read> cmax_table: array<f32>;

fn cam16_cmax_lookup(lightness: f32, hue: f32) -> f32 {
    let l = clamp(lightness, params.domain.x, params.domain.y);
    let h_index = (hue + CAM16_PI) / (2.0 * CAM16_PI / 720.0);
    let h_floor = floor(h_index);
    let h_lo = u32((i32(h_floor) % 720 + 720) % 720);
    let h_hi = (h_lo + 1u) % 720u;
    let h_fraction = h_index - h_floor;
    let l_index = (l - params.domain.x) / (params.domain.y - params.domain.x) * 63.0;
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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    let rgb = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    let jab = cam16_xyz_to_ucs(params.rgb_to_xyz * rgb);
    var jp = jab.x;
    if (params.lightness.w != 0.0) {
        jp = cam16_reinhard(
            jp / params.domain.w,
            params.lightness.x,
            params.lightness.y,
            params.lightness.z,
        ) * params.domain.w;
    }
    let chroma = sqrt(jab.y * jab.y + jab.z * jab.z);
    let hue = atan2(jab.z, jab.y);
    let cmax = cam16_cmax_lookup(jp, hue);
    let compressed = cam16_reinhard(
        chroma / cmax,
        params.knee.x,
        params.knee.y,
        params.knee.z,
    ) * cmax;
    let reconstructed = vec3<f32>(jp, compressed * cos(hue), compressed * sin(hue));
    let result = params.xyz_to_rgb * cam16_ucs_to_xyz(reconstructed);
    output_rgb[base] = result.x;
    output_rgb[base + 1u] = result.y;
    output_rgb[base + 2u] = result.z;
}
