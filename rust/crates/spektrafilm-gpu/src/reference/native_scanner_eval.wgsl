// Apply the original sequential PCHIP/Hermite axes. This is deliberately not
// trilinear or tetrahedral interpolation: X Hermites feed Y Hermites, whose
// results feed the final Z Hermite with interpolated native axis slopes.

@group(0) @binding(0) var<uniform> params: NativeScannerParams;
@group(0) @binding(1) var<storage, read> input_cmy: array<f32>;
@group(0) @binding(2) var<storage, read> cube: array<f32>;
@group(0) @binding(3) var<storage, read> slope_x: array<f32>;
@group(0) @binding(4) var<storage, read> slope_y: array<f32>;
@group(0) @binding(5) var<storage, read> slope_z: array<f32>;
@group(0) @binding(6) var<storage, read> cell_min: array<f32>;
@group(0) @binding(7) var<storage, read> cell_max: array<f32>;
@group(0) @binding(8) var<storage, read_write> output_log_xyz: array<f32>;

struct AxisPosition {
    base: u32,
    fraction: f32,
};

fn axis_position(normalized: f32, resolution: u32) -> AxisPosition {
    let upper = f32(resolution - 1u);
    let coordinate = clamp(normalized * upper, 0.0, upper);
    if (coordinate >= upper) {
        return AxisPosition(resolution - 2u, 1.0);
    }
    let base = u32(floor(coordinate));
    return AxisPosition(base, coordinate - f32(base));
}

fn hermite(y0: f32, y1: f32, m0: f32, m1: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * m1;
}

fn linear_mix(v0: f32, v1: f32, t: f32) -> f32 {
    return v0 + t * (v1 - v0);
}

fn bilinear_mix(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    let vx0 = linear_mix(v00, v10, tx);
    let vx1 = linear_mix(v01, v11, tx);
    return linear_mix(vx0, vx1, ty);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sample = gid.y * params.row_stride + gid.x;
    if (sample >= params.sample_count) {
        return;
    }
    let input_base = sample * 3u;
    let input = vec3<f32>(
        input_cmy[input_base],
        input_cmy[input_base + 1u],
        input_cmy[input_base + 2u],
    );
    let normalized = (input - params.data_min.xyz) / (params.data_max.xyz - params.data_min.xyz);
    let x = axis_position(normalized.x, params.resolution);
    let y = axis_position(normalized.y, params.resolution);
    let z = axis_position(normalized.z, params.resolution);

    let resolution = params.resolution;
    let stride_i = resolution * resolution * 3u;
    let stride_j = resolution * 3u;
    let stride_k = 3u;
    let base = native_lut_index(resolution, x.base, y.base, z.base, 0u);
    let cell_base = ((x.base * (resolution - 1u) + y.base) * (resolution - 1u) + z.base) * 3u;
    let output_base = sample * 3u;

    for (var channel = 0u; channel < 3u; channel += 1u) {
        let p = base + channel;
        let p100 = p + stride_i;
        let p010 = p + stride_j;
        let p110 = p100 + stride_j;
        let p001 = p + stride_k;
        let p101 = p100 + stride_k;
        let p011 = p010 + stride_k;
        let p111 = p110 + stride_k;

        let v000 = hermite(cube[p], cube[p100], slope_x[p], slope_x[p100], x.fraction);
        let v010 = hermite(cube[p010], cube[p110], slope_x[p010], slope_x[p110], x.fraction);
        let v001 = hermite(cube[p001], cube[p101], slope_x[p001], slope_x[p101], x.fraction);
        let v011 = hermite(cube[p011], cube[p111], slope_x[p011], slope_x[p111], x.fraction);

        let sy00 = linear_mix(slope_y[p], slope_y[p100], x.fraction);
        let sy10 = linear_mix(slope_y[p010], slope_y[p110], x.fraction);
        let sy01 = linear_mix(slope_y[p001], slope_y[p101], x.fraction);
        let sy11 = linear_mix(slope_y[p011], slope_y[p111], x.fraction);
        let vz0 = hermite(v000, v010, sy00, sy10, y.fraction);
        let vz1 = hermite(v001, v011, sy01, sy11, y.fraction);

        let sz0 = bilinear_mix(
            slope_z[p],
            slope_z[p100],
            slope_z[p010],
            slope_z[p110],
            x.fraction,
            y.fraction,
        );
        let sz1 = bilinear_mix(
            slope_z[p001],
            slope_z[p101],
            slope_z[p011],
            slope_z[p111],
            x.fraction,
            y.fraction,
        );
        let interpolated = hermite(vz0, vz1, sz0, sz1, z.fraction);
        let cell = cell_base + channel;
        output_log_xyz[output_base + channel] = clamp(
            interpolated,
            cell_min[cell],
            cell_max[cell],
        );
    }
}
