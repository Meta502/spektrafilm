// Physical-band clumping field for grain micro-structure (legacy effects path).
// Mean 1, point variance `micro_variance`, one scalar shared by every channel.
// Lattice cells are absolute film coordinates; two linear value-noise bands
// carry the Gaussian clumping covariance.

struct Params {
    width: u32,
    height: u32,
    seed: u32,
    _pad0: u32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    pixel_size_um: f32,
    band_amp0: f32,
    band_amp1: f32,
    band_cell0: f32,
    band_cell1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> field: array<f32>;

fn hash_u32(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn uniform01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0xffffffu) / 16777216.0;
}

fn normal(seed: u32) -> f32 {
    let u = uniform01(seed)
        + uniform01(seed * 2654435761u + 1u)
        + uniform01(seed * 2246822519u + 2u)
        + uniform01(seed * 3266489917u + 3u);
    return (u - 2.0) * 1.7320508;
}

fn cell_normal(ix: i32, iy: i32, band: u32) -> f32 {
    let key = (bitcast<u32>(ix) * 0x9E3779B1u)
        ^ (bitcast<u32>(iy) * 0x85EBCA77u)
        ^ (band * 0x27D4EB2Du)
        ^ params.seed;
    return normal(key);
}

fn value_noise(x_um: f32, y_um: f32, cell_um: f32, band: u32) -> f32 {
    let cx = x_um / cell_um;
    let cy = y_um / cell_um;
    let ix = i32(floor(cx));
    let iy = i32(floor(cy));
    let fx = cx - f32(ix);
    let fy = cy - f32(iy);
    let n00 = cell_normal(ix, iy, band);
    let n10 = cell_normal(ix + 1, iy, band);
    let n01 = cell_normal(ix, iy + 1, band);
    let n11 = cell_normal(ix + 1, iy + 1, band);
    let top = n00 + fx * (n10 - n00);
    let bottom = n01 + fx * (n11 - n01);
    return top + fy * (bottom - top);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    var value = 1.0;
    if (params.micro_variance > 0.0) {
        // The legacy effects path runs on the full native frame; absolute
        // coordinates still prevent row-width or traversal dependence.
        let x_um = (f32(gid.x) + 0.5) * params.pixel_size_um;
        let y_um = (f32(gid.y) + 0.5) * params.pixel_size_um;
        var z = params.band_amp0 * value_noise(x_um, y_um, params.band_cell0, 0u);
        z += params.band_amp1 * value_noise(x_um, y_um, params.band_cell1, 1u);
        let log_sigma = params.micro_log_sigma;
        value = exp(-0.5 * log_sigma * log_sigma + log_sigma * params.micro_inv_std * z);
    }
    field[idx] = value;
    field[idx + 1u] = value;
    field[idx + 2u] = value;
}
