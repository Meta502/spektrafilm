// Low-frequency random glare field.  The CPU model draws a lognormal field
// from the requested mean/roughness and blurs it; this kernel generates the
// per-pixel lognormal term, which the Rust side then blurs.

struct Params {
    width: u32,
    height: u32,
    seed: u32,
    _pad0: u32,
    percent: f32,
    roughness: f32,
    _pad1: f32,
    _pad2: f32,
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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    let mean = max(params.percent, 1e-9);
    let deviation = max(params.roughness, 0.0) * mean;
    let variance = deviation * deviation;
    let sigma2 = log(1.0 + variance / (mean * mean));
    let sigma = sqrt(max(sigma2, 0.0));
    let mu = log(mean) - 0.5 * sigma2;
    let seed = (gid.x * 73856093u ^ gid.y * 19349663u) ^ params.seed;
    let value = exp(mu + sigma * normal(seed));
    let v = value / 100.0;
    field[idx] = v;
    field[idx + 1u] = v;
    field[idx + 2u] = v;
}
