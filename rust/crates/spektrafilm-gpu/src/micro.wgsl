// Lognormal clumping field for grain micro-structure.  Mean 1, standard
// deviation `sigma`, generated from a stateless hash.

struct Params {
    width: u32,
    height: u32,
    seed: u32,
    _pad0: u32,
    sigma: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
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
    let sigma = max(params.sigma, 0.0);
    var value = 1.0;
    if (sigma > 0.0) {
        let sigma2 = log(1.0 + sigma * sigma);
        let mu = -0.5 * sigma2;
        let seed = (gid.x * 73856093u ^ gid.y * 19349663u) ^ params.seed;
        value = exp(mu + sqrt(sigma2) * normal(seed));
    }
    field[idx] = value;
    field[idx + 1u] = value;
    field[idx + 2u] = value;
}
