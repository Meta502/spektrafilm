// GPU film grain, applied in CMY density space.
//
// This is the single-layer particle model with sub-layer averaging.  It uses a
// stateless counter-based hash instead of the CPU's sequential RNG, so the
// pattern differs from the CPU stream while the distribution is equivalent.

struct Params {
    width: u32,
    height: u32,
    seed: u32,
    n_sub_layers: u32,
    pixel_area: f32,
    particle_area: f32,
    _pad0: f32,
    _pad1: f32,
    density_min: vec4<f32>,
    density_max: vec4<f32>,
    particle_scale: vec4<f32>,
    grain_uniformity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_pixels: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<f32>;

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

fn poisson(lam: f32, seed: u32) -> f32 {
    if (lam < 12.0) {
        let limit = exp(-lam);
        var prod = 1.0;
        var k = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            prod *= uniform01(seed + i * 0x9e3779b9u);
            if (prod <= limit) {
                break;
            }
            k = k + 1.0;
        }
        return k;
    }
    let n = normal(seed);
    return max(0.0, round(lam + sqrt(lam) * n));
}

fn binomial(n: f32, p: f32, seed: u32) -> f32 {
    if (n <= 32.0) {
        let ni = u32(max(n, 0.0));
        var k = 0.0;
        for (var i = 0u; i < ni; i = i + 1u) {
            if (uniform01(seed + i * 0x85ebca6bu) < p) {
                k = k + 1.0;
            }
        }
        return k;
    }
    let variance = n * p * (1.0 - p);
    return clamp(p * n + sqrt(max(variance, 0.0)) * normal(seed), 0.0, n);
}

fn pixel_seed(x: u32, y: u32, ch: u32, sl: u32, base: u32) -> u32 {
    return (x * 73856093u ^ y * 19349663u ^ ch * 83492791u ^ sl * 2654435761u) ^ base;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    let n_sub = max(params.n_sub_layers, 1u);
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        let density = input_pixels[idx + ch] + params.density_min[ch];
        let density_max = max(params.density_max[ch], 1e-6);
        let p = clamp(density / density_max, 1e-6, 1.0 - 1e-6);
        var particles = params.pixel_area
            / max(params.particle_area * params.particle_scale[ch], 1e-9);
        if (n_sub > 1u) {
            particles = particles / f32(n_sub);
        }
        var acc = 0.0;
        for (var sl = 0u; sl < n_sub; sl = sl + 1u) {
            let saturation = 1.0 - p * params.grain_uniformity[ch] * (1.0 - 1e-6);
            let lam = particles / max(saturation, 1e-6);
            let seed = pixel_seed(gid.x, gid.y, ch, sl, params.seed);
            let draws = poisson(lam, seed);
            let grain = binomial(draws, p, seed ^ 0x9e3779b9u);
            acc += grain * (density_max / max(particles, 1e-9)) * saturation;
        }
        output_pixels[idx + ch] = acc / f32(n_sub) - params.density_min[ch];
    }
}
