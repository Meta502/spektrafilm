// Build the Oklrab output C_max table by repeated in-gamut bisection.

struct CmaxParams {
    width: u32,
    height: u32,
    chroma_upper: f32,
    _pad: u32,
    output_matrix: mat3x3<f32>,
    m2_inverse: mat3x3<f32>,
    m1_inverse: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> params: CmaxParams;
@group(0) @binding(1) var<storage, read_write> lower: array<f32>;
@group(0) @binding(2) var<storage, read_write> upper: array<f32>;

const PI: f32 = 3.14159265358979323846;
const OKLRAB_K1: f32 = 0.206;
const OKLRAB_K2: f32 = 0.03;
const OKLRAB_K3: f32 = (1.0 + OKLRAB_K1) / (1.0 + OKLRAB_K2);

fn oklrab_lr_to_oklab(lr: f32) -> f32 {
    return (lr * (lr + OKLRAB_K1)) / (OKLRAB_K3 * (lr + OKLRAB_K2));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let index = gid.y * params.width + gid.x;
    let lightness_lr = 0.02 + (1.0 - 0.02) * f32(gid.y) / 63.0;
    let hue = -PI + 2.0 * PI * f32(gid.x) / 720.0;
    let midpoint = 0.5 * (lower[index] + upper[index]);
    let lab = vec3<f32>(
        oklrab_lr_to_oklab(lightness_lr),
        midpoint * cos(hue),
        midpoint * sin(hue),
    );
    let xyz = oklab_to_xyz(lab, params.m2_inverse, params.m1_inverse);
    let rgb = params.output_matrix * xyz;
    let in_gamut = all(rgb >= vec3<f32>(-1e-6)) && all(rgb <= vec3<f32>(1.0 + 1e-6));
    if (in_gamut) {
        lower[index] = midpoint;
    } else {
        upper[index] = midpoint;
    }
}
