// Build the CAM16-UCS output C_max table by repeated in-gamut bisection.

@group(0) @binding(1) var<storage, read_write> lower: array<f32>;
@group(0) @binding(2) var<storage, read_write> upper: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let index = gid.y * params.width + gid.x;
    let lightness = params.domain.x
        + (params.domain.y - params.domain.x) * f32(gid.y) / 63.0;
    let hue = -CAM16_PI + 2.0 * CAM16_PI * f32(gid.x) / 720.0;
    let midpoint = 0.5 * (lower[index] + upper[index]);
    let jab = vec3<f32>(lightness, midpoint * cos(hue), midpoint * sin(hue));
    let xyz = cam16_ucs_to_xyz(jab);
    let rgb = params.xyz_to_rgb * xyz;
    let in_gamut = all(rgb >= vec3<f32>(-1e-6)) && all(rgb <= vec3<f32>(1.0 + 1e-6));
    if (in_gamut) {
        lower[index] = midpoint;
    } else {
        upper[index] = midpoint;
    }
}
