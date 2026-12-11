// Oklab forward/inverse transforms with signed cube roots.
const OKLAB_M1: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.8189330101, 0.0329845436, 0.0482003018),
    vec3<f32>(0.3618667424, 0.9293118715, 0.2643662691),
    vec3<f32>(-0.1288597137, 0.0361456387, 0.6338517070),
);
const OKLAB_M2: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.2104542553, 1.9779984951, 0.0259040371),
    vec3<f32>(0.7936177850, -2.4285922050, 0.7827717662),
    vec3<f32>(-0.0040720468, 0.4505937099, -0.8086757660),
);

fn signed_cbrt(value: f32) -> f32 {
    return sign(value) * pow(abs(value), 1.0 / 3.0);
}

fn xyz_to_oklab(xyz: vec3<f32>) -> vec3<f32> {
    let lms = OKLAB_M1 * xyz;
    return OKLAB_M2 * vec3<f32>(signed_cbrt(lms.x), signed_cbrt(lms.y), signed_cbrt(lms.z));
}

fn oklab_to_xyz(
    lab: vec3<f32>,
    m2_inverse: mat3x3<f32>,
    m1_inverse: mat3x3<f32>,
) -> vec3<f32> {
    let lms = m2_inverse * lab;
    return m1_inverse * (lms * lms * lms);
}
