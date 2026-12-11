// JzAzBz transforms. XYZ args and results use absolute photometric scaling.

const JZ_M1: f32 = 0.1593017578125;
const JZ_M2: f32 = 134.034375;
const JZ_C1: f32 = 0.8359375;
const JZ_C2: f32 = 18.8515625;
const JZ_C3: f32 = 18.6875;
const JZ_B: f32 = 1.15;
const JZ_G: f32 = 0.66;
const JZ_D: f32 = -0.56;
const JZ_D0: f32 = 1.6295499532821566e-11;

fn jz_st2084_inverse(value: f32) -> f32 {
    let y = max(value / 10000.0, 0.0);
    let yp = pow(y, JZ_M1);
    return pow((JZ_C1 + JZ_C2 * yp) / (JZ_C3 * yp + 1.0), JZ_M2);
}

fn jz_st2084(value: f32) -> f32 {
    let cp = pow(max(value, 0.0), 1.0 / JZ_M2);
    let numerator = max(cp - JZ_C1, 0.0);
    let denominator = JZ_C2 - JZ_C3 * cp;
    var y = 0.0;
    if (denominator != 0.0) {
        y = numerator / denominator;
    }
    return pow(y, 1.0 / JZ_M1) * 10000.0;
}

fn jz_xyz_to_jab(xyz: vec3<f32>, xyz_to_lms: mat3x3<f32>) -> vec3<f32> {
    let xp = JZ_B * xyz.x - (JZ_B - 1.0) * xyz.z;
    let yp = JZ_G * xyz.y - (JZ_G - 1.0) * xyz.x;
    let lms = xyz_to_lms * vec3<f32>(xp, yp, xyz.z);
    let lms_p = vec3<f32>(
        jz_st2084_inverse(lms.x),
        jz_st2084_inverse(lms.y),
        jz_st2084_inverse(lms.z),
    );
    let iz = 0.5 * (lms_p.x + lms_p.y);
    let az = 3.524000 * lms_p.x - 4.066708 * lms_p.y + 0.542708 * lms_p.z;
    let bz = 0.199076 * lms_p.x + 1.096799 * lms_p.y - 1.295875 * lms_p.z;
    let jz = ((1.0 + JZ_D) * iz) / (1.0 + JZ_D * iz) - JZ_D0;
    return vec3<f32>(jz, az, bz);
}

fn jz_jab_to_xyz(
    jab: vec3<f32>,
    lms_to_xyz: mat3x3<f32>,
    izazbz_to_lms_p: mat3x3<f32>,
) -> vec3<f32> {
    let jp = jab.x + JZ_D0;
    let iz = jp / (1.0 + JZ_D - JZ_D * jp);
    let lms_p = izazbz_to_lms_p * vec3<f32>(iz, jab.y, jab.z);
    let lms = vec3<f32>(
        jz_st2084(lms_p.x),
        jz_st2084(lms_p.y),
        jz_st2084(lms_p.z),
    );
    let xyz_p = lms_to_xyz * lms;
    let x = (xyz_p.x + (JZ_B - 1.0) * xyz_p.z) / JZ_B;
    let y = (xyz_p.y + (JZ_G - 1.0) * x) / JZ_G;
    return vec3<f32>(x, y, xyz_p.z);
}
