// Compensated arithmetic for the output transform. The table builder uses the
// ordinary f32 path; output colours need extra precision around achromatic
// chroma cancellation and the large PQ exponents.

var<private> jz_checkpoint_index: u32;
@group(0) @binding(4) var<storage, read_write> jz_checkpoint_scratch: array<f32>;

fn jz_checkpoint(value: f32) -> f32 {
    jz_checkpoint_scratch[jz_checkpoint_index] = value;
    return jz_checkpoint_scratch[jz_checkpoint_index];
}

struct JzDs {
    hi: f32,
    lo: f32,
};

struct JzDs3 {
    x: JzDs,
    y: JzDs,
    z: JzDs,
};

fn jz_ds_value(value: f32) -> JzDs {
    return JzDs(value, 0.0);
}

fn jz_ds_two_sum(a: f32, b: f32) -> JzDs {
    let sum = jz_checkpoint(a + b);
    var error = 0.0;
    if (abs(a) >= abs(b)) {
        let b_virtual = jz_checkpoint(sum - a);
        error = jz_checkpoint((a - (sum - b_virtual)) + (b - b_virtual));
    } else {
        let a_virtual = jz_checkpoint(sum - b);
        error = jz_checkpoint((b - (sum - a_virtual)) + (a - a_virtual));
    }
    return JzDs(sum, error);
}

fn jz_ds_normalize(hi: f32, lo: f32) -> JzDs {
    return jz_ds_two_sum(hi, lo);
}

fn jz_ds_add(a: JzDs, b: JzDs) -> JzDs {
    let sum = jz_ds_two_sum(a.hi, b.hi);
    return jz_ds_normalize(sum.hi, sum.lo + a.lo + b.lo);
}

fn jz_ds_neg(a: JzDs) -> JzDs {
    return JzDs(-a.hi, -a.lo);
}

fn jz_ds_sub(a: JzDs, b: JzDs) -> JzDs {
    return jz_ds_add(a, jz_ds_neg(b));
}

fn jz_ds_mul(a: JzDs, b: JzDs) -> JzDs {
    let splitter = 4097.0;
    let ca = a.hi * splitter;
    let cb = b.hi * splitter;
    let a_high = jz_checkpoint(ca - (ca - a.hi));
    let b_high = jz_checkpoint(cb - (cb - b.hi));
    let a_low = jz_checkpoint(a.hi - a_high);
    let b_low = jz_checkpoint(b.hi - b_high);
    let product = jz_checkpoint(a.hi * b.hi);
    let error = jz_checkpoint(((a_high * b_high - product)
        + a_high * b_low
        + a_low * b_high)
        + a_low * b_low
        + a.hi * b.lo
        + a.lo * b.hi
        + a.lo * b.lo);
    return jz_ds_normalize(product, error);
}

fn jz_ds_scale(a: JzDs, scale: f32) -> JzDs {
    return jz_ds_mul(a, jz_ds_value(scale));
}

fn jz_ds_div(a: JzDs, b: JzDs) -> JzDs {
    let quotient = a.hi / b.hi;
    let product = jz_ds_mul(jz_ds_value(quotient), b);
    let residual = jz_ds_sub(a, product);
    return jz_ds_normalize(quotient, (residual.hi + residual.lo) / b.hi);
}

fn jz_ds_sum3(a: JzDs, b: JzDs, c: JzDs) -> JzDs {
    return jz_ds_add(jz_ds_add(a, b), c);
}

fn jz_ds_coefficient(value: JzDs, high: f32, residual: f32) -> JzDs {
    return jz_ds_mul(value, JzDs(high, residual));
}

fn jz_ds_mat_vec(
    matrix: mat3x3<f32>,
    residual: mat3x3<f32>,
    value: JzDs3,
) -> JzDs3 {
    return JzDs3(
        jz_ds_sum3(
            jz_ds_coefficient(value.x, matrix[0][0], residual[0][0]),
            jz_ds_coefficient(value.y, matrix[1][0], residual[1][0]),
            jz_ds_coefficient(value.z, matrix[2][0], residual[2][0]),
        ),
        jz_ds_sum3(
            jz_ds_coefficient(value.x, matrix[0][1], residual[0][1]),
            jz_ds_coefficient(value.y, matrix[1][1], residual[1][1]),
            jz_ds_coefficient(value.z, matrix[2][1], residual[2][1]),
        ),
        jz_ds_sum3(
            jz_ds_coefficient(value.x, matrix[0][2], residual[0][2]),
            jz_ds_coefficient(value.y, matrix[1][2], residual[1][2]),
            jz_ds_coefficient(value.z, matrix[2][2], residual[2][2]),
        ),
    );
}

// Positive natural logarithm. Range reduction keeps |z| <= sqrt(2)-1, so the
// fixed atanh series retains substantially more than f32 precision.
fn jz_ds_log(value: JzDs) -> JzDs {
    let ln2 = JzDs(0.6931471824645996, -1.904654323148236e-9);
    var mantissa = value;
    var exponent = 0;
    for (var index = 0; index < 128; index += 1) {
        if (mantissa.hi > 1.4142135623730951) {
            mantissa = jz_ds_scale(mantissa, 0.5);
            exponent += 1;
        } else if (mantissa.hi < 0.7071067811865476) {
            mantissa = jz_ds_scale(mantissa, 2.0);
            exponent -= 1;
        }
    }
    let one = jz_ds_value(1.0);
    let z = jz_ds_div(jz_ds_sub(mantissa, one), jz_ds_add(mantissa, one));
    let z_squared = jz_ds_mul(z, z);
    var power = z;
    var sum = z;
    for (var index = 1; index < 14; index += 1) {
        power = jz_ds_mul(power, z_squared);
        sum = jz_ds_add(sum, jz_ds_scale(power, 1.0 / f32(2 * index + 1)));
    }
    return jz_ds_add(jz_ds_scale(sum, 2.0), jz_ds_scale(ln2, f32(exponent)));
}

fn jz_ds_exp(value: JzDs) -> JzDs {
    let ln2 = JzDs(0.6931471824645996, -1.904654323148236e-9);
    let exponent = i32(floor(value.hi / 0.6931471824645996 + 0.5));
    let remainder = jz_ds_sub(value, jz_ds_scale(ln2, f32(exponent)));
    var term = jz_ds_value(1.0);
    var sum = term;
    for (var index = 1; index < 18; index += 1) {
        term = jz_ds_scale(jz_ds_mul(term, remainder), 1.0 / f32(index));
        sum = jz_ds_add(sum, term);
    }
    for (var index = 0; index < 128; index += 1) {
        if (index < exponent) {
            sum = jz_ds_scale(sum, 2.0);
        } else if (index < -exponent) {
            sum = jz_ds_scale(sum, 0.5);
        }
    }
    return sum;
}

fn jz_ds_pow_positive(value: JzDs, power: f32) -> JzDs {
    if (value.hi + value.lo <= 0.0) {
        return jz_ds_value(0.0);
    }
    return jz_ds_exp(jz_ds_scale(jz_ds_log(value), power));
}

fn jz_ds_st2084_inverse(value: JzDs) -> JzDs {
    var y = jz_ds_scale(value, 1.0 / 10000.0);
    if (y.hi + y.lo < 0.0) {
        y = jz_ds_value(0.0);
    }
    let yp = jz_ds_pow_positive(y, JZ_M1);
    let numerator = jz_ds_add(jz_ds_value(JZ_C1), jz_ds_scale(yp, JZ_C2));
    let denominator = jz_ds_add(jz_ds_scale(yp, JZ_C3), jz_ds_value(1.0));
    return jz_ds_pow_positive(jz_ds_div(numerator, denominator), JZ_M2);
}

fn jz_ds_st2084(value: JzDs) -> JzDs {
    var nonnegative = value;
    if (nonnegative.hi + nonnegative.lo < 0.0) {
        nonnegative = jz_ds_value(0.0);
    }
    let cp = jz_ds_pow_positive(nonnegative, 1.0 / JZ_M2);
    var numerator = jz_ds_sub(cp, jz_ds_value(JZ_C1));
    if (numerator.hi + numerator.lo < 0.0) {
        numerator = jz_ds_value(0.0);
    }
    let denominator = jz_ds_sub(jz_ds_value(JZ_C2), jz_ds_scale(cp, JZ_C3));
    var y = jz_ds_value(0.0);
    if (denominator.hi + denominator.lo != 0.0) {
        y = jz_ds_div(numerator, denominator);
    }
    return jz_ds_scale(jz_ds_pow_positive(y, 1.0 / JZ_M1), 10000.0);
}

fn jz_accurate_xyz_to_jab(
    rgb: vec3<f32>,
    rgb_to_xyz: mat3x3<f32>,
    rgb_to_xyz_residual: mat3x3<f32>,
    xyz_to_lms: mat3x3<f32>,
    xyz_to_lms_residual: mat3x3<f32>,
) -> vec3<f32> {
    let xyz = jz_ds_mat_vec(
        rgb_to_xyz,
        rgb_to_xyz_residual,
        JzDs3(jz_ds_value(rgb.x), jz_ds_value(rgb.y), jz_ds_value(rgb.z)),
    );
    let x = jz_ds_scale(xyz.x, 100.0);
    let y = jz_ds_scale(xyz.y, 100.0);
    let z = jz_ds_scale(xyz.z, 100.0);
    let xp = jz_ds_sub(jz_ds_scale(x, JZ_B), jz_ds_scale(z, JZ_B - 1.0));
    let yp = jz_ds_sub(jz_ds_scale(y, JZ_G), jz_ds_scale(x, JZ_G - 1.0));
    let lms = jz_ds_mat_vec(xyz_to_lms, xyz_to_lms_residual, JzDs3(xp, yp, z));
    let lms_p = JzDs3(
        jz_ds_st2084_inverse(lms.x),
        jz_ds_st2084_inverse(lms.y),
        jz_ds_st2084_inverse(lms.z),
    );
    let iz = jz_ds_scale(jz_ds_add(lms_p.x, lms_p.y), 0.5);
    let az = jz_ds_sum3(
        jz_ds_scale(lms_p.x, 3.524000),
        jz_ds_scale(lms_p.y, -4.066708),
        jz_ds_scale(lms_p.z, 0.542708),
    );
    let bz = jz_ds_sum3(
        jz_ds_scale(lms_p.x, 0.199076),
        jz_ds_scale(lms_p.y, 1.096799),
        jz_ds_scale(lms_p.z, -1.295875),
    );
    let numerator = jz_ds_scale(iz, 1.0 + JZ_D);
    let denominator = jz_ds_add(jz_ds_value(1.0), jz_ds_scale(iz, JZ_D));
    let jz = jz_ds_sub(jz_ds_div(numerator, denominator), jz_ds_value(JZ_D0));
    return vec3<f32>(
        jz.hi + jz.lo,
        az.hi + az.lo,
        bz.hi + bz.lo,
    );
}

fn jz_accurate_jab_to_xyz_unit(
    jab: vec3<f32>,
    lms_to_xyz: mat3x3<f32>,
    lms_to_xyz_residual: mat3x3<f32>,
    izazbz_to_lms_p: mat3x3<f32>,
    izazbz_to_lms_p_residual: mat3x3<f32>,
) -> vec3<f32> {
    let jp = jz_ds_add(jz_ds_value(jab.x), jz_ds_value(JZ_D0));
    let denominator = jz_ds_sub(jz_ds_value(1.0 + JZ_D), jz_ds_scale(jp, JZ_D));
    let iz = jz_ds_div(jp, denominator);
    let lms_p = jz_ds_mat_vec(
        izazbz_to_lms_p,
        izazbz_to_lms_p_residual,
        JzDs3(iz, jz_ds_value(jab.y), jz_ds_value(jab.z)),
    );
    let lms = JzDs3(
        jz_ds_st2084(lms_p.x),
        jz_ds_st2084(lms_p.y),
        jz_ds_st2084(lms_p.z),
    );
    let xyz_p = jz_ds_mat_vec(lms_to_xyz, lms_to_xyz_residual, lms);
    let x = jz_ds_div(
        jz_ds_add(xyz_p.x, jz_ds_scale(xyz_p.z, JZ_B - 1.0)),
        jz_ds_value(JZ_B),
    );
    let y = jz_ds_div(
        jz_ds_add(xyz_p.y, jz_ds_scale(x, JZ_G - 1.0)),
        jz_ds_value(JZ_G),
    );
    return vec3<f32>(
        (x.hi + x.lo) / 100.0,
        (y.hi + y.lo) / 100.0,
        (xyz_p.z.hi + xyz_p.z.lo) / 100.0,
    );
}

fn jz_accurate_xyz_to_rgb(
    xyz: vec3<f32>,
    xyz_to_rgb: mat3x3<f32>,
    xyz_to_rgb_residual: mat3x3<f32>,
) -> vec3<f32> {
    let rgb = jz_ds_mat_vec(
        xyz_to_rgb,
        xyz_to_rgb_residual,
        JzDs3(jz_ds_value(xyz.x), jz_ds_value(xyz.y), jz_ds_value(xyz.z)),
    );
    return vec3<f32>(rgb.x.hi + rgb.x.lo, rgb.y.hi + rgb.y.lo, rgb.z.hi + rgb.z.lo);
}
