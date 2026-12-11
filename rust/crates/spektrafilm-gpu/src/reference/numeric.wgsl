// Portable double-single arithmetic for reference-grade spectral sums.
// The high component is the ordinary f32 result; low retains residual error.

var<private> ds_thread_index: u32;
var<workgroup> ds_intermediates: array<f32, 64>;

fn ds_checkpoint(value: f32) -> f32 {
    ds_intermediates[ds_thread_index] = value;
    storageBarrier();
    return ds_intermediates[ds_thread_index];
}

fn is_nan_bits(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

struct Ds {
    hi: f32,
    lo: f32,
};

fn ds_value(x: f32) -> Ds {
    return Ds(x, 0.0);
}

fn two_sum(a: f32, b: f32) -> Ds {
    var sum = ds_checkpoint(a + b);
    var error = 0.0;
    if (abs(a) >= abs(b)) {
        var b_virtual = ds_checkpoint(sum - a);
        error = ds_checkpoint((a - (sum - b_virtual)) + (b - b_virtual));
    } else {
        var a_virtual = ds_checkpoint(sum - b);
        error = ds_checkpoint((b - (sum - a_virtual)) + (a - a_virtual));
    }
    return Ds(sum, error);
}

fn ds_normalize(hi: f32, lo: f32) -> Ds {
    return two_sum(hi, lo);
}

fn ds_add(a: Ds, b: Ds) -> Ds {
    let sum = two_sum(a.hi, b.hi);
    return ds_normalize(sum.hi, sum.lo + a.lo + b.lo);
}

fn ds_neg(a: Ds) -> Ds {
    return Ds(-a.hi, -a.lo);
}

fn ds_sub(a: Ds, b: Ds) -> Ds {
    return ds_add(a, ds_neg(b));
}

fn ds_mul(a: Ds, b: Ds) -> Ds {
    // Dekker splitting avoids relying on a fused residual that some Vulkan
    // drivers algebraically simplify to zero.
    let splitter = 4097.0; // 2^12 + 1 for the 24-bit f32 significand.
    let ca = a.hi * splitter;
    let cb = b.hi * splitter;
    let a_high = ds_checkpoint(ca - (ca - a.hi));
    let b_high = ds_checkpoint(cb - (cb - b.hi));
    let a_low = ds_checkpoint(a.hi - a_high);
    let b_low = ds_checkpoint(b.hi - b_high);
    let product = ds_checkpoint(a.hi * b.hi);
    let error = ds_checkpoint(((a_high * b_high - product)
        + a_high * b_low
        + a_low * b_high)
        + a_low * b_low
        + a.hi * b.lo
        + a.lo * b.hi
        + a.lo * b.lo);
    return ds_normalize(product, error);
}

fn ds_div(a: Ds, b: Ds) -> Ds {
    let quotient = a.hi / b.hi;
    let product = ds_mul(ds_value(quotient), b);
    let residual = ds_sub(a, product);
    return ds_add(ds_value(quotient), ds_value((residual.hi + residual.lo) / b.hi));
}

fn ds_sum2(a: f32, b: f32) -> Ds {
    return ds_add(ds_value(a), ds_value(b));
}

fn ds_sum3(a: f32, b: f32, c: f32) -> Ds {
    return ds_add(ds_add(ds_value(a), ds_value(b)), ds_value(c));
}
