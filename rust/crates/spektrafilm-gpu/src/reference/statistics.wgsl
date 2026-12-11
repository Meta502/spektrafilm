// Full stochastic distribution reference: NumPy legacy RandomState methods and
// exact gamma/beta grain. The Philox counter stream is deliberately NOT NumPy's
// stream: only distribution equivalence (in f32 arithmetic) is claimed.
//
// Poisson uses multiplication below lambda=10 and Hoermann PTRS otherwise.
// Binomial uses inversion when min(p,1-p)*n<=30 and Kachitvichyanukul--Schmeiser
// BTPE otherwise. Gamma uses the same Ahrens--Dieter (shape<1) and
// Marsaglia--Tsang (shape>1) rejection forms as SciPy/NumPy; beta uses Johnk's
// method for a,b<=1 and the ratio of independent gamma draws otherwise.
//
// Every unbounded rejection/product/inversion loop has a watchdog exhaustion
// exit. Exhaustion and non-finite/intermediate domain failures produce distinct
// NaN sentinels; no sample is ever capped, rounded into range, or replaced by a
// normal/fast approximation.

struct StatisticsParams {
    width: u32,
    height: u32,
    operation: u32,
    reserved: u32,
    seed_lo: u32,
    seed_hi: u32,
    sublayer: u32,
    watchdog: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
};

@group(0) @binding(0) var<uniform> params: StatisticsParams;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

const OP_LEGACY_POISSON: u32 = 0u;
const OP_LEGACY_BINOMIAL: u32 = 1u;
const OP_GAMMA_BETA_GRAIN: u32 = 2u;
const OP_GAMMA: u32 = 3u;
const OP_BETA: u32 = 4u;
const OP_LEGACY_POISSON_BINOMIAL_GRAIN: u32 = 5u;

const EFFECT_POISSON: u32 = 0x4c505453u;       // "LPTS"
const EFFECT_BINOMIAL: u32 = 0x4c42494eu;      // "LBIN"
const EFFECT_GRAIN_POISSON: u32 = 0x4c47504fu; // "LGPO"
const EFFECT_GRAIN_BINOMIAL: u32 = 0x4c475042u;// "LGPB"
const EFFECT_GAMMA: u32 = 0x47414d4du;         // "GAMM"
const EFFECT_SEED_GAMMA: u32 = 0x53454544u;    // "SEED"
const EFFECT_BETA: u32 = 0x42455441u;          // "BETA"

const INV_2_24: f32 = 0.000000059604644775390625;
const TWO_PI: f32 = 6.2831853071795864769;
const MAX_EXACT_N: u32 = 16777215u;
const MAX_LAMBDA: f32 = 16777215.0;
const MIN_SHAPE: f32 = 0.000001;
const MAX_SHAPE: f32 = 1000000.0;

fn watchdog_error() -> f32 {
    return bitcast<f32>(0x7fc10001u);
}

fn numeric_error() -> f32 {
    return bitcast<f32>(0x7fc10002u);
}

fn unsupported_error() -> f32 {
    return bitcast<f32>(0x7fc10003u);
}

// uint2 carries a u32 sample in x and a status in y (0=success, 1=watchdog,
// 2=numeric/domain, 3=unsupported count/precision).
fn count_ok(value: u32) -> vec2<u32> {
    return vec2<u32>(value, 0u);
}
fn count_error(status: u32) -> vec2<u32> {
    return vec2<u32>(0u, status);
}
fn count_status_error(sample: vec2<u32>) -> f32 {
    if (sample.y == 1u) {
        return watchdog_error();
    }
    if (sample.y == 3u) {
        return unsupported_error();
    }
    return numeric_error();
}

// vec2<u32>(bitcast<f32>(sample), status) is not useful for actual f32 samples,
// so gamma/beta return this small structure instead.
struct FloatSample {
    value: f32,
    status: u32,
};
fn float_ok(value: f32) -> FloatSample {
    return FloatSample(value, 0u);
}
fn float_error(status: u32) -> FloatSample {
    return FloatSample(0.0, status);
}
fn float_status_error(sample: FloatSample) -> f32 {
    if (sample.status == 1u) {
        return watchdog_error();
    }
    if (sample.status == 3u) {
        return unsupported_error();
    }
    return numeric_error();
}

fn finite_f32(x: f32) -> bool {
    // Both comparisons deliberately reject NaN; infinity exceeds FLT_MAX.
    return x == x && abs(x) <= 3.402823466e38;
}

fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p0 = a0 * b0;
    let p1 = a0 * b1;
    let p2 = a1 * b0;
    let p3 = a1 * b1;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    let high = p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u);
    let low = (middle << 16u) | (p0 & 0xffffu);
    return vec2<u32>(high, low);
}

fn philox4x32_10(counter_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var counter = counter_in;
    var key = key_in;
    for (var round = 0u; round < 10u; round += 1u) {
        let product0 = mulhilo(0xd2511f53u, counter.x);
        let product1 = mulhilo(0xcd9e8d57u, counter.z);
        counter = vec4<u32>(
            product1.x ^ counter.y ^ key.x,
            product1.y,
            product0.x ^ counter.w ^ key.y,
            product0.y,
        );
        key += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return counter;
}

fn random_u32(effect: u32, channel: u32, pixel: u32, draw: u32) -> u32 {
    let coordinates = ((channel & 0xffffu) << 16u) | (params.sublayer & 0xffffu);
    let counter = vec4<u32>(effect, coordinates, pixel, draw >> 2u);
    let block = philox4x32_10(counter, vec2<u32>(params.seed_lo, params.seed_hi));
    return block[draw & 3u];
}

fn uniform_open(effect: u32, channel: u32, pixel: u32, draw: u32) -> f32 {
    // Open endpoints keep inverse/log transforms defined. This remains a uniform
    // population draw, not an altered/truncated target distribution.
    let integer = random_u32(effect, channel, pixel, draw) >> 8u;
    return (f32(integer) + 0.5) * INV_2_24;
}

fn standard_normal(effect: u32, channel: u32, pixel: u32, draw: u32) -> f32 {
    // Exact Box--Muller transform. SciPy legacy uses the polar transform for its
    // gamma normal, but normal generator choice does not change the distribution.
    let u1 = uniform_open(effect, channel, pixel, draw);
    let u2 = uniform_open(effect, channel, pixel, draw + 1u);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

// NumPy random_loggam, from SPECFUN. In PTRS this is evaluated only at k+1>0.
// The fixed polynomial and at-most-six recurrence terms are not rejection caps.
fn random_loggam(x_in: f32) -> f32 {
    if (x_in == 1.0 || x_in == 2.0) {
        return 0.0;
    }
    var n = 0;
    if (x_in < 7.0) {
        n = i32(7.0 - x_in);
    }
    var x0 = x_in + f32(n);
    let x2 = (1.0 / x0) * (1.0 / x0);
    var gl0 = -1.39243221690590;
    gl0 = gl0 * x2 + 0.1796443723688307;
    gl0 = gl0 * x2 - 0.02955065359477124;
    gl0 = gl0 * x2 + 0.006410256410256410;
    gl0 = gl0 * x2 - 0.001917526917526918;
    gl0 = gl0 * x2 + 0.0008417508417508418;
    gl0 = gl0 * x2 - 0.0005952380952380952;
    gl0 = gl0 * x2 + 0.0007936507936507937;
    gl0 = gl0 * x2 - 0.002777777777777778;
    gl0 = gl0 * x2 + 0.08333333333333333;
    var gl = gl0 / x0 + 0.9189385332046727 + (x0 - 0.5) * log(x0) - x0;
    for (var k = 1; k <= n; k += 1) {
        gl -= log(x0 - 1.0);
        x0 -= 1.0;
    }
    return gl;
}

fn legacy_poisson_with_effect(
    lambda: f32, effect: u32, channel: u32, pixel: u32,
) -> vec2<u32> {
    if (!finite_f32(lambda) || lambda < 0.0 || lambda > MAX_LAMBDA) {
        return count_error(3u);
    }
    if (lambda == 0.0) {
        return count_ok(0u);
    }
    if (lambda < 10.0) {
        let enlam = exp(-lambda);
        var product = 1.0;
        var x = 0u;
        for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
            product *= uniform_open(effect, channel, pixel, attempt);
            if (product <= enlam) {
                return count_ok(x);
            }
            x += 1u;
        }
        return count_error(1u);
    }

    let slam = sqrt(lambda);
    let loglam = log(lambda);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let invalpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
        let draw = attempt * 2u;
        let u = uniform_open(effect, channel, pixel, draw) - 0.5;
        let v = uniform_open(effect, channel, pixel, draw + 1u);
        let us = 0.5 - abs(u);
        let kf = floor((2.0 * a / us + b) * u + lambda + 0.43);
        if (!finite_f32(kf)) {
            return count_error(2u);
        }
        if (kf < 0.0) {
            if (us >= 0.07 && v <= vr) {
                return count_error(2u);
            }
            continue;
        }
        if (kf > 2147483520.0) {
            return count_error(3u);
        }
        let k = i32(kf);
        if (us >= 0.07 && v <= vr) {
            return count_ok(u32(k));
        }
        if (us < 0.013 && v > us) {
            continue;
        }
        let lhs = log(v) + log(invalpha) - log(a / (us * us) + b);
        let rhs = -lambda + kf * loglam - random_loggam(kf + 1.0);
        if (!finite_f32(lhs) || !finite_f32(rhs)) {
            return count_error(2u);
        }
        if (lhs <= rhs) {
            return count_ok(u32(k));
        }
    }
    return count_error(1u);
}

fn log_one_minus_small(probability: f32) -> f32 {
    // Hardware log(1-p) is insufficient when a large n amplifies its absolute
    // error. A convergent log1p series preserves every relevant low-probability
    // inversion mass without changing the algorithm or its RNG stream.
    if (abs(probability) < 1.0e-3) {
        let p2 = probability * probability;
        let p3 = p2 * probability;
        let p4 = p3 * probability;
        let p5 = p4 * probability;
        return -probability - p2 * 0.5 - p3 / 3.0 - p4 * 0.25 - p5 * 0.2;
    }
    return log(1.0 - probability);
}

fn legacy_binomial_inversion(
    n: u32, probability: f32, effect: u32, channel: u32, pixel: u32,
) -> vec2<u32> {
    let nf = f32(n);
    let q = 1.0 - probability;
    let qn = exp(nf * log_one_minus_small(probability));
    let np = nf * probability;
    let bound = u32(min(nf, np + 10.0 * sqrt(np * q + 1.0)));
    var x = 0u;
    var px = qn;
    var u = uniform_open(effect, channel, pixel, 0u);
    var draw = 1u;

    // This is the actual legacy bounded-reset inversion, not a CDF sum capped at
    // n. `bound` is np+10*sqrt(np*q+1), clamped to n exactly as RandomState.
    for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
        if (!(u > px)) {
            return count_ok(x);
        }
        x += 1u;
        if (x > bound) {
            x = 0u;
            px = qn;
            u = uniform_open(effect, channel, pixel, draw);
            draw += 1u;
        } else {
            u -= px;
            px = ((nf - f32(x) + 1.0) * probability * px) / (f32(x) * q);
        }
        if (!finite_f32(px) || !finite_f32(u)) {
            return count_error(2u);
        }
    }
    return count_error(1u);
}

fn legacy_binomial_btpe(
    n: u32, probability: f32, effect: u32, channel: u32, pixel: u32,
) -> vec2<u32> {
    // probability has already been folded to <=0.5 by the public wrapper.
    let r = probability;
    let q = 1.0 - r;
    let nf = f32(n);
    let fm = nf * r + r;
    let m = i32(floor(fm));
    let p1 = floor(2.195 * sqrt(nf * r * q) - 4.6 * q) + 0.5;
    let xm = f32(m) + 0.5;
    let xl = xm - p1;
    let xr = xm + p1;
    let c = 0.134 + 20.5 / (15.3 + f32(m));
    let al = (fm - xl) / (fm - xl * r);
    let laml = al * (1.0 + al / 2.0);
    let ar = (xr - fm) / (xr * q);
    let lamr = ar * (1.0 + ar / 2.0);
    let p2 = p1 * (1.0 + 2.0 * c);
    let p3 = p2 + c / laml;
    let p4 = p3 + c / lamr;
    let nrq = nf * r * q;

    if (!finite_f32(p1) || !finite_f32(p3) || !finite_f32(p4)
        || laml <= 0.0 || lamr <= 0.0 || nrq <= 0.0) {
        return count_error(2u);
    }

    for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
        let draw = attempt * 2u;
        let u = uniform_open(effect, channel, pixel, draw) * p4;
        var v = uniform_open(effect, channel, pixel, draw + 1u);

        var y = 0;
        var evaluate = false;
        if (u <= p1) {
            // Step 10: parallelogram/rectangular region accepts directly.
            let yf = floor(xm - p1 * v + u);
            if (yf >= 0.0 && yf <= nf) {
                return count_ok(u32(yf));
            }
            continue;
        } else if (u <= p2) {
            // Step 20: triangular region.
            let x = xl + (u - p1) / c;
            v = v * c + 1.0 - abs(f32(m) - x + 0.5) / p1;
            if (v > 1.0) {
                continue;
            }
            let yf = floor(x);
            if (yf < 0.0 || yf > nf) {
                continue;
            }
            y = i32(yf);
            evaluate = true;
        } else if (u <= p3) {
            // Step 30: left exponential tail. Invalid candidates are rejected,
            // never clamped into the support.
            let yf = floor(xl + log(v) / laml);
            if (yf < 0.0 || yf > nf || !finite_f32(yf)) {
                continue;
            }
            y = i32(yf);
            v = v * (u - p2) * laml;
            evaluate = true;
        } else {
            // Step 40: right exponential tail.
            let yf = floor(xr - log(v) / lamr);
            if (yf < 0.0 || yf > nf || !finite_f32(yf)) {
                continue;
            }
            y = i32(yf);
            v = v * (u - p3) * lamr;
            evaluate = true;
        }

        if (!evaluate) {
            continue;
        }

        // Step 50/52: direct CDF ratio near the mode, squeeze plus the exact
        // correction in the tails. No normal approximation is present.
        let k = abs(y - m);
        if (k <= 20 || f32(k) >= nrq / 2.0 - 1.0) {
            let s = r / q;
            let a = s * (nf + 1.0);
            var f = 1.0;
            var recurrence_steps = 0u;
            if (m < y) {
                for (var i = m + 1; i <= y; i += 1) {
                    if (recurrence_steps >= params.watchdog) {
                        return count_error(1u);
                    }
                    recurrence_steps += 1u;
                    f *= a / f32(i) - s;
                }
            } else if (m > y) {
                for (var i = y + 1; i <= m; i += 1) {
                    if (recurrence_steps >= params.watchdog) {
                        return count_error(1u);
                    }
                    recurrence_steps += 1u;
                    f /= a / f32(i) - s;
                }
            }
            if (v <= f) {
                return count_ok(u32(y));
            }
            continue;
        }

        let kf = f32(k);
        let rho = (kf / nrq)
            * ((kf * (kf / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
        let t = -kf * kf / (2.0 * nrq);
        let log_v = log(v);
        if (log_v < t - rho) {
            return count_ok(u32(y));
        }
        if (log_v > t + rho) {
            continue;
        }

        let x1 = f32(y + 1);
        let f1 = f32(m + 1);
        let z = nf + 1.0 - f32(m);
        let w = nf - f32(y) + 1.0;
        let x2 = x1 * x1;
        let f2 = f1 * f1;
        let z2 = z * z;
        let w2 = w * w;
        let correction =
            (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2)
                / f1 / 166320.0
            + (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2)
                / z / 166320.0
            + (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2)
                / x1 / 166320.0
            + (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2)
                / w / 166320.0;
        let exact = xm * log(f1 / x1) + (nf - f32(m) + 0.5) * log(z / w)
            + f32(y - m) * log(w * r / (x1 * q)) + correction;
        if (log_v <= exact) {
            return count_ok(u32(y));
        }
    }
    return count_error(1u);
}

fn legacy_binomial_with_effect(
    n: u32, probability: f32, effect: u32, channel: u32, pixel: u32,
) -> vec2<u32> {
    if (n > MAX_EXACT_N || !finite_f32(probability)
        || probability < 0.0 || probability > 1.0) {
        return count_error(3u);
    }
    if (n == 0u || probability == 0.0) {
        return count_ok(0u);
    }
    if (probability == 1.0) {
        return count_ok(n);
    }
    let folded = min(probability, 1.0 - probability);
    let complement = probability > 0.5;
    let mean = f32(n) * folded;
    var sampled: vec2<u32>;
    if (mean <= 30.0) {
        sampled = legacy_binomial_inversion(n, folded, effect, channel, pixel);
    } else {
        sampled = legacy_binomial_btpe(n, folded, effect, channel, pixel);
    }
    if (sampled.y != 0u) {
        return sampled;
    }
    if (complement) {
        return count_ok(n - sampled.x);
    }
    return sampled;
}

fn standard_gamma(
    shape: f32, effect: u32, channel: u32, pixel: u32,
) -> FloatSample {
    if (!finite_f32(shape) || shape < MIN_SHAPE || shape > MAX_SHAPE) {
        return float_error(3u);
    }
    if (shape == 1.0) {
        return float_ok(-log(1.0 - uniform_open(effect, channel, pixel, 0u)));
    }
    if (shape < 1.0) {
        // Ahrens--Dieter GS algorithm, identical rejection inequalities to the
        // legacy standard_gamma shape<1 branch.
        for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
            let draw = attempt * 3u;
            let u = uniform_open(effect, channel, pixel, draw);
            let v = -log(1.0 - uniform_open(effect, channel, pixel, draw + 1u));
            if (u <= 1.0 - shape) {
                let x = pow(u, 1.0 / shape);
                if (!finite_f32(x)) {
                    return float_error(2u);
                }
                if (x <= v) {
                    return float_ok(x);
                }
            } else {
                let y = -log((1.0 - u) / shape);
                let x = pow(1.0 - shape + shape * y, 1.0 / shape);
                if (!finite_f32(x)) {
                    return float_error(2u);
                }
                if (x <= v + y) {
                    return float_ok(x);
                }
            }
        }
        return float_error(1u);
    }

    // Marsaglia--Tsang. Invalid v proposals consume a rejection iteration and a
    // new deterministic normal/uniform triplet; they are never reflected.
    let b = shape - 1.0 / 3.0;
    let c = 1.0 / sqrt(9.0 * b);
    for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
        let draw = attempt * 3u;
        let x = standard_normal(effect, channel, pixel, draw);
        let u = uniform_open(effect, channel, pixel, draw + 2u);
        var v = 1.0 + c * x;
        if (v <= 0.0) {
            continue;
        }
        v = v * v * v;
        let result = b * v;
        if (!finite_f32(result)) {
            return float_error(2u);
        }
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) {
            return float_ok(result);
        }
        if (log(u) < 0.5 * x * x + b * (1.0 - v + log(v))) {
            return float_ok(result);
        }
    }
    return float_error(1u);
}

// A division such as x/(x+y) can round one ulp above one in f32 when x+y
// rounds to x. Algebraically selecting the smaller tail avoids that overflow
// without clamping a valid sample or changing its distribution.
fn beta_ratio(x: f32, y: f32, sum: f32) -> f32 {
    if (x <= y) {
        return x / sum;
    }
    return 1.0 - y / sum;
}

fn legacy_beta(
    a: f32, b: f32, effect: u32, channel: u32, pixel: u32,
) -> FloatSample {
    if (!finite_f32(a) || !finite_f32(b)
        || a < MIN_SHAPE || b < MIN_SHAPE
        || a > MAX_SHAPE || b > MAX_SHAPE) {
        return float_error(3u);
    }
    if (a <= 1.0 && b <= 1.0) {
        for (var attempt = 0u; attempt < params.watchdog; attempt += 1u) {
            let draw = attempt * 2u;
            let u = uniform_open(effect, channel, pixel, draw);
            let v = uniform_open(effect, channel, pixel, draw + 1u);
            let x = pow(u, 1.0 / a);
            let y = pow(v, 1.0 / b);
            let sum = x + y;
            if (sum <= 1.0 && u + v > 0.0) {
                if (sum > 0.0) {
                    return float_ok(beta_ratio(x, y, sum));
                }
                let log_x = log(u) / a;
                let log_y = log(v) / b;
                let log_m = max(log_x, log_y);
                let lx = log_x - log_m;
                let ly = log_y - log_m;
                let value = exp(lx - log(exp(lx) + exp(ly)));
                if (!finite_f32(value)) {
                    return float_error(2u);
                }
                return float_ok(value);
            }
        }
        return float_error(1u);
    }
    // Distinct channel tags isolate independent numerator/denominator streams.
    let ga = standard_gamma(a, effect ^ 0x11111111u, channel, pixel);
    if (ga.status != 0u) {
        return ga;
    }
    let gb = standard_gamma(b, effect ^ 0x22222222u, channel, pixel);
    if (gb.status != 0u) {
        return gb;
    }
    let sum = ga.value + gb.value;
    if (!(sum > 0.0) || !finite_f32(sum)) {
        return float_error(2u);
    }
    return float_ok(beta_ratio(ga.value, gb.value, sum));
}

fn gamma_beta_grain(
    probability_input: f32, particles: f32, uniformity: f32,
    density_max: f32, channel: u32, pixel: u32,
) -> f32 {
    let probability = clamp(probability_input, 1.0e-6, 1.0 - 1.0e-6);
    let scale = 1.0 - uniformity + 1.0e-6;
    let gamma_shape = particles / scale;
    let beta_a = probability * particles;
    let beta_b = (1.0 - probability) * particles;
    if (!finite_f32(probability) || !finite_f32(particles) || !(particles > 0.0)
        || !finite_f32(scale) || !(scale > 0.0)
        || !finite_f32(density_max) || !(density_max > 0.0)
        || gamma_shape < MIN_SHAPE || gamma_shape > MAX_SHAPE
        || beta_a < MIN_SHAPE || beta_b < MIN_SHAPE
        || beta_a > MAX_SHAPE || beta_b > MAX_SHAPE) {
        return unsupported_error();
    }
    let seeds_standard = standard_gamma(gamma_shape, EFFECT_SEED_GAMMA, channel, pixel);
    if (seeds_standard.status != 0u) {
        return float_status_error(seeds_standard);
    }
    let beta = legacy_beta(beta_a, beta_b, EFFECT_BETA, channel, pixel);
    if (beta.status != 0u) {
        return float_status_error(beta);
    }
    let seeds = seeds_standard.value * scale;
    let od_particle = density_max / particles;
    let grain = beta.value * seeds * od_particle;
    if (!finite_f32(grain)) {
        return numeric_error();
    }
    return grain;
}

fn legacy_poisson_binomial_grain(
    probability_input: f32, particles: f32, uniformity: f32,
    density_max: f32, channel: u32, pixel: u32,
) -> f32 {
    let probability = clamp(probability_input, 1.0e-6, 1.0 - 1.0e-6);
    let saturation = 1.0 - probability * uniformity * (1.0 - 1.0e-6);
    let lambda = particles / saturation;
    if (!finite_f32(probability) || !finite_f32(particles) || !(particles >= 0.0)
        || !finite_f32(uniformity) || !finite_f32(saturation) || !(saturation > 0.0)
        || !finite_f32(density_max) || !(density_max > 0.0)
        || !finite_f32(lambda) || lambda > MAX_LAMBDA) {
        return unsupported_error();
    }
    if (particles == 0.0) {
        return 0.0;
    }
    let seeds = legacy_poisson_with_effect(lambda, EFFECT_GRAIN_POISSON, channel, pixel);
    if (seeds.y != 0u) {
        return count_status_error(seeds);
    }
    if (seeds.x > MAX_EXACT_N) {
        return unsupported_error();
    }
    let developed = legacy_binomial_with_effect(
        seeds.x, probability, EFFECT_GRAIN_BINOMIAL, channel, pixel,
    );
    if (developed.y != 0u) {
        return count_status_error(developed);
    }
    let od_particle = density_max / particles;
    let grain = f32(developed.x) * od_particle * saturation;
    if (!finite_f32(grain)) {
        return numeric_error();
    }
    return grain;
}

fn write_count_sample(pixel: u32, base: u32, sample: vec2<u32>) {
    if (sample.y != 0u) {
        output[base + pixel] = count_status_error(sample);
    } else {
        output[base + pixel] = f32(sample.x);
    }
}

fn write_float_sample(pixel: u32, base: u32, sample: FloatSample) {
    if (sample.status != 0u) {
        output[base + pixel] = float_status_error(sample);
    } else {
        output[base + pixel] = sample.value;
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = gid.y * params.width + gid.x;
    let base = pixel * 3u;

    if (params.watchdog == 0u) {
        output[base] = watchdog_error();
        output[base + 1u] = watchdog_error();
        output[base + 2u] = watchdog_error();
        return;
    }

    if (params.operation == OP_LEGACY_POISSON
        || params.operation == OP_LEGACY_BINOMIAL) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sample = count_error(3u);
            if (params.operation == OP_LEGACY_POISSON) {
                sample = legacy_poisson_with_effect(
                    params.a, EFFECT_POISSON, channel, pixel,
                );
            } else {
                // Host validation rejects negative, NaN and non-integral n. This
                // shader never truncates a non-integral bound to make it usable.
                if (!finite_f32(params.a) || params.a < 0.0
                    || params.a > f32(MAX_EXACT_N) || floor(params.a) != params.a) {
                    output[base + channel] = unsupported_error();
                    continue;
                }
                sample = legacy_binomial_with_effect(
                    u32(params.a), params.b, EFFECT_BINOMIAL, channel, pixel,
                );
            }
            write_count_sample(channel, base, sample);
        }
        return;
    }

    if (params.operation == OP_GAMMA) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            if (!finite_f32(params.b) || !(params.b > 0.0)) {
                output[base + channel] = unsupported_error();
                continue;
            }
            let standard = standard_gamma(params.a, EFFECT_GAMMA, channel, pixel);
            if (standard.status != 0u) {
                write_float_sample(channel, base, standard);
            } else {
                let value = standard.value * params.b;
                if (!finite_f32(value)) {
                    output[base + channel] = numeric_error();
                } else {
                    output[base + channel] = value;
                }
            }
        }
        return;
    }

    if (params.operation == OP_BETA) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let beta = legacy_beta(
                params.a, params.b, EFFECT_BETA, channel, pixel,
            );
            write_float_sample(channel, base, beta);
        }
        return;
    }

    if (params.operation == OP_GAMMA_BETA_GRAIN
        || params.operation == OP_LEGACY_POISSON_BINOMIAL_GRAIN) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            if (params.operation == OP_GAMMA_BETA_GRAIN) {
                output[base + channel] = gamma_beta_grain(
                    params.a, params.b, params.c, params.d, channel, pixel,
                );
            } else {
                output[base + channel] = legacy_poisson_binomial_grain(
                    params.a, params.b, params.c, params.d, channel, pixel,
                );
            }
        }
        return;
    }

    output[base] = unsupported_error();
    output[base + 1u] = unsupported_error();
    output[base + 2u] = unsupported_error();
}
