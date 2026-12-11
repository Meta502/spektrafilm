// Overlap-save, full-PSF diffusion convolution over caller-selected RGB tiles.
//
// An output tile [x0,x1) x [y0,y1) supplies an expanded source rectangle
// [x0-radius,x1+radius) x [y0-radius,y1+radius). Its out-of-frame coordinates
// are reflected against the whole source image, never against the tile. The
// expanded samples and the centred discrete PSF undergo a complete linear
// convolution, and only the tile's valid centre is retained. No Gaussian
// approximation or CPU convolution is involved.

struct DiffusionParams {
    // Whole-image width/height, PSF radius, operation.
    image: vec4<u32>,
    // FFT width/height, Stockham half-span, current signal/PSF ping-pong side.
    fft: vec4<u32>,
    // Inverse transform, family id, cache PSF result, 0=scalar / 1=R+iG / 2=real B.
    control: vec4<u32>,
    // Pixel size (um), spatial scale, scatter fraction, user halo warmth.
    scales: vec4<f32>,
    // Core/halo/bloom intensity multipliers and core size multiplier.
    knobs0: vec4<f32>,
    // Halo/bloom size multipliers and two reserved slots.
    knobs1: vec4<f32>,
    // Signed expanded-source origin x/y and expanded-source width/height.
    expanded: vec4<i32>,
    // Output tile width/height and global source/output origin x/y.
    tile: vec4<u32>,
    // Destination row stride, base offset, selected channel, original FFT width for real B.
    destination: vec4<u32>,
};

struct Group {
    lambda_um: f32,
    spread: f32,
    n_components: u32,
    alpha: f32,
};

struct Family {
    core: Group,
    halo: Group,
    bloom: Group,
    weights: vec3<f32>,
    warmth_base: f32,
};

@group(0) @binding(0) var<uniform> params: DiffusionParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> signal_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> signal_b: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> psf_cache: array<vec2<f32>>;

const OP_PSF_ROWS: u32 = 0u;
const OP_FFT_ROWS: u32 = 1u;
const OP_FFT_COLUMNS: u32 = 2u;
const OP_MULTIPLY: u32 = 3u;
const OP_CROP: u32 = 4u;
const OP_INPUT_SETUP: u32 = 5u;
const OP_BYPASS: u32 = 6u;
const OP_PSF_TOTALS: u32 = 7u;
const OP_PSF_NORMALIZE: u32 = 8u;
const OP_PSF_FORWARD_ROWS: u32 = 9u;
const OP_PSF_FORWARD_COLUMNS: u32 = 10u;
const OP_REAL_INPUT_SETUP: u32 = 11u;
const OP_REAL_FORWARD_EXPAND: u32 = 12u;
const OP_REAL_INVERSE_PACK: u32 = 13u;
const OP_REAL_B_PSF_HALF_SPECTRUM: u32 = 14u;
const PI: f32 = 3.14159265358979323846;

fn family_config(id: u32) -> Family {
    if (id == 0u) {
        return Family(
            Group(10.0, 1.5, 2u, 3.0),
            Group(50.0, 2.0, 3u, 3.0),
            Group(260.0, 2.5, 4u, 3.2),
            vec3<f32>(0.60, 0.30, 0.10),
            0.0,
        );
    }
    if (id == 1u) {
        return Family(
            Group(16.0, 1.5, 2u, 3.0),
            Group(95.0, 2.0, 3u, 3.0),
            Group(380.0, 2.5, 4u, 3.5),
            vec3<f32>(0.40, 0.47, 0.13),
            0.65,
        );
    }
    if (id == 2u) {
        return Family(
            Group(14.0, 1.5, 2u, 3.0),
            Group(150.0, 2.0, 3u, 3.0),
            Group(650.0, 2.5, 4u, 2.9),
            vec3<f32>(0.28, 0.42, 0.30),
            0.40,
        );
    }
    // The host rejects unknown names before creating a pipeline.
    return Family(
        Group(20.0, 1.5, 2u, 3.0),
        Group(200.0, 2.0, 3u, 3.0),
        Group(1000.0, 2.5, 4u, 2.5),
        vec3<f32>(0.22, 0.30, 0.48),
        0.85,
    );
}

fn resolved_family() -> Family {
    var f = family_config(params.control.y);
    let multipliers = max(params.knobs0.xyz, vec3<f32>(0.0));
    let total = dot(f.weights, multipliers);
    if (total > 0.0) {
        f.weights = f.weights * multipliers / total;
    }
    // Rust's zero-total fallback retains the family weights while size knobs
    // still apply. The normalization below is per RGB channel, not luminance.
    f.core.lambda_um *= max(params.knobs0.w, 0.000001);
    f.halo.lambda_um *= max(params.knobs1.x, 0.000001);
    f.bloom.lambda_um *= max(params.knobs1.y, 0.000001);
    return f;
}

fn component_lambda(group: Group, component: u32) -> f32 {
    if (group.n_components == 1u || group.spread <= 1.0) {
        return group.lambda_um;
    }
    let log_lo = log(group.lambda_um / group.spread);
    let log_hi = log(group.lambda_um * group.spread);
    let t = f32(component) / f32(group.n_components - 1u);
    return exp(log_lo + t * (log_hi - log_lo));
}

fn component_weight(group: Group, component: u32, is_bloom: bool) -> f32 {
    if (group.n_components == 1u || group.spread <= 1.0) {
        return 1.0;
    }
    var total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        if (is_bloom) {
            total += pow(component_lambda(group, k), 2.0 - group.alpha);
        } else {
            total += 1.0;
        }
    }
    if (is_bloom) {
        return pow(component_lambda(group, component), 2.0 - group.alpha) / total;
    }
    return 1.0 / total;
}

fn warmth_axis(channel: u32) -> f32 {
    if (channel == 0u) {
        return 1.30;
    }
    if (channel == 1u) {
        return 0.15;
    }
    return -1.45;
}

fn halo_gradient(group: Group, component: u32) -> f32 {
    var average = 0.0;
    var target_total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let weight = component_weight(group, k, false);
        let gradient = -1.0 + 2.0 * f32(k) / f32(group.n_components - 1u);
        average += weight * gradient;
        target_total += weight;
    }
    average /= target_total;
    return -1.0 + 2.0 * f32(component) / f32(group.n_components - 1u) - average;
}

fn halo_weight(group: Group, component: u32, channel: u32, warmth: f32) -> f32 {
    if (group.n_components < 2u) {
        return component_weight(group, component, false);
    }
    let clipped_warmth = clamp(warmth, -1.5, 1.5);
    let base = component_weight(group, component, false);
    let gradient = halo_gradient(group, component);
    let raw = max(base * (1.0 + clipped_warmth * warmth_axis(channel) * gradient), 0.0);
    var sum = 0.0;
    var target_total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let weight = component_weight(group, k, false);
        let g = halo_gradient(group, k);
        sum += max(weight * (1.0 + clipped_warmth * warmth_axis(channel) * g), 0.0);
        target_total += weight;
    }
    if (sum > 0.0) {
        return raw * target_total / sum;
    }
    return base;
}

fn exponential_sum(
    radius: f32,
    group: Group,
    is_bloom: bool,
    is_halo: bool,
    channel: u32,
    warmth: f32,
) -> f32 {
    var total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let lambda_px = max(
            component_lambda(group, k) * max(params.scales.y, 0.000001) / params.scales.x,
            0.000001,
        );
        var weight = component_weight(group, k, is_bloom);
        if (is_halo) {
            weight = halo_weight(group, k, channel, warmth);
        }
        total += weight * exp(-radius / lambda_px) / (2.0 * PI * lambda_px * lambda_px);
    }
    return total;
}

fn radial_psf(f: Family, x: u32, y: u32, channel: u32) -> f32 {
    let dx = f32(x) - f32(params.image.z);
    let dy = f32(y) - f32(params.image.z);
    let radius = sqrt(dx * dx + dy * dy);
    let warmth = f.warmth_base + params.scales.w;
    let core = f.weights.x * exponential_sum(radius, f.core, false, false, 0u, warmth);
    let halo = f.weights.y * exponential_sum(radius, f.halo, false, true, channel, warmth);
    let bloom = f.weights.z * exponential_sum(radius, f.bloom, true, false, 0u, warmth);
    return core + halo + bloom;
}

// scipy mode='reflect': (d c b a | a b c d | d c b a). This is symmetric-edge
// reflection with period 2*n, not mirror reflection with period 2*(n-1).
fn reflect_sample(index: i32, count: i32) -> u32 {
    if (count <= 1) {
        return 0u;
    }
    let period = 2 * count;
    var folded = index % period;
    if (folded < 0) {
        folded += period;
    }
    if (folded >= count) {
        folded = period - 1 - folded;
    }
    return u32(folded);
}

fn positive_mod(index: i32, modulus: i32) -> u32 {
    var value = index % modulus;
    if (value < 0) {
        value += modulus;
    }
    return u32(value);
}

fn plane_index(channel: u32, x: u32, y: u32) -> u32 {
    // Channels stream independently through one complex plane.
    return y * params.fft.x + x;
}

fn setup_psf_rows(channel: u32, padded_row: u32) {
    // Every invocation owns one physical padded row. Deriving the kernel row by
    // the inverse circular mapping prevents another row's zero fill from racing
    // with this row's taps. Signal ping-pong scratch holds one sum per padded
    // row until the PSF forward FFT overwrites it; the cache stays immutable.
    for (var x = 0u; x < params.fft.x; x += 1u) {
        signal_a[plane_index(channel, x, padded_row)] = vec2<f32>(0.0);
    }

    // Match convolve_same_reflect: kernel tap (x,y) is centred at circular
    // index zero by storing it at (x-radius,y-radius) modulo the FFT size.
    let kernel_size = 2u * params.image.z + 1u;
    let radius = i32(params.image.z);
    let kernel_row = positive_mod(i32(padded_row) + radius, i32(params.fft.y));
    var sum = 0.0;
    if (kernel_row < kernel_size) {
        let f = resolved_family();
        let yy = positive_mod(i32(kernel_row) - radius, i32(params.fft.y));
        for (var x = 0u; x < kernel_size; x += 1u) {
            let xx = positive_mod(i32(x) - radius, i32(params.fft.x));
            let value = radial_psf(f, x, kernel_row, channel);
            signal_a[plane_index(channel, xx, yy)] = vec2<f32>(value, 0.0);
            sum += value;
        }
    }
    signal_b[padded_row] = vec2<f32>(sum, 0.0);
}

fn setup_psf_totals() {
    // A fixed kernel-row order gives reproducible normalization without
    // floating-point atomics. This reduces only row sums, not the complex plane.
    let kernel_size = 2u * params.image.z + 1u;
    let radius = i32(params.image.z);
    var total = 0.0;
    for (var row = 0u; row < kernel_size; row += 1u) {
        let padded_row = positive_mod(i32(row) - radius, i32(params.fft.y));
        total += signal_b[padded_row].x;
    }
    signal_b[0] = vec2<f32>(total, 0.0);
}

fn normalize_psf_tap(channel: u32, x: u32, y: u32) {
    // Normalize only circular kernel taps; all padded elements remain zero.
    let radius = i32(params.image.z);
    let xx = positive_mod(i32(x) - radius, i32(params.fft.x));
    let yy = positive_mod(i32(y) - radius, i32(params.fft.y));
    let index = plane_index(channel, xx, yy);
    signal_a[index].x /= signal_b[0].x;
}

fn setup_input(channel: u32, x: u32, y: u32) {
    // One invocation owns one padded signal element and never touches the PSF.
    let expanded_width = u32(params.expanded.z);
    let expanded_height = u32(params.expanded.w);
    let index = plane_index(channel, x, y);
    if (x < expanded_width && y < expanded_height) {
        let sx = reflect_sample(params.expanded.x + i32(x), i32(params.image.x));
        let sy = reflect_sample(params.expanded.y + i32(y), i32(params.image.y));
        let source_index = (sy * params.image.x + sx) * 3u + params.destination.z;
        let sample = source[source_index];
        if (params.control.w != 0u) {
            // FFT(R + iG) carries two independent real channels in one complex
            // plane. OP_MULTIPLY separates their spectra before applying PSFs.
            signal_a[index] = vec2<f32>(sample, source[source_index + 1u]);
        } else {
            signal_a[index] = vec2<f32>(sample, 0.0);
        }
    } else {
        signal_a[index] = vec2<f32>(0.0);
    }
}

fn setup_real_input(channel: u32, pair_x: u32, y: u32) {
    // One complex element holds adjacent real samples B[2n] + iB[2n+1].
    // A width-N complex transform consequently starts at width N/2.
    let expanded_width = u32(params.expanded.z);
    let expanded_height = u32(params.expanded.w);
    var even = 0.0;
    var odd = 0.0;
    if (y < expanded_height) {
        let sy = reflect_sample(params.expanded.y + i32(y), i32(params.image.y));
        let x = 2u * pair_x;
        if (x < expanded_width) {
            let sx = reflect_sample(params.expanded.x + i32(x), i32(params.image.x));
            even = source[(sy * params.image.x + sx) * 3u + channel];
        }
        if (x + 1u < expanded_width) {
            let sx = reflect_sample(params.expanded.x + i32(x + 1u), i32(params.image.x));
            odd = source[(sy * params.image.x + sx) * 3u + channel];
        }
    }
    let half_width = params.destination.w / 2u;
    signal_a[y * half_width + pair_x] = vec2<f32>(even, odd);
}

fn load_complex(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return signal_a[index];
    }
    if (which == 1u) {
        return signal_b[index];
    }
    return psf_cache[index];
}

fn store_complex(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        signal_a[index] = value;
    } else if (which == 1u) {
        signal_b[index] = value;
    } else {
        psf_cache[index] = value;
    }
}

fn load_psf_channel(channel: u32, x: u32, y: u32) -> vec2<f32> {
    let width = params.fft.x;
    let height = params.fft.y;
    if (params.knobs1.z == 0.0) {
        return psf_cache[(channel * height + y) * width + x];
    }
    let spectrum_stride = width / 2u + 1u;
    let base = channel * height * spectrum_stride;
    if (x <= width / 2u) {
        return psf_cache[base + y * spectrum_stride + x];
    }
    // Every PSF is real in the spatial domain. Its negative frequency is the
    // conjugate of the stored positive mate, with no truncated spectral tap.
    let opposite_x = width - x;
    let opposite_y = (height - y) % height;
    let value = psf_cache[base + opposite_y * spectrum_stride + opposite_x];
    return vec2<f32>(value.x, -value.y);
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn real_forward_expand(k: u32, y: u32) {
    let width = params.destination.w;
    let half_width = width / 2u;
    // Z is FFT_{N/2}(even + i*odd). Recover the even/odd real
    // subtransforms, then combine them at each unique k=0..N/2 bin.
    let z_k = k % half_width;
    let z_opposite = (half_width - z_k) % half_width;
    let source_side = params.fft.w;
    let z = load_complex(source_side, y * half_width + z_k);
    let opposite = load_complex(source_side, y * half_width + z_opposite);
    let opposite_conjugate = vec2<f32>(opposite.x, -opposite.y);
    let even_spectrum = 0.5 * (z + opposite_conjugate);
    let odd_spectrum = 0.5 * vec2<f32>(z.y + opposite.y, opposite.x - z.x);
    let angle = -2.0 * PI * f32(k) / f32(width);
    let rotated_odd = complex_multiply(odd_spectrum, vec2<f32>(cos(angle), sin(angle)));
    // Output has N/2+1 contiguous complex columns for the full column FFT.
    store_complex(
        source_side ^ 1u,
        y * (half_width + 1u) + k,
        even_spectrum + rotated_odd,
    );
}

fn real_inverse_pack(k: u32, y: u32) {
    let width = params.destination.w;
    let half_width = width / 2u;
    let source_side = params.fft.w;
    let spectrum_stride = half_width + 1u;
    let a = load_complex(source_side, y * spectrum_stride + k);
    let opposite = load_complex(source_side, y * spectrum_stride + half_width - k);
    let opposite_conjugate = vec2<f32>(opposite.x, -opposite.y);
    let even_spectrum = 0.5 * (a + opposite_conjugate);
    let weighted_odd = 0.5 * (a - opposite_conjugate);
    // Undo W_N^k before Z[k] = Xeven[k] + i*Xodd[k].
    let angle = 2.0 * PI * f32(k) / f32(width);
    let odd_spectrum = complex_multiply(weighted_odd, vec2<f32>(cos(angle), sin(angle)));
    let paired_spectrum = vec2<f32>(
        even_spectrum.x - odd_spectrum.y,
        even_spectrum.y + odd_spectrum.x,
    );
    // The other ping-pong plane restores width-N/2 packed complex rows.
    store_complex(source_side ^ 1u, y * half_width + k, paired_spectrum);
}

fn stockham_butterfly(
    which: u32,
    a_index: u32,
    b_index: u32,
    sum_index: u32,
    difference_index: u32,
    twiddle: vec2<f32>,
    cache_result: bool,
) {
    let a = load_complex(which, a_index);
    let b = load_complex(which, b_index);
    let sum = a + b;
    let difference = complex_multiply(a - b, twiddle);
    if (cache_result) {
        psf_cache[sum_index] = sum;
        psf_cache[difference_index] = difference;
    } else {
        let destination = which ^ 1u;
        store_complex(destination, sum_index, sum);
        store_complex(destination, difference_index, difference);
    }
}

fn destination_index(x: u32, y: u32, channel: u32) -> u32 {
    return (params.destination.y + y * params.destination.x + x) * 3u + channel;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (params.image.w == OP_PSF_ROWS) {
        if (gid.x == 0u && gid.y < params.fft.y) {
            setup_psf_rows(params.destination.z, gid.y);
        }
        return;
    }

    if (params.image.w == OP_PSF_TOTALS) {
        if (gid.x == 0u && gid.y == 0u) {
            setup_psf_totals();
        }
        return;
    }

    if (params.image.w == OP_PSF_NORMALIZE) {
        let kernel_size = 2u * params.image.z + 1u;
        if (gid.x < kernel_size && gid.y < kernel_size) {
            normalize_psf_tap(params.destination.z, gid.x, gid.y);
        }
        return;
    }

    if (params.image.w == OP_REAL_INPUT_SETUP) {
        let half_width = params.destination.w / 2u;
        if (gid.x < half_width && gid.y < params.fft.y) {
            setup_real_input(params.destination.z, gid.x, gid.y);
        }
        return;
    }

    if (params.image.w == OP_REAL_FORWARD_EXPAND) {
        let half_width = params.destination.w / 2u;
        if (gid.x <= half_width && gid.y < params.fft.y) {
            real_forward_expand(gid.x, gid.y);
        }
        return;
    }

    if (params.image.w == OP_REAL_INVERSE_PACK) {
        let half_width = params.destination.w / 2u;
        if (gid.x < half_width && gid.y < params.fft.y) {
            real_inverse_pack(gid.x, gid.y);
        }
        return;
    }

    if (params.image.w == OP_REAL_B_PSF_HALF_SPECTRUM) {
        let half_width = params.destination.w / 2u;
        if (gid.x <= half_width && gid.y < params.fft.y) {
            // The complete B transform was produced in signal A. Only the
            // real-B path needs these exact columns; conjugate mates are not
            // lost because real-B multiplication evaluates this same range.
            let value = load_complex(params.fft.w, gid.y * params.destination.w + gid.x);
            psf_cache[gid.y * (half_width + 1u) + gid.x] = value;
        }
        return;
    }

    if (params.image.w == OP_INPUT_SETUP) {
        if (gid.x < params.fft.x && gid.y < params.fft.y) {
            setup_input(params.destination.z, gid.x, gid.y);
        }
        return;
    }

    if (params.image.w == OP_FFT_ROWS || params.image.w == OP_FFT_COLUMNS
        || params.image.w == OP_PSF_FORWARD_ROWS || params.image.w == OP_PSF_FORWARD_COLUMNS) {
        let rows = params.image.w == OP_FFT_ROWS || params.image.w == OP_PSF_FORWARD_ROWS;
        let n = select(params.fft.y, params.fft.x, rows);
        let line_count = select(params.fft.x, params.fft.y, rows);
        if (gid.x >= n / 2u || gid.y >= line_count) {
            return;
        }
        // One complex plane is active per dispatch; gid.y is already the line.
        let line = gid.y;
        let half_span = params.fft.z;
        let block = n / (2u * half_span);
        let j = gid.x / block;
        let k = gid.x % block;
        let a_local = k + block * j;
        let b_local = k + block * (j + half_span);
        let sum_local = k + 2u * block * j;
        let difference_local = k + block * (2u * j + 1u);
        var a_index = 0u;
        var b_index = 0u;
        var sum_index = 0u;
        var difference_index = 0u;
        if (rows) {
            let base = line * params.fft.x;
            a_index = base + a_local;
            b_index = base + b_local;
            sum_index = base + sum_local;
            difference_index = base + difference_local;
        } else {
            let base = line;
            a_index = base + a_local * params.fft.x;
            b_index = base + b_local * params.fft.x;
            sum_index = base + sum_local * params.fft.x;
            difference_index = base + difference_local * params.fft.x;
        }
        let signal_side = params.fft.w;
        let sign = select(-1.0, 1.0, params.control.x != 0u);
        let angle = sign * PI * f32(j) / f32(half_span);
        let twiddle = vec2<f32>(cos(angle), sin(angle));
        // Only the final dedicated PSF forward stage writes cache directly.
        stockham_butterfly(
            signal_side,
            a_index,
            b_index,
            sum_index,
            difference_index,
            twiddle,
            params.control.z != 0u,
        );
        return;
    }

    if (params.image.w == OP_MULTIPLY) {
        if (gid.x >= params.fft.x || gid.y >= params.fft.y) {
            return;
        }
        let index = plane_index(0u, gid.x, gid.y);
        let value = load_complex(params.fft.w, index);
        if (params.control.w == 2u) {
            let full_width = params.destination.w;
            let psf_index = gid.y * (full_width / 2u + 1u) + gid.x;
            store_complex(
                params.fft.w,
                index,
                complex_multiply(value, psf_cache[psf_index]),
            );
        } else if (params.control.w != 0u) {
            // For Z = FFT(R + iG), Hermitian symmetry recovers the two genuine
            // complex spectra of the real inputs at every positive/negative bin:
            // Rhat = (Z[k] + conj(Z[-k])) / 2
            // Ghat = (Z[k] - conj(Z[-k])) / (2i)
            let negative_x = (params.fft.x - gid.x) % params.fft.x;
            let negative_y = (params.fft.y - gid.y) % params.fft.y;
            let negative_index = negative_y * params.fft.x + negative_x;
            let opposite = load_complex(params.fft.w, negative_index);
            let opposite_conjugate = vec2<f32>(opposite.x, -opposite.y);
            let spectrum_r = 0.5 * (value + opposite_conjugate);
            let spectrum_g = 0.5 * vec2<f32>(
                value.y + opposite.y,
                opposite.x - value.x,
            );
            // Both complete channel PSFs occupy the bound R/G range. Nothing is
            // shared merely because the two transforms now share a signal plane.
            let convolved_r = complex_multiply(
                spectrum_r,
                load_psf_channel(0u, gid.x, gid.y),
            );
            let convolved_g = complex_multiply(
                spectrum_g,
                load_psf_channel(1u, gid.x, gid.y),
            );
            // Recombine for one packed inverse, but write the other ping-pong
            // plane: k and -k invocations read each other, so in-place output
            // would race when one peer stores before the other loads.
            store_complex(
                params.fft.w ^ 1u,
                index,
                vec2<f32>(
                    convolved_r.x - convolved_g.y,
                    convolved_r.y + convolved_g.x,
                ),
            );
        } else {
            store_complex(
                params.fft.w,
                index,
                complex_multiply(value, load_complex(params.fft.w + 2u, index)),
            );
        }
        return;
    }

    if (gid.x >= params.tile.x || gid.y >= params.tile.y) {
        return;
    }
    let global_x = params.tile.z + gid.x;
    let global_y = params.tile.w + gid.y;
    let source_index = (global_y * params.image.x + global_x) * 3u;
    let channel = params.destination.z;
    let destination = destination_index(gid.x, gid.y, channel);
    if (params.image.w == OP_BYPASS) {
        output[destination] = source[source_index + channel];
    } else {
        // With signal tap E[u] = I[reflect(x0-r+u)], the centred PSF and
        // inverse index (gid+r) select E[gid+2r-k] = I[gid+x0+r-k],
        // exactly the full CPU same-reflect discrete convolution.
        if (params.control.w == 2u) {
            let full_width = params.destination.w;
            let signal_x = gid.x + params.image.z;
            let index = (gid.y + params.image.z) * (full_width / 2u) + signal_x / 2u;
            let blurred = load_complex(params.fft.w, index);
            let sample = select(blurred.x, blurred.y, (signal_x & 1u) != 0u);
            // Inverse rows have length N/2, so their unnormalized roundtrip
            // carries N/2 while this shared crop divides by the original N.
            let normalization = 2.0 / f32(full_width * params.fft.y);
            let scatter = params.scales.z;
            output[destination] = (1.0 - scatter) * source[source_index + channel]
                + scatter * sample * normalization;
            return;
        }
        let index = plane_index(
            channel,
            gid.x + params.image.z,
            gid.y + params.image.z,
        );
        let normalization = 1.0 / f32(params.fft.x * params.fft.y);
        let blurred = load_complex(params.fft.w, index) * normalization;
        let scatter = params.scales.z;
        output[destination] = (1.0 - scatter) * source[source_index + channel]
            + scatter * blurred.x;
        if (params.control.w != 0u) {
            output[destination + 1u] =
                (1.0 - scatter) * source[source_index + channel + 1u]
                + scatter * blurred.y;
        }
    }
}
