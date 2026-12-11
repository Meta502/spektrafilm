// Isolated profiling scaffold: not referenced by the production module graph.
//
// OP_BUILD builds a forward or inverse per-stage Stockham twiddle table on the
// GPU. OP_FFT deliberately keeps the indexing and arithmetic in
// diffusion_tiled.wgsl; control.w selects direct trigonometry or a table load.
// There is no workgroup-shared or CPU-compute alternative here.

struct FftParams {
    // FFT width/height, Stockham half-span (or axis length for build), source side.
    fft: vec4<u32>,
    // Operation, inverse sign, rows/columns, direct/table variant.
    control: vec4<u32>,
    // Flat twiddle-table element offset for this stage; reserved slots.
    index: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: FftParams;
@group(0) @binding(1) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> signal_a: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> signal_b: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> twiddles: array<vec2<f32>>;

const OP_BUILD: u32 = 0u;
const OP_FFT: u32 = 1u;
const OP_NORMALIZE: u32 = 2u;
const PI: f32 = 3.14159265358979323846;

fn load_complex(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return signal_a[index];
    }
    return signal_b[index];
}

fn store_complex(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        signal_a[index] = value;
    } else {
        signal_b[index] = value;
    }
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn stockham_butterfly(
    which: u32,
    a_index: u32,
    b_index: u32,
    sum_index: u32,
    difference_index: u32,
    twiddle: vec2<f32>,
) {
    let a = load_complex(which, a_index);
    let b = load_complex(which, b_index);
    let sum = a + b;
    let difference = complex_multiply(a - b, twiddle);
    let destination = which ^ 1u;
    store_complex(destination, sum_index, sum);
    store_complex(destination, difference_index, difference);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (params.control.x == OP_BUILD) {
        // One dispatch covers every stage of one axis and one sign. Entries for
        // stage s occupy sum(half_span of preceding stages) contiguous vec2s.
        let n = params.fft.x;
        let stages = params.fft.y;
        let base = params.fft.z;
        if (gid.x >= n / 2u || gid.y >= stages) {
            return;
        }
        let half_span = (n / 2u) >> gid.y;
        if (gid.x >= half_span) {
            return;
        }
        let table_index = base + n - 2u * half_span + gid.x;
        let sign = select(-1.0, 1.0, params.control.y != 0u);
        let angle = sign * PI * f32(gid.x) / f32(half_span);
        twiddles[table_index] = vec2<f32>(cos(angle), sin(angle));
        return;
    }

    if (params.control.x == OP_FFT) {
        let rows = params.control.z != 0u;
        let n = select(params.fft.y, params.fft.x, rows);
        let line_count = select(params.fft.x, params.fft.y, rows);
        if (gid.x >= n / 2u || gid.y >= line_count) {
            return;
        }
        // Identical Stockham address generation to diffusion_tiled.wgsl.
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
        var twiddle = vec2<f32>(0.0);
        if (params.control.w == 0u) {
            let sign = select(-1.0, 1.0, params.control.y != 0u);
            let angle = sign * PI * f32(j) / f32(half_span);
            twiddle = vec2<f32>(cos(angle), sin(angle));
        } else {
            twiddle = twiddles[params.index.x + j];
        }
        stockham_butterfly(
            signal_side,
            a_index,
            b_index,
            sum_index,
            difference_index,
            twiddle,
        );
        return;
    }

    // The production crop applies this only after the unnormalised inverse.
    // Equal forward/inverse stage counts leave the final result in signal A.
    if (gid.x < params.fft.x && gid.y < params.fft.y) {
        let index = gid.y * params.fft.x + gid.x;
        let normalization = 1.0 / f32(params.fft.x * params.fft.y);
        signal_a[index] = load_complex(params.fft.w, index) * normalization;
    }
}
