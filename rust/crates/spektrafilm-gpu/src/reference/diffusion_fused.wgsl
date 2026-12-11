// Device-gated fused-axis Stockham transforms for diffusion_tiled.wgsl.
// Six bindings and the 144-byte DiffusionParams layout match the global kernel.
// Only OP_FFT_ROWS/COLUMNS and OP_PSF_FORWARD_ROWS/COLUMNS belong here; all PSF
// construction, input, multiply, crop and scatter operations stay in the global
// shader so their arithmetic and selected-channel behavior remain unchanged.
// Oversized lines use global buffers with storageBarrier() after every stage;
// supported 4096/8192 lines instead compose two dispatch phases of small shared
// transforms, selected by the production recorder. Other shared lines use the
// two workgroup arrays below.

struct DiffusionParams {
    image: vec4<u32>,
    // FFT width/height, unused per-stage half-span, incoming global signal side.
    fft: vec4<u32>,
    // Inverse transform, family id, final-axis direct PSF-cache write, reserved.
    control: vec4<u32>,
    scales: vec4<f32>,
    knobs0: vec4<f32>,
    knobs1: vec4<f32>,
    expanded: vec4<i32>,
    tile: vec4<u32>,
    destination: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: DiffusionParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> signal_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> signal_b: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> psf_cache: array<vec2<f32>>;

const OP_FFT_ROWS: u32 = 1u;
const OP_FFT_COLUMNS: u32 = 2u;
const OP_PSF_FORWARD_ROWS: u32 = 9u;
const OP_PSF_FORWARD_COLUMNS: u32 = 10u;
const PI: f32 = 3.14159265358979323846;
const MAX_LINE: u32 = 2048u;
const ROW_THREADS: u32 = 256u;
// Matches the compact pipeline's smaller row arrays; the full pipeline can
// reuse the same dispatch geometry without specializing its arithmetic.
const HIERARCHICAL_VALUES: u32 = 1024u;

// Fixed at 32768 bytes/workgroup. Host preflight checks the actual device limit.
var<workgroup> row_a: array<vec2<f32>, MAX_LINE>;
var<workgroup> row_b: array<vec2<f32>, MAX_LINE>;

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

fn load_shared(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return row_a[index];
    }
    return row_b[index];
}

fn store_shared(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        row_a[index] = value;
    } else {
        row_b[index] = value;
    }
}

fn global_butterfly(
    which: u32,
    a_index: u32,
    b_index: u32,
    sum_index: u32,
    difference_index: u32,
    twiddle: vec2<f32>,
) {
    let a = load_complex(which, a_index);
    let b = load_complex(which, b_index);
    store_complex(which ^ 1u, sum_index, a + b);
    store_complex(which ^ 1u, difference_index, complex_multiply(a - b, twiddle));
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn global_index(rows: bool, line: u32, local: u32) -> u32 {
    if (rows) {
        return line * params.fft.x + local;
    }
    return line + local * params.fft.x;
}

fn execute_global_axis(
    rows: bool,
    n: u32,
    line: u32,
    stages: u32,
    source_side: u32,
    lane: u32,
) {
    var which = source_side;
    let cache_final_axis = params.control.z != 0u;
    for (var stage = 0u; stage < stages; stage += 1u) {
        let half_span = (n / 2u) >> stage;
        let block = n / (2u * half_span);
        for (var butterfly = lane; butterfly < n / 2u; butterfly += ROW_THREADS) {
            let j = butterfly / block;
            let k = butterfly % block;
            let a_local = k + block * j;
            let b_local = k + block * (j + half_span);
            let sum_local = k + 2u * block * j;
            let difference_local = k + block * (2u * j + 1u);
            let sign = select(-1.0, 1.0, params.control.x != 0u);
            let angle = sign * PI * f32(j) / f32(half_span);
            let twiddle = vec2<f32>(cos(angle), sin(angle));
            if (cache_final_axis && stage + 1u == stages) {
                let a = load_complex(which, global_index(rows, line, a_local));
                let b = load_complex(which, global_index(rows, line, b_local));
                psf_cache[global_index(rows, line, sum_local)] = a + b;
                psf_cache[global_index(rows, line, difference_local)] =
                    complex_multiply(a - b, twiddle);
            } else {
                global_butterfly(
                    which,
                    global_index(rows, line, a_local),
                    global_index(rows, line, b_local),
                    global_index(rows, line, sum_local),
                    global_index(rows, line, difference_local),
                    twiddle,
                );
            }
        }
        // Every invocation in this workgroup reaches this barrier. Only the
        // current row/column is shared, so storage writes are visible before
        // the next Stockham stage; no device/grid-wide barrier is attempted.
        storageBarrier();
        which ^= 1u;
    }
}

// Four-step long-axis transform. Workgroups hold 1024 complex values across
// eight/sixteen independent small transforms, so every shared access stays
// within row_a/row_b even on compact adapters. The existing graph barrier
// between the two dispatches supplies the required grid-wide phase dependency.
fn execute_hierarchical_axis(
    rows: bool,
    n: u32,
    group_index: u32,
    source_side: u32,
    lane: u32,
) {
    let first_count = 64u;
    let second_count = n / first_count;
    let phase = params.fft.z;
    let sub_count = select(first_count, second_count, phase == 0u);
    let transform_count = select(second_count, first_count, phase == 0u);
    let transforms_per_group = HIERARCHICAL_VALUES / sub_count;
    let line_count = select(params.fft.x, params.fft.y, rows);

    var line = 0u;
    var transform_base = 0u;
    var line_base = 0u;
    var column_transform = 0u;
    if (rows) {
        let groups_per_line = transform_count / transforms_per_group;
        line = group_index / groups_per_line;
        transform_base = (group_index % groups_per_line) * transforms_per_group;
    } else {
        // Each workgroup covers eight/sixteen adjacent columns. Adjacent
        // groups cover adjacent line batches for wide, coalesced global IO.
        let line_batches = (line_count + transforms_per_group - 1u) / transforms_per_group;
        let line_batch = group_index % line_batches;
        line_base = line_batch * transforms_per_group;
        column_transform = group_index / line_batches;
    }

    // Every lane handles four values. Transposing the IO slot mapping keeps
    // consecutive global lanes contiguous while shared arithmetic remains
    // transform-major. Invalid tail lines become zero and reach every barrier.
    for (var io = lane; io < HIERARCHICAL_VALUES; io += ROW_THREADS) {
        let io_transform = io % transforms_per_group;
        let io_local = io / transforms_per_group;
        let shared_index = io_transform * sub_count + io_local;
        if (rows) {
            let transform = transform_base + io_transform;
            var input_index = 0u;
            if (phase == 0u) {
                // x[n1 + 64*n2], with one transform for each n1.
                input_index = transform + first_count * io_local;
            } else {
                // The intermediate has the same layout; each transform varies n1.
                input_index = io_local + first_count * transform;
            }
            if (line < line_count) {
                row_a[shared_index] =
                    load_complex(source_side, global_index(rows, line, input_index));
            } else {
                row_a[shared_index] = vec2<f32>(0.0);
            }
        } else {
            let io_line = line_base + io_transform;
            var input_index = 0u;
            if (phase == 0u) {
                input_index = column_transform + first_count * io_local;
            } else {
                input_index = io_local + first_count * column_transform;
            }
            if (io_line < line_count) {
                row_a[shared_index] =
                    load_complex(source_side, global_index(rows, io_line, input_index));
            } else {
                row_a[shared_index] = vec2<f32>(0.0);
            }
        }
    }
    workgroupBarrier();

    var which = 0u;
    var stages = 0u;
    var remaining = sub_count;
    while (remaining > 1u) {
        remaining >>= 1u;
        stages += 1u;
    }
    let butterflies_per_transform = sub_count / 2u;
    for (var stage = 0u; stage < stages; stage += 1u) {
        let half_span = butterflies_per_transform >> stage;
        let block = sub_count / (2u * half_span);
        // Each lane now performs two butterflies and every lane is active.
        for (var serial = lane; serial < HIERARCHICAL_VALUES / 2u; serial += ROW_THREADS) {
            let transform_in_group = serial / butterflies_per_transform;
            let butterfly = serial % butterflies_per_transform;
            let j = butterfly / block;
            let k = butterfly % block;
            let a_local = transform_in_group * sub_count + k + block * j;
            let b_local = transform_in_group * sub_count + k + block * (j + half_span);
            let sum_local = transform_in_group * sub_count + k + 2u * block * j;
            let difference_local = transform_in_group * sub_count
                + k + block * (2u * j + 1u);
            let a = load_shared(which, a_local);
            let b = load_shared(which, b_local);
            let sum = a + b;
            let sign = select(-1.0, 1.0, params.control.x != 0u);
            let angle = sign * PI * f32(j) / f32(half_span);
            let twiddle = vec2<f32>(cos(angle), sin(angle));
            let difference = complex_multiply(a - b, twiddle);
            store_shared(which ^ 1u, sum_local, sum);
            store_shared(which ^ 1u, difference_local, difference);
        }
        workgroupBarrier();
        which ^= 1u;
    }

    for (var io = lane; io < HIERARCHICAL_VALUES; io += ROW_THREADS) {
        let io_transform = io % transforms_per_group;
        let io_local = io / transforms_per_group;
        let shared_index = io_transform * sub_count + io_local;
        var transform = column_transform;
        if (rows) {
            transform = transform_base + io_transform;
        }
        let io_line = select(line_base + io_transform, line, rows);
        if (io_line >= line_count) {
            continue;
        }
        var value = load_shared(which, shared_index);
        if (phase == 0u) {
            // A[n1,k2] *= exp(sign*2*pi*i*n1*k2/N). The following phase computes
            // X[k2 + (N/64)*k1] = sum_n1 A[n1,k2] * W_64^(n1*k1).
            let root_index = (transform * io_local) % n;
            let sign = select(-1.0, 1.0, params.control.x != 0u);
            let angle = sign * 2.0 * PI * f32(root_index) / f32(n);
            let twiddle = vec2<f32>(cos(angle), sin(angle));
            value = complex_multiply(value, twiddle);
            store_complex(
                source_side ^ 1u,
                global_index(rows, io_line, transform + first_count * io_local),
                value,
            );
        } else {
            let output_index = transform + second_count * io_local;
            if (params.control.z != 0u) {
                psf_cache[global_index(rows, io_line, output_index)] = value;
            } else {
                store_complex(
                    source_side ^ 1u,
                    global_index(rows, io_line, output_index),
                    value,
                );
            }
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) workgroup: vec3<u32>,
) {
    let operation = params.image.w;
    let rows = operation == OP_FFT_ROWS || operation == OP_PSF_FORWARD_ROWS;
    let columns = operation == OP_FFT_COLUMNS || operation == OP_PSF_FORWARD_COLUMNS;
    if (!rows && !columns) {
        return;
    }
    let n = select(params.fft.y, params.fft.x, rows);
    let line_count = select(params.fft.x, params.fft.y, rows);
    let line = workgroup.x;
    let hierarchical = n > MAX_LINE && (n == 4096u || n == 8192u) && params.fft.z <= 1u;
    // Uniform decisions keep all invocations on the same barrier path. The
    // hierarchical path launches multiple sub-transform workgroups per line.
    if (n == 0u || (!hierarchical && line >= line_count)) {
        return;
    }
    var stages = 0u;
    var remaining = n;
    while (remaining > 1u) {
        remaining >>= 1u;
        stages += 1u;
    }

    let source_side = params.fft.w;
    if (n > MAX_LINE) {
        if ((n == 4096u || n == 8192u) && params.fft.z <= 1u) {
            execute_hierarchical_axis(rows, n, workgroup.x, source_side, lane);
        } else {
            execute_global_axis(rows, n, line, stages, source_side, lane);
        }
        return;
    }
    for (var local = lane; local < n; local += ROW_THREADS) {
        row_a[local] = load_complex(source_side, global_index(rows, line, local));
    }
    workgroupBarrier();

    var which = 0u;
    let cache_final_axis = params.control.z != 0u;
    for (var stage = 0u; stage < stages; stage += 1u) {
        let half_span = (n / 2u) >> stage;
        let block = n / (2u * half_span);
        for (var butterfly = lane; butterfly < n / 2u; butterfly += ROW_THREADS) {
            let j = butterfly / block;
            let k = butterfly % block;
            let a_local = k + block * j;
            let b_local = k + block * (j + half_span);
            let sum_local = k + 2u * block * j;
            let difference_local = k + block * (2u * j + 1u);
            let a = load_shared(which, a_local);
            let b = load_shared(which, b_local);
            let sum = a + b;
            let sign = select(-1.0, 1.0, params.control.x != 0u);
            let angle = sign * PI * f32(j) / f32(half_span);
            let twiddle = vec2<f32>(cos(angle), sin(angle));
            let difference = complex_multiply(a - b, twiddle);
            if (cache_final_axis && stage + 1u == stages) {
                // This replaces only the old final dedicated global stage. The
                // complete final output is naturally ordered in psf_cache; no
                // same-stage signal_a/b write is emitted, matching global PSF.
                psf_cache[global_index(rows, line, sum_local)] = sum;
                psf_cache[global_index(rows, line, difference_local)] = difference;
            } else {
                store_shared(which ^ 1u, sum_local, sum);
                store_shared(which ^ 1u, difference_local, difference);
            }
        }
        workgroupBarrier();
        which ^= 1u;
    }

    if (cache_final_axis) {
        return;
    }
    let destination_side = source_side ^ (stages & 1u);
    for (var local = lane; local < n; local += ROW_THREADS) {
        store_complex(
            destination_side,
            global_index(rows, line, local),
            load_shared(which, local),
        );
    }
}
