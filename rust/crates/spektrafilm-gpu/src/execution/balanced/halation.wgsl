// Balanced separable fitted halation pass.
//
// Keeps shared memory compact (2,064 B for the fitted tap table only) so
// mobile GPUs (e.g. Adreno 710 with 32 KiB LM/SP) run at full wave occupancy
// while L1/UCHE serves the coalesced neighbor reads. Interior pixels skip
// reflected-index modulo arithmetic entirely and process RGB together.

struct HalationPassParams {
    width: u32,
    height: u32,
    axis: u32,
    bounce: u32,
    compose: u32,
    pad0: u32,
    kernel_offset: u32,
    windowed: u32,
    scatter_radii: vec4<u32>,
    weights: vec4<f32>,
    amount: vec4<f32>,
    divisor: vec4<f32>,
    identity: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: HalationPassParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> fitted_taps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> compose_source: array<f32>;
@group(0) @binding(5) var<storage, read> accumulation_source: array<f32>;
@group(0) @binding(6) var<storage, read> tile_origin: array<u32>;

const MAX_RADIUS: u32 = 128u;
const AXIS_STRIDE: u32 = 129u;

var<workgroup> wg_taps: array<vec4<f32>, 129>;

fn reflect_index(value: i32, size: i32) -> u32 {
    if (value >= 0 && value < size) { return u32(value); }
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn load_rgb_at(base: u32) -> vec3<f32> {
    return vec3<f32>(source[base], source[base + 1u], source[base + 2u]);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let radii = params.scatter_radii;
    let max_r = min(MAX_RADIUS, max(radii.x, max(radii.y, radii.z)));
    let table_base = params.kernel_offset + params.bounce * AXIS_STRIDE;

    for (var i = tid; i <= max_r; i += 64u) {
        wg_taps[i] = fitted_taps[table_base + i];
    }
    workgroupBarrier();

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    var storage_y0 = 0u;
    if (params.windowed != 0u) {
        let y0 = tile_origin[1];
        let y1 = tile_origin[5];
        if (absolute.y >= y1) { return; }
        // Discard the vertical pass's unsupported fringe at internal boundaries.
        // The planned downstream rows only read complete support.
        if (params.axis != 0u &&
            ((y0 != 0u && absolute.y < y0 + max_r) ||
             (y1 != params.height && absolute.y + max_r >= y1))) { return; }
        storage_y0 = tile_origin[3];
    }
    let base = ((absolute.y - storage_y0) * params.width + absolute.x) * 3u;
    let stride = select(params.width * 3u, 3u, params.axis == 0u);
    let coord = select(absolute.y, absolute.x, params.axis == 0u);
    let extent = select(params.height, params.width, params.axis == 0u);

    var filtered = wg_taps[0].xyz * load_rgb_at(base);
    if (coord >= max_r && coord + max_r < extent) {
        // Interior fast path: zero modulo/reflection and single offset arithmetic.
        var low_base = base;
        var high_base = base;
        for (var offset = 1u; offset <= max_r; offset += 1u) {
            low_base -= stride;
            high_base += stride;
            let tap = wg_taps[offset];
            if (offset <= radii.x) {
                filtered.x += tap.x * (source[low_base] + source[high_base]);
            }
            if (offset <= radii.y) {
                filtered.y += tap.y * (source[low_base + 1u] + source[high_base + 1u]);
            }
            if (offset <= radii.z) {
                filtered.z += tap.z * (source[low_base + 2u] + source[high_base + 2u]);
            }
        }
    } else {
        let size = i32(extent);
        let row_base = (absolute.y - storage_y0) * params.width * 3u;
        let col_base = absolute.x * 3u;
        let row_stride = params.width * 3u;
        for (var offset = 1u; offset <= max_r; offset += 1u) {
            let delta = i32(offset);
            let low_c = reflect_index(i32(coord) - delta, size);
            let high_c = reflect_index(i32(coord) + delta, size);
            let low_base = select((low_c - storage_y0) * row_stride + col_base, row_base + low_c * 3u, params.axis == 0u);
            let high_base = select((high_c - storage_y0) * row_stride + col_base, row_base + high_c * 3u, params.axis == 0u);
            let tap = wg_taps[offset];
            if (offset <= radii.x) {
                filtered.x += tap.x * (source[low_base] + source[high_base]);
            }
            if (offset <= radii.y) {
                filtered.y += tap.y * (source[low_base + 1u] + source[high_base + 1u]);
            }
            if (offset <= radii.z) {
                filtered.z += tap.z * (source[low_base + 2u] + source[high_base + 2u]);
            }
        }
    }

    if (params.pad0 != 0u) {
        filtered *= params.weights.xyz;
    }
    if (params.compose == 1u) {
        let acc = vec3<f32>(
            accumulation_source[base],
            accumulation_source[base + 1u],
            accumulation_source[base + 2u],
        );
        filtered += acc;
    } else if (params.compose == 2u) {
        let comp = vec3<f32>(
            compose_source[base],
            compose_source[base + 1u],
            compose_source[base + 2u],
        );
        filtered += params.identity.xyz * comp;
    } else if (params.compose == 3u) {
        let comp = vec3<f32>(
            compose_source[base],
            compose_source[base + 1u],
            compose_source[base + 2u],
        );
        filtered = (comp + params.amount.xyz * filtered) / params.divisor.xyz;
    } else if (params.compose == 4u) {
        let acc = vec3<f32>(
            accumulation_source[base],
            accumulation_source[base + 1u],
            accumulation_source[base + 2u],
        );
        let comp = vec3<f32>(
            compose_source[base],
            compose_source[base + 1u],
            compose_source[base + 2u],
        );
        filtered = (comp + params.amount.xyz * (acc + filtered)) / params.divisor.xyz;
    }
    destination[base] = filtered.x;
    destination[base + 1u] = filtered.y;
    destination[base + 2u] = filtered.z;
}
