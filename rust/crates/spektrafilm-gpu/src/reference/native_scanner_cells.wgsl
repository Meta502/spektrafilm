// Per-cell extrema of the eight original cube vertices. These are the local
// bounds applied after (not during) the native sequential Hermite evaluation.

@group(0) @binding(0) var<uniform> params: NativeScannerParams;
@group(0) @binding(1) var<storage, read> cube: array<f32>;
@group(0) @binding(2) var<storage, read_write> cell_min: array<f32>;
@group(0) @binding(3) var<storage, read_write> cell_max: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = params.resolution;
    let cell_resolution = resolution - 1u;
    let cell_count = cell_resolution * cell_resolution * cell_resolution;
    let cell = gid.y * (cell_resolution * cell_resolution) + gid.x;
    if (cell >= cell_count) {
        return;
    }
    let k = cell % cell_resolution;
    let j = (cell / cell_resolution) % cell_resolution;
    let i = cell / (cell_resolution * cell_resolution);

    for (var channel = 0u; channel < 3u; channel += 1u) {
        var minimum = cube[native_lut_index(resolution, i, j, k, channel)];
        var maximum = minimum;
        for (var di = 0u; di < 2u; di += 1u) {
            for (var dj = 0u; dj < 2u; dj += 1u) {
                for (var dk = 0u; dk < 2u; dk += 1u) {
                    let value = cube[native_lut_index(
                        resolution,
                        i + di,
                        j + dj,
                        k + dk,
                        channel,
                    )];
                    if (value < minimum) {
                        minimum = value;
                    } else if (value > maximum) {
                        maximum = value;
                    }
                }
            }
        }
        let output = cell * 3u + channel;
        cell_min[output] = minimum;
        cell_max[output] = maximum;
    }
}
