// Shared native scanner layout. Tables use the runtime's [i][j][k][channel]
// flattening, with i/j/k corresponding to physical C/M/Y respectively.

struct NativeScannerParams {
    resolution: u32,
    bands: u32,
    sample_count: u32,
    // Logical image width: keeps large scan launches two-dimensional.
    row_stride: u32,
    data_min: vec4<f32>,
    data_max: vec4<f32>,
    normalization: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

fn native_lut_index(resolution: u32, i: u32, j: u32, k: u32, channel: u32) -> u32 {
    return ((i * resolution + j) * resolution + k) * 3u + channel;
}
