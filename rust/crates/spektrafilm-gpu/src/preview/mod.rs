//! Realtime YCbCr camera preview.
//!
//! On Android, Camera2 owns the producer buffers. A direct ash/Vulkan 1.1
//! renderer imports each distinct `AHardwareBuffer` and samples it through a
//! Vulkan YCbCr conversion sampler. No camera-frame CPU copy, RGB staging
//! image, GPU blit, compute scratch texture, readback, or wgpu device is
//! involved.

#[cfg(any(target_os = "android", test))]
type PreviewResult<T> = Result<T, String>;

#[cfg(target_os = "android")]
mod android;
#[cfg(target_os = "android")]
mod camera;
#[cfg(target_os = "android")]
mod import;
#[cfg(any(target_os = "android", test))]
mod shader;

#[cfg(target_os = "android")]
pub use android::AndroidPreviewRenderer;

/// Public AHardwareBuffer values suffice for standard YUV. Other vendor YUV
/// layouts are candidates only when Vulkan supplies an external-format token;
/// the importer must still validate sampled conversion and image creation.
#[cfg(any(target_os = "android", test))]
fn camera_buffer_has_yuv_import_contract(hardware_format: u32, external_format: u64) -> bool {
    matches!(hardware_format, 17 | 35) || external_format != 0
}

/// Maps display-space UV coordinates back into the camera crop's UV space.
///
/// `display_degrees` is the clockwise rotation the image needs for display.
/// Sampling requires the inverse transform. Matrices are column-major, matching
/// WGSL; UV row zero is the camera image's top row. The crop is applied first so
/// its offsets remain in camera space rather than being rotated into display
/// space.
#[cfg(any(target_os = "android", test))]
fn display_to_sensor_transform(
    display_degrees: u32,
    crop_transform: [[f32; 4]; 4],
) -> [[f32; 4]; 4] {
    let sampling_rotation = (360 - display_degrees % 360) % 360;
    mat4_multiply(rotation_matrix(sampling_rotation), crop_transform)
}

#[cfg(any(target_os = "android", test))]
fn mat4_multiply(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut result = [[0.0f32; 4]; 4];
    for column in 0..4 {
        for row in 0..4 {
            for k in 0..4 {
                result[column][row] += a[k][row] * b[column][k];
            }
        }
    }
    result
}

#[cfg(any(target_os = "android", test))]
fn translation(x: f32, y: f32) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [x, y, 0.0, 1.0],
    ]
}

#[cfg(any(target_os = "android", test))]
fn rotation_matrix(degrees: u32) -> [[f32; 4]; 4] {
    let (cosine, sine) = match degrees {
        0 => (1.0, 0.0),
        90 => (0.0, 1.0),
        180 => (-1.0, 0.0),
        270 => (0.0, -1.0),
        _ => (1.0, 0.0),
    };
    let rotation = [
        [cosine, sine, 0.0, 0.0],
        [-sine, cosine, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    mat4_multiply(
        mat4_multiply(translation(0.5, 0.5), rotation),
        translation(-0.5, -0.5),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn preview_shader_is_valid_wgsl() {
        let module = naga::front::wgsl::parse_str(include_str!("preview.wgsl"))
            .expect("preview WGSL must parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("preview WGSL must validate");
    }

    #[test]
    fn preview_shader_compiles_for_vulkan_11() {
        for entry in ["vs_main", "fs_main"] {
            let words = super::shader::compile_vulkan_11(entry).expect("preview SPIR-V");
            assert!(!words.is_empty(), "{entry} must produce SPIR-V");
        }
    }

    #[test]
    fn clockwise_display_rotation_uses_inverse_sensor_sampling() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let display_corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        // Top-left, top-right, bottom-left and bottom-right sensor samples.
        let cases = [
            (0, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            (90, [[0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]]),
            (180, [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            (270, [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.0, 1.0]]),
        ];
        for (degrees, expected_corners) in cases {
            let transform = super::display_to_sensor_transform(degrees, identity);
            for (display, expected) in display_corners.into_iter().zip(expected_corners) {
                assert_eq!(apply_uv(transform, display), expected, "rotation {degrees}");
            }
        }
    }

    #[test]
    fn camera_crop_is_applied_before_display_rotation() {
        let crop = [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.125, 0.25, 0.0, 1.0],
        ];
        let transform = super::display_to_sensor_transform(90, crop);
        assert_eq!(apply_uv(transform, [0.25, 0.75]), [0.625, 0.75]);
        assert_eq!(apply_uv(transform, [0.75, 0.25]), [0.375, 0.5]);
    }

    #[test]
    fn opaque_yuv_requires_vulkan_contract_instead_of_public_enum_membership() {
        assert!(super::camera_buffer_has_yuv_import_contract(35, 647));
        assert!(super::camera_buffer_has_yuv_import_contract(17, 240));
        // PRIVATE can legally expose a vendor format unknown to the NDK enum.
        // Its Vulkan external-format token, not a vendor-name allowlist, makes
        // it eligible for sampled image import and mandatory conversion checks.
        assert!(super::camera_buffer_has_yuv_import_contract(
            0x7fa3_0c06,
            506
        ));
        assert!(!super::camera_buffer_has_yuv_import_contract(
            0x7fa3_0c06,
            0
        ));
    }

    fn apply_uv(matrix: [[f32; 4]; 4], uv: [f32; 2]) -> [f32; 2] {
        [
            matrix[0][0] * uv[0] + matrix[1][0] * uv[1] + matrix[3][0],
            matrix[0][1] * uv[0] + matrix[1][1] * uv[1] + matrix[3][1],
        ]
    }
}
