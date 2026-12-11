//! Device-prepared scanner calibration for negative paper and positive film.
//!
//! `ColorReferenceService` defaults missing printer references to two zero-RGB
//! samples; `PrintingStage` may instead install explicit 1x1 enlarger outputs.
//! Both cases enter this kernel as device data. Original measured print curves,
//! not the fitted/morphed frame curves, feed these samples. Spectrum integration
//! is deliberately left to the existing
//! validated unified spectrum kernel; this module develops/finalizes the tiny
//! reference pack and applies its device-resident scalars to the frame.

use spektrafilm::error::{Error, Result};
use spektrafilm::RuntimePhotoParams;

pub(super) const SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("scanner_calibration.wgsl"),
);

pub(super) const OP_DEVELOP_REFERENCES: u32 = 0;
pub(super) const OP_FINALIZE: u32 = 1;
pub(super) const OP_PRINT_EXPOSURE: u32 = 2;
pub(super) const OP_XYZ_CORRECTION: u32 = 3;
pub(super) const OP_FILM_EXPOSURE: u32 = 4;
pub(super) const PACK_VALUES: usize = 16;
pub(super) const REFERENCE_VALUES: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScannerCalibration {
    Disabled,
    NegativePrint,
    NegativeScanIdentity,
    PositiveFilm,
}

fn unsupported(reason: &str) -> Error {
    Error::Unsupported(format!(
        "unified prepared reference: {reason} (tracker U-BW)"
    ))
}

/// Select only branches whose reference lifetime is represented exactly.
/// Negative-film scans return early in the reference service and therefore
/// need no pack. Positive-film scans use film density references on device.
pub(super) fn select(parameters: &RuntimePhotoParams) -> Result<ScannerCalibration> {
    if !parameters.scanner.black_correction && !parameters.scanner.white_correction {
        return Ok(ScannerCalibration::Disabled);
    }
    if parameters.io.scan_film {
        if parameters.film.is_negative() {
            return Ok(ScannerCalibration::NegativeScanIdentity);
        }
        return Ok(ScannerCalibration::PositiveFilm);
    }
    if parameters.print.is_negative() {
        return Ok(ScannerCalibration::NegativePrint);
    }
    Err(unsupported(
        "black/white calibration is implemented for film scans and negative-paper printing; calibrated positive-paper printing is unsupported",
    ))
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ScannerCalibrationParams {
    pub width: u32,
    pub height: u32,
    pub operation: u32,
    pub point_count: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    /// [print exposure, encoded black level, encoded white level, unused].
    pub controls: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<ScannerCalibrationParams>() == 48);

pub(super) fn params(
    parameters: &RuntimePhotoParams,
    operation: u32,
    width: usize,
    height: usize,
) -> ScannerCalibrationParams {
    let positive_film = parameters.io.scan_film && parameters.film.is_positive();
    ScannerCalibrationParams {
        width: width as u32,
        height: height as u32,
        operation,
        point_count: if positive_film {
            parameters.film.data.log_exposure.len() as u32
        } else {
            parameters.print.data.log_exposure.len() as u32
        },
        flags: u32::from(parameters.scanner.black_correction)
            | (u32::from(parameters.scanner.white_correction) << 1)
            | (u32::from(parameters.io.scan_film && parameters.film.is_positive()) << 2),
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
        controls: [
            parameters.enlarger.print_exposure as f32,
            parameters.scanner.black_level as f32,
            parameters.scanner.white_level as f32,
            0.0,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm::init_params;

    #[test]
    fn scanner_calibration_branches_are_selected_without_gpu_allocation() {
        let mut negative = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        negative.io.scan_film = false;
        negative.scanner.black_correction = true;
        assert_eq!(
            select(&negative).unwrap(),
            ScannerCalibration::NegativePrint
        );

        negative.io.scan_film = true;
        assert_eq!(
            select(&negative).unwrap(),
            ScannerCalibration::NegativeScanIdentity
        );

        let mut positive = init_params("kodak_ektachrome_100", "kodak_portra_endura").unwrap();
        positive.io.scan_film = true;
        positive.scanner.white_correction = true;
        assert_eq!(select(&positive).unwrap(), ScannerCalibration::PositiveFilm);

        positive.io.scan_film = false;
        positive.print = positive.film.clone();
        let error = select(&positive).unwrap_err().to_string();
        assert!(
            error.contains("calibrated positive-paper printing"),
            "{error}"
        );
    }
}
