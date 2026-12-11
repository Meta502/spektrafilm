//! Deterministic host-only scheduling for exact tiled FFT diffusion.
//!
//! A candidate is a balanced power-of-two grid. Every transform retains the
//! complete `4 * radius` linear-convolution extent; the scheduler never
//! truncates the PSF or substitutes a flat/full-frame fallback.

use spektrafilm::error::{Error, Result};
use spektrafilm::model::diffusion::diffusion_filter_halo_px;
use spektrafilm::params::DiffusionFilterParams;

use super::diffusion_tiled::{suggested_diffusion_tile_size, DiffusionTile};

const GRID_COUNTS: [usize; 5] = [1, 2, 4, 8, 16];
const MAX_DIFFUSION_OPERATIONS: usize = 48 * 1024;
const BYTES_PER_COMPLEX_SAMPLE: u64 = 2 * 4;
const RGB_CHANNELS: usize = 3;

#[derive(Debug)]
struct Candidate {
    columns: usize,
    rows: usize,
    tiles: Vec<DiffusionTile>,
    fft_width: usize,
    fft_height: usize,
    complex_bytes: u64,
    transform_work: u128,
    operations: usize,
}

impl Candidate {
    fn rank(
        &self,
        suggested_grid: (usize, usize),
    ) -> (u128, usize, usize, u64, usize, usize, usize) {
        let suggestion_distance =
            self.columns.abs_diff(suggested_grid.0) + self.rows.abs_diff(suggested_grid.1);
        (
            self.transform_work,
            self.operations,
            self.tiles.len(),
            self.complex_bytes,
            suggestion_distance,
            self.columns,
            self.rows,
        )
    }

    fn fits(&self, per_complex_buffer_limit: u64) -> bool {
        self.complex_bytes <= per_complex_buffer_limit
            && self.operations <= MAX_DIFFUSION_OPERATIONS
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Unsupported(message.into())
}

fn boundary(extent: usize, index: usize, parts: usize) -> usize {
    ((index as u128 * extent as u128) / parts as u128) as usize
}

fn tile_fft_extent(tile_extent: usize, radius: usize, axis: &str) -> Result<usize> {
    let padding = radius
        .checked_mul(4)
        .ok_or_else(|| unsupported(format!("diffusion {axis} halo size overflow")))?;
    tile_extent
        .checked_add(padding)
        .and_then(|extent| extent.checked_next_power_of_two())
        .ok_or_else(|| unsupported(format!("diffusion FFT {axis} overflow")))
}

fn evaluate_grid(
    width: usize,
    height: usize,
    radius: usize,
    columns: usize,
    rows: usize,
) -> Result<Option<Candidate>> {
    if columns == 0 || rows == 0 || columns > width || rows > height {
        return Ok(None);
    }

    let tile_count = columns
        .checked_mul(rows)
        .ok_or_else(|| unsupported("diffusion tile count overflow"))?;
    let mut tiles = Vec::with_capacity(tile_count);
    let mut fft_width = 1usize;
    let mut fft_height = 1usize;
    for row in 0..rows {
        let y0 = boundary(height, row, rows);
        let y1 = boundary(height, row + 1, rows);
        for column in 0..columns {
            let x0 = boundary(width, column, columns);
            let x1 = boundary(width, column + 1, columns);
            if x0 == x1 || y0 == y1 {
                return Ok(None);
            }
            let tile = DiffusionTile::new(x0, y0, x1, y1);
            fft_width = fft_width.max(tile_fft_extent(tile.width(), radius, "width")?);
            fft_height = fft_height.max(tile_fft_extent(tile.height(), radius, "height")?);
            tiles.push(tile);
        }
    }

    let plane_values = fft_width
        .checked_mul(fft_height)
        .ok_or_else(|| unsupported("diffusion FFT plane size overflow"))?;
    let complex_bytes = (plane_values as u64)
        .checked_mul(BYTES_PER_COMPLEX_SAMPLE)
        .ok_or_else(|| unsupported("diffusion complex buffer size overflow"))?;
    let log_width = fft_width.trailing_zeros() as usize;
    let log_height = fft_height.trailing_zeros() as usize;

    // DiffusionTiledPlan runs every tile at the plan-wide maximum geometry.
    // Include all RGB signal transforms, but not PSF setup, in this work key.
    let transform_work = (plane_values as u128)
        .checked_mul((log_width + log_height) as u128)
        .and_then(|work| work.checked_mul(tile_count as u128))
        .and_then(|work| work.checked_mul(RGB_CHANNELS as u128))
        .ok_or_else(|| unsupported("diffusion transform work overflow"))?;

    // Per tile/channel: input setup, forward and inverse row/column stages,
    // multiplication, and crop. Each channel also has one PSF setup dispatch.
    let per_tile = 3usize
        .checked_add(2 * log_width)
        .and_then(|operations| operations.checked_add(2 * log_height))
        .ok_or_else(|| unsupported("diffusion per-tile dispatch count overflow"))?;
    let operations = RGB_CHANNELS
        .checked_mul(RGB_CHANNELS + log_width + log_height)
        .and_then(|setup| {
            RGB_CHANNELS
                .checked_mul(tile_count)
                .and_then(|count| count.checked_mul(per_tile))
                .and_then(|count| count.checked_add(setup))
        })
        .ok_or_else(|| unsupported("diffusion dispatch count overflow"))?;

    Ok(Some(Candidate {
        columns,
        rows,
        tiles,
        fft_width,
        fft_height,
        complex_bytes,
        transform_work,
        operations,
    }))
}

/// Select an exact diffusion grid without reading pixels or allocating Vulkan
/// resources. The returned operation count includes one PSF setup per RGB
/// channel: `3 * (3 + log2(fw) + log2(fh)) + 3 * tile_count * (3 + 2*log2(fw) + 2*log2(fh))`.
///
/// Candidates are ranked by modeled scalar transform work, dispatch count,
/// tile count, and one-channel complex-plane bytes, in that order. The legacy
/// suggested tile size is only a final deterministic grid preference; it never
/// forces hundreds of small tiles when a coarser balanced grid has less work.
pub(super) fn plan_diffusion_tiles(
    p: &DiffusionFilterParams,
    width: usize,
    height: usize,
    pixel_size_um: f64,
    per_complex_buffer_limit: u64,
) -> Result<(Vec<DiffusionTile>, usize)> {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return Ok((Vec::new(), 0));
    }
    if width == 0 || height == 0 {
        return Err(Error::InvalidParameter(
            "diffusion scheduling needs nonzero image dimensions".to_string(),
        ));
    }
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "diffusion pixel size must be finite and positive, got {pixel_size_um}"
        )));
    }

    let radius = diffusion_filter_halo_px(p, pixel_size_um, width, height);
    if radius == 0 {
        return Err(unsupported(
            "active diffusion has no supported nonzero PSF; refusing a fallback",
        ));
    }
    let (suggested_width, suggested_height) = suggested_diffusion_tile_size(radius);
    let suggested_grid = (
        width.div_ceil(suggested_width).clamp(1, GRID_COUNTS[4]),
        height.div_ceil(suggested_height).clamp(1, GRID_COUNTS[4]),
    );

    let mut best: Option<Candidate> = None;
    for columns in GRID_COUNTS {
        if columns > width {
            continue;
        }
        for rows in GRID_COUNTS {
            if rows > height {
                continue;
            }
            let Some(candidate) = evaluate_grid(width, height, radius, columns, rows)? else {
                continue;
            };
            if !candidate.fits(per_complex_buffer_limit) {
                continue;
            }
            let replace = best.as_ref().is_none_or(|current| {
                candidate.rank(suggested_grid) < current.rank(suggested_grid)
            });
            if replace {
                best = Some(candidate);
            }
        }
    }

    let Some(best) = best else {
        return Err(unsupported(format!(
            "no balanced diffusion grid fits {per_complex_buffer_limit} bytes per complex buffer and {MAX_DIFFUSION_OPERATIONS} dispatches; image={width}x{height}, radius={radius}, suggested tile={suggested_width}x{suggested_height}"
        )));
    };
    Ok((best.tiles, best.operations))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn black_pro_mist(spatial_scale: f64) -> DiffusionFilterParams {
        DiffusionFilterParams {
            active: true,
            spatial_scale,
            ..DiffusionFilterParams::default()
        }
    }

    #[test]
    fn inactive_defaults_return_empty_without_validating_metadata() {
        let mut p = DiffusionFilterParams::default();
        for inactive in [
            p.clone(),
            DiffusionFilterParams {
                active: true,
                strength: 0.0,
                ..p.clone()
            },
            DiffusionFilterParams {
                active: true,
                spatial_scale: 0.0,
                ..p.clone()
            },
        ] {
            let (tiles, operations) = plan_diffusion_tiles(&inactive, 0, 0, f64::NAN, 0).unwrap();
            assert!(tiles.is_empty());
            assert_eq!(operations, 0);
        }
        p.active = true;
        assert!(plan_diffusion_tiles(&p, 0, 10, 1.0, 1024).is_err());
        assert!(plan_diffusion_tiles(&p, 10, 10, 0.0, 1024).is_err());
    }

    #[test]
    fn known_35mm_black_pro_mist_uses_balanced_two_by_two() {
        // This scale puts r=1290 just inside the 8192 limit for a 3000-pixel
        // tile. The old 256-pixel tiles require that same FFT plane.
        let p = black_pro_mist(0.99);
        let (width, height) = (6000usize, 4500usize);
        let pixel_size_um = 35000.0 / 6000.0;
        let radius = diffusion_filter_halo_px(&p, pixel_size_um, width, height);
        assert_eq!(radius, 1290);

        let exact_plane_bytes = 8192u64 * 8192 * BYTES_PER_COMPLEX_SAMPLE;
        let (tiles, operations) =
            plan_diffusion_tiles(&p, width, height, pixel_size_um, exact_plane_bytes).unwrap();
        assert_eq!(
            tiles,
            [
                DiffusionTile::new(0, 0, 3000, 2250),
                DiffusionTile::new(3000, 0, 6000, 2250),
                DiffusionTile::new(0, 2250, 3000, 4500),
                DiffusionTile::new(3000, 2250, 6000, 4500),
            ]
        );
        let selected = evaluate_grid(width, height, radius, 2, 2).unwrap().unwrap();
        assert_eq!((selected.fft_width, selected.fft_height), (8192, 8192));
        assert_eq!(selected.complex_bytes, 512 * 1024 * 1024);
        assert_eq!(selected.complex_bytes, exact_plane_bytes);

        let per_tile = 3 + 2 * 13 + 2 * 13;
        assert_eq!(per_tile, 55);
        assert_eq!(operations, 3 * (3 + 26) + 3 * 4 * per_tile);
        assert_eq!(operations, 747);

        let old_tile_count = width.div_ceil(256) * height.div_ceil(256);
        assert_eq!(old_tile_count, 432);
        assert_eq!(old_tile_count, 108 * tiles.len());
        assert_eq!((256 + 4 * radius).next_power_of_two(), 8192);
    }

    #[test]
    fn every_balanced_candidate_keeps_the_complete_linear_halo() {
        for &(width, height) in &[(1, 1), (17, 9), (127, 65), (301, 173)] {
            for &radius in &[1, 20, 192, 193, 256, 1290] {
                for columns in GRID_COUNTS {
                    for rows in GRID_COUNTS {
                        let Some(candidate) =
                            evaluate_grid(width, height, radius, columns, rows).unwrap()
                        else {
                            continue;
                        };
                        assert_eq!(candidate.tiles.len(), columns * rows);
                        assert_eq!(
                            candidate
                                .tiles
                                .iter()
                                .map(|tile| tile.width() * tile.height())
                                .sum::<usize>(),
                            width * height
                        );
                        for tile in &candidate.tiles {
                            assert!(candidate.fft_width >= tile.width() + 4 * radius);
                            assert!(candidate.fft_height >= tile.height() + 4 * radius);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn small_frames_and_suggestion_radius_boundaries_are_exact() {
        let p = black_pro_mist(1.0);
        let (tiles, operations) = plan_diffusion_tiles(&p, 127, 65, 1000.0, u64::MAX).unwrap();
        assert!(!tiles.is_empty());
        assert_eq!(diffusion_filter_halo_px(&p, 1000.0, 127, 65), 8);
        assert_eq!(
            tiles
                .iter()
                .map(|tile| tile.width() * tile.height())
                .sum::<usize>(),
            127 * 65
        );
        assert!(operations <= MAX_DIFFUSION_OPERATIONS);

        assert_eq!(suggested_diffusion_tile_size(192), (256, 256));
        assert_eq!(suggested_diffusion_tile_size(193), (252, 252));
        assert_eq!(suggested_diffusion_tile_size(255), (4, 4));
        assert_eq!(suggested_diffusion_tile_size(256), (1, 1));
        assert_eq!(tile_fft_extent(256, 192, "width").unwrap(), 1024);
        assert_eq!(tile_fft_extent(252, 193, "width").unwrap(), 1024);
    }

    #[test]
    fn non_square_grid_is_balanced_and_deterministic() {
        let p = black_pro_mist(0.1);
        let budget = u64::MAX;
        let first = plan_diffusion_tiles(&p, 1000, 250, 20.0, budget).unwrap();
        let second = plan_diffusion_tiles(&p, 1000, 250, 20.0, budget).unwrap();
        assert_eq!(first.0, second.0);
        assert_eq!(first.1, second.1);
        assert_eq!(
            first
                .0
                .iter()
                .map(|tile| tile.width() * tile.height())
                .sum::<usize>(),
            1000 * 250
        );
        assert_eq!(first.0.first().unwrap().x0, 0);
        assert_eq!(first.0.first().unwrap().y0, 0);
        assert_eq!(first.0.last().unwrap().x1, 1000);
        assert_eq!(first.0.last().unwrap().y1, 250);
    }

    #[test]
    fn exact_plane_budget_is_inclusive_and_tighter_budget_is_unsupported() {
        let p = black_pro_mist(0.99);
        let pixel_size_um = 35000.0 / 6000.0;
        let exact = 8192u64 * 8192 * BYTES_PER_COMPLEX_SAMPLE;
        plan_diffusion_tiles(&p, 6000, 4500, pixel_size_um, exact).unwrap();
        let error = plan_diffusion_tiles(&p, 6000, 4500, pixel_size_um, exact - 1)
            .expect_err("every axis still needs an 8192 FFT");
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(error.to_string().contains("per complex buffer"));
    }

    #[test]
    fn dispatch_cap_filters_fine_high_radius_grids() {
        let candidate = evaluate_grid(100_000, 100_000, 10_000, 16, 16)
            .unwrap()
            .unwrap();
        assert_eq!((candidate.fft_width, candidate.fft_height), (65536, 65536));
        assert_eq!(candidate.operations, 3 * (3 + 32) + 3 * 256 * (3 + 32 + 32));
        assert!(candidate.operations > MAX_DIFFUSION_OPERATIONS);
        assert!(!candidate.fits(u64::MAX));
    }
}
