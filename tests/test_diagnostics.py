"""Self-tests for the scientific diagnostics used by spec #51.

Ticket #52 requires both directions of proof:
* known-good analytic cases pass the measurements, and
* deliberately shifted / blurred / energy-losing / seam-producing / anisotropic
  / covariance-mismatched cases fail the matching measurement.

These tests are the negative oracle. They run on linear, unclipped analytic
fields and do not touch the production pipeline.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.diagnostics import analytic, fields, metrics

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Positive analytic cases
# ---------------------------------------------------------------------------


def test_gaussian_psf_is_unit_energy_and_centred():
    psf = analytic.impulse_response(size=257, sigma=2.0)
    energy = metrics.channel_energy(psf)
    np.testing.assert_allclose(energy, [1.0, 1.0, 1.0], rtol=1e-9)
    cy, cx = metrics.centroid(psf)
    assert abs(cy - 128.0) < 1e-6 and abs(cx - 128.0) < 1e-6


def test_gaussian_mtf_matches_analytic():
    sigma = 2.0
    psf = analytic.impulse_response(size=257, sigma=sigma)
    freqs, mtf = metrics.mtf_from_psf(psf)
    for f in (0.02, 0.05, 0.1, 0.15):
        got = metrics.mtf_value(freqs, mtf, f)
        want = metrics.gaussian_mtf_value(sigma, f)
        assert abs(got - want) < 0.02, (f, got, want)
    estimated = metrics.gaussian_sigma_from_mtf(freqs, mtf)
    assert estimated == pytest.approx(sigma, rel=0.03)


def test_impulse_energy_fraction_matches_2d_gaussian():
    sigma = 3.0
    psf = analytic.impulse_response(size=513, sigma=sigma)
    for radius_sigmas, expected in ((1.0, 1 - math.exp(-0.5)), (2.0, 1 - math.exp(-2.0)), (3.0, 1 - math.exp(-4.5))):
        got = metrics.radial_energy_fraction(psf, radius_sigmas * sigma)
        assert got == pytest.approx(expected, abs=0.01), (radius_sigmas, got, expected)


def test_edge_width_matches_gaussian_prediction():
    sigma = 2.0
    edge = analytic.edge_response(size=257, sigma=sigma)
    width = metrics.edge_10_90_width(metrics.edge_response(edge, axis=1))
    # 10-90 width of a Gaussian-blurred step is 2 * 1.2816 * sigma.
    assert width == pytest.approx(2.5631 * sigma, rel=0.05)


def test_sinusoidal_response_matches_mtf():
    period = 8.0
    sigma = 1.5
    field, expected = analytic.sinusoid_response(period_px=period, sigma=sigma)
    got = metrics.sinusoidal_response(field, period_px=period)
    assert got == pytest.approx(expected, rel=0.02)


def test_isotropic_psf_has_unit_isotropy():
    psf = analytic.impulse_response(size=257, sigma=2.0)
    fy, y = metrics.mtf_along_axis(psf, axis=0)
    fx, x = metrics.mtf_along_axis(psf, axis=1)
    ratio = metrics.isotropy_ratio(fy, y, fx, x, sample_freqs=(0.05, 0.1))
    assert ratio == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# Geometry, pitch, and resampling provenance
# ---------------------------------------------------------------------------


def test_pitch_follows_35mm_long_edge_crop_and_upscale():
    assert fields.virtual_pitch_um(height=2048, width=3072) == pytest.approx(35_000 / 3072)
    # Crop does not change the pitch: it is computed before crop.
    assert fields.virtual_pitch_um(height=1500, width=2000) == pytest.approx(35_000 / 2000)
    # Explicit upscale divides the physical pitch.
    assert fields.virtual_pitch_um(height=1000, width=1000, upscale_factor=2.0) == pytest.approx(17.5)


def test_geometry_matrix_is_exact_and_covers_required_framings():
    cases = fields.geometry_matrix(long_edges=(128, 129))
    names = {c.name for c in cases}
    for required in (
        "square_landscape_128",
        "four_three_portrait_128",
        "three_two_landscape_128",
        "sixteen_nine_landscape_128",
        "pano_239_landscape_128",
        "ultra_three_one_landscape_128",
        "odd_seven_five_129",
        "tiny_secondary_128",
        "transposed_three_two_128",
    ):
        assert required in names, required
    for case in cases:
        assert case.height > 0 and case.width > 0
        assert max(case.height, case.width) == case.long_edge
        assert case.pitch_um == pytest.approx(35_000 / case.long_edge)


def test_area_resample_preserves_constant_and_mean():
    constant = fields.flat(64, 96, 0.42)
    reduced = fields.area_resample_to_pitch(constant, source_pitch_um=10.0, target_pitch_um=20.0)
    np.testing.assert_allclose(reduced, 0.42, atol=1e-12)
    ramp = fields.sinusoid(64, 96, period_um=640.0, pitch_um=10.0)
    coarse = fields.area_resample_to_pitch(ramp, source_pitch_um=10.0, target_pitch_um=20.0)
    assert coarse.mean() == pytest.approx(ramp.mean(), abs=1e-9)


def test_block_reduce_odd_tail_covers_partial_blocks():
    field = np.ones((5, 7), dtype=np.float64)
    reduced = metrics.block_reduce(field, 2)
    # 5 -> 3 blocks, 7 -> 4 blocks; every output block is the mean of its
    # actually covered pixels, so an all-ones field stays exactly one.
    assert reduced.shape == (3, 4)
    np.testing.assert_allclose(reduced, 1.0)


# ---------------------------------------------------------------------------
# Negative oracle: bad implementations must be rejected
# ---------------------------------------------------------------------------


def test_shift_is_rejected_by_centroid():
    psf = analytic.impulse_response(size=129, sigma=2.0)
    shifted = analytic.shift(psf, dy=3, dx=-2)
    cy0, cx0 = metrics.centroid(psf)
    cy1, cx1 = metrics.centroid(shifted)
    assert abs((cy1 - cy0) - 3) < 0.05
    assert abs((cx1 - cx0) + 2) < 0.05


def test_extra_blur_is_rejected_by_mtf_sigma():
    psf = analytic.impulse_response(size=257, sigma=2.0)
    blurred = analytic.extra_blur(psf, 2.0)
    f0, m0 = metrics.mtf_from_psf(psf)
    f1, m1 = metrics.mtf_from_psf(blurred)
    s0 = metrics.gaussian_sigma_from_mtf(f0, m0)
    s1 = metrics.gaussian_sigma_from_mtf(f1, m1)
    assert s1 > s0 * 1.3


def test_energy_loss_is_rejected_by_energy():
    psf = analytic.impulse_response(size=129, sigma=2.0)
    lost = analytic.lose_energy(psf, 0.8)
    ratio = metrics.channel_energy(lost) / metrics.channel_energy(psf)
    assert np.allclose(ratio, 0.8, atol=1e-9)
    assert not np.allclose(ratio, 1.0, atol=1e-3)


def test_anisotropy_is_rejected_by_isotropy():
    psf = analytic.impulse_response(size=257, sigma=2.0)
    anisotropic = analytic.anisotropic_blur(psf, sigma_y=1.0, sigma_x=3.0)
    fy, y = metrics.mtf_along_axis(anisotropic, axis=0)
    fx, x = metrics.mtf_along_axis(anisotropic, axis=1)
    ratio = metrics.isotropy_ratio(fy, y, fx, x, sample_freqs=(0.05, 0.1))
    assert abs(ratio - 1.0) > 0.15


def test_seam_is_rejected_by_seam_score():
    clean = analytic.gaussian_blur(fields.step_target(128, 160, cell_um=16.0, pitch_um=4.0), 1.0)
    seamed = analytic.add_seam(clean, column=80, amplitude=0.3)
    assert metrics.seam_score(seamed) > 5.0 * metrics.seam_score(clean)


def test_border_duplication_is_rejected_by_border_discontinuity():
    field = analytic.gaussian_blur(fields.pink_noise(128, 160, pitch_um=4.0, seed=3), 1.0)
    duplicated = analytic.duplicate_border(field, width=4)
    assert metrics.border_discontinuity(duplicated, width=4) > metrics.border_discontinuity(field, width=4) + 0.5


def test_covariance_mismatch_is_rejected_by_cross_channel_covariance():
    field = analytic.correlated_field(96, 120, pitch_um=4.0, seed=7, correlation=0.9)
    mismatched = analytic.covariance_mismatch(field)
    good = metrics.equal_area_moments(field, aperture_px=2).cross_covariance
    bad = metrics.equal_area_moments(mismatched, aperture_px=2).cross_covariance
    # Correlated channels have a strongly positive off-diagonal covariance;
    # the mismatch destroys or inverts it.
    assert good[0, 1] > 0.3
    assert bad[0, 1] < 0.5 * good[0, 1]


def test_native_detail_separates_real_detail_from_enlarged_coarse_noise():
    pitch = 4.0
    fine = fields.pink_noise(256, 256, pitch_um=pitch, seed=11)
    # Coarse field enlarged back to native size is the forbidden coarse-noise
    # substitute for native detail.
    coarse = fields.area_resample_to_pitch(fine, source_pitch_um=pitch, target_pitch_um=16.0)
    from skimage.transform import resize

    enlarged = np.stack(
        [
            resize(
                coarse[..., c],
                fine.shape[:2],
                order=1,
                mode="reflect",
                anti_aliasing=False,
                preserve_range=True,
            )
            for c in range(fine.shape[2])
        ],
        axis=-1,
    )
    assert metrics.high_pass_energy(fine) > 2.0 * metrics.high_pass_energy(enlarged)


def test_equal_area_moments_nest_across_sampling_densities():
    # The same physical 1/f field, sampled densely and then area-reduced to a
    # coarser density, must keep the same mean and variance over the same
    # physical aperture. This is the contract Grain/Microstructure must meet.
    pitch_fine = 2.0
    pitch_coarse = 4.0
    fine = fields.pink_noise(256, 256, pitch_um=pitch_fine, seed=5)
    coarse = fields.area_resample_to_pitch(fine, source_pitch_um=pitch_fine, target_pitch_um=pitch_coarse)
    m_fine = metrics.equal_area_moments(fine, aperture_px=8)  # 16 µm
    m_coarse = metrics.equal_area_moments(coarse, aperture_px=4)  # 16 µm
    assert m_fine.mean.shape == m_coarse.mean.shape
    np.testing.assert_allclose(m_fine.variance, m_coarse.variance, rtol=0.2, atol=0.02)
