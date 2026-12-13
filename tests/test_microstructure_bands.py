"""Physical-band Microstructure contract (spec #51, ticket #61)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spektrafilm.model.microstructure import (
    microstructure_bands,
    standardized_microstructure,
    synthesize_microstructure,
)
from tests.diagnostics import metrics

pytestmark = pytest.mark.unit


def _field(height: int, width: int, structure, pitch, *, seed=3, origin=(0.0, 0.0)):
    return synthesize_microstructure(
        (height, width), structure, pitch, seed=seed, origin_px=origin
    )


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a - a.mean(), b - b.mean())[0, 1])


def _lag_corr(field: np.ndarray, dy: int, dx: int) -> float:
    a = field[: field.shape[0] - dy, : field.shape[1] - dx]
    b = field[dy:, dx:]
    return float(
        np.mean((a - a.mean()) * (b - b.mean()))
        / math.sqrt(float(a.var() * b.var()))
    )


def test_one_shared_scalar_field_has_unity_cross_channel_correlation():
    base = np.full((128, 128, 3), 0.6, dtype=np.float64)
    factor = _field(128, 128, (16.0, 3000.0), 8.0).astype(np.float64)
    out = base * factor[:, :, None]
    moments = metrics.equal_area_moments(out, aperture_px=1)
    variance = float(moments.variance.mean())
    assert variance > 0.0
    assert float(moments.cross_covariance[0, 1]) == pytest.approx(variance, rel=0.02)
    assert float(moments.cross_covariance[1, 2]) == pytest.approx(variance, rel=0.02)


def test_seed_repeats_and_independent_seeds_differ():
    a = _field(96, 96, (16.0, 3000.0), 8.0, seed=1)
    b = _field(96, 96, (16.0, 3000.0), 8.0, seed=1)
    c = _field(96, 96, (16.0, 3000.0), 8.0, seed=2)
    np.testing.assert_array_equal(a, b)
    assert abs(_corr(a, c)) < 0.2


def test_a_crop_is_the_corresponding_region_of_the_complete_field():
    complete = _field(300, 300, (4.0, 3000.0), 8.0, origin=(0.0, 0.0))
    crop = _field(100, 100, (4.0, 3000.0), 8.0, origin=(100.0, 100.0))
    np.testing.assert_array_equal(crop, complete[100:200, 100:200])


def test_row_and_column_width_do_not_shift_the_field():
    wide = _field(96, 160, (16.0, 3000.0), 8.0)
    narrow = _field(96, 64, (16.0, 3000.0), 8.0)
    np.testing.assert_array_equal(narrow[:, :64], wide[:, :64])
    tall = _field(160, 64, (16.0, 3000.0), 8.0)
    np.testing.assert_array_equal(tall[:96, :], wide[:, :64])


def test_tile_origin_reproduces_the_complete_frame():
    complete = _field(192, 192, (16.0, 3000.0), 8.0)
    tile = _field(64, 64, (16.0, 3000.0), 8.0, origin=(64.0, 128.0))
    np.testing.assert_array_equal(tile, complete[64:128, 128:192])


@pytest.mark.parametrize(
    "structure",
    [(0.2, 30.0), (0.5, 3000.0), (4.0, 3000.0), (16.0, 3000.0), (100.0, 3000.0)],
)
def test_equal_area_moments_are_stable_across_sampling_density(structure):
    coarse = _field(256, 256, structure, 16.0)
    fine = _field(512, 512, structure, 8.0)
    reduced = metrics.block_reduce(fine, 2)
    assert reduced.shape == coarse.shape
    assert float(coarse.mean()) == pytest.approx(1.0, abs=0.03)
    assert float(reduced.mean()) == pytest.approx(1.0, abs=0.03)
    # The common-grid standard deviation is the stable equal-area statistic;
    # native per-pixel variance legitimately differs with sampling density.
    assert float(coarse.std()) == pytest.approx(float(reduced.std()), rel=0.10)
    assert float(coarse.var()) == pytest.approx(float(reduced.var()), rel=0.20)


def test_lag_covariance_follows_the_physical_clumping_response():
    structure = (16.0, 3000.0)
    pitch = 8.0
    bands = microstructure_bands(structure, pitch)
    field = standardized_microstructure((256, 256), bands, seed=11)
    # Resolved clumping: the band scale is the stored physical blur, so the
    # expected covariance is the Gaussian of the area-integrated model.
    for lag in (1, 2, 4):
        expected = math.exp(-((lag * pitch) ** 2) / (4.0 * bands.sigma_um**2))
        assert _lag_corr(field, lag, 0) == pytest.approx(expected, abs=0.08)
        assert _lag_corr(field, 0, lag) == pytest.approx(expected, abs=0.08)


def test_canonical_low_frequencies_nest_for_a_resolved_blur():
    structure = (16.0, 3000.0)
    coarse = _field(192, 192, structure, 16.0, seed=7)
    fine = _field(384, 384, structure, 8.0, seed=7)
    reduced = metrics.block_reduce(fine, 2)
    assert _corr(coarse, reduced) > 0.9


def test_native_sampling_adds_real_high_frequency_detail():
    structure = (4.0, 3000.0)
    fine = _field(512, 512, structure, 8.0, seed=5)
    coarse = _field(256, 256, structure, 16.0, seed=5)
    # Reconstruct the coarse field at the fine sampling: a correctly scaled
    # field must carry more real high-frequency energy than an enlarged coarse
    # approximation.
    from skimage.transform import resize

    enlarged = resize(
        coarse, fine.shape, order=1, mode="reflect", anti_aliasing=False, preserve_range=True
    )
    assert metrics.high_pass_energy(fine) > 1.5 * metrics.high_pass_energy(enlarged)


def test_subpixel_activation_is_continuous_at_the_shipped_default():
    low = _field(128, 128, (0.2, 15.0), 17.0)
    high = _field(128, 128, (0.2, 30.0), 17.0)
    assert not np.array_equal(high, np.ones_like(high))
    assert float(high.std()) < 0.01
    assert float(high.std()) == pytest.approx(2.0 * float(low.std()), rel=0.01)


def test_zero_amplitude_is_an_exact_bypass_and_band_identities_are_finite():
    ones = np.ones((48, 48), dtype=np.float64)
    np.testing.assert_array_equal(_field(48, 48, (16.0, 0.0), 8.0), ones)
    # A configured zero blur is a white field, not a silent bypass.
    white = _field(64, 64, (0.0, 3000.0), 8.0)
    assert not np.array_equal(white, np.ones_like(white))
    assert np.isfinite(white).all()
    zero_pitch_bands = microstructure_bands((16.0, 0.0), 8.0)
    assert zero_pitch_bands.variance == 0.0


def test_odd_and_transposed_geometries_have_no_border_or_seam_jump():
    for shape in ((65, 127), (127, 65), (61, 63)):
        field = _field(*shape, (16.0, 3000.0), 8.0)
        assert np.isfinite(field).all()
        assert metrics.border_discontinuity(field) < 4.0 * float(field.std())
        assert metrics.seam_score(field) < 4.0 * float(field.std())


def test_runtime_crop_and_upscale_keep_absolute_film_origin():
    from spektrafilm.runtime.params_schema import IOParams
    from spektrafilm.runtime.services.resize import ResizingService
    from spektrafilm.utils.crop_resize import crop_origin

    image = np.zeros((120, 160, 3), dtype=np.float64)
    io = IOParams(crop=True, crop_center=(0.45, 0.55), crop_size=(0.5, 0.4))
    service = ResizingService(io, film_format_mm=35.0)
    cropped = service.crop_and_rescale(image)
    expected = crop_origin(image.shape[:2], center=io.crop_center, size=io.crop_size)
    assert service.origin_px == (float(expected[0]), float(expected[1]))

    io.upscale_factor = 2.0
    upscaled = ResizingService(io, film_format_mm=35.0)
    out = upscaled.crop_and_rescale(image)
    assert upscaled.origin_px == (expected[0] * 2.0, expected[1] * 2.0)
    assert out.shape[0] == 2 * cropped.shape[0]
    assert upscaled.pixel_size_um == pytest.approx(service.pixel_size_um / 2.0)


def test_lag_covariance_is_stable_over_independent_seeds():
    structure = (16.0, 3000.0)
    pitch = 8.0
    bands = microstructure_bands(structure, pitch)
    lags = (1, 2, 3, 4)
    measured = {lag: [] for lag in lags}
    for seed in range(12):
        field = standardized_microstructure((192, 192), bands, seed=seed)
        for lag in lags:
            measured[lag].append(_lag_corr(field, lag, 0))
    for lag in lags:
        expected = math.exp(-((lag * pitch) ** 2) / (4.0 * bands.sigma_um**2))
        assert float(np.mean(measured[lag])) == pytest.approx(expected, abs=0.06)


def test_low_frequency_spectrum_nests_across_sampling_density():
    structure = (16.0, 3000.0)
    coarse = _field(192, 192, structure, 16.0, seed=9)
    fine = _field(384, 384, structure, 8.0, seed=9)

    def low_band_power(field: np.ndarray) -> float:
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(field - field.mean()))) ** 2
        fy = np.fft.fftshift(np.fft.fftfreq(field.shape[0]))
        fx = np.fft.fftshift(np.fft.fftfreq(field.shape[1]))
        fr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        return float(spectrum[(fr > 0.01) & (fr < 0.15)].mean())

    reduced = metrics.block_reduce(fine, 2)
    assert low_band_power(coarse) == pytest.approx(low_band_power(reduced), rel=0.20)


def test_fractional_origins_and_non_integer_pitches_have_no_seam():
    # Upscale/crop can put the first sample on a fraction of the reference grid.
    field = _field(97, 131, (4.0, 3000.0), 7.0, origin=(0.25, 0.75))
    assert np.isfinite(field).all()
    assert metrics.border_discontinuity(field) < 4.0 * float(field.std())
    assert metrics.seam_score(field) < 4.0 * float(field.std())
    # A non-integer physical pitch still yields valid equal-area statistics.
    other = _field(83, 111, (4.0, 3000.0), 11.3)
    assert np.isfinite(other).all()
    assert 0.0 < float(other.std()) < 1.0


def test_band_variance_weights_are_normalized_for_linear_interpolation():
    from spektrafilm.model.microstructure import (
        _BAND_VARIANCE_WEIGHTS,
        _INTERPOLATION_VARIANCE_2D,
    )

    assert sum(_BAND_VARIANCE_WEIGHTS) * _INTERPOLATION_VARIANCE_2D == pytest.approx(1.0)


def test_band_scale_is_continuous_across_sigma_equal_pitch():
    pitch = 8.0
    at = microstructure_bands((pitch, 3000.0), pitch).band_scale_um
    below = microstructure_bands((pitch - 1e-6, 3000.0), pitch).band_scale_um
    above = microstructure_bands((pitch + 1e-6, 3000.0), pitch).band_scale_um
    assert below == pytest.approx(at, rel=1e-6)
    assert above == pytest.approx(at, rel=1e-6)
