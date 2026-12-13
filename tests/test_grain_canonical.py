"""Single-layer Grain equal-area statistics and canonical post-blur (#59)."""

from __future__ import annotations

import numpy as np
import pytest

import spektrafilm.model.grain as grain_module
from spektrafilm.model.grain import apply_grain_to_density
from spektrafilm.utils.optical_scale import canonical_reference_pitch_um
from tests.diagnostics import metrics

pytestmark = pytest.mark.unit

PITCH_2048 = canonical_reference_pitch_um(35.0)
PITCH_3072 = 35_000 / 3072


def _flat(size: int = 96, value: float = 0.6) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.float64)


def test_post_blur_uses_canonical_2048_pixels(monkeypatch):
    captured: list[float] = []
    real = grain_module.fast_gaussian_filter

    def spy(image, sigma, *args, **kwargs):
        captured.append(float(sigma))
        return real(image, sigma, *args, **kwargs)

    monkeypatch.setattr(grain_module, "fast_gaussian_filter", spy)

    apply_grain_to_density(_flat(), pixel_size_um=PITCH_2048, grain_blur=0.65)
    apply_grain_to_density(_flat(), pixel_size_um=PITCH_3072, grain_blur=0.65)

    assert captured[0] == pytest.approx(0.65)
    assert captured[1] == pytest.approx(0.65 * 1.5)


def test_small_subpixel_blur_is_not_dropped(monkeypatch):
    captured: list[float] = []
    real = grain_module.fast_gaussian_filter

    def spy(image, sigma, *args, **kwargs):
        captured.append(float(sigma))
        return real(image, sigma, *args, **kwargs)

    monkeypatch.setattr(grain_module, "fast_gaussian_filter", spy)
    apply_grain_to_density(_flat(), pixel_size_um=PITCH_2048, grain_blur=0.1)
    # The old `> 0.4` pixel gate would have skipped this entirely.
    assert captured == [pytest.approx(0.1)]


def test_zero_blur_is_an_exact_bypass(monkeypatch):
    calls: list[float] = []

    def spy(image, sigma, *args, **kwargs):
        calls.append(float(sigma))
        return image

    monkeypatch.setattr(grain_module, "fast_gaussian_filter", spy)
    apply_grain_to_density(_flat(), pixel_size_um=PITCH_2048, grain_blur=0.0)
    assert calls == []


def test_equal_area_moments_are_stable_across_sampling_density():
    # The same physical aperture (8 um) is compared at two sampling densities.
    # Per-pixel variance legitimately differs; the integrated moments must not.
    np.random.seed(0)
    fine = apply_grain_to_density(_flat(256), pixel_size_um=4.0, grain_blur=0.0)
    np.random.seed(0)
    coarse = apply_grain_to_density(_flat(256), pixel_size_um=8.0, grain_blur=0.0)

    fine_moments = metrics.equal_area_moments(fine, aperture_px=2)  # 8 um
    coarse_moments = metrics.equal_area_moments(coarse, aperture_px=1)  # 8 um
    np.testing.assert_allclose(
        fine_moments.variance, coarse_moments.variance, rtol=0.35, atol=0.01
    )
    # The shared particle-area model keeps a common mean.
    np.testing.assert_allclose(fine_moments.mean, coarse_moments.mean, rtol=0.15, atol=0.02)


def test_per_pixel_variance_may_differ_at_higher_density():
    # This is explicitly *not* a failure: a finer grid legitimately resolves
    # more particles per pixel.
    np.random.seed(0)
    fine = apply_grain_to_density(_flat(256), pixel_size_um=2.0, grain_blur=0.0)
    np.random.seed(0)
    coarse = apply_grain_to_density(_flat(256), pixel_size_um=8.0, grain_blur=0.0)
    assert fine.var() != pytest.approx(coarse.var(), rel=0.01)
