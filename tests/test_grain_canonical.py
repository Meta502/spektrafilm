"""Single-layer Grain equal-area statistics and canonical post-blur (#59)."""

from __future__ import annotations

import numpy as np
import pytest

import spektrafilm.model.grain as grain_module
from spektrafilm.model.grain import apply_grain_to_density, apply_grain_to_density_layers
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


# ---------------------------------------------------------------------------
# Layered Grain / dye clouds (#60)
# ---------------------------------------------------------------------------


def _layered_input(size: int = 192):
    density_layers = np.full((size, size, 3, 3), 0.45, dtype=np.float64)
    density_max_layers = np.full((3, 3), 1.6, dtype=np.float64)
    return density_layers, density_max_layers


def test_layered_post_blur_uses_canonical_2048_pixels(monkeypatch):
    captured: list[float] = []
    real = grain_module.fast_gaussian_filter

    def spy(image, sigma, *args, **kwargs):
        captured.append(float(sigma))
        return real(image, sigma, *args, **kwargs)

    monkeypatch.setattr(grain_module, "fast_gaussian_filter", spy)
    for pitch in (PITCH_2048, PITCH_3072):
        layers, maxima = _layered_input()
        apply_grain_to_density_layers(
            layers,
            maxima,
            pixel_size_um=pitch,
            grain_blur=0.65,
            grain_blur_dye_clouds_um=0.0,
            grain_micro_structure=(0.0, 0.0),
        )
    assert captured[0] == pytest.approx(0.65)
    assert captured[1] == pytest.approx(0.65 * 1.5)


def test_layered_equal_area_moments_are_stable_across_pitch():
    def moments(pixel_size: float, aperture: int):
        layers, maxima = _layered_input()
        out = apply_grain_to_density_layers(
            layers,
            maxima,
            pixel_size_um=pixel_size,
            grain_blur=0.0,
            grain_blur_dye_clouds_um=0.0,
            grain_micro_structure=(0.0, 0.0),
        )
        return metrics.equal_area_moments(out, aperture_px=aperture)

    fine = moments(4.0, 2)  # 8 um aperture
    coarse = moments(8.0, 1)  # 8 um aperture
    np.testing.assert_allclose(fine.variance, coarse.variance, rtol=0.35, atol=0.01)
    np.testing.assert_allclose(fine.mean, coarse.mean, rtol=0.15, atol=0.02)


def test_layered_dye_cloud_sigma_follows_the_density_relationship():
    # The effective dye-cloud sigma is the named blur times sqrt(od_particle),
    # not the named value converted directly through the pitch.
    from spektrafilm.model.grain import layer_particle_model

    density = np.full((32, 32), 1.2, dtype=np.float64)
    np.random.seed(0)
    unblurred = layer_particle_model(density, density_max=2.0, n_particles_per_pixel=4.0)
    np.random.seed(0)
    blurred = layer_particle_model(
        density, density_max=2.0, n_particles_per_pixel=4.0, blur_particle=1.0
    )
    assert blurred.var() < unblurred.var()
