"""Scanner lens blur / unsharp canonical-2048 physical scaling (#58)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import spektrafilm.runtime.stages.scanning as scanning_module
from spektrafilm.runtime.params_schema import ScannerParams
from spektrafilm.runtime.stages.scanning import ScanningStage
from spektrafilm.utils.optical_scale import canonical_reference_pitch_um
from tests.diagnostics import metrics

pytestmark = pytest.mark.unit

PITCH_2048 = canonical_reference_pitch_um(35.0)
PITCH_3072 = 35_000 / 3072


def _stage(pitch: float, *, lens_blur: float = 0.0, unsharp=(0.0, 0.0)) -> ScanningStage:
    stage = object.__new__(ScanningStage)
    stage._scanner = ScannerParams(lens_blur=lens_blur, unsharp_mask=tuple(unsharp))
    stage._resize_service = SimpleNamespace(pixel_size_um=pitch, film_format_mm=35.0)
    return stage


def _impulse(size: int = 257) -> np.ndarray:
    field = np.zeros((size, size, 3), dtype=np.float64)
    field[size // 2, size // 2, :] = 1.0
    return field


def _edge(size: int = 257) -> np.ndarray:
    field = np.zeros((size, size, 3), dtype=np.float64)
    field[:, size // 2 :, :] = 1.0
    return field


def _physical_mtf_sigma_um(stage: ScanningStage) -> float:
    out = stage._apply_blur_and_unsharp(_impulse())
    freqs, mtf = metrics.mtf_from_psf(metrics.as_2d(out))
    return metrics.gaussian_sigma_from_mtf(freqs, mtf) * stage._resize_service.pixel_size_um


def test_stored_pixel_value_is_anchored_at_2048(monkeypatch):
    captured: list[tuple[float, float, float]] = []

    def spy_blur(image, sigma):
        captured.append(("blur", float(sigma), 0.0))
        return image

    def spy_unsharp(image, sigma=0.0, amount=0.0):
        captured.append(("unsharp", float(sigma), float(amount)))
        return image

    monkeypatch.setattr(scanning_module, "apply_gaussian_blur", spy_blur)
    monkeypatch.setattr(scanning_module, "apply_unsharp_mask", spy_unsharp)

    stage = _stage(PITCH_2048, lens_blur=0.65, unsharp=(0.7, 0.4))
    stage._apply_blur_and_unsharp(_edge())
    assert captured[0][1] == pytest.approx(0.65)
    assert captured[1][1] == pytest.approx(0.7)
    assert captured[1][2] == pytest.approx(0.4)  # gain is dimensionless

    captured.clear()
    stage3072 = _stage(PITCH_3072, lens_blur=0.65, unsharp=(0.7, 0.4))
    stage3072._apply_blur_and_unsharp(_edge())
    assert captured[0][1] == pytest.approx(0.65 * 1.5)
    assert captured[1][1] == pytest.approx(0.7 * 1.5)
    assert captured[1][2] == pytest.approx(0.4)


def test_scanner_lens_blur_keeps_the_same_physical_response():
    stored = 2.0
    sigma_2048 = _physical_mtf_sigma_um(_stage(PITCH_2048, lens_blur=stored))
    sigma_3072 = _physical_mtf_sigma_um(_stage(PITCH_3072, lens_blur=stored))
    expected_um = stored * PITCH_2048
    assert sigma_2048 == pytest.approx(expected_um, rel=0.03)
    assert sigma_3072 == pytest.approx(expected_um, rel=0.03)
    assert sigma_3072 / sigma_2048 == pytest.approx(1.0, abs=0.03)


def test_scanner_unsharp_overshoot_is_physically_stable():
    stored_sigma, amount = 2.0, 0.7

    def overshoot(pitch: float) -> float:
        out = _stage(pitch, lens_blur=0.0, unsharp=(stored_sigma, amount))._apply_blur_and_unsharp(
            _edge()
        )
        return float(out.max() - 1.0)

    a = overshoot(PITCH_2048)
    b = overshoot(PITCH_3072)
    assert a > 0.01 and b > 0.01
    # Sampling phase of the discrete step adds a few percent of discretisation
    # noise; the physical overshoot must stay in the same regime.
    assert b / a == pytest.approx(1.0, rel=0.12)


def test_disabled_scanner_controls_are_identity():
    field = _edge()
    out = _stage(PITCH_2048, lens_blur=0.0, unsharp=(0.0, 0.0))._apply_blur_and_unsharp(field)
    np.testing.assert_array_equal(out, field)
