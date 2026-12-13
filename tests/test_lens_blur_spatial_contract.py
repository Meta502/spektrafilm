"""Camera lens-blur physical-sampling contract (ticket #53).

Baseline state recorded by ticket #52: with a *fixed physical* Gaussian sigma,
the current implementation switches from a reflect-mode FIR kernel to a
sample-replication IIR kernel at a pixel sigma of 3. That changes the physical
edge width and MTF by ~5-9% at the boundary even though the physical sigma never
changed.

These contract tests encode the required end state. They are strict xfails at
the ticket-#52 baseline and become plain passing tests once ticket #53 replaces
the pixel-domain dispatch with one continuous physical response.
"""

from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.model.diffusion import apply_gaussian_blur_um
from tests.diagnostics import metrics

pytestmark = pytest.mark.unit

SIGMA_UM = 30.0
# Pitches chosen so sigma_px = SIGMA_UM / pitch crosses 3.0 in both directions.
PITCHES_UM = (8.0, 9.8, 10.0, 10.2, 12.0, 15.0)


def _vertical_edge(size: int = 257) -> np.ndarray:
    edge = np.zeros((size, size, 3), dtype=np.float64)
    edge[:, size // 2 :, :] = 1.0
    return edge


def _impulse(size: int = 257) -> np.ndarray:
    field = np.zeros((size, size, 3), dtype=np.float64)
    field[size // 2, size // 2, :] = 1.0
    return field


def _physical_edge_width_um(pitch_um: float) -> float:
    blurred = apply_gaussian_blur_um(_vertical_edge(), SIGMA_UM, pitch_um)
    profile = blurred.mean(axis=0)[:, 0]
    return metrics.edge_10_90_width(profile) * pitch_um


def _physical_mtf_sigma_um(pitch_um: float) -> float:
    blurred = apply_gaussian_blur_um(_impulse(), SIGMA_UM, pitch_um)
    freqs, mtf = metrics.mtf_from_psf(metrics.as_2d(blurred))
    return metrics.gaussian_sigma_from_mtf(freqs, mtf) * pitch_um


def test_disabled_lens_blur_is_exact_bypass():
    field = _vertical_edge()
    np.testing.assert_array_equal(apply_gaussian_blur_um(field, 0.0, 10.0), field)


def test_lens_blur_preserves_impulse_energy():
    blurred = apply_gaussian_blur_um(_impulse(), SIGMA_UM, 10.0)
    np.testing.assert_allclose(metrics.channel_energy(blurred), [1.0, 1.0, 1.0], rtol=2e-4)


def test_lens_blur_response_is_isotropic():
    blurred = apply_gaussian_blur_um(_impulse(), SIGMA_UM, 10.0)
    fy, y = metrics.mtf_along_axis(blurred, axis=0)
    fx, x = metrics.mtf_along_axis(blurred, axis=1)
    ratio = metrics.isotropy_ratio(fy, y, fx, x, sample_freqs=(0.05, 0.1))
    assert ratio == pytest.approx(1.0, abs=0.05)


@pytest.mark.xfail(
    strict=True,
    reason="#52 baseline: lens blur switches FIR(reflect)/IIR(replicate) at 3 px",
)
def test_lens_blur_physical_edge_width_is_resolution_independent():
    widths = {pitch: _physical_edge_width_um(pitch) for pitch in PITCHES_UM}
    values = np.array(list(widths.values()))
    # The analytic 10-90 width of a Gaussian-blurred step is 2.5631 * sigma.
    analytic = 2.5631 * SIGMA_UM
    assert values.max() / values.min() < 1.02, widths
    np.testing.assert_allclose(values, analytic, rtol=0.03)


@pytest.mark.xfail(
    strict=True,
    reason="#52 baseline: lens blur switches FIR(reflect)/IIR(replicate) at 3 px",
)
def test_lens_blur_physical_mtf_is_resolution_independent():
    sigmas = {pitch: _physical_mtf_sigma_um(pitch) for pitch in PITCHES_UM}
    values = np.array(list(sigmas.values()))
    assert values.max() / values.min() < 1.03, sigmas
    np.testing.assert_allclose(values, SIGMA_UM, rtol=0.03)
