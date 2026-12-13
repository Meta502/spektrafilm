"""Channel-independent Microstructure field (#61)."""

from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.model.grain import _shared_microstructure_field, add_micro_structure
from tests.diagnostics import metrics

pytestmark = pytest.mark.unit


def _flat(size: int = 128, value: float = 0.6) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.float64)


def test_field_is_one_shared_scalar_with_unity_cross_channel_correlation():
    out = add_micro_structure(_flat(), (0.2, 2000.0), 4.0, seed=5)
    moments = metrics.equal_area_moments(out, aperture_px=2)
    variance = float(moments.variance.mean())
    off_diagonal = float(moments.cross_covariance[0, 1])
    assert variance > 0.0
    # One scalar field applied to every channel: the off-diagonal covariance
    # equals the shared variance.
    assert off_diagonal == pytest.approx(variance, rel=0.03)


def test_seed_identities_repeat_and_differ():
    a = add_micro_structure(_flat(), (0.2, 2000.0), 4.0, seed=1)
    b = add_micro_structure(_flat(), (0.2, 2000.0), 4.0, seed=1)
    c = add_micro_structure(_flat(), (0.2, 2000.0), 4.0, seed=2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_no_subpixel_activation_jump_at_the_shipped_default():
    # 30 nm at a realistic pitch was previously below the 0.05 px gate and
    # silently disabled. It must now be applied (very weakly) continuously.
    density = _flat()
    out = add_micro_structure(density.copy(), (0.2, 30.0), 17.0, seed=0)
    assert not np.array_equal(out, density)
    assert out.std() / out.mean() < 0.01


def test_zero_amplitude_is_an_exact_bypass():
    density = _flat()
    out = add_micro_structure(density.copy(), (0.2, 0.0), 4.0, seed=0)
    np.testing.assert_array_equal(out, density)


def test_lognormal_amplitude_has_mean_one_and_requested_sigma():
    field = _shared_microstructure_field((256, 256), 0.5, seed=3)
    assert field.mean() == pytest.approx(1.0, rel=0.05)
    assert field.std() == pytest.approx(0.5, rel=0.10)


def test_clumping_blur_reduces_high_frequency_energy():
    sharp = _shared_microstructure_field((256, 256), 0.3, seed=7)
    blurred = add_micro_structure(_flat(256), (16.0, 3000.0), 16.0, seed=7)
    assert metrics.high_pass_energy(blurred) < metrics.high_pass_energy(sharp)
