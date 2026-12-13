"""Canonical-2048 pixel semantics for formerly pixel-valued controls (#58/#59)."""

from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.utils.optical_scale import (
    CANONICAL_LONG_EDGE,
    canonical_pixel_scale,
    canonical_pixels_to_current,
    canonical_reference_pitch_um,
)

pytestmark = pytest.mark.unit


def test_reference_pitch_is_35mm_over_2048():
    assert CANONICAL_LONG_EDGE == 2048
    assert canonical_reference_pitch_um(35.0) == pytest.approx(35_000 / 2048)


def test_scale_is_one_at_the_2048_anchor():
    pitch = 35_000 / 2048
    assert canonical_pixel_scale(pitch, 35.0) == pytest.approx(1.0)
    assert canonical_pixels_to_current(0.65, pitch, 35.0) == pytest.approx(0.65)


def test_scale_grows_with_sampling_density():
    assert canonical_pixel_scale(35_000 / 3072, 35.0) == pytest.approx(1.5)
    assert canonical_pixel_scale(35_000 / 1024, 35.0) == pytest.approx(0.5)


def test_unknown_pitch_preserves_the_stored_value():
    assert canonical_pixel_scale(None, 35.0) == 1.0
    assert canonical_pixel_scale(0.0, 35.0) == 1.0
    assert canonical_pixels_to_current(0.8, None, 35.0) == pytest.approx(0.8)


def test_film_format_is_respected():
    # The canonical reference uses the same film-format convention as the
    # runtime pitch, so a 3.5 mm virtual format anchors at its own 2048 pitch.
    pitch = 3_500 / 2048
    assert canonical_pixel_scale(pitch, 3.5) == pytest.approx(1.0)
    assert canonical_reference_pitch_um(3.5) == pytest.approx(3_500 / 2048)
