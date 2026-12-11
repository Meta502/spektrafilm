from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.model.input_adjust import (
    MIDGREY_LINEAR,
    _luminance_weights,
    apply_input_adjust,
    is_identity,
)
from spektrafilm.runtime.params_schema import InputAdjustParams

from .conftest import make_fast_test_params

pytestmark = pytest.mark.unit


def _apply(adjust: InputAdjustParams, rgb, *, color_space="sRGB", decode=False):
    image = np.asarray(rgb, dtype=float)
    return apply_input_adjust(
        image,
        adjust,
        color_space=color_space,
        apply_cctf_decoding=decode,
    )


def test_identity_returns_the_original_array() -> None:
    image = np.full((2, 2, 3), 0.25)
    result = apply_input_adjust(
        image,
        InputAdjustParams(),
        color_space="sRGB",
        apply_cctf_decoding=True,
    )
    assert result is image
    assert is_identity(InputAdjustParams()) is True


def test_brightness_is_an_exposure_multiplier() -> None:
    adjust = InputAdjustParams(brightness_ev=1.0)
    result = _apply(adjust, [[[0.1, 0.2, 0.3]]])
    np.testing.assert_allclose(result, [[[0.2, 0.4, 0.6]]], rtol=0, atol=1e-12)


def test_contrast_leaves_midgrey_untouched() -> None:
    adjust = InputAdjustParams(contrast=1.7)
    result = _apply(adjust, [[[MIDGREY_LINEAR] * 3]])
    np.testing.assert_allclose(result, [[[MIDGREY_LINEAR] * 3]], rtol=0, atol=1e-12)


def test_contrast_expands_shadows_and_highlights() -> None:
    adjust = InputAdjustParams(contrast=1.5)
    result = _apply(adjust, [[[0.1, 0.184, 0.3]]])
    assert result[0, 0, 0] < 0.1
    assert abs(result[0, 0, 1] - 0.184) < 1e-12
    assert result[0, 0, 2] > 0.3


def test_saturation_preserves_neutral_grey() -> None:
    adjust = InputAdjustParams(saturation=0.3)
    result = _apply(adjust, [[[0.25, 0.25, 0.25]]])
    np.testing.assert_allclose(result, [[[0.25, 0.25, 0.25]]], rtol=0, atol=1e-12)


def test_zero_saturation_uses_input_space_luminance() -> None:
    adjust = InputAdjustParams(saturation=0.0)
    result = _apply(adjust, [[[1.0, 0.0, 0.0]]])
    weights = _luminance_weights("sRGB")
    np.testing.assert_allclose(result[0, 0], np.full(3, weights[0]), rtol=0, atol=1e-12)


def test_prophoto_luminance_differs_from_rec709() -> None:
    rec709 = _luminance_weights("sRGB")
    prophoto = _luminance_weights("ProPhoto RGB")
    assert abs(float(prophoto.sum()) - 1.0) < 1e-12
    assert prophoto[2] < rec709[2]


def test_encoded_input_is_decoded_before_grading() -> None:
    # sRGB code 0.5 is ~0.2140 in linear light; one stop doubles it.
    adjust = InputAdjustParams(brightness_ev=1.0)
    encoded = _apply(adjust, [[[0.5, 0.5, 0.5]]], decode=True)
    linear = _apply(adjust, [[[0.21404114] * 3]])
    np.testing.assert_allclose(encoded, linear, rtol=0, atol=1e-6)


def test_negative_values_are_clamped_when_grading() -> None:
    adjust = InputAdjustParams(saturation=2.0)
    result = _apply(adjust, [[[-0.2, 0.1, 0.1]]])
    assert np.all(result >= 0.0)


def test_pipeline_applies_the_grade_before_exposure() -> None:
    from spektrafilm.runtime.process import simulate

    image = np.full((4, 4, 3), 0.12, dtype=float)
    baseline = simulate(image, make_fast_test_params())

    params = make_fast_test_params()
    params.input_adjust.brightness_ev = 1.0
    graded = simulate(image, params)

    assert graded.mean() > baseline.mean()
