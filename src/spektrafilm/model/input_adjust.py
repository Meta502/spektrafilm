"""Per-pixel grade of the incoming scene image.

The grade is applied after metering and before the negative is exposed. It
works in the input colour space's linear light so that film, halation and
grain respond to the graded scene rather than to a post-development look.
The identity settings are a strict no-op: callers short-circuit them so the
existing pipeline stays bit-exact.
"""

from __future__ import annotations

import colour
import numpy as np

from spektrafilm.runtime.params_schema import InputAdjustParams

# 18% middle grey in linear light, matching the auto-exposure and print
# balance reference used elsewhere in the pipeline.
MIDGREY_LINEAR = 0.184


def is_identity(adjust: InputAdjustParams) -> bool:
    return (
        adjust.brightness_ev == 0.0
        and adjust.contrast == 1.0
        and adjust.saturation == 1.0
    )


def _luminance_weights(color_space: str) -> np.ndarray:
    space = colour.RGB_COLOURSPACES[color_space]
    weights = np.asarray(space.matrix_RGB_to_XYZ, dtype=float)[1]
    total = float(weights.sum())
    if total == 0.0:
        return np.array([0.2126, 0.7152, 0.0722], dtype=float)
    return weights / total


def _decode_to_linear(
    image: np.ndarray, color_space: str, apply_cctf_decoding: bool
) -> np.ndarray:
    rgb = np.array(image, dtype=float)
    if not apply_cctf_decoding:
        return rgb
    decoding = colour.RGB_COLOURSPACES[color_space].cctf_decoding
    if decoding is None:
        return rgb
    return np.asarray(decoding(rgb), dtype=float)


def apply_input_adjust(
    image: np.ndarray,
    adjust: InputAdjustParams,
    *,
    color_space: str,
    apply_cctf_decoding: bool,
) -> np.ndarray:
    """Decode to linear light and apply brightness, contrast and saturation.

    Returns the original array untouched when all controls are at their
    identity values.
    """

    if is_identity(adjust):
        return image

    rgb = _decode_to_linear(image, color_space, apply_cctf_decoding)

    if adjust.saturation != 1.0:
        weights = _luminance_weights(color_space)
        luma = np.sum(rgb * weights, axis=-1, keepdims=True)
        rgb = luma + adjust.saturation * (rgb - luma)
        # Negative light is unphysical and would make the power contrast
        # undefined below.
        rgb = np.maximum(rgb, 0.0)

    if adjust.contrast != 1.0:
        ratio = np.maximum(rgb, 0.0) / MIDGREY_LINEAR
        rgb = MIDGREY_LINEAR * np.power(ratio, adjust.contrast)

    if adjust.brightness_ev != 0.0:
        rgb = rgb * (2.0 ** adjust.brightness_ev)

    return rgb


__all__ = ["MIDGREY_LINEAR", "apply_input_adjust", "is_identity"]
