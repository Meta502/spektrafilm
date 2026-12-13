"""Canonical-2048 pixel semantics for formerly pixel-valued optical controls.

Spec #51 keeps the established 35 mm virtual-long-edge convention and treats
legacy pixel-valued scanner/Grain controls as *canonical 2048-reference*
pixels. That anchors their calibrated 2048 response without rewriting stored
Recipes: at a 2048 long edge the scale is exactly 1, and at other admitted
geometries the control is converted through the effective physical pitch.

This helper is test-visible but production-safe; it does not change any stored
Recipe value.
"""

from __future__ import annotations

CANONICAL_LONG_EDGE = 2048


def canonical_reference_pitch_um(film_format_mm: float = 35.0) -> float:
    """Physical pitch of a canonical 2048-long-edge frame in micrometres."""
    if film_format_mm <= 0:
        raise ValueError("film_format_mm must be positive")
    return film_format_mm * 1000.0 / CANONICAL_LONG_EDGE


def canonical_pixel_scale(pixel_size_um: float | None, film_format_mm: float = 35.0) -> float:
    """Multiplier converting a canonical-2048 pixel value to the current pitch.

    Returns 1.0 when the pitch is unknown (e.g. an injected LUT bake that has
    not run ``preprocess``), preserving the historical pixel value.
    """
    if pixel_size_um is None or pixel_size_um <= 0:
        return 1.0
    return canonical_reference_pitch_um(film_format_mm) / float(pixel_size_um)


def canonical_pixels_to_current(
    value: float, pixel_size_um: float | None, film_format_mm: float = 35.0
) -> float:
    """Convert one stored canonical-2048 pixel value to current pixel units."""
    return float(value) * canonical_pixel_scale(pixel_size_um, film_format_mm)
