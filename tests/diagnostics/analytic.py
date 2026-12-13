"""Analytic reference responses and deliberate corruptions.

The corruption helpers are the *negative* oracle for ticket #52: each one must
be caught by the matching metric, proving the diagnostics can reject a bad
implementation rather than rubber-stamping any smooth image.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def to_channels(field: np.ndarray) -> np.ndarray:
    a = np.asarray(field, dtype=np.float64)
    return a[..., None] if a.ndim == 2 else a


def from_channels(field: np.ndarray) -> np.ndarray:
    a = np.asarray(field, dtype=np.float64)
    return a[..., 0] if a.ndim == 3 and a.shape[2] == 1 else a


def gaussian_blur(field: np.ndarray, sigma: float | Iterable[float]) -> np.ndarray:
    """Reflect-mode Gaussian blur used as the analytic physical reference."""
    a = to_channels(field)
    if np.ndim(sigma) == 0:
        sig = [float(sigma)] * a.shape[2]
    else:
        sig = list(sigma)
    out = np.stack(
        [gaussian_filter(a[..., c], sig[c], mode="reflect", truncate=6.0) for c in range(a.shape[2])],
        axis=-1,
    )
    return from_channels(out)


def impulse_response(size: int = 257, sigma: float = 2.0, *, center: int | None = None) -> np.ndarray:
    out = np.zeros((size, size, 3), dtype=np.float64)
    c = size // 2 if center is None else center
    out[c, c, :] = 1.0
    return gaussian_blur(out, sigma)


def edge_response(size: int = 257, sigma: float = 2.0) -> np.ndarray:
    edge = np.zeros((size, size, 3), dtype=np.float64)
    edge[:, size // 2 :, :] = 1.0
    return gaussian_blur(edge, sigma)


def sinusoid_response(
    size: int = 256,
    *,
    period_px: float,
    sigma: float,
) -> tuple[np.ndarray, float]:
    x = np.arange(size, dtype=np.float64)
    wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * x / period_px)
    field = np.repeat(wave[None, :, None], size, axis=0).repeat(3, axis=2)
    return gaussian_blur(field, sigma), math.exp(-2.0 * math.pi**2 * sigma**2 / period_px**2)


# ---------------------------------------------------------------------------
# Deliberate corruptions (must be rejected)
# ---------------------------------------------------------------------------


def shift(field: np.ndarray, dy: int, dx: int) -> np.ndarray:
    a = np.asarray(field, dtype=np.float64)
    out = np.zeros_like(a)
    ys = slice(max(0, dy), a.shape[0] + min(0, dy))
    xs = slice(max(0, dx), a.shape[1] + min(0, dx))
    yd = slice(max(0, -dy), a.shape[0] - max(0, dy))
    xd = slice(max(0, -dx), a.shape[1] - max(0, dx))
    out[ys, xs] = a[yd, xd]
    return out


def extra_blur(field: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_blur(field, sigma)


def lose_energy(field: np.ndarray, factor: float) -> np.ndarray:
    return np.asarray(field, dtype=np.float64) * factor


def add_seam(field: np.ndarray, column: int, amplitude: float = 0.25) -> np.ndarray:
    a = np.asarray(field, dtype=np.float64).copy()
    a[:, column] += amplitude
    return a


def anisotropic_blur(field: np.ndarray, *, sigma_y: float, sigma_x: float) -> np.ndarray:
    a = to_channels(field)
    out = np.stack(
        [
            gaussian_filter(a[..., c], (sigma_y, sigma_x), mode="reflect", truncate=6.0)
            for c in range(a.shape[2])
        ],
        axis=-1,
    )
    return from_channels(out)


def covariance_mismatch(field: np.ndarray, *, flip_channel: int = 1) -> np.ndarray:
    """Break cross-channel correlation while preserving each channel's moments."""
    a = np.asarray(field, dtype=np.float64).copy()
    if a.ndim != 3:
        raise ValueError("covariance mismatch needs an RGB field")
    a[..., flip_channel] = a[..., flip_channel][::-1, ::-1]
    return a


def correlated_field(
    height: int,
    width: int,
    *,
    pitch_um: float,
    seed: int = 0,
    correlation: float = 0.8,
) -> np.ndarray:
    """Three channels sharing a common smooth component.

    Cross-channel covariance is a physical Microstructure property; this helper
    gives the diagnostics a known positive correlation to compare against.
    """
    from tests.diagnostics.fields import pink_noise

    base = pink_noise(height, width, pitch_um=pitch_um, seed=seed, channels=1)[..., 0]
    rng = np.random.default_rng(seed + 1)
    out = []
    for _ in range(3):
        noise = rng.normal(scale=math.sqrt(max(1.0 - correlation**2, 1e-6)), size=base.shape)
        out.append(correlation * base + noise)
    return np.stack(out, axis=-1)


def duplicate_border(field: np.ndarray, width: int = 4) -> np.ndarray:
    """Replicate edge rows inward, the classic reflect/replicate boundary bug."""
    a = np.asarray(field, dtype=np.float64).copy()
    a[:width] = a[width]
    a[-width:] = a[-width - 1]
    a[:, :width] = a[:, width][:, None]
    a[:, -width:] = a[:, -width - 1][:, None]
    return a
