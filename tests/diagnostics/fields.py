"""Matched-scene fixtures, geometry/aspect matrix, and resampling provenance.

Test-only helpers for spec #51. The point of a "matched scene" is that the
*same physical* scene is sampled at different densities. Higher-resolution
output must then keep the same physical response while carrying more native
detail; it is not expected to recover detail that was absent from the input.

All fixtures are analytic so they have an exact physical definition independent
of the implementation under test.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

FILM_FORMAT_MM = 35.0  # virtual long edge used by the engine


# ---------------------------------------------------------------------------
# Geometry and pitch
# ---------------------------------------------------------------------------


def virtual_pitch_um(
    *,
    height: int,
    width: int,
    film_format_mm: float = FILM_FORMAT_MM,
    upscale_factor: float = 1.0,
) -> float:
    """Engine pitch convention: 35 mm over the original long edge, divided by upscale.

    Mirrors ``ResizingService.crop_and_rescale``: the pitch is computed from the
    pre-crop, pre-upscale input dimensions, so crop does not recalibrate optical
    effects and an explicit upscale reduces the physical pitch.
    """
    if height <= 0 or width <= 0:
        raise ValueError("dimensions must be positive")
    if upscale_factor <= 0:
        raise ValueError("upscale_factor must be positive")
    return (film_format_mm * 1000.0 / max(height, width)) / float(upscale_factor)


def geometry(
    *,
    long_edge: int,
    aspect: float,
    orientation: str = "landscape",
    long_axis: str = "width",
) -> tuple[int, int]:
    """Return ``(height, width)`` for a requested long edge and aspect ratio.

    ``aspect`` is width/height in the *landscape* reading; ``orientation``
    swaps the result. ``long_axis="width"`` puts the long edge on width even in
    portrait framings (a tall, wide-short image is the transposed case).
    """
    if long_edge <= 0 or aspect <= 0:
        raise ValueError("long_edge and aspect must be positive")
    short_edge = max(1, int(round(long_edge / aspect)))
    if long_axis == "width":
        h, w = short_edge, long_edge
    elif long_axis == "height":
        h, w = long_edge, short_edge
    else:
        raise ValueError("long_axis must be 'width' or 'height'")
    if orientation == "portrait":
        h, w = w, h
    elif orientation != "landscape":
        raise ValueError("orientation must be 'landscape' or 'portrait'")
    return h, w


@dataclass(frozen=True)
class GeometryCase:
    name: str
    height: int
    width: int
    long_edge: int
    aspect: float
    orientation: str

    @property
    def pitch_um(self) -> float:
        return virtual_pitch_um(height=self.height, width=self.width)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["pitch_um"] = self.pitch_um
        return d


def geometry_matrix(
    long_edges: Iterable[int] = (128, 256),
    *,
    include_exotic: bool = True,
) -> list[GeometryCase]:
    """Aspect/orientation/odd matrix for exhaustive mathematical coverage.

    Small synthetic long edges keep the whole matrix cheap; the real 2048/3072/
    4096/6144 cases are exercised separately where a plan is admitted.
    """
    cases: list[GeometryCase] = []
    aspects = {
        "square": 1.0,
        "four_three": 4 / 3,
        "three_two": 3 / 2,
        "sixteen_nine": 16 / 9,
        "pano_239": 2.39,
        "ultra_three_one": 3.0,
    }
    for long_edge in long_edges:
        for name, aspect in aspects.items():
            for orientation in ("landscape", "portrait"):
                h, w = geometry(long_edge=long_edge, aspect=aspect, orientation=orientation)
                cases.append(
                    GeometryCase(
                        name=f"{name}_{orientation}_{long_edge}",
                        height=h,
                        width=w,
                        long_edge=long_edge,
                        aspect=aspect,
                        orientation=orientation,
                    )
                )
    if include_exotic:
        # Odd dimensions and a tiny secondary axis: exact geometry/coverage.
        for long_edge in long_edges:
            for aspect, label in ((7 / 5, "odd_seven_five"), (9.0, "tiny_secondary")):
                h, w = geometry(long_edge=long_edge, aspect=aspect)
                cases.append(
                    GeometryCase(
                        name=f"{label}_{long_edge}",
                        height=h,
                        width=w,
                        long_edge=long_edge,
                        aspect=aspect,
                        orientation="landscape",
                    )
                )
            # Transposed: long edge on height, small width.
            h, w = geometry(long_edge=long_edge, aspect=3 / 2, long_axis="height")
            cases.append(
                GeometryCase(
                    name=f"transposed_three_two_{long_edge}",
                    height=h,
                    width=w,
                    long_edge=long_edge,
                    aspect=3 / 2,
                    orientation="landscape",
                )
            )
    return cases


# ---------------------------------------------------------------------------
# Analytic scenes (physical, continuous)
# ---------------------------------------------------------------------------


def _physical_coords(height: int, width: int, pitch_um: float) -> tuple[np.ndarray, np.ndarray]:
    yy = (np.arange(height, dtype=np.float64) - (height - 1) / 2.0) * pitch_um
    xx = (np.arange(width, dtype=np.float64) - (width - 1) / 2.0) * pitch_um
    return yy, xx


def flat(height: int, width: int, value: float = 0.5, channels: int = 3) -> np.ndarray:
    return np.full((height, width, channels), value, dtype=np.float64)


def impulse(
    height: int,
    width: int,
    *,
    value: float = 1.0,
    channels: int = 3,
    position: tuple[int, int] | None = None,
) -> np.ndarray:
    out = np.zeros((height, width, channels), dtype=np.float64)
    y, x = position if position is not None else (height // 2, width // 2)
    out[y, x, :] = value
    return out


def vertical_edge(
    height: int,
    width: int,
    *,
    low: float = 0.0,
    high: float = 1.0,
    channels: int = 3,
) -> np.ndarray:
    out = np.empty((height, width, channels), dtype=np.float64)
    out[:, : width // 2, :] = low
    out[:, width // 2 :, :] = high
    return out


def horizontal_edge(
    height: int,
    width: int,
    *,
    low: float = 0.0,
    high: float = 1.0,
    channels: int = 3,
) -> np.ndarray:
    out = np.empty((height, width, channels), dtype=np.float64)
    out[: height // 2, :, :] = low
    out[height // 2 :, :, :] = high
    return out


def sinusoid(
    height: int,
    width: int,
    *,
    period_um: float,
    pitch_um: float,
    amplitude: float = 0.5,
    offset: float = 0.5,
    channels: int = 3,
) -> np.ndarray:
    if period_um <= 0:
        raise ValueError("period_um must be positive")
    _, xx = _physical_coords(height, width, pitch_um)
    wave = offset + amplitude * np.sin(2.0 * np.pi * xx / period_um)
    return np.repeat(wave[None, :, None], height, axis=0).repeat(channels, axis=2)


def checker(
    height: int,
    width: int,
    *,
    cell_um: float,
    pitch_um: float,
    channels: int = 3,
) -> np.ndarray:
    yy, xx = _physical_coords(height, width, pitch_um)
    parity = (np.floor(yy / cell_um)[:, None] + np.floor(xx / cell_um)[None, :]) % 2.0
    return np.repeat(parity[:, :, None], channels, axis=2)


def step_target(
    height: int,
    width: int,
    *,
    cell_um: float,
    pitch_um: float,
) -> np.ndarray:
    """A 4-patch target: black, mid, white and a fine bar group."""
    yy, xx = _physical_coords(height, width, pitch_um)
    out = np.zeros((height, width, 3), dtype=np.float64)
    out[:] = 0.18
    out[:, : width // 2] = 0.05
    out[:, width // 2 :] = 0.75
    bars = (np.floor(xx / cell_um).astype(int) % 2) == 0
    out[height * 3 // 4 :, :, :] = np.where(bars[None, :, None], 0.9, 0.05)
    out[: height // 4, :, :] = 0.02
    del yy
    return out


def pink_noise(
    height: int,
    width: int,
    *,
    pitch_um: float,
    slope: float = 1.0,
    seed: int = 0,
    channels: int = 3,
) -> np.ndarray:
    """Smooth 1/f^slope stochastic field defined in absolute physical coordinates.

    The power spectrum is defined on physical frequencies (cycles/µm) so the
    same field sampled at a different density is statistically nested. Device
    and runtime noise fields should reproduce these equal-area moments (not the
    same random stream).
    """
    if height <= 0 or width <= 0:
        raise ValueError("dimensions must be positive")
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(height, d=pitch_um)
    fx = np.fft.fftfreq(width, d=pitch_um)
    fr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    fr[0, 0] = 1.0
    amplitude = fr ** (-slope / 2.0)
    amplitude[0, 0] = 0.0
    planes = []
    for _ in range(channels):
        phase = rng.normal(size=(height, width))
        spectrum = amplitude * np.exp(2j * np.pi * phase)
        plane = np.fft.ifft2(spectrum).real
        plane = (plane - plane.mean()) / max(plane.std(), 1e-12)
        planes.append(plane)
    return np.stack(planes, axis=-1)


# ---------------------------------------------------------------------------
# Cross-resolution comparison
# ---------------------------------------------------------------------------


def area_resample_to_pitch(
    field: np.ndarray,
    *,
    source_pitch_um: float,
    target_pitch_um: float,
) -> np.ndarray:
    """Area-average a field onto a coarser common physical grid.

    Only downsampling is supported (the matched-scene comparison reduces both
    results to the coarser pitch). Uses the coverage-correct ``block_reduce``
    for integer ratios and an area-weighted ``skimage`` resize otherwise.
    """
    if source_pitch_um <= 0 or target_pitch_um <= 0:
        raise ValueError("pitches must be positive")
    ratio = target_pitch_um / source_pitch_um
    if ratio < 0.999:
        raise ValueError("target pitch must be >= source pitch (downsample only)")
    if abs(ratio - 1.0) < 1e-9:
        return np.asarray(field, dtype=np.float64)
    integer = int(round(ratio))
    if abs(ratio - integer) < 1e-6:
        from tests.diagnostics.metrics import block_reduce

        return block_reduce(np.asarray(field, dtype=np.float64), integer)
    from skimage.transform import resize

    a = np.asarray(field, dtype=np.float64)
    out_shape = (
        max(1, int(round(a.shape[0] / ratio))),
        max(1, int(round(a.shape[1] / ratio))),
    )

    def _resize_plane(plane: np.ndarray) -> np.ndarray:
        return resize(
            plane,
            out_shape,
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        )

    if a.ndim == 2:
        return _resize_plane(a)
    return np.stack([_resize_plane(a[..., c]) for c in range(a.shape[2])], axis=-1)


@dataclass(frozen=True)
class Provenance:
    scene: str
    height: int
    width: int
    pitch_um: float
    upscale_factor: float
    crop: dict | None
    resampling: str
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def provenance(
    *,
    scene: str,
    height: int,
    width: int,
    pitch_um: float,
    upscale_factor: float = 1.0,
    crop: dict | None = None,
    resampling: str = "analytic sample at pixel centres",
    notes: str = "",
) -> Provenance:
    return Provenance(
        scene=scene,
        height=height,
        width=width,
        pitch_um=pitch_um,
        upscale_factor=upscale_factor,
        crop=crop,
        resampling=resampling,
        notes=notes,
    )


def write_provenance(path: Path, records: Iterable[Provenance]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.as_dict() for r in records], indent=2), encoding="utf-8")
