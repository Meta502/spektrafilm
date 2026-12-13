"""Channel-independent Microstructure synthesized by physical bands (spec #51).

The scientific contract is one scalar lognormal clumping field shared by every
film density channel. Its spatial part is a stationary Gaussian field defined in
absolute virtual-film coordinates, so a crop, tile, or changed row width is the
corresponding region of the same physical field.

The response is represented by two phase-continuous value-noise bands at
physical cell sizes ``2 * s_band`` and ``4 * s_band``. For a resolved clumping
blur (``s >= pixel pitch``) ``s_band`` is the stored physical blur, so the bands
are identical at every sampling density and low frequencies nest exactly. For a
sub-pixel blur the pixel aperture dominates and ``s_band`` includes the
area-integrated aperture variance; the field approaches independent native
detail continuously instead of switching at a pixel threshold.

Band weights were fitted once against the Gaussian covariance of the
area-integrated scientific model with linear value-noise interpolation
(``exp(-r^2 / (4 s^2))``); see ``docs/spatial-resolution-baseline.md``. The
total point variance is the area-integrated variance, so equal physical areas
keep stable moments while finer sampling still gets genuine native detail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MICROSTRUCTURE_EFFECT = 0x4D494352  # "MICR"
_BAND_CONST = np.uint64(0x9E3779B97F4A7C15)
_MIX_A = np.uint64(0xBF58476D1CE4E5B9)
_MIX_B = np.uint64(0x94D049BB133111EB)
_CELL_X = np.uint64(0xD1B54A32D192ED03)
_CELL_Y = np.uint64(0x8CB92BA72F3D8DD7)
# Point-variance fractions for the two bands. Fitted against the Gaussian
# covariance with linear value-noise interpolation and normalized so that
# ``sum(weights) * (2 / 3) ** 2 == 1``.
_BAND_RATIOS = (2.0, 4.0)
_BAND_VARIANCE_WEIGHTS = (1.76764, 0.48236)
_INTERPOLATION_VARIANCE_2D = (2.0 / 3.0) ** 2
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class MicrostructureBands:
    """Host-side description of the physical stochastic field."""

    pixel_size_um: float
    sigma_um: float
    amplitude_um: float
    band_scale_um: float
    band_cell_um: tuple[float, float]
    band_amplitude: tuple[float, float]
    variance: float
    log_variance: float

    @property
    def active(self) -> bool:
        return self.variance > 0.0 and self.amplitude_um > 0.0


def _mix64(value: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer, used as a stateless absolute-coordinate key."""
    value = np.asarray(value, dtype=np.uint64)
    value = (value ^ (value >> np.uint64(30))) * _MIX_A
    value = (value ^ (value >> np.uint64(27))) * _MIX_B
    return value ^ (value >> np.uint64(31))


def _cell_normals(ix: np.ndarray, iy: np.ndarray, seed: int, band: int) -> np.ndarray:
    """One normal draw for each absolute lattice cell.

    The cell coordinate, not a flattened pixel index, is the identity, so row
    width, tile origin, traversal order, and crop offsets cannot shift it.
    """
    ix = np.asarray(ix, dtype=np.int64)
    iy = np.asarray(iy, dtype=np.int64)
    ux = ix.view(np.uint64)
    uy = iy.view(np.uint64)
    key = (
        np.uint64(seed)
        ^ np.uint64(MICROSTRUCTURE_EFFECT)
        ^ _mix64(ux + _CELL_X)
        ^ _mix64(uy + _CELL_Y)
        ^ np.uint64((band + 1) * 0x9E3779B1)
    )
    first = _mix64(key ^ _BAND_CONST)
    second = _mix64(first ^ _MIX_B)
    # Box-Muller from two open uniforms. Keeping 53 bits in the mantissa makes
    # the normal repeat exactly for identical absolute requests.
    u1 = (first >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    u2 = (second >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    u1 = np.maximum(u1, 1.0 / 9007199254740992.0)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(_TWO_PI * u2)


def _exit_variance(pitch_um: float, sigma_um: float, amplitude_um: float) -> float:
    """Area-integrated variance of the filtered continuous clumping field.

    A pixel integrates the physical field over its footprint before the
    canonical Gaussian clumping response is sampled. The closed form is the
    square of the box-averaged Gaussian:

    ``V_c = A^2 / (4 pi s^2)`` and ``V = V_c * K(p)^2`` with
    ``K = (1/p^2) * integral_{-p..p} (p - |r|) exp(-r^2 / (4 s^2)) dr``.

    A series keeps the small-``p/s`` branch free of cancellation.
    """
    if amplitude_um <= 0.0 or pitch_um <= 0.0:
        return 0.0
    white = amplitude_um * amplitude_um / (pitch_um * pitch_um)
    if sigma_um <= 0.0:
        return white
    ratio = pitch_um / (2.0 * sigma_um)
    if ratio < 0.1:
        t2 = ratio * ratio
        kernel = 1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 180.0
    else:
        area = 2.0 * (
            pitch_um * math.sqrt(math.pi) * sigma_um * math.erf(ratio)
            - 2.0 * sigma_um * sigma_um * (-math.expm1(-ratio * ratio))
        )
        kernel = area / (pitch_um * pitch_um)
    return white * kernel * kernel * ratio * ratio / math.pi


def microstructure_bands(
    micro_structure: tuple[float, float] | list[float],
    pixel_size_um: float,
) -> MicrostructureBands:
    """Describe the physical-band field for one pitch and stored control.

    ``micro_structure[0]`` is the clumping blur in micrometres and
    ``micro_structure[1]`` is the linear amplitude in nanometres, matching the
    stored schema and the prior scientific model.
    """
    if pixel_size_um is None or pixel_size_um <= 0.0:
        raise ValueError("pixel_size_um must be positive")
    sigma = float(micro_structure[0])
    sigma = max(sigma, 0.0) if math.isfinite(sigma) else 0.0
    amplitude = float(micro_structure[1])
    amplitude = max(amplitude, 0.0) * 0.001 if math.isfinite(amplitude) else 0.0
    variance = _exit_variance(pixel_size_um, sigma, amplitude)
    # Resolved clumping uses the stored physical blur directly, so the band
    # lattice is independent of sampling density. Sub-pixel clumping adds the
    # uniform pixel-footprint variance (1/12). A smoothstep blend removes the
    # former 4% jump at sigma == pitch without reintroducing a hard threshold.
    aperture_scale = math.sqrt(
        sigma * sigma + pixel_size_um * pixel_size_um / 12.0
    )
    t = min(sigma / pixel_size_um, 1.0) if pixel_size_um > 0.0 else 1.0
    blend = 3.0 * t * t - 2.0 * t * t * t
    band_scale = aperture_scale + (sigma - aperture_scale) * blend
    cells = tuple(band_scale * ratio for ratio in _BAND_RATIOS)
    # The weights already satisfy ``sum(weight) * interpolation_variance == 1``,
    # so this scale makes the summed point variance exactly ``variance``.
    scale = math.sqrt(variance) if variance > 0.0 else 0.0
    amplitudes = tuple(scale * math.sqrt(weight) for weight in _BAND_VARIANCE_WEIGHTS)
    return MicrostructureBands(
        pixel_size_um=float(pixel_size_um),
        sigma_um=sigma,
        amplitude_um=amplitude,
        band_scale_um=band_scale,
        band_cell_um=cells,
        band_amplitude=amplitudes,
        variance=variance,
        log_variance=math.log1p(variance),
    )


def _value_noise_band(
    x_um: np.ndarray,
    y_um: np.ndarray,
    cell_um: float,
    seed: int,
    band: int,
) -> np.ndarray:
    """Bilinear value noise on an absolute physical lattice."""
    cx = x_um / cell_um
    cy = y_um / cell_um
    ix = np.floor(cx).astype(np.int64)
    iy = np.floor(cy).astype(np.int64)
    fx = cx - ix
    fy = cy - iy
    n00 = _cell_normals(ix, iy, seed, band)
    n10 = _cell_normals(ix + 1, iy, seed, band)
    n01 = _cell_normals(ix, iy + 1, seed, band)
    n11 = _cell_normals(ix + 1, iy + 1, seed, band)
    top = n00 + fx * (n10 - n00)
    bottom = n01 + fx * (n11 - n01)
    return top + fy * (bottom - top)


def standardized_microstructure(
    shape: tuple[int, int],
    bands: MicrostructureBands,
    *,
    seed: int = 0,
    origin_px: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Zero-mean physical-band field with point variance ``bands.variance``.

    ``origin_px`` is the position of this frame's first pixel centre in the
    output pixel grid of the reference frame. Tiled execution passes the tile
    offset; a crop passes the crop offset. The returned field therefore agrees
    exactly with the corresponding region of a larger request.
    """
    height, width = shape
    if height <= 0 or width <= 0 or not bands.active:
        return np.zeros(shape, dtype=np.float64)
    pitch = bands.pixel_size_um
    y_um = (np.arange(height, dtype=np.float64)[:, None] + 0.5 + origin_px[0]) * pitch
    x_um = (np.arange(width, dtype=np.float64)[None, :] + 0.5 + origin_px[1]) * pitch
    x_um = np.broadcast_to(x_um, shape)
    y_um = np.broadcast_to(y_um, shape)
    field = np.zeros(shape, dtype=np.float64)
    for band, (cell, amplitude) in enumerate(
        zip(bands.band_cell_um, bands.band_amplitude)
    ):
        field += amplitude * _value_noise_band(x_um, y_um, cell, seed, band)
    return field


def synthesize_microstructure(
    shape: tuple[int, int],
    micro_structure: tuple[float, float] | list[float],
    pixel_size_um: float,
    *,
    seed: int = 0,
    origin_px: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Mean-one lognormal clumping factor for one shared scalar field."""
    bands = microstructure_bands(micro_structure, pixel_size_um)
    if not bands.active:
        return np.ones(shape, dtype=np.float64)
    field = standardized_microstructure(shape, bands, seed=seed, origin_px=origin_px)
    log_sigma = math.sqrt(bands.log_variance)
    return np.exp(-0.5 * bands.log_variance + (log_sigma / math.sqrt(bands.variance)) * field)

