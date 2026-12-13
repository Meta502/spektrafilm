"""Scientific spatial/stochastic diagnostics for resolution-independence work.

These helpers are test-only. They deliberately live under ``tests/`` (not the
shipped ``spektrafilm`` package) so no production testing tap or readback is
introduced. They operate on linear, unclipped fields unless a helper explicitly
says otherwise.

The contract they serve (spec #51): the same physical scene, developed with the
same Recipe at different sampling densities, must keep the same physical
optical response (PSF energy, MTF, edge/impulse/sinusoidal response, equal-area
stochastic moments, covariance, border behaviour) while gaining real native
detail.

Conventions
-----------
* ``pitch_um`` is the film-plane pitch in micrometres per output pixel.
  The engine derives it as ``film_format_mm * 1000 / max(height, width)``
  (35 mm virtual long edge) before crop/upscale.
* Frequencies are in cycles per pixel (c/p) for pixel-grid metrics, or cycles
  per micrometre (c/µm) once converted through the pitch.
* Images are ``(h, w)`` or ``(h, w, 3)`` float arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Basic field helpers
# ---------------------------------------------------------------------------


def as_2d(field: np.ndarray) -> np.ndarray:
    """Collapse a single-channel or RGB field to a 2D luminance-like plane.

    Diagnostics that are described for a scalar field use the channel mean;
    per-channel checks should call the metric separately on each channel.
    """
    a = np.asarray(field, dtype=np.float64)
    if a.ndim == 3:
        return a.mean(axis=2)
    if a.ndim == 2:
        return a
    raise ValueError(f"expected a 2D or 3D field, got shape {a.shape}")


def channels(field: np.ndarray) -> list[np.ndarray]:
    a = np.asarray(field, dtype=np.float64)
    if a.ndim == 2:
        return [a]
    return [np.ascontiguousarray(a[..., c]) for c in range(a.shape[2])]


def channel_energy(field: np.ndarray) -> np.ndarray:
    """Sum of each channel over the field (linear light; no normalisation)."""
    a = np.asarray(field, dtype=np.float64)
    if a.ndim == 2:
        return np.array([a.sum()])
    return np.array([a[..., c].sum() for c in range(a.shape[2])])


def normalized_energy(field: np.ndarray) -> np.ndarray:
    """Channel energies divided by the input's channel energies (ratio = 1)."""
    return channel_energy(field)


def centroid(field: np.ndarray) -> tuple[float, float]:
    """Energy centroid (y, x) in pixel coordinates of the 2D projection."""
    a = as_2d(field)
    total = a.sum()
    if total <= 0:
        raise ValueError("cannot take the centroid of a non-positive field")
    yy, xx = np.indices(a.shape, dtype=np.float64)
    return float((a * yy).sum() / total), float((a * xx).sum() / total)


def total_mass(field: np.ndarray) -> float:
    return float(as_2d(field).sum())


# ---------------------------------------------------------------------------
# PSF / impulse response
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadialProfile:
    radius_px: np.ndarray
    mean: np.ndarray
    count: np.ndarray

    def half_max_radius(self) -> float:
        """Radius where the radial profile first falls below half its peak."""
        peak = float(self.mean.max())
        if peak <= 0:
            return 0.0
        below = np.nonzero(self.mean < 0.5 * peak)[0]
        if below.size == 0:
            return float(self.radius_px[-1])
        return float(self.radius_px[below[0]])


def radial_profile(field: np.ndarray, center: tuple[float, float] | None = None) -> RadialProfile:
    """Radially average a (usually impulse-response) field around its centroid.

    Returns the mean value per integer radius bin. For a unit-energy PSF this
    is proportional to the 2D radial PSF; compare with ``psf_energy`` and the
    analytic profile rather than assuming a normalisation.
    """
    a = as_2d(field)
    cy, cx = center if center is not None else centroid(a)
    yy, xx = np.indices(a.shape, dtype=np.float64)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    bins = np.floor(r + 0.5).astype(np.int64)
    n_bins = int(bins.max()) + 1
    sums = np.bincount(bins.ravel(), weights=a.ravel(), minlength=n_bins)
    counts = np.bincount(bins.ravel(), minlength=n_bins)
    mask = counts > 0
    return RadialProfile(
        radius_px=np.arange(n_bins, dtype=np.float64)[mask],
        mean=sums[mask] / counts[mask],
        count=counts[mask],
    )


def radial_energy_fraction(field: np.ndarray, radius_px: float) -> float:
    """Fraction of total energy within ``radius_px`` of the centroid."""
    a = as_2d(field)
    cy, cx = centroid(a)
    yy, xx = np.indices(a.shape, dtype=np.float64)
    inside = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) <= radius_px
    total = a.sum()
    if total <= 0:
        return 0.0
    return float(a[inside].sum() / total)


def impulse_energy_fraction(field: np.ndarray, radius_px: float) -> dict[str, float]:
    """Central-mass and total-energy report for an impulse response."""
    energies = channel_energy(field)
    central = channel_energy(_crop_radius(field, radius_px))
    return {
        "total_energy": float(energies.sum()),
        "central_energy": float(central.sum()),
        "central_fraction": float(central.sum() / energies.sum()) if energies.sum() else 0.0,
        "radius_px": float(radius_px),
    }


def _crop_radius(field: np.ndarray, radius_px: float) -> np.ndarray:
    a = np.asarray(field, dtype=np.float64)
    h, w = a.shape[:2]
    cy, cx = centroid(a)
    y0 = max(0, int(math.floor(cy - radius_px)))
    y1 = min(h, int(math.ceil(cy + radius_px)) + 1)
    x0 = max(0, int(math.floor(cx - radius_px)))
    x1 = min(w, int(math.ceil(cx + radius_px)) + 1)
    return a[y0:y1, x0:x1]


# ---------------------------------------------------------------------------
# Gaussian PSF / MTF
# ---------------------------------------------------------------------------


def gaussian_psf_2d(shape: tuple[int, int], sigma_px: float, *, center: tuple[float, float] | None = None) -> np.ndarray:
    """Unit-sum isotropic Gaussian PSF sampled at pixel centres."""
    if sigma_px <= 0:
        psf = np.zeros(shape, dtype=np.float64)
        cy, cx = center if center is not None else ((shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0)
        psf[int(round(cy)), int(round(cx))] = 1.0
        return psf
    cy, cx = center if center is not None else ((shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0)
    yy, xx = np.indices(shape, dtype=np.float64)
    psf = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma_px**2))
    return psf / psf.sum()


def gaussian_psf_analytic_profile(radius_px: np.ndarray, sigma_px: float) -> np.ndarray:
    """2D radial Gaussian profile evaluated on continuous radius (unit integral)."""
    r = np.asarray(radius_px, dtype=np.float64)
    if sigma_px <= 0:
        return np.zeros_like(r)
    return np.exp(-(r**2) / (2.0 * sigma_px**2)) / (2.0 * np.pi * sigma_px**2)


def mtf_from_psf(psf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged MTF of a pixel-grid PSF.

    Returns ``(frequency_cp, mtf)`` where frequency is in cycles per pixel and
    the PSF is shifted to its centroid before the transform so a displaced
    impulse does not masquerade as a phase ramp.
    """
    a = as_2d(psf)
    cy, cx = centroid(a)
    shifted = np.fft.ifftshift(_center_on(a, cy, cx))
    h = np.fft.fft2(shifted)
    mag = np.abs(h)
    if mag[0, 0] <= 0:
        raise ValueError("PSF has zero DC energy")
    mag = mag / mag[0, 0]
    fy = np.fft.fftfreq(a.shape[0])
    fx = np.fft.fftfreq(a.shape[1])
    fr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    bins = np.floor(fr * 256).astype(np.int64)
    n = bins.max() + 1
    sums = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=n)
    counts = np.bincount(bins.ravel(), minlength=n)
    mask = counts > 0
    freq = np.arange(n, dtype=np.float64)[mask] / 256.0
    value = sums[mask] / counts[mask]
    order = np.argsort(freq)
    return freq[order], value[order]


def _center_on(a: np.ndarray, cy: float, cx: float) -> np.ndarray:
    """Shift a field so its energy centroid lands at the array centre."""
    target_y = (a.shape[0] - 1) / 2.0
    target_x = (a.shape[1] - 1) / 2.0
    out = np.fft.ifftn(np.fft.fftn(a) * _phase_shift(a.shape, cy - target_y, cx - target_x)).real
    return out


def _phase_shift(shape: tuple[int, int], dy: float, dx: float) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    return np.exp(-2j * np.pi * (fy[:, None] * dy + fx[None, :] * dx))


def mtf_value(freqs_cp: np.ndarray, mtf: np.ndarray, target_cp: float) -> float:
    return float(np.interp(target_cp, freqs_cp, mtf))


def gaussian_mtf_value(sigma_px: float, freq_cp: float) -> float:
    """Analytic MTF of a continuous isotropic Gaussian at frequency f (c/p)."""
    return math.exp(-2.0 * math.pi**2 * sigma_px**2 * freq_cp**2)


def gaussian_sigma_from_mtf(freqs_cp: np.ndarray, mtf: np.ndarray, sample_freqs: Sequence[float] | None = None) -> float:
    """Estimate the Gaussian sigma (pixels) from an MTF curve.

    Fits ``log(mtf) = -2*pi^2*sigma^2*f^2`` on the low-frequency samples where
    the MTF is safely above the numerical floor and below 1.
    """
    if sample_freqs is None:
        sample_freqs = [f for f in freqs_cp if f > 0]
    fs: list[float] = []
    logs: list[float] = []
    for f in sample_freqs:
        m = mtf_value(freqs_cp, mtf, f)
        if 0.02 < m < 0.999 and f > 0:
            fs.append(f)
            logs.append(math.log(m))
    if len(fs) < 2:
        return float("nan")
    slope = np.polyfit(np.square(fs), np.array(logs), 1)[0]
    return float(math.sqrt(max(-slope, 0.0) / (2.0 * math.pi**2)))


# ---------------------------------------------------------------------------
# Edge and sinusoidal response
# ---------------------------------------------------------------------------


def edge_response(field: np.ndarray, *, axis: int = 1) -> np.ndarray:
    """Return the 1D edge-spread profile collapsed across the other axis.

    For a vertical edge (``axis=1``) this returns the mean across rows as a
    function of x; for a horizontal edge (``axis=0``) the mean across columns
    as a function of y.
    """
    a = as_2d(field)
    return a.mean(axis=0 if axis == 1 else 1)


def edge_10_90_width(profile: np.ndarray) -> float:
    """Distance in pixels between the 10% and 90% points of an edge profile."""
    p = np.asarray(profile, dtype=np.float64)
    lo, hi = float(p.min()), float(p.max())
    if hi <= lo:
        return 0.0
    norm = (p - lo) / (hi - lo)
    x = np.arange(p.size, dtype=np.float64)
    x10 = float(np.interp(0.1, norm, x))
    x90 = float(np.interp(0.9, norm, x))
    return abs(x90 - x10)


def sinusoidal_response(
    field: np.ndarray,
    *,
    period_px: float,
    axis: int = 1,
    input_amplitude: float = 0.5,
) -> float:
    """MTF amplitude ratio of a pure sinusoidal input at ``period_px``.

    The input is a sinusoid of known ``input_amplitude``; the returned ratio is
    the amplitude of the same frequency component in the output divided by the
    input amplitude. Works on a field after convolution of a known sinusoid.
    """
    a = as_2d(field)
    profile = a.mean(axis=0 if axis == 1 else 1)
    x = np.arange(profile.size, dtype=np.float64)
    omega = 2.0 * np.pi / period_px
    cos = np.cos(omega * x)
    sin = np.sin(omega * x)
    amp = 2.0 * math.hypot(float((profile * cos).mean()), float((profile * sin).mean()))
    return amp / max(float(input_amplitude), 1e-12)


# ---------------------------------------------------------------------------
# Equal-physical-area stochastic moments
# ---------------------------------------------------------------------------


def block_reduce(field: np.ndarray, block: int) -> np.ndarray:
    """Area-weighted (mean) ``block x block`` minification with edge handling.

    Uses fractional coverage so odd sizes and partial blocks are averaged over
    the *actual* covered area rather than being padded or dropped. This is the
    common-physical-grid reduction used before comparing stochastic moments.
    """
    a = np.asarray(field, dtype=np.float64)
    if block <= 1:
        return a.copy()
    squeeze = a.ndim == 2
    if squeeze:
        a = a[..., None]
    h, w, c = a.shape
    oh = int(math.ceil(h / block))
    ow = int(math.ceil(w / block))
    out = np.zeros((oh, ow, c), dtype=np.float64)
    weight = np.zeros((oh, ow, 1), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            oy, ox = y // block, x // block
            out[oy, ox] += a[y, x]
            weight[oy, ox, 0] += 1.0
    out /= np.maximum(weight, 1.0)
    return out[..., 0] if squeeze else out


@dataclass(frozen=True)
class StochasticMoments:
    mean: np.ndarray
    variance: np.ndarray
    cross_covariance: np.ndarray
    lag_covariance: dict[tuple[int, int], np.ndarray]

    def as_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "variance": self.variance.tolist(),
            "cross_covariance": self.cross_covariance.tolist(),
            "lag_covariance": {f"{dy},{dx}": v.tolist() for (dy, dx), v in self.lag_covariance.items()},
        }


def equal_area_moments(
    field: np.ndarray,
    *,
    aperture_px: int,
    lags: Iterable[tuple[int, int]] = ((0, 0), (1, 0), (0, 1), (1, 1)),
) -> StochasticMoments:
    """Moments of a stochastic field integrated over equal physical apertures.

    The field is first area-reduced by ``aperture_px`` so each output sample
    represents the same physical area at every sampling density. Means and
    per-channel variances are then measured; cross-channel covariance uses the
    area-reduced channels, and lag covariance is normalised by the zero-lag
    value so it is comparable across resolutions.
    """
    import numpy as np

    a = np.asarray(field, dtype=np.float64)
    reduced = block_reduce(a, aperture_px)
    ch = np.asarray(reduced, dtype=np.float64)
    if ch.ndim == 2:
        ch = ch[..., None]
    mean = ch.mean(axis=(0, 1))
    variance = ch.var(axis=(0, 1))
    n_channels = ch.shape[2]
    cov = np.zeros((n_channels, n_channels), dtype=np.float64)
    flat = ch.reshape(-1, n_channels)
    if flat.shape[0] > 1:
        cov = np.cov(flat, rowvar=False)
        cov = np.atleast_2d(cov)
    zero = float(variance.mean()) if variance.size else 0.0
    lag_cov: dict[tuple[int, int], np.ndarray] = {}
    for dy, dx in lags:
        if dy == 0 and dx == 0:
            lag_cov[(dy, dx)] = np.ones(n_channels, dtype=np.float64)
            continue
        if dy >= ch.shape[0] or dx >= ch.shape[1]:
            lag_cov[(dy, dx)] = np.zeros(n_channels, dtype=np.float64)
            continue
        left = ch[: ch.shape[0] - dy, : ch.shape[1] - dx, :]
        right = ch[dy:, dx:, :]
        lv = left.reshape(-1, n_channels)
        rv = right.reshape(-1, n_channels)
        num = ((lv - lv.mean(0)) * (rv - rv.mean(0))).mean(0)
        den = np.sqrt(lv.var(0) * rv.var(0))
        lag_cov[(dy, dx)] = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    del zero
    return StochasticMoments(mean=mean, variance=variance, cross_covariance=cov, lag_covariance=lag_cov)


# ---------------------------------------------------------------------------
# Native detail and borders
# ---------------------------------------------------------------------------


def high_pass_energy(field: np.ndarray, *, cutoff_cp: float = 0.25) -> float:
    """Energy above ``cutoff_cp`` cycles/pixel (native-detail proxy)."""
    a = as_2d(field)
    h = np.fft.fftshift(np.fft.fft2(a))
    fy = np.fft.fftshift(np.fft.fftfreq(a.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(a.shape[1]))
    fr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return float((np.abs(h[fr >= cutoff_cp]) ** 2).sum() / h.size)


def detail_contrast(field: np.ndarray) -> float:
    """Standard deviation of a high-pass residual (fine detail strength)."""
    a = as_2d(field)
    from scipy.ndimage import gaussian_filter

    return float((a - gaussian_filter(a, 1.0, mode="reflect")).std())


def border_ring(field: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(border_values, interior_values)`` flattened for comparison."""
    a = as_2d(field)
    if width <= 0:
        return np.array([]), a.ravel()
    mask = np.ones(a.shape, dtype=bool)
    mask[width:-width, width:-width] = False
    return a[mask], a[~mask]


def border_discontinuity(field: np.ndarray, width: int = 4) -> float:
    """Mean |first difference| across the border versus the interior.

    A seam or reflect/replicate mismatch shows up as a border made of either
    duplicated rows (zero gradient) or a hard step, both of which differ from
    the interior gradient distribution.
    """
    a = as_2d(field)
    gy = np.abs(np.diff(a, axis=0)).mean(axis=1)
    gx = np.abs(np.diff(a, axis=1)).mean(axis=0)
    border = np.concatenate([gy[:width], gy[-width:], gx[:width], gx[-width:]])
    interior = np.concatenate([gy[width:-width], gx[width:-width]]) if gy.size > 2 * width else np.array([])
    if border.size == 0 or interior.size == 0:
        return 0.0
    return float(abs(border.mean() - interior.mean()) / max(interior.mean(), 1e-12))


def seam_score(field: np.ndarray) -> float:
    """Largest interior column/row step relative to the global spread.

    A stitch seam (tile boundary, unwritten tail, or wrong axis handling)
    produces one line whose mean differs sharply from its neighbours even when
    the whole-image mean and variance look normal.
    """
    a = as_2d(field)
    best = 0.0
    spread = max(float(a.std()), 1e-12)
    for axis in (0, 1):
        profile = a.mean(axis=axis)
        if profile.size < 3:
            continue
        step = np.abs(profile[1:-1] - 0.5 * (profile[:-2] + profile[2:]))
        best = max(best, float(step.max() / spread))
    return best


def isotropy_ratio(
    freqs_y: np.ndarray,
    mtf_y: np.ndarray,
    freqs_x: np.ndarray,
    mtf_x: np.ndarray,
    *,
    sample_freqs: Sequence[float] | None = None,
) -> float:
    """Mean ``mtf_y/mtf_x`` over a set of frequencies; 1.0 is isotropic."""
    base = freqs_y if sample_freqs is None else [x for x in freqs_y if x > 0]
    f = list(sample_freqs) if sample_freqs is not None else list(base)
    ratios = []
    for target in f:
        a = mtf_value(freqs_y, mtf_y, target)
        b = mtf_value(freqs_x, mtf_x, target)
        if b > 0:
            ratios.append(a / b)
    return float(np.mean(ratios)) if ratios else float("nan")


def mtf_along_axis(psf: np.ndarray, *, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """MTF sampled along one axis of a PSF (centroid-aligned, DC-normalised).

    Returns ``(frequency_cp, mtf)`` with frequency 0..0.5 cycles/pixel.
    """
    a = as_2d(psf)
    cy, cx = centroid(a)
    centered = _center_on(a, cy, cx)
    h = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    h = h / h.max()
    cyi = a.shape[0] // 2
    cxi = a.shape[1] // 2
    if axis == 1:
        values = h[cyi, cxi:]
    else:
        values = h[cyi:, cxi]
    freq = np.linspace(0.0, 0.5, values.size)
    return freq, values


# ---------------------------------------------------------------------------
# Region masks (halo / highlight) and comparison helpers
# ---------------------------------------------------------------------------


def halo_annulus(
    reference: np.ndarray,
    *,
    core_threshold: float = 0.8,
    inner_px: int = 1,
    outer_px: int = 33,
) -> np.ndarray:
    """Boolean mask of the bright-halo annulus around clipped highlights."""
    a = as_2d(reference)
    core = a >= core_threshold * max(float(a.max()), 1e-12)
    from scipy.ndimage import binary_dilation

    near = binary_dilation(core, iterations=outer_px)
    inner = binary_dilation(core, iterations=inner_px)
    return near & ~inner


def masked_mean(field: np.ndarray, mask: np.ndarray) -> float:
    a = as_2d(field)
    if not np.any(mask):
        return float("nan")
    return float(a[mask].mean())


def mean_abs_difference(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return float(np.abs(x - y).mean())


def rms_difference(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return float(np.sqrt(np.mean((x - y) ** 2)))


@dataclass
class ResponseReport:
    """Container for one operator's physical response measurements."""

    energy: dict[str, float]
    mtf_sigma_px: float
    mtf_at: dict[float, float]
    edge_width_px: float
    centroid_px: tuple[float, float]
    isotropy: float
    binomial: dict[str, float]
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "energy": self.energy,
            "mtf_sigma_px": self.mtf_sigma_px,
            "mtf_at": {str(k): v for k, v in self.mtf_at.items()},
            "edge_width_px": self.edge_width_px,
            "centroid_px": list(self.centroid_px),
            "isotropy": self.isotropy,
            "binomial": self.binomial,
            **self.extra,
        }
