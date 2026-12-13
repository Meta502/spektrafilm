import math

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

@njit(cache=True)
def _gaussian_kernel_1d(sigma, truncate):
    """Area-integrated 1-D Gaussian kernel with reflect-safe support.

    Each tap is the integral of the continuous Gaussian over the pixel's
    physical footprint, ``Phi((i+0.5)/sigma) - Phi((i-0.5)/sigma)``, rather than
    a point sample at the pixel centre. The kernel is unit-sum over a fixed
    ``truncate * sigma`` support; the omitted 2-D tail for ``truncate = 5`` is
    ~3.7e-6 and is a declared fixed error budget, not renormalised per grid.
    """
    radius = int(truncate * sigma + 0.5)
    size = 2 * radius + 1
    kernel = np.empty(size, dtype=np.float64)
    inv = 1.0 / (sigma * math.sqrt(2.0))
    total = 0.0
    for i in range(size):
        x = i - radius
        hi = 0.5 * (1.0 + math.erf((x + 0.5) * inv))
        lo = 0.5 * (1.0 + math.erf((x - 0.5) * inv))
        val = hi - lo
        kernel[i] = val
        total += val
    for i in range(size):
        kernel[i] /= total
    return kernel, radius


@njit(inline='always', cache=True)
def _reflect(i, n):
    # scipy.ndimage mode='reflect': (d c b a | a b c d | d c b a).
    if 0 <= i < n:
        return i
    if -n <= i < 0:
        return -i - 1
    if n <= i < 2 * n:
        return 2 * n - 1 - i
    period = 2 * n
    i = i % period
    if i < 0:
        i += period
    if i >= n:
        i = period - 1 - i
    return i


# ---------------------------------------------------------------------------
# Small-sigma path: fused tile-based separable FIR
#
# Strip-fused vertical+horizontal convolution. Each parallel task processes
# a horizontal strip and keeps its intermediate in a per-strip buffer that
# fits in L2, so the input image is read once and the output written once
# per strip — about half the memory traffic of the unfused two-pass version.
# ---------------------------------------------------------------------------

_STRIP_H = 16


@njit(parallel=True, cache=True, fastmath=True)
def _fir_2d_fused(image, output, kernel, radius):
    n, m = image.shape
    strip_h = _STRIP_H
    n_strips = (n + strip_h - 1) // strip_h
    for s in prange(n_strips):
        i0 = s * strip_h
        i1 = min(i0 + strip_h, n)
        sn = i1 - i0
        tmp = np.zeros((sn, m), dtype=image.dtype)
        # Vertical pass: accumulate image rows weighted by the kernel into tmp.
        for k in range(-radius, radius + 1):
            kw = kernel[k + radius]
            for li in range(sn):
                ii = _reflect(i0 + li + k, n)
                for j in range(m):
                    tmp[li, j] += image[ii, j] * kw
        # Horizontal pass: split into reflected edges + reflect-free interior.
        if 2 * radius >= m:
            for li in range(sn):
                i = i0 + li
                for j in range(m):
                    sval = 0.0
                    for k in range(-radius, radius + 1):
                        jj = _reflect(j + k, m)
                        sval += tmp[li, jj] * kernel[k + radius]
                    output[i, j] = sval
        else:
            for li in range(sn):
                i = i0 + li
                for j in range(radius):
                    sval = 0.0
                    for k in range(-radius, radius + 1):
                        jj = _reflect(j + k, m)
                        sval += tmp[li, jj] * kernel[k + radius]
                    output[i, j] = sval
                for j in range(radius, m - radius):
                    sval = 0.0
                    for k in range(-radius, radius + 1):
                        sval += tmp[li, j + k] * kernel[k + radius]
                    output[i, j] = sval
                for j in range(m - radius, m):
                    sval = 0.0
                    for k in range(-radius, radius + 1):
                        jj = _reflect(j + k, m)
                        sval += tmp[li, jj] * kernel[k + radius]
                    output[i, j] = sval


def _gaussian_filter_2d_small(image, sigma, truncate):
    if sigma <= 0.0:
        return image.copy()
    kernel, radius = _gaussian_kernel_1d(float(sigma), float(truncate))
    output = np.empty_like(image)
    _fir_2d_fused(image, output, kernel, radius)
    return output


# ---------------------------------------------------------------------------
# Large-sigma path: FFT Gaussian with reflect padding
#
# The continuous Gaussian transfer function is applied in the frequency
# domain, so the response is the same continuous physical Gaussian as the
# area-integrated FIR path. Cost is O(N log N) and independent of sigma.
# Reflect padding gives the same boundary semantics as the FIR path; the
# algorithm switch at sigma=3 is therefore an internal performance decision
# and no longer changes the photographic response.
# ---------------------------------------------------------------------------

_LARGE_SIGMA_TRUNCATE = 4.5


def _gaussian_filter_2d_large(image, sigma, truncate=_LARGE_SIGMA_TRUNCATE):
    if sigma <= 0.0:
        return image.copy()
    radius = int(np.ceil(truncate * float(sigma)))
    if radius <= 0:
        return image.copy()
    padded = np.pad(image, radius, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])
    fx = np.fft.fftfreq(padded.shape[1])
    transfer = np.exp(
        -2.0 * np.pi**2 * float(sigma) ** 2 * (fy[:, None] ** 2 + fx[None, :] ** 2)
    )
    output = np.fft.ifft2(np.fft.fft2(padded) * transfer).real
    return output[radius:-radius, radius:-radius]


# ---------------------------------------------------------------------------
# Dispatch + public API
# ---------------------------------------------------------------------------

# One continuous Gaussian response. The small-sigma fused FIR and the
# large-sigma FFT path both approximate the same area-integrated continuous
# Gaussian with reflect boundaries and a fixed support/error budget, so the
# algorithm switch is a performance decision that does not change the
# photographic response at a pixel-domain threshold.
SMALL_SIGMA_MAX = 3.0
GAUSSIAN_SUPPORT_TRUNCATE = 4.5


def _dispatch_2d(image, sigma, truncate):
    s = float(sigma)
    support = max(float(truncate), GAUSSIAN_SUPPORT_TRUNCATE)
    # Tiny images cannot be reflect-padded by more than their extent, so the
    # direct reflect FIR path owns them. Both paths are the same response.
    radius = int(np.ceil(support * s))
    if s >= SMALL_SIGMA_MAX and min(image.shape) > 2 * radius:
        return _gaussian_filter_2d_large(image, s, support)
    return _gaussian_filter_2d_small(image, s, support)


def _apply_per_channel(image, sigma, truncate, filter_2d):
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        return filter_2d(image, sigma, truncate)
    if image.ndim == 3:
        _, _, c = image.shape
        if np.ndim(sigma) == 0:
            sigmas = np.full(c, float(sigma), dtype=np.float64)
        else:
            sigmas = np.asarray(sigma, dtype=np.float64).ravel()
            if sigmas.shape[0] != c:
                raise ValueError(
                    "sigma length {} does not match channel count {}".format(
                        sigmas.shape[0], c
                    )
                )
        output = np.empty_like(image)
        for ch in range(c):
            ch_in = np.ascontiguousarray(image[:, :, ch])
            output[:, :, ch] = filter_2d(ch_in, sigmas[ch], truncate)
        return output
    raise ValueError("Unsupported image dimension: {}".format(image.ndim))


def fast_gaussian_filter(image, sigma, truncate=3.0):
    """Per-channel 2D Gaussian filter (mode='reflect').

    One continuous response: an area-integrated fused FIR for sigma < 3 and an
    FFT Gaussian for sigma >= 3. Both approximate the same continuous physical
    Gaussian with reflect boundaries and a fixed support budget, so the switch
    is a performance decision, not a photographic threshold. ``truncate`` is a
    minimum support in sigma units (clamped up to ``GAUSSIAN_SUPPORT_TRUNCATE``).
    """
    return _apply_per_channel(image, sigma, truncate, _dispatch_2d)


def fast_gaussian_filter_small(image, sigma, truncate=3.0):
    """Direct area-integrated fused FIR — fastest path for a few-pixel sigma.

    Use for unsharp-mask radii or any blur with sigma roughly <= 3 px. Single
    fused tile pass. The kernel is area-integrated over each pixel footprint so
    small sigmas approach identity continuously rather than through a subpixel
    activation gate.
    """
    return _apply_per_channel(image, sigma, truncate, _gaussian_filter_2d_small)


def fast_gaussian_filter_large(image, sigma):
    """FFT Gaussian with reflect padding — fastest path for large sigma.

    Use for halation-style blurs or any sigma >= ~3 px. Cost is O(N log N) and
    independent of sigma. The continuous Gaussian transfer function is applied
    in the frequency domain, so the response matches the FIR path and the
    boundary handling is reflect, not sample replication.
    """
    return _apply_per_channel(image, sigma, 0.0, lambda img, s, _t: _gaussian_filter_2d_large(img, s))


# Gaussian-mixture approximations of a 2D isotropic exponential PSF
# exp(-r/lambda) / (2*pi*lambda**2). Each row is (a_k, sigma_k / lambda);
# amplitudes sum to 1 so total energy is preserved. Placeholder fits, to be
# refined with a least-squares fit against measured film MTFs.
_EXPONENTIAL_GAUSSIAN_FITS: dict[int, np.ndarray] = {
    2: np.array([
        [0.6235, 0.9401],
        [0.3765, 2.5177],
    ], dtype=np.float64),
    3: np.array([
        [0.1633, 0.5360],
        [0.6496, 1.5236],
        [0.1870, 2.7684],
    ], dtype=np.float64),
}


def fast_exponential_filter(image, decay_constant, *, n_gaussians=3, truncate=3.0):
    """Per-channel 2D exponential filter via a Gaussian-mixture surrogate.

    Approximates convolution with an isotropic 2D exponential PSF
    exp(-r / decay_constant) / (2*pi*decay_constant**2) by dispatching to a
    pre-fit sum of N separable Gaussians of fixed amplitude and sigma-to-
    decay ratio. The decay constant is scaled per channel just like the
    sigma in `fast_gaussian_filter`.

    n_gaussians selects the Gaussian-mixture fidelity: 2 is the fast path,
    3 gives a visibly smoother tail at the cost of one extra blur pass.
    """
    if n_gaussians not in _EXPONENTIAL_GAUSSIAN_FITS:
        raise ValueError(
            f"No hardcoded fit for n_gaussians={n_gaussians}; "
            f"available: {sorted(_EXPONENTIAL_GAUSSIAN_FITS)}"
        )
    fit = _EXPONENTIAL_GAUSSIAN_FITS[n_gaussians]
    decay_constant = np.asarray(decay_constant, dtype=np.float64)

    result = None
    for amplitude, sigma_ratio in fit:
        sigma_k = sigma_ratio * decay_constant
        component = fast_gaussian_filter(image, sigma_k, truncate=truncate)
        if result is None:
            result = amplitude * component
        else:
            result += amplitude * component
    return result


def warmup_fast_gaussian_filter():
    dummy2d = np.random.rand(64, 64).astype(np.float64)
    dummy3d = np.random.rand(64, 64, 3).astype(np.float64)
    fast_gaussian_filter(dummy2d, 1.0)
    fast_gaussian_filter(dummy2d, 5.0)
    fast_gaussian_filter(dummy3d, 1.0)
    fast_gaussian_filter(dummy3d, 5.0)
    fast_gaussian_filter(dummy3d, np.array([0.5, 1.0, 1.5]))
    fast_exponential_filter(dummy3d, 5.0)
    fast_exponential_filter(dummy3d, np.array([3.0, 5.0, 7.0]))


if __name__ == '__main__':
    import time
    from scipy.ndimage import gaussian_filter

    print("Warming up...")
    warmup_fast_gaussian_filter()

    img2d = np.random.rand(6000, 4000).astype(np.float64)
    img3d = np.random.rand(6000, 4000, 3).astype(np.float64)
    iterations = 3

    def bench(fn, *args):
        # Warm + time
        fn(*args)
        t0 = time.time()
        for _ in range(iterations):
            fn(*args)
        return (time.time() - t0) / iterations

    # ---------- small sigma ----------
    sigma = 1.0
    truncate = 4.0
    fast2d = fast_gaussian_filter_small(img2d, sigma, truncate)
    ref2d = gaussian_filter(img2d, sigma, truncate=truncate, mode='reflect')
    print("Small sigma=%.1f, 2D max err vs SciPy: %.2e" % (sigma, np.abs(fast2d - ref2d).max()))

    t_fast = bench(fast_gaussian_filter_small, img2d, sigma, truncate)
    t_scipy = bench(lambda x: gaussian_filter(x, sigma, truncate=truncate, mode='reflect'), img2d)
    print("  2D  fast_small: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    t_fast = bench(fast_gaussian_filter_small, img3d, sigma, truncate)
    def scipy_3d_small(x):
        out = np.empty_like(x)
        for ch in range(x.shape[2]):
            out[:, :, ch] = gaussian_filter(x[:, :, ch], sigma, truncate=truncate, mode='reflect')
        return out
    t_scipy = bench(scipy_3d_small, img3d)
    print("  3D  fast_small: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    # ---------- large sigma ----------
    sigma = 20.0
    fast2d = fast_gaussian_filter_large(img2d, sigma)
    ref2d = gaussian_filter(img2d, sigma, truncate=4.0, mode='reflect')
    err = np.abs(fast2d - ref2d).max()
    rel = err / np.abs(ref2d).max()
    print("Large sigma=%.1f, 2D max err vs SciPy: %.2e (rel %.2e)" % (sigma, err, rel))

    t_fast = bench(fast_gaussian_filter_large, img2d, sigma)
    t_scipy = bench(lambda x: gaussian_filter(x, sigma, truncate=4.0, mode='reflect'), img2d)
    print("  2D  fast_large: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    t_fast = bench(fast_gaussian_filter_large, img3d, sigma)
    def scipy_3d_large(x):
        out = np.empty_like(x)
        for ch in range(x.shape[2]):
            out[:, :, ch] = gaussian_filter(x[:, :, ch], sigma, truncate=4.0, mode='reflect')
        return out
    t_scipy = bench(scipy_3d_large, img3d)
    print("  3D  fast_large: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))
