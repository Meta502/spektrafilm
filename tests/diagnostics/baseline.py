"""Capture the pre-change multi-resolution scientific baseline (ticket #52).

Run from the engine repo root::

    python -m tests.diagnostics.baseline --output tests/baselines/spatial_resolution_baseline.json

The output is append-only evidence: it records the exact engine revision,
environment, analytic self-check verdicts (known-good passes and deliberate
corruption rejections) and the measured physical response of the current
operators across sampling densities. It does not change thresholds or fixtures.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tests.diagnostics import analytic, fields, metrics


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def git_revision(repo: Path) -> dict:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except Exception as exc:  # pragma: no cover - provenance best effort
        return {"error": str(exc)}


def environment() -> dict:
    import colour
    import scipy
    import skimage

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "colour_science": colour.__version__,
        "scikit_image": skimage.__version__,
    }


# ---------------------------------------------------------------------------
# Analytic self-check (positive + negative oracle)
# ---------------------------------------------------------------------------


def analytic_self_check() -> dict:
    psf = analytic.impulse_response(size=257, sigma=2.0)
    f, m = metrics.mtf_from_psf(psf)
    sigma_est = metrics.gaussian_sigma_from_mtf(f, m)
    energy = metrics.channel_energy(psf)
    edge_width = metrics.edge_10_90_width(metrics.edge_response(analytic.edge_response(257, 2.0), axis=1))
    accepted = {
        "unit_energy": bool(np.allclose(energy, 1.0, rtol=1e-9)),
        "mtf_sigma": bool(abs(sigma_est - 2.0) < 0.06),
        "edge_width": bool(abs(edge_width - 2.5631 * 2.0) < 0.3),
    }
    # A shifted impulse must move the centroid; a doubled blur must widen the
    # MTF; an energy-scaled PSF must lose energy.
    shifted = analytic.shift(psf, 3, -2)
    cy0, cx0 = metrics.centroid(psf)
    cy1, cx1 = metrics.centroid(shifted)
    rejected = {
        "shift": bool(abs((cy1 - cy0) - 3) < 0.1 and abs((cx1 - cx0) + 2) < 0.1),
        "extra_blur": bool(
            metrics.gaussian_sigma_from_mtf(*metrics.mtf_from_psf(analytic.extra_blur(psf, 2.0))) > sigma_est * 1.3
        ),
        "energy_loss": bool(
            abs(metrics.channel_energy(analytic.lose_energy(psf, 0.8))[0] - 0.8) < 1e-9
        ),
    }
    field = analytic.gaussian_blur(fields.step_target(128, 160, cell_um=16.0, pitch_um=4.0), 1.0)
    rejected["seam"] = bool(metrics.seam_score(analytic.add_seam(field, 80, 0.3)) > 5.0 * metrics.seam_score(field))
    aniso = analytic.anisotropic_blur(psf, sigma_y=1.0, sigma_x=3.0)
    fy, y = metrics.mtf_along_axis(aniso, axis=0)
    fx, x = metrics.mtf_along_axis(aniso, axis=1)
    rejected["anisotropy"] = bool(abs(metrics.isotropy_ratio(fy, y, fx, x, sample_freqs=(0.05, 0.1)) - 1.0) > 0.15)
    return {
        "accepted": accepted,
        "rejected": rejected,
        "all_ok": all(accepted.values()) and all(rejected.values()),
    }


# ---------------------------------------------------------------------------
# Operator baselines
# ---------------------------------------------------------------------------


def _impulse(size: int = 257) -> np.ndarray:
    field = np.zeros((size, size, 3), dtype=np.float64)
    field[size // 2, size // 2, :] = 1.0
    return field


def _vertical_edge(size: int = 257) -> np.ndarray:
    field = np.zeros((size, size, 3), dtype=np.float64)
    field[:, size // 2 :, :] = 1.0
    return field


def _mtf_summary(field: np.ndarray) -> dict:
    f, m = metrics.mtf_from_psf(metrics.as_2d(field))
    fy, y = metrics.mtf_along_axis(field, axis=0)
    fx, x = metrics.mtf_along_axis(field, axis=1)
    return {
        "mtf_sigma_px": metrics.gaussian_sigma_from_mtf(f, m),
        "mtf_at_0.05": metrics.mtf_value(f, m, 0.05),
        "mtf_at_0.10": metrics.mtf_value(f, m, 0.10),
        "isotropy": metrics.isotropy_ratio(fy, y, fx, x, sample_freqs=(0.05, 0.1)),
    }


def lens_blur_baseline() -> dict:
    from spektrafilm.model.diffusion import apply_gaussian_blur_um

    out = {}
    sigma_um = 30.0
    for pitch in (8.0, 9.8, 10.0, 10.2, 12.0, 15.0):
        blurred = apply_gaussian_blur_um(_impulse(), sigma_um, pitch)
        edge = apply_gaussian_blur_um(_vertical_edge(), sigma_um, pitch)
        out[f"pitch_{pitch:g}um"] = {
            "sigma_px": sigma_um / pitch,
            "energy": metrics.channel_energy(blurred).tolist(),
            **_mtf_summary(blurred),
            "edge_10_90_um": metrics.edge_10_90_width(edge.mean(axis=0)[:, 0]) * pitch,
        }
    return out


def diffusion_baseline() -> dict:
    from spektrafilm.model.diffusion import apply_diffusion_filter_um
    from spektrafilm.runtime.params_schema import DiffusionFilterParams

    params = DiffusionFilterParams(active=True, filter_family="pro_mist", strength=2.0)
    out = {}
    for pitch in (8.0, 10.0, 12.0):
        blurred = apply_diffusion_filter_um(_impulse(513), params, pitch)
        out[f"pitch_{pitch:g}um"] = {
            "energy": metrics.channel_energy(blurred).tolist(),
            "half_max_radius_px": metrics.radial_profile(blurred).half_max_radius(),
            **_mtf_summary(blurred),
        }
    return out


def halation_baseline() -> dict:
    from spektrafilm.model.diffusion import apply_halation_um
    from spektrafilm.runtime.params_schema import HalationParams

    params = HalationParams()
    out = {}
    for pitch in (8.0, 10.0, 12.0):
        rendered = apply_halation_um(_impulse(513), params, pitch)
        out[f"pitch_{pitch:g}um"] = {
            "energy": metrics.channel_energy(rendered).tolist(),
            "central_fraction_3sigma": metrics.impulse_energy_fraction(rendered, 3 * 65.0 / pitch)["central_fraction"],
            "half_max_radius_px": metrics.radial_profile(rendered).half_max_radius(),
        }
    return out


def scanner_baseline() -> dict:
    from spektrafilm.model.diffusion import apply_gaussian_blur, apply_unsharp_mask

    blurred = apply_gaussian_blur(_impulse(), 2.0)
    sharpened = apply_unsharp_mask(_impulse(), sigma=2.0, amount=0.7)
    return {
        "lens_blur_sigma_px_2": {"energy": metrics.channel_energy(blurred).tolist(), **_mtf_summary(blurred)},
        "unsharp_sigma_px_2_amount_0.7": {
            "energy": metrics.channel_energy(sharpened).tolist(),
            **_mtf_summary(sharpened),
        },
    }


def grain_baseline() -> dict:
    from spektrafilm.model.grain import apply_grain_to_density

    out = {}
    for pitch in (4.0, 8.0):
        np.random.seed(0)
        density = np.full((256, 256, 3), 0.6, dtype=np.float64)
        grained = apply_grain_to_density(density, pixel_size_um=pitch, grain_blur=0.0)
        aperture = max(1, int(round(8.0 / pitch)))
        moments = metrics.equal_area_moments(grained, aperture_px=aperture)
        out[f"pitch_{pitch:g}um"] = {
            "aperture_px": aperture,
            "mean": moments.mean.tolist(),
            "variance": moments.variance.tolist(),
            "lag_covariance": {f"{d[0]},{d[1]}": v.tolist() for d, v in moments.lag_covariance.items()},
        }
    return out


def microstructure_baseline() -> dict:
    from spektrafilm.model.grain import add_micro_structure

    out = {}
    density = np.full((256, 256, 3), 0.6, dtype=np.float64)
    # The shipped default micro-structure (30 nm) maps to sigma_px far below
    # the 0.05 px activation gate at realistic pitches, so it is a no-op. Record
    # both the default (inactive) and an activated physical blur (2 um).
    for label, structure in (("default_30nm", (0.2, 30)), ("activated_2um", (0.5, 2000))):
        for pitch in (4.0, 8.0):
            np.random.seed(0)
            textured = add_micro_structure(density.copy(), structure, pitch)
            moments = metrics.equal_area_moments(textured, aperture_px=max(1, int(round(8.0 / pitch))))
            out[f"{label}_pitch_{pitch:g}um"] = {
                "sigma_px": structure[1] * 0.001 / pitch,
                "cross_covariance": moments.cross_covariance.tolist(),
                "mean": moments.mean.tolist(),
                "variance": moments.variance.tolist(),
            }
    return out


def glare_baseline() -> dict:
    from spektrafilm.model.glare import compute_random_glare_amount

    out = {}
    for blur in (0.5, 4.0):
        np.random.seed(0)
        glare = compute_random_glare_amount(0.03, 0.7, blur, (256, 256))
        moments = metrics.equal_area_moments(glare, aperture_px=4)
        out[f"blur_{blur:g}px"] = {
            "mean": float(moments.mean.mean()),
            "variance": float(moments.variance.mean()),
            "lag_covariance_1_0": float(moments.lag_covariance[(1, 0)].mean()),
        }
    return out


def native_detail_baseline() -> dict:
    pitch = 4.0
    fine = fields.pink_noise(256, 256, pitch_um=pitch, seed=11)
    coarse = fields.area_resample_to_pitch(fine, source_pitch_um=pitch, target_pitch_um=16.0)
    from skimage.transform import resize

    enlarged = np.stack(
        [
            resize(coarse[..., c], fine.shape[:2], order=1, mode="reflect", anti_aliasing=False, preserve_range=True)
            for c in range(fine.shape[2])
        ],
        axis=-1,
    )
    return {
        "real_detail_high_pass": metrics.high_pass_energy(fine),
        "enlarged_coarse_high_pass": metrics.high_pass_energy(enlarged),
        "ratio": metrics.high_pass_energy(fine) / metrics.high_pass_energy(enlarged),
    }


def geometry_baseline() -> dict:
    return {
        "geometry_cases": [c.as_dict() for c in fields.geometry_matrix(long_edges=(128,))],
        "pitch_examples": {
            "2048_square": fields.virtual_pitch_um(height=2048, width=2048),
            "3072_three_two": fields.virtual_pitch_um(height=2048, width=3072),
            "4096_sixteen_nine": fields.virtual_pitch_um(height=2304, width=4096),
            "6144_three_two": fields.virtual_pitch_um(height=4096, width=6144),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def capture() -> dict:
    repo = Path(__file__).resolve().parents[2]
    return {
        "kind": "spatialResolutionBaseline",
        "spec": "#51 / ticket #52",
        "provenance": {
            "git": git_revision(repo),
            "environment": environment(),
        },
        "analytic_self_check": analytic_self_check(),
        "geometry": geometry_baseline(),
        "operators": {
            "camera_lens_blur": lens_blur_baseline(),
            "camera_diffusion_pro_mist_strength_2": diffusion_baseline(),
            "halation": halation_baseline(),
            "scanner_lens_blur_unsharp": scanner_baseline(),
            "grain_single_layer": grain_baseline(),
            "microstructure": microstructure_baseline(),
            "print_glare": glare_baseline(),
        },
        "native_detail": native_detail_baseline(),
        "known_baseline_red": {
            "lens_blur_pixel_sigma_dispatch": (
                "Camera lens blur switches FIR(reflect) < 3 px to IIR(replicate) >= 3 px; "
                "at fixed physical sigma the physical edge width/MTF jumps ~5-9%."
            ),
            "print_rgb_regression_snapshots": "Refreshed in the pre-work commit as authorised; no longer red.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = capture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"ok": result["analytic_self_check"]["all_ok"], "output": str(args.output)}, indent=2))
    return 0 if result["analytic_self_check"]["all_ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
