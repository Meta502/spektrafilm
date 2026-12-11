#!/usr/bin/env python3
"""Generate deterministic parity fixtures from the Python reference runtime."""
from __future__ import annotations

import dataclasses
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rust" / "crud" if False else ROOT / "rust" / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

from spektrafilm.runtime.process import simulate
from spektrafilm.runtime.params_builder import digest_params, init_params


def fast_params(film="kodak_portra_400", print_profile="kodak_portra_endura", **overrides):
    params = init_params(film_profile=film, print_profile=print_profile)
    params.debug.deactivate_spatial_effects = True
    params.debug.deactivate_stochastic_effects = True
    params.settings.use_enlarger_lut = False
    params.settings.use_scanner_lut = False
    params.io.upscale_factor = 1.0
    params.io.crop = False
    params.camera.auto_exposure = False
    params.camera.exposure_compensation_ev = 0.0
    for key, value in overrides.items():
        target = params
        parts = key.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)
    return params


def image_recipe(name):
    if name == "gray_ramp_16":
        ramp = np.linspace(0.01, 1.0, 16)
        image = np.ones((16, 16, 3), dtype=np.float64)
        image *= ramp[None, :, None]
        return image
    if name == "green_patch_8":
        patch = np.array([0.05, 0.40, 0.05], dtype=np.float64)
        return np.tile(patch[None, None, :], (8, 8, 1))
    if name == "random_8":
        rng = np.random.default_rng(12345)
        return rng.uniform(0.0, 1.0, (8, 8, 3))
    if name == "edge_8":
        return np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.25, 0.75]],
                [[0.001, 0.01, 0.1], [0.9, 0.8, 0.7], [0.2, 0.6, 0.3]],
            ],
            dtype=np.float64,
        ).repeat(4, axis=0).repeat(4, axis=1)
    raise KeyError(name)


def write_case(case_id, params, image, *, collect=None, scan_film=False):
    np.random.seed(0)
    params.io.scan_film = scan_film
    if collect:
        params.taps.collect = collect
    params = digest_params(params)
    output = np.asarray(simulate(image, params, digest_params_first=False), dtype=np.float64)
    path = OUT / f"{case_id}.bin"
    with path.open("wb") as f:
        f.write(struct.pack("<II", image.shape[1], image.shape[0]))
        f.write(np.asarray(image, dtype="<f8").tobytes(order="C"))
        f.write(np.asarray(output, dtype="<f8").tobytes(order="C"))
    meta = {
        "film": params.film.info.stock,
        "print": params.print.info.stock,
        "collect": collect,
        "scan_film": scan_film,
        "input_color_space": params.io.input_color_space,
        "output_color_space": params.io.output_color_space,
        "input_cctf_decoding": params.io.input_cctf_decoding,
        "output_cctf_encoding": params.io.output_cctf_encoding,
        "input_gamut": params.io.input_gamut_compress.algorithm,
        "input_gamut_active": params.io.input_gamut_compress.active,
        "output_gamut": params.io.output_gamut_compress.algorithm,
        "spatial": not params.debug.deactivate_spatial_effects,
        "stochastic": not params.debug.deactivate_stochastic_effects,
        "use_enlarger_lut": params.settings.use_enlarger_lut,
        "use_scanner_lut": params.settings.use_scanner_lut,
        "lut_resolution": params.settings.lut_resolution,
        "preflash_exposure": params.enlarger.preflash_exposure,
        "camera_diffusion_active": params.camera.diffusion_filter.active,
        "camera_diffusion_strength": params.camera.diffusion_filter.strength,
        "camera_diffusion_spatial_scale": params.camera.diffusion_filter.spatial_scale,
        "camera_diffusion_family": params.camera.diffusion_filter.filter_family,
        "print_morph_active": params.print_render.density_curves_morph.active,
        "print_morph_gamma": params.print_render.density_curves_morph.gamma_factor,
        "print_morph_exhaustion": params.print_render.density_curves_morph.developer_exhaustion,
    }
    (OUT / f"{case_id}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(case_id, image.shape, output.shape, "max", output.max())


def main():
    cases = []

    p = fast_params()
    cases.append(("fast_gray", p, image_recipe("gray_ramp_16"), {}))
    p = fast_params()
    cases.append(("fast_green", p, image_recipe("green_patch_8"), {}))
    p = fast_params()
    cases.append(("fast_random", p, image_recipe("random_8"), {}))
    p = fast_params()
    cases.append(("fast_edge", p, image_recipe("edge_8"), {}))
    p = fast_params("fujifilm_pro_400h", "fujifilm_crystal_archive_typeii")
    cases.append(("fast_fuji", p, image_recipe("gray_ramp_16"), {}))
    p = fast_params()
    cases.append(("fast_cmy", p, image_recipe("green_patch_8"), {"collect": "cmy_film"}))
    p = fast_params()
    cases.append(("fast_log", p, image_recipe("green_patch_8"), {"collect": "log_e_film"}))
    p = fast_params()
    cases.append(("fast_scanfilm", p, image_recipe("green_patch_8"), {"scan_film": True}))

    p = fast_params()
    p.io.output_gamut_compress = dataclasses.replace(p.io.output_gamut_compress, algorithm="off")
    cases.append(("gamut_off_green", p, image_recipe("green_patch_8"), {}))
    p = fast_params()
    p.io.output_gamut_compress = dataclasses.replace(p.io.output_gamut_compress, algorithm="oklch")
    cases.append(("gamut_oklch_green", p, image_recipe("green_patch_8"), {}))
    p = fast_params()
    p.io.output_gamut_compress = dataclasses.replace(p.io.output_gamut_compress, algorithm="aces_rgc")
    cases.append(("gamut_aces_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params()
    p.io.output_color_space = "Display P3"
    cases.append(("output_p3_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params()
    p.io.input_color_space = "sRGB"
    p.io.input_cctf_decoding = True
    cases.append(("input_srgb_green", p, image_recipe("green_patch_8"), {}))

    # Spatial effects on (but stochastic off for deterministic comparison).
    p = fast_params()
    p.debug.deactivate_spatial_effects = False
    cases.append(("spatial_gray", p, image_recipe("gray_ramp_16"), {}))

    p = fast_params()
    p.settings.use_enlarger_lut = True
    p.settings.use_scanner_lut = True
    p.settings.lut_resolution = 17
    cases.append(("fast_lut_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params()
    p.debug.lut_mode = True
    cases.append(("lut_mode_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params()
    p.debug.deactivate_spatial_effects = False
    p.camera.diffusion_filter.active = True
    p.camera.diffusion_filter.strength = 0.5
    p.camera.diffusion_filter.spatial_scale = 1.0
    cases.append(("diffusion_green", p, image_recipe("green_patch_8"), {}))
    p2 = fast_params()
    p2.debug.deactivate_spatial_effects = False
    p2.camera.diffusion_filter.active = True
    p2.camera.diffusion_filter.strength = 0.5
    p2.camera.diffusion_filter.spatial_scale = 1.0
    cases.append(("diffusion_gray", p2, image_recipe("gray_ramp_16"), {}))

    p = fast_params()
    p.enlarger.preflash_exposure = 0.1
    cases.append(("preflash_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params()
    p.print_render.density_curves_morph = dataclasses.replace(
        p.print_render.density_curves_morph,
        active=True,
        gamma_factor=1.1,
        developer_exhaustion=0.2,
    )
    cases.append(("print_morph_green", p, image_recipe("green_patch_8"), {}))

    p = fast_params("kodak_ektachrome_100", "kodak_portra_endura")
    cases.append(("positive_scan", p, image_recipe("green_patch_8"), {"scan_film": True}))

    for case_id, params, image, kwargs in cases:
        write_case(case_id, params, image, **kwargs)


if __name__ == "__main__":
    main()
