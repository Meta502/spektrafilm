#!/usr/bin/env python3
"""Region-aware fidelity evidence for MobileBalanced spatial comparisons."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageStat


def percentiles(values, points):
    ordered = sorted(values)
    return {
        str(point): ordered[max(0, math.ceil(point / 100 * len(ordered)) - 1)]
        for point in points
    }


def channel_differences(actual, expected, channel):
    return [
        abs(left - right)
        for left, right in zip(actual.split()[channel].getdata(), expected.split()[channel].getdata())
    ]


def region_metrics(actual, expected):
    regions = []
    width, height = actual.size
    for row in range(3):
        for column in range(3):
            box = (
                width * column // 3,
                height * row // 3,
                width * (column + 1) // 3,
                height * (row + 1) // 3,
            )
            difference = ImageChops.difference(actual.crop(box), expected.crop(box))
            regions.append(
                {
                    "column": column,
                    "row": row,
                    "box": list(box),
                    "meanAbsChannelDelta": ImageStat.Stat(difference).mean,
                }
            )
    return regions


def masked_mean(image, mask):
    values = [value for value, selected in zip(image.getdata(), mask.getdata()) if selected]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    with Image.open(arguments.balanced) as source:
        actual = source.convert("RGB")
    with Image.open(arguments.reference) as source:
        expected = source.convert("RGB")
    if actual.size != expected.size:
        raise SystemExit("compared images have different dimensions")
    differences = [channel_differences(actual, expected, channel) for channel in range(3)]
    whole = {
        "meanAbsChannelDelta": [
            sum(values) / len(values) for values in differences
        ],
        "p99AbsChannelDelta": [
            percentiles(values, (99,))["99"] for values in differences
        ],
        "maxAbsChannelDelta": [max(values) for values in differences],
    }
    actual_edges = actual.filter(ImageFilter.FIND_EDGES)
    expected_edges = expected.filter(ImageFilter.FIND_EDGES)
    edge_difference = ImageChops.difference(actual_edges, expected_edges)
    border = max(2, min(actual.size) // 48)
    border_mask = Image.new("L", actual.size, 255)
    border_mask.paste(
        0,
        (border, border, actual.width - border, actual.height - border),
    )

    luminance = expected.convert("L")
    highlight_core = luminance.point(lambda value: 255 if value >= 200 else 0)
    highlight_near = highlight_core.filter(ImageFilter.MaxFilter(33))
    core_near = highlight_core.filter(ImageFilter.MaxFilter(3))
    halo_mask = ImageChops.subtract(highlight_near, core_near)
    actual_luminance = actual.convert("L")
    expected_luminance = luminance

    result = {
        "kind": "spatialFidelity",
        "width": actual.width,
        "height": actual.height,
        "whole": whole,
        "regions": region_metrics(actual, expected),
        "edgeDifferenceMean": ImageStat.Stat(edge_difference).mean,
        "edgeDifferenceMax": ImageStat.Stat(edge_difference).extrema,
        "borderDifferenceMean": ImageStat.Stat(
            ImageChops.difference(actual, expected)
        ).mean
        if border == 0
        else [
            sum(
                value
                for value, selected in zip(
                    ImageChops.difference(actual, expected).split()[channel].getdata(),
                    border_mask.getdata(),
                )
                if selected
            )
            / max(1, sum(1 for value in border_mask.getdata() if value))
            for channel in range(3)
        ],
        "haloAnnulusPixels": sum(1 for value in halo_mask.getdata() if value),
        "haloAnnulusActualMean": masked_mean(actual_luminance, halo_mask),
        "haloAnnulusReferenceMean": masked_mean(expected_luminance, halo_mask),
        "visualReview": "pending photographer review of full-resolution pair",
    }
    Path(arguments.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
