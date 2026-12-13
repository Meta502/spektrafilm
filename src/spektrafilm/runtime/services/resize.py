from __future__ import annotations

import numpy as np
from skimage.transform import rescale

from spektrafilm.utils.crop_resize import crop_image, crop_origin


class ResizingService:
    """Shared resize/crop operations used by runtime stages."""

    def __init__(self, io_params, film_format_mm: float):
        self._io = io_params
        self.film_format_mm = film_format_mm
        self.pixel_size_um = None
        # Absolute position of this frame's first pixel centre in the output
        # pixel grid, used by absolute-coordinate stochastic fields.
        self.origin_px = (0.0, 0.0)

    def crop_and_rescale(self, image: np.ndarray) -> np.ndarray:
        self.pixel_size_um = self.film_format_mm * 1000 / np.max(image.shape[0:2])

        offset = (0.0, 0.0)
        if self._io.crop:
            offset = crop_origin(
                image.shape[0:2], center=self._io.crop_center, size=self._io.crop_size
            )
            image = crop_image(image, center=self._io.crop_center, size=self._io.crop_size)

        if self._io.upscale_factor != 1.0:
            self.pixel_size_um /= self._io.upscale_factor
            offset = (
                offset[0] * self._io.upscale_factor,
                offset[1] * self._io.upscale_factor,
            )
            image = rescale(
                image,
                self._io.upscale_factor,
                channel_axis=2,
                order=3,
            )
        self.origin_px = (float(offset[0]), float(offset[1]))
        return image
    
    def small_preview(self, image: np.ndarray,
                      max_size: int = 256) -> np.ndarray:
        if max(image.shape[0:2]) > max_size:
            scale_factor = max_size / max(image.shape[0:2])
            return rescale(
                image,
                scale_factor,
                channel_axis=2,
                order=0,
            )
        return image
    