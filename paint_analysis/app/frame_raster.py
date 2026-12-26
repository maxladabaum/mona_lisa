"""Fast accumulation of frame colors on the shared Picasso render grid."""

import numpy as np
from numba import njit


@njit(cache=True)
def fill_frame_histogram(image, x, y, colors):
    for i in range(len(x)):
        row, col = int(y[i]), int(x[i])
        for channel in range(3):
            image[row, col, channel] += colors[i, channel]


@njit(cache=True)
def fill_frame_gaussians(image, x, y, sx, sy, colors, max_sigma):
    """Apply Picasso's separable localization kernels to each RGB contribution."""
    height, width = image.shape[:2]
    for i in range(len(x)):
        left = max(0, int(x[i] - max_sigma * sx[i]))
        right = min(width, int(x[i] + max_sigma * sx[i]) + 1)
        bottom = max(0, int(y[i] - max_sigma * sy[i]))
        top = min(height, int(y[i] + max_sigma * sy[i] + 1))
        if right <= left or top <= bottom:
            continue
        gx = np.empty(right - left, dtype=np.float32)
        gy = np.empty(top - bottom, dtype=np.float32)
        norm = 1. / (2 * np.pi * sx[i] * sy[i])
        for col in range(left, right):
            gx[col - left] = np.exp(-((col + .5 - x[i]) ** 2) / (2 * sx[i] ** 2))
        for row in range(bottom, top):
            gy[row - bottom] = norm * np.exp(-((row + .5 - y[i]) ** 2) / (2 * sy[i] ** 2))
        for row in range(bottom, top):
            for col in range(left, right):
                weight = gy[row - bottom] * gx[col - left]
                for channel in range(3):
                    image[row, col, channel] += weight * colors[i, channel]
