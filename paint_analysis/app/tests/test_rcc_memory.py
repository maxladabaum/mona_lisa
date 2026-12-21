import tracemalloc
from unittest import mock

import numpy as np
import pytest
from scipy import ndimage, signal

from drift_analysis import suppress_lattice_periodicity


@pytest.mark.parametrize("shape", [(6, 64, 80), (6, 65, 79)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_streamed_filter_matches_batched_fourier_calculation(shape, dtype):
    rng = np.random.default_rng(21)
    yy, xx = np.mgrid[:shape[1], :shape[2]]
    lattice = 10 * (np.cos(2 * np.pi * xx / 8) + np.cos(2 * np.pi * yy / 8))
    images = np.asarray(lattice + rng.normal(size=shape), dtype=dtype)
    original = images.copy()
    centered = images.astype(float) - images.astype(float).mean(axis=(1, 2), keepdims=True)
    window = np.outer(signal.windows.tukey(shape[1], alpha=.04),
                      signal.windows.tukey(shape[2], alpha=.04))
    expected_power = np.sum(np.abs(np.fft.fftshift(
        np.fft.fft2(centered * window), axes=(-2, -1))) ** 2, axis=0)
    maximum_filter = ndimage.maximum_filter
    ifftshift = np.fft.ifftshift
    masks = []

    def check_power(power, **kwargs):
        np.testing.assert_allclose(power, expected_power, rtol=1e-13, atol=1e-10)
        return maximum_filter(power, **kwargs)

    def capture_mask(mask, **kwargs):
        result = ifftshift(mask, **kwargs)
        masks.append(result.copy())
        return result

    with mock.patch("drift_analysis.ndimage.maximum_filter", side_effect=check_power), \
            mock.patch("drift_analysis.np.fft.ifftshift", side_effect=capture_mask):
        actual = suppress_lattice_periodicity(images, 8)

    assert len(masks) == 1
    expected = np.fft.ifft2(np.fft.fft2(centered) * masks[0]).real
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(images, original)
    assert actual.dtype == np.float64
    assert actual.flags.owndata  # No retained imaginary half of a complex stack.
    assert not np.shares_memory(actual, images)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_inplace_filter_preserves_shared_detection_and_reports_both_passes(dtype):
    images = np.random.default_rng(37).normal(size=(5, 64, 64)).astype(dtype)
    original = images.copy()
    expected = suppress_lattice_periodicity(images, 8)
    progress = []

    def callback(completed):
        progress.append(completed)
        if completed <= len(images):
            np.testing.assert_array_equal(images, original)

    actual = suppress_lattice_periodicity(images, 8, inplace=True, callback=callback)
    assert actual is images
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected.astype(dtype), atol=1e-12)
    assert progress == list(range(2 * len(images) + 1))


@pytest.mark.parametrize("count", [8, 96])
def test_inplace_filter_workspace_does_not_scale_with_segment_count(count):
    # Allocate inputs before tracing: only filter workspace should be counted.
    images = np.random.default_rng(7).normal(size=(count, 128, 128))
    tracemalloc.start()
    try:
        result = suppress_lattice_periodicity(images, 8, inplace=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result is images
    assert peak < 256 * 128 * 128, f"Filter workspace used {peak:,} bytes"
    assert np.isfinite(result).all()


def test_inplace_filter_rejects_integer_or_readonly_storage():
    for images in (np.ones((4, 32, 32), dtype=int), np.ones((4, 32, 32))):
        images.flags.writeable = False
        with pytest.raises(ValueError, match="writable floating-point"):
            suppress_lattice_periodicity(images, 8, inplace=True)
