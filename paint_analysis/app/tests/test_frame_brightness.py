"""Display luminance should depend on density, not acquisition-frame hue."""

import numpy as np
import pytest
from matplotlib import colormaps

from frame_rendering import frame_display_rgb


def luminance(rgb):
    rgb = np.asarray(rgb, dtype=float)
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ [.2126, .7152, .0722]


def assert_density_luminance(rgb, density):
    density = np.clip(np.nan_to_num(density, nan=0., posinf=1., neginf=0.), 0, 1)
    expected = luminance(np.asarray(colormaps["magma"](density))[..., :3])
    expected = np.where(density > 0, expected, 0.)
    np.testing.assert_allclose(luminance(rgb), expected, atol=3.e-7, rtol=2.e-6)


@pytest.mark.parametrize("palette", ["turbo", "viridis", "plasma", "cividis", "coolwarm"])
def test_equal_density_has_density_mode_luminance_at_every_frame(palette):
    colors = colormaps[palette](np.linspace(0, 1, 257))[None, :, :3]
    colors = np.broadcast_to(colors, (101, 257, 3)).copy()
    density = np.broadcast_to(np.linspace(0, 1, 101)[:, None], colors.shape[:2]).copy()
    before = colors.copy()
    display = frame_display_rgb(colors, density)
    assert_density_luminance(display, density)
    assert np.all(np.isfinite(display)) and np.all((display >= 0) & (display <= 1))
    np.testing.assert_array_equal(display[0], 0.)
    np.testing.assert_array_equal(colors, before)
    # Equal brightness does not collapse early/late frame colors into one color.
    assert np.linalg.norm(display[50, 0] - display[50, -1]) > .05


def test_overlapping_frame_colors_do_not_reduce_display_luminance():
    colors = colormaps["turbo"](np.linspace(0, 1, 100))[:, :3]
    mixtures = np.array([colors[0], colors[-1], colors.mean(axis=0),
                         (colors[0] + colors[-1]) / 2])[None, :, :]
    density = np.full(mixtures.shape[:2], .65)
    result = frame_display_rgb(mixtures, density)
    assert_density_luminance(result, density)
    assert np.all(luminance(result) > luminance(mixtures * .65))


def test_adjusting_brightness_preserves_linear_rgb_hue_without_channel_clipping():
    colors = np.array([[[.1, .2, .7], [.9, .1, .05], [.2, .9, .15]]])
    for value in (.05, .3, .7, 1.):
        result = frame_display_rgb(colors, np.full((1, 3), value))
        def chromatic_direction(rgb):
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            linear -= linear.min(axis=-1, keepdims=True)
            return linear / linear.max(axis=-1, keepdims=True)
        np.testing.assert_allclose(chromatic_direction(result), chromatic_direction(colors), atol=1.e-5)
        assert_density_luminance(result, np.full((1, 3), value))


def test_background_neutral_colors_limits_and_chunk_boundary():
    colors = np.zeros((1, 250_003, 3), dtype=np.float32)
    colors[:, 1::2] = 1.
    density = np.full(colors.shape[:2], .4)
    density[0, :6] = [0., -1., 2., np.nan, np.inf, -np.inf]
    result = frame_display_rgb(colors, density)
    assert result.dtype == np.float32
    assert_density_luminance(result, density)
    np.testing.assert_array_equal(result[..., 0], result[..., 1])
    np.testing.assert_array_equal(result[..., 1], result[..., 2])
    np.testing.assert_array_equal(result[0, [0, 1, 3, 5]], 0.)
