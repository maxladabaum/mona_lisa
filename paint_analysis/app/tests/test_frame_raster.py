"""Verify frame rendering against the installed Picasso density implementation."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from frame_rendering import render_frame_map, draw_frame_map
from map_rendering import render_picasso_map
from paint_analysis_gui import histogram_density_limits


INFO = [{"Pixelsize": 10., "Width": 40, "Height": 30}]


def localizations():
    return pd.DataFrame({"x": [10.12, 10.12, 20.3, 30.8, 0., 40.],
                         "y": [10.2, 10.2, 15.4, 25.1, 0., 30.],
                         "frame": [0., 100., 50., 100., 0., 100.],
                         "lpx": [.12, .2, .3, .1, .1, .1],
                         "lpy": [.3, .1, .2, .12, .1, .1]})


@pytest.mark.parametrize("blur", ["none", "smooth", "convolve", "gaussian", "gaussian_iso"])
@pytest.mark.parametrize("pixel", [1., 2.5])
@pytest.mark.parametrize("viewport", [None, (80., 250., 80., 200.)])
def test_frame_and_density_share_exact_grid_blur_and_contrast(blur, pixel, viewport):
    locs = localizations()
    before = locs.copy(deep=True)
    density = render_picasso_map(locs, INFO, pixel, blur, .15, viewport)
    frame = render_frame_map(locs, INFO, pixel, blur, .15, viewport)
    np.testing.assert_array_equal(frame["image"], density["image"])
    assert frame["extent"] == density["extent"]
    assert frame["n_rendered"] == density["n_rendered"]
    assert frame["frame_rgb"].shape == (*density["image"].shape, 3)
    assert histogram_density_limits(frame["image"]) == histogram_density_limits(density["image"])
    pd.testing.assert_frame_equal(locs, before)


@pytest.mark.parametrize("blur", ["none", "smooth", "convolve", "gaussian", "gaussian_iso"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spatial_color_contributions_match_picasso_kernels(blur, dtype):
    # Identical precisions ensure the convolve kernel is also identical for each
    # separately rendered frame. Summing their color-weighted renders is an
    # independent reference for the fast, single-pass RGB accumulator.
    locs = localizations().iloc[:4].copy()
    locs["lpx"], locs["lpy"] = .2, .3
    locs = locs.astype(dtype)
    viewport = (80.123456, 350.123456, 80.123456, 280.123456)
    frame = render_frame_map(locs, INFO, 1., blur, .1, viewport, colormap="viridis")
    expected = np.zeros_like(frame["frame_rgb"], dtype=float)
    for value, group in locs.groupby("frame"):
        image = render_picasso_map(group, INFO, 1., blur, .1, viewport)["image"]
        expected += image[:, :, None] * np.array(colormaps["viridis"](value / 100)[:3])
    visible = frame["image"] > frame["image"].max() * 1.e-5
    actual = frame["frame_rgb"] * frame["image"][:, :, None]
    np.testing.assert_allclose(actual[visible], expected[visible], rtol=2.e-4, atol=1.e-7)


def test_smooth_spreads_one_render_pixel_and_min_blur_matches_density_behavior():
    locs = localizations().iloc[[2]]
    fine = render_frame_map(locs, INFO, 1., "smooth", 0.)
    high_min = render_frame_map(locs, INFO, 1., "smooth", 10.)
    coarse = render_frame_map(locs, INFO, 2., "smooth", 0.)
    # Like Density mode, smooth uses one display pixel and ignores min blur.
    np.testing.assert_array_equal(high_min["image"], fine["image"])
    assert coarse["image"].shape == (fine["image"].shape[0] // 2, fine["image"].shape[1] // 2)
    def width(result):
        image = result["image"]
        row = image[image.sum(axis=1).argmax()]
        return np.count_nonzero(row > row.max() * .5) * result["disp_px_size_nm"]
    assert width(coarse) == width(fine) * 2


@pytest.mark.parametrize("blur", ["gaussian", "gaussian_iso", "convolve"])
def test_min_blur_changes_frame_spread(blur):
    locs = localizations().iloc[[2]]
    small = render_frame_map(locs, INFO, 1., blur, .1)
    large = render_frame_map(locs, INFO, 1., blur, 1.)
    assert large["image"].max() < small["image"].max()
    assert np.count_nonzero(large["image"] > large["image"].max() * .1) > np.count_nonzero(
        small["image"] > small["image"].max() * .1)


def test_frame_raster_redraw_zoom_resize_and_export_reuse_cached_render(tmp_path):
    result = render_frame_map(localizations(), INFO, 1., "smooth", .1)
    figure = Figure(figsize=(4, 3))
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    artist = draw_frame_map(axis, result)
    original = artist.get_array().copy()
    canvas.draw()
    axis.set_xlim(80, 250)
    figure.set_size_inches(5, 4)
    canvas.draw()
    np.testing.assert_array_equal(artist.get_array(), original)
    assert not axis.collections  # redraws never walk the localization table
    for extension in ("png", "pdf"):
        path = tmp_path / f"frame.{extension}"
        figure.savefig(path, dpi=200)
        assert path.stat().st_size > 1000
    assert artist.get_clim() == (0, 100)
