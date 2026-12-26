from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from frame_rendering import draw_frame_map, render_frame_map
from paint_analysis_gui import PaintAnalysisApp, RAW_MAP_TAB, CORRECTED_MAP_TAB
from test_density_contrast import FakeVariable
from test_frame_brightness import assert_density_luminance, luminance


INFO = [{"Pixelsize": 10., "Width": 100, "Height": 100}]


def variable(value):
    return SimpleNamespace(get=lambda: value)


def render(locs, viewport=None):
    return render_frame_map(locs, INFO, 1., "none", 1., viewport)


def test_zoom_keeps_global_frame_colors_and_individual_coincident_points():
    locs = pd.DataFrame({"x": [1., 1., 2., 90.], "y": [1., 1., 2., 90.],
                         "frame": [0, 100, 200, 1000]})
    before = locs.copy(deep=True)
    full = render(locs)
    zoom = render(locs, (30., 0., 30., 0.))
    np.testing.assert_array_equal(zoom["frame_points"],
                                  [[10., 10., 0.], [10., 10., 100.], [20., 20., 200.]])
    assert full["frame_limits"] == zoom["frame_limits"] == (0., 1000.)
    assert full["n_rendered"] == 4 and zoom["n_rendered"] == 3
    pd.testing.assert_frame_equal(locs, before)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    points = draw_frame_map(figure.subplots(), zoom)
    canvas.draw()
    expected = (points.cmap(points.norm(0))[:3] + np.array(points.cmap(points.norm(100))[:3])) / 2
    np.testing.assert_allclose(zoom["frame_rgb"][10, 10], expected, rtol=1.e-6)
    np.testing.assert_allclose(zoom["frame_rgb"][20, 20], points.cmap(.2)[:3], rtol=1.e-6)
    assert points.norm(200) == .2


def test_invalid_localizations_and_empty_viewport_do_not_break_frame_scale():
    locs = pd.DataFrame({"x": [1., np.nan, 3., 4.], "y": [2., 2., np.inf, 2.],
                         "frame": [42., 100., 200., np.nan]})
    assert render(locs)["n_rendered"] == 1
    empty = render(locs, (500., 600., 500., 600.))
    assert empty["frame_points"].shape == (0, 3)
    assert empty["frame_limits"] == (42., 200.)
    figure = Figure()
    FigureCanvasAgg(figure)
    figure.colorbar(draw_frame_map(figure.subplots(), empty))
    figure.canvas.draw()


def test_single_frame_and_missing_frame_column():
    locs = pd.DataFrame({"x": [1.], "y": [2.], "frame": [42.]})
    figure = Figure()
    points = draw_frame_map(figure.subplots(), render(locs))
    assert points.norm(42.) == .5
    with pytest.raises(ValueError, match="frame column"):
        render(locs.drop(columns="frame"))
    with pytest.raises(ValueError, match="finite frame"):
        render(locs.iloc[:0])


def test_no_subsampling_across_chunks():
    count = 250_003
    locs = pd.DataFrame({"x": np.ones(count), "y": np.ones(count),
                         "frame": np.arange(count)})
    result = render(locs)
    assert result["n_rendered"] == count
    np.testing.assert_array_equal(result["frame_points"][:, 2], locs.frame)


@pytest.mark.parametrize("raw", [True, False])
def test_raw_and_corrected_workers_preserve_frames_and_use_selected_coordinates(raw):
    original = pd.DataFrame({"x": [1., 2.], "y": [3., 4.], "frame": [10, 20]})
    corrected = original.assign(x=original.x + 5)
    app = SimpleNamespace(loaded=SimpleNamespace(path=Path("data.hdf5"), locs=original, info=INFO),
                          corrected_locs=corrected, render_blur_method=variable("smooth"),
                          min_blur_width=variable(1.), render_viewport_nm=None,
                          raw_render_viewport_nm=None)
    worker = PaintAnalysisApp._render_raw_worker if raw else PaintAnalysisApp._render_current_corrected_worker
    with patch("paint_analysis_gui.render_picasso_map") as density:
        kind, result = worker(app, 1., color_mode="Frame", frame_colormap="viridis")
    density.assert_not_called()
    assert kind == ("raw_map" if raw else "map_only")
    assert result["frame_colormap"] == "viridis"
    np.testing.assert_array_equal(result["frame_points"][:, 0], (original if raw else corrected).x * 10)
    np.testing.assert_array_equal(result["frame_points"][:, 2], original.frame)


@pytest.mark.parametrize("raw", [True, False])
def test_dynamic_zoom_uses_frame_renderer_and_snapshots_colormap(raw):
    locs = pd.DataFrame({"x": [1., 90.], "y": [1., 90.], "frame": [0, 1000]})
    app = SimpleNamespace(
        dynamic_zoom_render=variable(True), dynamic_render_running=False,
        loaded=SimpleNamespace(path=Path("data.hdf5"), info=INFO, locs=locs),
        corrected_locs=locs, dynamic_render_request_id=4,
        active_notebook_tab=RAW_MAP_TAB if raw else CORRECTED_MAP_TAB,
        render_blur_method=variable("none"), min_blur_width=variable(0.),
        map_color_mode=variable("Frame"), frame_colormap=variable("plasma"), status=Mock(),
        _axis_canvas_for_tab=Mock(return_value=(Mock(), Mock())),
        _full_map_viewport_nm=Mock(return_value=(0., 1000., 0., 1000.)),
        _shared_map_viewport_nm=Mock(return_value=(0., 20., 0., 20.)),
        _dynamic_render_pixel_nm=Mock(return_value=1.), _run_worker=Mock(),
    )
    PaintAnalysisApp._start_dynamic_map_render(app)
    app.frame_colormap = variable("viridis")
    kind, result = app._run_worker.call_args.args[0]()
    assert kind == "dynamic_map"
    assert result["frame_limits"] == (0, 1000)
    assert result["n_rendered"] == 1
    assert result["frame_colormap"] == "plasma"
    assert result["dynamic_target_kind"] == ("raw_map" if raw else "map_only")


@pytest.mark.parametrize("raw", [True, False])
def test_plot_switches_modes_keeps_roi_and_exports_frame_colors(tmp_path, raw):
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    app = SimpleNamespace(
        loaded=SimpleNamespace(path=Path("data.hdf5")),
        map_color_mode=variable("Frame"), frame_colormap=variable("turbo"),
        raw_map_figure=figure, raw_map_axis=axis, raw_map_canvas=canvas,
        map_figure=figure, map_axis=axis, map_canvas=canvas,
        linked_map_axis=Figure().subplots(), filtered_map_axis=Figure().subplots(),
        raw_selector=None, selector=None, raw_map_colorbar=None, map_colorbar=None,
        raw_roi_patch=None, roi_patch=None, linked_roi_patch=None, filtered_roi_patch=None,
        raw_roi_highlight=None, roi_nm=(5., 25., 5., 25.), map_density_images={},
        map_frame_artists={},
        auto_density_contrast=FakeVariable(True), auto_density_multiplier=FakeVariable(2.),
        render_min_density=FakeVariable(999.), render_max_density=FakeVariable(1000.),
        correction_label="Test correction", notebook=Mock(), status=Mock(),
        _apply_shared_map_limits=Mock(),
    )
    for name in ("_remove_raw_map_colorbar", "_remove_map_colorbar", "_remove_raw_roi_highlight",
                 "_remove_roi_patch", "_draw_roi_patch", "_center_map_axis", "_add_fixed_colorbar",
                 "_enable_raw_roi_selector", "_enable_roi_selector", "_scale_map_density"):
        setattr(app, name, MethodType(getattr(PaintAnalysisApp, name), app))
    app._highlight_raw_roi_locs = Mock()
    plot = PaintAnalysisApp._plot_raw_map if raw else PaintAnalysisApp._plot_map
    result = render(pd.DataFrame({"x": [1., 2.], "y": [1., 2.], "frame": [0, 100]}))
    result["source_path"] = app.loaded.path
    plot(app, result)
    assert len(axis.images) == 1
    assert axis.images[0].get_clim() == (0, 100)
    assert_density_luminance(axis.images[0].get_array()[10, 10], np.asarray(.5))
    assert app.render_min_density.get() == 0.
    assert app.render_max_density.get() == 2.
    assert len(axis.patches) > 0
    assert "frame" in axis.get_title()
    colorbar = app.raw_map_colorbar if raw else app.map_colorbar
    assert "Acquisition frame" in colorbar.ax.get_ylabel()
    figure.savefig(tmp_path / "frames.png")
    assert (tmp_path / "frames.png").stat().st_size > 1000
    app.map_color_mode = variable("Density")
    density = dict(source_path=app.loaded.path, image=np.ones((2, 2)), extent=result["extent"],
                   n_rendered=2, disp_px_size_nm=1.)
    plot(app, density)
    assert not axis.collections
    assert (RAW_MAP_TAB if raw else CORRECTED_MAP_TAB) in app.map_density_images
    assert not app.map_frame_artists
    app.active_notebook_tab = RAW_MAP_TAB if raw else CORRECTED_MAP_TAB
    app._axis_canvas_for_tab = lambda tab: (axis, canvas)
    PaintAnalysisApp._refresh_active_map_density(app)
    np.testing.assert_allclose(axis.images[0].get_array(), .5)
    app.map_color_mode = variable("Frame")
    plot(app, result)
    assert (RAW_MAP_TAB if raw else CORRECTED_MAP_TAB) not in app.map_density_images
    # A completed density request from before the mode change cannot overwrite it.
    plot(app, density)
    assert len(axis.images) == 1
    assert axis.images[0].get_clim() == (0, 100)
    clear = (PaintAnalysisApp._clear_raw_map_before_render if raw
             else PaintAnalysisApp._clear_map_before_render)
    clear(app)
    assert not app.map_frame_artists
    assert not axis.collections


def test_frame_density_uses_render_pixel_grid_and_matches_viewport_edges():
    locs = pd.DataFrame({"x": [0., .01, .02, .1, 100.],
                         "y": [0., .01, .02, .1, 100.], "frame": [0, 1, 2, 3, 4]})
    fine = render(locs)
    assert fine["image"].shape == (1000, 1000)
    assert fine["image"][0, 0] == 2
    assert fine["image"][1, 1] == 1
    assert fine["n_rendered"] == 3
    coarse = render_frame_map(locs, INFO, 1000., "none", 0.)
    np.testing.assert_array_equal(coarse["image"], [[3]])
    np.testing.assert_allclose(coarse["frame_points"], fine["frame_points"])


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_frame_auto_density_refresh_changes_brightness_and_preserves_frame_legend(raw, empty):
    locs = pd.DataFrame({"x": [1., 1., 2.], "y": [1., 1., 2.], "frame": [0, 50, 100]})
    result = render(locs, (500., 600., 500., 600.) if empty else None)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    tab = RAW_MAP_TAB if raw else CORRECTED_MAP_TAB
    app = SimpleNamespace(
        active_notebook_tab=tab, map_density_images={},
        auto_density_contrast=FakeVariable(True), auto_density_multiplier=FakeVariable(1.),
        render_min_density=FakeVariable(999.), render_max_density=FakeVariable(1000.),
        status=Mock(), _axis_canvas_for_tab=lambda index: (axis, canvas),
    )
    app._scale_map_density = MethodType(PaintAnalysisApp._scale_map_density, app)
    density, colors = result["image"], result["frame_rgb"]
    opacity, _ = app._scale_map_density(density)
    artist = draw_frame_map(axis, result, opacity)
    app.map_frame_artists = {tab: (artist, density, colors)}
    colorbar = figure.colorbar(artist, ax=axis, label="Acquisition frame (early → late)")
    canvas.draw()
    original_colors = artist.get_array().copy()
    original_limits = artist.get_clim()
    original_max = app.render_max_density.get()
    app.auto_density_multiplier.set(2.)
    PaintAnalysisApp._refresh_active_map_density(app)
    assert app.render_max_density.get() == original_max * 2

    np.testing.assert_array_equal(result["frame_rgb"], colors)
    assert artist.get_clim() == original_limits
    assert colorbar.ax.get_ylabel() == "Acquisition frame (early → late)"
    if not empty:
        assert_density_luminance(artist.get_array(), np.clip(density / (original_max * 2), 0, 1))
        assert np.any(luminance(artist.get_array()) < luminance(original_colors))
    # Manual limits use the same counts, and switching back restores auto limits.
    app.auto_density_contrast.set(False)
    app.render_min_density.set(1.)
    app.render_max_density.set(3.)
    PaintAnalysisApp._refresh_active_map_density(app)
    if not empty:
        assert_density_luminance(artist.get_array()[10, 10], np.asarray(.5))
        np.testing.assert_array_equal(artist.get_array()[20, 20], [0, 0, 0])
    app.auto_density_contrast.set(True)
    PaintAnalysisApp._refresh_active_map_density(app)
    assert app.render_min_density.get() == 0.
    assert app.render_max_density.get() == original_max * 2


@pytest.mark.parametrize("raw", [True, False])
def test_frame_mode_obeys_same_render_size_guard_as_density(raw):
    app = SimpleNamespace(
        loaded=object(), corrected_locs=object(), raw_map_axis=object(), map_axis=object(),
        map_color_mode=variable("Frame"), frame_colormap=variable("viridis"),
        _cancel_dynamic_render_for_manual_request=Mock(),
        _shared_map_viewport_nm=Mock(return_value=(0., 10000., 0., 10000.)),
        _render_pixel_nm_for_request=Mock(return_value=1.),
        _estimate_render_shape=Mock(return_value=(10000, 10000, 100_000_000)),
        _run_worker=Mock(), status=Mock(),
    )
    with patch("paint_analysis_gui.messagebox.showwarning") as warning:
        (PaintAnalysisApp.show_raw_map if raw else PaintAnalysisApp.show_current_map)(app)
    warning.assert_called_once()
    app._run_worker.assert_not_called()
