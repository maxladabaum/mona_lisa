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


INFO = [{"Pixelsize": 10., "Width": 100, "Height": 100}]


def variable(value):
    return SimpleNamespace(get=lambda: value)


def render(locs, viewport=None):
    return render_frame_map(locs, INFO, 1., "smooth", 1., viewport)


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
    np.testing.assert_array_equal(points.get_array(), [0, 100, 200])
    assert len(points.get_offsets()) == 3
    assert not np.array_equal(points.get_facecolors()[0], points.get_facecolors()[1])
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
        correction_label="Test correction", notebook=Mock(), status=Mock(),
        _apply_shared_map_limits=Mock(), _scale_map_density=lambda im: (im, (0., 1.)),
    )
    for name in ("_remove_raw_map_colorbar", "_remove_map_colorbar", "_remove_raw_roi_highlight",
                 "_remove_roi_patch", "_draw_roi_patch", "_center_map_axis", "_add_fixed_colorbar",
                 "_enable_raw_roi_selector", "_enable_roi_selector"):
        setattr(app, name, MethodType(getattr(PaintAnalysisApp, name), app))
    app._highlight_raw_roi_locs = Mock()
    plot = PaintAnalysisApp._plot_raw_map if raw else PaintAnalysisApp._plot_map
    result = render(pd.DataFrame({"x": [1., 2.], "y": [1., 2.], "frame": [0, 100]}))
    result["source_path"] = app.loaded.path
    plot(app, result)
    assert axis.collections[0].get_array().tolist() == [0, 100]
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
    app.map_color_mode = variable("Frame")
    plot(app, result)
    assert (RAW_MAP_TAB if raw else CORRECTED_MAP_TAB) not in app.map_density_images
    # A completed density request from before the mode change cannot overwrite it.
    plot(app, density)
    assert len(axis.collections) == 1
