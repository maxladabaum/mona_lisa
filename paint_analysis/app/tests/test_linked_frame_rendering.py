from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from paint_analysis_gui import PaintAnalysisApp, LINKED_MAP_TAB, linked_events_dataframe, histogram_density_limits
from test_density_contrast import FakeVariable
from test_frame_brightness import assert_density_luminance


INFO = [{"Pixelsize": 10., "Width": 12, "Height": 12}]


def linked_app(source="Corrected map", blur="smooth"):
    locs = pd.DataFrame({"frame": [0, 1, 100, 101, 1000],
                         "x": [1., 1.05, 5., 5.08, 9.], "y": [1., 1., 5., 5., 9.],
                         "lpx": [.2] * 5, "lpy": [.3] * 5})
    if source == "Corrected map":
        locs.x += 1
    linked = linked_events_dataframe(locs, 100., 10., 3., 1)
    return SimpleNamespace(
        loaded=SimpleNamespace(path=Path("linked.csv"), info=INFO, locs=locs),
        corrected_locs=locs, linked_locs=linked, linked_source_count=len(locs),
        linked_source_name=source, linked_roi_nm=None,
        render_blur_method=FakeVariable(blur), min_blur_width=FakeVariable(.1),
        render_viewport_nm=None, _worker_status=Mock(),
    )


@pytest.mark.parametrize("source", ["Raw map", "Corrected map"])
@pytest.mark.parametrize("blur", ["none", "smooth", "convolve", "gaussian", "gaussian_iso"])
def test_linked_frame_worker_uses_event_start_and_same_density_kernels(source, blur):
    app = linked_app(source, blur)
    before = app.linked_locs.copy(deep=True)
    kind, frame = PaintAnalysisApp._link_color_worker(app, 1., color_mode="Frame", frame_colormap="viridis")
    _, density = PaintAnalysisApp._link_color_worker(app, 1.)
    assert kind == "link_map"
    assert frame["linked_count"] == frame["n_rendered"] == 3
    assert frame["source_count"] == 5
    assert frame["link_source"] == source
    assert frame["frame_limits"] == (0, 1000)
    np.testing.assert_array_equal(frame["frame_points"][:, 2], [0, 100, 1000])
    np.testing.assert_allclose(frame["frame_points"][:, :2], app.linked_locs[["x", "y"]] * 10)
    np.testing.assert_array_equal(frame["image"], density["image"])
    assert histogram_density_limits(frame["image"]) == histogram_density_limits(density["image"])
    if blur == "none":
        assert frame["image"].sum() == 3  # one contribution per event, not per original localization
    pd.testing.assert_frame_equal(app.linked_locs, before)


def test_linked_dynamic_zoom_keeps_global_start_frame_scale_and_snapshots_colormap():
    app = linked_app()
    app.dynamic_zoom_render = FakeVariable(True)
    app.dynamic_render_running = False
    app.dynamic_render_request_id = 2
    app.active_notebook_tab = LINKED_MAP_TAB
    app.map_color_mode = FakeVariable("Frame")
    app.frame_colormap = FakeVariable("viridis")
    app.status = Mock()
    app._axis_canvas_for_tab = Mock(return_value=(Mock(), Mock()))
    app._full_map_viewport_nm = Mock(return_value=(0., 120., 0., 120.))
    app._shared_map_viewport_nm = Mock(return_value=(0., 70., 0., 70.))
    app._dynamic_render_pixel_nm = Mock(return_value=1.)
    app._run_worker = Mock()
    PaintAnalysisApp._start_dynamic_map_render(app)
    app.frame_colormap.set("plasma")
    kind, result = app._run_worker.call_args.args[0]()
    assert kind == "dynamic_map"
    assert result["dynamic_target_kind"] == "link_map"
    assert result["frame_colormap"] == "viridis"
    assert result["frame_limits"] == (0, 1000)
    assert result["linked_count"] == 3 and result["n_rendered"] == 2


@pytest.mark.parametrize("too_large,stale", [(False, False), (True, False), (False, True)])
def test_linked_color_control_renders_snapshot_and_honors_guards(too_large, stale):
    app = linked_app()
    app.linked_params = "old" if stale else "current"
    app._current_linked_params = Mock(return_value="current")
    app._current_notebook_tab_index = Mock(return_value=LINKED_MAP_TAB)
    app._cancel_dynamic_render_for_manual_request = Mock()
    app._shared_map_viewport_nm = Mock(return_value=(0., 70., 0., 70.))
    app._render_pixel_nm_for_request = Mock(return_value=1.)
    app._estimate_render_shape = Mock(return_value=(10000, 10000, 100_000_000) if too_large else (70, 70, 4900))
    app.linked_map_axis = Mock()
    app.map_color_mode = FakeVariable("Frame")
    app.frame_colormap = FakeVariable("viridis")
    app._link_color_worker = Mock()
    app._run_worker = Mock()
    app.status = Mock()
    app.color_by_links = MethodType(PaintAnalysisApp.color_by_links, app)
    with patch("paint_analysis_gui.messagebox.showwarning") as warning, patch("paint_analysis_gui.messagebox.showinfo") as info:
        PaintAnalysisApp._on_map_color_changed(app)
    if too_large or stale:
        app._run_worker.assert_not_called()
        assert warning.called == too_large
        assert info.called == stale
    else:
        app.map_color_mode.set("Density")
        app.frame_colormap.set("plasma")
        app._run_worker.call_args.args[0]()
        app._link_color_worker.assert_called_once_with(1., color_mode="Frame", frame_colormap="viridis")


def test_linked_plot_density_controls_roi_mode_switches_and_exports(tmp_path):
    app = linked_app()
    _, frame = PaintAnalysisApp._link_color_worker(app, 1., color_mode="Frame", frame_colormap="viridis")
    _, density = PaintAnalysisApp._link_color_worker(app, 1.)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    for key, value in dict(
        linked_map_axis=axis, linked_map_canvas=canvas, linked_map_figure=figure,
        raw_map_axis=Figure().subplots(), map_axis=Figure().subplots(), filtered_map_axis=Figure().subplots(),
        map_color_mode=FakeVariable("Frame"), frame_colormap=FakeVariable("viridis"),
        linked_map_colorbar=None, linked_selector=None, roi_nm=(5., 65., 5., 65.),
        raw_roi_patch=None, roi_patch=None, linked_roi_patch=None, filtered_roi_patch=None,
        map_density_images={}, map_frame_artists={}, active_notebook_tab=LINKED_MAP_TAB,
        auto_density_contrast=FakeVariable(True), auto_density_multiplier=FakeVariable(1.),
        render_min_density=FakeVariable(0.), render_max_density=FakeVariable(0.),
        correction_label="Test drift correction", notebook=Mock(), status=Mock(),
        _apply_shared_map_limits=Mock(), _axis_canvas_for_tab=Mock(return_value=(axis, canvas)),
    ).items():
        setattr(app, key, value)
    for name in ("_remove_linked_map_colorbar", "_center_map_axis", "_add_fixed_colorbar",
                 "_draw_roi_patch", "_remove_roi_patch", "_enable_linked_roi_selector", "_scale_map_density"):
        setattr(app, name, MethodType(getattr(PaintAnalysisApp, name), app))
    PaintAnalysisApp._plot_link_map(app, frame)
    assert "start frame" in axis.get_title()
    assert "Event start frame" in app.linked_map_colorbar.ax.get_ylabel()
    assert app.linked_roi_patch in axis.patches
    artist = axis.images[0]
    pixels = artist.get_array().copy()
    limits = artist.get_clim()
    density_max = app.render_max_density.get()
    app.auto_density_multiplier.set(2.)
    PaintAnalysisApp._refresh_active_map_density(app)
    assert app.render_max_density.get() == density_max * 2
    assert_density_luminance(artist.get_array(), np.clip(frame["image"] / (2 * density_max), 0, 1))
    assert np.any(artist.get_array() < pixels)
    assert artist.get_clim() == limits == (0, 1000)
    assert "Event start frame" in app.linked_map_colorbar.ax.get_ylabel()
    app.auto_density_contrast.set(False)
    app.render_min_density.set(0.)
    app.render_max_density.set(frame["image"].max() * 4)
    PaintAnalysisApp._refresh_active_map_density(app)
    assert_density_luminance(artist.get_array(), frame["image"] / app.render_max_density.get())
    for suffix in ("png", "pdf"):
        path = tmp_path / f"linked.{suffix}"
        figure.savefig(path)
        assert path.stat().st_size > 1000
    # Stale workers cannot replace the selected mode or colormap.
    PaintAnalysisApp._plot_link_map(app, density)
    assert axis.images[0] is artist
    app.frame_colormap.set("plasma")
    PaintAnalysisApp._plot_link_map(app, frame)
    assert axis.images[0] is artist
    app.map_color_mode.set("Density")
    PaintAnalysisApp._plot_link_map(app, density)
    assert LINKED_MAP_TAB not in app.map_frame_artists
    assert LINKED_MAP_TAB in app.map_density_images
    assert "events/render px" in app.linked_map_colorbar.ax.get_ylabel()
    app.map_color_mode.set("Frame")
    app.frame_colormap.set("viridis")
    PaintAnalysisApp._plot_link_map(app, frame)
    assert LINKED_MAP_TAB in app.map_frame_artists
    assert LINKED_MAP_TAB not in app.map_density_images
