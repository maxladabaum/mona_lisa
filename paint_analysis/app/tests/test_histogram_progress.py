import queue
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import paint_analysis_gui as gui


@pytest.mark.parametrize("mode,values,bin_size", [
    ("photons", np.array([0., 1., 2., 3., 4., 5., 6., 7.]), None),
    ("photons", np.array([0., 1., 2., 3., 4., 5., 6., 7.]), 2.),
    ("photons", np.full(8, 3.), None),
    ("photons", np.full(8, 3.), 2.),
    ("lpx_nm", np.r_[np.linspace(10., 20., 100), 10000.], None),
    ("lpx_nm", np.r_[np.linspace(10., 20., 100), 10000.], 2.),
])
def test_background_binning_matches_previous_histogram_and_statistics(mode, values, bin_size):
    progress = []
    data = gui.prepare_histogram_plot(values, mode, bin_size, lambda *args: progress.append(args), chunk_rows=3)
    plot_values = values
    display_range = gui.robust_precision_display_range(values) if mode == "lpx_nm" else None
    if display_range:
        plot_values = values[(values >= display_range[0]) & (values <= display_range[1])]
    bins = gui.fixed_width_histogram_bins(plot_values, bin_size) if bin_size else gui.automatic_histogram_bins(plot_values)
    counts, edges = np.histogram(plot_values, bins=bins, range=display_range if bin_size is None else None)
    np.testing.assert_array_equal(data["counts"], counts)
    np.testing.assert_array_equal(data["edges"], edges)
    assert data["median"] == np.median(plot_values)
    assert data["mean"] == np.mean(plot_values)
    assert (data["xlim"], data["ylim"]) == gui.histogram_axis_limits_for_values(plot_values, counts, edges, mode)
    percentages = [percent for percent, _ in progress]
    assert percentages == sorted(percentages)
    assert any(70 < p < 95 for p in percentages)
    assert any(f"{len(plot_values):,}/{len(plot_values):,}" in message for _, message in progress)


def progress_app():
    app = SimpleNamespace(hist_request_id=3, hist_running=True, hist_plot_button=Mock(),
                          hist_progress_text=Mock(), hist_progress_bar=Mock(), worker_queue=queue.Queue(),
                          status=Mock(), after=Mock(), _poll_worker=Mock())
    app._update_hist_progress = MethodType(gui.PaintAnalysisApp._update_hist_progress, app)
    return app


def test_progress_queue_ignores_superseded_request_and_displays_percent():
    app = progress_app()
    app.worker_queue.put(("hist_progress", dict(request_id=2, percent=None, message="Old error", finished=True)))
    gui.PaintAnalysisApp._poll_worker(app)
    assert app.hist_running
    app.hist_progress_text.set.assert_not_called()
    app.worker_queue.put(("hist_progress", dict(request_id=3, percent=20., message="Selecting rows: 500/1,000")))
    gui.PaintAnalysisApp._poll_worker(app)
    app.hist_progress_text.set.assert_called_with("20% — Selecting rows: 500/1,000")
    app.hist_progress_bar.configure.assert_called_with(value=20.)


def test_worker_error_restores_plot_button():
    app = progress_app()
    app._histogram_worker = Mock(side_effect=ValueError("Invalid frames"))
    with pytest.raises(ValueError, match="Invalid frames"):
        gui.PaintAnalysisApp._histogram_task(app, dict(request_id=3))
    gui.PaintAnalysisApp._poll_worker(app)
    assert not app.hist_running
    app.hist_plot_button.state.assert_called_with(["!disabled"])
    app.hist_progress_text.set.assert_called_with("Histogram stopped: Invalid frames")


@pytest.mark.parametrize("fails", [False, True])
def test_completion_waits_for_drawing_and_handles_drawing_failure(monkeypatch, fails):
    app = progress_app()
    app._report_completed_analysis_save = Mock()
    app._show_error_indicator = Mock()
    monkeypatch.setattr(gui, "show_analysis_error", Mock())

    def draw(result):
        assert app.hist_running
        if fails:
            raise ValueError("Drawing failed")

    app._plot_histogram = draw
    app.status.get.return_value = "Plotted 10 values"
    app.worker_queue.put(("result", ("hist", dict(request_id=3))))
    gui.PaintAnalysisApp._poll_worker(app)
    assert not app.hist_running
    app.hist_progress_text.set.assert_called_with("Histogram could not be drawn." if fails else "100% — Plotted 10 values")


def worker_app(raw, scope="Entire image"):
    app = SimpleNamespace(
        loaded=SimpleNamespace(locs=raw, info=[{"Pixelsize": 100.}]), corrected_locs=raw,
        hist_filter_scope=Mock(get=lambda: scope), hist_frame_start=Mock(get=lambda: ""),
        hist_frame_end=Mock(get=lambda: ""), hist_mode=Mock(get=lambda: "photons"), roi_nm=None,
        exposure_ms=Mock(get=lambda: 100.), link_radius_nm=Mock(get=lambda: 100.),
        max_gap_frames=Mock(get=lambda: 1), linking_source=Mock(get=lambda: "Corrected map"),
        worker_queue=queue.Queue(), linked_locs=None,
    )
    for name in ("_parse_frame_range", "_frame_range_text", "_histogram_scope_text", "_histogram_scope_locs",
                 "_histogram_linked_event_locs", "_cached_linked_events_for_scope"):
        setattr(app, name, MethodType(getattr(gui.PaintAnalysisApp, name), app))
    return app


@pytest.mark.parametrize("mode", ["photons", "frame_gap", "localizations_per_frame"])
@pytest.mark.parametrize("empty", [False, True])
def test_worker_keeps_values_indices_and_counts_and_reports_all_stages(mode, empty):
    raw = pd.DataFrame({"frame": [0, 2, 2, 4], "x": [1.] * 4, "y": [2.] * 4,
                        "photons": [1., np.nan, 3., 7.]}, index=[10, 20, 30, 40])
    if empty:
        raw = raw.iloc[:0]
    before = raw.copy(deep=True)
    app = worker_app(raw)
    kind, result = gui.PaintAnalysisApp._histogram_worker(app, dict(request_id=3, mode=mode, bin_size=None))
    assert kind == "hist"
    if mode == "frame_gap":
        np.testing.assert_array_equal(result["values"], [] if empty else [2., 2.])
    else:
        series, _ = gui.localization_series_for_mode(raw, mode, 100., 100., 100., 1)
        finite = np.isfinite(series)
        np.testing.assert_array_equal(result["values"], series[finite])
        pd.testing.assert_index_equal(result["indices"], series.index[finite])
    if empty:
        assert result["plot_data"] is None
    else:
        assert result["plot_data"]["counts"].sum() == len(result["values"])
    updates = list(app.worker_queue.queue)
    percentages = [payload["percent"] for kind, payload in updates]
    assert percentages == sorted(percentages)
    assert percentages[0] == 0. and percentages[-1] == 99.
    assert any("Preparation 100%" in payload["message"] for _, payload in updates)
    pd.testing.assert_frame_equal(raw, before)


def test_linked_histogram_reports_event_building(monkeypatch):
    raw = pd.DataFrame({"frame": [0, 1], "x": [1., 1.], "y": [2., 2.]})
    app = worker_app(raw, "Linked events entire image")

    def link(locs, *args, progress_callback):
        assert locs is raw
        progress_callback(1, 2)
        progress_callback(2, 2)
        return locs.assign(event_locs=2)

    monkeypatch.setattr(gui, "linked_events_dataframe", link)
    _, result = gui.PaintAnalysisApp._histogram_worker(app, dict(request_id=3, mode="event_locs", bin_size=None))
    assert result["values"].tolist() == [2., 2.]
    assert any(payload["message"] == "Building linked events: 1/2" for _, payload in app.worker_queue.queue)


def test_drawing_uses_worker_counts_without_recalculating_histogram(monkeypatch):
    values = np.array([1., 2., 3., 4.])
    data = gui.prepare_histogram_plot(values, "photons", 1., lambda *args: None)
    figure = Figure()
    app = SimpleNamespace(hist_figure=figure, hist_canvas=FigureCanvasAgg(figure), status=Mock(), notebook=Mock(),
                          _draw_hist_filter_lines=Mock(), _connect_hist_filter_events=Mock(), _update_filter_bounds_label=Mock())
    monkeypatch.setattr(np, "histogram", Mock(side_effect=AssertionError("Histogram calculated on UI thread")))
    gui.PaintAnalysisApp._plot_histogram(app, dict(values=values, indices=pd.Index([1, 2, 3, 4]), mode="photons",
                                                plot_data=data, xlabel="Photons", title="Histogram", selected_count=4,
                                                scope_text="entire image"))
    np.testing.assert_array_equal([patch.get_height() for patch in app.hist_axis.patches], data["counts"])
    app.notebook.select.assert_called_with(gui.HISTOGRAM_TAB)


def test_duplicate_click_does_not_start_another_histogram():
    app = progress_app()
    app._run_worker = Mock()
    gui.PaintAnalysisApp.plot_roi_histogram(app)
    app._run_worker.assert_not_called()
