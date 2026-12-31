import queue
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import paint_analysis_gui as gui


def progress_app():
    app = SimpleNamespace(
        temporal_request_id=3, temporal_running=True,
        temporal_progress_bar=Mock(), temporal_progress_text=Mock(), temporal_plot_button=Mock(),
        worker_queue=queue.Queue(), status=Mock(), after=Mock(), _poll_worker=Mock(),
    )
    app._update_temporal_progress = MethodType(gui.PaintAnalysisApp._update_temporal_progress, app)
    return app


def test_preparation_displays_percentages_through_completion():
    app = progress_app()
    app._update_temporal_progress(3, 0., "Preparing localizations…")
    app.temporal_progress_bar.configure.assert_called_with(value=0.)
    app.temporal_progress_text.set.assert_called_with("0% — Preparing localizations…")
    app._update_temporal_progress(3, 10., "Preparation 50%: Selecting localizations: 500/1,000 rows")
    app.temporal_progress_bar.configure.assert_called_with(value=10.)
    app.temporal_progress_bar.start.assert_not_called()
    app._update_temporal_progress(3, 45., "Computing windows: 45/100 windows")
    app.temporal_progress_bar.configure.assert_called_with(value=45.)
    assert app._temporal_progress_mode == "determinate"
    app.temporal_progress_text.set.assert_called_with("45% — Computing windows: 45/100 windows")
    app._update_temporal_progress(3, 100., "Plot ready", finished=True)
    assert not app.temporal_running
    app.temporal_plot_button.state.assert_called_once_with(["!disabled"])


def test_queue_routes_progress_and_ignores_old_requests():
    app = progress_app()
    app.worker_queue.put(("temporal_progress", dict(request_id=2, percent=None, message="Old error", finished=True)))
    gui.PaintAnalysisApp._poll_worker(app)
    app.temporal_progress_text.set.assert_not_called()
    assert app.temporal_running
    app.worker_queue.put(("temporal_progress", dict(request_id=3, percent=50., message="Half done")))
    gui.PaintAnalysisApp._poll_worker(app)
    app.temporal_progress_text.set.assert_called_once_with("50% — Half done")


def test_worker_error_stops_animation_and_allows_retry():
    app = progress_app()
    app._temporal_metric_worker = Mock(side_effect=ValueError("Invalid frame range"))
    app._update_temporal_progress(3, None, "Preparing")
    with pytest.raises(ValueError, match="Invalid frame range"):
        gui.PaintAnalysisApp._temporal_plot_task(app, {"request_id": 3})
    gui.PaintAnalysisApp._poll_worker(app)
    app.temporal_progress_text.set.assert_called_with("Plot stopped: Invalid frame range")
    assert app._temporal_progress_mode == "determinate"
    assert not app.temporal_running
    app.temporal_plot_button.state.assert_called_with(["!disabled"])


@pytest.mark.parametrize("drawing_error", [False, True])
def test_completion_waits_for_plot_drawing_and_cleans_up_on_drawing_error(monkeypatch, drawing_error):
    app = progress_app()
    app._report_completed_analysis_save = Mock()
    app._show_error_indicator = Mock()
    monkeypatch.setattr(gui, "show_analysis_error", Mock())

    def draw(result):
        assert app.temporal_running
        if drawing_error:
            raise ValueError("Cannot draw")

    app._plot_temporal_metric = draw
    app.status.get.return_value = "Plotted 5 temporal windows."
    app.worker_queue.put(("result", ("temporal", {"request_id": 3})))
    gui.PaintAnalysisApp._poll_worker(app)
    assert not app.temporal_running
    app.temporal_plot_button.state.assert_called_with(["!disabled"])
    app.temporal_progress_text.set.assert_called_with(
        "Plot could not be drawn." if drawing_error else "100% — Plotted 5 temporal windows.")


def test_duplicate_plot_click_does_not_launch_more_work():
    app = progress_app()
    app._run_worker = Mock()
    gui.PaintAnalysisApp.plot_temporal_metric(app)
    app._run_worker.assert_not_called()


@pytest.mark.parametrize("linked,cached,empty", [(False, False, False), (True, False, False),
                                                (True, True, False), (False, False, True)])
def test_metric_progress_covers_preparation_linking_and_windows_without_changing_results(monkeypatch, linked, cached, empty):
    raw = pd.DataFrame({"frame": [3, 0, 2, 1], "x": [1.] * 4, "y": [2.] * 4})
    if empty:
        raw = raw.iloc[:0]
    app = SimpleNamespace(
        loaded=SimpleNamespace(info=[{"Pixelsize": 100.}]), corrected_locs=raw, roi_nm=None,
        worker_queue=queue.Queue(), _worker_status=Mock(),
        _link_source_locs=lambda: raw, _link_source_label=lambda: "corrected",
        _cached_linked_events_for_scope=lambda *args, selection_callback: (
            selection_callback(raw, None) if cached else None, "cached events"),
        _parse_frame_range=lambda *args: (None, None), linking_source=Mock(get=lambda: "Corrected map"),
        _filter_locs_by_frame_range=lambda locs, *args: locs,
        _frame_range_text=lambda *args: "", exposure_ms=Mock(get=lambda: 100.),
        link_radius_nm=Mock(get=lambda: 100.), max_gap_frames=Mock(get=lambda: 1),
    )
    app._temporal_series_for_locs = MethodType(gui.PaintAnalysisApp._temporal_series_for_locs, app)

    def link(locs, *args, progress_callback):
        progress_callback(2, 4)
        progress_callback(4, 4)
        return locs

    monkeypatch.setattr(gui, "linked_events_dataframe", link)
    kind, result = gui.PaintAnalysisApp._temporal_metric_worker(app, dict(
        request_id=3, mode="localizations_per_frame", stat="mean", window=2, step=2,
        frame_start="", frame_end="", use_linked=linked, use_roi=False,
    ))
    assert kind == "temporal"
    updates = list(app.worker_queue.queue)
    assert all(kind == "temporal_progress" and payload["request_id"] == 3 for kind, payload in updates)
    assert updates[0][1]["percent"] == 0.
    assert all(payload["percent"] is not None for _, payload in updates)
    percentages = [payload["percent"] for _, payload in updates if payload["percent"] is not None]
    assert percentages == sorted(percentages)
    assert percentages[-1] == 99.  # 100% belongs to the UI after drawing.
    if empty:
        assert result["frames"].size == 0
    else:
        np.testing.assert_array_equal(result["frames"], [.5, 2.5])
        np.testing.assert_array_equal(result["values"], [2., 2.])
        assert any("2/2 windows" in payload["message"] for _, payload in updates)
        if linked:
            np.testing.assert_array_equal(result["comparison"]["values"], [2., 2.])
            assert any("unlinked comparison" in payload["message"] for _, payload in updates)
        if linked and not cached:
            assert any("Building linked events: 2/4" == payload["message"] for _, payload in updates)
