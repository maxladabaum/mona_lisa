from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import paint_analysis_gui as gui


def plot_app(trace):
    figure = Figure()
    return SimpleNamespace(
        loaded=SimpleNamespace(path=Path("localizations.csv"), info=[{"Pixelsize": 130.}]),
        drift=trace, correction_label="Picasso AIM", drift_axis=figure.add_subplot(111),
        drift_canvas=FigureCanvasAgg(figure), drift_toolbar=Mock(), drift_plot_summary=Mock(),
    )


@pytest.mark.parametrize("explicit_frame", [False, True])
def test_plot_preserves_frames_offsets_sign_and_converts_camera_pixels(explicit_frame):
    trace = pd.DataFrame({"x": [2., .5, -1.], "y": [-3., 0., 1.]}, index=[20, 0, 10])
    if explicit_frame:
        trace["frame"] = [120, 100, 110]
    before = trace.copy(deep=True)
    app = plot_app(trace)
    gui.PaintAnalysisApp._plot_drift(app)
    x_line, y_line = app.drift_axis.lines
    np.testing.assert_array_equal(x_line.get_xdata(), [100, 110, 120] if explicit_frame else [0, 10, 20])
    np.testing.assert_allclose(x_line.get_ydata(), [65, -130, 260])
    np.testing.assert_allclose(y_line.get_ydata(), [0, 130, -390])
    assert app.drift_axis.get_xlabel() == "Frame"
    assert app.drift_axis.get_ylabel() == "Drift (nm)"
    assert [text.get_text() for text in app.drift_axis.get_legend().get_texts()] == ["x drift", "y drift"]
    assert "Picasso AIM" in app.drift_plot_summary.set.call_args.args[0]
    pd.testing.assert_frame_equal(trace, before)


def test_rerun_replaces_lines_and_missing_trace_clears_plot():
    app = plot_app(pd.DataFrame({"x": [1., 2.], "y": [-1., -2.]}))
    gui.PaintAnalysisApp._plot_drift(app)
    app.drift = pd.DataFrame({"x": [3., 4., 5.], "y": [0., 1., 2.]})
    gui.PaintAnalysisApp._plot_drift(app)
    assert len(app.drift_axis.lines) == 2
    np.testing.assert_allclose(app.drift_axis.lines[0].get_ydata(), [390, 520, 650])
    app.drift = None
    gui.PaintAnalysisApp._plot_drift(app)
    assert len(app.drift_axis.lines) == 0
    assert app.drift_axis.get_legend() is None
    assert "Apply RCC" in app.drift_axis.texts[0].get_text()


def test_gui_correction_and_new_file_refresh_drift_plot(monkeypatch, tmp_path):
    import tkinter as tk
    from tkinter import ttk
    monkeypatch.setenv("PAINT_ANALYSIS_DISABLE_DEVELOPMENT_CACHE", "1")
    previous_root = tk._default_root
    app = gui.PaintAnalysisApp()
    app.withdraw()
    errors = []
    monkeypatch.setattr(gui, "show_analysis_error", lambda *args, **kwargs: errors.append(args))
    app.show_current_map = Mock()
    app.show_raw_map = Mock()
    raw = pd.DataFrame({"frame": [0, 1, 2], "x": [10., 11., 12.], "y": [20., 21., 22.]})
    loaded = gui.LoadedData(Path("test_locs.csv"), raw,
                           [{"Frames": 3, "Width": 64, "Height": 64, "Pixelsize": 100.}], {})
    trace = pd.DataFrame({"x": [1., 2., 3.], "y": [-1., -2., -3.]})
    try:
        assert len(app.notebook.tabs()) == 7
        assert app.notebook.tab(gui.ORIGAMI_TAB, "text") == "Classification"
        app._after_load(loaded, render_raw=False)

        def descendants(parent):
            for child in parent.winfo_children():
                yield child
                yield from descendants(child)

        button = next(widget for widget in descendants(app)
                      if isinstance(widget, ttk.Button) and widget.cget("text") == "Show Drift Plot")
        apply_button = next(widget for widget in descendants(app)
                            if isinstance(widget, ttk.Button) and widget.cget("text") == "Apply Drift Correction")
        assert button.master is apply_button.master
        assert int(button.grid_info()["row"]) == int(apply_button.grid_info()["row"]) + 1
        info_prompt = Mock()
        monkeypatch.setattr(gui.messagebox, "showinfo", info_prompt)
        button.invoke()
        info_prompt.assert_called_once()
        assert "drift_plot_window" not in app.__dict__
        for label in ("Picasso RCC", "Picasso AIM; estimated from filtered localizations", "Drift file: drift.csv"):
            app.worker_queue.put(("result", ("correction", {
                "source_path": loaded.path, "locs": raw.copy(), "drift": trace, "label": label,
            })))
            app._poll_worker()
            assert not errors
            if "drift_plot_window" not in app.__dict__:
                button.invoke()
            np.testing.assert_allclose(app.drift_axis.lines[0].get_ydata(), [100, 200, 300])
            assert label in app.drift_plot_summary.get()

        window = app.drift_plot_window
        button.invoke()
        assert app.drift_plot_window is window
        app._close_drift_plot()
        assert not window.winfo_exists()
        button.invoke()
        assert app.drift_plot_window is not window
        app.worker_queue.put(("result", ("correction", {
            "source_path": loaded.path, "locs": raw.copy(), "drift": None, "label": "No drift correction",
        })))
        app._poll_worker()
        assert len(app.drift_axis.lines) == 0
        from session_cache import TransientArrayCache, track_mapped_array
        owner = TransientArrayCache(tmp_path / 'scratch')
        directory = owner.directory
        old_points = track_mapped_array(np.memmap(directory / 'old.bin', mode='w+', dtype=float, shape=(10, 2)))
        app.origami_staged_candidates = (old_points,)
        app.origami_coarse_preview = SimpleNamespace(regions=old_points)
        app._origami_saved_classifications = {'old': old_points}
        app._tiled_control = {'run': {'source': old_points}}
        del owner, old_points
        app._after_load(loaded, render_raw=False)
        assert len(app.drift_axis.lines) == 0
        assert not directory.exists()
    finally:
        app.destroy()
        tk._default_root = previous_root
