from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import paint_analysis_gui as gui


INFO = [{"Frames": 80, "Pixelsize": 100., "Width": 128, "Height": 128}]
ROI = (1000., 2000., 1000., 2000.)


def settings():
    return gui.drift_cache_settings("aim", 20, 20., 60., 0., None)


def loaded_data(path=Path("source.hdf5")):
    return gui.LoadedData(path=path, info=INFO, metadata={}, locs=pd.DataFrame({
        "frame": np.array([79, 2, 22, 42, 62, 0], dtype=np.uint32),
        "x": np.array([80, 10, 12, 18, 20, 80], dtype=np.float32),
        "y": np.array([80, 20, 18, 12, 10, 80], dtype=np.float32),
        "photons": np.arange(6, dtype=np.int32),
    }, index=pd.Index([10, 20, 30, 40, 50, 60], name="loc")))


@pytest.mark.parametrize("chunk_rows", [1, 4, 100])
def test_roi_selection_is_inclusive_handles_reversed_bounds_and_keeps_row_identity(chunk_rows):
    raw = loaded_data().locs
    progress = []
    result = gui.roi_drift_selection(raw, (2000, 1000, 2000, 1000), 100,
                                    chunk_rows=chunk_rows, progress_callback=progress.append)
    pd.testing.assert_index_equal(result, raw.index[1:5])
    assert "100%" in progress[-1]


@pytest.mark.parametrize("roi", [(0, 0, 1, 2), (0, np.nan, 1, 2)])
def test_invalid_roi_is_rejected(roi):
    with pytest.raises(ValueError, match="ROI"):
        gui.roi_drift_selection(loaded_data().locs, roi, 100.)


def test_roi_estimation_setup_does_not_copy_full_coordinate_columns(monkeypatch):
    import tracemalloc

    count = 1_000_003
    raw = pd.DataFrame({"frame": np.arange(count, dtype=np.uint32) % 80,
                        "x": np.full(count, 100., dtype=np.float32),
                        "y": np.full(count, 100., dtype=np.float32)})
    raw.loc[[2, 22, 42, 62], ["x", "y"]] = 15.
    trace = pd.DataFrame({"x": np.zeros(80), "y": np.zeros(80)})
    monkeypatch.setattr(gui, "apply_drift_correction", lambda *args: (pd.DataFrame(), trace, "AIM"))
    # Measure selection/setup only; full-result allocation has separate coverage.
    monkeypatch.setattr(gui, "apply_drift_trace", lambda *args, **kwargs: raw)
    tracemalloc.start()
    try:
        index = gui.roi_drift_selection(raw, ROI, 100.)
        gui.apply_filtered_drift_correction(raw, INFO, index, settings(), selection_name="ROI")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(index) == 4
    # Bounded masks and index bookkeeping fit comfortably below the 12 MB
    # coordinate table; a full column projection or membership hash does not.
    assert peak < 10_000_000, peak


def test_roi_worker_corrects_full_raw_table_and_records_selection_without_files(monkeypatch, tmp_path):
    loaded = loaded_data(tmp_path / "source.hdf5")
    before = loaded.locs.copy(deep=True)
    trace = pd.DataFrame({"x": np.arange(80) * .1, "y": np.arange(80) * -.2})

    def estimate(selected, info, method, *args):
        assert info == INFO
        assert method == "aim"
        np.testing.assert_array_equal(selected.frame, [0, 20, 40, 60])
        np.testing.assert_array_equal(selected.x, [10, 12, 18, 20])
        assert "photons" not in selected
        return selected.assign(x=-999), trace.copy(), "AIM"

    monkeypatch.setattr(gui, "apply_drift_correction", estimate)
    app = SimpleNamespace(_worker_status=Mock())
    kind, result = gui.PaintAnalysisApp._correction_worker(
        app, loaded=loaded, cache_settings={**settings(), "estimation_roi_nm": ROI}, drift_file_path=None,
    )
    assert kind == "correction"
    expected = pd.concat([trace.iloc[[0, 0]], trace.iloc[:-2]], ignore_index=True)
    pd.testing.assert_frame_equal(result["drift"], expected)
    for axis in ("x", "y"):
        np.testing.assert_allclose(result["locs"][axis],
                                   before[axis] - expected[axis].to_numpy()[before.frame], atol=1e-5)
    pd.testing.assert_series_equal(result["locs"].photons, before.photons)
    pd.testing.assert_series_equal(result["locs"].frame, before.frame)
    pd.testing.assert_frame_equal(loaded.locs, before)
    assert "4/6 ROI localizations" in result["label"]
    metadata = result["drift_metadata"]
    assert metadata["estimation_scope"] == "raw ROI localizations"
    assert metadata["settings"]["estimation_roi_nm"] == ROI
    assert metadata["settings"]["estimation_selection"]["count"] == 4
    assert metadata["frame_count"] == 80
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("roi,match", [((0, 1, 0, 1), "No localizations in the raw ROI"),
                                        ((1100, 1300, 1700, 1900), "ROI leaves empty drift time segments")])
def test_empty_or_temporally_sparse_roi_fails_before_aim(monkeypatch, roi, match):
    estimate = Mock()
    monkeypatch.setattr(gui, "apply_drift_correction", estimate)
    with pytest.raises(ValueError, match=match):
        gui.PaintAnalysisApp._correction_worker(
            SimpleNamespace(_worker_status=Mock()), loaded=loaded_data(),
            cache_settings={**settings(), "estimation_roi_nm": roi}, drift_file_path=None,
        )
    estimate.assert_not_called()


def button_app():
    return SimpleNamespace(
        loaded=loaded_data(), roi_nm=ROI, drift_method=Mock(), drift_file_path=None,
        _current_drift_cache_settings=lambda: {**settings(), "method": "none"},
        status=Mock(), _run_worker=Mock(), _correction_worker=Mock(),
    )


def test_button_snapshots_roi_and_source_and_chooses_aim():
    app = button_app()
    original = app.loaded
    gui.PaintAnalysisApp.apply_correction(app, use_roi=True)
    app.drift_method.set.assert_called_once_with("aim")
    assert app.roi_nm == ROI
    app.loaded = None
    app.roi_nm = (0, 1, 0, 1)
    app._run_worker.call_args.args[0]()
    request = app._correction_worker.call_args.kwargs
    assert request["loaded"] is original
    assert request["cache_settings"]["method"] == "aim"
    assert request["cache_settings"]["estimation_roi_nm"] == ROI
    assert request["selected_index"] is None
    assert request["drift_file_path"] is None


@pytest.mark.parametrize("problem", ["roi", "loaded", "active_worker_count", "analysis_io_busy"])
def test_button_requires_source_roi_and_idle_app(monkeypatch, problem):
    app = button_app()
    setattr(app, "roi_nm" if problem == "roi" else problem,
            1 if problem in {"active_worker_count", "analysis_io_busy"} else None)
    monkeypatch.setattr(gui.messagebox, "showinfo", Mock())
    gui.PaintAnalysisApp.apply_correction(app, use_roi=True)
    app._run_worker.assert_not_called()
    app.drift_method.set.assert_not_called()


def test_real_roi_aim_matches_manual_crop_then_trace_application(tmp_path):
    rng = np.random.default_rng(42)
    points = np.repeat(rng.uniform(12, 30, (20, 2)), 20, axis=0)
    points += rng.normal(0, .2, points.shape)
    crop = pd.concat([
        pd.DataFrame({"frame": np.full(len(points), 2 + 20 * s, dtype=np.uint32),
                      "x": points[:, 0] + .3 * s, "y": points[:, 1] - .2 * s})
        for s in range(4)
    ], ignore_index=True)
    raw = pd.concat([crop, crop.assign(x=crop.x + 60, y=crop.y + 60)], ignore_index=True)
    loaded = gui.LoadedData(path=tmp_path / "source.hdf5", locs=raw, info=INFO, metadata={})
    _, result = gui.PaintAnalysisApp._correction_worker(
        SimpleNamespace(_worker_status=Mock()), loaded=loaded,
        cache_settings={**settings(), "estimation_roi_nm": (0., 4000., 0., 4000.)}, drift_file_path=None,
    )
    manual_crop, _, _ = gui.apply_drift_correction(crop, INFO, "aim", 20, 20., 60.)
    np.testing.assert_allclose(result["locs"].iloc[:len(crop)][["x", "y"]],
                               manual_crop[["x", "y"]], atol=1e-5)
    destination = tmp_path / "drift.csv"
    gui.export_drift_csv(result["drift"], destination, 80, 100., metadata=result["drift_metadata"])
    manual_full, _ = gui.apply_drift_file(raw, INFO, destination)
    pd.testing.assert_frame_equal(result["locs"], manual_full)
    assert gui.read_drift_csv_metadata(destination)["estimation_scope"] == "raw ROI localizations"
