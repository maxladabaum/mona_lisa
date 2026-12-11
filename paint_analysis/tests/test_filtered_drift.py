from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import paint_analysis_gui as gui


def settings(method="rcc"):
    return gui.drift_cache_settings(method, 20, 20.0, 60.0, 0.0, None)


def raw_locs():
    return pd.DataFrame({
        "frame": np.arange(80, dtype=np.uint32),
        "x": np.arange(80, dtype=np.float32) + 10,
        "y": np.arange(80, dtype=np.float32) + 20,
        "z": np.arange(80, dtype=np.float32) + 30,
        "photons": np.arange(80, dtype=np.int32) * 100,
    }, index=np.arange(100, 180))


INFO = [{"Frames": 80, "Pixelsize": 130.0, "Width": 128, "Height": 128}]


@pytest.mark.parametrize("method", ["rcc", "aim"])
def test_subset_estimates_raw_coordinates_and_corrects_every_row(monkeypatch, method):
    raw = raw_locs()
    raw.attrs["source"] = "original"
    before = raw.copy(deep=True)
    index = raw.index[[2, 22, 42, 62]]
    trace = pd.DataFrame({"x": np.arange(80) * .1, "y": np.arange(80) * -.2,
                          "z": np.arange(80) * .3}, dtype=np.float32)

    def estimate(selected, info, chosen_method, *args):
        assert chosen_method == method
        assert info == INFO
        pd.testing.assert_frame_equal(selected[["x", "y", "z"]], raw.loc[index, ["x", "y", "z"]])
        np.testing.assert_array_equal(selected.frame, [0, 20, 40, 60] if method == "aim" else [2, 22, 42, 62])
        assert "photons" not in selected
        # The caller must use the trace, not these already corrected coordinates.
        return selected.assign(x=-999, y=-999, z=-999), trace.copy(), "test correction"

    monkeypatch.setattr(gui, "apply_drift_correction", estimate)
    corrected, drift, label = gui.apply_filtered_drift_correction(raw, INFO, index, settings(method))
    expected = trace if method == "rcc" else pd.concat([trace.iloc[[0, 0]], trace.iloc[:-2]], ignore_index=True)
    pd.testing.assert_frame_equal(drift, expected)
    for axis in ("x", "y", "z"):
        np.testing.assert_allclose(corrected[axis], raw[axis] - expected[axis].to_numpy())
    pd.testing.assert_series_equal(corrected.photons, raw.photons)
    pd.testing.assert_series_equal(corrected.frame, raw.frame)
    assert corrected.attrs == raw.attrs
    assert "4/80 filtered localizations" in label
    pd.testing.assert_frame_equal(raw, before)
    corrected.iloc[0, 1] = -500
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("index,method,match", [
    ([], "rcc", "No localizations"),
    ([100, 999], "rcc", "no longer matches"),
    ([100, 100], "rcc", "no longer matches"),
    ([100, 120], "rcc", "empty drift time segments"),
    ([100, 120], "aim", "empty drift time segments"),
    ([100, 120, 140, 160], "none", "Choose RCC or AIM"),
    ([100, 120, 140, 160], "file", "Choose RCC or AIM"),
])
def test_invalid_selections_fail_before_estimation(monkeypatch, index, method, match):
    estimate = Mock()
    monkeypatch.setattr(gui, "apply_drift_correction", estimate)
    with pytest.raises(ValueError, match=match):
        gui.apply_filtered_drift_correction(raw_locs(), INFO, pd.Index(index), settings(method))
    estimate.assert_not_called()


def app_for_selection(source="Corrected map"):
    raw = raw_locs()
    return SimpleNamespace(
        loaded=SimpleNamespace(locs=raw, info=INFO, path=Path("source.csv")),
        filtered_map_locs=raw.loc[[102, 122, 142, 162]].assign(x=-999),
        filtered_map_render_context={"map_source": source, "filter_text": "photons: 100-2000"},
        drift_method=Mock(get=lambda: "rcc"), drift_file_path=None,
        roi_nm=(0, 100, 0, 100), _remove_roi_patch=Mock(),
        _remove_raw_roi_highlight=Mock(), _update_roi_label=Mock(),
        _current_drift_cache_settings=lambda: settings(),
        status=Mock(), _run_worker=Mock(), _correction_worker=Mock(),
    )


def test_filtered_button_snapshots_applied_selection_before_clearing_roi():
    app = app_for_selection()
    original = app.loaded
    gui.PaintAnalysisApp.apply_correction(app, use_filtered=True)
    assert app.roi_nm is None
    app.filtered_map_locs = None
    app.filtered_map_render_context.clear()
    app.loaded = None
    app.drift_method.get = lambda: "aim"
    app._run_worker.call_args.args[0]()
    request = app._correction_worker.call_args.kwargs
    pd.testing.assert_index_equal(request["selected_index"], pd.Index([102, 122, 142, 162]))
    assert request["loaded"] is original
    assert request["cache_settings"]["method"] == "rcc"
    assert request["selection_context"]["map_source"] == "Corrected map"


def test_normal_button_does_not_use_applied_filters():
    app = app_for_selection()
    gui.PaintAnalysisApp.apply_correction(app)
    app._run_worker.call_args.args[0]()
    assert app._correction_worker.call_args.kwargs["selected_index"] is None


@pytest.mark.parametrize('busy_attribute', ['active_worker_count', 'analysis_io_busy'])
@pytest.mark.parametrize('use_filtered', [False, True])
def test_correction_does_not_start_during_another_operation(busy_attribute, use_filtered):
    app = app_for_selection()
    setattr(app, busy_attribute, 1)
    gui.PaintAnalysisApp.apply_correction(app, use_filtered=use_filtered)
    app._run_worker.assert_not_called()
    app._remove_roi_patch.assert_not_called()
    assert app.roi_nm is not None
    assert 'Wait for the current operation' in app.status.set.call_args.args[0]


@pytest.mark.parametrize("problem", ["linked", "missing", "empty", "method"])
def test_filtered_button_rejects_unusable_selection_without_clearing_roi(monkeypatch, problem):
    app = app_for_selection("Linked map" if problem == "linked" else "Corrected map")
    if problem == "missing":
        app.filtered_map_locs = None
    elif problem == "empty":
        app.filtered_map_locs = app.filtered_map_locs.iloc[:0]
    elif problem == "method":
        app.drift_method.get = lambda: "none"
    prompt = Mock()
    monkeypatch.setattr(gui.messagebox, "showinfo", prompt)
    gui.PaintAnalysisApp.apply_correction(app, use_filtered=True)
    prompt.assert_called_once()
    app._run_worker.assert_not_called()
    assert app.roi_nm is not None


def test_filtered_cache_is_distinct_and_restorable(monkeypatch, tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("source fixture")
    raw = raw_locs().reset_index(drop=True)
    loaded = gui.LoadedData(path=source, locs=raw, info=INFO, metadata={})
    trace = pd.DataFrame({"x": np.ones(80), "y": np.full(80, 2.)})
    monkeypatch.setattr(gui, "apply_drift_correction", lambda *args, **kwargs: (raw.copy(), trace, "RCC"))
    app = SimpleNamespace(_worker_status=Mock())
    save = gui.save_development_session_cache
    saved_settings = []

    def save_here(loaded, corrected, drift, label, config):
        saved_settings.append(config)
        return save(loaded, corrected, drift, label, config, cache_dir=tmp_path)

    monkeypatch.setattr(gui, "save_development_session_cache", save_here)
    paths = []
    for index in (None, pd.Index([2, 22, 42, 62]), pd.Index([3, 23, 43, 63])):
        kind, result = gui.PaintAnalysisApp._correction_worker(
            app, loaded=loaded, cache_settings=settings(), drift_file_path=None,
            selected_index=index, selection_context={"map_source": "Corrected map"},
        )
        assert kind == "correction"
        assert result["cache_path"] is not None
        paths.append(result["cache_path"])
        restored = gui.load_development_session_cache(source, saved_settings[-1], cache_dir=tmp_path)
        pd.testing.assert_frame_equal(restored["locs"], result["locs"])
        pd.testing.assert_frame_equal(restored["loaded"].locs, raw)
    assert len(set(paths)) == 3
    assert "estimation_selection" not in saved_settings[0]
    assert saved_settings[1]["estimation_selection"]["count"] == 4


@pytest.mark.parametrize("method,pitch", [("rcc", 0.), ("rcc", 1040.), ("aim", 0.)])
def test_real_picasso_filtered_estimate_matches_subset_correction(method, pitch):
    rng = np.random.default_rng(42)
    points = np.repeat(rng.uniform(12, 50, (20, 2)), 20, axis=0) + rng.normal(0, .5, (400, 2))
    raw = pd.concat([
        pd.DataFrame({"frame": np.full(400, 2 + 20 * s, dtype=np.uint32),
                      "x": points[:, 0] + .3 * s, "y": points[:, 1] - .2 * s,
                      "photons": np.arange(400)})
        for s in range(4)
    ], ignore_index=True)
    before = raw.copy(deep=True)
    selected = raw.iloc[::2]
    config = {**settings(method), "rcc_lattice_pitch_nm": pitch}
    corrected, drift, _ = gui.apply_filtered_drift_correction(raw, INFO, selected.index, config)
    subset_corrected, _, _ = gui.apply_drift_correction(
        selected, INFO, method, 20, 20, 60, rcc_lattice_pitch_nm=pitch,
    )
    np.testing.assert_allclose(corrected.loc[selected.index, ["x", "y"]], subset_corrected[["x", "y"]], atol=1e-5)
    assert len(corrected) == len(raw)
    assert len(drift) == 80
    assert np.isfinite(drift.to_numpy()).all()
    pd.testing.assert_frame_equal(raw, before)
