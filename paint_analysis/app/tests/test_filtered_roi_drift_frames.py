"""Filtered CSV exports must not retain an empty acquisition tail for drift."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import paint_analysis_gui as gui


@pytest.mark.parametrize("linked", [False, True])
def test_export_tracks_only_saved_rows_and_keeps_original_frame_ids(tmp_path, linked):
    source = tmp_path / "source.csv"
    source.write_text("frame,x,y,photons\n10000,1,2,100\n20000,2,2,200\n30000,3,2,300\n49999,4,2,400\n")
    source.with_suffix(".yaml").write_text("Pixelsize: 100\nFrames: 50000\n")
    loaded = gui.read_locs_csv(source)
    output = tmp_path / "filtered.csv"
    selected = loaded.locs.iloc[[0, 2]]
    gui.export_roi_localizations_csv(
        loaded, output, (0, 1000, 0, 1000),
        corrected_locs=selected.assign(len=2) if linked else None,
        preserve_csv_fields=not linked,
        selected_indices=None if linked else selected.index,
        chunk_size=1,
    )
    metadata = yaml.safe_load(output.with_suffix(".yaml").read_text())
    assert metadata["Frames"] == 30001
    assert metadata["Acquisition frames"] == 50000
    restored = gui.read_locs_csv(output)
    np.testing.assert_array_equal(restored.locs.frame, [10000, 30000])
    np.testing.assert_array_equal(restored.locs.photons, [100, 300])
    assert restored.info[0]["Frames"] == 30001
    assert loaded.info[0]["Frames"] == 50000
    # Re-exporting an export retains original acquisition provenance.
    second = tmp_path / "second.csv"
    gui.export_roi_localizations_csv(restored, second, (0, 1000, 0, 1000),
                                    selected_indices=restored.locs.index[:1])
    metadata = yaml.safe_load(second.with_suffix(".yaml").read_text())
    assert metadata["Frames"] == 10001
    assert metadata["Acquisition frames"] == 50000


@pytest.mark.parametrize("filename,bounds,is_export", [
    ("arbitrary.csv", True, True),
    ("sample_filtered_roi.csv", False, True),
    ("filtered_roi.csv", False, True),
    ("sample_raw_roi.csv", False, True),
    ("sample_corrected_roi.csv", False, True),
    ("ordinary.csv", False, False),
])
def test_old_exports_are_normalized_without_rewriting_files(tmp_path, filename, bounds, is_export):
    source = tmp_path / filename
    source.write_text("frame,x,y\n0,1,2\n30000,3,2\n")
    metadata = dict(Frames=50000, Pixelsize=100)
    if bounds:
        metadata["ROI bounds (nm)"] = [0, 1000, 0, 1000]
    source.with_suffix(".yaml").write_text(yaml.safe_dump(metadata))
    original_csv = source.read_bytes()
    original_yaml = source.with_suffix(".yaml").read_bytes()
    loaded = gui.read_locs_csv(source)
    assert loaded.info[0]["Frames"] == (30001 if is_export else 50000)
    if is_export:
        assert loaded.metadata["Acquisition frames"] == 50000
    assert source.read_bytes() == original_csv
    assert source.with_suffix(".yaml").read_bytes() == original_yaml




@pytest.mark.parametrize("method", ["rcc", "aim"])
def test_real_drift_and_plot_stop_at_exported_frame_limit(tmp_path, method):
    # Stable particles translated between four populated segments; the original
    # acquisition has four additional segments that are removed by the filter.
    rng = np.random.default_rng(81)
    points = np.repeat(rng.uniform(12, 50, (20, 2)), 20, axis=0)
    points += rng.normal(0, .5, points.shape)
    locs = pd.concat([
        pd.DataFrame(dict(frame=np.repeat(frame, len(points)),
                          x=points[:, 0] + index * .3, y=points[:, 1] - index * .2,
                          photons=np.arange(len(points)) + index * 1000))
        for index, frame in enumerate([0, 20, 40, 79, 100, 120, 140, 159])
    ], ignore_index=True)
    source = tmp_path / "source.csv"
    locs.to_csv(source, index=False)
    source.with_suffix(".yaml").write_text("Frames: 160\nPixelsize: 130\nWidth: 64\nHeight: 64\n")
    loaded = gui.read_locs_csv(source)
    output = tmp_path / "filtered.csv"
    selected = loaded.locs.loc[loaded.locs.frame <= 79]
    gui.export_roi_localizations_csv(loaded, output, (0, 8320, 0, 8320), selected_indices=selected.index)
    loaded = gui.read_locs_csv(output)
    before = loaded.locs.copy(deep=True)
    corrected, drift, label = gui.apply_drift_correction(loaded.locs, loaded.info, method, 20, 20, 60)
    assert len(drift) == 80
    assert np.isfinite(drift.to_numpy()).all()
    assert len(corrected) == len(before)
    pd.testing.assert_frame_equal(corrected.drop(columns=["x", "y"]), before.drop(columns=["x", "y"]))
    pd.testing.assert_frame_equal(loaded.locs, before)
    figure = Figure()
    app = SimpleNamespace(loaded=loaded, drift=drift, correction_label=label,
                          drift_axis=figure.add_subplot(111), drift_canvas=FigureCanvasAgg(figure),
                          drift_toolbar=Mock(), drift_plot_summary=Mock())
    gui.PaintAnalysisApp._plot_drift(app)
    for line in app.drift_axis.lines:
        np.testing.assert_array_equal(line.get_xdata(), np.arange(80))


def test_new_file_loader_uses_source_frame_metadata(monkeypatch, tmp_path):
    source = tmp_path / "filtered_roi.csv"
    source.write_text("frame,x,y\n0,1,2\n30000,3,2\n")
    source.with_suffix(".yaml").write_text("Frames: 50000\nPixelsize: 100\n")
    loaded = gui.read_locs(source)
    assert loaded.info[0]["Frames"] == 30001
