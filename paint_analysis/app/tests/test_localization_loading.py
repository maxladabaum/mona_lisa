import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import pytest

import localization_csv
import paint_analysis_gui as gui
from paint_analysis_gui import histogram_values_for_mode, read_locs, read_locs_csv


class LocalizationLoadingTests(unittest.TestCase):
    def test_reads_nm_csv_export_and_maps_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "localizations.csv"
            pd.DataFrame(
                {
                    "x (nm)": [130.0, 260.0, np.nan],
                    "y (nm)": [390.0, 520.0, 650.0],
                    "sigmaX (nm)": [13.0, 26.0, 39.0],
                    "sigmaY (nm)": [19.5, 32.5, 45.5],
                    "intensity (photons)": [1000.0, 2000.0, 3000.0],
                    "frameIndex": [5.0, 6.0, 7.0],
                    "localization precision (nm)": [2.0, 3.0, 4.0],
                    "channelIndex": [0.0, 0.0, 0.0],
                }
            ).to_csv(path, index=False)

            loaded = read_locs(path)

        self.assertEqual(list(loaded.locs["frame"]), [5, 6])
        np.testing.assert_allclose(loaded.locs["x"], [1.0, 2.0])
        np.testing.assert_allclose(loaded.locs["y"], [3.0, 4.0])
        np.testing.assert_allclose(loaded.locs["sx"], [0.1, 0.2])
        np.testing.assert_allclose(loaded.locs["photons"], [1000.0, 2000.0])
        np.testing.assert_allclose(loaded.locs["precision_nm"], [2.0, 3.0])
        values, label = histogram_values_for_mode(loaded.locs, "precision_nm", 130.0, 100.0, 75.0, 1)
        np.testing.assert_allclose(values, [2.0, 3.0])
        self.assertEqual(label, "Localization precision (nm, QC filtered)")
        self.assertEqual(loaded.info, [{"Frames": 7, "Width": 3, "Height": 5, "Pixelsize": 130.0}])
        self.assertEqual(loaded.metadata["Source format"], "CSV")
        self.assertEqual(loaded.metadata["Localization count"], 2)

    def test_csv_uses_companion_yaml_pixel_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "localizations.csv"
            path.write_text("frameIndex,x (nm),y (nm)\n0,100,200\n", encoding="utf-8")
            path.with_suffix(".yaml").write_text("Pixelsize: 100\n", encoding="utf-8")

            loaded = read_locs_csv(path)

        self.assertAlmostEqual(float(loaded.locs.loc[0, "x"]), 1.0)
        self.assertAlmostEqual(float(loaded.locs.loc[0, "y"]), 2.0)
        self.assertEqual(loaded.info[0]["Pixelsize"], 100.0)

    def test_csv_requires_frame_x_and_y(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("x (nm),y (nm)\n100,200\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "missing required column.*frame"):
                read_locs_csv(path)

    def test_csv_loading_reports_monotonic_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "localizations.csv"
            path.write_text("frame,x,y\n0,1,2\n1,3,4\n", encoding="utf-8")
            updates: list[tuple[float, str]] = []

            read_locs(path, lambda percent, message: updates.append((percent, message)))

        self.assertEqual(updates[0][0], 0.0)
        self.assertEqual(updates[-1][0], 100.0)
        self.assertTrue(all(left[0] <= right[0] for left, right in zip(updates, updates[1:])))
        self.assertTrue(any("Loading CSV" in message for _percent, message in updates))

    def test_hdf5_loading_reports_incremental_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "localizations.hdf5"
            values = np.zeros(3, dtype=[("frame", "u4"), ("x", "f4"), ("y", "f4")])
            values["frame"] = [0, 1, 2]
            values["x"] = [1, 2, 3]
            values["y"] = [4, 5, 6]
            with h5py.File(path, "w") as handle:
                handle.create_dataset("locs", data=values)
            updates: list[tuple[float, str]] = []

            loaded = read_locs(path, lambda percent, message: updates.append((percent, message)))

        self.assertEqual(len(loaded.locs), 3)
        self.assertEqual(updates[0][0], 0.0)
        self.assertEqual(updates[-1][0], 100.0)
        self.assertTrue(any("HDF5" in message for _percent, message in updates))


@pytest.fixture(params=["arrow", "pandas"])
def csv_backend(request, monkeypatch):
    if request.param == "pandas":
        monkeypatch.setattr(localization_csv, "arrow_csv", None)
    elif localization_csv.arrow_csv is None:
        pytest.skip("Arrow is not installed")
    return request.param


def test_csv_backends_preserve_rows_units_and_missing_values(tmp_path, csv_backend):
    path = tmp_path / "locs.csv"
    path.write_text(
        '\ufeffframeIndex,"x (nm)","y (nm)",x,lpx (nm),channelIndex,notes\r\n'
        '16777217,100,200,999,10,0,"first line\nsecond line"\r\n'
        '\r\n'
        '2,NaN,300,999,20,0,discarded\r\n'
        '3,300,400,999,None,1,"quoted, comma"\r\n'
        '4,400,500,999,<NA>,1,last',
        encoding="utf-8",
    )
    path.with_suffix(".yaml").write_text("Pixelsize: 100\n", encoding="utf-8")
    loaded = read_locs(path)
    assert list(loaded.locs.index) == [0, 2, 3]
    assert list(loaded.locs.frame) == [16777217, 3, 4]
    assert loaded.locs.frame.dtype == np.uint32
    np.testing.assert_array_equal(loaded.locs.x, [1, 3, 4])
    np.testing.assert_array_equal(loaded.locs.y, [2, 4, 5])
    np.testing.assert_allclose(loaded.locs.lpx, [.1, np.nan, np.nan])
    assert loaded.locs.x.dtype == np.float32
    assert loaded.info[0]["Frames"] == 16777218
    assert list(loaded.locs.columns) == ["frame", "x", "y", "lpx", "channel"]


@pytest.mark.parametrize("rows,match", [
    ("", "No finite localizations"),
    ("0,NaN,2\n1,3,inf\n", "No finite localizations"),
    ("-1,1,2\n", "non-negative"),
])
def test_csv_backends_reject_invalid_localizations(tmp_path, csv_backend, rows, match):
    path = tmp_path / "invalid.csv"
    path.write_text("frame,x,y\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_locs(path)


def test_parallel_csv_progress_and_multiblock_values(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(localization_csv, "CSV_READ_BLOCK_SIZE", 256)
    # The parallel path must not perform the old full-file counting pass.
    def unexpected_scan(*args, **kwargs):
        raise AssertionError("CSV was scanned before parsing")
    monkeypatch.setattr(gui, "count_csv_data_rows", unexpected_scan)
    path = tmp_path / "blocks.csv"
    expected = pd.DataFrame({"frame": np.arange(1000, dtype=np.uint32),
                             "x": np.arange(1000, dtype=np.float32) / 4,
                             "y": np.arange(1000, dtype=np.float32) / 8})
    expected.to_csv(path, index=False)
    updates = []
    loaded = read_locs(path, lambda percent, message: updates.append(percent))
    pd.testing.assert_frame_equal(loaded.locs, expected)
    assert len(updates) > 10
    assert updates == sorted(updates)
    assert updates[0] == 0 and updates[-1] == 100
    assert loaded.locs.x.to_numpy().flags.writeable


def test_finalization_reuses_numeric_coordinate_buffers(tmp_path):
    coordinates = np.arange(100, dtype=np.float32)
    locs = pd.DataFrame({"frame": np.arange(100), "x": coordinates, "y": coordinates}, copy=False)
    loaded = gui.finalize_loaded_locs(tmp_path / "locs.csv", locs, {})
    assert np.shares_memory(loaded.locs.x.to_numpy(), coordinates)
    assert np.shares_memory(loaded.locs.y.to_numpy(), coordinates)


if __name__ == "__main__":
    unittest.main()
