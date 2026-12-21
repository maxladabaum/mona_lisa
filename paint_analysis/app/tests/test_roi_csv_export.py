import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import localization_csv

from paint_analysis_gui import export_roi_localizations_csv, read_locs_csv, roi_file_viewport_nm, PaintAnalysisApp, LoadedData
from types import SimpleNamespace


class RoiCsvExportTests(unittest.TestCase):
    def test_filtered_export_uses_applied_selection_and_current_roi(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'locs.csv'
            source.write_text('frame,x,y,ID\n0,1,2,0001\n1,2,2,0002\n2,3,2,0003\n3,4,2,0004\n')
            source.with_suffix('.yaml').write_text('Pixelsize: 100\n')
            loaded = read_locs_csv(source)
            corrected = loaded.locs.copy()
            corrected['x'] -= 0.5
            for map_source, coordinates, expected_x in (
                ('Raw map', loaded.locs, [2.0]),
                ('Corrected map', corrected, [1.5]),
                ('Linked map', corrected.assign(len=2), [1.5]),
            ):
                with self.subTest(source=map_source):
                    target = Path(directory) / (map_source + '.csv')
                    app = SimpleNamespace(
                        loaded=loaded, corrected_locs=corrected,
                        roi_nm=(50, 250, 150, 250),
                        filtered_map_locs=coordinates.iloc[[1, 3]].copy(),
                        filtered_map_render_context={'map_source': map_source},
                        status=mock.Mock(), _worker_status=mock.Mock(),
                        _run_worker=lambda worker: worker(),
                    )
                    with mock.patch('paint_analysis_gui.filedialog.asksaveasfilename', return_value=str(target)):
                        PaintAnalysisApp.export_roi_csv(app, True, filtered=True)
                    result = pd.read_csv(target, dtype=str)
                    self.assertEqual(result['frame'].tolist(), ['1'])
                    np.testing.assert_allclose(result['x'].astype(float), expected_x)
                    if map_source == 'Linked map':
                        self.assertEqual(result['len'].tolist(), ['2'])
                    else:
                        self.assertEqual(result['ID'].tolist(), ['0002'])
                    self.assertEqual(roi_file_viewport_nm(read_locs_csv(target)), app.roi_nm)

    def test_filtered_export_requires_applied_filters(self):
        app = SimpleNamespace(loaded=object(), roi_nm=(0, 1, 0, 1),
                              corrected_locs=None, filtered_map_locs=None)
        with mock.patch('paint_analysis_gui.messagebox.showinfo') as info, \
                mock.patch('paint_analysis_gui.filedialog.asksaveasfilename') as save:
            PaintAnalysisApp.export_roi_csv(app, True, filtered=True)
        self.assertEqual(info.call_args.args[0], 'Apply histogram filters first')
        save.assert_not_called()

    def test_empty_filtered_selection_preserves_csv_header(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'locs.csv'
            source.write_text('frame,x,y,ID\n0,1,2,0001\n')
            loaded = read_locs_csv(source)
            target = Path(directory) / 'filtered.csv'
            count = export_roi_localizations_csv(
                loaded, target, (0, 1000, 0, 1000), selected_indices=pd.Index([]))
            self.assertEqual(count, 0)
            self.assertEqual(target.read_text(), 'frame,x,y,ID\n')

    def test_raw_preserves_all_fields_and_corrected_uses_corrected_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'locs.csv'
            source.write_text('frameIndex,x (nm),y (nm),z (nm),ID,note\n'
                              '0,100,200,50,0001,"hello, world"\n'
                              '1,nan,200,60,0002,invalid\n'
                              '2,300,200,70,0003,NA\n'
                              '3,500,200,80,0004,last\n')
            source.with_suffix('.yaml').write_text('Pixelsize: 100\n')
            loaded = read_locs_csv(source)
            original = source.read_text()
            raw_path = Path(directory) / 'raw.csv'
            self.assertEqual(export_roi_localizations_csv(
                loaded, raw_path, (300, 100, 250, 150), chunk_size=2), 2)
            raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
            self.assertEqual(raw['ID'].tolist(), ['0001', '0003'])
            self.assertEqual(raw['note'].tolist(), ['hello, world', 'NA'])
            self.assertEqual(raw['x (nm)'].tolist(), ['100', '300'])
            corrected = loaded.locs.reset_index(drop=True).copy()
            corrected['x'] -= 1
            corrected['z'] -= 0.25
            corrected_path = Path(directory) / 'corrected.csv'
            self.assertEqual(export_roi_localizations_csv(
                loaded, corrected_path, (150, 250, 150, 250), corrected, chunk_size=2), 1)
            result = pd.read_csv(corrected_path, dtype=str, keep_default_na=False)
            self.assertEqual(result.columns.tolist(), raw.columns.tolist())
            self.assertEqual(result['ID'].tolist(), ['0003'])
            np.testing.assert_allclose(result['x (nm)'].astype(float), [200])
            np.testing.assert_allclose(result['z (nm)'].astype(float), [45], atol=1e-5)
            reloaded = read_locs_csv(corrected_path)
            self.assertEqual(reloaded.info[0]['Pixelsize'], 100)
            self.assertEqual(roi_file_viewport_nm(reloaded), (150, 250, 150, 250))
            self.assertEqual(PaintAnalysisApp._full_map_viewport_nm(SimpleNamespace(loaded=reloaded)), (150, 250, 150, 250))
            self.assertEqual(source.read_text(), original)

    def test_older_roi_export_fits_occupied_bounds_without_changing_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'example_corrected_roi.csv'
            source.write_text('frame,x,y\n0,400,500\n1,600,700\n')
            source.with_suffix('.yaml').write_text('Pixelsize: 100\nWidth: 1200\nHeight: 1200\n')
            loaded = read_locs_csv(source)
            original = loaded.locs.copy()
            bounds = roi_file_viewport_nm(loaded)
            self.assertEqual(bounds, (39800, 60200, 49800, 70200))
            pd.testing.assert_frame_equal(loaded.locs, original)
            self.assertEqual(loaded.info[0]['Width'], 1200)
            loaded.metadata.pop('ROI bounds (nm)')
            loaded.path = source.with_name('ordinary.csv')
            self.assertIsNone(roi_file_viewport_nm(loaded))

    def test_bare_roi_filenames_with_nanometer_columns_restore_occupied_view(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ('raw_roi.csv', 'corrected_roi.csv', 'RAW_ROI.csv'):
                with self.subTest(name=name):
                    source = Path(directory) / name
                    content = 'frameIndex,x (nm),y (nm)\n0,36000,37000\n1,72000,73000\n'
                    source.write_text(content)
                    loaded = read_locs_csv(source)
                    original = loaded.locs.copy()
                    bounds = PaintAnalysisApp._full_map_viewport_nm(SimpleNamespace(loaded=loaded))
                    for actual, expected in zip(bounds, (35640., 72360., 36640., 73360.)):
                        self.assertAlmostEqual(actual, expected, delta=.01)
                    pd.testing.assert_frame_equal(loaded.locs, original)
                    self.assertEqual(source.read_text(), content)

    def test_empty_roi_writes_header_and_source_is_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'locs.csv'
            source.write_text('frame,x,y,extra\n0,1,2,unchanged\n')
            loaded = read_locs_csv(source)
            target = Path(directory) / 'empty.csv'
            self.assertEqual(export_roi_localizations_csv(loaded, target, (0, 1, 0, 1)), 0)
            self.assertEqual(target.read_text(), 'frame,x,y,extra\n')
            with self.assertRaisesRegex(ValueError, 'source cannot'):
                export_roi_localizations_csv(loaded, source, (0, 1, 0, 1))
            source.write_text('frame,x,y,extra\n0,9,2,changed\n')
            with self.assertRaisesRegex(ValueError, 'changed since loading'):
                export_roi_localizations_csv(loaded, target, (0, 1, 0, 1))
            self.assertEqual(target.read_text(), 'frame,x,y,extra\n')


@pytest.fixture(params=["arrow", "pandas"])
def export_backend(request, monkeypatch):
    if request.param == "pandas":
        monkeypatch.setattr(localization_csv, "arrow_csv", None)
    elif localization_csv.arrow_csv is None:
        pytest.skip("Arrow is not installed")
    # Exercise quoted records and headers spanning input blocks.
    monkeypatch.setattr(localization_csv, "CSV_READ_BLOCK_SIZE", 256)


@pytest.mark.parametrize("mode", ["raw", "corrected", "filtered"])
def test_streaming_export_preserves_fields_aliases_and_cached_row_order(tmp_path, export_backend, mode):
    source = tmp_path / "locs.csv"
    original = pd.DataFrame({
        "frameIndex": ["16777217", "1", "2", "3"],
        "x (nm)": ["100.000", "nan", "200", "300"],
        "y (nm)": ["200", "200", "300", "400"],
        "x": ["999"] * 4, "y": ["999"] * 4,
        "z (nm)": ["50"] * 4, "z": ["999"] * 4,
        "ID": ["0001", "0002", "0003", "0004"],
        "note\nextra": ['α,"quoted"\nsecond line', "invalid", "NA", ""],
    })
    original.to_csv(source, index=False)
    source.with_suffix(".yaml").write_text("Pixelsize: 100\n")
    loaded = read_locs_csv(source)
    loaded.locs = loaded.locs.reset_index(drop=True)
    corrected = loaded.locs.copy()
    corrected["x"] -= .5
    corrected["y"] += .25
    corrected["z"] -= .1
    selected = pd.Index([1, 0, 1]) if mode == "filtered" else None
    target = tmp_path / "export.csv"
    updates = []
    count = export_roi_localizations_csv(
        loaded, target, (0, 1000, 0, 1000),
        corrected_locs=corrected if mode != "raw" else None,
        selected_indices=selected, chunk_size=1, progress_callback=updates.append,
    )
    actual = pd.read_csv(target, dtype=str, keep_default_na=False)
    positions = [0, 2] if mode == "filtered" else [0, 2, 3]
    expected = original.iloc[positions].reset_index(drop=True)
    assert count == len(expected)
    assert actual.columns.tolist() == original.columns.tolist()
    if mode == "raw":
        pd.testing.assert_frame_equal(actual, expected)
    else:
        coordinates = ["x (nm)", "y (nm)", "x", "y", "z (nm)", "z"]
        pd.testing.assert_frame_equal(actual.drop(columns=coordinates), expected.drop(columns=coordinates))
        for name in coordinates:
            axis = name[0]
            scale = 100 if "nm" in name else 1
            np.testing.assert_allclose(actual[name].astype(float), corrected[axis].iloc[:count] * scale)
    assert read_locs_csv(target).info[0]["Frames"] == 16777218
    assert "rows scanned" in updates[-1]
    pd.testing.assert_frame_equal(pd.read_csv(source, dtype=str, keep_default_na=False), original)


@pytest.mark.parametrize("changed", [
    "frame,x,y\n0,1,2\n",  # removed row
    "frame,x,y\n0,1,2\n1,2,3\n2,3,4\n",  # appended row
    "frame,x,y\n0,1,2\n1,broken,3\n",  # invalid numeric value
    "frame,x\n0,1\n1,2\n",  # removed coordinate column
])
def test_changed_source_preserves_existing_export_and_removes_temporary_file(tmp_path, export_backend, changed):
    source = tmp_path / "source.csv"
    source.write_text("frame,x,y\n0,1,2\n1,2,3\n")
    loaded = read_locs_csv(source)
    target = tmp_path / "export.csv"
    target.write_text("existing export")
    source.write_text(changed)
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="changed since loading"):
        export_roi_localizations_csv(loaded, target, (0, 1000, 0, 1000), chunk_size=1)
    assert target.read_text() == "existing export"
    assert set(tmp_path.iterdir()) == before


def test_numeric_export_preserves_selected_events_and_optional_nan(tmp_path, export_backend):
    locs = pd.DataFrame({"frame": np.array([0, 16777217, 2], dtype=np.uint32),
                         "x": np.array([1.1, 2.2, 3.3], dtype=np.float32),
                         "y": np.array([2, 3, 4], dtype=np.float32),
                         "photons": [100., np.nan, 200.]}, index=[10, 20, 30])
    loaded = LoadedData(tmp_path / "source.hdf5", locs,
                        [dict(Frames=16777218, Width=10, Height=10, Pixelsize=100)], {})
    target = tmp_path / "numeric.csv"
    count = export_roi_localizations_csv(loaded, target, (0, 1000, 0, 1000),
                                         selected_indices=pd.Index([30, 20]), chunk_size=1)
    assert count == 2
    reloaded = read_locs_csv(target)
    np.testing.assert_array_equal(reloaded.locs.frame, locs.frame.iloc[1:])
    np.testing.assert_array_equal(reloaded.locs.x, locs.x.iloc[1:])
    np.testing.assert_allclose(reloaded.locs.photons, locs.photons.iloc[1:])


def test_streaming_writer_failure_preserves_destination(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    source = tmp_path / "source.csv"
    source.write_text("frame,x,y\n0,1,2\n1,2,3\n")
    loaded = read_locs_csv(source)
    target = tmp_path / "export.csv"
    target.write_text("existing export")
    before = set(tmp_path.iterdir())
    def fail_write(*args, **kwargs):
        raise OSError("simulated disk full")
    monkeypatch.setattr(localization_csv.arrow_csv, "write_csv", fail_write)
    with pytest.raises(OSError, match="disk full"):
        export_roi_localizations_csv(loaded, target, (0, 1000, 0, 1000))
    assert target.read_text() == "existing export"
    assert set(tmp_path.iterdir()) == before


if __name__ == '__main__':
    unittest.main()
