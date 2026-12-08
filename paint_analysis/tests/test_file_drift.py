import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from paint_analysis_gui import apply_drift_correction, read_drift_csv


class FileDriftTests(unittest.TestCase):
    def test_applies_nm_drift_to_each_localization_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drift.csv"
            path.write_text(
                "Frame,x-drift (nm),y-drift (nm),z-drift (nm)\n"
                "2,260,-130,65\n"
                "0,0,0,0\n"
                "1,130,260,130\n",
                encoding="utf-8",
            )
            locs = pd.DataFrame(
                {
                    "frame": np.asarray([2, 0, 1, 2], dtype=np.uint32),
                    "x": np.asarray([10, 10, 10, 20], dtype=np.float32),
                    "y": np.asarray([5, 5, 5, 10], dtype=np.float32),
                    "z": np.asarray([3, 3, 3, 6], dtype=np.float32),
                }
            )
            info = [{"Frames": 3, "Width": 30, "Height": 30, "Pixelsize": 130.0}]

            corrected, drift, label = apply_drift_correction(
                locs,
                info,
                "file",
                1000,
                20.0,
                60.0,
                drift_file_path=path,
            )

        np.testing.assert_allclose(corrected["x"], [8, 10, 9, 18])
        np.testing.assert_allclose(corrected["y"], [6, 5, 3, 11])
        np.testing.assert_allclose(corrected["z"], [2.5, 3, 2, 5.5])
        np.testing.assert_allclose(drift["x"], [0, 1, 2])
        self.assertEqual(corrected["x"].dtype, np.float32)
        self.assertIn("drift.csv", label)
        np.testing.assert_allclose(locs["x"], [10, 10, 10, 20])

    def test_rejects_missing_drift_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drift.csv"
            path.write_text("Frame,x,y\n0,0,0\n2,1,1\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "missing 1 frame.*1"):
                read_drift_csv(path, frame_count=3, pixel_size_nm=130.0)

    def test_rejects_duplicate_drift_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drift.csv"
            path.write_text("Frame,x,y\n0,0,0\n0,1,1\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate frame"):
                read_drift_csv(path, frame_count=1, pixel_size_nm=130.0)


if __name__ == "__main__":
    unittest.main()


def test_exported_crop_drift_applies_to_full_field(tmp_path):
    from paint_analysis_gui import export_drift_csv, apply_drift_file
    # The crop only has detections in frames 1 and 3, but the estimated trace
    # covers the original acquisition, including empty frames.
    trace = pd.DataFrame({'x': [.25, 1., -.5, 2.], 'y': [-.5, 0., .5, 1.],
                          'z': [0., .1, .2, .3]})
    full = pd.DataFrame({'frame': [0, 1, 2, 3, 3], 'x': [100., 101., 99., 104., 200.],
                         'y': [40., 42., 45., 47., 80.], 'z': [1., 2., 3., 4., 5.]})
    info = [{'Frames': 4, 'Pixelsize': 130.}]
    destination = tmp_path / 'crop_drift.csv'
    assert export_drift_csv(trace, destination, 4, 130.) == 4
    exported = pd.read_csv(destination, comment="#")
    assert list(exported) == ['Frame', 'x-drift (nm)', 'y-drift (nm)', 'z-drift (nm)']
    np.testing.assert_allclose(exported['x-drift (nm)'], trace['x'] * 130.)
    corrected, imported = apply_drift_file(full, info, destination)
    for axis in ('x', 'y', 'z'):
        np.testing.assert_allclose(imported[axis], trace[axis])
        np.testing.assert_allclose(corrected[axis], full[axis] - trace[axis].to_numpy()[full['frame']])
    # Unit-labelled export also converts correctly for a different coordinate pixel size.
    imported_other_scale = read_drift_csv(destination, 4, 65.)
    np.testing.assert_allclose(imported_other_scale['x'], 2 * trace['x'])


def test_drift_export_preserves_frame_index_and_existing_file_on_failure(tmp_path):
    import pytest
    from paint_analysis_gui import export_drift_csv
    destination = tmp_path / 'drift.csv'
    trace = pd.DataFrame({'x': [2., 0., 1.], 'y': [-2., 0., -1.]}, index=[2, 0, 1])
    export_drift_csv(trace, destination, 3, 100.)
    assert list(pd.read_csv(destination, comment="#")['Frame']) == [2, 0, 1]
    np.testing.assert_allclose(read_drift_csv(destination, 3, 100.)['x'], [0, 1, 2])
    before = destination.read_bytes()
    with pytest.raises(ValueError, match='missing'):
        export_drift_csv(trace, destination, 4, 100.)
    assert destination.read_bytes() == before
    trace.loc[1, 'x'] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        export_drift_csv(trace, destination, 3, 100.)
    assert destination.read_bytes() == before
    assert list(tmp_path.iterdir()) == [destination]


def test_drift_metadata_roundtrip_preserves_original_settings_and_units(tmp_path):
    import paint_analysis_gui as gui
    metadata = dict(settings=dict(method='rcc', segmentation=250, rcc_lattice_pitch_nm=1040.),
                    source_file='/data/sample #1.csv', source_roi_nm=[10., 100., 20., 200.])
    path = tmp_path / 'drift.csv'
    trace = pd.DataFrame({'x': [0., 1.], 'y': [0., -1.]})
    gui.export_drift_csv(trace, path, 2, 130., metadata=metadata)
    saved = gui.read_drift_csv_metadata(path)
    assert saved['settings'] == metadata['settings']
    assert saved['source_file'] == '/data/sample #1.csv'
    assert saved['displacement_units'] == 'nm'
    assert saved['pixel_size_nm'] == 130.
    assert saved['frame_index_base'] == 0
    assert 'exported_at_utc' in saved
    imported = gui.read_drift_csv(path, 2, 65.)
    np.testing.assert_allclose(imported['x'], [0., 2.])
    assert imported.attrs['drift_metadata'] == saved
    second = tmp_path / 'reexport.csv'
    gui.export_drift_csv(imported, second, 2, 65.)
    assert gui.read_drift_csv_metadata(second)['settings'] == metadata['settings']
    np.testing.assert_allclose(gui.read_drift_csv(second, 2, 130.)['x'], [0., 1.])


def test_save_uses_applied_metadata_even_if_controls_changed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import paint_analysis_gui as gui
    destination = tmp_path / 'saved.csv'
    applied = dict(settings=dict(method='aim', segmentation=100, aim_intersect_nm=20., aim_roi_nm=60.))
    app = SimpleNamespace(
        loaded=SimpleNamespace(path=tmp_path / 'source.csv', info=[dict(Frames=2, Pixelsize=130.)]),
        drift=pd.DataFrame({'x': [0., 1.], 'y': [0., -1.]}), drift_metadata=applied,
        drift_method=Mock(get=Mock(side_effect=AssertionError('Read current controls instead of applied settings'))),
        _run_worker=lambda fn: fn(), status=Mock(), correction_label='AIM',
    )
    monkeypatch.setattr(gui.filedialog, 'asksaveasfilename', lambda **kwargs: str(destination))
    gui.PaintAnalysisApp.save_drift_file(app)
    assert gui.read_drift_csv_metadata(destination)['settings'] == applied['settings']


def test_worker_captures_parameters_and_filtered_context(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import paint_analysis_gui as gui
    source = tmp_path / 'source.csv'
    source.write_text('source')
    locs = pd.DataFrame({'frame': [0, 1], 'x': [1., 2.], 'y': [3., 4.]})
    loaded = gui.LoadedData(source, locs, [dict(Frames=2, Pixelsize=100.)], {})
    trace = pd.DataFrame({'x': [0., 1.], 'y': [0., -1.]})
    estimate = Mock(return_value=(locs, trace, 'Filtered AIM'))
    monkeypatch.setattr(gui, 'apply_filtered_drift_correction', estimate)
    monkeypatch.setattr(gui, 'save_development_session_cache', Mock(return_value=None))
    settings = gui.drift_cache_settings('aim', 50, 10., 40., 0., None)
    _, result = gui.PaintAnalysisApp._correction_worker(
        SimpleNamespace(_worker_status=Mock()), loaded=loaded, cache_settings=settings,
        drift_file_path=None, selected_index=locs.index, selection_context={'filter_text': 'photons 500–5000', 'roi_nm': [0, 10, 0, 10]})
    settings['segmentation'] = 999
    metadata = result['drift_metadata']
    assert metadata['settings']['segmentation'] == 50
    assert metadata['settings']['estimation_selection']['count'] == 2
    assert metadata['settings']['estimation_selection']['context']['roi_nm'] == [0, 10, 0, 10]
    assert metadata['estimation_scope'] == 'filtered localizations'
    assert result['drift'].attrs['drift_metadata'] == metadata


def test_imported_metadata_survives_correction_cache_and_analysis_archive(tmp_path):
    from analysis_session import save_analysis_session, load_analysis_session
    import paint_analysis_gui as gui
    source = tmp_path / 'source.csv'
    source.write_text('source')
    drift_file = tmp_path / 'input_drift.csv'
    trace = pd.DataFrame({'x': [0., 1.], 'y': [0., -1.]})
    gui.export_drift_csv(trace, drift_file, 2, 100., metadata={'settings': {'method': 'rcc', 'segmentation': 20}})
    loaded = gui.LoadedData(source, pd.DataFrame({'frame': [0, 1], 'x': [5., 6.], 'y': [7., 8.]}),
                           [dict(Frames=2, Pixelsize=100.)], {})
    corrected, imported = gui.apply_drift_file(loaded.locs, loaded.info, drift_file)
    settings = gui.drift_cache_settings('file', 99, 10., 40., 0., drift_file)
    metadata = gui.build_drift_metadata(loaded, settings, 'Imported drift', imported)
    assert metadata['imported_drift_metadata']['settings']['method'] == 'rcc'
    imported.attrs['drift_metadata'] = metadata
    gui.save_development_session_cache(loaded, corrected, imported, 'Imported drift', settings, cache_dir=tmp_path / 'cache')
    cached = gui.load_development_session_cache(source, settings, cache_dir=tmp_path / 'cache')
    assert cached['drift_metadata'] == metadata
    assert cached['drift'].attrs['drift_metadata'] == metadata
    archive = tmp_path / 'session.paintanalysis'
    save_analysis_session(archive, {'drift': imported, 'drift_metadata': metadata})
    restored = load_analysis_session(archive, {})
    output = tmp_path / 'output.csv'
    gui.export_drift_csv(restored['drift'], output, 2, 100., metadata=restored['drift_metadata'])
    assert gui.read_drift_csv_metadata(output)['imported_drift_metadata']['settings']['segmentation'] == 20


def test_invalid_metadata_does_not_replace_existing_export(tmp_path):
    import pytest
    import paint_analysis_gui as gui
    path = tmp_path / 'drift.csv'
    path.write_text('existing export')
    with pytest.raises(ValueError):
        gui.export_drift_csv(pd.DataFrame({'x': [0.], 'y': [0.]}), path, 1, 100., metadata={'bad': float('nan')})
    assert path.read_text() == 'existing export'
    path.write_text(gui.DRIFT_METADATA_PREFIX + 'not JSON\nFrame,x,y\n0,0,0\n')
    with pytest.raises(ValueError, match='metadata JSON'):
        gui.read_drift_csv(path, 1, 100.)


def test_applied_settings_survive_gui_analysis_save_load_and_clear_for_older_files(tmp_path, monkeypatch):
    import tkinter as tk
    from analysis_session import save_analysis_session, load_analysis_session
    from test_analysis_view_restore import app, populate
    monkeypatch.setattr(tk, '_default_root', tk._default_root)
    live = populate(app())
    live.drift = pd.DataFrame({'x': [0., 1.], 'y': [0., -1.]})
    live.drift_metadata = {'settings': {'method': 'rcc', 'segmentation': 123}, 'source_file': 'source.csv'}
    destination = tmp_path / 'analysis.paintanalysis'
    save_analysis_session(destination, live._capture_origami_analysis())
    payload = load_analysis_session(destination, live._analysis_record_types())
    restored = app()
    restored._install_origami_analysis(payload, render=False)
    assert restored.drift_metadata == live.drift_metadata
    del payload['state']['drift_metadata']
    restored._install_origami_analysis(payload, render=False)
    assert restored.drift_metadata is None
