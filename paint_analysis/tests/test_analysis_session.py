from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import tkinter as tk
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from analysis_session import save_analysis_session, load_analysis_session
from origami_analysis import OrigamiPickResult, OrigamiAnalysisResult, identify_origami_regions, align_picked_origamis
from paint_analysis_gui import LoadedData, PaintAnalysisApp


def fixture():
    points = np.random.default_rng(1).normal(size=(30, 2))
    picks = identify_origami_regions(points, pick_bin_size_nm=2, connect_distance_nm=5,
        density_threshold=0, min_candidate_points=1, max_candidate_points=100,
        rows=2, columns=2, spacing_x_nm=10, spacing_y_nm=10,
        measure_sites=False, compute_grid_blob_bic=False)
    picks = replace(picks, accepted_mask=np.ones(len(picks.regions), bool))
    locs = pd.DataFrame({'x': points[:, 0], 'y': points[:, 1], 'frame': np.arange(30, dtype=np.uint32)})
    locs.index = pd.Index(np.arange(30) * 2, name='source_row')
    loaded = LoadedData(Path('/missing/source.hdf5'), locs, [{'Pixelsize': 1}], {'note': 'test'})
    params = {'identification_generation': 42, 'mirror_all_templates': True, 'digital_pixel_model': {'bit_brightness_factors': (2., .2)},
              'classification_lookup_eligible': (True,), 'classification_dispositions': ('classified as A',),
              'digital_pixel_probabilities': ((.9, .1),), '_tiled_full_field_display': True}
    overlay = align_picked_origamis(picks.aligned_regions, rows=2, columns=2,
                                   spacing_x_nm=10, spacing_y_nm=10, site_radius_nm=5, prealigned=True, use_g5m=False)
    state = dict(loaded=loaded, corrected_locs=locs, origami_source_locs=locs,
        origami_source_points_nm=points, origami_pick_result=picks, origami_identification_params=params,
        origami_multi_template_results={'A': {'picks': picks, 'params': params}},
        origami_multi_template_counts={'A': 1}, origami_multi_template_unclassified_count=0,
        origami_multi_template_overlay_results={'A': {'result': overlay}},
        origami_result=overlay, origami_type_count_order=['Unclassified', 'A'],
        origami_shared_alignment_template={'image': np.eye(3), 'path': Path('/missing/template.png')})
    return dict(state=state, settings={'origami_mirror_all_templates': True, 'pixel_size_nm': 1.}, filter_enabled={})


RECORDS = {cls.__name__: cls for cls in (LoadedData, OrigamiPickResult, OrigamiAnalysisResult)}


def test_real_results_round_trip_without_source_files(tmp_path):
    payload = fixture()
    path = tmp_path / 'whole.paintanalysis'
    save_analysis_session(path, payload)
    restored = load_analysis_session(path, RECORDS)
    PaintAnalysisApp._validate_origami_analysis(None, restored)
    state = restored['state']
    pd.testing.assert_frame_equal(state['loaded'].locs, payload['state']['loaded'].locs)
    assert state['loaded'].locs is state['corrected_locs'] is state['origami_source_locs']
    assert state['origami_pick_result'] is state['origami_multi_template_results']['A']['picks']
    np.testing.assert_equal(state['origami_pick_result'].aligned_regions, payload['state']['origami_pick_result'].aligned_regions)
    np.testing.assert_equal(state['origami_result'].site_counts, payload['state']['origami_result'].site_counts)
    assert state['origami_identification_params'] == payload['state']['origami_identification_params']
    assert state['origami_type_count_order'] == ['Unclassified', 'A']
    assert state['loaded'].path == Path('/missing/source.hdf5')
    with ZipFile(path) as archive:
        assert all(name.endswith(('.npy', '.json')) for name in archive.namelist())


def test_atomic_failure_preserves_previous_save(tmp_path):
    path = tmp_path / 'result.paintanalysis'
    save_analysis_session(path, {'good': np.arange(3)})
    before = path.read_bytes()
    with pytest.raises(TypeError):
        save_analysis_session(path, {'bad': object()})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('stored', [False, True])
def test_streamed_manifest_roundtrip_and_interrupted_write_are_atomic(tmp_path, monkeypatch, stored):
    import analysis_session
    payload = {'rows': [('digital ON/OFF', float('nan'), i) for i in range(3000)],
               'label': 'Mona Lisa — détails', 'array': np.arange(30)}
    path = tmp_path / 'result.paintanalysis'
    # Force multiple JSON chunks, independently of numeric array writes.
    monkeypatch.setattr(analysis_session, 'ARCHIVE_COPY_BYTES', 4096)
    save_analysis_session(path, payload, stored=stored)
    restored = load_analysis_session(path, {})
    assert restored['label'] == payload['label']
    np.testing.assert_equal(restored['array'], payload['array'])
    assert len(restored['rows']) == 3000 and restored['rows'][-1][2] == 2999
    assert np.isnan(restored['rows'][-1][1])
    before = path.read_bytes()
    def fail_during_metadata(size):
        if size > 4096:
            raise OSError('Interrupted during metadata save')
    with pytest.raises(OSError, match='metadata save'):
        save_analysis_session(path, payload, stored=stored, progress_callback=fail_during_metadata)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_shared_column_views_are_saved_once_but_distinct_layouts_stay_distinct(tmp_path):
    base = np.arange(100, dtype=np.float64)
    left = pd.DataFrame({'x': base}, copy=False)
    right = pd.DataFrame({'x': base.view()}, copy=False)
    path = tmp_path / 'shared-columns.paintanalysis'
    save_analysis_session(path, dict(base=base, left=left, right=right,
                                    stride=base[::2], copy=base.copy()))
    restored = load_analysis_session(path, {})
    assert np.shares_memory(restored['base'], restored['left']['x'].to_numpy())
    assert np.shares_memory(restored['base'], restored['right']['x'].to_numpy())
    assert not np.shares_memory(restored['base'], restored['copy'])
    np.testing.assert_array_equal(restored['stride'], base[::2])


def test_large_zero_arrays_are_sparse_and_progress_stays_on_caller(tmp_path):
    import threading
    values = np.zeros((5 * 1024 * 1024,), dtype=np.float64)
    path = tmp_path / 'zero.paintanalysis'
    save_analysis_session(path, {'zero': values, 'tail': np.arange(100_000, dtype=np.int32)})
    callbacks = []
    restored = load_analysis_session(path, {}, array_cache_dir=tmp_path / 'scratch',
        progress_callback=lambda percent: callbacks.append((threading.get_ident(), percent)))
    np.testing.assert_array_equal(restored['zero'], values)
    np.testing.assert_array_equal(restored['tail'], np.arange(100_000, dtype=np.int32))
    assert all(thread == threading.get_ident() for thread, _ in callbacks)
    assert callbacks[-1][1] == 100
    packed = next((tmp_path / 'scratch').glob('active-*/arrays.bin'))
    stat = packed.stat()
    if hasattr(stat, 'st_blocks'):
        assert stat.st_blocks * 512 < stat.st_size / 2


def test_pipelined_extraction_keeps_crc_validation_and_cleans_failed_cache(tmp_path):
    import gc
    import struct
    from zipfile import BadZipFile
    path = tmp_path / 'bad-crc.paintanalysis'
    save_analysis_session(path, np.zeros(5 * 1024 * 1024, dtype=np.float64))
    with ZipFile(path) as archive:
        central_directory = archive.start_dir
        crc = archive.infolist()[0].CRC
    with path.open('r+b') as output:
        output.seek(central_directory + 16)
        output.write(struct.pack('<I', crc ^ 1))
    with pytest.raises(BadZipFile, match='CRC'):
        load_analysis_session(path, {}, array_cache_dir=tmp_path / 'scratch')
    gc.collect()
    assert not list((tmp_path / 'scratch').glob('active-*'))


def test_projection_reuses_literals_without_losing_nested_references(tmp_path):
    literals = tuple(np.linspace(0, 1, 1000))
    shared = np.arange(10)
    payload = {'numbers': literals, 'mixed': [1, shared, 'value'], 'shared': shared}
    path = tmp_path / 'projected.paintanalysis'
    save_analysis_session(path, payload)
    restored = load_analysis_session(path, {}, manifest_filter=lambda manifest: None)
    assert restored['numbers'] == literals
    assert restored['mixed'][1] is restored['shared']
    assert restored['mixed'][0] == 1 and restored['mixed'][2] == 'value'


def test_extracted_headers_preserve_fortran_and_non_native_dtypes(tmp_path):
    values = dict(fortran=np.asfortranarray(np.arange(100_000).reshape(500, 200)),
                  endian=np.arange(100_000, dtype='>f8'),
                  structured=np.zeros(10_000, dtype=[('n', '>i4'), ('x', '<f8')]))
    path = tmp_path / 'layouts.paintanalysis'
    save_analysis_session(path, values)
    restored = load_analysis_session(path, {}, array_cache_dir=tmp_path / 'scratch')
    for name, array in values.items():
        np.testing.assert_array_equal(restored[name], array)
        assert restored[name].dtype == array.dtype
    assert restored['fortran'].flags.f_contiguous


def test_reject_unsupported_version_and_corrupt_arrays(tmp_path):
    path = tmp_path / 'bad.paintanalysis'
    with ZipFile(path, 'w') as archive:
        archive.writestr('manifest.json', json.dumps({'format': 'paint-analysis-session', 'version': 999}))
    with pytest.raises(ValueError, match='version'):
        load_analysis_session(path, RECORDS)
    with ZipFile(path, 'w') as archive:
        archive.writestr('manifest.json', json.dumps({'format': 'paint-analysis-session', 'version': 1,
            'root': {'ref': 0}, 'nodes': [{'kind': 'record', 'name': 'Executable', 'values': {}}]}))
    with pytest.raises(ValueError, match='record'):
        load_analysis_session(path, RECORDS)


def test_ragged_arrays_and_nonfinite_values(tmp_path):
    objects = np.empty(2, dtype=object)
    objects[0], objects[1] = np.zeros((2, 2)), np.ones((3, 2))
    path = tmp_path / 'ragged.paintanalysis'
    save_analysis_session(path, {'array': objects, 'score': (-np.inf, np.nan), 'ids': {1, 2}})
    restored = load_analysis_session(path, RECORDS)
    for original, saved in zip(objects, restored['array']):
        np.testing.assert_array_equal(original, saved)
    assert np.isnan(restored['score'][1]) and restored['ids'] == {1, 2}


def test_install_restores_settings_and_results_without_analysis(tmp_path):
    path = tmp_path / 'whole.paintanalysis'
    save_analysis_session(path, fixture())
    payload = load_analysis_session(path, RECORDS)
    interpreter = tk.Tcl()
    app = SimpleNamespace(
        _validate_origami_analysis=lambda p: PaintAnalysisApp._validate_origami_analysis(None, p),
        _after_load=Mock(), _plot_drift=Mock(), _refresh_filter_list=Mock(), _update_filter_bounds_label=Mock(),
        _update_roi_label=Mock(), _origami_identification_snapshot=lambda: ('restored',),
        _on_origami_identification_setting_changed=Mock(), _show_origami_stage=Mock(),
        _refresh_origami_action_states=Mock(), _finish_origami_identification_progress=Mock(), render_origami_plot=Mock(), notebook=Mock(),
        origami_identification_generation=0,
        origami_mirror_all_templates=tk.BooleanVar(interpreter, False),
        pixel_size_nm=tk.DoubleVar(interpreter, 100),
        origami_template_result_view=tk.StringVar(interpreter, ''),
        origami_plot_option=tk.StringVar(interpreter, ''),
        identify_origamis=Mock(), _identify_origami_worker=Mock())
    PaintAnalysisApp._install_origami_analysis(app, payload)
    assert app.origami_mirror_all_templates.get()
    assert app.pixel_size_nm.get() == 1
    assert app.origami_multi_template_counts == {'A': 1}
    assert app.origami_identification_params['identification_generation'] == 1
    assert app.origami_multi_template_results['A']['params']['identification_generation'] == 1
    assert app.origami_multi_template_overlay_results['A']['identification_generation'] == 1
    assert app.origami_multi_template_overlay_results['A']['result'].origami_count == 1
    app.identify_origamis.assert_not_called()
    app._identify_origami_worker.assert_not_called()
    app.render_origami_plot.assert_called_once()
    app._after_load.assert_called_once_with(payload['state']['loaded'], render_raw=False)
    payload['state']['origami_multi_template_counts']['A'] = 99
    app._after_load.reset_mock()
    with pytest.raises(ValueError, match='counts'):
        PaintAnalysisApp._install_origami_analysis(app, payload)
    app._after_load.assert_not_called()


def test_lazy_overlay_uses_current_session_id_not_saved_run_id():
    state = fixture()['state']
    app = SimpleNamespace(**state)
    app.origami_identification_generation = 1
    app.origami_loaded_source_path = Path('/missing/source.hdf5')
    app.origami_loaded_source_label = 'restored source'
    app.origami_template_result_view = SimpleNamespace(get=lambda: 'A')
    app.status = Mock()
    app._run_worker = lambda worker: worker()
    app._overlay_origami_worker = Mock()
    for name, value in dict(rows=2, columns=2, spacing_x_nm=10, spacing_y_nm=10,
                            g5m_sigma_min_nm=1, g5m_sigma_max_nm=8, g5m_min_locs=20,
                            g5m_bic_patience=3, site_radius_nm=5, allow_mirror=False,
                            overlay_pixel_nm=.5, overlay_padding_nm=20, overlay_blur_nm=1).items():
        setattr(app, 'origami_' + name, SimpleNamespace(get=lambda value=value: value))
    assert app.origami_identification_params['identification_generation'] == 42
    PaintAnalysisApp.overlay_origamis(app)
    args = app._overlay_origami_worker.call_args.args
    assert args[3]['identification_generation'] == 1
    assert args[3]['template_name'] == 'A'


def test_cached_overlay_is_installed_without_building_again():
    state = fixture()['state']
    app = SimpleNamespace(**state)
    app.origami_result = None
    app.origami_result_render_settings = None
    app.origami_identification_generation = 3
    app.origami_template_result_view = SimpleNamespace(get=lambda: 'A')
    app._plot_origami_analysis = Mock()
    app.overlay_origamis = Mock()
    PaintAnalysisApp._auto_build_active_template_overlay(app)
    app.overlay_origamis.assert_not_called()
    restored = app._plot_origami_analysis.call_args.args[0]
    assert restored['identification_generation'] == 3
    assert restored['result'] is state['origami_multi_template_overlay_results']['A']['result']


def test_loading_progress_tracks_large_arrays_and_shared_objects(tmp_path):
    data = np.arange(400_000, dtype=np.float64)
    path = tmp_path / 'progress.paintanalysis'
    save_analysis_session(path, {'large': data, 'same': data, 'table': pd.DataFrame({'x': data[:20]})})
    updates = []
    loaded = load_analysis_session(path, {}, progress_callback=updates.append)
    assert updates[0] == 0 and updates[-1] == 100
    assert updates == sorted(set(updates))
    assert sum(0 < percent < 90 for percent in updates) >= 3
    assert loaded['large'] is loaded['same']
    np.testing.assert_array_equal(loaded['large'], data)


def test_empty_analysis_progress_completes(tmp_path):
    path = tmp_path / 'empty.paintanalysis'
    save_analysis_session(path, {})
    updates = []
    assert load_analysis_session(path, {}, progress_callback=updates.append) == {}
    assert updates[0] == 0 and updates[-1] == 100


def test_large_arrays_can_load_from_disk_cache_without_changing_archive(tmp_path):
    data = np.arange(40_000, dtype=np.float64)
    path = tmp_path / 'mapped.paintanalysis'
    save_analysis_session(path, {'large': data, 'same': data})
    before = path.read_bytes()
    cache = tmp_path / 'cache'
    loaded = load_analysis_session(path, {}, array_cache_dir=cache)
    assert isinstance(loaded['large'], np.memmap)
    assert loaded['same'] is loaded['large']
    assert not loaded['large'].flags.writeable
    np.testing.assert_array_equal(loaded['large'], data)
    assert path.read_bytes() == before
    files = list(cache.rglob('arrays.bin'))
    assert len(files) == 1
    mtime = files[0].stat().st_mtime_ns
    again = load_analysis_session(path, {}, array_cache_dir=cache)
    assert files[0].stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(again['large'], data)


def test_cached_source_tables_keep_mapped_columns(tmp_path):
    import pandas as pd
    data = np.arange(40_000, dtype=np.float64)
    table = pd.DataFrame({'x': data, 'y': data + 1}, copy=False)
    path = tmp_path / 'table.paintanalysis'
    save_analysis_session(path, {'table': table})
    restored = load_analysis_session(path, {}, array_cache_dir=tmp_path / 'cache')['table']
    pd.testing.assert_frame_equal(restored, table)
    for name in table:
        column = restored[name].to_numpy(copy=False)
        assert not column.flags.writeable
        while getattr(column, 'base', None) is not None and not isinstance(column, np.memmap):
            column = column.base
        assert isinstance(column, np.memmap), 'Source table copied the mapped column into RAM'


def test_reopening_archive_rebuilds_only_current_scratch_and_reports_progress(tmp_path):
    import gc
    path = tmp_path / 'cached-progress.paintanalysis'
    cache = tmp_path / 'cache'
    save_analysis_session(path, {'a': np.arange(100_000, dtype=float)})
    first = load_analysis_session(path, {}, array_cache_dir=cache)
    first_folder = Path(first['a'].filename).parent
    del first
    gc.collect()
    assert not first_folder.exists()
    progress = []
    result = load_analysis_session(path, {}, array_cache_dir=cache, progress_callback=progress.append)
    assert progress == sorted(progress)
    assert progress[-1] == 100
    assert any(90 <= value < 100 for value in progress)
    np.testing.assert_equal(result['a'], np.arange(100_000))


def test_archive_closures_do_not_retain_arrays_until_gc(tmp_path):
    import gc
    import weakref
    path = tmp_path / 'release.paintanalysis'
    enabled = gc.isenabled()
    gc.disable()
    try:
        data = np.arange(100_000)
        reference = weakref.ref(data)
        save_analysis_session(path, {'array': data})
        del data
        assert reference() is None, 'Save closure retained input array'
        loaded = load_analysis_session(path, {})
        reference = weakref.ref(loaded['array'])
        del loaded
        assert reference() is None, 'Decode closure retained loaded array'
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize('preload', [0, 64 * 1024 * 1024])
def test_packed_archive_preserves_orders_dtypes_sharing_and_one_mapping(tmp_path, monkeypatch, preload):
    import analysis_session
    monkeypatch.setattr(analysis_session, 'ARCHIVE_PRELOAD_BYTES', preload)
    structured = np.zeros(5000, dtype=[('µm', '>f8'), ('id', '<i8')])
    structured['µm'] = np.arange(5000) / 7
    arrays = [np.arange(40_000, dtype='>f8').reshape(200, 200),
              np.asfortranarray(np.arange(40_000).reshape(200, 200)),
              structured, np.full(9000, 'µ', dtype='U3')]
    path = tmp_path / 'orders.paintanalysis'
    save_analysis_session(path, {'arrays': arrays, 'shared': arrays[1],
                                 'mixed': (None, True, 42, 'text', arrays[0])})
    original = np.memmap
    calls = []
    def mapped(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(np, 'memmap', mapped)
    progress = []
    result = load_analysis_session(path, {}, progress_callback=progress.append,
                                   array_cache_dir=tmp_path / 'cache')
    assert len(calls) == 1
    assert progress == sorted(set(progress))
    assert progress[0] == 0 and progress[-1] == 100
    for expected, actual in zip(arrays, result['arrays']):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        assert not actual.flags.writeable
    assert result['arrays'][1].flags.f_contiguous
    assert result['shared'] is result['arrays'][1]
    assert result['mixed'][:4] == (None, True, 42, 'text')
    assert result['mixed'][4] is result['arrays'][0]


def test_truncated_packed_array_is_rejected_and_scratch_released(tmp_path):
    import gc
    import io
    path = tmp_path / 'truncated.paintanalysis'
    array = io.BytesIO()
    np.save(array, np.arange(40_000), allow_pickle=False)
    with ZipFile(path, 'w') as archive:
        archive.writestr('arrays/0.npy', array.getvalue()[:-8])
        archive.writestr('manifest.json', json.dumps({
            'format': 'paint-analysis-session', 'version': 1, 'root': {'ref': 0},
            'nodes': [{'kind': 'array', 'file': 'arrays/0.npy'}]}))
    with pytest.raises(ValueError, match='Invalid numeric array'):
        load_analysis_session(path, {}, array_cache_dir=tmp_path / 'cache')
    gc.collect()
    assert not list((tmp_path / 'cache').iterdir())
