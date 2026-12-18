from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile, ZIP_STORED
import gc
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import analysis_session
import restart_cache as cache


@pytest.fixture(autouse=True)
def no_disk_reserve_for_small_fixtures(monkeypatch):
    monkeypatch.setattr(cache, 'MINIMUM_FREE_BYTES', 0)


def test_prepared_results_round_trip_without_array_extraction(tmp_path, monkeypatch):
    from test_analysis_session import fixture, RECORDS
    payload = fixture()
    shared = np.arange(200_000, dtype=np.float64)
    payload['state']['test_shared'] = [shared, shared]
    progress = []
    cache.write_restart_cache(tmp_path, payload, progress.append)
    path = tmp_path / cache.CACHE_FILENAME
    with ZipFile(path) as archive:
        assert all(m.compress_type == ZIP_STORED for m in archive.infolist())
    original_open = ZipFile.open
    reads = []
    def metadata_only(self, member, *args, **kwargs):
        name = member if isinstance(member, str) else member.filename
        reads.append(name)
        assert name == 'manifest.json', 'Fast restart must not extract array ZIP members'
        return original_open(self, member, *args, **kwargs)
    monkeypatch.setattr(ZipFile, 'open', metadata_only)
    percentages = []
    restored = cache.read_restart_cache(tmp_path, RECORDS, percentages.append)
    assert reads == ['manifest.json']
    assert percentages[-1] == 100 and percentages == sorted(set(percentages))
    assert progress == sorted(progress) and progress[-1] >= shared.nbytes
    assert restored['state']['test_shared'][0] is restored['state']['test_shared'][1]
    assert isinstance(restored['state']['test_shared'][0], np.memmap)
    assert restored['state']['test_shared'][0].ctypes.data % 64 == 0
    np.testing.assert_array_equal(restored['state']['test_shared'][0], shared)
    pd.testing.assert_frame_equal(restored['state']['loaded'].locs, payload['state']['loaded'].locs)
    assert restored['state']['loaded'].locs is restored['state']['corrected_locs']
    assert restored['state']['origami_multi_template_counts'] == {'A': 1}
    assert restored['state']['origami_type_count_order'] == ['Unclassified', 'A']
    assert set(p.name for p in tmp_path.iterdir()) == {cache.CACHE_FILENAME, 'cache.lock'}


def test_arrays_preserve_dtypes_shapes_and_writes_do_not_change_snapshot(tmp_path):
    values = dict(big_endian=np.arange(24, dtype='>f8').reshape(6, 4),
                  fortran=np.asfortranarray(np.arange(20).reshape(5, 4)),
                  empty=np.empty((0, 3)), scalar=np.array(42),
                  unicode=np.array(['µ', 'hello']), object=np.array([None, 'x'], dtype=object),
                  structured=np.array([(3, 4.5)], dtype=[('n', '<i4'), ('x', '<f8')]))
    cache.write_restart_cache(tmp_path, values)
    restored = cache.read_restart_cache(tmp_path, {})
    for name, value in values.items():
        np.testing.assert_array_equal(restored[name], value)
        assert restored[name].dtype == value.dtype
        assert restored[name].shape == value.shape
    assert restored['fortran'].flags.f_contiguous
    restored['big_endian'][0, 0] = 999
    assert cache.read_restart_cache(tmp_path, {})['big_endian'][0, 0] == 0


def test_refresh_and_clear_keep_live_views_valid_and_no_history(tmp_path):
    saved = tmp_path / 'user.paintanalysis'
    saved.write_bytes(b'user save')
    cache.write_restart_cache(tmp_path, {'x': np.arange(1000)})
    live = cache.read_restart_cache(tmp_path, {})['x'][10:20]
    cache.write_restart_cache(tmp_path, {'x': np.arange(1000) + 100})
    np.testing.assert_array_equal(live, np.arange(10, 20))
    new = cache.read_restart_cache(tmp_path, {})['x']
    assert new[0] == 100
    cache.clear_restart_cache(tmp_path)
    assert cache.cache_status(tmp_path) is None
    np.testing.assert_array_equal(new, np.arange(1000) + 100)
    assert saved.read_bytes() == b'user save'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['cache.lock', 'user.paintanalysis']


def test_disk_reserve_refuses_refresh_and_preserves_previous(tmp_path, monkeypatch):
    cache.write_restart_cache(tmp_path, {'x': 1})
    before = (tmp_path / cache.CACHE_FILENAME).read_bytes()
    monkeypatch.setattr(cache, 'MINIMUM_FREE_BYTES', 16 * 1024**3)
    monkeypatch.setattr(analysis_session.shutil, 'disk_usage', lambda p: SimpleNamespace(free=15 * 1024**3))
    with pytest.raises(OSError, match='16 GiB free'):
        cache.write_restart_cache(tmp_path, {'x': np.ones(10)})
    assert (tmp_path / cache.CACHE_FILENAME).read_bytes() == before
    assert not list(tmp_path.glob('*.tmp'))


def test_failed_write_removes_partial_file_and_preserves_previous(tmp_path):
    cache.write_restart_cache(tmp_path, {'x': 1})
    def fail(size):
        if size > 1_000_000:
            raise OSError('simulated interrupted write')
    with pytest.raises(OSError, match='interrupted write'):
        cache.write_restart_cache(tmp_path, {'x': np.ones(300_000)}, fail)
    assert cache.read_restart_cache(tmp_path, {}) == {'x': 1}
    assert not list(tmp_path.glob('*.tmp'))


def test_exclusive_operations_and_cleanup_after_interrupted_process(tmp_path):
    cache.write_restart_cache(tmp_path, {'x': 1})
    with cache.cache_lock(tmp_path):
        with pytest.raises(ValueError, match='another app instance'):
            cache.clear_restart_cache(tmp_path)
    orphan = tmp_path / f'.{cache.CACHE_FILENAME}.old.tmp'
    orphan.write_bytes(b'incomplete')
    cache.cleanup_interrupted_restart_cache(tmp_path)
    assert not orphan.exists()
    assert cache.read_restart_cache(tmp_path, {}) == {'x': 1}
    assert not orphan.exists()


def test_cache_works_in_a_fresh_process(tmp_path):
    cache.write_restart_cache(tmp_path, {'x': np.arange(10_000, dtype=np.int32)})
    script = '''
import sys
sys.modules['readline'] = None
from restart_cache import read_restart_cache
import numpy as np
value = read_restart_cache(sys.argv[1], {})['x']
assert isinstance(value, np.memmap)
np.testing.assert_array_equal(value, np.arange(10_000, dtype=np.int32))
'''
    env = dict(os.environ, PYTHONPATH=str(Path(cache.__file__).parent))
    subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env, check=True,
                   capture_output=True, timeout=30)


def test_invalid_or_compressed_cache_is_rejected(tmp_path):
    path = tmp_path / cache.CACHE_FILENAME
    analysis_session.save_analysis_session(path, {'x': np.arange(10)})
    with pytest.raises(ValueError, match='Unsupported restart cache'):
        cache.read_restart_cache(tmp_path, {})
    analysis_session.save_analysis_session(path, {'x': np.arange(10)}, archive_comment=cache.CACHE_COMMENT)
    with pytest.raises(ValueError, match='uncompressed'):
        cache.read_restart_cache(tmp_path, {})
    cache.write_restart_cache(tmp_path, {'x': np.arange(10)})
    data = bytearray(path.read_bytes())
    data[:4] = b'BAD!'
    path.write_bytes(data)
    with pytest.raises(ValueError, match='array header'):
        cache.read_restart_cache(tmp_path, {})


def test_opt_in_close_caches_before_destroying_and_failure_keeps_open(monkeypatch):
    from paint_analysis_gui import PaintAnalysisApp
    import paint_analysis_gui as gui
    app = SimpleNamespace(origami_multi_template_results={'A': {}},
        fast_restart_on_close=Mock(get=lambda: True), _origami_analysis_io=Mock(), destroy=Mock())
    prompt = Mock(side_effect=AssertionError('The opted-in cache action replaces the save prompt'))
    monkeypatch.setattr(gui.messagebox, 'askyesnocancel', prompt)
    PaintAnalysisApp._on_close(app)
    app._origami_analysis_io.assert_called_once_with(loading=False, close_after_save=True, restart_cache=True)
    app.destroy.assert_not_called()
    app._analysis_restart_cache = True
    app._close_after_analysis_save = True
    app.status = Mock()
    monkeypatch.setattr(gui.messagebox, 'showerror', Mock())
    PaintAnalysisApp._complete_origami_analysis_io(app, Path('current.paintanalysis'), False, None, 'disk full')
    app.destroy.assert_not_called()
    assert not app.analysis_io_busy


def test_successful_cached_close_and_restore_do_not_delete_cache(tmp_path):
    from paint_analysis_gui import PaintAnalysisApp
    app = SimpleNamespace(origami_multi_template_results={'A': {}},
        fast_restart_on_close=Mock(get=lambda: True), _analysis_restart_cache=True,
        _close_after_analysis_save=True, status=Mock(), _refresh_restart_cache_status=Mock(),
        destroy=Mock(), _remember_file_dialog_dir=Mock())
    PaintAnalysisApp._complete_origami_analysis_io(app, tmp_path / cache.CACHE_FILENAME, False, None, None)
    app.destroy.assert_called_once()
    app._remember_file_dialog_dir.assert_not_called()
    cache.write_restart_cache(tmp_path, {'x': 1})
    app._restart_cache_directory = tmp_path
    app.fast_restart_cache_label = Mock()
    app.reopen_restart_cache_button = Mock()
    app._restoring_restart_cache = True
    PaintAnalysisApp._discard_restart_cache_for_new_analysis(app)
    assert cache.cache_status(tmp_path)
    app._restoring_restart_cache = False
    PaintAnalysisApp._discard_restart_cache_for_new_analysis(app)
    assert cache.cache_status(tmp_path) is None


def test_gui_cache_io_restores_current_view_without_reading_tile_folder(tmp_path, monkeypatch):
    import tkinter as tk
    import paint_analysis_gui as gui
    from test_classification_design import app_with_manifest
    old_root = tk._default_root
    try:
        live = app_with_manifest()
        live.origami_template_result_view.set('All templates')
        live.origami_plot_option.set('Origami type counts')
        live.origami_type_counts_show_all.set(True)
        live.origami_barcode_sort.set('ON-bit distance (closest first)')
        live._restart_cache_directory = tmp_path
        live.reopen_restart_cache_button = Mock()
        live._remember_file_dialog_dir = Mock()
        live._read_origami_analysis_file = Mock(side_effect=AssertionError('No ordinary archive/tile load'))
        live.destroy = Mock()
        live.winfo_toplevel = Mock()
        live._file_dialog_initial_dir = Mock(side_effect=AssertionError('No file dialog'))
        monkeypatch.setattr(gui, 'WorkspaceTab', Mock())
        for name in ('Label', 'Progressbar'):
            monkeypatch.setattr(gui.ttk, name, Mock())
        monkeypatch.setattr(gui.threading, 'Thread', lambda target, **kw: SimpleNamespace(start=target))
        errors = Mock()
        monkeypatch.setattr(gui.messagebox, 'showerror', errors)
        def deliver():
            while not live.worker_queue.empty():
                kind, payload = live.worker_queue.get_nowait()
                if kind == 'analysis_io':
                    live._complete_origami_analysis_io(*payload)
        live.cache_current_analysis()
        deliver()
        errors.assert_not_called()
        assert live.fast_restart_on_close.get()
        assert cache.cache_status(tmp_path)
        live.origami_type_counts_show_all.set(False)
        live.origami_barcode_sort.set('Manual / export order')
        live.reopen_cached_analysis()
        deliver()
        errors.assert_not_called()
        assert live.origami_type_counts_show_all.get()
        assert live.origami_barcode_sort.get() == 'ON-bit distance (closest first)'
        assert cache.cache_status(tmp_path)
        live._read_origami_analysis_file.assert_not_called()
        live._remember_file_dialog_dir.assert_not_called()
        live.clear_cached_analysis()
        assert cache.cache_status(tmp_path) is None
        assert not live.fast_restart_on_close.get()
        assert live.origami_multi_template_results
    finally:
        tk._default_root = old_root
        gc.collect()
