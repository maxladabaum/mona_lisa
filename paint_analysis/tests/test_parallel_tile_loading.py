from threading import Event, Lock, get_ident
import gc
import weakref

import numpy as np
import pytest

import tile_checkpoint
from analysis_session import ArchivePrefetchLimit, load_analysis_session, save_analysis_session
from tile_checkpoint import TileCheckpoint


class Projection:
    ready = True

    def __call__(self, manifest):
        pass


def test_archive_reads_overlap_before_either_tile_is_decoded(tmp_path, monkeypatch):
    store = TileCheckpoint(tmp_path, 'concurrent-reads', {})
    bounds = (0, 1, 0, 1)
    for index in range(4):
        store.save(index, bounds, 'single', {'core_count': index})
    original = store._read_tile_bytes
    entered = [Event(), Event()]
    caller = get_ident()
    threads = set()
    lock = Lock()

    def read(index):
        with lock:
            threads.add(get_ident())
        if index < 2:
            entered[index].set()
            assert entered[1 - index].wait(5), 'Archives were read one at a time'
        return original(index)

    monkeypatch.setattr(store, '_read_tile_bytes', read)
    reports = []
    store.report = reports.append
    with store.parallel_read(range(4), Projection, processes=False):
        assert [store.load(i, bounds, 'single')['core_count'] for i in range(4)] == list(range(4))
    assert len(threads) == 2 and caller not in threads
    assert any('tiles 1, 2 (2 workers)' in message for message in reports)


def test_two_decoders_overlap_but_deliver_in_order_and_bound_queue(tmp_path, monkeypatch):
    caller = get_ident()
    reports, decoded, threads = [], [], set()
    store = TileCheckpoint(tmp_path, 'parallel', {}, lambda message: reports.append(get_ident()))
    bounds = (0, 1, 0, 1)
    for index in range(8):
        store.save(index, bounds, 'single', {'core_count': index})
    original = tile_checkpoint.load_analysis_session
    second_finished = Event()
    lock = Lock()
    active = peak = 0

    def load(path, *args, **kwargs):
        nonlocal active, peak
        index = int(path.stem.split('-')[-1])
        with lock:
            active += 1
            peak = max(peak, active)
            threads.add(get_ident())
        try:
            if index == 0:
                assert second_finished.wait(5), 'Two tile decoders did not overlap'
            result = original(path, *args, **kwargs)
            with lock:
                decoded.append(index)
            if index == 1:
                second_finished.set()
            return result
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(tile_checkpoint, 'load_analysis_session', load)
    with store.parallel_read(range(8), Projection, processes=False):
        reader = store._parallel_reader
        actual = []
        for index in range(8):
            actual.append(store.load(index, bounds, 'single')['core_count'])
            assert len(reader.pending) <= 2
    assert actual == list(range(8))
    assert sorted(decoded) == actual  # Each archive decoded once.
    assert decoded.index(1) < decoded.index(0)
    assert len(threads) == peak == 2
    assert caller not in threads
    assert set(reports) == {caller}
    assert store._parallel_reader is None
    assert not reader.pending
    assert all(not thread.is_alive() for thread in reader.pool._threads)


def test_parallel_reader_handles_skipped_missing_corrupt_and_foreign_tiles(tmp_path):
    store = TileCheckpoint(tmp_path, 'parallel', {})
    bounds = (0, 1, 0, 1)
    for index in (0, 1, 3, 4, 5):
        store.save(index, bounds, 'single', {'core_count': index})
    store.path(1).write_bytes(b'incomplete zip')
    with store.parallel_read(range(6), Projection, processes=False):
        assert store.load(0, bounds, 'single') == {'core_count': 0}
        assert store.load(1, bounds, 'single') is None
        assert store.load(2, bounds, 'single') is None
        assert store.load(3, bounds, 'single') == {'core_count': 3}
        assert store.load(5, bounds, 'single') == {'core_count': 5}
        assert store.load(4, (9, 10, 0, 1), 'single') is None


def test_parallel_cleanup_releases_speculative_results_after_pause_or_error(tmp_path, monkeypatch):
    store = TileCheckpoint(tmp_path, 'parallel', {})
    bounds = (0, 1, 0, 1)
    for index in range(5):
        store.save(index, bounds, 'single', {'array': np.arange(2000)})
    refs = []
    original = tile_checkpoint.load_analysis_session

    def load(*args, **kwargs):
        result = original(*args, **kwargs)
        refs.append(weakref.ref(result['payload']['array']))
        return result

    monkeypatch.setattr(tile_checkpoint, 'load_analysis_session', load)
    with pytest.raises(RuntimeError, match='pause'):
        with store.parallel_read(range(5), Projection, processes=False):
            store.load(0, bounds, 'single')
            reader = store._parallel_reader
            raise RuntimeError('pause')
    gc.collect()
    assert refs and all(ref() is None for ref in refs)
    assert not reader.pending
    assert all(not thread.is_alive() for thread in reader.pool._threads)
    assert len(list(tmp_path.glob('*.paintanalysis'))) == 5


def test_large_tile_falls_back_before_allocating_arrays_in_worker(tmp_path, monkeypatch):
    store = TileCheckpoint(tmp_path, 'parallel', {})
    bounds = (0, 1, 0, 1)
    store.save(0, bounds, 'single', {'array': np.arange(2000)})
    original = np.load
    decoded_threads = []
    def load(*args, **kwargs):
        decoded_threads.append(get_ident())
        return original(*args, **kwargs)
    monkeypatch.setattr(np, 'load', load)
    monkeypatch.setattr(tile_checkpoint, 'PARALLEL_TILE_LIMITS', (1024 * 1024, 1024))
    with store.parallel_read([0], Projection, processes=False):
        actual = store.load(0, bounds, 'single')
        assert not store._parallel_reader.pending
    np.testing.assert_array_equal(actual['array'], np.arange(2000))
    assert decoded_threads == [get_ident()]


def test_large_metadata_is_rejected_before_json_decode(tmp_path, monkeypatch):
    import analysis_session
    path = tmp_path / 'large.paintanalysis'
    save_analysis_session(path, {'metadata': ['long text' * 20] * 50})
    def fail(*args, **kwargs):
        raise AssertionError('Expanded large metadata in a parallel worker')
    monkeypatch.setattr(analysis_session.json, 'loads', fail)
    with pytest.raises(ArchivePrefetchLimit, match='metadata'):
        load_analysis_session(path, {}, prefetch_limits=(1024, 1024))


def test_parallel_reader_propagates_storage_errors(tmp_path, monkeypatch):
    store = TileCheckpoint(tmp_path, 'parallel', {})
    bounds = (0, 1, 0, 1)
    store.save(0, bounds, 'single', {})
    def fail(*args, **kwargs):
        raise OSError(13, 'permission denied')
    monkeypatch.setattr(store, '_read_tile_bytes', fail)
    with store.parallel_read([0], Projection, processes=False):
        with pytest.raises(OSError, match='permission denied'):
            store.load(0, bounds, 'single')


def test_projection_snapshot_is_immutable_and_keeps_first_available_reference(tmp_path):
    from copy import deepcopy
    from dataclasses import fields
    from test_tile_checkpoint import run_fixture
    from test_tiled_aggregation import equal
    from tiled_aggregation import StreamingTileResults
    live, _, original = run_fixture()
    bounds = (0, 1, 0, 1)
    store = TileCheckpoint(tmp_path, 'parallel', live._analysis_record_types())
    with StreamingTileResults(tmp_path / 'actual', multi=True) as writer, \
            StreamingTileResults(tmp_path / 'expected', multi=True) as serial:
        unprimed = writer.checkpoint_projection()
        assert not unprimed.ready
        for index in range(4):
            payload = deepcopy(original)
            for item in payload['templates']:
                item['picks'].alignment_reference_image = (np.empty((0, 0)) if index == 0
                                                           else np.full((8, 8), index, dtype=float))
                item['params']['static'] = np.full((40, 40), index)
            store.save(index, bounds, 'multi', payload)
            serial.append(payload)
        original_bytes = [store.path(index).read_bytes() for index in range(4)]
        store.manifest_filter = writer.project_checkpoint
        with store.parallel_read(range(4), writer.checkpoint_projection, processes=False):
            writer.append(store.load(0, bounds, 'multi'))
            snapshot = writer.checkpoint_projection()
            assert snapshot.ready and not unprimed.ready
            assert all(item[2] is None for item in snapshot.templates)
            for index in range(1, 4):
                writer.append(store.load(index, bounds, 'multi'))
            assert all(item[2] is None for item in snapshot.templates)
            assert all(item[2] is not None for item in writer.checkpoint_projection().templates)
        actual, expected = writer.finish(), serial.finish()
        for left, right in zip(actual.pop('templates'), expected.pop('templates')):
            for field in fields(left['picks']):
                equal(getattr(left['picks'], field.name), getattr(right['picks'], field.name))
            equal(left['params'], right['params'])
        equal(actual, expected)
        assert original_bytes == [store.path(index).read_bytes() for index in range(4)]


def test_failed_process_pool_falls_back_without_losing_tiles(tmp_path, monkeypatch):
    from concurrent.futures.process import BrokenProcessPool
    store = TileCheckpoint(tmp_path, 'parallel', {})
    bounds = (0, 1, 0, 1)
    for index in range(3):
        store.save(index, bounds, 'single', {'core_count': index})
    caller = get_ident()
    original = tile_checkpoint.load_analysis_session
    def load(*args, **kwargs):
        if get_ident() != caller:
            raise BrokenProcessPool('simulated worker exit')
        return original(*args, **kwargs)
    monkeypatch.setattr(tile_checkpoint, 'load_analysis_session', load)
    with store.parallel_read(range(3), Projection, processes=False):
        assert [store.load(index, bounds, 'single')['core_count'] for index in range(3)] == [0, 1, 2]
        assert store._parallel_reader.disabled


def test_spawned_processes_preserve_real_classification_records_and_exit(tmp_path):
    from dataclasses import fields
    from pathlib import Path
    import os
    import subprocess
    import sys
    from test_tile_checkpoint import run_fixture
    from test_tiled_aggregation import equal
    from tiled_aggregation import StreamingTileResults

    live, _, payload = run_fixture()
    store = TileCheckpoint(tmp_path, 'spawn', live._analysis_record_types())
    bounds = (0, 1, 0, 1)
    for index in range(3):
        store.save(index, bounds, 'multi', payload)
    before = [store.path(index).read_bytes() for index in range(3)]
    script = tmp_path / 'spawn_check.py'
    script.write_text('''import sys
sys.modules['readline'] = None
import os
import multiprocessing
import time
from pathlib import Path
from paint_analysis_gui import PaintAnalysisApp
import tile_checkpoint
from tile_checkpoint import TileCheckpoint
from tiled_aggregation import StreamingTileResults
from analysis_session import save_analysis_session

original_read = tile_checkpoint._read_bounded_archive
def concurrent_read(path):
    if multiprocessing.current_process().name != 'MainProcess':
        path.with_suffix('.reading').touch()
        deadline = time.monotonic() + 15
        while len(list(path.parent.glob('*.reading'))) < 2:
            if time.monotonic() > deadline:
                raise AssertionError('Process workers did not read archives concurrently')
            time.sleep(.01)
    return original_read(path)
tile_checkpoint._read_bounded_archive = concurrent_read

def main():
    folder = Path(sys.argv[1])
    checkpoint = TileCheckpoint(folder, 'spawn', PaintAnalysisApp._analysis_record_types(None))
    with StreamingTileResults(folder / 'parallel-cache', multi=True) as writer:
        checkpoint.manifest_filter = writer.project_checkpoint
        with checkpoint.parallel_read(range(3), writer.checkpoint_projection, processes=True):
            for index in range(3):
                writer.append(checkpoint.load(index, (0, 1, 0, 1), 'multi'))
            workers = tuple(checkpoint._parallel_reader.pool._processes.values())
            assert len(workers) == 2
            assert all(worker.pid != os.getpid() for worker in workers)
            assert len(list(folder.glob('*.reading'))) == 2
            checkpoint.finish_parallel_read()
            assert all(not worker.is_alive() for worker in workers)
        save_analysis_session(folder / 'parallel.paintanalysis', writer.finish())

if __name__ == '__main__':
    main()
''')
    env = dict(os.environ, PYTHONPATH=str(Path(tile_checkpoint.__file__).parent))
    completed = subprocess.run([sys.executable, str(script), str(tmp_path)], env=env,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    actual = load_analysis_session(tmp_path / 'parallel.paintanalysis', live._analysis_record_types())
    with StreamingTileResults(tmp_path / 'serial-cache', multi=True) as writer:
        for index in range(3):
            writer.append(payload)
        expected = writer.finish()
    for left, right in zip(actual.pop('templates'), expected.pop('templates')):
        for field in fields(left['picks']):
            equal(getattr(left['picks'], field.name), getattr(right['picks'], field.name))
        equal(left['params'], right['params'])
    equal(actual, expected)
    assert before == [store.path(index).read_bytes() for index in range(3)]


@pytest.mark.parametrize('enabled', [False, True, None])
def test_gui_uses_selected_tile_loading_mode(tmp_path, monkeypatch, enabled):
    from contextlib import contextmanager
    from copy import deepcopy
    from unittest.mock import Mock
    from test_tile_checkpoint import run_fixture
    live, run, payload = run_fixture()
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    if enabled is None:
        live.__dict__.pop('_parallel_saved_tile_loading_enabled', None)
    else:
        live._parallel_saved_tile_loading_enabled = enabled
    chosen = []

    def tracking(name, original):
        @contextmanager
        def wrapped(self, *args, **kwargs):
            chosen.append(name)
            if name == 'parallel':
                kwargs['processes'] = False
            with original(self, *args, **kwargs):
                yield
        return wrapped

    monkeypatch.setattr(TileCheckpoint, 'parallel_read', tracking('parallel', TileCheckpoint.parallel_read))
    monkeypatch.setattr(TileCheckpoint, 'prefetch', tracking('read-ahead', TileCheckpoint.prefetch))
    _, result = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert chosen == ['read-ahead' if enabled is False else 'parallel']
    np.testing.assert_array_equal(result['counts'], [24, 24])
