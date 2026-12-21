from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from threading import Event
import gc
import os
import subprocess
import sys

import numpy as np
import pytest

import parallel_tile_assembly as assembly
from analysis_session import load_analysis_session, save_analysis_session
from tile_checkpoint import TileCheckpoint
from tiled_aggregation import StreamingTileResults
from test_tile_checkpoint import run_fixture
from test_tiled_aggregation import equal
from test_analysis_view_restore import restore_tk_default_root


@pytest.fixture(autouse=True)
def collect_gui_fixtures_on_main_thread():
    gc.collect()
    yield
    gc.collect()


def fixture(tmp_path, multi=True, count=5):
    live, _, original = run_fixture()
    store = TileCheckpoint(tmp_path, 'shards', live._analysis_record_types())
    store._test_app = live  # Keep Tk fixtures alive on their creating thread.
    bounds = [(0, 1, 0, 1)] * count
    payloads = []
    for index in range(count):
        payload = deepcopy(original)
        for item in payload['templates']:
            item['picks'].alignment_reference_image = (np.empty((0, 0)) if index == 0 else np.full((3, 4), index, dtype=float))
            item['params']['classification_scores'] = tuple(float(index) for _ in item['picks'].regions)
            item['params']['classification_template_probability_vectors'] = tuple(
                (index / 10, 1 - index / 10) for _ in item['picks'].regions)
            item['params']['identification_generation'] = 10
        if not multi:
            payload = dict(picks=payload['templates'][0]['picks'], core_count=20 + index)
        payloads.append(payload)
        store.save(index, bounds[index], 'multi' if multi else 'single', payload)
    return store, bounds, payloads


def same_result(actual, expected, multi):
    if multi:
        for a, b in zip(actual['templates'], expected['templates']):
            assert a['name'] == b['name']
            for field in fields(a['picks']):
                equal(getattr(a['picks'], field.name), getattr(b['picks'], field.name))
            equal(a['params'], b['params'])
        equal({k: v for k, v in actual.items() if k != 'templates'},
              {k: v for k, v in expected.items() if k != 'templates'})
    else:
        for field in fields(actual['picks']):
            equal(getattr(actual['picks'], field.name), getattr(expected['picks'], field.name))


@pytest.mark.parametrize('multi', [True, False])
def test_free_worker_prepares_later_tiles_before_earlier_tile_finishes(tmp_path, monkeypatch, multi):
    store, bounds, payloads = fixture(tmp_path, multi)
    original = assembly._prepare_saved_tile
    later_finished = Event()
    completion = []
    def prepare(*args):
        index = args[4]
        if index == 1:
            assert later_finished.wait(10), 'Scheduler waited for the earlier tile instead of refilling a free worker'
        result = original(*args)
        completion.append(index)
        if index == 3:
            later_finished.set()
        return result
    monkeypatch.setattr(assembly, '_prepare_saved_tile', prepare)
    with StreamingTileResults(tmp_path / 'actual', multi) as writer:
        summary = assembly.restore_sharded_tiles(store, range(5), bounds, writer, generation=10, processes=False)
        assert summary['indices'] == list(range(5))
        assert completion.index(3) < completion.index(1)
        actual = writer.finish()
        assert len(list(writer.directory.glob('worker-*/arrays.bin'))) == 2
    with StreamingTileResults(tmp_path / 'expected', multi) as writer:
        for payload in payloads:
            writer.append(payload)
        expected = writer.finish()
    same_result(actual, expected, multi)
    if multi:
        np.testing.assert_equal(actual['templates'][0]['picks'].alignment_reference_image, np.ones((3, 4)))


def test_partial_load_skips_corrupt_foreign_and_missing_tiles_in_original_order(tmp_path):
    store, bounds, payloads = fixture(tmp_path, count=6)
    store.path(1).write_bytes(b'broken archive')
    store.path(2).unlink()
    save_analysis_session(store.path(3), dict(run_id='foreign', index=3, bounds=bounds[3], mode='multi', payload=payloads[3]))
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.paintanalysis')}
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        summary = assembly.restore_sharded_tiles(store, range(6), bounds, writer,
                                                generation=10, window_limit=2, processes=False)
        assert summary['indices'] == [0, 4]
        actual = writer.finish()
    with StreamingTileResults(tmp_path / 'expected', True) as writer:
        for index in (0, 4):
            writer.append(payloads[index])
        same_result(actual, writer.finish(), True)
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob('*.paintanalysis')}


def test_large_tile_foreground_fallback_and_worker_failure_preserve_results(tmp_path, monkeypatch):
    from concurrent.futures.process import BrokenProcessPool
    store, bounds, payloads = fixture(tmp_path)
    original = assembly._prepare_saved_tile
    def prepare(*args):
        if args[4] == 1:
            return dict(status='large')
        if args[4] == 3:
            raise BrokenProcessPool('test worker exit')
        return original(*args)
    monkeypatch.setattr(assembly, '_prepare_saved_tile', prepare)
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        summary = assembly.restore_sharded_tiles(store, range(5), bounds, writer, generation=10, processes=False)
        assert summary['indices'] == list(range(5))
        actual = writer.finish()
    with StreamingTileResults(tmp_path / 'expected', True) as writer:
        for payload in payloads:
            writer.append(payload)
        same_result(actual, writer.finish(), True)


def test_shard_maps_keep_scratch_until_last_result_view_is_released(tmp_path):
    store, bounds, _ = fixture(tmp_path, count=3)
    writer = StreamingTileResults(tmp_path / 'actual', True)
    folder = writer.directory
    with writer:
        assembly.restore_sharded_tiles(store, range(3), bounds, writer, generation=10, processes=False)
        result = writer.finish()
    store.manifest_filter = None
    retained = np.asarray(result['templates'][0]['picks'].regions[-1])
    del writer, result
    gc.collect()
    assert folder.exists()
    assert list(folder.glob('worker-*/arrays.bin'))
    del retained
    gc.collect()
    assert not folder.exists()


def test_shard_storage_errors_propagate_without_changing_checkpoints(tmp_path, monkeypatch):
    from tiled_aggregation import _ArrayStore
    store, bounds, _ = fixture(tmp_path, count=3)
    before = [store.path(i).read_bytes() for i in range(3)]
    original = _ArrayStore.put
    def put(self, value, memo):
        if self.external:
            raise OSError(28, 'no space for prepared tile')
        return original(self, value, memo)
    monkeypatch.setattr(_ArrayStore, 'put', put)
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        with pytest.raises(OSError, match='no space'):
            assembly.restore_sharded_tiles(store, range(3), bounds, writer, generation=10, processes=False)
    assert before == [store.path(i).read_bytes() for i in range(3)]


def test_spawned_workers_prepare_shards_and_merge_exact_results(tmp_path):
    store, bounds, payloads = fixture(tmp_path, count=4)
    script = tmp_path / 'check_shards.py'
    script.write_text('''import sys
sys.modules['readline'] = None
from pathlib import Path
from paint_analysis_gui import PaintAnalysisApp
from tile_checkpoint import TileCheckpoint
from tiled_aggregation import StreamingTileResults
from parallel_tile_assembly import restore_sharded_tiles
from analysis_session import save_analysis_session

def main():
    root = Path(sys.argv[1])
    checkpoint = TileCheckpoint(root, 'shards', PaintAnalysisApp._analysis_record_types(None))
    with StreamingTileResults(root / 'actual', True) as writer:
        summary = restore_sharded_tiles(checkpoint, range(4), [(0, 1, 0, 1)] * 4,
                                        writer, generation=10, processes=True)
        assert summary['indices'] == list(range(4))
        assert len(list(writer.directory.glob('worker-*/arrays.bin'))) == 2
        save_analysis_session(root / 'combined.paintanalysis', writer.finish())
if __name__ == '__main__':
    main()
''')
    env = dict(os.environ, PYTHONPATH=str(Path(assembly.__file__).parent))
    process = subprocess.run([sys.executable, str(script), str(tmp_path)], env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    actual = load_analysis_session(tmp_path / 'combined.paintanalysis', store.record_types)
    with StreamingTileResults(tmp_path / 'expected', True) as writer:
        for payload in payloads:
            writer.append(payload)
        same_result(actual, writer.finish(), True)


@pytest.mark.parametrize('indexed', [True, False])
def test_final_merge_copies_independent_ranges_concurrently_and_reports_on_caller(tmp_path, monkeypatch, indexed):
    import tiled_aggregation
    from threading import get_ident, Lock, current_thread
    store, bounds, payloads = fixture(tmp_path, count=4)
    if not indexed:
        monkeypatch.setattr(tiled_aggregation, 'SHARD_COPY_INDEX_LIMIT', 0)
    caller = get_ident()
    threads = set()
    lock, both = Lock(), Event()
    original = Path.open
    class Reader:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def __getattr__(self, key):
            return getattr(self.stream, key)
        def read(self, *args):
            with lock:
                threads.add(get_ident())
                if len(threads) == 2:
                    both.set()
            assert both.wait(5), 'Final merge did not copy independent ranges concurrently'
            return self.stream.read(*args)
    def open_file(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        if (path.parent.name.startswith('worker-') and args and args[0] == 'rb'
                and current_thread().name.startswith('tile-array-merge')):
            assert kwargs.get('buffering') == 0
            return Reader(stream)
        return stream
    updates = []
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        assembly.restore_sharded_tiles(store, range(4), bounds, writer, generation=10, processes=False)
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'open', open_file)
            result = writer.finish(copy_progress=lambda done, total, message: updates.append((done, total, get_ident())))
        assert len(threads) == 2 and caller not in threads
        assert updates and updates[-1][0] == updates[-1][1]
        assert all(thread == caller for _, _, thread in updates)
    with StreamingTileResults(tmp_path / 'expected', True) as writer:
        for payload in payloads:
            writer.append(payload)
        same_result(result, writer.finish(), True)


def test_incomplete_shard_does_not_publish_partial_combined_arrays(tmp_path, monkeypatch):
    import tiled_aggregation
    monkeypatch.setattr(tiled_aggregation, 'working_cache_parent', lambda directory, *args: directory)
    store, bounds, _ = fixture(tmp_path, count=3)
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        assembly.restore_sharded_tiles(store, range(3), bounds, writer, generation=10, processes=False)
        lane = next(writer.directory.glob('worker-*/arrays.bin'))
        with lane.open('r+b') as stream:
            stream.truncate(0)
        with pytest.raises(OSError, match='Incomplete working array data'):
            writer.finish()
        assert not list(writer.directory.glob('combined-rows*.bin'))
        assert not writer.finished_rows


def test_shard_geometry_validation_remains_mandatory(tmp_path):
    store, bounds, payloads = fixture(tmp_path, count=3)
    payloads[1]['templates'][0]['picks'].template_points_nm += 1
    store.save(1, bounds[1], 'multi', payloads[1])
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        with pytest.raises(ValueError, match='same theoretical template'):
            assembly.restore_sharded_tiles(store, range(3), bounds, writer, generation=10, processes=False)


def test_fast_shard_quota_rolls_back_only_current_tile_and_falls_back(tmp_path, monkeypatch):
    store, bounds, payloads = fixture(tmp_path, count=4)
    fast = tmp_path / 'fast'
    monkeypatch.setattr(assembly, 'working_cache_parent', lambda *args: fast)
    monkeypatch.setattr(assembly, 'FAST_SHARD_BYTES', 4096)
    with StreamingTileResults(tmp_path / 'actual', True) as writer:
        assembly.restore_sharded_tiles(store, range(4), bounds, writer, generation=10, processes=False)
        assert writer._shard_scratch is not None
        assert all(p.stat().st_size <= 2048 for p in writer._shard_scratch.directory.glob('worker-*/arrays.bin'))
        assert list(writer.directory.glob('worker-*/arrays.bin'))
        actual = writer.finish()
    with StreamingTileResults(tmp_path / 'expected', True) as writer:
        for payload in payloads:
            writer.append(payload)
        same_result(actual, writer.finish(), True)


def test_fast_lane_overflow_preserves_previously_prepared_tile_bytes(tmp_path):
    from tiled_aggregation import _CheckpointProjection
    store, bounds, _ = fixture(tmp_path, count=3)
    fast, fallback = tmp_path / 'fast-lane', tmp_path / 'fallback-lane'
    projection = _CheckpointProjection(True, None)
    args = (store.record_types, projection, store.run_id)
    first = assembly._prepare_saved_tile(store.path(1), *args, 1, bounds[1], True, [(fast, None)], 10)
    assert first['status'] == 'ready'
    before = (fast / 'arrays.bin').read_bytes()
    second = assembly._prepare_saved_tile(store.path(2), *args, 2, bounds[2], True,
                                          [(fast, len(before) + 1), (fallback, None)], 10)
    assert second['status'] == 'ready' and second['fast_full']
    assert (fast / 'arrays.bin').read_bytes() == before
    assert (fallback / 'arrays.bin').stat().st_size > 0


def test_gui_completed_folder_uses_workers_for_combining_not_parent_append(tmp_path, monkeypatch):
    from unittest.mock import Mock
    live, run, payload = run_fixture()
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    normal_appends, worker_appends = [], []
    original = StreamingTileResults.append
    def append(self, payload):
        (worker_appends if self._preparing_shard else normal_appends).append(self.directory)
        return original(self, payload)
    monkeypatch.setattr(StreamingTileResults, 'append', append)
    # Force threads for deterministic, instrumentable worker calls in this test.
    monkeypatch.setattr(assembly, '_can_spawn_tile_workers', lambda: False)
    _, loaded = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert len(normal_appends) == 1  # The seed establishes settings once.
    assert len(worker_appends) == 1  # The second tile is combined by a worker.
    np.testing.assert_equal(loaded['counts'], [24, 24])
