"""Atomic per-tile recovery archives, tied to a self-contained run snapshot."""
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from zipfile import BadZipFile
import os
import time
import shutil
import sys
import multiprocessing

from analysis_session import ArchivePrefetchLimit, load_analysis_session, save_analysis_session


_DEFERRED = object()
PARALLEL_TILE_LIMITS = (32 * 1024 * 1024, 64 * 1024 * 1024)  # JSON / expanded arrays per tile.


def _read_bounded_archive(path):
    limit = 64 * 1024 * 1024
    try:
        if path.stat().st_size > limit:
            return None
        with path.open('rb') as stream:
            data = stream.read(limit + 1)
        return data if len(data) <= limit else None
    except FileNotFoundError:
        return None


def _load_parallel_tile(path, record_types, projection, limits, data=None):
    """Spawn-safe job: no GUI, open writer, callback, or source table is sent."""
    if data is None:
        data = _read_bounded_archive(path)
    if data is None:
        return None  # None survives process serialization as a fallback marker.
    try:
        return load_analysis_session(path, record_types, manifest_filter=projection,
                                     archive_data=data, prefetch_limits=limits)
    except ArchivePrefetchLimit:
        return None


def _can_spawn_tile_workers():
    main_path = getattr(sys.modules.get('__main__'), '__file__', None)
    return (multiprocessing.current_process().name == 'MainProcess'
            and bool(main_path) and not main_path.startswith('<')
            and not getattr(sys, 'frozen', False))


class _ParallelTileReader:
    """Keep at most two decoded tiles ahead, with immutable projection settings."""
    def __init__(self, checkpoint, indices, projection_factory, processes=None):
        self.checkpoint = checkpoint
        self.order = tuple(map(int, indices))
        self.positions = {index: position for position, index in enumerate(self.order)}
        self.projection_factory = projection_factory
        self.processes = _can_spawn_tile_workers() if processes is None else processes
        self.pool = (ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'))
                     if self.processes else ThreadPoolExecutor(max_workers=2, thread_name_prefix='saved-tile'))
        self.pending = {}
        self.announced = False
        self.disabled = False

    def _read(self, index, projection):
        data = self.checkpoint._read_tile_bytes(index)
        if data is None:
            return None
        return _load_parallel_tile(self.checkpoint.path(index), self.checkpoint.record_types,
                                   projection, PARALLEL_TILE_LIMITS, data)

    def _discard_pending(self):
        for future in self.pending.values():
            future.cancel()
        if self.pending:
            wait(tuple(self.pending.values()))
        # Unconsumed speculative errors must not replace a caller's error.
        self.pending.clear()

    def _fill(self, position, projection):
        for index in self.order[position:position + 2]:
            if len(self.pending) == 2:
                break
            if index not in self.pending:
                if self.processes:
                    # Each worker reads its own archive concurrently. Sending
                    # paths instead of compressed bytes also avoids copying
                    # whole ZIPs through the multiprocessing pipe.
                    self.pending[index] = self.pool.submit(
                        _load_parallel_tile, self.checkpoint.path(index),
                        self.checkpoint.record_types, projection, PARALLEL_TILE_LIMITS)
                else:
                    self.pending[index] = self.pool.submit(self._read, index, projection)

    def take(self, index):
        if self.disabled:
            return _DEFERRED
        projection = self.projection_factory()
        # The first accepted tile establishes static settings and references.
        # Queuing earlier would repeatedly decode every template image.
        if not projection.ready or index not in self.positions:
            self._discard_pending()
            return _DEFERRED
        if not self.announced:
            self.checkpoint.report('Reading and decoding saved tiles in parallel (2 workers)…')
            self.announced = True
        position = self.positions[index]
        try:
            if index not in self.pending:
                self._discard_pending()  # A skipped/out-of-order request cannot grow the queue.
                self._fill(position, projection)
            batch = ', '.join(str(tile + 1) for tile in self.pending)
            self.checkpoint.report(f'Parallel tile loading: tiles {batch} (2 workers)…')
            record = self.pending.pop(index).result()
            if record is None:
                # Release speculative results before loading an unusually large tile.
                self._discard_pending()
            else:
                self._fill(position + 1, projection)
            return record if record is not None else _DEFERRED
        except BrokenProcessPool:
            self.disabled = True
            self.close()
            self.checkpoint.report('Parallel tile workers stopped; continuing with the single-tile reader.')
            return _DEFERRED

    def close(self):
        try:
            self._discard_pending()
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)


class LowSystemDiskSpaceError(RuntimeError):
    """Stop before starting more work when macOS has little swap headroom."""


def check_system_disk_headroom(minimum_bytes=2 * 1024 ** 3):
    # Check the startup data volume even when checkpoints live externally.
    if sys.platform != 'darwin':
        return
    free = shutil.disk_usage(Path.home()).free
    if free < minimum_bytes:
        raise LowSystemDiskSpaceError(
            f'Analysis stopped before starting another tile: the startup disk has only '
            f'{free / 1024 ** 3:.2f} GiB free (minimum {minimum_bytes / 1024 ** 3:.0f} GiB). '
            'macOS needs startup-disk space for swap even with checkpoints on an external drive. '
            'Completed tile checkpoints are retained. Free startup-disk space, then resume '
            'the same checkpoint folder. This check cannot guarantee enough memory for every tile.')


@contextmanager
def checkpoint_lock(directory):
    """OS locks are released if the process crashes; no stale lock cleanup needed."""
    with (Path(directory) / 'run.lock').open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                handle.write(b'0')
                handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('This checkpoint folder is already in use by another analysis.') from exc
        yield


def load_checkpoint_run(directory, record_types):
    run = load_analysis_session(Path(directory) / 'run.paintanalysis', record_types)
    validate_checkpoint_run(run)
    return run


def validate_checkpoint_run(run):
    if not isinstance(run, dict) or run.get('checkpoint_version') != 1:
        raise ValueError('Not a supported tiled-analysis checkpoint folder.')
    if not all(key in run for key in ('run_id', 'analysis', 'context')):
        raise ValueError('The tiled-analysis checkpoint is incomplete.')
    if not isinstance(run['analysis'], dict) or not isinstance(run['context'], dict):
        raise ValueError('The tiled-analysis checkpoint has invalid source/settings data.')


class TileCheckpoint:
    def __init__(self, directory, run_id, record_types, report=lambda message: None, array_cache_dir=None):
        self.directory = Path(directory)
        self.run_id = run_id
        self.record_types = record_types
        self.report = report
        self.array_cache_dir = array_cache_dir
        self.manifest_filter = None

    def path(self, index):
        return self.directory / f'tile-{index:08d}.paintanalysis'

    @contextmanager
    def parallel_read(self, indices, projection_factory, *, processes=None):
        reader = _ParallelTileReader(self, indices, projection_factory, processes)
        self._parallel_reader = reader
        try:
            yield
        finally:
            self.finish_parallel_read()

    def finish_parallel_read(self):
        reader = self.__dict__.get('_parallel_reader')
        self._parallel_reader = None
        if reader is not None:
            reader.close()

    @contextmanager
    def prefetch(self, indices):
        """Overlap one bounded compressed read with decoding the current tile."""
        order = list(map(int, indices))
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='tile-read-ahead') as pool:
            self._read_ahead = dict(pool=pool, order=order, positions={v: i for i, v in enumerate(order)},
                                    index=None, future=None)
            try:
                yield
            finally:
                future = self._read_ahead['future']
                if future is not None:
                    future.cancel()
                self._read_ahead = None

    def _read_tile_bytes(self, index):
        return _read_bounded_archive(self.path(index))

    def load(self, index, bounds, mode):
        path = self.path(index)
        if not path.exists():
            return None
        try:
            started = time.monotonic()
            last_percent = -10

            def progress(percent):
                nonlocal last_percent
                if percent >= last_percent + 10 or percent == 100:
                    last_percent = percent
                    self.report(f'Reading saved tile {index + 1}: {percent}%')

            parallel = self.__dict__.get('_parallel_reader')
            if parallel is not None:
                progress(0)
            record = parallel.take(index) if parallel is not None else _DEFERRED
            loaded_parallel = record is not _DEFERRED
            archive_data = None
            ahead = self.__dict__.get('_read_ahead')
            if ahead is not None:
                progress(0)
                if ahead['index'] == index:
                    archive_data = ahead['future'].result()
                else:
                    if ahead['future'] is not None:
                        ahead['future'].cancel()
                    archive_data = self._read_tile_bytes(index)
                position = ahead['positions'].get(index, len(ahead['order'])) + 1
                ahead['index'], ahead['future'] = None, None
                if position < len(ahead['order']):
                    ahead['index'] = ahead['order'][position]
                    ahead['future'] = ahead['pool'].submit(self._read_tile_bytes, ahead['index'])

            if record is _DEFERRED:
                record = load_analysis_session(path, self.record_types, array_cache_dir=self.array_cache_dir,
                                               progress_callback=progress, manifest_filter=self.manifest_filter,
                                               archive_data=archive_data)
            else:
                progress(100)
            if (record['run_id'] != self.run_id or record['index'] != index
                    or tuple(record['bounds']) != tuple(bounds) or record['mode'] != mode):
                raise ValueError('Tile belongs to a different run or geometry.')
            if loaded_parallel:
                self.report(f'Restored saved tile {index + 1} from parallel reader.')
            else:
                self.report(f'Read saved tile {index + 1} in {time.monotonic() - started:.1f}s.')
            return record['payload']
        except OSError as exc:
            if self.array_cache_dir is not None or exc.errno in {12, 13, 24, 28, 30}:
                raise OSError(f"Cannot create preview cache in {self.array_cache_dir or self.directory}: {exc}. Original checkpoints are unchanged.") from exc
            self.report(f'Skipping unreadable checkpoint for tile {index + 1}: {exc}')
            return None
        except (ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
            self.report(f'Skipping unreadable checkpoint for tile {index + 1}: {exc}')
            return None

    def save(self, index, bounds, mode, payload):
        from tiled_aggregation import compact_checkpoint_payload
        try:
            save_analysis_session(self.path(index), dict(run_id=self.run_id, index=index,
                                  bounds=tuple(bounds), mode=mode, payload=compact_checkpoint_payload(payload)))
        except OSError as exc:
            raise OSError(f'Could not checkpoint tile {index + 1} in {self.directory}. '
                          f'Previously saved tiles are retained; free space and resume. {exc}') from exc
        self.report(f'Checkpoint saved: tile {index + 1} — {self.directory}')
