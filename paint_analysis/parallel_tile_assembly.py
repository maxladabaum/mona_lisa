"""Completion-driven tile preparation with private worker files and ordered metadata."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from zipfile import BadZipFile
import multiprocessing

import numpy as np

from tile_checkpoint import _load_parallel_tile, _can_spawn_tile_workers, PARALLEL_TILE_LIMITS
from tiled_aggregation import StreamingTileResults, ShardCapacityError
from session_cache import working_cache_parent, TransientArrayCache


FAST_SHARD_BYTES = 8 * 1024**3


def _summary(payload, multi):
    if multi:
        return dict(candidates=int(np.sum(payload['counts'])) + int(payload['unclassified_count'])
                    + int(payload.get('suppressed_duplicate_count', 0)), rejected=0, centers=[])
    picks = payload['picks']
    count = int(payload['core_count'])
    return dict(candidates=count, rejected=count - picks.accepted_count,
                centers=[np.median(region, axis=0) for region, accepted
                         in zip(picks.regions, picks.accepted_mask) if bool(accepted)])


def _set_generation(payload, multi, generation):
    if multi:
        for item in payload['templates']:
            item['params']['identification_generation'] = generation


def _prepare_saved_tile(path, record_types, projection, run_id, index, bounds, multi, lane, generation):
    """Read, validate, deduplicate and write arrays entirely inside one worker."""
    try:
        record = _load_parallel_tile(path, record_types, projection, PARALLEL_TILE_LIMITS)
        if record is None:
            return dict(status='large')
        if (record['run_id'] != run_id or record['index'] != index
                or tuple(record['bounds']) != tuple(bounds) or record['mode'] != ('multi' if multi else 'single')):
            raise ValueError('Tile belongs to a different run or geometry.')
        payload = record['payload']
    except OSError as exc:
        if exc.errno in {12, 13, 24, 28, 30}:
            raise
        return dict(status='skipped', message=str(exc))
    except (ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        return dict(status='skipped', message=str(exc))
    _set_generation(payload, multi, generation)
    summary = _summary(payload, multi)
    # No scratch owner is created in the child: the parent owns these two lanes
    # until the last resulting mmap view is released. Writers never share a lane.
    fast_full = False
    for directory, limit in lane:
        directory = Path(directory)
        path = directory / 'arrays.bin'
        original_size = path.stat().st_size if path.exists() else 0
        try:
            with StreamingTileResults(directory, multi, shard=True, shard_limit=limit) as writer:
                writer.append(payload)
                shard = writer.export_shard()
            break
        except ShardCapacityError:
            fast_full = True
            # Older tiles in this lane remain valid. Remove only this job's
            # incomplete append, then prepare its still-decoded data externally.
            with path.open('r+b') as stream:
                stream.truncate(original_size)
    else:
        raise RuntimeError('No tile working storage is available.')
    return dict(status='ready', shard=shard, summary=summary, fast_full=fast_full)


def restore_sharded_tiles(checkpoint, indices, lattice, writer, *, generation=None,
                          window_limit=None, progress=None, processes=None):
    """Prepare two tiles concurrently; refill a free lane without waiting for order.

    Only lightweight metadata adoption is ordered. Bound speculative metadata to
    eight tiles, and leave unusually large tiles on the foreground streaming path.
    """
    checkpoint.finish_parallel_read()
    if writer.tiles:
        raise ValueError('Parallel restoration requires an empty result builder.')
    checkpoint.manifest_filter = writer.project_checkpoint
    multi = writer.multi
    mode = 'multi' if multi else 'single'
    order = tuple(map(int, indices))
    available = {p.name for p in checkpoint.directory.glob('tile-*.paintanalysis')}
    order = tuple(index for index in order if checkpoint.path(index).name in available)
    result = dict(indices=[], candidates=0, rejected=0, centers=[])
    def account(index, summary):
        result['indices'].append(index)
        result['candidates'] += summary['candidates']
        result['rejected'] += summary['rejected']
        result['centers'].extend(summary['centers'])
    def full():
        return window_limit is not None and len(result['indices']) >= window_limit
    def load_foreground(index, *, streamed=False):
        previous_cache = checkpoint.array_cache_dir
        if streamed and previous_cache is None:
            checkpoint.array_cache_dir = writer.directory / 'large-tile-input'
        try:
            payload = checkpoint.load(index, lattice[index], mode)
        finally:
            checkpoint.array_cache_dir = previous_cache
        if payload is not None:
            _set_generation(payload, multi, generation)
            summary = _summary(payload, multi)
            writer.append(payload)
            account(index, summary)
    # One seed establishes shared settings and geometry. No other tile's heavy
    # preparation depends on the immediately preceding tile after this point.
    cursor = 0
    while cursor < len(order) and not writer.tiles:
        load_foreground(order[cursor])
        cursor += 1
    if cursor == len(order) or full():
        return result
    processes = _can_spawn_tile_workers() if processes is None else processes
    fast_parent = working_cache_parent(writer.directory, FAST_SHARD_BYTES)
    fast = TransientArrayCache(fast_parent) if fast_parent != writer.directory else None
    writer._shard_scratch = fast
    lanes = [[(writer.directory / f'worker-{slot}', None)] for slot in range(2)]
    if fast is not None:
        lanes = [[(fast.directory / f'worker-{slot}', FAST_SHARD_BYTES // 2), *fallback]
                 for slot, fallback in enumerate(lanes)]
        checkpoint.report('Using bounded internal-SSD working files for parallel tile preparation.')
    pool = (ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'))
            if processes else ThreadPoolExecutor(max_workers=2, thread_name_prefix='tile-prepare'))
    pending, ready = {}, {}
    next_position = cursor
    completed = cursor
    broken = False
    checkpoint.report('Preparing saved tiles independently: parallel reading, decoding and combining…')
    def submit(slot):
        nonlocal next_position
        if next_position >= len(order) or next_position - cursor >= 8 or full():
            return
        # Do not speculate past the requested number of valid windows. Missing
        # or corrupt archives advance cursor and open another slot as needed.
        if window_limit is not None and next_position - cursor >= window_limit - len(result['indices']):
            return
        position = next_position
        next_position += 1
        index = order[position]
        future = pool.submit(_prepare_saved_tile, checkpoint.path(index), checkpoint.record_types,
                             writer.checkpoint_projection(), checkpoint.run_id, index, lattice[index], multi,
                             lanes[slot], generation)
        pending[future] = (position, slot)
    try:
        for slot in range(2):
            submit(slot)
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                position, slot = pending.pop(future)
                ready[position] = future.result()
                if ready[position].get('fast_full') and len(lanes[slot]) > 1:
                    lanes[slot] = lanes[slot][1:]
                completed += 1
                index = order[position]
                checkpoint.report(f'Prepared tile {index + 1}; {completed}/{len(order)} saved tiles processed in parallel.')
                if progress is not None:
                    progress(completed, len(order))
                # Refill immediately, even if an earlier tile is still running.
                submit(slot)
            while cursor in ready and not full():
                value = ready.pop(cursor)
                index = order[cursor]
                if value['status'] == 'ready':
                    writer.adopt_shard(value['shard'])
                    account(index, value['summary'])
                elif value['status'] == 'large':
                    checkpoint.report(f'Tile {index + 1} exceeds the parallel memory budget; streaming this tile.')
                    load_foreground(index, streamed=True)
                else:
                    checkpoint.report(f"Skipping unreadable checkpoint for tile {index + 1}: {value['message']}")
                cursor += 1
            if full():
                break
            occupied = {slot for _, slot in pending.values()}
            for slot in range(2):
                if slot not in occupied:
                    submit(slot)
    except BrokenProcessPool:
        broken = True
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        pending.clear()
        ready.clear()
    if broken:
        checkpoint.report('Parallel preparation workers stopped; restoring remaining tiles from their checkpoints.')
        for index in order[cursor:]:
            if full():
                break
            load_foreground(index)
    return result
