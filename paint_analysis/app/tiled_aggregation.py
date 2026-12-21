"""Incremental tiled results: keep metadata in memory and numeric data on disk."""
from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass, fields
from pathlib import Path
import hashlib
import heapq
import itertools
import math
import time
import queue
from crash_tracking import record as record_diagnostic
from session_cache import TransientArrayCache, track_mapped_array, temporary_working_directory, working_cache_parent

import numpy as np
import pandas as pd

from origami_analysis import OrigamiPickResult
from analysis_session import ProjectedNumericArray


SEQUENCE_PARAMS = (
    'classification_observed_digital_states', 'classification_exact_digital_match',
    'classification_lattice_precision', 'classification_empty_cell_fraction',
    'classification_bright_cell_probability', 'classification_cell_pattern_correlation',
    'classification_cell_agreement', 'classification_monte_carlo_posterior',
    'classification_monte_carlo_log_bayes_factor', 'classification_scores',
    'classification_dispositions', 'classification_qc_eligible',
    'classification_lookup_eligible', '_alignment_accepted_mask',
    'classification_winner_margins', 'classification_runner_up_templates',
    'classification_template_probabilities', 'classification_raw_template_probabilities',
    'classification_template_probability_vectors', 'classification_raw_template_probability_vectors',
    'classification_crop_retained_fraction', 'classification_logical_bit_probabilities',
    'digital_group_localization_evidence', 'digital_group_prominences', 'digital_pixel_probabilities',
)


# Per-candidate numeric metadata must stay on disk too: hundreds of templates
# otherwise retain millions of Python floats/row tuples during assembly and save.
BOOL_SEQUENCE_PARAMS = {
    'classification_observed_digital_states', 'classification_exact_digital_match',
    'classification_qc_eligible', 'classification_lookup_eligible', '_alignment_accepted_mask',
}
DISK_SEQUENCE_PARAMS = set(SEQUENCE_PARAMS) - {
    'classification_dispositions', 'classification_runner_up_templates',
}


def _sequence_dtype(name):
    return np.dtype(bool if name in BOOL_SEQUENCE_PARAMS else np.float64)


_SCALAR_TYPES = frozenset((type(None), bool, int, float, complex, str, bytes))
SHARD_COPY_INDEX_LIMIT = 250_000


class ShardCapacityError(RuntimeError):
    """A bounded fast-storage lane is full; retry this tile on the checkpoint drive."""


def _source_ordered_ranges(plans, source):
    """Merge append-only row histories with one pending range per history.

    A large run must not fall back to rereading the source for every output
    column. This heap stays bounded by the number of histories, not tile count.
    """
    def history(destination, chunks):
        for chunk in chunks:
            length = math.prod(chunk.shape) * chunk.dtype.itemsize
            if length and chunk.source == source:
                yield chunk.offset, length, destination
            destination += length
    merged = heapq.merge(*(history(start, chunks) for _, start, _, _, chunks in plans))
    for (start, length), entries in itertools.groupby(merged, key=lambda entry: entry[:2]):
        yield start, length, [entry[2] for entry in entries]


def compact_checkpoint_payload(payload):
    """Pack numeric classification sequences without changing live results."""
    if 'templates' not in payload:
        return payload
    matrices = {}
    templates = []
    for item in payload['templates']:
        params = dict(item['params'])
        for key in DISK_SEQUENCE_PARAMS:
            if key in params:
                array = np.ascontiguousarray(params[key], dtype=_sequence_dtype(key))
                signature = (array.shape, array.dtype, hashlib.sha256(memoryview(array.reshape(-1)).cast('B')).digest())
                params[key] = matrices.setdefault(signature, array)
        templates.append(dict(item, params=params))
    result = dict(payload, templates=templates)
    # The root settings sometimes refer back to the same templates. Rebind
    # that alias too so the original JSON matrices are not serialized again.
    if isinstance(payload.get('params'), dict) and payload['params'].get('templates') is payload['templates']:
        result['params'] = dict(payload['params'], templates=templates)
    return result


@dataclass
class _ArrayRef:
    offset: int
    shape: tuple
    dtype: np.dtype
    source: Path | None = None

    @property
    def key(self):
        return self.source, self.offset, self.shape, self.dtype


@dataclass
class _ObjectArrayRef:
    shape: tuple
    values: list


@dataclass
class _LiteralTuple:
    """Immutable scalar metadata needs neither decoding nor a second copy."""
    values: tuple

    def __iter__(self):
        return iter(self.values)


class _ArrayStore:
    """One shared file for variable-size region, history, and parameter arrays."""
    def __init__(self, directory, *, external=False, maximum_size=None):
        self.path = directory / 'arrays.bin'
        self.path.touch()
        self.size = self.path.stat().st_size if external else 0
        self.external = external
        self.maximum_size = maximum_size
        self.buffer = None
        self.buffers = {}
        self.writer = None
        self.retained = []

    @contextmanager
    def writing(self):
        # One buffered stream per tile. ndarray.tofile bypasses Python buffering
        # and performs seek/flush work for each tiny array on external drives.
        with self.path.open('ab', buffering=1024 * 1024) as handle:
            self.writer = handle
            try:
                yield
            finally:
                self.writer = None
                self.retained.clear()

    def put(self, value, memo):
        if isinstance(value, np.ndarray):
            key = id(value)
            if key in memo:
                return memo[key]
            # Classification parameters also expose shared arrays through fresh
            # row views. Recognize the same memory layout, not just object IDs.
            layout = ('layout', value.__array_interface__['data'][0],
                      value.shape, value.strides, value.dtype)
            if not value.dtype.hasobject and layout in memo:
                return memo[layout]
            self.retained.append(value)  # Prevent temporary-array ID reuse within this tile.
            if value.dtype.hasobject:
                # Object values are metadata, never raw Python pointers on disk.
                result = _ObjectArrayRef(value.shape, [self.put(item, memo) for item in value.flat])
                memo[key] = result
                return result
            offset = (self.size + 63) // 64 * 64
            if self.maximum_size is not None and offset + value.nbytes > self.maximum_size:
                raise ShardCapacityError('Fast tile working storage is full.')
            if self.writer is None:
                raise RuntimeError('Array storage requires an active tile write.')
            self.writer.write(b'\0' * (offset - self.size))
            if value.nbytes:
                self.writer.write(memoryview(np.ascontiguousarray(value)).cast('B'))
            self.size = offset + value.nbytes
            result = _ArrayRef(offset, value.shape, value.dtype, self.path if self.external else None)
            memo[key] = result
            memo[layout] = result
            return result
        if isinstance(value, (dict, tuple, list)):
            key = id(value)
            if key in memo:
                return memo[key]
            # Shared classification vectors and template metadata can be nested
            # Python containers, too. Copying them for every template grows RAM
            # throughout a saved run even though numeric arrays live on disk.
            self.retained.append(value)
            if isinstance(value, tuple) and all(map(_SCALAR_TYPES.__contains__, map(type, value))):
                result = _LiteralTuple(value)
            elif isinstance(value, dict):
                result = {key: self.put(item, memo) for key, item in value.items()}
            else:
                result = type(value)(self.put(item, memo) for item in value)
            memo[key] = result
            return result
        return value

    def get(self, value, memo=None):
        if isinstance(value, _LiteralTuple):
            return value.values
        if memo is None:
            memo = {}
        if not isinstance(value, (_ObjectArrayRef, _ArrayRef, dict, tuple, list)):
            return value
        key = id(value)
        if key in memo:
            return memo[key]
        if isinstance(value, _ObjectArrayRef):
            output = np.empty(value.shape, dtype=object)
            for index, item in enumerate(value.values):
                output.flat[index] = self.get(item, memo)
        elif isinstance(value, _ArrayRef):
            if not np.prod(value.shape, dtype=np.int64):
                output = np.empty(value.shape, dtype=value.dtype)
            else:
                if value.source is not None:
                    if value.source not in self.buffers:
                        self.buffers[value.source] = track_mapped_array(np.memmap(value.source, mode='r', dtype=np.uint8))
                    buffer = self.buffers[value.source]
                else:
                    if self.buffer is None:
                        self.buffer = track_mapped_array(np.memmap(self.path, mode='r', dtype=np.uint8))
                    buffer = self.buffer
                size = int(np.prod(value.shape)) * value.dtype.itemsize
                output = buffer[value.offset:value.offset + size].view(value.dtype).reshape(value.shape)
        elif isinstance(value, dict):
            output = {key: self.get(item, memo) for key, item in value.items()}
        else:
            output = type(value)(self.get(item, memo) for item in value)
        memo[key] = output
        return output


class _WriterPool:
    """Bound buffered writers and descriptors while reusing files across tiles."""
    def __init__(self):
        self.limit = 512
        try:
            import resource
            soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft > 0:
                self.limit = min(self.limit, max(16, (soft - 64) // 2))
        except (ImportError, ValueError):
            self.limit = 64
        self.handles = OrderedDict()

    def get(self, path):
        handle = self.handles.pop(path, None)
        if handle is None:
            if len(self.handles) >= self.limit:
                _, oldest = self.handles.popitem(last=False)
                oldest.close()
            handle = path.open('ab', buffering=64 * 1024)
        self.handles[path] = handle
        return handle

    def close_file(self, path):
        handle = self.handles.pop(path, None)
        if handle is not None:
            handle.close()

    def close(self):
        error = None
        while self.handles:
            _, handle = self.handles.popitem()
            try:
                handle.close()
            except OSError as exc:
                error = error or exc
        if error is not None:
            raise error


class _Rows:
    """Append rows without allocating the final array or keeping prior tiles."""
    def __init__(self, path, pool=None):
        self.path = path
        self.pool = pool
        self.shape = None
        self.dtype = None
        self.count = 0
        self.empty = None

    def append(self, value):
        value = np.asarray(value)
        if self.empty is None:
            self.empty = np.empty((0, *value.shape[1:]), dtype=value.dtype)
        if not len(value):
            return
        if value.dtype.hasobject:
            raise ValueError('A numeric tiled result unexpectedly contains object values.')
        if self.shape is None:
            self.shape, self.dtype = value.shape[1:], value.dtype
        if value.shape[1:] != self.shape or value.dtype != self.dtype:
            raise ValueError('Tile array shape or dtype changed during disk aggregation.')
        if value.nbytes:
            data = memoryview(np.ascontiguousarray(value)).cast('B')
            if self.pool is not None:
                self.pool.get(self.path).write(data)
            else:
                with self.path.open('ab') as handle:
                    handle.write(data)
        self.count += len(value)

    def finish(self):
        if self.pool is not None:
            self.pool.close_file(self.path)
        if not self.count:
            return self.empty
        shape = (self.count, *self.shape)
        if not np.prod(shape, dtype=np.int64):
            return np.empty(shape, dtype=self.dtype)
        return track_mapped_array(np.memmap(self.path, mode='r', dtype=self.dtype, shape=shape))


class _SharedRows:
    """Store each tile array once, then materialize each distinct row history once.

    Templates may share a field on some tiles but diverge on others. Referencing
    every chunk independently preserves that distinction without copying the
    shared prefix or retaining source arrays in RAM.
    """
    def __init__(self, path, store, finished):
        self.path, self.store, self.finished = path, store, finished
        self.chunks = []
        self.shape = self.dtype = None
        self.empty = None

    def append(self, value, memo):
        if value.dtype.hasobject:
            raise ValueError('A numeric tiled result unexpectedly contains object values.')
        if not len(value):
            # No detections may produce (0,) instead of (0, height, width).
            # Zero rows neither constrain nor change the populated row schema.
            if self.empty is None or value.ndim > self.empty.ndim:
                self.empty = np.empty(value.shape, dtype=value.dtype)
            return
        if self.shape is None:
            self.shape, self.dtype = value.shape[1:], value.dtype
        if value.shape[1:] != self.shape or value.dtype != self.dtype:
            raise ValueError(f'Tile field {self.path.stem}: expected rows {self.shape} / {self.dtype}, '
                             f'got {value.shape[1:]} / {value.dtype} during disk aggregation.')
        self.chunks.append(self.store.put(value, memo))

    def finish(self, progress=None):
        if not self.chunks:
            return self.empty
        key = tuple(chunk.key for chunk in self.chunks)
        if key not in self.finished:
            rows = _Rows(self.path)
            total = sum(int(np.prod(chunk.shape)) * chunk.dtype.itemsize for chunk in self.chunks)
            done = 0
            for chunk in self.chunks:
                value = self.store.get(chunk)
                # Bound each copy so a large tile cannot hide minutes of I/O
                # behind a single progress update. Slices remain disk-backed.
                row_bytes = max(1, int(np.prod(value.shape[1:])) * value.dtype.itemsize)
                step = max(1, (4 * 1024 * 1024) // row_bytes)
                if not len(value):
                    rows.append(value)
                for start in range(0, len(value), step):
                    block = value[start:start + step]
                    if progress is not None:
                        progress(done, total)
                    rows.append(block)
                    done += block.nbytes
            self.finished[key] = rows.finish()
            if progress is not None:
                progress(done, total)
        return self.finished[key]


class _Picks:
    _lists = {'regions', 'aligned_regions', 'expanded_aligned_regions', 'alignment_pose_history'}
    _density = {'density_image', 'density_contrast', 'density_component_labels'}
    _static_arrays = {'template_points_nm', 'alignment_reference_image'}

    def __init__(self, directory, store, pool, finished):
        self.directory, self.store, self.pool = directory, store, pool
        self.values, self.rows = {}, {}
        self.finished = finished
        self.extent = None
        self.grid = None

    def extend_list(self, name, value):
        # Optional expanded crops are usable only if every tile supplies them.
        if value is None:
            self.values[name] = None
        elif self.values.get(name, []) is not None:
            self.values.setdefault(name, []).extend(value)

    def append(self, picks, memo):
        grid = picks.template_points_nm
        if self.grid is None:
            self.grid = np.array(grid, copy=True)
        elif grid.shape != self.grid.shape or not np.allclose(grid, self.grid, rtol=0, atol=1e-9):
            raise ValueError('Tiled origami results must use the same theoretical template.')
        extent = picks.density_extent_nm
        if self.extent is None:
            self.extent = tuple(extent)
        else:
            old = self.extent
            self.extent = (min(old[0], extent[0]), max(old[1], extent[1]),
                           min(old[2], extent[2]), max(old[3], extent[3]))
        for field in fields(OrigamiPickResult):
            name = field.name
            value = getattr(picks, name)
            if name == 'density_extent_nm':
                continue
            if name in self._lists:
                if name == 'alignment_pose_history' and not value:
                    value = [[] for _ in picks.regions]
                if name == 'expanded_aligned_regions' and value is not None and len(value) != len(picks.regions):
                    value = None
                self.extend_list(name, self.store.put(value, memo))
            elif name == 'crop_extra_margin_nm':
                self.values[name] = min(self.values.get(name, value), value)
            elif name in self._density:
                self.values[name] = np.empty((0, 0), dtype=np.asarray(value).dtype)
            elif isinstance(value, np.ndarray) and name not in self._static_arrays:
                if name in {'orientation_scores', 'orientation_correlations', 'orientation_flipped', 'orientation_ambiguous'} and len(value) != len(picks.regions):
                    paired = name in {'orientation_scores', 'orientation_correlations'}
                    value = np.full((len(picks.regions), 2) if paired else (len(picks.regions),),
                                    np.nan if paired else False, dtype=float if paired else bool)
                if name == 'footprint_overlap_fraction' and len(value) != len(picks.regions):
                    value = np.zeros(len(picks.regions))
                if name not in self.rows:
                    self.rows[name] = _SharedRows(self.directory / f'{name}.bin', self.store, self.finished)
                self.rows[name].append(value, memo)
            elif (name not in self.values or
                  (name in self._static_arrays and isinstance(value, np.ndarray) and value.size
                   and isinstance(self.values[name], _ArrayRef)
                   and not np.prod(self.values[name].shape))):
                # An initial no-detection tile has no alignment reference image.
                # Take the first available reference from a later populated tile.
                self.values[name] = self.store.put(value, memo)

    def finish(self, status=None, memo=None):
        if status is not None:
            status('Opening shared regions and alignment history')
        values = self.store.get(self.values, memo)
        for name, rows in self.rows.items():
            if status is not None:
                status(f'Opening {name}')
            def copying(done, total, field=name):
                if status is not None:
                    status(f'Copying {field}: {done / 1048576:.1f}/{total / 1048576:.1f} MiB')
            values[name] = rows.finish(progress=copying if status is not None else None)
        values['density_extent_nm'] = self.extent
        return OrigamiPickResult(**values)


@dataclass(frozen=True)
class _CheckpointProjection:
    multi: bool
    templates: tuple | None

    @property
    def ready(self):
        return self.templates is not None

    def __call__(self, manifest):
        """Decode only fields consumed by this aggregate; inspection stays complete."""
        nodes = manifest['nodes']
        def fields(ref):
            return dict(nodes[ref['ref']]['values'])
        def clone(ref, values):
            nodes.append(dict(nodes[ref['ref']], values=values))
            return {'ref': len(nodes) - 1}
        numeric = {}
        def numeric_sequence(ref, dtype):
            if not isinstance(ref, dict):
                return ref
            index = ref['ref']
            key = (index, dtype)
            if key in numeric:
                return numeric[key]
            node = nodes[index]
            if node['kind'] not in ('tuple', 'list'):
                return ref
            if not any(map(dict.__instancecheck__, node['values'])):
                numeric[key] = ProjectedNumericArray(node['values'], (len(node['values']),), dtype)
                return numeric[key]
            rows = []
            width = None
            for row in node['values']:
                if not isinstance(row, dict):
                    return ref
                row_node = nodes[row['ref']]
                if row_node['kind'] not in ('tuple', 'list'):
                    return ref
                values = row_node['values']
                # C-level iteration avoids millions of Python predicate calls.
                # Referenced/mixed rows use the complete ordinary decoder.
                if any(map(dict.__instancecheck__, values)):
                    return ref
                if width is not None and len(values) != width:
                    return ref
                width = len(values)
                rows.append(values)
            shape = (len(rows), width) if rows else (0,)
            numeric[key] = ProjectedNumericArray(rows, shape, dtype)
            return numeric[key]
        root = fields(manifest['root'])
        payload_ref = root['payload']
        payload = fields(payload_ref)
        used = ({'templates', 'counts', 'unclassified_count', 'suppressed_duplicate_count',
                 'unclassified_centers_nm', 'unclassified_details'} if self.multi else {'picks', 'core_count'})
        # Top-level analysis settings/source summaries are never consumed by
        # aggregation, even for the first tile. They can reference every template.
        payload = {k: v for k, v in payload.items() if k in used}
        if self.templates is not None or self.multi:
            refs = nodes[payload['templates']['ref']]['values'] if self.multi else [None]
            updated = []
            for position, ref in enumerate(refs):
                item = fields(ref) if self.multi else dict(name='single', picks=payload['picks'])
                if self.templates is not None and (position >= len(self.templates) or item['name'] != self.templates[position][0]):
                    updated.append(ref)
                    continue  # append() reports changed template order/count.
                _, density_dtypes, reference_dtype = (self.templates[position] if self.templates is not None
                                                      else (None, (), None))
                picks_ref = item['picks']
                picks = fields(picks_ref)
                for field, dtype in density_dtypes:
                    picks[field] = np.empty((0, 0), dtype=dtype)
                if reference_dtype is not None:
                    picks['alignment_reference_image'] = np.empty((0, 0), dtype=reference_dtype)
                item['picks'] = clone(picks_ref, picks)
                if self.multi:
                    params_ref = item['params']
                    item['params'] = clone(params_ref, [
                        (k, numeric_sequence(v, _sequence_dtype(k)) if k in DISK_SEQUENCE_PARAMS else v)
                        for k, v in nodes[params_ref['ref']]['values']
                        if self.templates is None or k in SEQUENCE_PARAMS])
                    updated.append(clone(ref, list(item.items())))
                else:
                    payload['picks'] = item['picks']
            if self.multi:
                payload['templates'] = clone(payload['templates'], updated)
        root['payload'] = clone(payload_ref, list(payload.items()))
        manifest['root'] = clone(manifest['root'], list(root.items()))


class StreamingTileResults:
    """Append one tile, discard its payload, then expose combined disk-backed arrays.

    Cache files are disposable. The atomic per-tile archives remain the recovery
    authority, so interrupted builders are never mistaken for complete results.
    """
    def __init__(self, parent, multi, *, shard=False, shard_limit=None):
        parent = Path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        # Shard writers use a lane owned by the parent process's scratch cache.
        # One job at a time uses each lane, even if the process changes.
        self._scratch = None if shard else TransientArrayCache(parent)
        self.directory = parent if shard else self._scratch.directory
        self._preparing_shard = shard
        self.store = _ArrayStore(self.directory, external=shard, maximum_size=shard_limit)
        self.pool = _WriterPool()
        self.multi = multi
        self.templates = []
        self.finished_rows = {}
        self.names = None
        self.counts = None
        self.unclassified = self.suppressed = 0
        self.details = []
        self.centers = _Rows(self.directory / 'unclassified-centers.bin', self.pool)
        self.tiles = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.pool.close()
        except OSError:
            if exc_type is None:
                raise

    def append(self, payload):
        with self.store.writing():
            self._append(payload)

    def release_metadata(self):
        """Drop assembly bookkeeping after finish; returned mappings own their files."""
        self.pool.close()
        self.templates.clear()
        self.details.clear()
        self.finished_rows.clear()
        self.store.retained.clear()
        self.store.buffers.clear()
        self.store.buffer = None

    def checkpoint_projection(self):
        """Freeze only metadata needed for decoding; workers never access this writer."""
        templates = None
        if self.tiles:
            templates = []
            for name, target in zip(self.names, self.templates):
                values = target['picks'].values
                reference = values.get('alignment_reference_image')
                reference_dtype = (reference.dtype if isinstance(reference, _ArrayRef)
                                   and np.prod(reference.shape) else None)
                templates.append((name, tuple((field, values[field].dtype) for field in _Picks._density),
                                  reference_dtype))
            templates = tuple(templates)
        return _CheckpointProjection(self.multi, templates)

    def project_checkpoint(self, manifest):
        self.checkpoint_projection()(manifest)

    def _append(self, payload):
        items = payload['templates'] if self.multi else [dict(name='single', picks=payload['picks'], params={})]
        names = [item['name'] for item in items]
        if self.names is None:
            self.names = names
            for index, item in enumerate(items):
                directory = self.directory / str(index)
                if not self._preparing_shard:
                    directory.mkdir()
                self.templates.append(dict(picks=_Picks(directory, self.store, self.pool, self.finished_rows), params=None, sequences={}, numeric_sequences={}))
        if names != self.names:
            raise ValueError('Template order changed while aggregating tiled classifications.')
        # IDs are only meaningful within this tile; never retain its arrays.
        memo = {}
        for item, target in zip(items, self.templates):
            target['picks'].append(item['picks'], memo)
            if target['params'] is None:
                target['params'] = self.store.put({k: v for k, v in item['params'].items() if k not in SEQUENCE_PARAMS}, memo)
            for name in SEQUENCE_PARAMS:
                if name in item['params']:
                    sequence = item['params'][name]
                    if name in DISK_SEQUENCE_PARAMS:
                        dtype = _sequence_dtype(name)
                        sequence_key = ('numeric-sequence', id(sequence), dtype)
                        array = memo.get(sequence_key)
                        # Independently decoded templates often have equal, but
                        # not identical, probability matrices. Deduplicate those
                        # within this tile before writing any bytes.
                        if array is None:
                            array = np.ascontiguousarray(sequence, dtype=dtype)
                            signature = ('probability-matrix', array.shape, array.dtype,
                                         hashlib.sha256(memoryview(array.reshape(-1)).cast('B')).digest())
                            array = memo.setdefault(signature, array)
                            memo[sequence_key] = array
                            self.store.retained.append(sequence)
                        if name not in target['numeric_sequences']:
                            target['numeric_sequences'][name] = _SharedRows(
                                target['picks'].directory / f'{name}.bin', self.store, self.finished_rows)
                        target['numeric_sequences'][name].append(array, memo)
                        continue
                    # Arrays need row views here; lists/tuples already provide
                    # the sequence and must retain their shared identity.
                    if isinstance(sequence, np.ndarray):
                        sequence = tuple(sequence)
                    # Keep tile chunks shared instead of duplicating all candidate
                    # references in every template's growing list.
                    target['sequences'].setdefault(name, []).append(self.store.put(sequence, memo))
        if self.multi:
            counts = np.asarray(payload['counts'], dtype=int)
            self.counts = counts.copy() if self.counts is None else self.counts + counts
            self.unclassified += int(payload['unclassified_count'])
            self.suppressed += int(payload.get('suppressed_duplicate_count', 0))
            centers = np.asarray(payload.get('unclassified_centers_nm', np.empty((0, 2))), dtype=float).reshape(-1, 2)
            if self._preparing_shard:
                # A small summary needed during ordered bookkeeping. Large
                # particle/alignment arrays stay exclusively in the lane file.
                self.shard_centers = centers
            else:
                self.centers.append(centers)
            self.details.extend(self.store.put(payload.get('unclassified_details', []), memo))
        self.tiles += 1

    def export_shard(self):
        """Return metadata and file ranges only; numeric arrays stay in the lane."""
        shared_rows = {}
        def rows(value):
            empty = None if value.empty is None else (value.empty.shape, value.empty.dtype)
            key = (value.shape, value.dtype, empty, tuple(id(chunk) for chunk in value.chunks))
            if key not in shared_rows:
                shared_rows[key] = dict(shape=value.shape, dtype=value.dtype, empty=value.empty, chunks=value.chunks)
            return shared_rows[key]
        return dict(names=self.names, templates=[dict(
            values=t['picks'].values, grid=t['picks'].grid, extent=t['picks'].extent,
            rows={k: rows(v) for k, v in t['picks'].rows.items()}, params=t['params'],
            sequences=t['sequences'], numeric_sequences={k: rows(v) for k, v in t['numeric_sequences'].items()})
            for t in self.templates], counts=self.counts, unclassified=self.unclassified,
            suppressed=self.suppressed, details=self.details, centers=getattr(self, 'shard_centers', None))

    def adopt_shard(self, shard):
        """Join prepared metadata in tile order, without reprocessing/copying arrays."""
        if self.names != shard['names']:
            raise ValueError('Template order changed while aggregating tiled classifications.')
        def merge_rows(target, states, directory):
            for key, state in states.items():
                if key not in target:
                    target[key] = _SharedRows(directory / f'{key}.bin', self.store, self.finished_rows)
                rows = target[key]
                if state['chunks']:
                    if rows.shape is None:
                        rows.shape, rows.dtype = state['shape'], state['dtype']
                    if rows.shape != state['shape'] or rows.dtype != state['dtype']:
                        raise ValueError(f'Tile field {key}: array shape or dtype changed during disk aggregation.')
                    rows.chunks.extend(state['chunks'])
                empty = state['empty']
                if empty is not None and (rows.empty is None or empty.ndim > rows.empty.ndim):
                    rows.empty = empty
        for target, incoming in zip(self.templates, shard['templates']):
            picks = target['picks']
            grid = incoming['grid']
            if picks.grid.shape != grid.shape or not np.allclose(picks.grid, grid, rtol=0, atol=1e-9):
                raise ValueError('Tiled origami results must use the same theoretical template.')
            old, extent = picks.extent, incoming['extent']
            picks.extent = (min(old[0], extent[0]), max(old[1], extent[1]),
                            min(old[2], extent[2]), max(old[3], extent[3]))
            for key, value in incoming['values'].items():
                if key in _Picks._lists:
                    picks.extend_list(key, value)
                elif key == 'crop_extra_margin_nm':
                    picks.values[key] = min(picks.values.get(key, value), value)
                elif (key not in picks.values or (key in _Picks._static_arrays
                        and isinstance(value, _ArrayRef) and math.prod(value.shape)
                        and isinstance(picks.values[key], _ArrayRef) and not math.prod(picks.values[key].shape))):
                    picks.values[key] = value
            merge_rows(picks.rows, incoming['rows'], picks.directory)
            merge_rows(target['numeric_sequences'], incoming['numeric_sequences'], picks.directory)
            for key, chunks in incoming['sequences'].items():
                target['sequences'].setdefault(key, []).extend(chunks)
        if self.multi:
            self.counts += shard['counts']
            self.unclassified += shard['unclassified']
            self.suppressed += shard['suppressed']
            self.details.extend(shard['details'])
            self.centers.append(shard['centers'])
        self.tiles += 1

    def finish(self, progress=None, status=None, copy_status=None, copy_progress=None):
        if not self.tiles:
            raise ValueError('No completed tiles to combine.')
        self._pack_row_histories(copy_status if copy_status is not None else status, copy_progress)
        templates = []
        memo = {}
        finished_sequences = {}
        last_detail = 0.0
        for index, (name, target) in enumerate(zip(self.names, self.templates)):
            def detail(message, current=index):
                nonlocal last_detail
                now = time.monotonic()
                if (message not in {'Opening classification parameters', 'Opening shared regions and alignment history'}
                        and now - last_detail < .25):
                    return
                last_detail = now
                record_diagnostic('aggregation_finalize', template=name, index=current, total=len(self.names), stage=message)
                if status is not None:
                    status(current, len(self.names), message)
            detail('Opening classification parameters')
            params = self.store.get(target['params'], memo)
            for key, chunks in target['sequences'].items():
                detail(f'Opening {key}')
                # Chunk identities encode the complete history, including tiles
                # on which templates diverged. Share only identical histories.
                history = tuple(id(chunk) for chunk in chunks)
                if history not in finished_sequences:
                    finished_sequences[history] = tuple(
                        item for chunk in chunks for item in self.store.get(chunk, memo))
                params[key] = finished_sequences[history]
            for key, rows in target['numeric_sequences'].items():
                detail(f'Opening disk-backed {key}')
                params[key] = rows.finish()
            templates.append(dict(name=name, picks=target['picks'].finish(status=detail, memo=memo), params=params))
            if progress is not None:
                progress(len(templates), len(self.names))
        if not self.multi:
            return dict(picks=templates[0]['picks'])
        return dict(templates=templates, counts=self.counts, unclassified_count=self.unclassified,
                    suppressed_duplicate_count=self.suppressed, unclassified_centers_nm=self.centers.finish(),
                    unclassified_details=self.store.get(self.details, memo))

    def _pack_row_histories(self, status, progress=None):
        # Plan each distinct history once. Its layout stays in template/row order
        # even when the actual reads are reordered by source-file position.
        plans, singles = [], []
        seen = set(self.finished_rows)
        offset = total_bytes = 0
        for target in self.templates:
            histories = list(target['picks'].rows.values()) + list(target['numeric_sequences'].values())
            for rows in histories:
                if not rows.chunks:
                    continue
                key = tuple(chunk.key for chunk in rows.chunks)
                if key in seen:
                    continue
                seen.add(key)
                if len(rows.chunks) == 1:
                    singles.append((key, rows.chunks[0]))
                    continue
                offset = (offset + 63) // 64 * 64
                shape = (sum(chunk.shape[0] for chunk in rows.chunks), *rows.shape)
                size = math.prod(shape) * rows.dtype.itemsize
                plans.append((key, offset, shape, rows.dtype, rows.chunks))
                offset += size
                total_bytes += size
        if plans:
            parent = working_cache_parent(self.directory, offset + 32 * 1024 * 1024)
            owner = TransientArrayCache(parent) if parent != self.directory else None
            generation = getattr(self, '_row_pack_generation', 0)
            self._row_pack_generation = generation + 1
            path = ((owner.directory / 'combined-rows.bin') if owner is not None else
                    self.directory / ('combined-rows.bin' if generation == 0 else f'combined-rows-{generation}.bin'))
            # Source-order planning remains bounded even for very large runs.
            # Do not restore a chunk-count fallback here: a 900-tile run crossed
            # the old 250k limit and spent hours seeking for tiny tail arrays.
            sharded = any(chunk.source is not None for plan in plans for chunk in plan[-1])
            source_order = sharded or owner is not None
            last_percent, last_report = -1, 0.0
            done = 0

            def report(force=False):
                nonlocal last_percent, last_report
                percent = int(100 * done / total_bytes) if total_bytes else 100
                now = time.monotonic()
                if not force and (now - last_report < .1 or
                                  (percent == last_percent and now - last_report < 1.0)):
                    return
                last_percent, last_report = percent, now
                message = f'Copying combined arrays: {done / 1048576:.1f}/{total_bytes / 1048576:.1f} MiB'
                record_diagnostic('aggregation_copy_progress', bytes_done=done, total_bytes=total_bytes)
                if status is not None:
                    status(0, len(self.templates), message)
                if progress is not None:
                    progress(done, total_bytes, message)

            def ranges():
                if source_order:
                    yield from _source_ordered_ranges(plans, None)
                else:
                    for _, start, _, _, chunks in plans:
                        for chunk in chunks:
                            size = math.prod(chunk.shape) * chunk.dtype.itemsize
                            if size:
                                yield chunk.offset, size, (start,)
                            start += size

            record_diagnostic('aggregation_copy_started', bytes=total_bytes, histories=len(plans),
                              chunks=sum(len(plan[-1]) for plan in plans),
                              source_order=source_order, parallel_shards=sharded, directory=str(path.parent))
            try:
                report(force=True)
                if sharded:
                    for written in self._copy_sharded_rows(plans, path, offset):
                        done += written
                        report()
                else:
                    # Explicit reads are already bounded to 4 MiB. Buffered
                    # read-ahead can fetch 8 MiB for each scattered one-byte mask.
                    with self.store.path.open('rb', buffering=0) as source, \
                            path.open('wb', buffering=8 * 1024 * 1024) as target:
                        target.truncate(offset)
                        for start, size, destinations in ranges():
                            source.seek(start)
                            copied = 0
                            while copied < size:
                                block = source.read(min(4 * 1024 * 1024, size - copied))
                                if not block:
                                    raise OSError('Incomplete working array data while combining tiled results.')
                                for destination in destinations:
                                    target.seek(destination + copied)
                                    target.write(block)
                                    done += len(block)
                                copied += len(block)
                                report()
                buffer = track_mapped_array(np.memmap(path, mode='r', dtype=np.uint8)) if offset else None
                completed = {}
                for key, start, shape, dtype, _ in plans:
                    size = math.prod(shape) * dtype.itemsize
                    completed[key] = (buffer[start:start + size].view(dtype).reshape(shape)
                                      if size else np.empty(shape, dtype=dtype))
                self.finished_rows.update(completed)
                report(force=True)
            except BaseException:
                if owner is not None:
                    owner.finalizer()
                else:
                    path.unlink(missing_ok=True)
                raise
        for key, chunk in singles:
            self.finished_rows[key] = self.store.get(chunk)

    def _copy_sharded_rows(self, plans, path, size):
        """Copy independent lanes into disjoint planned output ranges in parallel."""
        def plan_ranges(subset):
            for _, destination, _, _, chunks in subset:
                for chunk in chunks:
                    length = math.prod(chunk.shape) * chunk.dtype.itemsize
                    if length:
                        yield chunk.source or self.store.path, chunk.offset, length, (destination,)
                    destination += length
        if sum(len(plan[-1]) for plan in plans) <= SHARD_COPY_INDEX_LIMIT:
            sources = {}
            for source, start, length, destinations in plan_ranges(plans):
                sources.setdefault(source, {}).setdefault((start, length), []).extend(destinations)
            jobs = [[(source, start, length, destinations) for (start, length), destinations in sorted(ranges.items())]
                    for source, ranges in sources.items()]
        else:
            # Keep large jobs in source order too, using a bounded heap instead
            # of a second per-chunk index. Each file has one independent job.
            source_keys = {chunk.source for plan in plans for chunk in plan[-1]
                           if math.prod(chunk.shape)}
            def ordered(source):
                for start, length, destinations in _source_ordered_ranges(plans, source):
                    yield source or self.store.path, start, length, destinations
            jobs = [ordered(source) for source in source_keys]
        with path.open('wb') as output:
            output.truncate(size)
        updates = queue.SimpleQueue()
        def copy(ranges):
            # Each task owns its file positions. Plans have no overlapping
            # destinations, even when several templates share an input chunk.
            with ExitStack() as handles, path.open('r+b', buffering=4 * 1024**2) as output:
                opened = {}
                for source_path, start, length, destinations in ranges:
                    if source_path not in opened:
                        opened[source_path] = handles.enter_context(source_path.open('rb', buffering=0))
                    source = opened[source_path]
                    source.seek(start)
                    copied = 0
                    while copied < length:
                        block = source.read(min(4 * 1024**2, length - copied))
                        if not block:
                            raise OSError('Incomplete working array data while combining tiled results.')
                        for destination in destinations:
                            output.seek(destination + copied)
                            output.write(block)
                        copied += len(block)
                        updates.put(len(block) * len(destinations))
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='tile-array-merge') as pool:
            pending = {pool.submit(copy, ranges) for ranges in jobs}
            while pending:
                finished, pending = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                written = 0
                while True:
                    try:
                        written += updates.get_nowait()
                    except queue.Empty:
                        break
                if written:
                    yield written

    def source_table(self, locs, index_chunks, progress=None):
        """Gather selected rows column-by-column without copying the full table.

        Numeric columns and the index remain disk-backed. Object/extension
        columns preserve their pandas dtype, but necessarily use memory.
        """
        index_chunks = tuple(index_chunks)
        count = sum(len(indices) for indices in index_chunks)
        required = count * (sum(getattr(dtype, 'itemsize', 8) for dtype in locs.dtypes)
                            + getattr(locs.index.dtype, 'itemsize', 8))
        parent = working_cache_parent(self.directory, required + 32 * 1024**2)
        owner = TransientArrayCache(parent) if parent != self.directory else None
        directory = owner.directory if owner is not None else self.directory

        def gather(series, name):
            values = series.to_numpy(copy=False)
            numeric = not values.dtype.hasobject and not isinstance(series.dtype, pd.api.extensions.ExtensionDtype)
            rows = _Rows(directory / name, self.pool) if numeric else None
            parts = []
            for indices in index_chunks:
                for start in range(0, len(indices), 100_000):
                    take = indices[start:start + 100_000]
                    if numeric:
                        rows.append(values[take])
                    else:
                        parts.append(series.iloc[take].reset_index(drop=True))
            if numeric:
                if rows.empty is None:
                    rows.append(values[:0])
                return np.asarray(rows.finish())
            return pd.concat(parts, ignore_index=True) if parts else series.iloc[:0].reset_index(drop=True)

        columns = {}
        for index, name in enumerate(locs.columns):
            columns[index] = gather(locs[name], f'source-column-{index}.bin')
            if progress is not None:
                progress(index + 1, len(locs.columns) + 1)
        result = pd.DataFrame(columns, copy=False)
        result.columns = locs.columns
        result.index = pd.Index(gather(pd.Series(locs.index, copy=False), 'source-index.bin'), name=locs.index.name)
        if progress is not None:
            progress(len(locs.columns) + 1, len(locs.columns) + 1)
        return result

    def tile_index(self, locs, pixelsize, lattice, progress=None, chunk_size=100_000, included_tiles=None):
        """Bucket rows with bounded buffers, then assemble the index sequentially."""
        total_work = 2 * len(locs)
        last_percent = -1

        def report(done):
            nonlocal last_percent
            percent = 100 * done // total_work if total_work else 100
            if progress is not None and percent > last_percent:
                last_percent = percent
                progress(done, total_work)

        xs = np.unique([tile[0] for tile in lattice])
        ys = np.unique([tile[2] for tile in lattice])
        xmax = max(tile[1] for tile in lattice)
        ymax = max(tile[3] for tile in lattice)
        count = len(xs) * len(ys)
        included = None
        if included_tiles is not None:
            included = np.zeros(count, dtype=bool)
            included[np.asarray(included_tiles, dtype=int)] = True

        def chunks():
            for start in range(0, len(locs), chunk_size):
                block = locs.iloc[start:start + chunk_size]
                x = block['x'].to_numpy(dtype=float) * pixelsize
                y = block['y'].to_numpy(dtype=float) * pixelsize
                tx = np.searchsorted(xs, x, side='right') - 1
                ty = np.searchsorted(ys, y, side='right') - 1
                valid = (np.isfinite(x) & np.isfinite(y) & (tx >= 0) & (ty >= 0)
                         & (x < xmax) & (y < ymax))
                ids = ty[valid] * len(xs) + tx[valid]
                positions = np.flatnonzero(valid) + start
                if included is not None:
                    keep = included[ids]
                    ids, positions = ids[keep], positions[keep]
                yield start, ids, positions

        counts = np.zeros(count, dtype=np.int64)
        # Scatter writes through a large writable mmap cause page faults and
        # seeks on external disks. Small append-only buckets bound both memory
        # and open descriptors, then become one sequential, read-only index.
        buffer_bytes = max(8, min(256 * 1024, (32 * 1024 * 1024) // count))
        buffers = [bytearray() for _ in range(count)]
        path = self.directory / 'tile-source-index.bin'
        # Thousands of small bucket appends/reads are especially expensive on
        # USB hard drives. Use bounded, short-lived SSD scratch when available;
        # only the final sequential index stays beside the aggregate.
        required_bytes = len(locs) * 8 + 32 * 1024 * 1024
        with temporary_working_directory(self.directory, required_bytes) as temporary:
            paths = [Path(temporary) / f'{tile}.bin' for tile in range(count)]

            def flush(tile):
                if buffers[tile]:
                    with paths[tile].open('ab') as stream:
                        stream.write(buffers[tile])
                    buffers[tile].clear()

            for start, ids, positions in chunks():
                order = np.argsort(ids, kind='stable')
                ids, positions = ids[order], positions[order]
                boundaries = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
                for left, right in zip(boundaries[:-1], boundaries[1:]):
                    if right == left:
                        continue
                    tile = ids[left]
                    buffers[tile].extend(positions[left:right].astype(np.int64, copy=False).tobytes())
                    counts[tile] += right - left
                    if len(buffers[tile]) >= buffer_bytes:
                        flush(tile)
                report(min(start + chunk_size, len(locs)))
            offsets = np.concatenate(([0], np.cumsum(counts)))
            copied = 0
            with path.open('wb') as output:
                for tile in range(count):
                    flush(tile)
                    if not counts[tile]:
                        continue
                    with paths[tile].open('rb') as source:
                        while block := source.read(4 * 1024 * 1024):
                            output.write(block)
                            copied += len(block) // 8
                            report(len(locs) + copied)
                    paths[tile].unlink()
        report(total_work)
        if not offsets[-1]:
            return np.empty(0, dtype=np.int64), offsets
        return track_mapped_array(np.memmap(path, mode='r', dtype=np.int64, shape=(int(offsets[-1]),))), offsets

    def source_points(self, locs, pixelsize, progress=None):
        parent = working_cache_parent(self.directory, len(locs) * 16 + 32 * 1024**2)
        owner = TransientArrayCache(parent) if parent != self.directory else None
        directory = owner.directory if owner is not None else self.directory
        rows = _Rows(directory / 'source-points.bin', self.pool)
        rows.append(np.empty((0, 2), dtype=np.float64))
        x, y = locs['x'].to_numpy(copy=False), locs['y'].to_numpy(copy=False)
        buffer = np.empty((min(len(locs), 100_000), 2), dtype=np.float64)
        for start in range(0, len(locs), 100_000):
            stop = min(start + 100_000, len(locs))
            chunk = buffer[:stop - start]
            np.multiply(x[start:stop], pixelsize, out=chunk[:, 0], dtype=np.float64)
            np.multiply(y[start:stop], pixelsize, out=chunk[:, 1], dtype=np.float64)
            rows.append(chunk)
            if progress is not None:
                progress(min(start + 100_000, len(locs)), len(locs))
        return rows.finish()
