"""Versioned, data-only analysis archives. No executable pickle payloads."""
from dataclasses import fields, is_dataclass
from pathlib import Path
import json
import io
import os
import tempfile
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

from crash_tracking import record as record_diagnostic
from session_cache import TransientArrayCache, track_mapped_array

import numpy as np
import pandas as pd
try:
    # NumPy exposes public readers for NPY v1/v2 only. Its own header reader
    # also handles v3 Unicode field names; the implementation moved in NumPy 2.
    from numpy.lib._format_impl import _read_array_header
except ImportError:
    from numpy.lib.format import _read_array_header

FORMAT = 'paint-analysis-session'
VERSION = 1
ARCHIVE_PRELOAD_BYTES = 64 * 1024 * 1024
ARCHIVE_COPY_BYTES = 8 * 1024 * 1024


class ArchivePrefetchLimit(RuntimeError):
    """An archive should be loaded by the bounded foreground path instead."""


class _LoadStageProgress:
    """Report measured stage work; unmeasurable work uses an active indicator."""

    def __init__(self, callback):
        self.callback = callback
        self.stage = None
        self.percent = None
        self.updated = 0.

    def __call__(self, stage, completed=None, total=None, unit='items'):
        if self.callback is None:
            return
        percent = None if total is None else min(100, int(100 * completed / max(1, total)))
        if total == 0:
            percent = 100
        now = time.monotonic()
        if stage == self.stage and (percent == self.percent or (percent != 100 and now - self.updated < .1)):
            return
        self.stage, self.percent, self.updated = stage, percent, now
        self.callback(dict(stage=stage, percent=percent, completed=completed, total=total, unit=unit))


class ProjectedNumericArray:
    """Internal projection hint, never a serialized archive node.

    Keep JSON rows until the reader has checked its allocation budget, then
    convert once in NumPy instead of recursively rebuilding scalar tuples.
    """
    def __init__(self, rows, shape, dtype=np.float64):
        self.rows, self.shape = rows, shape
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(shape, dtype=object)) * self.dtype.itemsize


def _copy_numeric_member(stream, target, file_size, progress, reader_pool=None):
    """Pipeline decompression and disk writes with at most two output blocks.

    Parse the NPY header from bytes already in hand, and represent zero blocks
    as file holes. CRC verification still belongs to ZipExtFile; it is never
    skipped. Callbacks run on the caller, not the prefetch thread.
    """
    block = stream.read(ARCHIVE_COPY_BYTES)
    header = io.BytesIO(block[:65536])
    version = np.lib.format.read_magic(header)
    shape, fortran, dtype = _read_array_header(header, version)
    header_bytes = header.tell()
    length = int(np.prod(shape, dtype=object)) * dtype.itemsize
    if dtype.hasobject or length != file_size - header_bytes:
        raise ValueError('Invalid numeric array in analysis archive.')
    prefetch = reader_pool is not None and file_size >= 32 * 1024**2
    future = None
    copied = sparse = 0
    try:
        while block:
            if prefetch:
                future = reader_pool.submit(stream.read, ARCHIVE_COPY_BYTES)
            if not block[:4096].strip(b'\0') and not np.frombuffer(block, dtype=np.uint8).any():
                target.seek(len(block), os.SEEK_CUR)
                sparse += len(block)
            else:
                target.write(block)
            copied += len(block)
            progress(len(block))
            block = future.result() if future is not None else stream.read(ARCHIVE_COPY_BYTES)
        if copied != file_size:
            raise ValueError('Truncated numeric array in analysis archive.')
    finally:
        if future is not None:
            # A failed write/callback must not close a ZIP member underneath
            # its outstanding reader. Preserve the original exception.
            try:
                future.result()
            except Exception:
                pass
    return shape, fortran, dtype, header_bytes, sparse


def save_analysis_session(path, state, *, stored=False, minimum_free_bytes=0,
                          progress_callback=None, archive_comment=b''):
    """Write atomically, retaining shared arrays only once across templates."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        written, checked_at = 0, -64 * 1024**2
        archive = None

        def check_space(upcoming=0, force=False):
            nonlocal checked_at
            position = archive.fp.tell() if archive is not None and archive.fp is not None else written
            if minimum_free_bytes and (force or position - checked_at >= 64 * 1024**2):
                if shutil.disk_usage(path.parent).free < minimum_free_bytes + upcoming + 64 * 1024**2:
                    raise OSError(f'Not enough free space to save the analysis; keeping '
                                  f'{minimum_free_bytes / 1024**3:g} GiB free. The previous saved file is unchanged.')
                checked_at = position

        class ArrayWriter:
            def __init__(self, stream):
                self.stream = stream

            def write(self, data):
                nonlocal written
                view = memoryview(data).cast('B')
                for start in range(0, len(view), ARCHIVE_COPY_BYTES):
                    block = view[start:start + ARCHIVE_COPY_BYTES]
                    check_space(len(block))
                    self.stream.write(block)
                    written += len(block)
                    if progress_callback is not None:
                        progress_callback(written)
                return len(view)

            def flush(self):
                self.stream.flush()

        check_space(force=True)
        with ZipFile(temporary, 'w', compression=ZIP_STORED if stored else ZIP_DEFLATED,
                     compresslevel=None if stored else 1, allowZip64=True) as archive:
            archive.comment = archive_comment
            nodes, memo, retained, array_layouts = [], {}, [], {}

            def encode(value):
                if isinstance(value, np.generic):
                    value = value.item()
                if value is None or isinstance(value, (bool, str, int, float)):
                    return value
                if id(value) in memo:
                    return {'ref': memo[id(value)]}
                layout = None
                if isinstance(value, np.ndarray) and value.size and not value.dtype.hasobject:
                    layout = (value.__array_interface__['data'][0], value.shape, value.strides, value.dtype)
                    if layout in array_layouts:
                        # DataFrames expose fresh column views of the same
                        # storage. Preserve that sharing in future archives.
                        memo[id(value)] = array_layouts[layout]
                        retained.append(value)
                        return {'ref': memo[id(value)]}
                index = len(nodes)
                memo[id(value)] = index
                if layout is not None:
                    array_layouts[layout] = index
                retained.append(value)
                nodes.append(None)
                if isinstance(value, np.ndarray):
                    if value.dtype.hasobject:
                        node = dict(kind='object_array', shape=value.shape, values=[encode(v) for v in value.flat])
                    else:
                        name = f'arrays/{index}.npy'
                        member = name
                        if stored:
                            # NPY headers are multiples of 64 bytes. Align the
                            # member itself too, so mapped numeric arrays retain
                            # efficient SIMD alignment (including after restart).
                            member = ZipInfo(name)
                            padding = (-(archive.fp.tell() + 30 + len(name.encode('utf-8')) + 20 + 4)) % 64
                            member.extra = struct.pack('<HH', 0xCAFE, padding) + b'\0' * padding
                        with archive.open(member, 'w', force_zip64=True) as stream:
                            np.save(ArrayWriter(stream) if stored else stream, value, allow_pickle=False)
                        node = dict(kind='array', file=name)
                elif isinstance(value, Path):
                    node = dict(kind='path', value=str(value))
                elif isinstance(value, pd.DataFrame):
                    node = dict(kind='dataframe', columns=encode(list(value.columns)),
                                index=encode(value.index.to_numpy()), index_name=encode(value.index.name),
                                values=[encode(value.iloc[:, i].to_numpy()) for i in range(len(value.columns))],
                                dtypes=[str(dtype) for dtype in value.dtypes])
                elif is_dataclass(value) and not isinstance(value, type):
                    node = dict(kind='record', name=type(value).__name__,
                                values={field.name: encode(getattr(value, field.name)) for field in fields(value)})
                elif isinstance(value, dict):
                    node = dict(kind='dict', values=[[encode(k), encode(v)] for k, v in value.items()])
                elif isinstance(value, (list, tuple, set)):
                    node = dict(kind=type(value).__name__, values=[encode(v) for v in value])
                else:
                    raise TypeError(f'Cannot save analysis value of type {type(value).__name__}')
                nodes[index] = node
                return {'ref': index}

            root = encode(state)
            # Stream JSON instead of simultaneously retaining the node graph,
            # a complete Unicode document, and its encoded byte copy.
            record_diagnostic('archive_manifest_save_started', nodes=len(nodes))
            with archive.open('manifest.json', 'w', force_zip64=True) as stream:
                buffer = bytearray()
                for part in json.JSONEncoder().iterencode(
                        dict(format=FORMAT, version=VERSION, root=root, nodes=nodes)):
                    buffer.extend(part.encode('utf-8'))
                    if len(buffer) >= ARCHIVE_COPY_BYTES:
                        check_space(len(buffer), force=True)
                        stream.write(buffer)
                        written += len(buffer)
                        if progress_callback is not None:
                            progress_callback(written)
                        buffer.clear()
                if buffer:
                    check_space(len(buffer), force=True)
                    stream.write(buffer)
        check_space(force=True)
        os.replace(temporary, path)
    finally:
        if 'retained' in locals():
            retained.clear()
            nodes.clear()
            memo.clear()
            array_layouts.clear()
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_analysis_session(path, record_types, progress_callback=None, array_cache_dir=None, *,
                          manifest_filter=None, archive_data=None, prefetch_limits=None,
                          direct_mmap=False, expected_comment=None, status_callback=None):
    stage = _LoadStageProgress(status_callback)
    stage('Opening analysis archive')
    if direct_mmap:
        if array_cache_dir is not None or archive_data is not None or not isinstance(path, (str, os.PathLike)):
            raise ValueError('Direct mapping requires a local uncompressed archive, without extraction.')
        return _load_analysis_session(path, record_types, progress_callback, None,
                                      manifest_filter=manifest_filter, prefetch_limits=prefetch_limits,
                                      direct_mmap=True, expected_comment=expected_comment, stage=stage)
    # Keep only working arrays for this open archive. The returned mmap views
    # retain their scratch owner, so changing/closing sessions releases files.
    owner = TransientArrayCache(array_cache_dir) if array_cache_dir is not None else None
    if archive_data is not None:
        with io.BytesIO(archive_data) as buffer:
            return _load_analysis_session(buffer, record_types, progress_callback,
                                          owner.directory if owner is not None else None,
                                          source_path=path, manifest_filter=manifest_filter,
                                          prefetch_limits=prefetch_limits, stage=stage)
    # Tile ZIPs contain hundreds of small arrays. Read a bounded archive once
    # sequentially, rather than seeking around a USB disk for every ZIP member.
    if isinstance(path, (str, os.PathLike)):
        size = Path(path).stat().st_size
        if size <= ARCHIVE_PRELOAD_BYTES:
            with io.BytesIO() as buffer:
                last_progress = -1
                def emit(percent):
                    nonlocal last_progress
                    percent = int(percent)
                    if progress_callback is not None and percent > last_progress:
                        last_progress = percent
                        progress_callback(percent)
                emit(0)
                stage('Reading archive', 0, size, 'bytes')
                with Path(path).open('rb') as stream:
                    while block := stream.read(1024 * 1024):
                        buffer.write(block)
                        emit(min(5, 5 * buffer.tell() / max(1, size)))
                        stage('Reading archive', buffer.tell(), size, 'bytes')
                buffer.seek(0)
                progress = (lambda percent: emit(5 + .95 * percent)) if progress_callback else None
                return _load_analysis_session(buffer, record_types, progress,
                                              owner.directory if owner is not None else None,
                                              source_path=path, manifest_filter=manifest_filter,
                                              prefetch_limits=prefetch_limits, stage=stage)
    return _load_analysis_session(path, record_types, progress_callback,
                                  owner.directory if owner is not None else None, manifest_filter=manifest_filter,
                                  prefetch_limits=prefetch_limits, stage=stage)


def _load_analysis_session(path, record_types, progress_callback, cache_directory, source_path=None,
                           manifest_filter=None, prefetch_limits=None, direct_mmap=False,
                           expected_comment=None, stage=None):
    """Decode only known data records; reject unsupported archive versions."""
    source_path = path if source_path is None else source_path
    stage = stage or _LoadStageProgress(None)
    record_diagnostic('archive_open', path=str(source_path), disk_cache=cache_directory is not None)
    with ZipFile(path) as archive:
        if expected_comment is not None and archive.comment != expected_comment:
            raise ValueError('Unsupported restart cache. Load a saved analysis instead.')
        if prefetch_limits is not None and archive.getinfo('manifest.json').file_size > prefetch_limits[0]:
            raise ArchivePrefetchLimit('Tile metadata exceeds the parallel loading budget.')
        total_bytes = max(1, sum(entry.file_size for entry in archive.infolist()))
        bytes_read, nodes_done, last_percent = 0, 0, -1
        last_logged_percent = -10
        node_count = 1
        manifest_bytes = archive.getinfo('manifest.json').file_size
        phase = 'Reading metadata'

        def report(finished=False):
            nonlocal last_percent, last_logged_percent
            if phase == 'Reading metadata':
                stage(phase, bytes_read, manifest_bytes, 'bytes')
            elif phase == 'Reading saved arrays':
                stage(phase, max(0, bytes_read - manifest_bytes), max(0, total_bytes - manifest_bytes), 'bytes')
            elif phase == 'Restoring results':
                stage(phase, nodes_done, node_count, 'records')
            percent = 100 if finished else min(99, int(90 * bytes_read / total_bytes + 9 * nodes_done / node_count))
            if progress_callback is not None and percent != last_percent:
                last_percent = percent
                # Each diagnostic rewrites the crash-state file and samples
                # memory/disk usage. Keep detailed UI progress without doing
                # hundreds of synchronous diagnostic writes for every tile.
                if percent >= last_logged_percent + 10 or finished:
                    last_logged_percent = percent
                    record_diagnostic('archive_progress', percent=percent, bytes_read=bytes_read,
                                      total_bytes=total_bytes, nodes_done=nodes_done, node_count=node_count)
                progress_callback(percent)

        class ProgressReader:
            def __init__(self, stream):
                self.stream = stream
                self.high_water = 0

            def read(self, size=-1):
                nonlocal bytes_read
                if 0 <= size <= ARCHIVE_COPY_BYTES:
                    data = self.stream.read(size)
                    position = self.stream.tell()
                    bytes_read += max(0, position - self.high_water)
                    self.high_water = max(position, self.high_water)
                    report()
                    return data
                # Bound reads to report progress even for a single large array.
                chunks = []
                remaining = size
                while remaining != 0:
                    data = self.stream.read(min(remaining, ARCHIVE_COPY_BYTES) if remaining > 0 else ARCHIVE_COPY_BYTES)
                    if not data:
                        break
                    chunks.append(data)
                    position = self.stream.tell()
                    bytes_read += max(0, position - self.high_water)
                    self.high_water = max(position, self.high_water)
                    report()
                    if remaining > 0:
                        remaining -= len(data)
                return b''.join(chunks)

            def seek(self, *args):
                return self.stream.seek(*args)

            def tell(self):
                return self.stream.tell()

        report()
        record_diagnostic('archive_manifest_started', bytes=archive.getinfo('manifest.json').file_size)
        with archive.open('manifest.json') as stream:
            metadata = ProgressReader(stream).read()
        stage('Parsing metadata')
        manifest = json.loads(metadata)
        del metadata
        if manifest.get('format') != FORMAT or manifest.get('version') != VERSION:
            raise ValueError('Unsupported analysis file format or version.')
        record_diagnostic('archive_manifest_decoded', nodes=len(manifest['nodes']))
        nodes, cache, decoding = manifest['nodes'], {}, set()
        node_count = max(1, len(nodes))
        members = None
        literal_sequences = set()
        projected_arrays = set()
        stage('Preparing saved arrays')
        if manifest_filter is not None:
            # Aggregation already retains static settings from its first tile.
            # Filter references before decoding so discarded images are never
            # decompressed, allocated, or copied to working storage.
            manifest_filter(manifest)
            pending, reachable = [manifest['root']], set()
            while pending:
                value = pending.pop()
                if isinstance(value, ProjectedNumericArray):
                    projected_arrays.add(value)
                    continue
                if not isinstance(value, dict):
                    continue
                index = value['ref']
                if index in reachable:
                    continue
                reachable.add(index)
                node = nodes[index]
                kind = node['kind']
                if kind in ('list', 'tuple', 'set', 'object_array'):
                    references = list(filter(dict.__instancecheck__, node['values']))
                    pending.extend(references)
                    if not references and kind != 'object_array':
                        literal_sequences.add(index)
                elif kind == 'record':
                    pending.extend(filter(dict.__instancecheck__, node['values'].values()))
                elif kind == 'dict':
                    pending.extend(v for pair in node['values'] for v in pair
                                   if isinstance(v, (dict, ProjectedNumericArray)))
                elif kind == 'dataframe':
                    pending.extend([node['columns'], node['index'], node['index_name'], *node['values']])
            members = {nodes[i]['file'] for i in reachable if nodes[i]['kind'] == 'array'}
            node_count = max(1, len(reachable))
            total_bytes = max(1, archive.getinfo('manifest.json').file_size
                              + sum(archive.getinfo(name).file_size for name in members))
            record_diagnostic('archive_projection', nodes=len(reachable), arrays=len(members), bytes=total_bytes)
        if prefetch_limits is not None:
            array_members = members if members is not None else {
                node['file'] for node in nodes if node['kind'] == 'array'}
            if (sum(archive.getinfo(name).file_size for name in array_members)
                    + sum(value.nbytes for value in projected_arrays) > prefetch_limits[1]):
                # Do this before np.load allocates any arrays. The caller retries
                # synchronously, so a large tile is never silently skipped.
                nodes.clear()
                manifest.clear()
                raise ArchivePrefetchLimit('Tile arrays exceed the parallel loading budget.')
        mapped = {}
        arrays_started = time.monotonic()
        sparse_bytes = 0
        if direct_mmap:
            phase = 'Opening saved arrays'
            array_count = sum(node['kind'] == 'array' and (members is None or node['file'] in members)
                              for node in nodes)
            arrays_done = 0
            stage(phase, arrays_done, array_count, 'arrays')
            # Map the already prepared file once. No decompression, extraction,
            # source-row search, or tiled aggregation on a fast restart.
            buffer = np.memmap(path, mode='c', dtype=np.uint8)

            class MappedReader:
                def __init__(self, start, end):
                    self.position, self.end = start, end

                def read(self, size):
                    if size < 0 or self.position + size > self.end:
                        raise ValueError('Truncated numeric array in restart cache.')
                    result = bytes(buffer[self.position:self.position + size])
                    self.position += size
                    return result

            for node in nodes:
                if node['kind'] != 'array' or (members is not None and node['file'] not in members):
                    continue
                member = archive.getinfo(node['file'])
                if member.compress_type != ZIP_STORED or member.flag_bits & 1:
                    raise ValueError('Restart cache arrays must be uncompressed and unencrypted.')
                start = member.header_offset
                header = bytes(buffer[start:start + 30])
                if len(header) != 30 or header[:4] != b'PK\x03\x04':
                    raise ValueError('Invalid restart cache array header.')
                name_length, extra_length = struct.unpack_from('<HH', header, 26)
                start += 30 + name_length + extra_length
                end = start + member.file_size
                if end > len(buffer) or member.compress_size != member.file_size:
                    raise ValueError('Truncated restart cache array.')
                reader = MappedReader(start, end)
                version = np.lib.format.read_magic(reader)
                shape, fortran, dtype = _read_array_header(reader, version)
                length = int(np.prod(shape, dtype=object)) * dtype.itemsize
                if dtype.hasobject or length != end - reader.position:
                    raise ValueError('Invalid numeric array in restart cache.')
                mapped[member.filename] = buffer[reader.position:end].view(dtype).reshape(
                    shape, order='F' if fortran else 'C')
                bytes_read += member.file_size
                arrays_done += 1
                # Mapping a large array only reads its header. Count completed
                # mappings, not the bytes in arrays we have not actually read.
                stage(phase, arrays_done, array_count, 'arrays')
                report()
        elif cache_directory is not None:
            phase = 'Reading saved arrays'
            report()
            # Extract in ZIP order to one sequential file and map it once.
            # Each separate mmap can synchronize the external disk on macOS.
            # Retain NPY headers so numpy still validates shapes and dtypes.
            if members is None:
                members = {node['file'] for node in nodes if node['kind'] == 'array'}
            packed_path = cache_directory / 'arrays.bin'
            packed = {}
            try:
                pipeline_reads = (isinstance(path, (str, os.PathLike))
                                  and Path(path).stat().st_dev != cache_directory.stat().st_dev)
            except OSError:
                pipeline_reads = False
            def copied_bytes(count):
                nonlocal bytes_read
                bytes_read += count
                report()

            with packed_path.open('wb', buffering=ARCHIVE_COPY_BYTES) as target, \
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix='analysis-array-reader') as reader_pool:
                for member in archive.infolist():
                    if member.filename not in members:
                        continue
                    if member.file_size < 64 * 1024:
                        with archive.open(member) as stream:
                            mapped[member.filename] = np.load(ProgressReader(stream), allow_pickle=False)
                        continue
                    aligned = (target.tell() + 63) // 64 * 64
                    target.write(b'\0' * (aligned - target.tell()))
                    with archive.open(member) as stream:
                        shape, fortran, dtype, header_bytes, sparse = _copy_numeric_member(
                            stream, target, member.file_size, copied_bytes, reader_pool if pipeline_reads else None)
                    sparse_bytes += sparse
                    packed[member.filename] = (aligned + header_bytes, member.file_size - header_bytes,
                                               shape, fortran, dtype)
                target.truncate()  # Materialize the logical end if the last block was a hole.
            if packed:
                stage('Opening array views', 0, len(packed), 'arrays')
                buffer = track_mapped_array(np.memmap(packed_path, mode='r', dtype=np.uint8))
                for index, (name, (offset, length, shape, fortran, dtype)) in enumerate(packed.items(), 1):
                    mapped[name] = buffer[offset:offset + length].view(dtype).reshape(
                        shape, order='F' if fortran else 'C')
                    stage('Opening array views', index, len(packed), 'arrays')
        record_diagnostic('archive_arrays_prepared', seconds=time.monotonic() - arrays_started,
                          mapped_arrays=len(mapped), sparse_bytes=sparse_bytes,
                          direct_mmap=direct_mmap, cache_directory=str(cache_directory))

        def decode(value):
            nonlocal nodes_done, bytes_read
            if isinstance(value, ProjectedNumericArray):
                if value not in cache:
                    cache[value] = np.asarray(value.rows, dtype=value.dtype).reshape(value.shape)
                return cache[value]
            if not isinstance(value, dict):
                return value
            index = value['ref']
            if index in cache:
                return cache[index]
            if index in decoding:
                raise ValueError('Cyclic analysis records are not supported.')
            decoding.add(index)
            node = nodes[index]
            kind = node['kind']
            if kind == 'array':
                member = archive.getinfo(node['file'])
                if member.file_size >= 1024 * 1024:
                    record_diagnostic('archive_array_started', node=index, member=member.filename, bytes=member.file_size)
                if node['file'] in mapped:
                    result = mapped[node['file']]
                else:
                    with archive.open(member) as stream:
                        result = np.load(ProgressReader(stream), allow_pickle=False)
            elif kind == 'object_array':
                result = np.empty(node['shape'], dtype=object)
                if result.size != len(node['values']):
                    raise ValueError('Invalid object array size.')
                for i, item in enumerate(node['values']):
                    result.flat[i] = decode(item)
            elif kind == 'path':
                result = Path(node['value'])
            elif kind == 'dataframe':
                record_diagnostic('archive_dataframe_started', node=index)
                columns = decode(node['columns'])
                # Preserve mapped column storage. Default Series conversion and
                # DataFrame consolidation otherwise copy the source table twice.
                result = pd.DataFrame({i: pd.Series(np.asarray(decode(v)), copy=False).astype(dtype, copy=False)
                                       for i, (v, dtype) in enumerate(zip(node['values'], node['dtypes']))},
                                      copy=False)
                result.columns = columns
                result.index = pd.Index(decode(node['index']), name=decode(node['index_name']))
                record_diagnostic('archive_dataframe_finished', node=index, rows=len(result), columns=len(columns))
            elif kind == 'record':
                if node['name'] not in record_types:
                    raise ValueError(f"Unsupported analysis record: {node['name']}")
                result = record_types[node['name']](**{k: decode(v) for k, v in node['values'].items()})
            elif kind == 'dict':
                result = {decode(k): decode(v) for k, v in node['values']}
            elif kind in ('list', 'tuple', 'set'):
                # Probability vectors contain millions of already-decoded JSON
                # scalars. Only reference objects require recursive decoding.
                values = (node['values'] if index in literal_sequences else
                          [decode(v) if isinstance(v, dict) else v for v in node['values']])
                result = values if kind == 'list' else (tuple(values) if kind == 'tuple' else set(values))
            else:
                raise ValueError(f'Unsupported analysis node: {kind}')
            cache[index] = result
            decoding.remove(index)
            nodes_done += 1
            report()
            return result

        try:
            phase = 'Restoring results'
            stage(phase, 0, node_count, 'records')
            records_started = time.monotonic()
            result = decode(manifest['root'])
            report(finished=True)
            record_diagnostic('archive_decode_finished', path=str(source_path),
                              record_seconds=time.monotonic() - records_started)
            stage('Releasing load buffers')
            return result
        finally:
            # Recursive decoder closures form a cycle. Release large JSON
            # graphs and decoded objects immediately, rather than waiting for GC.
            cache.clear()
            nodes.clear()
            manifest.clear()
            decoding.clear()
            mapped.clear()
