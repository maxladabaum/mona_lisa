"""Disposable working files live only as long as the mapped data using them."""
from pathlib import Path
from contextlib import contextmanager
import os
import re
import shutil
import uuid
import weakref
import sys
from zipfile import ZipFile

from numpy import memmap as Memmap

from crash_tracking import record as record_diagnostic


_owners = weakref.WeakValueDictionary()


def analysis_cache_parent(archive, fallback, *, fast_parent=None):
    """Use internal working storage for bounded external-drive snapshots.

    This is a per-open scratch choice, never a persistent session cache. Keep
    at least 16 GiB free for swap/other applications. Snapshot size is bounded
    by actual free space rather than an arbitrary per-file cutoff.
    Large tiled aggregates continue to use their external working directory.
    """
    def estimate():
        with ZipFile(archive) as source:
            return sum(member.file_size + 64 for member in source.infolist()
                       if member.filename.endswith('.npy') and member.file_size >= 64 * 1024)
    return _fast_cache_parent(archive, fallback, estimate, fast_parent=fast_parent, maximum_bytes=None)


def _fast_cache_parent(source, fallback, estimate, *, fast_parent=None, maximum_bytes=8 * 1024**3):
    """Select bounded SSD scratch only when its free-space reserve is satisfied."""
    fallback = Path(fallback)
    if sys.platform != 'darwin':
        return fallback
    fast_parent = Path(fast_parent) if fast_parent is not None else (
        Path.home() / 'Library' / 'Caches' / 'PaintAnalysis' / 'open-analyses')
    existing = fast_parent
    while not existing.exists():
        existing = existing.parent
    try:
        if Path(source).stat().st_dev == existing.stat().st_dev:
            return fallback
        required = estimate()
        reserve = 16 * 1024**3
        if ((maximum_bytes is not None and required > maximum_bytes)
                or shutil.disk_usage(existing).free < required + reserve):
            return fallback
        fast_parent.mkdir(parents=True, exist_ok=True)
        record_diagnostic('fast_working_storage', bytes=required, reserve_bytes=reserve, directory=str(fast_parent))
        return fast_parent
    except OSError:
        return fallback


@contextmanager
def temporary_working_directory(source_directory, required_bytes, *, fast_parent=None):
    """Disposable build files; remove them on success or error, never retain views."""
    parent = _fast_cache_parent(source_directory, source_directory, lambda: required_bytes,
                                fast_parent=fast_parent)
    owner = TransientArrayCache(parent)
    try:
        yield owner.directory
    finally:
        owner.finalizer()


def working_cache_parent(source_directory, required_bytes, *, fast_parent=None):
    """Choose guarded storage for arrays owned by the currently open result."""
    return _fast_cache_parent(source_directory, source_directory, lambda: required_bytes,
                              fast_parent=fast_parent)


def remove_legacy_session_caches(directory):
    """Remove only the old app-generated snapshots, never user exports."""
    directory = Path(directory)
    removed = size = 0
    if not directory.is_dir() or directory.is_symlink():
        return removed, size
    pattern = re.compile(r"(?:session-[0-9a-f]{24}\.h5|\.session-[0-9a-f]{24}\.h5\.\d+\.tmp)")
    for path in directory.iterdir():
        if not (pattern.fullmatch(path.name) or path.name in {
            "latest-session.json", "next-startup-session.json",
        }):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            length = path.stat().st_size
            path.unlink()
            removed += 1
            size += length
        except OSError as exc:
            record_diagnostic("cache_cleanup_deferred", path=str(path), reason=str(exc))
    return removed, size


def _remove_directory(directory):
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError as exc:
        record_diagnostic("cache_cleanup_deferred", path=str(directory), reason=str(exc))


def _release_mapping(owner, reference):
    # A live reference here means interpreter shutdown: close the mapping before
    # releasing its owner so cleanup also works on Windows. During normal GC the
    # mapping is already gone, and other live views keep their owner alive.
    mapping = reference()
    if mapping is not None:
        mapping.close()


class TransientArrayCache:
    def __init__(self, parent, *, lazy=False):
        parent = Path(parent)
        # Recover scratch left by a crashed process without touching another
        # running instance or the .paintanalysis archives beside this folder.
        for path in parent.glob("active-*"):
            match = re.fullmatch(r"active-(\d+)-[a-z0-9_]+", path.name)
            if match is None or path.is_symlink() or not path.is_dir():
                continue
            try:
                os.kill(int(match[1]), 0)
            except ProcessLookupError:
                _remove_directory(path)
            except (PermissionError, OSError):
                pass
        self.directory = (parent / f"active-{os.getpid()}-{uuid.uuid4().hex}").resolve()
        if not lazy:
            self.directory.mkdir(parents=True)
        self.mappings = weakref.WeakValueDictionary()
        _owners[self.directory] = self
        self.finalizer = weakref.finalize(self, _remove_directory, self.directory)

    def retain(self, mapping):
        key = id(mapping)
        if key not in self.mappings:
            self.mappings[key] = mapping
            weakref.finalize(mapping, _release_mapping, self, weakref.ref(mapping))


def track_mapped_array(array):
    """Keep the backing directory until the last view of the mmap is released."""
    if isinstance(array, Memmap):
        for parent in Path(array.filename).resolve().parents:
            owner = _owners.get(parent)
            if owner is not None:
                owner.retain(array._mmap)
                break
    return array
