"""One explicit, replaceable snapshot of the currently open analysis."""
from contextlib import contextmanager
from pathlib import Path
import os

from analysis_session import load_analysis_session, save_analysis_session


CACHE_COMMENT = b'paint-analysis-fast-restart-v1'
MINIMUM_FREE_BYTES = 16 * 1024**3
CACHE_FILENAME = 'current.paintanalysis'


@contextmanager
def cache_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'cache.lock').open('a+b') as handle:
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
            raise ValueError('The restart cache is being used by another app instance. Try again when it finishes.') from exc
        yield


def cache_status(directory):
    path = Path(directory) / CACHE_FILENAME
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return dict(path=path, bytes=stat.st_size, modified=stat.st_mtime)


def _clean_interrupted_writes(directory):
    # Called only under the OS lock: a live writer cannot own these files.
    for path in Path(directory).glob(f'.{CACHE_FILENAME}.*.tmp'):
        if path.is_file() and not path.is_symlink():
            path.unlink()


def cleanup_interrupted_restart_cache(directory):
    if Path(directory).exists():
        with cache_lock(directory):
            _clean_interrupted_writes(directory)


def write_restart_cache(directory, analysis, progress_callback=None):
    """Publish only complete snapshots; a failed refresh preserves the old one."""
    with cache_lock(directory):
        _clean_interrupted_writes(directory)
        save_analysis_session(Path(directory) / CACHE_FILENAME, analysis, stored=True,
                              minimum_free_bytes=MINIMUM_FREE_BYTES,
                              progress_callback=progress_callback, archive_comment=CACHE_COMMENT)
    return cache_status(directory)


def read_restart_cache(directory, record_types, progress_callback=None, *, status_callback=None):
    with cache_lock(directory):
        _clean_interrupted_writes(directory)
        return load_analysis_session(Path(directory) / CACHE_FILENAME, record_types,
                                     progress_callback=progress_callback, direct_mmap=True, status_callback=status_callback,
                                     expected_comment=CACHE_COMMENT)


def clear_restart_cache(directory):
    if not Path(directory).exists():
        return
    with cache_lock(directory):
        (Path(directory) / CACHE_FILENAME).unlink(missing_ok=True)
        _clean_interrupted_writes(directory)
