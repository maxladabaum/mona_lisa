import gc
import os
from pathlib import Path

import numpy as np
import pytest

from analysis_session import load_analysis_session, save_analysis_session
from session_cache import TransientArrayCache, track_mapped_array


@pytest.mark.parametrize('same_device, free_gib, size_gib, platform, use_fast', [
    (False, 48, 4, 'darwin', True),
    (False, 18, 4, 'darwin', False),
    (False, 48, 9, 'darwin', True),
    (False, 24, 9, 'darwin', False),
    (True, 48, 4, 'darwin', False),
    (False, 48, 4, 'linux', False),
])
def test_snapshot_scratch_selection_bounds_ssd_usage(tmp_path, monkeypatch, same_device, free_gib, size_gib, platform, use_fast):
    from types import SimpleNamespace
    import session_cache
    archive = tmp_path / 'run.paintanalysis'
    archive.touch()
    fast_parent = tmp_path / 'ssd' / 'open-analyses'
    fallback = tmp_path / 'external' / '.analysis-cache'
    real_stat = Path.stat

    def stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == archive and not same_device:
            return SimpleNamespace(st_dev=result.st_dev + 1)
        return result

    class ArchiveInfo:
        def __init__(self, path):
            assert path == archive
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def infolist(self):
            return [SimpleNamespace(filename='arrays/1.npy', file_size=size_gib * 1024**3)]

    monkeypatch.setattr(session_cache.sys, 'platform', platform)
    monkeypatch.setattr(session_cache, 'ZipFile', ArchiveInfo)
    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(session_cache.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free_gib * 1024**3))
    selected = session_cache.analysis_cache_parent(archive, fallback, fast_parent=fast_parent)
    assert selected == (fast_parent if use_fast else fallback)
    assert fast_parent.exists() == use_fast


def test_snapshot_scratch_falls_back_if_ssd_unavailable(tmp_path, monkeypatch):
    import session_cache
    monkeypatch.setattr(session_cache.sys, 'platform', 'darwin')
    fallback = tmp_path / '.analysis-cache'
    assert session_cache.analysis_cache_parent(tmp_path / 'missing.paintanalysis', fallback,
                                              fast_parent=tmp_path / 'ssd') == fallback


def test_scratch_lives_until_last_array_view_is_released(tmp_path):
    owner = TransientArrayCache(tmp_path)
    folder = owner.directory
    array = track_mapped_array(np.memmap(folder / "array.bin", mode="w+", dtype=float, shape=(100,)))
    array[:] = np.arange(100)
    view = np.asarray(array)[::2]
    del owner, array
    gc.collect()
    assert folder.exists()
    np.testing.assert_array_equal(view, np.arange(100)[::2])
    del view
    gc.collect()
    assert not folder.exists()


def test_separate_open_archives_release_independently(tmp_path):
    archive = tmp_path / "saved.paintanalysis"
    save_analysis_session(archive, {"a": np.arange(40_000), "b": np.arange(40_000)})
    original = archive.read_bytes()
    first = load_analysis_session(archive, {}, array_cache_dir=tmp_path / "cache")
    first_folder = Path(first["a"].filename).parent
    second = load_analysis_session(archive, {}, array_cache_dir=tmp_path / "cache")
    second_folder = Path(second["a"].filename).parent
    assert first_folder != second_folder
    del first
    gc.collect()
    assert not first_folder.exists()
    assert second_folder.exists()
    del second
    gc.collect()
    assert not second_folder.exists()
    assert archive.read_bytes() == original


def test_invalid_archive_does_not_leave_scratch(tmp_path):
    from zipfile import BadZipFile
    path = tmp_path / "broken.paintanalysis"
    path.write_bytes(b"invalid archive")
    with pytest.raises(BadZipFile):
        load_analysis_session(path, {}, array_cache_dir=tmp_path / "cache")
    gc.collect()
    assert list((tmp_path / "cache").iterdir()) == []
    assert path.read_bytes() == b"invalid archive"


def test_combined_tile_scratch_disappears_when_results_are_released(tmp_path):
    from test_tile_checkpoint import run_fixture
    from tiled_aggregation import StreamingTileResults
    _, _, payload = run_fixture()
    with StreamingTileResults(tmp_path / "cache", multi=True) as writer:
        writer.append(payload)
        result = writer.finish()
        folder = writer.directory
    del writer
    gc.collect()
    assert folder.exists()
    saved = tmp_path / "saved.paintanalysis"
    save_analysis_session(saved, result)
    del result
    gc.collect()
    assert not folder.exists()
    assert saved.is_file()


def test_dead_process_scratch_removed_but_live_process_and_exports_preserved(tmp_path, monkeypatch):
    import session_cache
    stale = tmp_path / "active-12345-old"
    live = tmp_path / f"active-{os.getpid()}-live"
    for folder in (stale, live):
        folder.mkdir()
        (folder / "array.bin").write_bytes(b"working data")
    saved = tmp_path / "saved.paintanalysis"
    saved.write_bytes(b"saved result")
    def check(pid, signal):
        if pid == 12345:
            raise ProcessLookupError()
    monkeypatch.setattr(session_cache.os, "kill", check)
    owner = TransientArrayCache(tmp_path)
    assert not stale.exists()
    assert live.exists()
    assert saved.read_bytes() == b"saved result"
    assert owner.directory.exists()


@pytest.mark.parametrize('fail', [False, True])
def test_temporary_working_storage_is_deleted_immediately_on_success_or_failure(tmp_path, monkeypatch, fail):
    from contextlib import nullcontext
    import session_cache
    source = tmp_path / 'external'
    source.mkdir()
    saved = source / 'saved.paintanalysis'
    saved.write_bytes(b'original saved data')
    fast_parent = tmp_path / 'ssd'
    monkeypatch.setattr(session_cache, '_fast_cache_parent', lambda *args, **kwargs: fast_parent)
    with pytest.raises(RuntimeError, match='interrupted') if fail else nullcontext():
        with session_cache.temporary_working_directory(source, 1024) as folder:
            assert folder.parent == fast_parent
            (folder / 'bucket.bin').write_bytes(b'working rows')
            if fail:
                raise RuntimeError('interrupted')
    assert not folder.exists()
    assert not list(fast_parent.iterdir())
    assert saved.read_bytes() == b'original saved data'
