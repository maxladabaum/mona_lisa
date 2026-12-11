from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import tile_checkpoint
from test_tile_checkpoint import run_fixture


def test_low_system_disk_stops_with_recovery_instructions(monkeypatch):
    monkeypatch.setattr(tile_checkpoint.sys, 'platform', 'darwin')
    monkeypatch.setattr(tile_checkpoint.shutil, 'disk_usage', lambda path: SimpleNamespace(free=187_000_000))
    with pytest.raises(tile_checkpoint.LowSystemDiskSpaceError, match='Completed tile checkpoints are retained'):
        tile_checkpoint.check_system_disk_headroom()


def test_sufficient_disk_space_allows_work(monkeypatch):
    monkeypatch.setattr(tile_checkpoint.sys, 'platform', 'darwin')
    monkeypatch.setattr(tile_checkpoint.shutil, 'disk_usage', lambda path: SimpleNamespace(free=4 * 1024 ** 3))
    tile_checkpoint.check_system_disk_headroom()


def test_resume_stops_before_processing_or_modifying_checkpoints(tmp_path, monkeypatch):
    import paint_analysis_gui as gui
    live, run, _ = run_fixture()
    saved = tmp_path / 'tile-00000000.paintanalysis'
    saved.write_bytes(b'existing checkpoint')
    monkeypatch.setattr(gui, 'check_system_disk_headroom', Mock(
        side_effect=tile_checkpoint.LowSystemDiskSpaceError('Free startup-disk space')))
    live._tiled_origami_worker = Mock()
    with pytest.raises(tile_checkpoint.LowSystemDiskSpaceError):
        live._checkpointed_tiled_worker(tmp_path, run)
    live._tiled_origami_worker.assert_not_called()
    assert saved.read_bytes() == b'existing checkpoint'


@pytest.mark.parametrize('lose_space_during_write', [False, True])
def test_optional_drift_cache_preserves_previous_cache_on_low_space(tmp_path, monkeypatch, lose_space_during_write):
    import numpy as np
    import pandas as pd
    import paint_analysis_gui as gui
    source = tmp_path / 'source.csv'
    source.write_text('source')
    locs = pd.DataFrame({'frame': np.arange(8, dtype=np.uint32), 'x': np.ones(8), 'y': np.ones(8)})
    loaded = gui.LoadedData(source, locs, [{'Frames': 8, 'Pixelsize': 130.}], {})
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    settings = {'method': 'file'}
    cache = gui._development_cache_path(source, settings, cache_dir)
    cache.write_bytes(b'previous cache')
    latest = cache_dir / gui.LATEST_DEVELOPMENT_SESSION_FILE.name
    latest.write_bytes(b'previous startup request')
    calls = []

    def disk_usage(path):
        calls.append(path)
        # Let preflight and the first chunk pass, then simulate swap growth.
        free = 100 * 1024 ** 3 if lose_space_during_write and len(calls) <= 4 else 2 * 1024 ** 3
        return SimpleNamespace(free=free)

    monkeypatch.setattr(gui.sys, 'platform', 'darwin')
    monkeypatch.setattr(gui.shutil, 'disk_usage', disk_usage)
    assert gui.save_development_session_cache(loaded, locs, None, 'File drift', settings, cache_dir) is None
    assert len(calls) == (5 if lose_space_during_write else 1)
    assert cache.read_bytes() == b'previous cache'
    assert latest.read_bytes() == b'previous startup request'
    assert set(cache_dir.iterdir()) == {cache, latest}


def test_cache_checks_startup_disk_even_when_destination_has_space(tmp_path, monkeypatch):
    import paint_analysis_gui as gui
    monkeypatch.setattr(gui.sys, 'platform', 'darwin')
    monkeypatch.setattr(gui.shutil, 'disk_usage', lambda path: SimpleNamespace(
        free=100 * 1024 ** 3 if path == tmp_path else 1024 ** 3))
    with pytest.raises(OSError, match='startup disk'):
        gui._check_development_cache_space(tmp_path, 1000)
