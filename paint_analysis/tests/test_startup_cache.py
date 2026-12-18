from types import SimpleNamespace
from unittest.mock import Mock

import paint_analysis_gui as gui
from session_cache import remove_legacy_session_caches


def test_close_does_not_offer_or_write_restart_cache(monkeypatch):
    prompt = Mock(side_effect=AssertionError('Unexpected cache prompt'))
    monkeypatch.setattr(gui.messagebox, 'askyesno', prompt)
    app = SimpleNamespace(destroy=Mock())
    gui.PaintAnalysisApp._on_close(app)
    prompt.assert_not_called()
    app.destroy.assert_called_once()


def test_load_reads_requested_source_without_restoring_old_correction(tmp_path, monkeypatch):
    source = tmp_path / 'source.csv'
    source.write_text('frame,x,y\n0,1,2\n')
    results = []
    app = SimpleNamespace(
        _file_dialog_initial_dir=lambda: tmp_path, _remember_file_dialog_dir=Mock(),
        _show_load_progress=Mock(), _load_progress_callback=Mock(), status=Mock(),
        _run_worker=lambda fn: results.append(fn()),
    )
    monkeypatch.setattr(gui.filedialog, 'askopenfilename', lambda **kwargs: str(source))
    gui.PaintAnalysisApp.load_file(app)
    kind, loaded = results[0]
    assert kind == 'loaded'
    assert loaded.locs.x.tolist() == [1]
    assert list(tmp_path.iterdir()) == [source]


def test_cleanup_is_limited_to_known_legacy_cache_files(tmp_path):
    generated = [tmp_path / ('session-' + 'a' * 24 + '.h5'),
                 tmp_path / ('.session-' + 'b' * 24 + '.h5.123.tmp'),
                 tmp_path / 'latest-session.json', tmp_path / 'next-startup-session.json']
    protected = [tmp_path / 'saved.paintanalysis', tmp_path / 'corrected.csv',
                 tmp_path / 'source.h5', tmp_path / 'session-user.h5']
    for path in generated + protected:
        path.write_bytes(b'retained data')
    link = tmp_path / ('session-' + 'c' * 24 + '.h5')
    link.symlink_to(protected[2])
    count, size = remove_legacy_session_caches(tmp_path)
    assert count == len(generated)
    assert size == len(generated) * len(b'retained data')
    assert all(not path.exists() for path in generated)
    assert all(path.read_bytes() == b'retained data' for path in protected)
    assert link.is_symlink()
