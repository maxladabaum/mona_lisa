from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock
import threading

import numpy as np
import pytest

import analysis_session
from analysis_session import load_analysis_session, save_analysis_session
from paint_analysis_gui import PaintAnalysisApp


def test_fast_load_progress_counts_array_headers_instead_of_array_bytes(tmp_path, monkeypatch):
    path = tmp_path / 'fast.paintanalysis'
    arrays = [np.zeros(2_000_000), np.arange(2), np.arange(3), np.arange(4)]
    save_analysis_session(path, arrays, stored=True)
    # Make every measured update observable, without depending on machine speed.
    ticks = count()
    monkeypatch.setattr(analysis_session.time, 'monotonic', lambda: next(ticks))
    updates, threads = [], []
    def status(update):
        updates.append(update)
        threads.append(threading.get_ident())
    loads = analysis_session.json.loads
    def parse_metadata(*args, **kwargs):
        assert updates[-1]['stage'] == 'Parsing metadata'
        assert updates[-1]['percent'] is None
        return loads(*args, **kwargs)
    monkeypatch.setattr(analysis_session.json, 'loads', parse_metadata)
    result = load_analysis_session(path, {}, direct_mmap=True, status_callback=status)
    mapping = [u for u in updates if u['stage'] == 'Opening saved arrays']
    assert [u['percent'] for u in mapping] == [0, 25, 50, 75, 100]
    assert all(u['total'] == 4 and u['unit'] == 'arrays' for u in mapping)
    assert updates[-1]['stage'] == 'Releasing load buffers'
    assert all(thread == threading.get_ident() for thread in threads)
    for actual, expected in zip(result, arrays):
        np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize('mapped', [False, True])
def test_load_stage_counts_are_monotonic_and_numeric_callback_still_works(tmp_path, monkeypatch, mapped):
    path = tmp_path / 'saved.paintanalysis'
    payload = dict(array=np.arange(400_000), labels=['metadata ' * 1000] * 100)
    save_analysis_session(path, payload)
    ticks = count()
    monkeypatch.setattr(analysis_session.time, 'monotonic', lambda: next(ticks))
    monkeypatch.setattr(analysis_session, 'ARCHIVE_COPY_BYTES', 64 * 1024)
    stages, percentages = [], []
    restored = load_analysis_session(path, {}, progress_callback=percentages.append,
                                    status_callback=stages.append,
                                    array_cache_dir=tmp_path / 'cache' if mapped else None)
    assert percentages == sorted(set(percentages))
    assert percentages[0] == 0 and percentages[-1] == 100
    for name in {u['stage'] for u in stages}:
        values = [u['percent'] for u in stages if u['stage'] == name and u['percent'] is not None]
        assert values == sorted(set(values))
    metadata = [u for u in stages if u['stage'] == 'Reading metadata']
    assert len(metadata) > 3 and metadata[-1]['percent'] == 100
    if mapped:
        arrays = [u for u in stages if u['stage'] == 'Reading saved arrays']
        assert len(arrays) > 3 and arrays[-1]['percent'] == 100
    np.testing.assert_equal(restored['array'], payload['array'])
    assert restored['labels'] == payload['labels']


def test_loading_indicator_switches_between_stage_counts_and_active_animation():
    bar, label = Mock(), Mock()
    app = SimpleNamespace(_analysis_load_progress=bar, _analysis_load_percent=label)
    update = lambda value: PaintAnalysisApp._update_analysis_load_progress(app, value)
    update(dict(stage='Reading metadata', percent=100, completed=2**20, total=2**20, unit='bytes'))
    label.configure.assert_called_with(text='Reading metadata — 100% (1.0 / 1.0 MiB)')
    update(dict(stage='Parsing metadata', percent=None))
    bar.configure.assert_called_with(mode='indeterminate')
    bar.start.assert_called_once()
    label.configure.assert_called_with(text='Parsing metadata')
    update(dict(stage='Preparing saved arrays', percent=None))
    bar.start.assert_called_once()  # Do not repeatedly restart the animation.
    update(dict(stage='Opening saved arrays', percent=25, completed=1, total=4, unit='arrays'))
    assert app._analysis_load_mode == 'determinate'
    bar.configure.assert_called_with(value=25)
    label.configure.assert_called_with(text='Opening saved arrays — 25% (1 / 4 arrays)')


def test_ready_status_is_only_emitted_after_validation(tmp_path, monkeypatch):
    from test_analysis_session import fixture, RECORDS
    path = tmp_path / 'analysis.paintanalysis'
    save_analysis_session(path, fixture())
    updates = []
    def validate(payload):
        assert updates[-1] == dict(stage='Validating analysis', percent=None)
        raise ValueError('Invalid saved results')
    app = SimpleNamespace(_validate_origami_analysis=validate)
    with pytest.raises(ValueError, match='Invalid saved results'):
        PaintAnalysisApp._read_origami_analysis_file(app, path, RECORDS, status_callback=updates.append)
    assert not any(u['stage'] == 'Ready' for u in updates)


def test_unmeasured_stage_is_drawn_before_releasing_worker():
    import queue
    events = []
    displayed = SimpleNamespace(set=lambda: events.append('release worker'))
    pending = queue.Queue()
    pending.put(('analysis_io_progress', dict(stage='Parsing metadata', percent=None, _displayed=displayed)))
    app = SimpleNamespace(worker_queue=pending,
                          _update_analysis_load_progress=lambda value: events.append(value['stage']),
                          update_idletasks=lambda: events.append('draw label'),
                          after=Mock(), _poll_worker=Mock())
    PaintAnalysisApp._poll_worker(app)
    assert events == ['Parsing metadata', 'draw label', 'release worker']
