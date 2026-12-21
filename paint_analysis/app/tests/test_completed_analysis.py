from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile, ZIP_STORED
import gc

import numpy as np
import pandas as pd
import pytest

import analysis_session
import completed_analysis as completed
import paint_analysis_gui as gui
from test_tile_checkpoint import run_fixture
from test_analysis_session import fixture, RECORDS
from test_analysis_view_restore import app, populate, restore_tk_default_root
from test_classification_design import design_fixture


@pytest.fixture(autouse=True)
def small_fixture_reserve(monkeypatch):
    monkeypatch.setattr(completed, 'MINIMUM_FREE_BYTES', 0)
    gc.collect()
    yield
    gc.collect()


def finished_run(tmp_path):
    live, run, tile = run_fixture()
    document, _, _ = design_fixture()
    run['analysis']['state']['origami_image_manifest'] = document
    run['analysis']['state']['drift'] = np.arange(12, dtype=float).reshape(6, 2)
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(tile)))
    kind, result = live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    return live, run, kind, result


def test_whole_image_completion_saves_final_results_and_opens_without_tiles_or_extraction(tmp_path, monkeypatch):
    live, run, kind, result = finished_run(tmp_path)
    path = tmp_path / completed.COMPLETED_FILENAME
    assert result['_completed_analysis_path'] == path
    assert '_completed_analysis_save_error' not in result
    assert path.exists()
    with ZipFile(path) as archive:
        assert archive.comment == completed.COMPLETED_COMMENT
        assert all(member.compress_type == ZIP_STORED for member in archive.infolist())
    # A renamed/moved final archive remains independent of its recovery folder.
    moved = tmp_path / 'my-finished-analysis.paintanalysis'
    path.rename(moved)
    for file in tmp_path.glob('tile-*.paintanalysis'):
        file.unlink()
    (tmp_path / 'run.paintanalysis').unlink()
    monkeypatch.setattr(gui, 'analysis_cache_parent', Mock(side_effect=AssertionError('Extracted fast archive')))
    original_open = ZipFile.open
    def metadata_only(self, member, *args, **kwargs):
        assert getattr(member, 'filename', member) == 'manifest.json'
        return original_open(self, member, *args, **kwargs)
    monkeypatch.setattr(ZipFile, 'open', metadata_only)
    percentages = []
    saved = live._read_origami_analysis_file(moved, live._analysis_record_types(), percentages.append)
    assert percentages[-1] == 100
    assert 'checkpoint_version' not in saved
    assert saved['completed_run'] == {'run_id': run['run_id'], 'tiles': 2}
    state = saved['state']
    assert state['origami_multi_template_counts'] == {'A': 24, 'Full': 24}
    assert saved['settings']['origami_plot_option'] == 'Origami type counts'
    pd.testing.assert_frame_equal(state['origami_source_locs'], result['locs'])
    pd.testing.assert_frame_equal(state['loaded'].locs, run['analysis']['state']['loaded'].locs)
    np.testing.assert_equal(state['origami_source_points_nm'], result['points_nm'])
    np.testing.assert_equal(state['drift'], run['analysis']['state']['drift'])
    assert state['origami_image_manifest'] == run['analysis']['state']['origami_image_manifest']
    assert isinstance(state['origami_source_points_nm'], np.memmap)
    for item in result['templates']:
        picks = state['origami_multi_template_results'][item['name']]['picks']
        for field in fields(picks):
            from test_tiled_aggregation import equal
            equal(getattr(picks, field.name), getattr(item['picks'], field.name))
    assert state['origami_staged_candidates'] is None
    assert state['origami_loaded_roi_nm'] is None
    # The seed retains its original validation-ROI results/settings.
    assert run['analysis']['state']['origami_multi_template_counts'] == {'A': 12, 'Full': 12}
    reopened = app()
    reopened._install_origami_analysis(saved, render=False)
    assert reopened.origami_multi_template_counts == {'A': 24, 'Full': 24}
    assert reopened.origami_plot_option.get() == 'Origami type counts'


def test_single_template_snapshot_preserves_combined_overlay_and_clears_old_multi_results(tmp_path):
    original = fixture()
    state = original['state']
    run = dict(run_id='single', analysis=original, context=dict(tile_lattice=[(0, 1, 0, 1)],
               tile_indices=[0], source_params={'source': 'Corrected localizations'}))
    payload = dict(points_nm=state['origami_source_points_nm'], locs=state['origami_source_locs'],
        source='Whole image', source_path=state['loaded'].path, picks=state['origami_pick_result'],
        identification_params=state['origami_identification_params'], result=state['origami_result'],
        source_count=len(state['origami_source_locs']), render_settings={'pixel_size_nm': 1.},
        occupancy_threshold=1, tile_count=1)
    path = completed.save_completed_analysis(tmp_path, run, 'origami_tiled', payload,
        validate=lambda value: gui.PaintAnalysisApp._validate_origami_analysis(None, value))
    assert path is not None
    saved = analysis_session.load_analysis_session(path, RECORDS, direct_mmap=True,
                                                 expected_comment=completed.COMPLETED_COMMENT)
    gui.PaintAnalysisApp._validate_origami_analysis(None, saved)
    assert saved['state']['origami_multi_template_results'] == {}
    assert saved['state']['origami_multi_template_counts'] == {}
    np.testing.assert_equal(saved['state']['origami_result'].site_counts, payload['result'].site_counts)
    assert saved['settings']['origami_plot_option'] == 'Aligned density'
    assert original['state']['origami_multi_template_results']


@pytest.mark.parametrize('mode', ['paused', 'preview', 'subset'])
def test_partial_runs_and_previews_never_overwrite_completed_file(tmp_path, mode):
    live, run, tile = run_fixture()
    prior = tmp_path / completed.COMPLETED_FILENAME
    prior.write_bytes(b'previous completed analysis')
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(tile)))
    if mode == 'paused':
        import threading
        pause = threading.Event()
        pause.set()
        live._tiled_control = dict(directory=tmp_path, run=run, pause=pause, state='running')
        _, result = live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
        assert result['params']['_tiled_paused']
    elif mode == 'subset':
        run['context']['tile_indices'] = np.array([0])
        _, result = live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    else:
        from tile_checkpoint import TileCheckpoint
        store = TileCheckpoint(tmp_path, run['run_id'], live._analysis_record_types())
        for i, bounds in enumerate(run['context']['tile_lattice']):
            store.save(i, bounds, 'multi', deepcopy(tile))
        _, result = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert '_completed_analysis_path' not in result
    assert prior.read_bytes() == b'previous completed analysis'


def test_failed_save_keeps_results_old_save_and_tile_checkpoints(tmp_path, monkeypatch):
    live, run, kind, result = finished_run(tmp_path)
    path = tmp_path / completed.COMPLETED_FILENAME
    before = {p.name: p.read_bytes() for p in tmp_path.glob('*.paintanalysis')}
    monkeypatch.setattr(completed, 'MINIMUM_FREE_BYTES', 16 * 1024**3)
    monkeypatch.setattr(analysis_session.shutil, 'disk_usage', lambda _: SimpleNamespace(free=15 * 1024**3))
    _, second = live._checkpointed_tiled_worker(tmp_path, run)
    assert '_completed_analysis_save_error' in second
    assert '_completed_analysis_path' not in second
    np.testing.assert_equal(second['counts'], result['counts'])
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob('*.paintanalysis')}
    assert not list(tmp_path.glob('.*.tmp'))
    warning = Mock()
    monkeypatch.setattr(gui.messagebox, 'showwarning', warning)
    live._report_completed_analysis_save(second)
    warning.assert_called_once()
    assert 'automatic save failed' in live.status.get()


def test_interrupted_save_is_replaced_only_after_success(tmp_path, monkeypatch):
    live, run, kind, result = finished_run(tmp_path)
    path = tmp_path / completed.COMPLETED_FILENAME
    before = path.read_bytes()
    orphan = tmp_path / f'.{completed.COMPLETED_FILENAME}orphan.tmp'
    orphan.write_bytes(b'interrupted write')
    save = completed.save_analysis_session
    def interrupted(*args, **kwargs):
        def fail(size):
            raise OSError('disconnected output drive')
        kwargs['progress_callback'] = fail
        return save(*args, **kwargs)
    monkeypatch.setattr(completed, 'save_analysis_session', interrupted)
    copy = {k: v for k, v in result.items() if not k.startswith('_completed_analysis')}
    assert completed.save_completed_analysis(tmp_path, run, kind, copy) is None
    assert 'disconnected' in copy['_completed_analysis_save_error']
    assert path.read_bytes() == before
    assert not orphan.exists()
    assert not list(tmp_path.glob('.*.tmp'))


def test_finishing_a_paused_full_image_creates_the_fast_save(tmp_path):
    import threading
    live, run, tile = run_fixture()
    pause = threading.Event()
    pause.set()
    live._tiled_control = dict(directory=tmp_path, run=run, pause=pause, state='running')
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(tile)))
    _, partial = live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    assert partial['params']['_tiled_paused']
    assert not (tmp_path / completed.COMPLETED_FILENAME).exists()
    live._tiled_control = None
    _, final = live._checkpointed_tiled_worker(tmp_path, run)
    assert live._identify_origami_worker.call_count == 2
    assert final['_completed_analysis_path'].exists()
    assert '_completed_analysis_save_error' not in final


@pytest.mark.parametrize('fail_save', [False, True])
def test_queued_images_save_their_own_results_and_report_save_failures(tmp_path, monkeypatch, fail_save):
    import threading
    from image_analysis_queue import ImageAnalysisQueue
    from test_image_analysis_queue import image_files, configuration
    pairs, _ = image_files(tmp_path, count=1)
    live, config = configuration()
    if fail_save:
        monkeypatch.setattr(completed, 'save_analysis_session', Mock(side_effect=OSError('output drive full')))
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    outcome = batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                        gui.PaintAnalysisApp._process_queued_image, threading.Event())
    assert outcome == 'completed'
    job = batch.manifest['jobs'][0]
    assert job['summary']['counts']['Accepted'] == 2
    if fail_save:
        assert 'fast-opening save failed' in job['message']
        assert job['summary']['completed_analysis_save_error'] == 'output drive full'
    else:
        path = Path(job['summary']['completed_analysis_path'])
        saved = live._read_origami_analysis_file(path, live._analysis_record_types())
        assert saved['state']['loaded'].path == Path(pairs[0][0])
        assert saved['state']['origami_pick_result'].accepted_count == 2
        assert saved['state']['origami_multi_template_results'] == {}


def test_fast_format_marker_cannot_bypass_numeric_format_validation(tmp_path):
    value = fixture()
    path = tmp_path / 'renamed.paintanalysis'
    analysis_session.save_analysis_session(path, value, archive_comment=completed.COMPLETED_COMMENT)
    reader = SimpleNamespace(_validate_origami_analysis=lambda payload: gui.PaintAnalysisApp._validate_origami_analysis(None, payload))
    with pytest.raises(ValueError, match='uncompressed'):
        gui.PaintAnalysisApp._read_origami_analysis_file(reader, path, RECORDS)
