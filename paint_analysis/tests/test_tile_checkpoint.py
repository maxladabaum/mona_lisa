from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

import tile_checkpoint
from analysis_session import save_analysis_session
from tile_checkpoint import TileCheckpoint, checkpoint_lock, load_checkpoint_run
from test_analysis_view_restore import app, populate, restore_tk_default_root


def run_fixture():
    live = populate(app())
    live._worker_status = Mock()
    live._origami_identification_worker_progress = Mock()
    payload = dict(templates=[dict(name=name, **value) for name, value in live.origami_multi_template_results.items()],
                   counts=np.array([12, 12]), unclassified_count=12,
                   unclassified_centers_nm=live.origami_multi_template_unclassified_centers_nm,
                   unclassified_details=[])
    run = dict(checkpoint_version=1, run_id='test-run', analysis=live._capture_origami_analysis(),
               context=dict(source_locs=live.corrected_locs, pixelsize=1.,
                            tile_lattice=[(-50., 1800., -50., 50.), (1800., 4000., -50., 50.)],
                            tile_indices=np.array([0, 1]),
                            identification_params=dict(custom_templates=('A', 'Full'), identification_generation=7),
                            source_params={'source': 'Corrected localizations', 'active_filters': []},
                            overlay_params={'source_path': live.loaded.path}))
    return live, run, payload


def test_prefetch_overlaps_one_read_and_releases_after_interruption(tmp_path, monkeypatch):
    from threading import Event, get_ident
    bounds = (0, 1, 0, 1)
    store = TileCheckpoint(tmp_path, 'prefetch', {})
    for index in (2, 4, 7):
        store.save(index, bounds, 'single', {'core_count': index})
    original_read = store._read_tile_bytes
    original_load = tile_checkpoint.load_analysis_session
    ready = Event()
    reads = []
    caller = get_ident()

    def read(index):
        result = original_read(index)
        reads.append((index, get_ident()))
        if index == 4:
            ready.set()
        return result

    def load(*args, **kwargs):
        assert ready.wait(5), 'Next compressed tile was not read during current decoding'
        assert kwargs['archive_data'] is not None
        return original_load(*args, **kwargs)

    monkeypatch.setattr(store, '_read_tile_bytes', read)
    monkeypatch.setattr(tile_checkpoint, 'load_analysis_session', load)
    with pytest.raises(RuntimeError, match='interrupted'):
        with store.prefetch([2, 4, 7]):
            assert store.load(2, bounds, 'single') == {'core_count': 2}
            assert store.load(4, bounds, 'single') == {'core_count': 4}
            raise RuntimeError('interrupted')
    assert store._read_ahead is None
    assert (2, caller) in reads
    assert any(index == 4 and thread != caller for index, thread in reads)
    assert sum(index == 4 for index, _ in reads) == 1
    assert all(index in (2, 4, 7) for index, _ in reads)


def test_prefetch_handles_missing_corrupt_skipped_and_foreign_tiles(tmp_path):
    bounds = (0, 1, 0, 1)
    store = TileCheckpoint(tmp_path, 'prefetch', {})
    for index in (0, 1, 3, 4, 5):
        store.save(index, bounds, 'single', {'core_count': index})
    store.path(1).write_bytes(b'incomplete archive')
    with store.prefetch(range(6)):
        assert store.load(0, bounds, 'single') == {'core_count': 0}
        assert store.load(1, bounds, 'single') is None
        assert store.load(2, bounds, 'single') is None
        assert store.load(3, bounds, 'single') == {'core_count': 3}
        # Skipping a scheduled tile must not decode it as the requested tile.
        assert store.load(5, bounds, 'single') == {'core_count': 5}
        assert store.load(4, (9, 10, 0, 1), 'single') is None
    assert store._read_ahead is None


def test_prefetch_streams_large_archives_and_propagates_disk_errors(tmp_path, monkeypatch):
    from pathlib import Path
    store = TileCheckpoint(tmp_path, 'prefetch', {})
    with store.path(0).open('wb') as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', Mock(side_effect=AssertionError('Large archive was buffered')))
        assert store._read_tile_bytes(0) is None
    store.save(1, (0, 1, 0, 1), 'single', {})
    monkeypatch.setattr(store, '_read_tile_bytes', Mock(side_effect=OSError(13, 'permission denied')))
    with store.prefetch([1]):
        with pytest.raises(OSError, match='permission denied'):
            store.load(1, (0, 1, 0, 1), 'single')


def test_crash_after_first_tile_resumes_from_embedded_snapshot(tmp_path, monkeypatch):
    live, run, payload = run_fixture()
    live._identify_origami_worker = Mock(side_effect=[('origami_multi_picks', deepcopy(payload)), RuntimeError('simulated crash')])
    with pytest.raises(RuntimeError, match='simulated crash'):
        live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    assert (tmp_path / 'run.paintanalysis').exists()
    assert (tmp_path / 'tile-00000000.paintanalysis').exists()
    assert not (tmp_path / 'tile-00000001.paintanalysis').exists()
    recovered = load_checkpoint_run(tmp_path, live._analysis_record_types())
    np.testing.assert_allclose(recovered['context']['source_locs'], live.corrected_locs)
    # A new app process can restore despite the original CSV not existing.
    resumed = populate(app())
    resumed._worker_status = Mock()
    resumed._origami_identification_worker_progress = Mock()
    resumed._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    recovered['context']['identification_params']['identification_generation'] = 99
    kind, actual = resumed._checkpointed_tiled_worker(tmp_path, recovered)
    assert kind == 'origami_multi_picks'
    resumed._identify_origami_worker.assert_called_once()
    assert resumed._identify_origami_worker.call_args.args[0][:, 0].min() >= 1800.
    np.testing.assert_array_equal(actual['counts'], [24, 24])
    assert actual['unclassified_count'] == 24
    assert actual['candidate_count'] == 72
    assert all(item['params']['identification_generation'] == 99 for item in actual['templates'])
    # Once all tiles are saved, even a crash during aggregation loses no tile work.
    resumed._identify_origami_worker = Mock(side_effect=AssertionError('Recomputed a completed tile'))
    monkeypatch.setattr(np, 'column_stack', Mock(side_effect=AssertionError(
        'Gathered source coordinates for an already saved tile')))
    _, again = resumed._checkpointed_tiled_worker(tmp_path, recovered)
    np.testing.assert_array_equal(again['counts'], actual['counts'])
    for left, right in zip(actual['templates'], again['templates']):
        np.testing.assert_array_equal(left['picks'].accepted_mask, right['picks'].accepted_mask)
        for region_a, region_b in zip(left['picks'].aligned_regions, right['picks'].aligned_regions):
            np.testing.assert_allclose(region_a, region_b)


def test_incomplete_or_foreign_tiles_are_recomputed_and_disk_failure_preserves_prior_tiles(tmp_path, monkeypatch):
    store = TileCheckpoint(tmp_path, 'one', {}, Mock())
    store.save(0, (0, 1, 0, 1), 'single', {'core_count': 3})
    assert store.load(0, (0, 1, 0, 1), 'single') == {'core_count': 3}
    assert store.load(0, (0, 2, 0, 1), 'single') is None
    assert TileCheckpoint(tmp_path, 'two', {}).load(0, (0, 1, 0, 1), 'single') is None
    store.path(1).write_bytes(b'interrupted zip')
    assert store.load(1, (1, 2, 0, 1), 'single') is None
    before = store.path(0).read_bytes()
    monkeypatch.setattr(tile_checkpoint, 'save_analysis_session', Mock(side_effect=OSError(28, 'No space left')))
    with pytest.raises(OSError, match='Previously saved tiles are retained'):
        store.save(2, (2, 3, 0, 1), 'single', {})
    assert store.path(0).read_bytes() == before


def test_checkpoint_lock_prevents_two_writers_and_releases_after_error(tmp_path):
    with pytest.raises(RuntimeError):
        with checkpoint_lock(tmp_path):
            with pytest.raises(ValueError, match='already in use'):
                with checkpoint_lock(tmp_path):
                    pass
            raise RuntimeError('crash')
    with checkpoint_lock(tmp_path):
        pass


def test_single_template_resume_skips_completed_detection(tmp_path, monkeypatch):
    import paint_analysis_gui as gui
    live, run, _ = run_fixture()
    picks = live.origami_pick_result
    params = dict(live.origami_identification_params,
                  pick_bin_size_nm=5., connect_distance_nm=20., density_threshold=.2,
                  alignment_pixel_nm=2., alignment_iterations=2)
    params.pop('custom_templates', None)
    run['context']['identification_params'] = params
    run['context']['overlay_params'].update(
        rows=2, columns=2, spacing_x_nm=10., spacing_y_nm=10., site_radius_nm=3.,
        g5m_sigma_min_nm=1., g5m_sigma_max_nm=8., g5m_min_locs=2, g5m_bic_patience=2,
        allow_mirror=False, overlay_pixel_nm=1., overlay_padding_nm=2., overlay_blur_nm=1.)
    detect = Mock(side_effect=[deepcopy(picks), RuntimeError('interrupted')])
    monkeypatch.setattr(gui, 'identify_origami_regions', detect)
    with pytest.raises(RuntimeError, match='interrupted'):
        live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    detect = Mock(return_value=deepcopy(picks))
    monkeypatch.setattr(gui, 'identify_origami_regions', detect)
    monkeypatch.setattr(gui, 'align_picked_origamis', Mock(return_value=object()))
    _, preview = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    detect.assert_not_called()
    expected = sum(bool(accepted) and np.median(region[:, 0]) < 1800.
                   for region, accepted in zip(picks.regions, picks.accepted_mask))
    assert preview['picks'].accepted_count == expected
    assert preview['identification_params']['_checkpoint_preview'] == {'completed': 1, 'planned': 2}
    kind, result = live._checkpointed_tiled_worker(tmp_path, load_checkpoint_run(tmp_path, live._analysis_record_types()))
    assert kind == 'origami_tiled'
    detect.assert_called_once()
    assert result['picks'].accepted_count == 12
    assert result['candidate_count'] == 36


def test_resume_restores_saved_configuration_and_rebases_generation(tmp_path):
    live, run, _ = run_fixture()
    saved_generation = live.origami_identification_generation
    restored = populate(app())
    restored.origami_identification_generation = 100
    for name in ('origami_identify_button', 'origami_tiled_button', 'origami_n_tiles_button', 'origami_random_roi_button'):
        setattr(restored, name, Mock())
    restored._set_origami_step_progress = Mock()
    restored._remember_file_dialog_dir = Mock()
    restored._run_worker = Mock()
    restored._checkpointed_tiled_worker = Mock()
    restored._resume_tiled_checkpoint(tmp_path, run)
    assert restored.origami_identification_running
    assert run['context']['identification_params']['identification_generation'] == restored.origami_identification_generation
    assert restored.origami_identification_generation != saved_generation
    assert restored.origami_checkpoint_location.get() == str(tmp_path)
    restored._run_worker.call_args.args[0]()
    restored._checkpointed_tiled_worker.assert_called_once_with(tmp_path, run)


def test_load_analysis_recognizes_recovery_snapshot_and_routes_to_resume(tmp_path):
    live, run, _ = run_fixture()
    path = tmp_path / 'run.paintanalysis'
    save_analysis_session(path, run)
    restored = app()
    recovered = restored._read_origami_analysis_file(path, restored._analysis_record_types())
    assert recovered['run_id'] == run['run_id']
    restored._resume_tiled_checkpoint = Mock()
    restored._choose_checkpoint_load_action = Mock(return_value="resume")
    restored._install_origami_analysis = Mock()
    dialog = Mock()
    restored._analysis_io_dialog = dialog
    restored.analysis_io_busy = True
    restored._complete_origami_analysis_io(path, True, recovered, None)
    assert not restored.analysis_io_busy
    dialog.destroy.assert_called_once()
    restored._resume_tiled_checkpoint.assert_called_once_with(tmp_path, recovered)
    restored._install_origami_analysis.assert_not_called()
    assert 'Resuming tiled analysis' in restored.status.get()


def test_regular_analysis_load_still_validates_and_single_tile_explains_recovery(tmp_path):
    live, run, _ = run_fixture()
    normal = tmp_path / 'normal.paintanalysis'
    save_analysis_session(normal, run['analysis'])
    restored = app()
    analysis = restored._read_origami_analysis_file(normal, restored._analysis_record_types())
    assert 'state' in analysis and 'settings' in analysis
    tile = TileCheckpoint(tmp_path, run['run_id'], restored._analysis_record_types())
    tile.save(0, (0, 1, 0, 1), 'single', {})
    with pytest.raises(ValueError, match='Open run.paintanalysis'):
        restored._read_origami_analysis_file(tile.path(0), restored._analysis_record_types())


def test_preview_uses_only_completed_tiles_without_writing_or_processing(tmp_path, monkeypatch):
    live, run, payload = run_fixture()
    live._identify_origami_worker = Mock(side_effect=[('origami_multi_picks', deepcopy(payload)), RuntimeError('interrupted')])
    with pytest.raises(RuntimeError):
        live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    before = {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}
    live._identify_origami_worker = Mock(side_effect=AssertionError('Preview ran an unfinished tile'))
    with monkeypatch.context() as patch:
        patch.setattr(TileCheckpoint, 'save', Mock(side_effect=AssertionError('Preview wrote a tile')))
        kind, partial = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert kind == 'origami_multi_picks'
    np.testing.assert_array_equal(partial['counts'], [12, 12])
    assert partial['unclassified_count'] == 12
    assert partial['candidate_count'] == 36
    assert partial['points_nm'][:, 0].max() < 1800.
    assert partial['params']['_checkpoint_preview'] == {'completed': 1, 'planned': 2}
    assert all(item['params']['_checkpoint_preview']['completed'] == 1 for item in partial['templates'])
    assert before == {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}
    # Resuming after inspection still runs only the unfinished tile.
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    _, completed = live._checkpointed_tiled_worker(tmp_path, run)
    live._identify_origami_worker.assert_called_once()
    np.testing.assert_array_equal(completed['counts'], [24, 24])
    assert '_checkpoint_preview' not in completed['params']


def test_preview_graphs_keep_partial_label_after_save_and_load(tmp_path):
    live, run, _ = run_fixture()
    for entry in live.origami_multi_template_results.values():
        entry['params']['_checkpoint_preview'] = {'completed': 1, 'planned': 5}
    live.origami_template_result_view.set('All templates')
    live.origami_plot_option.set('Origami type counts')
    live.render_origami_plot()
    labels = [text for text in live.origami_figure.texts if text.get_gid() == 'checkpoint-preview']
    assert len(labels) == 1
    assert labels[0].get_text() == 'PARTIAL ANALYSIS — 1/5 tiles'
    live.origami_show_legends.set(False)
    live._toggle_origami_legends()
    assert len([t for t in live.origami_figure.texts if t.get_gid() == 'checkpoint-preview']) == 1
    path = tmp_path / 'partial.paintanalysis'
    save_analysis_session(path, live._capture_origami_analysis())
    restored = app()
    restored._install_origami_analysis(restored._read_origami_analysis_file(path, restored._analysis_record_types()))
    assert any(t.get_text() == 'PARTIAL ANALYSIS — 1/5 tiles' for t in restored.origami_figure.texts)


def test_preview_with_no_completed_tiles_does_not_start_detection(tmp_path):
    live, run, _ = run_fixture()
    live._identify_origami_worker = Mock(side_effect=AssertionError('Unexpected tile processing'))
    with pytest.raises(ValueError, match='No completed nonempty tile'):
        live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    live._identify_origami_worker.assert_not_called()


def test_load_checkpoint_preview_choice_routes_without_resuming(tmp_path):
    live, run, _ = run_fixture()
    live._choose_checkpoint_load_action = Mock(return_value='preview')
    live._resume_tiled_checkpoint = Mock()
    live._complete_origami_analysis_io(tmp_path / 'run.paintanalysis', True, run, None)
    live._resume_tiled_checkpoint.assert_called_once_with(tmp_path, run, preview_only=True)


def test_aggregation_reuses_shared_arrays_and_maps_large_results(tmp_path):
    from dataclasses import replace
    from origami_analysis import concatenate_origami_pick_results
    live, _, _ = run_fixture()
    first = live.origami_pick_result
    large = np.arange(200_000, dtype=float).reshape(1, -1)
    left = replace(first, alignment_candidate_images=large)
    right = replace(first, alignment_candidate_images=large.copy())
    cache = {}
    combined = concatenate_origami_pick_results([left, right], shared_arrays=cache, array_directory=tmp_path)
    other = concatenate_origami_pick_results(
        [replace(left, accepted_mask=~left.accepted_mask), replace(right, accepted_mask=~right.accepted_mask)],
        shared_arrays=cache, array_directory=tmp_path)
    assert isinstance(combined.alignment_candidate_images, np.memmap)
    assert combined.alignment_candidate_images is other.alignment_candidate_images
    assert combined.point_counts is other.point_counts
    assert not np.array_equal(combined.accepted_mask, other.accepted_mask)
    np.testing.assert_array_equal(combined.alignment_candidate_images, np.concatenate([large, large]))


def test_gui_session_loader_maps_large_arrays_beside_archive(tmp_path):
    live, _, _ = run_fixture()
    payload = live._capture_origami_analysis()
    # Unused additional data verifies the GUI path, without affecting validation.
    payload['large_probe'] = np.arange(40_000, dtype=float)
    path = tmp_path / 'saved.paintanalysis'
    save_analysis_session(path, payload)
    restored = live._read_origami_analysis_file(path, live._analysis_record_types())
    assert isinstance(restored['large_probe'], np.memmap)
    assert (tmp_path / '.analysis-cache').is_dir()
    np.testing.assert_equal(restored['large_probe'], payload['large_probe'])


def test_partial_preview_reads_only_requested_completed_windows(tmp_path, monkeypatch):
    live, run, payload = run_fixture()
    live._identify_origami_worker = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    live._checkpointed_tiled_worker(tmp_path, run, initialize=True)
    before = {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}
    original_load = TileCheckpoint.load
    reads = []

    def tracked_load(store, index, bounds, mode):
        reads.append(index)
        return original_load(store, index, bounds, mode)

    from tiled_aggregation import StreamingTileResults
    original_index = StreamingTileResults.tile_index

    def selected_index(writer, *args, **kwargs):
        assert reads == [0], "Source indexing must happen after loading the selected tile"
        assert kwargs['included_tiles'] == [0]
        return original_index(writer, *args, **kwargs)

    monkeypatch.setattr(StreamingTileResults, 'tile_index', selected_index)
    monkeypatch.setattr(TileCheckpoint, 'load', tracked_load)
    live._identify_origami_worker = Mock(side_effect=AssertionError('Recomputed a tile'))
    _, partial = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True, window_limit=1)
    assert reads == [0]
    np.testing.assert_array_equal(partial['counts'], [12, 12])
    assert partial['params']['_checkpoint_preview'] == {'completed': 1, 'planned': 2}
    assert before == {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}
    np.testing.assert_array_equal(run['context']['tile_indices'], [0, 1])


def test_load_checkpoint_partial_choice_routes_with_limit(tmp_path):
    live, run, _ = run_fixture()
    live._choose_checkpoint_load_action = Mock(return_value='partial:3')
    live._resume_tiled_checkpoint = Mock()
    live._complete_origami_analysis_io(tmp_path / 'run.paintanalysis', True, run, None)
    live._resume_tiled_checkpoint.assert_called_once_with(tmp_path, run, preview_only=True, window_limit=3)


@pytest.mark.parametrize('preview_only', [False, True])
def test_folder_loading_defers_snapshot_render_until_tiles_are_loaded(tmp_path, preview_only):
    live, run, _ = run_fixture()
    live._install_origami_analysis = Mock()
    live._start_tiled_checkpoint = Mock()
    live._set_origami_step_progress = Mock()
    live._remember_file_dialog_dir = Mock()
    for name in ('origami_identify_button', 'origami_tiled_button',
                 'origami_n_tiles_button', 'origami_random_roi_button'):
        setattr(live, name, Mock())
    live._resume_tiled_checkpoint(tmp_path, run, preview_only=preview_only)
    live._install_origami_analysis.assert_called_once_with(run['analysis'], render=False)
    if preview_only:
        live._start_tiled_checkpoint.assert_called_once_with(tmp_path, run, completed_only=True, window_limit=None)
    else:
        live._start_tiled_checkpoint.assert_called_once_with(tmp_path, run)


@pytest.mark.parametrize('reverse_order', [False, True])
def test_complete_preview_skips_unused_source_index_and_preserves_full_context(tmp_path, monkeypatch, reverse_order):
    import pandas as pd
    from tiled_aggregation import StreamingTileResults
    live, run, payload = run_fixture()
    context = run['context']
    # Full-field context includes source points outside the classified lattice.
    extra = context['source_locs'].iloc[:1].copy()
    extra['x'] = 9000.
    context['source_locs'] = pd.concat([context['source_locs'], extra])
    if reverse_order:
        context['tile_indices'] = context['tile_indices'][::-1]
    store = TileCheckpoint(tmp_path, run['run_id'], live._analysis_record_types())
    for index in context['tile_indices']:
        store.save(int(index), context['tile_lattice'][index], 'multi', deepcopy(payload))
    before = {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}
    monkeypatch.setattr(StreamingTileResults, 'tile_index', Mock(side_effect=AssertionError('Unused source index built')))
    monkeypatch.setattr(StreamingTileResults, 'source_table', Mock(side_effect=AssertionError('Full source table copied')))
    live._identify_origami_worker = Mock(side_effect=AssertionError('Recomputed a saved tile'))
    _, actual = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert actual['locs'] is context['source_locs']
    np.testing.assert_array_equal(actual['points_nm'], context['source_locs'][['x', 'y']].to_numpy() * context['pixelsize'])
    np.testing.assert_array_equal(actual['counts'], [24, 24])
    assert actual['params']['_checkpoint_preview'] == {'completed': 2, 'planned': 2}
    assert before == {path.name: path.read_bytes() for path in tmp_path.glob('*.paintanalysis')}


@pytest.mark.parametrize('missing', ['absent', 'corrupt'])
def test_incomplete_preview_still_locates_only_loaded_source_rows(tmp_path, monkeypatch, missing):
    from tiled_aggregation import StreamingTileResults
    live, run, payload = run_fixture()
    store = TileCheckpoint(tmp_path, run['run_id'], live._analysis_record_types())
    store.save(0, run['context']['tile_lattice'][0], 'multi', deepcopy(payload))
    if missing == 'corrupt':
        store.path(1).write_bytes(b'interrupted archive')
    original = StreamingTileResults.tile_index
    indexed = []
    def track(writer, *args, **kwargs):
        indexed.append(kwargs['included_tiles'])
        return original(writer, *args, **kwargs)
    monkeypatch.setattr(StreamingTileResults, 'tile_index', track)
    _, actual = live._checkpointed_tiled_worker(tmp_path, run, completed_only=True)
    assert indexed == [[0]]
    assert actual['points_nm'][:, 0].max() < 1800.
    assert actual['params']['_checkpoint_preview'] == {'completed': 1, 'planned': 2}
