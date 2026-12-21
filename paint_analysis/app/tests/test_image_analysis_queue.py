from copy import deepcopy
from pathlib import Path
import threading
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from analysis_session import load_analysis_session
from image_analysis_queue import ImageAnalysisQueue, read_queue_pairs, validate_pairs
import paint_analysis_gui as gui
from test_analysis_view_restore import app, populate, restore_tk_default_root
from test_tile_checkpoint import run_fixture


def image_files(tmp_path, count=2):
    rng = np.random.default_rng(22)
    points = np.vstack([rng.normal([center + x, 50 + y], .4, (20, 2))
                       for center in (50, 250) for x in (-5, 5) for y in (-5, 5)])
    frames = np.arange(len(points)) % 2
    pairs = []
    for index in range(count):
        image = tmp_path / f"image{index}.csv"
        drift = tmp_path / f"drift{index}.csv"
        offset = (index + 1) * 7
        pd.DataFrame(dict(frame=frames, x=points[:, 0] + frames * offset,
                          y=points[:, 1] - frames * offset)).to_csv(image, index=False)
        image.with_suffix('.yaml').write_text('Pixelsize: 1\nFrames: 2\nWidth: 400\nHeight: 100\n')
        drift.write_text(f'Frame,x-drift (nm),y-drift (nm)\n0,0,0\n1,{offset},{-offset}\n')
        pairs.append((str(image), str(drift)))
    return pairs, points


def configuration():
    live = populate(app())
    params = dict(pick_bin_size_nm=3., connect_distance_nm=15., density_threshold=.1,
                  min_candidate_points=20, max_candidate_points=500, rows=2, columns=2,
                  spacing_x_nm=10., spacing_y_nm=10., rectangle_margin_nm=10.,
                  min_rectangle_confidence=0., use_correlation_gate=False,
                  site_mask_radius_nm=4., min_supported_sites=0, min_site_localizations=1,
                  min_site_evidence=0., min_supported_rows=0, min_supported_columns=0,
                  alignment_pixel_nm=1., alignment_iterations=1)
    source = dict(source='Corrected localizations', active_filters=[], source_path=Path('validation.csv'),
                  exposure_ms=100., link_radius_nm=5., max_gap_frames=1)
    live.origami_loaded_roi_nm = (0., 200., 0., 100.)
    live._validated_origami_tile_context = lambda **kwargs: (None, 1., [], params, source)
    return live, live._image_queue_configuration((.4, .1))


def test_queue_two_images_apply_their_own_drift_and_reuse_frozen_settings(tmp_path):
    pairs, expected = image_files(tmp_path)
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    # Changes to the live settings or original configuration cannot affect the queue.
    config['identification_params']['density_threshold'] = .99
    live.origami_min_density_contrast.set(.99)
    seen = []
    def process(directory, run, stop, report):
        seen.append(run['context']['identification_params']['density_threshold'])
        np.testing.assert_allclose(run['context']['source_locs'][['x', 'y']], expected, atol=2e-5)
        assert len(run['analysis']['state']['origami_pick_result'].regions) == 0
        assert run['analysis']['state']['origami_staged_candidates'] is None
        gui.PaintAnalysisApp._validate_origami_analysis(None, run['analysis'])
        return gui.PaintAnalysisApp._process_queued_image(directory, run, stop, report)
    outcome = batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                        process, threading.Event())
    assert outcome == 'completed'
    assert seen == [.1, .1]
    assert [j['status'] for j in batch.manifest['jobs']] == ['completed', 'completed']
    assert [j['summary']['counts']['Accepted'] for j in batch.manifest['jobs']] == [2, 2]
    assert len(pd.read_csv(batch.directory / 'summary.csv')) == 4
    totals = pd.read_csv(batch.directory / 'total_counts.csv').set_index('class')
    assert totals.loc['Accepted', 'count'] == 4
    assert totals.loc['Accepted', 'completed_images'] == 2
    for job in batch.manifest['jobs']:
        directory = batch.directory / job['output']
        assert len(list(directory.glob('tile-*.paintanalysis'))) == 2
        saved = load_analysis_session(directory / 'run.paintanalysis', live._analysis_record_types())
        assert saved['drift_file'] == job['drift']
        assert saved['analysis']['state']['loaded'].path == Path(job['image'])
    # Completed images do not load or run again, even after reopening the queue.
    reopened = ImageAnalysisQueue.open(batch.directory)
    unexpected = Mock(side_effect=AssertionError('Reprocessed completed image'))
    assert reopened.run(live._analysis_record_types(), unexpected, unexpected, threading.Event()) == 'completed'


def test_failed_image_stops_queue_and_resume_uses_embedded_corrected_source(tmp_path):
    pairs, _ = image_files(tmp_path, 3)
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    prepare = Mock(wraps=gui.PaintAnalysisApp._prepare_queued_image)
    process = Mock(side_effect=[dict(counts={'Accepted': 2}, tiles=2, paused=False), RuntimeError('disk full')])
    assert batch.run(live._analysis_record_types(), prepare, process, threading.Event()) == 'failed'
    assert [j['status'] for j in batch.manifest['jobs']] == ['completed', 'failed', 'pending']
    assert prepare.call_count == 2
    # Image 2 has an embedded recovery snapshot; its source and drift are no longer needed.
    Path(pairs[1][0]).unlink()
    Path(pairs[1][1]).unlink()
    resumed = ImageAnalysisQueue.open(batch.directory)
    process = Mock(return_value=dict(counts={'Accepted': 2}, tiles=2, paused=False))
    assert resumed.run(live._analysis_record_types(), prepare, process, threading.Event()) == 'completed'
    assert prepare.call_count == 3  # Only image 3 was loaded on resume.
    assert process.call_count == 2


def test_pause_keeps_tile_checkpoint_and_next_image_waits(tmp_path, monkeypatch):
    pairs, _ = image_files(tmp_path)
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    stop = threading.Event()
    identify = gui.identify_origami_regions
    calls = []
    def pause_after_tile(*args, **kwargs):
        result = identify(*args, **kwargs)
        calls.append(1)
        stop.set()
        return result
    monkeypatch.setattr(gui, 'identify_origami_regions', pause_after_tile)
    assert batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                     gui.PaintAnalysisApp._process_queued_image, stop) == 'paused'
    first = batch.directory / batch.manifest['jobs'][0]['output']
    checkpoint = first / 'tile-00000000.paintanalysis'
    assert checkpoint.exists()
    original = checkpoint.read_bytes()
    assert batch.manifest['jobs'][1]['status'] == 'pending'
    monkeypatch.setattr(gui, 'identify_origami_regions', identify)
    stop.clear()
    assert batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                     gui.PaintAnalysisApp._process_queued_image, stop) == 'completed'
    assert checkpoint.read_bytes() == original


def test_multi_template_queue_uses_existing_engine_and_summary(tmp_path, monkeypatch):
    live, run, payload = run_fixture()
    run['context']['identification_params']['_include_partial_edge_tiles'] = True
    classify = Mock(return_value=('origami_multi_picks', deepcopy(payload)))
    monkeypatch.setattr(gui.PaintAnalysisApp, '_identify_origami_worker', classify)
    result = gui.PaintAnalysisApp._process_queued_image(tmp_path, run, threading.Event(), lambda _: None)
    assert classify.call_count == 2
    assert result['counts'] == {'A': 24, 'Full': 24, 'Unclassified': 24}
    assert result['tiles'] == 2


def test_missing_drift_frames_fail_before_tiles_and_later_images(tmp_path):
    pairs, _ = image_files(tmp_path)
    Path(pairs[0][1]).write_text('Frame,x,y\n0,0,0\n')
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    process = Mock()
    assert batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                     process, threading.Event()) == 'failed'
    assert 'missing' in batch.manifest['jobs'][0]['message'].lower()
    assert batch.manifest['jobs'][1]['status'] == 'pending'
    process.assert_not_called()
    Path(pairs[0][1]).write_text('Frame,x,y\n0,0,0\n1,7,-7\n')
    batch.replace_unstarted_pair(0, *pairs[0])
    assert batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                     gui.PaintAnalysisApp._process_queued_image, threading.Event()) == 'completed'
    with pytest.raises(ValueError, match='recovery snapshot'):
        batch.replace_unstarted_pair(0, *pairs[0])


def test_csv_pairs_validation_and_changed_inputs(tmp_path):
    pairs, _ = image_files(tmp_path)
    csv = tmp_path / 'queue.csv'
    csv.write_text('image,drift\nimage0.csv,drift0.csv\nimage1.csv,drift1.csv\n')
    assert read_queue_pairs(csv) == pairs
    with pytest.raises(ValueError, match='twice'):
        validate_pairs([pairs[0], pairs[0]])
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    Path(pairs[0][1]).write_text('changed')
    prepare = Mock()
    assert batch.run(live._analysis_record_types(), prepare, Mock(), threading.Event()) == 'failed'
    assert 'changed since queue creation' in batch.manifest['jobs'][0]['message']
    prepare.assert_not_called()


def test_linked_sources_are_rebuilt_after_each_drift_and_filters_are_preserved(tmp_path, monkeypatch):
    pairs, expected = image_files(tmp_path)
    live, config = configuration()
    config['source_params'].update(source='Filtered linked events', active_filters=[('photons', (1, 20))])
    linked = pd.DataFrame(dict(frame=[0], x=[50.], y=[50.], photons=[10.]))
    link = Mock(return_value=linked)
    monkeypatch.setattr(gui, 'linked_events_dataframe', link)
    job = dict(image=pairs[1][0], drift=pairs[1][1])
    run = gui.PaintAnalysisApp._prepare_queued_image(job, config, lambda _: None)
    np.testing.assert_allclose(link.call_args.args[0][['x', 'y']], expected, atol=2e-5)
    assert run['context']['source_locs'] is linked
    assert run['context']['source_params']['active_filters'] == [('photons', (1, 20))]
    assert run['context']['identification_params']['density_threshold'] == .1


def test_queue_stops_for_low_disk_without_loading_an_image(tmp_path, monkeypatch):
    import image_analysis_queue as module
    pairs, _ = image_files(tmp_path)
    live, config = configuration()
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    prepare = Mock()
    monkeypatch.setattr(module, 'check_system_disk_headroom', Mock(side_effect=RuntimeError('startup disk low')))
    assert batch.run(live._analysis_record_types(), prepare, Mock(), threading.Event()) == 'failed'
    prepare.assert_not_called()
    assert batch.manifest['jobs'][1]['status'] == 'pending'


def test_queue_with_zero_accepted_candidates_completes(tmp_path):
    pairs, _ = image_files(tmp_path)
    live, config = configuration()
    config['identification_params']['min_candidate_points'] = 500
    batch = ImageAnalysisQueue.create(tmp_path, pairs, config)
    assert batch.run(live._analysis_record_types(), gui.PaintAnalysisApp._prepare_queued_image,
                     gui.PaintAnalysisApp._process_queued_image, threading.Event()) == 'completed'
    assert all(j['summary']['counts']['Accepted'] == 0 for j in batch.manifest['jobs'])


def test_queue_window_controls_and_progress(tmp_path):
    import tkinter as tk
    from image_queue_ui import ImageQueueWindow
    root = tk.Tk()
    root.withdraw()
    window = None
    try:
        window = ImageQueueWindow(root)
        window.withdraw()
        pairs, _ = image_files(tmp_path)
        window.add_pairs(pairs)
        window.table.selection_set('1')
        window.move(-1)
        assert window.pairs[0] == pairs[1]
        window.running = True
        window.controls()
        assert window.start_button.instate(['disabled'])
        assert window.pause_button.instate(['!disabled'])
        window.pause()
        assert window.stop.is_set()
        assert window.pause_button.instate(['disabled'])
        window.running = False
        window.close()
        window = None
    finally:
        if window is not None:
            window.running = False
            window.close()
        root.destroy()


def test_queue_snapshot_restores_new_source_without_validation_image_detections(tmp_path):
    pairs, _ = image_files(tmp_path)
    live, config = configuration()
    run = gui.PaintAnalysisApp._prepare_queued_image(dict(image=pairs[1][0], drift=pairs[1][1]), config, lambda _: None)
    restored = populate(app())
    restored.render_origami_plot = Mock()
    restored._install_origami_analysis(run['analysis'], render=False)
    assert restored.loaded.path == Path(pairs[1][0])
    assert len(restored.origami_pick_result.regions) == 0
    assert restored.origami_multi_template_results == {}
    assert restored.origami_staged_candidates is None
    restored.render_origami_plot.assert_not_called()


def test_csv_nm_coordinates_without_sidecar_use_shared_pixel_calibration(tmp_path):
    pairs, expected = image_files(tmp_path, 1)
    image, drift = map(Path, pairs[0])
    data = pd.read_csv(image).rename(columns={'x': 'x (nm)', 'y': 'y (nm)'})
    data.to_csv(image, index=False)
    image.with_suffix('.yaml').unlink()
    live, config = configuration()
    config['pixel_size_nm'] = 2.
    run = gui.PaintAnalysisApp._prepare_queued_image(dict(image=str(image), drift=str(drift)), config, lambda _: None)
    assert run['context']['pixelsize'] == 2.
    np.testing.assert_allclose(run['context']['source_locs'][['x', 'y']], expected / 2, atol=2e-5)
