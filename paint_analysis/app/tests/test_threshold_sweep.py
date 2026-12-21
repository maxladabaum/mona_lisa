from copy import deepcopy
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
import csv
import json

import numpy as np
import pytest

from threshold_sweep import sweep_thresholds, SweepCancelled
from threshold_sweep import original_on_thresholds, original_threshold_label
from origami_analysis import digital_group_template_evidence
from paint_analysis_gui import exact_digital_template_matches
from test_origami_composite import footprint, payload, settings, mapping


def fixture_results():
    evidence = np.array([[7., 12.], [1., 11.], [9., 9.], [2., 14.], [30., 30.], [7., 12.], [7., 12.]])
    groups = ((0,), (1,))
    raw = digital_group_template_evidence(evidence, [False, False], groups)[2]
    model = dict(bit_ids=('a', 'b'), bit_physical_cells=groups, bit_cells=groups,
                 active_bits=(True, True), physical_shape=(1, 2))
    base = payload([footprint((index*20, 0)) for index in range(len(evidence))])['picks']
    params = dict(digital_pixel_ids=('a', 'b'), digital_pixel_model=model,
                  digital_group_localization_evidence=evidence, digital_group_prominences=np.maximum(0, 2*raw-1),
                  min_site_evidence=0., min_site_localizations=15,
                  classification_lookup_eligible=[True, True, True, True, False, True, True],
                  classification_qc_eligible=[True, True, True, False, True, True, True],
                  classification_dispositions=['unclassified']*5+['suppressed duplicate of a stronger nearby fit', 'tile halo only'])
    results = {}
    for name, bits in [('both', (True, True)), ('b', (False, True)), ('off', (False, False))]:
        results[name] = dict(picks=SimpleNamespace(rectangle_corners_nm=base.rectangle_corners_nm, accepted_mask=np.zeros(len(evidence), bool)),
                             params=dict(params, logical_model=dict(model, active_bits=bits)))
    return results


def test_every_integer_and_candidate_recomputed_including_previously_unclassified():
    results = fixture_results()
    sweep = sweep_thresholds(results, 5, 15)
    assert sweep.thresholds.tolist() == list(range(5, 16))
    assert sweep.code(0, 0) == '11'
    assert sweep.code(3, 0) == '01'
    assert sweep.code(10, 0) == '00'
    assert sweep.assignments[:, 0].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
    assert np.all(sweep.statuses[:, 3] == 3)  # QC rejected stays excluded.
    assert np.all(sweep.statuses[:, 4] == 4)  # Alignment rejected stays excluded.
    assert np.all(sweep.statuses[:, 5] == 5)
    assert np.all(sweep.statuses[:, 6] == 6)
    assert np.all(sweep.counts.sum(axis=1) == 3)
    # Classification snapshots do not alter or copy source geometry.
    changed = sweep.result_at(0)
    assert changed['both']['picks'].accepted_mask[0]
    assert not results['both']['picks'].accepted_mask.any()
    assert changed['both']['picks'].rectangle_corners_nm is results['both']['picks'].rectangle_corners_nm
    assert changed['both']['params']['min_site_localizations'] == 5
    assert results['both']['params']['min_site_localizations'] == 15


@pytest.mark.parametrize('prominence', [0, .2, .8])
def test_sweep_matches_fresh_step3_probabilities_and_step4_exact_lookup(prominence):
    results = fixture_results()
    for entry in results.values():
        entry['params']['min_site_evidence'] = prominence
    sweep = sweep_thresholds(results, 5, 15)
    for row, threshold in enumerate(sweep.thresholds):
        expected = np.full(7, -1)
        for index, entry in enumerate(results.values()):
            params = dict(entry['params'], min_site_localizations=int(threshold))
            params['digital_pixel_probabilities'] = digital_group_template_evidence(
                params['digital_group_localization_evidence'], [False, False], ((0,), (1,)),
                minimum_support_per_position=threshold, minimum_group_prominence=prominence)[2]
            matches = exact_digital_template_matches(params, 7)
            matches &= params['classification_qc_eligible']
            matches[5:] = False
            expected[matches] = index
        np.testing.assert_array_equal(sweep.assignments[row], expected)


def test_unknown_and_ambiguous_codes_are_not_forced_to_nearest_template():
    results = fixture_results()
    results.pop('off')
    results['both_duplicate'] = deepcopy(results['both'])
    sweep = sweep_thresholds(results, 5, 15)
    assert sweep.statuses[0, 0] == 2
    assert sweep.assignments[0, 0] == -1
    assert sweep.statuses[-1, 0] == 1
    assert sweep.assignments[-1, 0] == -1


def test_export_records_all_codes_and_rejection_reasons(tmp_path):
    sweep = sweep_thresholds(fixture_results(), 5, 15)
    sweep.export(tmp_path)
    with (tmp_path/'candidate_codes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7*11
    assert rows[0]['digital_code'] == '11'
    assert rows[-1]['status'] == 'Tile halo'
    assert json.loads((tmp_path/'sweep.json').read_text())['bit_ids'] == ['a', 'b']
    assert json.loads((tmp_path/'sweep.json').read_text())['original_on_thresholds'] == dict(both=15, b=15, off=15)
    with (tmp_path/'type_counts.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 11


def test_original_threshold_reports_saved_mixed_and_missing_values():
    results = fixture_results()
    assert original_threshold_label(results) == 'Original saved ON threshold: 15 locs / group position'
    results['b']['params']['min_site_localizations'] = 8
    results['off']['params'].pop('min_site_localizations')
    assert original_on_thresholds(results) == dict(both=15, b=8, off=None)
    label = original_threshold_label(results)
    assert '8, 15' in label and 'varies by template' in label and 'unavailable for 1' in label
    assert 'unavailable' in original_threshold_label({})
    for entry in results.values():
        entry['params']['min_site_localizations'] = float('nan')
    assert 'unavailable (not recorded' in original_threshold_label(results)


def test_invalid_inputs_and_cancellation():
    for start, stop in [(0, 5), (15, 5), (float('nan'), 2), (1, float('inf')), (None, 2)]:
        with pytest.raises(ValueError): sweep_thresholds(fixture_results(), start, stop)
    results = fixture_results()
    results['b']['params']['digital_group_localization_evidence'] = np.ones((7, 2))
    with pytest.raises(ValueError, match='different saved'): sweep_thresholds(results, 5, 15)
    with pytest.raises(SweepCancelled): sweep_thresholds(fixture_results(), 5, 15, cancelled=lambda: True)
    with pytest.raises(ValueError, match='256 MiB'): sweep_thresholds(fixture_results(), 1, 100_000_000)


@pytest.mark.parametrize('start,stop,step', [(5, 30, 3), (5, 14, 3), (5, 5, 3), (5, 8, 10)])
def test_spaced_sweep_matches_full_sweep_and_exports_actual_thresholds(tmp_path, start, stop, step):
    full = sweep_thresholds(fixture_results(), start, stop)
    spaced = sweep_thresholds(fixture_results(), start, stop, step=step)
    assert spaced.thresholds.tolist() == list(range(start, stop+1, step))
    for field in ('codes', 'assignments', 'statuses', 'counts'):
        np.testing.assert_array_equal(getattr(spaced, field), getattr(full, field)[::step])
    spaced.export(tmp_path)
    assert json.loads((tmp_path/'sweep.json').read_text())['thresholds'] == spaced.thresholds.tolist()
    with (tmp_path/'type_counts.csv').open() as stream:
        assert [int(row['on_threshold']) for row in csv.DictReader(stream)] == spaced.thresholds.tolist()


@pytest.mark.parametrize('step', [0, -1, float('nan'), float('inf'), 'bad'])
def test_invalid_step_rejected(step):
    with pytest.raises(ValueError, match='positive step'):
        sweep_thresholds(fixture_results(), 5, 30, step=step)


@pytest.mark.parametrize('start,stop,step,expected', [
    (.1, .3, .1, [.1, .2, .3]), (5, 5.9, .3, [5, 5.3, 5.6, 5.9]),
    (.25, 1, .5, [.25, .75]), ('5.25', '6.25', '0.5', [5.25, 5.75, 6.25])])
def test_fractional_ranges_preserve_decimal_endpoints(start, stop, step, expected):
    sweep = sweep_thresholds(fixture_results(), start, stop, step=step)
    assert sweep.thresholds.tolist() == expected


def test_fractional_thresholds_change_codes_and_remain_distinct_in_exports(tmp_path):
    results = fixture_results()
    for entry in results.values():
        entry['params']['digital_group_localization_evidence'][0, 0] = 7.25
    sweep = sweep_thresholds(results, 7, 8, step=.25)
    assert [sweep.code(row, 0) for row in range(5)] == ['11', '11', '01', '01', '01']
    assert sweep.result_at(2)['both']['params']['min_site_localizations'] == 7.5
    sweep.export(tmp_path)
    with (tmp_path/'type_counts.csv').open() as stream:
        assert [row['on_threshold'] for row in csv.DictReader(stream)] == ['7', '7.25', '7.5', '7.75', '8']
    with (tmp_path/'candidate_codes.csv').open() as stream:
        assert {float(row['on_threshold']) for row in csv.DictReader(stream)} == {7, 7.25, 7.5, 7.75, 8}
    assert json.loads((tmp_path/'sweep.json').read_text())['thresholds'] == [7, 7.25, 7.5, 7.75, 8]
    with pytest.raises(ValueError, match='too small to distinguish'):
        sweep_thresholds(results, '10000000000000000', '10000000000000002', step='.1')


@pytest.mark.parametrize('field', ['Design', 'Code', 'Accepted', 'Digital pixels ON', 'Color', 'X shift', 'Y shift'])
@pytest.mark.parametrize('descending', [False, True])
def test_histogram_sort_matches_shared_metrics_without_mutating_sweep(field, descending):
    from threshold_sweep_ui import histogram_order
    from template_sort import order_template_mappings
    sweep = sweep_thresholds(fixture_results(), 5, 15)
    mappings = dict(both=dict(code='11', color='Red', x_shift_nm=10, y_shift_nm=-3),
                    b=dict(code='01', color='Blue', x_shift_nm=-2, y_shift_nm=7),
                    off=dict(code='00', color='', x_shift_nm='', y_shift_nm='nan'))
    counts_before = sweep.counts.copy()
    assignments_before = sweep.assignments.copy()
    for row in (0, 3, 10):
        order = histogram_order(sweep, row, mappings, field, descending)
        expected = order_template_mappings(mappings, dict(zip(sweep.names, sweep.counts[row])),
            field, descending, {name: entry['params'] for name, entry in sweep.results.items()})
        assert [sweep.names[i] for i in order] == expected
    np.testing.assert_array_equal(sweep.counts, counts_before)
    np.testing.assert_array_equal(sweep.assignments, assignments_before)
    assert [sweep.names[i] for i in histogram_order(sweep, 0, {}, 'Code')] == ['off', 'b', 'both']


def test_reconstruction_reuses_source_and_matches_ordinary_rebuild(tmp_path, monkeypatch):
    from origami_composite import reconstruct_composite
    from threshold_reconstruction import SweepReconstruction
    import threshold_reconstruction as module
    results = fixture_results()
    sweep = sweep_thresholds(results, 5, 15)
    source = np.array([[4.5+20*i, 3.5] for i in range(7)])
    mappings = {name: mapping(color, i*4, 0) for i, (name, color) in enumerate(zip(sweep.names, ('Red', 'Green', 'Blue')))}
    cfg = settings()
    screen = module._reconstruction_source
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return screen(*args, **kwargs)
    monkeypatch.setattr(module, '_reconstruction_source', counted)
    cache = SweepReconstruction(sweep, source, cfg, mappings, None, {}, {})
    try:
        for row in (0, 3, 10):
            actual = np.load(cache.build(row))
            expected = reconstruct_composite(source, sweep.result_at(row), mappings, cfg)['rgb']
            np.testing.assert_array_equal(actual, expected)
        assert len(calls) == 1
        cache.export(tmp_path)
        assert len(list(tmp_path.glob('*.png'))) == 3
        assert len(list(tmp_path.glob('*.npy'))) == 6
        assert len(list(tmp_path.glob('*-display-density.npy'))) == 3
    finally:
        cache.close()


@dataclass
class SavedSweepPicks:
    accepted_mask: np.ndarray
    rectangle_corners_nm: np.ndarray
    regions: np.ndarray


def test_selective_load_keeps_rejected_candidates_and_skips_source_crops(tmp_path):
    from zipfile import ZipFile
    from analysis_session import save_analysis_session
    from reconstruction_analysis import ReconstructionArchive
    from threshold_sweep import load_sweep_measurements
    results = fixture_results()
    for entry in results.values():
        picks = entry['picks']
        entry['picks'] = SavedSweepPicks(picks.accepted_mask, picks.rectangle_corners_nm, np.ones((300, 300)))
    path = tmp_path/'full.paintanalysis'
    save_analysis_session(path, dict(state=dict(origami_multi_template_results=results,
                                                origami_source_points_nm=np.ones((300, 2)))))
    # Remove the crop and source arrays: opening either would now fail.
    with ReconstructionArchive(path) as reader:
        state = reader.fields(reader.fields(reader.root)['state'])
        refs = reader.fields(state['origami_multi_template_results'])
        unused = {reader.node(state['origami_source_points_nm'])['file']}
        for ref in refs.values():
            picks = reader.fields(reader.fields(ref)['picks'])
            unused.add(reader.node(picks['regions'])['file'])
    target = path.with_suffix('.new')
    with ZipFile(path) as original, ZipFile(target, 'w') as output:
        for info in original.infolist():
            if info.filename not in unused:
                output.writestr(info, original.read(info.filename))
    target.replace(path)
    loaded = load_sweep_measurements(path)
    actual = sweep_thresholds(loaded, 5, 15)
    expected = sweep_thresholds(results, 5, 15)
    np.testing.assert_array_equal(actual.assignments, expected.assignments)
    assert len(actual.candidate_ids) == 7


def test_sweep_ui_can_run_browse_build_and_close_in_tabs():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-c',
        "import runpy,sys,pathlib; sys.path.insert(0,str(pathlib.Path(sys.argv[1]).parent)); runpy.run_path(sys.argv[1])['_exercise_sweep_ui']()", __file__],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_sweep_ui():
    import tkinter as tk
    import time
    from workspace_tab import WorkspaceTab
    from threshold_sweep_ui import ThresholdSweepTab
    root = tk.Tk()
    root.withdraw()
    parent = WorkspaceTab(root)
    results = fixture_results()
    source = np.array([[4.5+20*i, 3.5] for i in range(7)])
    parent.busy = False
    parent.data_owner = SimpleNamespace(origami_identification_running=False,
        origami_multi_template_results=results, origami_source_points_nm=source)
    parent.settings = settings
    parent.mapping_values = lambda: {name: mapping(color, i*4, 0) for i, (name, color) in
                                     enumerate(zip(results, ('Red', 'Green', 'Blue')))}
    parent.batch_manifest = None
    parent.full_grid = lambda params: np.zeros((2, 2))
    parent.exclusions = lambda results: {}
    failures = []
    root.report_callback_exception = lambda _type, value, _trace: failures.append(str(value))
    panel = ThresholdSweepTab(parent)
    assert panel.all_designs.get()
    assert panel.image_settings() == parent.settings()
    assert panel.original_threshold.get() == 'Original saved ON threshold: 15 locs / group position'
    def wait():
        deadline = time.monotonic()+10
        while panel.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not panel.busy, panel.status.get()
        assert not failures, failures
    try:
        # Controls and plots must scroll as a page instead of compressing the
        # plot into the space left at the bottom of a normal-sized window.
        root.geometry('1200x850')
        root.deiconify()
        root.update()
        assert panel.plot_area.winfo_height() == 700
        assert panel.canvas.get_tk_widget().winfo_height() > 550
        assert panel.page.winfo_height() > panel.page_scroll.viewport.winfo_height()
        panel.plot_height.set('900')
        panel.apply_plot_height()
        root.update()
        assert panel.plot_area.winfo_height() == 900
        assert panel.page_scroll.viewport.yview()[0] > 0
        for page, canvas in ((panel.reconstruction_page, panel.canvas.get_tk_widget()),
                             (panel.rmse_page, panel.rmse_canvas.get_tk_widget()),
                             (panel.gallery, panel.gallery.canvas)):
            panel.views.select(page)
            root.update()
            assert canvas.winfo_height() > 700
        from unittest.mock import patch
        with patch('threshold_sweep_ui.messagebox.showerror') as error:
            panel.plot_height.set('0')
            panel.apply_plot_height()
            error.assert_called_once()
            assert panel.plot_area.winfo_height() == 900
        panel.plot_height.set('auto')
        panel.apply_plot_height()
        root.update()
        assert panel.plot_area.winfo_height() == 700
        panel.views.select(panel.reconstruction_page)
        panel.build_selected()
        assert 'Run sweep first' in panel.status.get()
        panel.run()
        wait()
        assert panel.sweep is not None, panel.status.get()
        assert len(panel.codes.get_children()) == 11
        assert panel.workspace_notebook is parent.workspace_notebook
        panel.selected.set('8')
        panel.views.select(panel.rmse_page)
        panel.build_selected()
        assert panel.views.select() == str(panel.reconstruction_page)
        wait()
        assert len(panel.images.images) == 1
        assert panel.figure.axes[0].images
        assert 'ON ≥ 8' in panel.figure.axes[0].get_title()
        # A reconstruction remains visible even without a simulated reference.
        assert panel.rmse_figure.axes[0].images
        assert panel.images.score_errors
        panel.busy = True
        panel.build_selected()
        assert 'already running' in panel.status.get()
        panel.busy = False
        panel.build_all()
        assert '0/11 thresholds processed' in panel.build_summary.get()
        wait()
        assert len(panel.images.images) == 11, panel.status.get()
        assert float(panel.build_progress['value']) == 11
        assert '11/11 thresholds processed' in panel.build_summary.get()
        assert '11 images ready' in panel.build_summary.get()
        assert 'Elapsed ' in panel.build_summary.get()
        assert panel.build_started is None
        panel.selected.set('8')
        panel.refresh()
        assert panel.original_threshold.get() == 'Original saved ON threshold: 15 locs / group position'
        assert 'Threshold 8' in panel.summary.get()
        assert panel.figure.axes[0].images
        assert panel.figure.axes[1].patches[1].get_height() == 2
        panel.show_candidate()
        assert panel.codes.set(panel.codes.get_children()[3], 'code') == '01'
        # More designs than fit on one page remain accessible, including zeros.
        original_names, original_counts = panel.sweep.names, panel.sweep.counts
        panel.sweep.names = tuple(f'design_{i:03d}' for i in range(25))
        panel.sweep.counts = np.tile(np.arange(25), (11, 1))
        panel.refresh()
        assert len(panel.figure.axes[1].patches) == 25
        assert panel.histogram_page_label.get() == 'All 25 designs'
        panel.all_designs.set(False)
        panel.refresh()
        assert len(panel.figure.axes[1].patches) == 12
        assert 'designs 1–12 of 25' in panel.histogram_page_label.get()
        assert panel.previous_page.instate(['disabled'])
        panel.change_histogram_page(1)
        assert panel.figure.axes[1].patches[0].get_height() == 12
        assert 'designs 13–24 of 25' in panel.histogram_page_label.get()
        panel.change_histogram_page(1)
        assert len(panel.figure.axes[1].patches) == 1
        assert panel.figure.axes[1].patches[0].get_height() == 24
        assert panel.next_page.instate(['disabled'])
        panel.all_designs.set(True)
        panel.refresh()
        assert len(panel.figure.axes[1].patches) == 25
        assert panel.histogram_page_label.get() == 'All 25 designs'
        assert panel.count_figure.axes[0].images[0].get_array().shape == (25, 11)
        assert panel.page_box.instate(['disabled'])
        assert panel.figure.axes[1].format_coord(24, 0) == 'design_024: 24 assigned origami'
        panel.histogram_sort.set('Accepted')
        panel.change_histogram_sort(SimpleNamespace())
        assert panel.histogram_descending.get()
        assert panel.figure.axes[1].patches[0].get_height() == 24
        assert panel.figure.axes[1].format_coord(0, 0) == 'design_024: 24 assigned origami'
        np.testing.assert_array_equal(panel.count_figure.axes[0].images[0].get_array()[:, 0], np.arange(24, -1, -1))
        panel.histogram_descending.set(False)
        panel.change_histogram_sort()
        assert panel.figure.axes[1].patches[0].get_height() == 0
        panel.all_designs.set(False)
        panel.page_number.set(3)
        panel.refresh()
        assert 'Page 3/3' in panel.histogram_page_label.get()
        panel.histogram_sort.set('Original order')
        panel.change_histogram_sort()
        panel.sweep.names, panel.sweep.counts = original_names, original_counts
        panel.page_number.set(1)
        panel.refresh()
        # Load a different completed analysis directly in the sweep tab, then
        # build/scored images and navigate to the lowest-RMSE threshold.
        from analysis_session import save_analysis_session
        from dataclasses import asdict, replace
        import tempfile
        sweep, source, cfg, mappings, manifest, grids = fiducial_sweep_fixture()
        cfg = replace(cfg, average_species=False, bootstrap_seed=0)
        saved_results = {}
        for name, entry in sweep.results.items():
            picks = entry['picks']
            saved_results[name] = dict(params=entry['params'], picks=SavedSweepPicks(
                picks.accepted_mask, picks.rectangle_corners_nm, np.empty((0, 2))))
        configuration = dict(format='paint-composite-mappings-v1', settings=asdict(cfg), mappings=mappings,
                             codebook={}, geometry=manifest['geometry'], rgb_batch_manifest=manifest)
        def install(owner):
            parent.data_owner = owner
            parent.batch_manifest = owner.origami_composite_configuration['rgb_batch_manifest']
            parent.mapping_values = lambda: owner.origami_composite_configuration['mappings']
            parent.settings = lambda: cfg
            parent.full_grid = lambda params: grids['Red']
        parent.install_analysis_reconstruction = install
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'completed.paintanalysis'
            save_analysis_session(path, dict(state=dict(origami_multi_template_results=saved_results,
                origami_source_points_nm=source, origami_composite_configuration=configuration)))
            panel.open_analysis(str(path))
            wait()
            assert panel.sweep is None
            assert panel.normalization.get() == 'fiducial'
            assert panel.image_settings() == cfg
            assert panel.build_summary.get() == ''
            assert not parent.busy
            assert Path(panel.source_label.get()) == path.resolve()
            assert panel.original_threshold.get() == original_threshold_label(saved_results)
            panel.stop_value.set('30')
            panel.step_value.set('3')
            panel.run()
            wait()
            assert panel.sweep.thresholds.tolist() == [5, 8, 11, 14, 17, 20, 23, 26, 29]
            panel.build_all()
            wait()
            assert len(panel.images.metrics) == 9, panel.images.score_errors
            assert float(panel.build_progress['value']) == 9
            assert '9/9 thresholds processed' in panel.build_summary.get()
            panel.select_best()
            assert int(panel.selected.get()) == int(panel.sweep.thresholds[panel.images.best_row()])
            assert 'Lowest among 9' in panel.rmse_status.get()
            assert panel.views.select() == str(panel.rmse_page)
            assert panel.rmse_figure.axes[0].images
            # Contact sheet includes the reference, labels and all thresholds;
            # only visible rows retain thumbnail images.
            panel.plot_height.set('300')
            panel.apply_plot_height()
            panel.views.select(panel.gallery)
            root.update()
            assert panel.plot_area.winfo_height() == 300
            panel.gallery.columns.set('3')
            panel.gallery.draw()
            assert '9/9 threshold images built' in panel.gallery.summary.get()
            assert 1 <= len(panel.gallery._photos) <= 6
            titles = [panel.gallery.canvas.itemcget(item, 'text') for item in panel.gallery.canvas.find_all()
                      if panel.gallery.canvas.type(item) == 'text']
            assert any('Simulated reference' in title for title in titles)
            assert any('ON threshold 5' in title and 'RGB NRMSE' in title for title in titles)
            panel.gallery.scroll('moveto', 1.)
            panel.gallery.draw()
            titles = [panel.gallery.canvas.itemcget(item, 'text') for item in panel.gallery.canvas.find_all()
                      if panel.gallery.canvas.type(item) == 'text']
            assert any('ON threshold 29' in title for title in titles)
            panel.gallery.scroll('moveto', 0.)
            panel.gallery.draw()
            panel.gallery.select(SimpleNamespace(x=panel.gallery._cell_width*1.5, y=150))
            assert panel.selected.get() == '5'
            assert panel.views.select() == str(panel.rmse_page)
            old_cache = panel.images
            old_storage = Path(old_cache.storage.name)
            reference_before = old_cache.reference.density.copy()
            live_mappings = parent.data_owner.origami_composite_configuration['mappings']
            live_mappings['Red'], live_mappings['Green'] = live_mappings['Green'], live_mappings['Red']
            panel.select_best()
            assert panel.busy
            assert 'changed' in panel.status.get()
            wait()
            assert panel.images is not old_cache
            assert not old_storage.exists()
            assert panel.images.mappings == live_mappings
            assert len(panel.images.metrics) == 9, panel.images.score_errors
            assert int(panel.selected.get()) == int(panel.sweep.thresholds[panel.images.best_row()])
            np.testing.assert_allclose(panel.images.reference.density, reference_before)
            # Changing FWHM updates every built comparison while keeping the
            # measured image and expensive source/neighborhood preparation.
            assert panel.fwhm_entry.instate(['!disabled'])
            index_before = panel.images.index
            neighborhoods_before = panel.images.neighborhoods
            measured_before = np.load(panel.images.images[0]).copy()
            reference_before = panel.images.reference.density.copy()
            panel.fwhm.set('12')
            panel.apply_fwhm()
            wait()
            assert panel.images.index is index_before
            assert panel.images.neighborhoods is neighborhoods_before
            assert panel.images.reference.fwhm == 12
            assert len(panel.images.metrics) == 9
            np.testing.assert_array_equal(np.load(panel.images.images[0]), measured_before)
            assert not np.allclose(panel.images.reference.density, reference_before)
            assert 'simulated FWHM 12 nm' in panel.rmse_status.get()
            from unittest.mock import patch
            with patch('threshold_sweep_ui.messagebox.showerror') as alert:
                panel.fwhm.set('-1')
                panel.apply_fwhm()
                assert alert.called
                assert not panel.busy and panel.images.reference.fwhm == 12
            panel.use_manifest_fwhm()
            wait()
            assert panel.fwhm.get() == 'manifest'
            assert panel.images.index is index_before
            np.testing.assert_allclose(panel.images.reference.density, reference_before)
            panel.images.export(directory)
            with (Path(directory)/'full_image_rmse.csv').open() as stream:
                assert [int(row['on_threshold']) for row in csv.DictReader(stream)] == panel.sweep.thresholds.tolist()
            panel.start_value.set('5')
            panel.stop_value.set('6')
            panel.step_value.set('0.5')
            panel.run()
            wait()
            assert panel.sweep.thresholds.tolist() == [5, 5.5, 6]
            assert panel.threshold_box['values'] == ('5', '5.5', '6')
            assert panel.codes.set(panel.codes.get_children()[1], 'threshold') == '5.5'
            panel.build_all()
            wait()
            assert len(panel.images.metrics) == 3, panel.images.score_errors
            assert {path.name for path in panel.images.images.values()} == {
                'threshold-5.npy', 'threshold-5.5.npy', 'threshold-6.npy'}
            panel.pick_metric_threshold(SimpleNamespace(button=1, inaxes=panel.metric_curve, xdata=5.5))
            assert panel.selected.get() == '5.5'
            assert 'ON ≥ 5.5' in panel.figure.axes[0].get_title()
            assert 'Threshold 5.5:' in panel.rmse_status.get()
            panel.gallery.draw()
            titles = [panel.gallery.canvas.itemcget(item, 'text') for item in panel.gallery.canvas.find_all()
                      if panel.gallery.canvas.type(item) == 'text']
            assert any('ON threshold 5.5' in title for title in titles)
            panel.select_best()
            assert float(panel.selected.get()) == panel.sweep.thresholds[panel.images.best_row()]
            panel.images.export(directory)
            with (Path(directory)/'full_image_rmse.csv').open() as stream:
                assert [float(row['on_threshold']) for row in csv.DictReader(stream)] == [5, 5.5, 6]
            assert json.loads((Path(directory)/'reconstruction_settings.json').read_text())['thresholds_built'] == [5, 5.5, 6]
            decoded = panel.sweep
            old_images = panel.images
            panel.normalization.set('sum')
            panel.bootstrap_enabled.set(True)
            panel.bootstrap_count.set('250')
            panel.bootstrap_seed.set('17')
            panel.fiducial_radius.set('4')
            panel.normalize_overlap.set(True)
            panel.apply_normalization()
            wait()
            assert panel.sweep is decoded
            assert panel.images is not old_images
            assert len(panel.images.metrics) == 3, panel.images.score_errors
            local = panel.images.settings
            assert not local.average_species and not local.fiducial_normalization
            assert local.bootstrap_count == 250 and local.bootstrap_seed == 17
            assert local.fiducial_radius_nm == 4 and local.normalize_overlap
            assert parent.settings() == cfg
            panel.images.export(directory)
            exported = json.loads((Path(directory)/'reconstruction_settings.json').read_text())['settings']
            assert exported == asdict(local)
            with patch('threshold_sweep_ui.messagebox.showerror') as alert:
                panel.bootstrap_count.set('0')
                panel.apply_normalization()
                assert alert.called
                assert not panel.busy and panel.images.settings == local
            panel.copy_normalization()
            assert panel.image_settings() == cfg
            panel.apply_normalization()
            wait()
            assert panel.images.settings == cfg
            assert len(panel.images.metrics) == 3, panel.images.score_errors
            panel.normalization.set('origami')
            assert panel.image_settings().average_species
            assert not panel.image_settings().fiducial_normalization
        storage = Path(panel.images.storage.name)
        panel.close()
        assert not storage.exists()
        assert not parent._workspace_children
    finally:
        root.destroy()


@pytest.mark.parametrize('bootstrap', [0, 250])
def test_cached_sweep_preserves_fiducial_normalization_after_reassignment(bootstrap):
    from dataclasses import replace
    from test_fiducial_normalization import experiment
    from threshold_reconstruction import SweepReconstruction
    from fiducial_normalization import prepare_fiducial_references
    from origami_composite import reconstruct_composite
    sweep, source, cfg, mappings, manifest, grids = fiducial_sweep_fixture(bootstrap)
    cache = SweepReconstruction(sweep, source, cfg, mappings, manifest, grids, {})
    try:
        for row in (0, 10):
            entries = sweep.result_at(row)
            refs = prepare_fiducial_references(source, entries, mappings, cfg, manifest, grids)
            expected = reconstruct_composite(source, entries, mappings, cfg, fiducial_references=refs)
            np.testing.assert_array_equal(np.load(cache.build(row)), expected['rgb'])
        assert cache.neighborhoods.hits > 0
    finally:
        cache.close()


@dataclass
class OlderSweepPicks:
    accepted_mask: np.ndarray
    rectangle_corners_nm: np.ndarray
    aligned_regions: list


def test_completed_analysis_loader_recovers_counts_once_and_includes_source(tmp_path):
    from analysis_session import save_analysis_session
    from threshold_sweep import load_sweep_measurements
    results = fixture_results()
    evidence = results['both']['params']['digital_group_localization_evidence'].copy()
    crops = [np.repeat([[0., 0.], [5., 0.]], counts.astype(int), axis=0) for counts in evidence]
    for entry in results.values():
        entry['params'].pop('digital_group_localization_evidence')
        entry['params'].pop('digital_group_prominences')
        entry['params'].pop('digital_pixel_ids')
        entry['params']['site_mask_radius_nm'] = 1.
        picks = entry['picks']
        entry['picks'] = OlderSweepPicks(picks.accepted_mask, picks.rectangle_corners_nm, crops)
    path = tmp_path/'older.paintanalysis'
    source = np.array([[0., 0.], [20., 0.]])
    save_analysis_session(path, dict(state=dict(origami_multi_template_results=results,
        origami_source_points_nm=source, origami_loaded_source_path='older.csv')))
    messages = []
    owner = load_sweep_measurements(path, messages.append, include_source=True,
                                   grid_builder=lambda params: np.array([[0., 0.], [5., 0.]]))
    np.testing.assert_array_equal(owner.origami_source_points_nm, source)
    for entry in owner.origami_multi_template_results.values():
        np.testing.assert_allclose(entry['params']['digital_group_localization_evidence'], evidence)
    assert len([message for message in messages if message.startswith('Recovering group counts')]) == 1
    sweep = sweep_thresholds(owner.origami_multi_template_results, 5, 15)
    assert sweep.code(0, 0) == '11' and sweep.code(-1, 0) == '00'


def fiducial_sweep_fixture(bootstrap=0):
    from dataclasses import replace
    from test_fiducial_normalization import experiment
    source, original, mappings, cfg, manifest, grids = experiment()
    cfg = replace(cfg, bootstrap_count=bootstrap, bootstrap_seed=9)
    poses = np.concatenate([entry['picks'].rectangle_corners_nm for entry in original.values()])
    evidence = np.array([[1., 1.], [1., 10.], [1., 20.], [10., 1.], [20., 1.], [1., 1.]])
    groups = ((0,), (1,))
    raw = digital_group_template_evidence(evidence, [False, False], groups)[2]
    model = dict(bit_ids=('a', 'b'), bit_physical_cells=groups, bit_cells=groups, physical_shape=(8, 12))
    results = {}
    for design in manifest['designs']:
        name = design['name']
        params = dict(original[name]['params'], digital_pixel_ids=('a', 'b'),
            digital_pixel_model=model, logical_model=dict(model, active_bits=design['bits']),
            digital_group_localization_evidence=evidence, digital_group_prominences=np.maximum(0, 2*raw-1),
            min_site_evidence=0, classification_lookup_eligible=np.ones(6, bool),
            classification_qc_eligible=np.ones(6, bool))
        results[name] = dict(params=params, picks=SimpleNamespace(rectangle_corners_nm=poses, accepted_mask=np.zeros(6, bool)))
    sweep = sweep_thresholds(results, 5, 15)
    return sweep, source, cfg, mappings, manifest, grids
