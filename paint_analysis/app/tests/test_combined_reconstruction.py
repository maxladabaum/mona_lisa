from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis_session import save_analysis_session
from combined_reconstruction import CombinedAnalysisPool, source_spec
from origami_composite import reconstruct_composite
from threshold_sweep import sweep_thresholds
from test_threshold_sweep import fixture_results
from test_origami_composite import settings, mapping


@dataclass
class SavedPicks:
    accepted_mask: np.ndarray
    rectangle_corners_nm: np.ndarray
    candidate_indices: np.ndarray


def write_analysis(path, repeats=1, *, incompatible=False):
    results = sweep_thresholds(fixture_results(), 15, 15).reusable_result_at(0)
    if incompatible:
        results['both']['params']['spacing_x_nm'] = 999.
    for entry in results.values():
        old = entry['picks']
        entry['picks'] = SavedPicks(old.accepted_mask, old.rectangle_corners_nm, np.arange(7))
    source = np.repeat(np.array([[4.5+20*i, 3.5] for i in range(7)]), repeats, axis=0)
    save_analysis_session(path, {'state': dict(origami_multi_template_results=results,
        origami_source_points_nm=source, origami_multi_template_unclassified_count=1,
        origami_composite_configuration=None)})
    return source, results


@pytest.mark.parametrize('average', [False, True])
def test_separate_thresholds_pool_counts_without_cross_acquisition_overlap(tmp_path, average):
    path1, path2 = tmp_path/'first.paintanalysis', tmp_path/'second.paintanalysis'
    source1, saved1 = write_analysis(path1)
    source2, saved2 = write_analysis(path2, repeats=2)
    pool = CombinedAnalysisPool()
    try:
        owner = pool.combine([source_spec(path1, 5), source_spec(path2, 10.5)])
        assert isinstance(owner.origami_source_points_nm, np.memmap)
        results = owner.origami_multi_template_results
        expected1 = sweep_thresholds(saved1, 5, 5)
        expected2 = sweep_thresholds(saved2, 10.5, 10.5)
        for i, name in enumerate(expected1.names):
            assert results[name]['picks'].accepted_mask.sum() == expected1.counts[0, i]+expected2.counts[0, i]
        mappings = {name: mapping(color, i*4, 0) for i, (name, color) in
                    enumerate(zip(results, ('Red', 'Green', 'Blue')))}
        cfg = replace(settings(), average_species=average)
        actual = reconstruct_composite(owner.origami_source_points_nm, results, mappings, cfg)
        summed_cfg = replace(cfg, average_species=False)
        first = reconstruct_composite(source1, expected1.result_at(0), mappings, summed_cfg)
        second = reconstruct_composite(source2, expected2.result_at(0), mappings, summed_cfg)
        expected = first['density'] + second['density']
        if average:
            counts = expected1.counts[0] + expected2.counts[0]
            expected /= np.maximum(counts, 1)[None, None, :]
        np.testing.assert_allclose(actual['density'], expected, rtol=1e-6, atol=1e-8)
        assert actual['density'].sum() > 0
        assert owner.reconstruction_analysis_sources[1]['threshold'] == 10.5
        all_ids = np.concatenate([entry['picks'].candidate_indices for entry in results.values()])
        assert len(np.unique(all_ids)) == len(all_ids)
        # Threshold edits reuse the file coordinates but reassign the full saved population.
        changed = pool.combine([source_spec(path1, 15), source_spec(path2, 5)])
        assert changed.origami_source_points_nm is owner.origami_source_points_nm
        assert changed.origami_multi_template_results['both']['picks'].accepted_mask.sum() > 0
        assert saved1['both']['params']['min_site_localizations'] == 15
    finally:
        pool.close()


def test_saved_thresholds_duplicates_and_incompatible_templates(tmp_path):
    first, other = tmp_path/'a.paintanalysis', tmp_path/'b.paintanalysis'
    _, saved = write_analysis(first)
    write_analysis(other, incompatible=True)
    pool = CombinedAnalysisPool()
    try:
        owner = pool.combine([source_spec(first)])
        for name, entry in saved.items():
            assert owner.origami_multi_template_results[name]['picks'].accepted_mask.sum() == entry['picks'].accepted_mask.sum()
        assert owner.reconstruction_analysis_sources[0]['original_on_thresholds']['both'] == 15
        with pytest.raises(ValueError, match='twice'):
            pool.combine([source_spec(first), source_spec(first, 5)])
        with pytest.raises(ValueError, match='different barcode'):
            pool.combine([source_spec(first), source_spec(other)])
    finally:
        pool.close()


def test_combined_source_isolation_rejects_oversized_region(tmp_path):
    path = tmp_path/'a.paintanalysis'
    write_analysis(path)
    pool = CombinedAnalysisPool()
    try:
        owner = pool.combine([source_spec(path, 5)])
        with pytest.raises(ValueError, match='isolated'):
            reconstruct_composite(owner.origami_source_points_nm, owner.origami_multi_template_results,
                                  {}, replace(settings(), width_nm=200_000))
    finally:
        pool.close()


def test_pooled_fiducials_and_session_preserve_sources(tmp_path):
    from dataclasses import asdict
    from test_threshold_sweep import fiducial_sweep_fixture
    from fiducial_normalization import prepare_fiducial_references
    from composite_session import save_reconstruction_session, load_reconstruction_session
    sweep, source, cfg, mappings, manifest, grids = fiducial_sweep_fixture()
    config = dict(format='paint-composite-mappings-v1', settings=asdict(cfg), mappings=mappings,
                  rgb_batch_manifest=manifest)
    paths = [tmp_path/'one.paintanalysis', tmp_path/'two.paintanalysis']
    for path in paths:
        results = sweep.reusable_result_at(0)
        for entry in results.values():
            old = entry['picks']
            entry['picks'] = SavedPicks(old.accepted_mask, old.rectangle_corners_nm, np.arange(6))
        save_analysis_session(path, {'state': dict(origami_multi_template_results=results,
            origami_source_points_nm=source, origami_multi_template_unclassified_count=0,
            origami_composite_configuration=config)})
    pool = CombinedAnalysisPool()
    try:
        owner = pool.combine([source_spec(path, 5) for path in paths])
        results = owner.origami_multi_template_results
        refs = prepare_fiducial_references(owner.origami_source_points_nm, results, mappings, cfg, manifest, grids)
        combined = reconstruct_composite(owner.origami_source_points_nm, results, mappings, cfg, fiducial_references=refs)
        single = sweep.result_at(0)
        refs = prepare_fiducial_references(source, single, mappings, cfg, manifest, grids)
        expected = reconstruct_composite(source, single, mappings, cfg, fiducial_references=refs)
        np.testing.assert_allclose(combined['density'], expected['density'], atol=1e-8)
        session = tmp_path/'combined.paintrecon'
        save_reconstruction_session(session, owner.origami_source_points_nm, results,
                                    owner.origami_composite_configuration, {}, grids)
        reopened = load_reconstruction_session(session)
        assert reopened.reconstruction_analysis_sources == owner.reconstruction_analysis_sources
        assert all(entry['params']['_combined_source_gap_nm'] for entry in reopened.origami_multi_template_results.values())
        refs = prepare_fiducial_references(reopened.origami_source_points_nm,
            reopened.origami_multi_template_results, mappings, cfg, manifest, grids)
        rebuilt = reconstruct_composite(reopened.origami_source_points_nm,
            reopened.origami_multi_template_results, mappings, cfg, fiducial_references=refs)
        np.testing.assert_allclose(rebuilt['density'], combined['density'], atol=1e-8)
    finally:
        pool.close()


def test_combined_file_controls_end_to_end():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-c',
        'import sys; sys.path.insert(0, sys.argv[1]); from test_combined_reconstruction import exercise_file_controls; exercise_file_controls()',
        str(Path(__file__).parent)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def exercise_file_controls():
    import tkinter as tk
    import tempfile
    import time
    from origami_composite_ui import CompositeWindow
    import origami_composite_ui
    errors = []
    origami_composite_ui.messagebox.showerror = lambda *args, **kwargs: errors.append(args)
    root = tk.Tk()
    root.withdraw()
    root.report_callback_exception = lambda *args: errors.append(str(args[1]))
    root.origami_multi_template_results = original = fixture_results()
    root.origami_custom_templates = []
    root.origami_composite_configuration = None
    root.origami_identification_running = False
    root.origami_identification_baseline = None
    root.origami_source_points_nm = np.array([[4.5, 3.5]])
    panel = CompositeWindow(root, lambda *args: np.array([[0., 0.], [10., 10.]]), lambda *args: np.empty((0, 2)))
    def wait():
        deadline = time.monotonic()+10
        while panel.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not panel.busy, panel.status.get()
        assert not errors, errors
    try:
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/'a.paintanalysis', Path(directory)/'b.paintanalysis']
            for path in paths:
                write_analysis(path)
            panel.restore_analysis_sources([source_spec(paths[0], 5), source_spec(paths[1], 10.5)])
            panel.apply_analysis_sources()
            wait()
            assert panel.on_threshold_entry.instate(['disabled'])
            assert panel.on_threshold_sweep_button.instate(['disabled'])
            assert len(panel.analysis_source_rows) == 2
            coordinates = panel.data_owner.origami_source_points_nm
            for key, variable in panel.variables.items():
                variable.set(getattr(settings(), key))
            for i, (name, color) in enumerate(zip(panel.rows, ('Red', 'Green', 'Blue'))):
                panel.rows[name]['color'].set(color)
                panel.rows[name]['x_shift_nm'].set(str(4*i))
            # Loading mappings cannot silently replace the acquisition provenance.
            configuration = panel.configuration()
            configuration['analysis_sources'] = []
            panel.apply_configuration(configuration)
            assert len(panel.data_owner.reconstruction_analysis_sources) == 2
            assert len(panel.analysis_source_rows) == 2
            panel.build()
            wait()
            assert panel.result is not None, panel.status.get()
            assert len(panel.result['report']['analysis_sources']) == 2
            panel.analysis_source_rows[0]['threshold'].set('15')
            panel.apply_analysis_sources()
            wait()
            assert panel.data_owner.origami_source_points_nm is coordinates
            assert panel.rows['both']['color'].get() == 'Red'
            assert panel.data_owner.reconstruction_analysis_sources[0]['threshold'] == 15
            assert root.origami_multi_template_results is original
            panel.use_current_classification()
            assert panel.data_owner is root
            assert panel.on_threshold_entry.instate(['!disabled'])
            assert not panel.analysis_source_rows
    finally:
        panel.close()
        root.destroy()
