from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from test_threshold_sweep import fixture_results
from threshold_sweep import sweep_thresholds, SweepCancelled
from threshold_application import prepare_classification, install_classification
from origami_qc import build_classification_audits
from paint_analysis_gui import exact_digital_template_matches, unclassified_display_payload


def full_results():
    results = fixture_results()
    regions = [corners.copy() for corners in results['both']['picks'].rectangle_corners_nm]
    for entry in results.values():
        entry['picks'].regions = regions
        entry['picks'].aligned_regions = regions
    return results


@pytest.mark.parametrize('threshold', [5, 7.5, 15])
def test_apply_matches_sweep_and_updates_audits_without_copying_crops(threshold):
    results = full_results()
    sweep = sweep_thresholds(results, threshold, threshold)
    prepared = prepare_classification(sweep, 0, results)
    new = prepared['results']
    assert prepared['counts'] == dict(zip(sweep.names, sweep.counts[0]))
    for index, name in enumerate(sweep.names):
        entry = new[name]
        assert entry['picks'].regions is results[name]['picks'].regions
        assert entry['picks'].aligned_regions is results[name]['picks'].aligned_regions
        np.testing.assert_array_equal(entry['picks'].accepted_mask, sweep.assignments[0] == index)
        assert not results[name]['picks'].accepted_mask.any()
        assert results[name]['params']['min_site_localizations'] == 15
        assert entry['params']['min_site_localizations'] == threshold
        np.testing.assert_array_equal(exact_digital_template_matches(dict(entry['params']), 7),
                                      entry['params']['classification_exact_digital_match'])
        assert entry['params']['classification_dispositions'][5].startswith('suppressed duplicate')
        assert entry['params']['classification_dispositions'][6] == 'tile halo only'
    audit = build_classification_audits(new)
    assert audit is not None
    # All fixed exclusions survive applying and sweeping again.
    repeated = sweep_thresholds(new, threshold, threshold)
    np.testing.assert_array_equal(repeated.statuses, sweep.statuses)
    np.testing.assert_array_equal(repeated.assignments, sweep.assignments)
    np.testing.assert_array_equal(repeated.codes, sweep.codes)


def test_invalid_measurements_ambiguous_codes_and_unmatched_are_retained():
    results = full_results()
    results['copy'] = deepcopy(results['both'])
    for entry in results.values():
        entry['params']['digital_group_localization_evidence'][1, 0] = np.nan
    sweep = sweep_thresholds(results, 5, 5)
    prepared = prepare_classification(sweep, 0, results)
    assert sweep.statuses[0, 0] == 2
    assert sweep.statuses[0, 1] == 7
    assert len(prepared['unclassified_details']) == 4
    build_classification_audits(prepared['results'])


def test_rejects_different_analysis_and_cancellation_without_mutation():
    results = full_results()
    sweep = sweep_thresholds(results, 7.5, 7.5)
    different = deepcopy(results)
    different['b']['picks'].rectangle_corners_nm[0, 0, 0] += 1
    with pytest.raises(ValueError, match='do not match'):
        prepare_classification(sweep, 0, different)
    with pytest.raises(SweepCancelled):
        prepare_classification(sweep, 0, results, cancelled=lambda: True)
    assert not results['both']['picks'].accepted_mask.any()


def test_install_invalidates_plots_preserves_selection_and_fractional_threshold():
    results = full_results()
    prepared = prepare_classification(sweep_thresholds(results, 7.5, 7.5), 0, results)
    app = Mock()
    app.origami_identification_generation = 9
    app.origami_template_result_view.get.return_value = 'b'
    app.origami_review_cache = object()
    install_classification(app, prepared)
    assert app.origami_identification_generation == 10
    assert app.origami_multi_template_counts == prepared['counts']
    assert app.origami_pick_result is prepared['results']['b']['picks']
    assert not app.origami_multi_template_overlay_results
    assert app.origami_result is None
    assert 'origami_review_cache' not in app.__dict__
    assert app.origami_roi_history == []
    app.origami_min_site_localizations.set.assert_called_once_with(7.5)
    app._on_origami_template_result_selection.assert_called_once()
    app.origami_template_result_view.set.assert_not_called()


@pytest.mark.parametrize('external', [False, True])
def test_apply_button_uses_selected_row_and_loads_full_external_analysis(tmp_path, external):
    import queue
    from threshold_sweep_ui import ThresholdSweepTab
    results = full_results()
    sweep = sweep_thresholds(results, 5, 8, step=.5)
    path = tmp_path / 'completed.paintanalysis'
    path.touch()
    sweep.source_path = str(path)
    app = SimpleNamespace(origami_multi_template_results=results, origami_identification_running=False,
                          _analysis_record_types=Mock(return_value={}),
                          _read_origami_analysis_file=Mock(return_value={'state': {'origami_multi_template_results': results}}))
    panel = SimpleNamespace(busy=False, sweep=sweep, sweep_owner=object() if external else app,
        reconstruction=SimpleNamespace(owner=app, busy=False), status=Mock(),
        selected_row=lambda: 5, progress=Mock(), cancelled=SimpleNamespace(is_set=lambda: False),
        events=queue.Queue(), launch=lambda operation: operation())
    ThresholdSweepTab.apply_classification(panel)
    kind, (analysis, prepared) = panel.events.get_nowait()
    assert kind == 'classification' and prepared['threshold'] == 7.5
    assert app._read_origami_analysis_file.call_count == int(external)
    assert (analysis is not None) == external
    assert panel.applying_owner is app and app.analysis_io_busy


def test_applied_threshold_renders_classification_views_and_survives_save(tmp_path, monkeypatch):
    import tkinter as tk
    from test_analysis_view_restore import app, populate, matrix
    from analysis_session import save_analysis_session, load_analysis_session
    previous_root = tk._default_root
    try:
        live = populate(app())
        results = live.origami_multi_template_results
        # Move a previously A-only observation to Full using shared saved evidence.
        for entry in results.values():
            evidence = np.asarray(entry['params']['digital_group_localization_evidence']).copy()
            evidence[0] = [10, 10]
            entry['params']['digital_group_localization_evidence'] = evidence
            prominence = np.asarray(entry['params']['digital_group_prominences']).copy()
            prominence[0] = [1, 1]
            entry['params']['digital_group_prominences'] = prominence
        sweep = sweep_thresholds(results, 5.5, 5.5)
        prepared = prepare_classification(sweep, 0, results)
        install_classification(live, prepared)
        assert live.origami_multi_template_counts['Full'] == 13
        assert live.origami_min_site_localizations.get() == 5.5
        matrix(live, monkeypatch)
        path = tmp_path / 'applied.paintanalysis'
        save_analysis_session(path, live._capture_origami_analysis())
        restored = app()
        restored._install_origami_analysis(load_analysis_session(path, live._analysis_record_types()))
        assert restored.origami_min_site_localizations.get() == 5.5
        assert restored.origami_multi_template_counts == prepared['counts']
        again = sweep_thresholds(restored.origami_multi_template_results, 5.5, 5.5)
        np.testing.assert_array_equal(again.assignments, sweep.assignments)
    finally:
        tk._default_root = previous_root
