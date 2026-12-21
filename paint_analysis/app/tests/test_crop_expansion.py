from dataclasses import dataclass
import numpy as np
import pytest
from crop_expansion import expand_picks, expand_results
from boundary_filter import filter_results


@pytest.mark.parametrize('saved_count', [0, 5])
def test_older_truncated_expansion_opens_gallery_and_can_be_rebuilt(tmp_path, saved_count):
    from analysis_session import save_analysis_session, load_analysis_session
    from crop_expansion import inspection_regions
    from test_analysis_view_restore import app, populate
    instance = populate(app())
    original = instance.origami_multi_template_results['A']['picks']
    original.expanded_aligned_regions = original.aligned_regions[:saved_count]
    original.crop_extra_margin_nm = 40.
    path = tmp_path / 'older-tiled.paintanalysis'
    save_analysis_session(path, {'picks': original})
    restored = load_analysis_session(path, instance._analysis_record_types())['picks']
    instance.origami_multi_template_results['A']['picks'] = restored
    assert inspection_regions(restored) is restored.aligned_regions
    instance.origami_template_result_view.set('A')
    instance.origami_plot_option.set('Individual origami gallery')
    instance._on_origami_template_result_selection()
    instance._auto_build_active_template_overlay()
    assert instance.origami_result.origami_count == restored.accepted_count
    assert len(instance.origami_result.aligned_points) == 12
    for actual, expected in zip(instance.origami_result.aligned_points, restored.accepted_aligned_regions):
        np.testing.assert_allclose(actual, expected)
    rebuilt = expand_picks(restored, 40.)
    assert rebuilt is not restored
    assert len(rebuilt.expanded_aligned_regions) == len(restored.regions)
    assert inspection_regions(rebuilt) is rebuilt.expanded_aligned_regions
    np.testing.assert_array_equal(rebuilt.accepted_mask, restored.accepted_mask)


@dataclass
class Picks:
    regions: list
    aligned_regions: list
    rectangle_corners_nm: np.ndarray
    accepted_mask: np.ndarray
    expanded_aligned_regions: list | None = None
    crop_extra_margin_nm: float = 0.


def picks():
    angle = .73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.array([500., 800.])
    local = np.array([[0., 0.], [29., 0.], [0., 44.], [0., 46.], [51., 0.]])
    corners = np.array([[-10., -5.], [10., -5.], [10., 5.], [-10., 5.]])
    return Picks([local @ rotation.T + center], [local[:1]],
                 (corners @ rotation.T + center)[None], np.array([True]))


def test_expands_rotated_pose_without_moving_pose_or_accumulating_margin():
    original = picks()
    enlarged = expand_picks(original)
    np.testing.assert_allclose(enlarged.expanded_aligned_regions[0], [[0, 0], [29, 0], [0, 44]], atol=1e-12)
    np.testing.assert_array_equal(enlarged.rectangle_corners_nm, original.rectangle_corners_nm)
    assert enlarged.aligned_regions is original.aligned_regions
    assert original.expanded_aligned_regions is None
    assert expand_picks(enlarged) is enlarged
    assert enlarged.crop_extra_margin_nm == 40


def test_expansion_rechecks_boundary_without_changing_barcode_evidence():
    original = picks()
    results = {'A': dict(picks=original, params=dict(classification_qc_eligible=np.array([True]),
                                                   digital_group_localization_evidence=[[3, 5]]))}
    before = filter_results(results, [-10, 10, -5, 5], 0, 10)
    assert before['A']['params']['boundary_passed'][0]
    after = expand_results(before)
    assert not after['A']['params']['boundary_passed'][0]
    assert after['A']['params']['boundary_outside_count'][0] == 2
    assert after['A']['params']['digital_group_localization_evidence'] == [[3, 5]]


def test_real_analysis_roundtrip_and_tile_merge_preserve_expanded_crops(tmp_path):
    from test_analysis_view_restore import app, populate
    from analysis_session import save_analysis_session, load_analysis_session
    from origami_analysis import concatenate_origami_pick_results
    instance = populate(app())
    result = expand_picks(instance.origami_multi_template_results['A']['picks'])
    path = tmp_path / 'expanded.paintanalysis'
    save_analysis_session(path, {'picks': result})
    restored = load_analysis_session(path, instance._analysis_record_types())['picks']
    assert restored.crop_extra_margin_nm == 40
    for a, b in zip(result.expanded_aligned_regions, restored.expanded_aligned_regions):
        np.testing.assert_array_equal(a, b)
    merged = concatenate_origami_pick_results([result, restored])
    assert merged.crop_extra_margin_nm == 40
    assert len(merged.expanded_aligned_regions) == 2*len(result.regions)


def test_expanded_gallery_shows_saved_context_without_changing_measured_crop():
    from test_analysis_view_restore import app, populate
    instance = populate(app())
    entry = instance.origami_multi_template_results['A']
    original = entry['picks']
    index = int(np.flatnonzero(original.accepted_mask)[0])
    corners = original.rectangle_corners_nm[index]
    edge = corners[1]-corners[0]
    point = corners.mean(axis=0) + edge/np.linalg.norm(edge)*(np.linalg.norm(edge)/2+30)
    original.regions[index] = np.vstack((original.regions[index], point))
    measured_count = len(original.aligned_regions[index])
    instance.origami_multi_template_results = expand_results(instance.origami_multi_template_results)
    instance.origami_template_result_view.set('A')
    instance.origami_plot_option.set('Individual origami gallery')
    instance._on_origami_template_result_selection()
    instance._auto_build_active_template_overlay()
    expanded = instance.origami_multi_template_results['A']['picks']
    assert len(expanded.aligned_regions[index]) == measured_count
    assert len(instance.origami_result.aligned_points[0]) == len(expanded.expanded_aligned_regions[index])
    assert len(instance.origami_result.aligned_points[0]) > measured_count
    assert instance.origami_result_render_settings['padding_nm'] >= 40
    assert 'A' not in instance.origami_multi_template_overlay_results


def test_separate_copies_of_shared_candidates_expand_only_once(monkeypatch):
    import copy
    import crop_expansion
    from unittest.mock import Mock
    original = picks()
    data = {str(i): dict(picks=copy.deepcopy(original), params={}) for i in range(12)}
    expand = Mock(wraps=crop_expansion._expand_region)
    monkeypatch.setattr(crop_expansion, '_expand_region', expand)
    messages = []
    output = expand_results(data, progress=messages.append)
    assert expand.call_count == 1
    shared = output['0']['picks'].expanded_aligned_regions
    assert all(entry['picks'].expanded_aligned_regions is shared for entry in output.values())
    assert any('design 12/12' in message for message in messages)
    assert all(entry['picks'].expanded_aligned_regions is None for entry in data.values())


def test_different_poses_do_not_share_expansion(monkeypatch):
    import copy
    import crop_expansion
    from unittest.mock import Mock
    a, b = picks(), copy.deepcopy(picks())
    b.rectangle_corners_nm += 1
    expand = Mock(wraps=crop_expansion._expand_region)
    monkeypatch.setattr(crop_expansion, '_expand_region', expand)
    output = expand_results({'a': dict(picks=a, params={}), 'b': dict(picks=b, params={})})
    assert expand.call_count == 2
    assert output['a']['picks'].expanded_aligned_regions is not output['b']['picks'].expanded_aligned_regions


def test_cancel_expansion_leaves_original_unchanged():
    import pytest
    from threshold_sweep import SweepCancelled
    original = picks()
    with pytest.raises(SweepCancelled):
        expand_results({'A': dict(picks=original, params={})}, cancelled=lambda: True)
    assert original.expanded_aligned_regions is None


def test_arbitrary_margin_can_grow_shrink_and_restore_original():
    original = picks()
    large = expand_picks(original, 100.5)
    assert len(large.expanded_aligned_regions[0]) == 5
    small = expand_picks(large, 19.5)
    assert len(small.expanded_aligned_regions[0]) == 2
    restored = expand_picks(small, 0)
    assert restored.expanded_aligned_regions is original.aligned_regions
    assert restored.crop_extra_margin_nm == 0


def test_crop_margin_control_passes_user_value_and_rejects_invalid(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from paint_analysis_gui import PaintAnalysisApp
    import classification_threshold_ui
    apply = Mock()
    monkeypatch.setattr(classification_threshold_ui, 'apply_threshold', apply)
    field = Mock()
    owner = SimpleNamespace(origami_crop_expansion_nm=field, status=Mock())
    for value in ('0', '12.5', '100'):
        field.get.return_value = value
        PaintAnalysisApp._expand_origami_crops(owner)
        apply.assert_called_with(owner, crop_extra_nm=float(value))
    apply.reset_mock()
    for value in ('-1', 'nan', 'inf', 'bad'):
        field.get.return_value = value
        PaintAnalysisApp._expand_origami_crops(owner)
    apply.assert_not_called()
