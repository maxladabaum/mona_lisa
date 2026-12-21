import numpy as np
import pytest
from boundary_filter import filter_results
from test_threshold_application import full_results
from threshold_sweep import sweep_thresholds
from threshold_application import prepare_classification


def test_global_reversible_filter_and_threshold_changes():
    results = full_results()
    regions = [np.array([[0., 0.], [1., 1.]]) for _ in range(7)]
    regions[0] = np.array([[0., 0.], [50., 50.]])
    for entry in results.values():
        entry['picks'].aligned_regions = regions
    options = dict(bounds=[-2, 2, -2, 2], padding=0, maximum_percent=25)
    filtered = filter_results(results, **options)
    for name in results:
        assert not filtered[name]['params']['classification_qc_eligible'][0]
        assert filtered[name]['params']['boundary_outside_fraction'][0] == .5
        assert results[name]['params']['classification_qc_eligible'][0]
    sweep = sweep_thresholds(filtered, 5, 15, step=5)
    assert (sweep.assignments[:, 0] == -1).all()
    prepared = prepare_classification(sweep, 0, filtered)['results']
    restored = filter_results(prepared, **options, enabled=False)
    for name in results:
        np.testing.assert_array_equal(restored[name]['params']['classification_qc_eligible'],
                                      results[name]['params']['classification_qc_eligible'])
    assert sweep_thresholds(restored, 5, 5).assignments[0, 0] >= 0


def test_boundary_edges_padding_and_empty_crops():
    results = full_results()
    regions = [np.array([[-2., -2.], [2., 2.]]) for _ in range(7)]
    regions[1] = np.empty((0, 2))
    for entry in results.values():
        entry['picks'].aligned_regions = regions
    output = filter_results(results, [-1, 1, -1, 1], 1, 0)
    params = next(iter(output.values()))['params']
    assert params['boundary_passed'][0]
    assert not params['boundary_passed'][1]
    with pytest.raises(ValueError):
        filter_results(results, [1, -1, -1, 1], 0, 10)


@pytest.mark.parametrize('mode', ['percentage', 'count'])
def test_filter_survives_saved_analysis_and_lightweight_sweep(tmp_path, mode):
    from analysis_session import save_analysis_session
    from threshold_sweep import load_sweep_measurements
    from test_combined_reconstruction import SavedPicks
    results = full_results()
    for entry in results.values():
        entry['picks'].aligned_regions = [np.array([[50., 50.]])] * 7
    filtered = filter_results(results, [-2, 2, -2, 2], 1, 10, limit_mode=mode, maximum_count=0)
    for entry in filtered.values():
        picks = entry['picks']
        entry['picks'] = SavedPicks(picks.accepted_mask, picks.rectangle_corners_nm, np.arange(7))
    path = tmp_path / 'filtered.paintanalysis'
    save_analysis_session(path, {'state': {'origami_multi_template_results': filtered}})
    restored = load_sweep_measurements(path)
    assert next(iter(restored.values()))['params']['boundary_settings']['limit_mode'] == mode
    assert next(iter(restored.values()))['params']['boundary_outside_count'][0] == 1
    assert not sweep_thresholds(restored, 5, 15).counts.any()
    unfiltered = filter_results(restored, [-2, 2, -2, 2], 1, 10, enabled=False)
    assert sweep_thresholds(unfiltered, 5, 5).counts.sum() == 3


def test_gallery_keeps_boundary_rejections_without_restoring_acceptance():
    from boundary_filter import gallery_mask
    results = full_results()
    for entry in results.values():
        entry['picks'].aligned_regions = [np.array([[50., 50.]])] * 7
    filtered = filter_results(results, [-2, 2, -2, 2], 0, 10)
    sweep = sweep_thresholds(filtered, 5, 5)
    prepared = prepare_classification(sweep, 0, filtered)['results']
    original = sweep_thresholds(results, 5, 5).result_at(0)
    for name in prepared:
        assert not prepared[name]['picks'].accepted_mask.any()
        np.testing.assert_array_equal(gallery_mask(prepared, name), original[name]['picks'].accepted_mask)
        assert not prepared[name]['picks'].accepted_mask.any()


def test_count_and_percentage_limits_are_alternatives():
    results = full_results()
    regions = [np.array([[0., 0.]] * 98 + [[50., 50.]] * 2),
               np.array([[0., 0.], [50., 50.]])] + [np.array([[0., 0.]])] * 4 + [np.empty((0, 2))]
    for entry in results.values():
        entry['picks'].aligned_regions = regions
    percent = filter_results(results, [-2, 2, -2, 2], 0, 10)
    count = filter_results(percent, [-2, 2, -2, 2], 0, limit_mode='count', maximum_count=1)
    for name in results:
        assert percent[name]['params']['boundary_passed'][:2].tolist() == [True, False]
        assert count[name]['params']['boundary_passed'][:2].tolist() == [False, True]
        assert count[name]['params']['boundary_outside_count'][:2].tolist() == [2, 1]
        assert not count[name]['params']['boundary_passed'][-1]
    zero = filter_results(results, [-2, 2, -2, 2], 0, limit_mode='count', maximum_count=0)
    assert next(iter(zero.values()))['params']['boundary_passed'][2]
    for value in [-1, .5, float('inf')]:
        with pytest.raises(ValueError, match='nonnegative integer'):
            filter_results(results, [-2, 2, -2, 2], 0, limit_mode='count', maximum_count=value)
