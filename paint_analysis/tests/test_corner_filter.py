import numpy as np
import pytest
from corner_filter import filter_results
from boundary_filter import filter_results as boundary_filter, gallery_mask
from test_threshold_application import full_results
from threshold_sweep import sweep_thresholds
from threshold_application import prepare_classification


def fixture_results():
    results = full_results()
    sites = np.array([[-2., -2.], [-2., 2.], [2., -2.], [2., 2.]])
    regions = [np.repeat(sites, 3, axis=0) for _ in range(7)]
    regions[0] = regions[0][3:]  # missing one corner
    regions[1] = np.vstack([regions[1], [[20., 20.]] * 6])  # boundary failure only
    for entry in results.values():
        entry['picks'].aligned_regions = regions
        entry['picks'].template_points_nm = sites
        entry['params']['alignment_template_overlay_points_nm'] = sites
    return results


def test_filters_are_independent_reversible_and_keep_failed_gallery_candidates():
    results = fixture_results()
    corners = filter_results(results, 1, 3)
    combined = boundary_filter(corners, [-3, 3, -3, 3], 0, 10)
    reverse = filter_results(boundary_filter(results, [-3, 3, -3, 3], 0, 10), 1, 3)
    for name in results:
        np.testing.assert_array_equal(combined[name]['params']['classification_qc_eligible'],
                                      reverse[name]['params']['classification_qc_eligible'])
        assert corners[name]['params']['corner_filter_counts'][0].tolist() == [0, 3, 3, 3]
        assert not combined[name]['params']['classification_qc_eligible'][:2].any()
    sweep = sweep_thresholds(combined, 5, 5)
    prepared = prepare_classification(sweep, 0, combined)['results']
    original = sweep_thresholds(results, 5, 5).result_at(0)
    for name in results:
        np.testing.assert_array_equal(gallery_mask(prepared, name), original[name]['picks'].accepted_mask)
    no_corners = filter_results(prepared, 1, 3, enabled=False)
    assert next(iter(no_corners.values()))['params']['classification_qc_eligible'][0]
    assert not next(iter(no_corners.values()))['params']['classification_qc_eligible'][1]
    restored = boundary_filter(no_corners, [-3, 3, -3, 3], 0, 10, enabled=False)
    for name in results:
        np.testing.assert_array_equal(restored[name]['params']['classification_qc_eligible'],
                                      results[name]['params']['classification_qc_eligible'])


def test_corner_radius_minimum_and_bad_settings():
    results = fixture_results()
    assert next(iter(filter_results(results, 1, 4).values()))['params']['corner_filter_passed'].sum() == 0
    for radius, minimum in [(0, 3), (1, .5), (1, float('nan'))]:
        with pytest.raises(ValueError):
            filter_results(results, radius, minimum)


def test_corner_saved_analysis_and_lightweight_sweep(tmp_path):
    from analysis_session import save_analysis_session
    from threshold_sweep import load_sweep_measurements
    from test_combined_reconstruction import SavedPicks
    filtered = filter_results(fixture_results(), 1, 3)
    for entry in filtered.values():
        picks = entry['picks']
        entry['picks'] = SavedPicks(picks.accepted_mask, picks.rectangle_corners_nm, np.arange(7))
    path = tmp_path / 'corners.paintanalysis'
    save_analysis_session(path, {'state': {'origami_multi_template_results': filtered}})
    restored = load_sweep_measurements(path)
    np.testing.assert_array_equal(sweep_thresholds(restored, 5, 15).assignments,
                                  sweep_thresholds(filtered, 5, 15).assignments)
    assert next(iter(restored.values()))['params']['corner_filter_settings']['minimum'] == 3
