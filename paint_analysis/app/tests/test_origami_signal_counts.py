from types import SimpleNamespace

import numpy as np
import pytest

from origami_signal_counts import aligned_signal_counts, counts_record, weighted_summary


def inputs():
    class Crops:
        def __len__(self): return 4
        def __getitem__(self, index):
            assert index != 1, 'Rejected origami must never be counted'
            return {0: np.array([[0, 0], [1, 1], [2, 1], [-2, 2], [20, 20]]),
                    2: np.tile([[1, 1]], (3, 1)), 3: np.empty((0, 2))}[index]
    entry = dict(picks=SimpleNamespace(accepted_mask=np.array([True, False, True, True]),
                                      candidate_indices=np.array([10, 11, 12, 13]), aligned_regions=Crops()))
    density = dict(image=np.zeros((10, 10)), extent=(-5, 5, -5, 5), symmetrized=True)
    region = dict(left_nm=0, top_nm=2, width_nm=2, height_nm=2)
    return entry, density, region


def test_raw_counts_match_accepted_origami_and_preserve_zero_signal():
    entry, density, region = inputs()
    counts = aligned_signal_counts(entry, density, region=region)
    np.testing.assert_array_equal(counts['full_counts'], [4, 3, 0])
    np.testing.assert_array_equal(counts['image_counts'], [2, 3, 0])
    np.testing.assert_array_equal(counts['candidate_ids'], [10, 12, 13])
    assert counts['weights'].sum() == 3  # Symmetrization does not double observations.
    assert aligned_signal_counts(entry, density, cancelled=lambda: True) is None


def test_overlay_histogram_uses_actual_density_contributors_not_classification_population():
    entry, density, region = inputs()
    overlay = dict(result=SimpleNamespace(aligned_points=[np.tile([[1, 1]], (7, 1)), np.empty((0, 2))]))
    counts = aligned_signal_counts(entry, density, overlay, region)
    np.testing.assert_array_equal(counts['full_counts'], [7, 0])
    assert counts['candidate_ids'] is None
    assert counts['weights'].sum() == 2
    assert counts['source'] == 'classification overlay contributors'


def test_bootstrap_counts_use_draw_weights_without_expanding_observations():
    entry, density, region = inputs()
    counts = aligned_signal_counts(entry, density, region=region, template='red', bootstrap_count=250, bootstrap_seed=4)
    assert counts['weights'].sum() == 250
    assert len(counts['full_counts']) == 3
    expanded = np.repeat(counts['full_counts'], counts['weights'])
    stats = weighted_summary(counts['full_counts'], counts['weights'])
    assert stats['mean'] == pytest.approx(expanded.mean())
    assert stats['median'] == pytest.approx(np.median(expanded))
    assert stats['unique'] == np.count_nonzero(counts['weights'])
    assert weighted_summary([0, 1], [0, 0]) is None


def test_saved_counts_retain_distribution_without_crops_and_validate_region():
    entry, density, region = inputs()
    original = aligned_signal_counts(entry, density, region=region)
    entry.update(inspection_density=density, inspection_counts=counts_record(original))
    del entry['picks'].aligned_regions
    saved = aligned_signal_counts(entry, density, region=region, template='red', bootstrap_count=250)
    np.testing.assert_array_equal(saved['full_counts'], original['full_counts'])
    assert saved['weights'].sum() == 250
    changed = aligned_signal_counts(entry, density, region=dict(region, width_nm=3))
    assert changed['image_counts'] is None and 'different image region' in changed['image_error']
    entry['inspection_counts']['full_counts'][0] = -1
    with pytest.raises(ValueError, match='Invalid saved'):
        aligned_signal_counts(entry, density, region=region)


def test_cannot_infer_distribution_from_averaged_density_or_truncated_region():
    entry, density, region = inputs()
    counts = aligned_signal_counts(entry, density, region=dict(region, width_nm=8))
    assert counts['image_counts'] is None and 'outside' in counts['image_error']
    del entry['picks'].aligned_regions
    entry['inspection_density'] = density
    with pytest.raises(ValueError, match='not saved'):
        aligned_signal_counts(entry, density, region=region)
