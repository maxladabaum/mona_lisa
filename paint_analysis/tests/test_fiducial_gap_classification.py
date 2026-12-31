import unittest

import numpy as np

from origami_analysis import (
    classify_template_candidates,
    digital_site_fiducial_fractions,
    fiducial_gap_states,
)
from paint_analysis_gui import exact_digital_template_matches


def stacked(*counts_and_points):
    """Localizations placed exactly on lattice sites: (count, (x, y)) pairs."""
    blocks = [np.tile(point, (count, 1)) for count, point in counts_and_points if count]
    return np.vstack(blocks) if blocks else np.empty((0, 2))


class FiducialFractionMeasurementTests(unittest.TestCase):
    # Six well-separated sites: bit a = (0, 1), bit b = (2, 3), fiducials = (4, 5).
    grid = np.array([[20.0 * index, 0.0] for index in range(6)])

    def measure(self, regions, factors=None):
        return digital_site_fiducial_fractions(
            regions, self.grid, [(0, 1), (2, 3)], (4, 5),
            assignment_radius_nm=2.0, brightness_factors=factors)

    def region(self, counts):
        return stacked(*[(count, self.grid[index]) for index, count in enumerate(counts)])

    def test_dimmest_site_relative_to_fiducial_median(self):
        fractions = self.measure([
            self.region((10, 10, 10, 0, 10, 10)),
            self.region((10, 5, 12, 12, 20, 20)),
            np.empty((0, 2)),
        ])
        np.testing.assert_allclose(fractions[0], [1.0, 0.0])
        np.testing.assert_allclose(fractions[1], [0.25, 0.6])
        self.assertTrue(np.isnan(fractions[2]).all())

    def test_brightness_factor_scales_the_group(self):
        fractions = self.measure([self.region((10, 10, 10, 10, 10, 10))], factors=(2.0, 1.0))
        np.testing.assert_allclose(fractions[0], [0.5, 1.0])

    def test_requires_fiducial_sites(self):
        with self.assertRaises(ValueError):
            digital_site_fiducial_fractions([self.region((1,) * 6)], self.grid, [(0, 1)], (),
                                            assignment_radius_nm=2.0)


class LargestGapTests(unittest.TestCase):
    def split(self, row):
        states, thresholds, margins = fiducial_gap_states(np.atleast_2d(row))
        return states[0].tolist(), thresholds[0], margins[0]

    def test_split_at_largest_gap(self):
        states, threshold, margin = self.split([0.9, 0.1, 0.85, 0.05])
        self.assertEqual(states, [True, False, True, False])
        self.assertAlmostEqual(threshold, 0.475)
        self.assertAlmostEqual(margin, 0.75 - 0.10)  # second gap: 0.9 → fiducial 1

    def test_each_origami_gets_its_own_threshold(self):
        # A dim origami: bits at 0.4 are clearly ON relative to bits at 0.05.
        states, threshold, _ = self.split([0.4, 0.05, 0.42])
        self.assertEqual(states, [False, False, False])  # largest gap is 0.42→1 (fiducials)
        states, threshold, _ = self.split([0.6, 0.05, 0.62])
        self.assertEqual(states, [True, False, True])

    def test_anchors_handle_all_off_and_all_on(self):
        self.assertEqual(self.split([0.05, 0.1, 0.02])[0], [False, False, False])
        self.assertEqual(self.split([0.9, 1.1, 0.95])[0], [True, True, True])

    def test_tie_has_zero_margin_and_nan_rows_are_invalid(self):
        _states, _threshold, margin = self.split([0.5])
        self.assertAlmostEqual(margin, 0.0)
        states, thresholds, margins = fiducial_gap_states(np.array([[np.nan, 0.9], [0.9, 0.1]]))
        self.assertEqual(states[0].tolist(), [False, False])
        self.assertTrue(np.isnan(thresholds[0]) and np.isnan(margins[0]))
        self.assertEqual(states[1].tolist(), [True, False])


class FiducialGapClassificationTests(unittest.TestCase):
    def params(self, expected, fractions, method='fiducial_gap'):
        fractions = np.asarray(fractions, dtype=float).reshape(-1, 2)
        return dict(logical_model=dict(bit_ids=('a', 'b'), active_bits=expected),
                    digital_pixel_ids=('a', 'b'),
                    digital_pixel_probabilities=np.full(fractions.shape, .9),
                    digital_group_localization_evidence=np.full(fractions.shape, 5.),
                    digital_group_prominences=np.full(fractions.shape, .8),
                    digital_group_min_site_fiducial_fractions=fractions,
                    digital_classification_method=method,
                    min_site_localizations=3, min_site_evidence=.1)

    def test_exact_match_of_the_split_code(self):
        params = self.params((True, False), [[.9, .1], [.9, .9], [.1, .1], [np.nan, .1]])
        np.testing.assert_array_equal(exact_digital_template_matches(params, 4), [True, False, False, False])
        self.assertEqual(len(params['classification_fiducial_gap_margins']), 4)

    def test_support_and_prominence_gates_still_force_groups_off(self):
        params = self.params((True, False), [[.9, .9]])
        params['digital_group_localization_evidence'][0, 1] = 2
        self.assertTrue(exact_digital_template_matches(params, 1)[0])
        self.assertEqual(params['classification_observed_digital_states'], ((True, False),))
        params = self.params((True, True), [[.9, .9]])
        params['digital_group_prominences'][0, 1] = .05
        self.assertFalse(exact_digital_template_matches(params, 1)[0])

    def test_unknown_codes_stay_unclassified(self):
        fractions = [[.9, .1], [.9, .9], [.1, .1]]
        patterns = [(True, False), (False, False)]  # (True, True) is not a barcode
        masks = [exact_digital_template_matches(self.params(pattern, fractions), 3) for pattern in patterns]
        centers = np.array([[0., 0.], [100., 0.], [200., 0.]])
        result = classify_template_candidates([centers] * 2, masks,
                    [np.where(mask, 0., -np.inf) for mask in masks],
                    match_distance_nm=1., require_unique_match=True)
        np.testing.assert_array_equal(result.winning_template_indices, [0, -1, 1])

    def test_missing_measurements_and_unknown_method(self):
        params = self.params((True, False), [[.9, .1]])
        del params['digital_group_min_site_fiducial_fractions']
        with self.assertRaisesRegex(ValueError, 'Run Step 3'):
            exact_digital_template_matches(params, 1)
        with self.assertRaises(ValueError):
            exact_digital_template_matches(self.params((True, False), [[.9, .1]], method='nope'), 1)

    def test_probability_method_unchanged_by_fractions(self):
        params = self.params((True, True), [[.1, .1]], method='probability')
        self.assertTrue(exact_digital_template_matches(params, 1)[0])


if __name__ == '__main__':
    unittest.main()
