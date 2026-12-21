from types import SimpleNamespace
import csv
import time

import numpy as np
import pytest

from density_rmse import compare_aligned_densities, compare_aligned_rgb
from density_rmse_ui import DensityRMSEWindow, evaluate_density_design


def test_normalized_rmse_matches_formula_and_removes_only_global_gain():
    simulated = np.array([[1., 2.], [3., 4.]])
    perfect = compare_aligned_densities(simulated*170, simulated, (0, 2, 0, 2))
    assert perfect['nrmse_percent'] == pytest.approx(0, abs=1e-12)
    measured = np.array([[1., 3.], [2., 4.]])
    score = compare_aligned_densities(measured, simulated, (0, 2, 0, 2))
    expected = np.sqrt(np.mean((measured/measured.sum()-simulated/simulated.sum())**2))
    assert score['rmse'] == pytest.approx(expected)
    assert score['nrmse_percent'] == pytest.approx(100*expected/np.sqrt(np.mean((simulated/10)**2)))
    assert score['measured'].sum() == pytest.approx(1)
    shifted = compare_aligned_densities(np.roll(simulated, 1, axis=1), simulated, (0, 2, 0, 2))
    assert shifted['nrmse_percent'] > 0  # No alignment optimization hides a displacement.


def test_only_rectangle_bins_affect_normalization_and_error():
    simulated = np.ones((4, 4))
    measured = simulated.copy()
    measured[:, 2:] *= 1e6
    region = dict(left_nm=0, top_nm=4, width_nm=2, height_nm=4)
    cropped = compare_aligned_densities(measured, simulated, (0, 4, 0, 4), region)
    assert cropped['nrmse_percent'] == 0
    assert cropped['scored_bins'] == 8
    assert np.isnan(cropped['residual'][:, 2:]).all()
    assert compare_aligned_densities(measured, simulated, (0, 4, 0, 4))['nrmse_percent'] > 50
    measured[0, 0] = 2
    assert compare_aligned_densities(measured, simulated, (0, 4, 0, 4), region)['nrmse_percent'] > 0


@pytest.mark.parametrize('measured,simulated,message', [
    (np.zeros((2, 2)), np.ones((2, 2)), 'No measured'),
    (np.ones((2, 2)), np.zeros((2, 2)), 'No simulated'),
    (np.full((2, 2), np.nan), np.ones((2, 2)), 'finite'),
    (-np.ones((2, 2)), np.ones((2, 2)), 'nonnegative'),
    (np.ones((2, 3)), np.ones((2, 2)), 'same nonempty'),
])
def test_invalid_or_missing_signal_is_unavailable_not_zero_error(measured, simulated, message):
    with pytest.raises(ValueError, match=message):
        compare_aligned_densities(measured, simulated, (0, 2, 0, 2))


def test_partial_region_is_not_silently_scored_as_a_complete_region():
    with pytest.raises(ValueError, match='outside'):
        compare_aligned_densities(np.ones((2, 2)), np.ones((2, 2)), (0, 2, 0, 2),
                                 dict(left_nm=0, top_nm=2, width_nm=3, height_nm=2))


def test_relative_error_is_independent_of_zero_padding_and_pixel_area():
    measured, simulated = np.array([[1., 2.], [0., 4.]]), np.ones((2, 2))
    a = compare_aligned_densities(measured, simulated, (0, 2, 0, 2))
    b = compare_aligned_densities(np.pad(measured, 2), np.pad(simulated, 2), (-2, 4, -2, 4))
    c = compare_aligned_densities(measured*10, simulated*.1, (0, 20, 0, 20))
    assert a['nrmse_percent'] == pytest.approx(b['nrmse_percent'])
    assert a['nrmse_percent'] == pytest.approx(c['nrmse_percent'])
    assert c['rmse'] == pytest.approx(a['rmse']/100)


def test_rgb_error_detects_color_imbalance_hidden_by_per_design_normalization():
    pattern = np.array([[1., 2.], [3., 4.]])
    simulated = pattern[:, :, None] * [1., 1., .1]
    measured = simulated * [100., 50., 100.]
    for channel in range(3):
        assert compare_aligned_densities(measured[:, :, channel], simulated[:, :, channel],
            (0, 2, 0, 2))['nrmse_percent'] == pytest.approx(0, abs=1e-12)
    score = compare_aligned_rgb(measured, simulated, (0, 2, 0, 2))
    m, s = measured / measured.sum(), simulated / simulated.sum()
    expected = 100 * np.sqrt(np.mean((m-s)**2) / np.mean(s**2))
    assert score['nrmse_percent'] == pytest.approx(expected)
    assert score['nrmse_percent'] > 25
    np.testing.assert_allclose(score['measured_share_percent'], 100*np.array([1, .5, .1])/1.6)
    np.testing.assert_allclose(score['simulated_share_percent'], 100*np.array([1, 1, .1])/2.1)
    np.testing.assert_allclose(score['share_difference_pp'],
        score['measured_share_percent'] - score['simulated_share_percent'])
    assert score['share_difference_pp'][1] < 0


def test_rgb_comparison_removes_only_global_gain_and_allows_zero_channels():
    simulated = np.ones((3, 4, 3)) * [1, 2, 0]
    score = compare_aligned_rgb(simulated*1e250, simulated, (0, 4, 0, 3))
    assert score['nrmse_percent'] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(score['measured_share_percent'], [100/3, 200/3, 0])
    missing_green = simulated * [1, 0, 1]
    assert compare_aligned_rgb(missing_green, simulated, (0, 4, 0, 3))['nrmse_percent'] > 100


def test_rgb_scores_and_channel_shares_use_only_image_region():
    simulated = np.ones((4, 4, 3))
    measured = simulated.copy()
    measured[:, 2:, 0] = 1e6
    region = dict(left_nm=0, top_nm=4, width_nm=2, height_nm=4)
    score = compare_aligned_rgb(measured, simulated, (0, 4, 0, 4), region)
    assert score['nrmse_percent'] == 0
    assert score['scored_bins'] == 8
    np.testing.assert_allclose(score['share_difference_pp'], 0)
    assert compare_aligned_rgb(measured, simulated, (0, 4, 0, 4))['nrmse_percent'] > 100
    with pytest.raises(ValueError, match='outside'):
        compare_aligned_rgb(measured, simulated, (0, 1, 0, 1), region)


@pytest.mark.parametrize('values,message', [
    (np.zeros((2, 2, 3)), 'No measured'),
    (np.full((2, 2, 3), np.nan), 'finite'),
    (-np.ones((2, 2, 3)), 'nonnegative'),
    (np.ones((2, 2)), 'grid'),
])
def test_rgb_missing_or_invalid_signal_is_unavailable(values, message):
    with pytest.raises(ValueError, match=message):
        compare_aligned_rgb(values, np.ones((2, 2, 3)), (0, 2, 0, 2))


def ranking_inputs():
    from test_classification_design import design_fixture
    from classification_design import DesignManifest, simulated_design_density
    from origami_composite import image_region_defaults
    document, grid, params = design_fixture()
    region = image_region_defaults(document['geometry'], grid, params)
    extent = (-80, 80, -40, 40)
    results = {}
    for name in ('Red', 'Green', 'Blue'):
        layout = DesignManifest(document).layout(name, grid, params)
        image = simulated_design_density(layout, extent=extent, shape=(80, 160), fwhm_nm=7.5)
        if name == 'Green':
            image = np.roll(image, 7, axis=1)
        results[name] = dict(params=params, picks=SimpleNamespace(accepted_mask=np.ones(12, bool)),
                             inspection_density=dict(image=image*300, extent=extent, symmetrized=False))
    results['Blue']['picks'].accepted_mask[:] = False
    return document, results, {name: grid for name in results}, region


def test_evaluation_reuses_manifest_kernel_and_handles_absent_observations():
    document, results, grids, region = ranking_inputs()
    perfect = evaluate_density_design('Red', results['Red'], grids['Red'], None, document, {}, 7.5, region)
    shifted = evaluate_density_design('Green', results['Green'], grids['Green'], None, document, {}, 7.5, region)
    assert perfect['nrmse_percent'] == pytest.approx(0, abs=1e-12)
    assert shifted['nrmse_percent'] > 50
    with pytest.raises(ValueError, match='No accepted'):
        evaluate_density_design('Blue', results['Blue'], grids['Blue'], None, document, {}, 7.5, region)


def test_real_ranking_defaults_to_image_region_orders_errors_and_exports_settings(tmp_path, monkeypatch):
    import tkinter as tk
    import density_rmse_ui
    document, results, grids, region = ranking_inputs()
    previous = tk._default_root
    root = tk.Tk(); root.withdraw()
    popup = None
    try:
        popup = DensityRMSEWindow(root, results, grids, {}, document, {}, region)
        popup.withdraw()
        deadline = time.monotonic()+10
        while 'highest NRMSE first' not in popup.status.get() and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        assert popup.scope.get() == 'Image region'
        assert list(popup.table.get_children()) == ['Green', 'Red', 'Blue']
        assert popup.records['Blue']['nrmse_percent'] is None
        assert popup.records['Red']['nrmse_percent'] == pytest.approx(0, abs=1e-12)
        popup.table.selection_set('Green')
        deadline = time.monotonic()+5
        while len(popup.figure.axes) < 3 and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        assert 'Green' in popup.figure._suptitle.get_text()
        assert any(axis.get_title().startswith('Residual') for axis in popup.figure.axes)
        filename = tmp_path/'density-errors.csv'
        monkeypatch.setattr(density_rmse_ui.filedialog, 'asksaveasfilename', lambda **kwargs: str(filename))
        popup.export()
        with filename.open() as stream:
            rows = list(csv.DictReader(stream))
        assert [row['design'] for row in rows] == ['Green', 'Red', 'Blue']
        assert rows[0]['scope'] == 'Image region'
        assert float(rows[0]['width_nm']) == region['width_nm']
        assert rows[0]['fwhm_nm'] == '7.5'
        assert rows[2]['nrmse_percent'] == ''
        popup.cancel()
        assert len(popup.records) == 3
    finally:
        if popup is not None: popup.close()
        root.destroy(); tk._default_root = previous
