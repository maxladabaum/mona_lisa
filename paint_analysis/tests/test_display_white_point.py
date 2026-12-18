from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from display_white_point import normalized_density, reference_peaks, white_point, render_normalized, apply_to_composite
from density_rmse import compare_aligned_rgb
from test_threshold_sweep import fiducial_sweep_fixture
from threshold_reconstruction import SweepReconstruction


def example():
    data = np.ones((20, 20, 3)) * [4., 2., 1.]
    data[0, 0] *= 100
    data[-1] = 0
    return data


def test_robust_white_point_brightens_without_changing_rgb_ratios_or_zero():
    data = example()
    point = white_point(reference_peaks(data), 99)
    rendered, capped = render_normalized(normalized_density(data), point)
    legacy, _ = render_normalized(normalized_density(data), white_point(reference_peaks(data), 100))
    assert rendered[1, 1, 0] > legacy[1, 1, 0]
    np.testing.assert_array_equal(rendered[0, 0], rendered[1, 1])
    np.testing.assert_allclose(rendered[0, 0], [255, 128, 64], atol=1)
    assert not rendered[-1].any()
    assert capped == 100/400


def test_global_gain_cancels_and_display_has_no_effect_on_scoring():
    data = example()
    point = white_point(reference_peaks(data), 99)
    np.testing.assert_array_equal(render_normalized(normalized_density(data), point)[0],
                                  render_normalized(normalized_density(data*500), point)[0])
    measured = data.copy()
    measured[5:10, :, 1] *= .5
    before = compare_aligned_rgb(measured, data, (0, 20, 0, 20))
    result = dict(density=measured, report={}, _display_reference_peaks=reference_peaks(data))
    old = measured.copy()
    for percentile in (99, 95, 100, None):
        apply_to_composite(result, percentile)
        after = compare_aligned_rgb(result['density'], data, (0, 20, 0, 20))
        assert before['nrmse_percent'] == after['nrmse_percent']
        np.testing.assert_array_equal(result['density'], old)
    apply_to_composite(result, 99)
    assert result['report']['display_white_point']['percentile'] == 99


@pytest.mark.parametrize('value', [0, -1, 101, float('nan'), float('inf')])
def test_invalid_percentiles(value):
    with pytest.raises(ValueError):
        white_point(reference_peaks(example()), value)


def test_background_percentile_requires_higher_value():
    with pytest.raises(ValueError, match='black background'):
        white_point(np.array([0, 0, 0, 1]), 50)
    assert not normalized_density(np.zeros((2, 2, 3), np.float32)).any()


def test_normal_reconstruction_display_control_updates_plot_and_preserves_density():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from origami_composite_ui import CompositeWindow
    from test_manual_on_threshold import Variable
    density = example()
    figure = Figure()
    panel = SimpleNamespace(busy=False, status=Variable(''), active_display_percentile=100.,
        display_white_enabled=Variable(True), display_percentile=Variable('2'),
        display_white_status=Variable(''), view=Variable('Composite'), figure=figure,
        canvas=FigureCanvasAgg(figure), result=dict(density=density, report={'output_pixel_nm': 1},
                                               _display_reference_peaks=reference_peaks(density)))
    panel.plot_result = lambda: CompositeWindow.plot_result(panel)
    CompositeWindow.apply_display_white_point(panel)
    assert panel.active_display_percentile == 99
    assert panel.result['density'] is density
    assert '0.25%' in panel.display_white_status.get()
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), panel.result['rgb'])
    panel.display_percentile.set('0')
    with patch('origami_composite_ui.messagebox.showerror') as error:
        CompositeWindow.apply_display_white_point(panel)
    assert error.called and panel.active_display_percentile == 99
    panel.display_white_enabled.set(False)
    CompositeWindow.apply_display_white_point(panel)
    assert panel.active_display_percentile is None
    assert panel.result['report']['display_white_point']['mode'] == 'per-image maximum'


def test_sweep_display_control_refreshes_without_starting_work():
    from threshold_sweep_ui import ThresholdSweepTab
    from test_manual_on_threshold import Variable
    panel = SimpleNamespace(busy=False, images=SimpleNamespace(reference=SimpleNamespace(density=example())),
        display_white_enabled=Variable(True), display_percentile=Variable(str(-np.log10(.05))), status=Variable(''),
        refresh=Mock(), launch=Mock())
    ThresholdSweepTab.apply_display_white_point(panel)
    assert panel.active_display_percentile == panel.images.display_percentile == 95
    panel.refresh.assert_called_once()
    panel.launch.assert_not_called()


@pytest.mark.parametrize('rotation,mirror', [(0, False), (90, True)])
def test_sweep_display_changes_do_not_rebuild_or_rescore_and_export_matches(tmp_path, rotation, mirror):
    sweep, source, cfg, mappings, manifest, grids = fiducial_sweep_fixture()
    cfg = replace(cfg, rotation_deg=rotation, mirror_x=mirror)
    cache = SweepReconstruction(sweep, source, cfg, mappings, manifest, grids, {})
    try:
        cache.build(0)
        cache.build(1)
        scores = deepcopy(cache.metrics)
        best = cache.best_row()
        index, neighborhoods = cache.index, cache.neighborhoods
        cache.display_percentile = 100
        normal = cache.display_image(0, comparison=True)[0]
        reference = cache.display_image()[0]
        assert normal.shape == reference.shape
        cache.display_percentile = 99.999
        brighter, capped = cache.display_image(0, comparison=True)
        assert np.all(brighter >= normal)
        assert np.any(cache.display_image()[0] > reference)
        assert capped >= 0
        assert cache.index is index and cache.neighborhoods is neighborhoods
        assert cache.best_row() == best
        for row in scores:
            assert cache.metrics[row]['nrmse_percent'] == scores[row]['nrmse_percent']
        cache.export(tmp_path)
        np.testing.assert_array_equal(np.load(tmp_path/cache.comparisons[0].name), brighter)
        metadata = json.loads((tmp_path/'reconstruction_settings.json').read_text())
        assert metadata['display_white_point_percentile'] == 99.999
        assert np.load(cache.display_densities[0]).dtype == np.float32
        cache.display_percentile = None
        np.testing.assert_array_equal(cache.display_image(0)[0], np.load(cache.images[0]))
    finally:
        cache.close()


@pytest.mark.parametrize('level,percentile', [(1, 90), (2, 99), (3, 99.9), (9, 99.9999999), ('max', 100)])
def test_log_white_point_conversion_preserves_saved_percentiles(level, percentile):
    from display_white_point import log_white_point_percentile, percentile_log_white_point
    assert log_white_point_percentile(level) == pytest.approx(percentile)
    restored = percentile_log_white_point(percentile)
    assert log_white_point_percentile(restored) == pytest.approx(percentile)


@pytest.mark.parametrize('value', [0, -1, 16, 'nan', 'inf'])
def test_log_white_point_rejects_invalid_values(value):
    from display_white_point import log_white_point_percentile
    with pytest.raises(ValueError):
        log_white_point_percentile(value)


def test_measured_max_caps_no_pixels_even_when_simulation_is_dimmer():
    measured = example()
    result = dict(density=measured, report={}, _display_reference_peaks=np.ones((20, 20))*1e-12)
    apply_to_composite(result, 100)
    assert result['report']['display_white_point']['mode'] == 'measured percentile'
    assert result['report']['display_white_point']['capped_pixels_percent'] == 0
    result.pop('_display_reference_peaks')
    apply_to_composite(result, 99)
    assert result['report']['display_white_point']['capped_pixels_percent'] <= 1
