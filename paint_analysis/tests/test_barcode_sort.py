from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from classification_design import (BARCODE_SORT_OPTIONS, DesignManifest,
                                   barcode_spacing, order_barcodes)
from paint_analysis_gui import PaintAnalysisApp


def physical_entry(bits):
    # Two sites encode each bit. Bit 1 and bit 3 are physically adjacent even
    # though bit 1 and bit 2 are consecutive in the binary string.
    grid = np.array([[0, -1], [0, 1], [30, -1], [30, 1], [5, -1], [5, 1]], float)
    model = dict(active_bits=bits, physical_shape=(2, 3),
                 bit_physical_cells=((0, 1), (2, 3), (4, 5)),
                 bit_cells=((0,), (2,), (4,)), alignment_cells=(2, 3))
    return dict(picks=SimpleNamespace(template_points_nm=grid), params={'logical_model': model})


def test_distance_is_physical_bit_centroids_and_excludes_fiducials():
    entry = physical_entry([1, 0, 1])
    metric = barcode_spacing('close', entry['picks'].template_points_nm, entry['params'])
    assert metric == (2, 5.)
    entry['params']['logical_model']['active_bits'] = [1, 1, 0]
    assert barcode_spacing('far', entry['picks'].template_points_nm, entry['params']) == (2, 30.)
    entry['params']['logical_model']['active_bits'] = [1, 1, 1]
    assert barcode_spacing('three', entry['picks'].template_points_nm, entry['params']) == (3, 20.)
    reflected = -entry['picks'].template_points_nm + [100, 200]
    assert barcode_spacing('three', reflected, entry['params']) == (3, 20.)


@pytest.mark.parametrize('bits', [[0, 0, 0], [1, 0, 0]])
def test_zero_and_single_bit_spacing_is_undefined(bits):
    entry = physical_entry(bits)
    assert barcode_spacing('few', entry['picks'].template_points_nm, entry['params']) == (sum(bits), None)


def test_ordering_modes_unknowns_ties_and_manual_order():
    names = ['far', 'three', 'unknown', 'single', 'close', 'tie', 'zero', 'Unclassified']
    metrics = dict(far=(2, 30.), three=(3, 20.), single=(1, None),
                   close=(2, 5.), tie=(2, 5. + 1e-13), zero=(0, None))
    manual = ['tie', 'Unclassified', 'removed']
    assert order_barcodes(names, metrics, BARCODE_SORT_OPTIONS[1], manual) == [
        'tie', 'close', 'three', 'far', 'zero', 'single', 'unknown', 'Unclassified']
    assert order_barcodes(names, metrics, BARCODE_SORT_OPTIONS[2], manual) == [
        'zero', 'single', 'tie', 'close', 'far', 'three', 'unknown', 'Unclassified']
    assert order_barcodes(names, metrics, BARCODE_SORT_OPTIONS[0], manual) == [
        'tie', 'Unclassified', 'far', 'three', 'unknown', 'single', 'close', 'zero']


def test_manifest_fallback_and_mismatched_saved_bits():
    from test_classification_design import design_fixture
    document, grid, params = design_fixture()
    design = document['designs'][0]
    design['bits'] = [1, 1]
    document['designs'] = [design]
    manifest = DesignManifest(document)
    assert barcode_spacing(design['name'], None, {}, manifest) == pytest.approx((2, 30.6))
    with pytest.raises(ValueError, match='saved classification bits'):
        barcode_spacing(design['name'], None, {'logical_model': {'active_bits': [0, 1]}}, manifest)


def test_bad_geometry_is_unavailable_instead_of_sorted_using_binary_code():
    entry = physical_entry([1, 0, 1])
    entry['params']['logical_model']['bit_physical_cells'] = ((0, 1), (2, 3), (99,))
    app = SimpleNamespace(origami_barcode_sort=Mock(get=lambda: BARCODE_SORT_OPTIONS[1]),
                          origami_multi_template_results={'design_0001_code_005': entry})
    assert PaintAnalysisApp._origami_barcode_metrics(app) == {'design_0001_code_005': None}


def test_partial_alignment_grid_rebuilds_physical_lattice_with_central_gap():
    # Some aligners retain only the illuminated sites, not the full lattice.
    # Physical bit indices must index the rebuilt lattice, including offsets.
    params = dict(spacing_x_nm=10., spacing_y_nm=5., logical_model=dict(
        physical_shape=(2, 4), active_bits=(1, 1),
        column_offsets_nm=(0., 0., 7., 7.),
        bit_physical_cells=((1, 5), (2, 6))))
    app = SimpleNamespace(origami_barcode_sort=Mock(get=lambda: BARCODE_SORT_OPTIONS[1]),
        origami_multi_template_results={'gap': dict(params=params,
            picks=SimpleNamespace(template_points_nm=np.zeros((4, 2))))})
    assert PaintAnalysisApp._origami_barcode_metrics(app) == {'gap': (2, 17.)}


def test_sorting_keeps_counts_probabilities_and_selector_names_together():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(10, 7))
    entries = {'far': physical_entry([1, 1, 0]), 'close': physical_entry([1, 0, 1])}
    entries['far']['params']['classification_raw_template_probabilities'] = [12.]
    entries['close']['params']['classification_raw_template_probabilities'] = [9.]
    app = SimpleNamespace(origami_multi_template_results=entries,
        origami_multi_template_counts={'far': 12, 'close': 7},
        origami_multi_template_unclassified_count=3,
        origami_barcode_sort=Mock(get=lambda: BARCODE_SORT_OPTIONS[1]),
        origami_template_result_combo=Mock(), origami_template_result_view=Mock(get=lambda: 'far'),
        origami_figure=figure, origami_canvas=FigureCanvasAgg(figure), origami_toolbar=Mock(),
        _configure_origami_navigation_controls=Mock(), notebook=Mock(), status=Mock())
    PaintAnalysisApp._plot_origami_type_counts(app)
    app.origami_canvas.draw()
    axis = figure.axes[0]
    assert [bar.get_height() for bar in axis.patches] == [7, 12, 3]
    assert [t.get_text() for t in axis.get_xticklabels()] == [
        'close\n2 ON\n5.0 nm mean', 'far\n2 ON\n30.0 nm mean', 'Unclassified']
    np.testing.assert_allclose(axis.collections[0].get_offsets(), [[1, 12], [0, 9]])
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', 'close', 'far', 'Unclassified'))
    app.origami_template_result_view.set.assert_not_called()
    assert list(entries) == ['far', 'close']  # The underlying results are untouched.


def test_sort_updates_gallery_resets_pages_and_round_trips(tmp_path):
    import tkinter as tk
    from test_classification_design import app_with_manifest
    from analysis_session import save_analysis_session, load_analysis_session
    from test_analysis_session import fixture
    old_root = tk._default_root
    try:
        live = app_with_manifest()
        # This fixture has zero ON bits in Red and one in Green. They follow
        # the explicit N/A policy regardless of their previous manual order.
        live.origami_type_count_order = ['Green', 'Red']
        live.origami_barcode_sort.set(BARCODE_SORT_OPTIONS[1])
        live.origami_template_result_view.set('All templates')
        live.origami_density_page.set(9)
        live.origami_type_count_page.set(8)
        live._on_origami_barcode_sort_selection()
        assert live.origami_density_page.get() == live.origami_type_count_page.get() == 1
        titles = [a.get_title() for a in live.origami_figure.axes]
        assert titles[0].startswith('Red\n')
        assert '0 ON · spacing N/A' in titles[0]
        assert any(t.startswith('Green\n') and '1 ON · spacing N/A' in t for t in titles)
        path = tmp_path / 'sorted.paintanalysis'
        live.origami_classification_sort.set('Accepted')
        live.origami_classification_sort_descending.set(True)
        save_analysis_session(path, live._capture_origami_analysis())
        payload = load_analysis_session(path, live._analysis_record_types())
        live.origami_barcode_sort.set(BARCODE_SORT_OPTIONS[0])
        live._install_origami_analysis(payload, render=False)
        assert live.origami_barcode_sort.get() == BARCODE_SORT_OPTIONS[1]
        assert live.origami_classification_sort.get() == 'Accepted'
        assert live.origami_classification_sort_descending.get()
        live._install_origami_analysis(fixture(), render=False)
        assert live.origami_barcode_sort.get() == BARCODE_SORT_OPTIONS[0]
        assert live.origami_classification_sort.get() == 'Barcode order'
        assert not live.origami_classification_sort_descending.get()
    finally:
        tk._default_root = old_root
