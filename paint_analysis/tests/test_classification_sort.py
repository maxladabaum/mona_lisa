from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paint_analysis_gui import PaintAnalysisApp
from template_sort import TEMPLATE_SORT_FIELDS, order_template_mappings
from test_composite_session import Variable


def selector(field, descending=False):
    mappings = {
        'design_10': dict(code='10', color='Red', x_shift_nm='10', y_shift_nm='-3'),
        'design_2': dict(code='2', color='Blue', x_shift_nm='-2.5', y_shift_nm='20'),
        'design_1': dict(code='', color='', x_shift_nm='', y_shift_nm='nan'),
    }
    return SimpleNamespace(
        origami_classification_sort=Variable(field),
        origami_classification_sort_descending=Variable(descending),
        origami_multi_template_results={name: dict(params={}, picks=SimpleNamespace(
            accepted_mask=np.array(mask))) for name, mask in
            [('design_10', [True, True, False]), ('design_2', [True, False]), ('design_1', [False])]},
        origami_multi_template_counts={'design_10': 2, 'design_2': 1},
        origami_composite_configuration={'mappings': mappings},
        origami_template_result_combo=Mock(), origami_template_result_view=Variable('design_2'))


@pytest.mark.parametrize('field', TEMPLATE_SORT_FIELDS)
@pytest.mark.parametrize('descending', [False, True])
def test_selector_matches_reconstruction_order_and_preserves_selection_and_values(field, descending):
    app = selector(field, descending)
    before = deepcopy(app.origami_composite_configuration)
    names_before = list(app.origami_multi_template_results)
    expected = order_template_mappings(before['mappings'],
        {'design_10': 2, 'design_2': 1, 'design_1': 0}, field, descending)
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_once_with(
        values=('All templates', *expected, 'Unclassified'))
    assert app.origami_template_result_view.get() == 'design_2'
    assert app.origami_composite_configuration == before
    assert list(app.origami_multi_template_results) == names_before


def test_current_reconstruction_edits_override_saved_mapping_and_refresh_when_opened():
    app = selector('X shift')
    live_mappings = deepcopy(app.origami_composite_configuration['mappings'])
    live_mappings['design_10']['x_shift_nm'] = '-50'
    app.origami_composite_window = SimpleNamespace(_closed=False, data_owner=app,
                                                  mapping_values=lambda: live_mappings)
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', 'design_10', 'design_2', 'design_1', 'Unclassified'))
    live_mappings['design_10']['x_shift_nm'] = ''
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', 'design_2', 'design_1', 'design_10', 'Unclassified'))
    app.origami_composite_window.data_owner = object()  # A standalone reconstruction.
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', 'design_2', 'design_10', 'design_1', 'Unclassified'))


@pytest.mark.parametrize('field', ['Code', 'Color', 'X shift', 'Y shift', 'Digital pixels ON'])
def test_manifest_uses_same_mappings_as_reconstruction_without_opening_popup(field):
    from origami_composite import saved_rgb_batch_mapping
    from test_classification_design import design_fixture
    document, grid, params = design_fixture()
    names = ['design_0099_code_001', 'design_0003_code_000', 'unmapped']
    _, _, mappings, _ = saved_rgb_batch_mapping(document, names, grid, params)
    assert len(mappings) == 2
    app = selector(field)
    app.origami_multi_template_results = {name: dict(params={}) for name in names}
    app.origami_composite_configuration = None
    app.origami_image_manifest = document
    expected = order_template_mappings({name: mappings.get(name, {}) for name in names}, {}, field)
    assert PaintAnalysisApp._ordered_origami_classifications(app, app.origami_multi_template_results) == expected


def test_code_can_use_saved_bits_or_exported_template_name_without_manifest():
    app = selector('Code')
    app.origami_composite_configuration = None
    app.origami_multi_template_results = {
        'design_0001_code_010': {'params': {}},
        'design_0002_code_002': {'params': {}},
        'custom': {'params': {'logical_model': {'active_bits': [0, 0, 1]}}},
        'unknown': {'params': {}},
    }
    assert PaintAnalysisApp._ordered_origami_classifications(app, app.origami_multi_template_results) == [
        'custom', 'design_0002_code_002', 'design_0001_code_010', 'unknown']


def test_code_order_is_consistent_between_binary_mappings_and_decimal_template_names():
    app = selector('Code')
    app.origami_multi_template_results = {
        'design_0001_code_010': {'params': {}},
        'mapped': {'params': {}},
    }
    app.origami_composite_configuration = {'mappings': {'mapped': {'code': '001000'}}}
    assert PaintAnalysisApp._ordered_origami_classifications(app, app.origami_multi_template_results) == [
        'mapped', 'design_0001_code_010']


def test_accepted_defaults_to_descending_and_unclassified_selection_is_preserved():
    app = selector('Accepted')
    app.origami_template_result_view.set('Unclassified')
    PaintAnalysisApp._on_origami_classification_sort_selection(app)
    assert app.origami_classification_sort_descending.get()
    assert app.origami_template_result_view.get() == 'Unclassified'
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', 'design_10', 'design_2', 'design_1', 'Unclassified'))
    app.origami_classification_sort.set('Design')
    PaintAnalysisApp._on_origami_classification_sort_selection(app)
    assert not app.origami_classification_sort_descending.get()


@pytest.mark.parametrize('descending', [False, True])
def test_classification_on_count_matches_reconstruction_and_uses_saved_template_bits(descending):
    from origami_composite_ui import mapping_row_order
    app = selector('Digital pixels ON', descending)
    params = {
        'design_10': {'logical_model': {'active_bits': [1, 1, 1]}},
        'design_2': {'digital_pixel_model': {'active_bits': [0, 0, 0]}},
        'design_1': {},
    }
    for name, entry in app.origami_multi_template_results.items():
        entry['params'] = params[name]
    rows = {name: {key: Variable(value) for key, value in row.items()}
            for name, row in app.origami_composite_configuration['mappings'].items()}
    expected = ['design_10', 'design_2', 'design_1'] if descending else ['design_2', 'design_10', 'design_1']
    assert mapping_row_order(rows, {}, 'Digital pixels ON', descending, params) == expected
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    app.origami_template_result_combo.configure.assert_called_with(
        values=('All templates', *expected, 'Unclassified'))
    assert app.origami_template_result_view.get() == 'design_2'


@pytest.mark.parametrize('field', TEMPLATE_SORT_FIELDS)
@pytest.mark.parametrize('descending', [False, True])
def test_histogram_matches_selector_in_overview_and_pages_with_probabilities_attached(field, descending):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    app = selector(field, descending)
    app.origami_multi_template_counts['design_1'] = 0
    probabilities = {'design_10': 2.5, 'design_2': 1.5, 'design_1': .5}
    for name, entry in app.origami_multi_template_results.items():
        entry['params']['classification_raw_template_probabilities'] = [probabilities[name]]
    figure = Figure(figsize=(4, 5))
    app.origami_figure = figure
    app.origami_canvas = FigureCanvasAgg(figure)
    app.origami_toolbar = Mock()
    app._configure_origami_navigation_controls = Mock()
    app.notebook = Mock()
    app.status = Mock()
    app.origami_multi_template_unclassified_count = 3
    app.origami_type_counts_show_all = Variable(True)
    app.origami_type_count_page = Variable(1)
    PaintAnalysisApp._sync_origami_classification_selector_state(app)
    expected = list(app.origami_template_result_combo.configure.call_args.kwargs['values'][1:])
    colors = None
    for show_all in (True, False):
        app.origami_type_counts_show_all.set(show_all)
        # A four-inch figure shows three bars per page; verify the first page
        # and the final Unclassified page use the same global order.
        for page in ([1] if show_all else [1, 2]):
            app.origami_type_count_page.set(page)
            PaintAnalysisApp._plot_origami_type_counts(app)
            axis = figure.axes[0]
            visible = expected if show_all else expected[(page - 1)*3:page*3]
            counts = dict(app.origami_multi_template_counts, Unclassified=3)
            assert [bar.get_height() for bar in axis.patches] == [counts[name] for name in visible]
            positions = {name: i for i, name in enumerate(visible)}
            assert {tuple(point) for point in axis.collections[0].get_offsets()} == {
                (positions[name], probability) for name, probability in probabilities.items() if name in visible}
            if show_all:
                colors = {name: bar.get_facecolor() for name, bar in zip(visible, axis.patches)}
                for i, name in enumerate(expected):
                    assert axis.format_coord(i, 0).startswith(name + ':')
            else:
                assert [label.get_text().replace('\n', '') for label in axis.get_xticklabels()] == visible
                assert [bar.get_facecolor() for bar in axis.patches] == [colors[name] for name in visible]
            assert app.origami_template_result_view.get() == 'design_2'


def test_sort_field_and_direction_redraw_visible_histogram_and_reset_page_only():
    app = selector('Accepted')
    app.origami_plot_option = Variable('Origami type counts')
    app.origami_type_count_page = Variable(8)
    app._plot_origami_type_counts = Mock()
    PaintAnalysisApp._on_origami_classification_sort_selection(app)
    assert app.origami_classification_sort_descending.get()
    assert app.origami_type_count_page.get() == 1
    app._plot_origami_type_counts.assert_called_once_with()
    app.origami_type_count_page.set(3)
    app.origami_classification_sort_descending.set(False)
    PaintAnalysisApp._refresh_origami_classification_sort(app)
    assert app.origami_type_count_page.get() == 1
    assert app._plot_origami_type_counts.call_count == 2
    app.origami_plot_option.set('Aligned density')
    PaintAnalysisApp._refresh_origami_classification_sort(app)
    assert app._plot_origami_type_counts.call_count == 2
    assert app.origami_plot_option.get() == 'Aligned density'
    assert app.origami_template_result_view.get() == 'design_2'
