from types import SimpleNamespace, MethodType
from unittest.mock import Mock

import pytest

from origami_composite_ui import CompositeWindow, mapping_row_order
from template_sort import TEMPLATE_SORT_FIELDS, digital_pixels_on
from test_composite_session import Variable


def rows():
    return {name: {key: Variable(value) for key, value in dict(
                code=code, brightness='0.5', color='Red', x_shift_nm='12.5', y_shift_nm='-7',
                rotation_deg='90', include=True, mirror_x=True, mirror_y=False, fill_percent='25').items()}
            for name, code in [('design_10', 'code_2'), ('design_2', 'code_10'),
                               ('design_1', ''), ('design_3', 'code_1')]}


def test_design_and_code_use_numeric_order_and_keep_unmapped_codes_last():
    values = rows()
    assert mapping_row_order(values, {}, 'Design') == ['design_1', 'design_2', 'design_3', 'design_10']
    assert mapping_row_order(values, {}, 'Code') == ['design_3', 'design_10', 'design_2', 'design_1']
    assert mapping_row_order(values, {}, 'Code', True) == ['design_2', 'design_10', 'design_3', 'design_1']


def test_accepted_counts_are_numeric_with_unanalyzed_rows_last_in_both_directions():
    values = rows()
    counts = dict(design_10=10, design_2=2, design_1=None, design_3=0)
    assert mapping_row_order(values, counts, 'Accepted', True) == ['design_10', 'design_2', 'design_3', 'design_1']
    assert mapping_row_order(values, counts, 'Accepted') == ['design_3', 'design_2', 'design_10', 'design_1']


def test_color_sorts_alphabetically_and_keeps_unassigned_rows_last():
    values = {name: {'color': Variable(color)} for name, color in
              [('red', 'Red'), ('green', ' green '), ('blue', 'Blue'), ('unassigned', '')]}
    assert mapping_row_order(values, {}, 'Color') == ['blue', 'green', 'red', 'unassigned']
    assert mapping_row_order(values, {}, 'Color', True) == ['red', 'green', 'blue', 'unassigned']


@pytest.mark.parametrize('field,key', [('X shift', 'x_shift_nm'), ('Y shift', 'y_shift_nm')])
def test_shifts_sort_numerically_with_unfinished_or_nonfinite_values_last(field, key):
    values = {name: {key: Variable(value)} for name, value in
              [('ten', '10'), ('two', '2'), ('negative', '-2.5'), ('decimal', '2.5'),
               ('blank', ''), ('invalid', '-'), ('nan', 'nan'), ('infinite', 'inf')]}
    missing = ['blank', 'infinite', 'invalid', 'nan']
    assert mapping_row_order(values, {}, field) == ['negative', 'two', 'decimal', 'ten'] + missing
    assert mapping_row_order(values, {}, field, True) == ['ten', 'decimal', 'two', 'negative'] + missing


def test_sorting_rebinds_every_column_and_callback_without_changing_edits_or_reconstruction():
    values = rows()
    result = object()
    window = SimpleNamespace(rows=values, result=result, invalidate=Mock(),
        mapping_accepted_counts={}, mapping_sort=Variable('Code'), mapping_sort_descending=Variable(False),
        mapping_row_slots=[{column: Mock() for column in range(12)} for _ in values],
        table_canvas=Mock(), apply_code=Mock())
    order_before = list(values)
    code_before = values['design_10']['code']
    CompositeWindow.sort_mapping_rows(window)
    for cells, name in zip(window.mapping_row_slots, ['design_3', 'design_10', 'design_2', 'design_1']):
        cells[1].configure.assert_called_once_with(text=name)
        for column, key in {2: 'code', 3: 'color', 4: 'x_shift_nm', 5: 'y_shift_nm',
                            6: 'rotation_deg', 9: 'brightness', 10: 'fill_percent'}.items():
            cells[column].configure.assert_called_once_with(textvariable=values[name][key])
        for column, key in {0: 'include', 7: 'mirror_x', 8: 'mirror_y'}.items():
            cells[column].configure.assert_called_once_with(variable=values[name][key])
        callbacks = {call.args[0]: call.args[1] for call in cells[2].bind.call_args_list}
        callbacks['<<ComboboxSelected>>'](None)
        window.apply_code.assert_called_with(name)
        callbacks['<FocusOut>'](None)
        window.apply_code.assert_called_with(name, only_if_new=True)
        assert window.row_widgets[name] is cells[3]
        for widget in cells.values():
            widget.grid_configure.assert_not_called()
            widget.destroy.assert_not_called()
    assert list(values) == order_before
    assert values['design_10']['code'] is code_before
    assert all(row['brightness'].get() == '0.5' for row in values.values())
    assert window.result is result
    window.invalidate.assert_not_called()


def test_real_tk_controls_preserve_all_mapping_fields_through_repeated_sorts():
    import tkinter as tk
    from tkinter import ttk
    import numpy as np
    previous_root = tk._default_root
    root = tk.Tk()
    root.withdraw()
    try:
        results = {f'design_{i}': dict(params={'logical_model': {'active_bits': [1] * i + [0]}},
                                     picks=SimpleNamespace(accepted_mask=np.ones(i, bool)))
                   for i in range(12)}
        window = SimpleNamespace(data_owner=SimpleNamespace(origami_multi_template_results=results,
                                                            origami_custom_templates=[]),
            first_params=lambda: {}, source_scope=tk.StringVar(root), reconstruction_owner=None,
            rows={}, row_widgets={}, codebook={}, table=ttk.Frame(root), table_canvas=tk.Canvas(root),
            mapping_sort=tk.StringVar(root, value='Design'), mapping_sort_descending=tk.BooleanVar(root),
            invalidate=Mock(), scroll_mapping_table=Mock(), apply_code=Mock())
        for method in ('refresh_templates', 'sync_on_threshold', 'mapping_values', 'sort_mapping_rows', 'change_mapping_sort'):
            setattr(window, method, MethodType(getattr(CompositeWindow, method), window))
        window.refresh_templates()
        for i, values in enumerate(window.rows.values()):
            for key, value in dict(code=f'code_{12-i}', color=('Red', 'Green', 'Blue')[i % 3],
                x_shift_nm=str(i * 10.5), y_shift_nm=str(-i * 3), rotation_deg=str(90 * (i % 4)),
                brightness=str(.5 + i / 10), fill_percent=str(i), include=bool(i % 2),
                mirror_x=bool(i % 3), mirror_y=bool(i % 4)).items():
                values[key].set(value)
        expected = window.mapping_values()
        for field in TEMPLATE_SORT_FIELDS * 2:
            window.mapping_sort.set(field)
            for descending in (False, True):
                window.mapping_sort_descending.set(descending)
                window.sort_mapping_rows()
                root.update_idletasks()
                assert window.mapping_values() == expected
                if field == 'Digital pixels ON':
                    assert [cells[1].cget('text') for cells in window.mapping_row_slots] == [
                        f'design_{i}' for i in sorted(range(12), reverse=descending)]
                for cells in window.mapping_row_slots:
                    name = cells[1].cget('text')
                    assert cells[11].cget('text') == str(window.mapping_accepted_counts[name])
                    for column, key in {2: 'code', 3: 'color', 4: 'x_shift_nm', 5: 'y_shift_nm',
                                        6: 'rotation_deg', 9: 'brightness', 10: 'fill_percent'}.items():
                        assert cells[column].get() == expected[name][key], (field, name, key)
                    for column, key in {0: 'include', 7: 'mirror_x', 8: 'mirror_y'}.items():
                        assert root.getboolean(root.getvar(cells[column].cget('variable'))) == expected[name][key]
        window.refresh_templates()
        assert window.mapping_values() == expected
    finally:
        root.destroy()
        tk._default_root = previous_root


def test_selecting_accepted_defaults_to_highest_first():
    window = SimpleNamespace(mapping_sort=Variable('Accepted'), mapping_sort_descending=Variable(False),
                             sort_mapping_rows=Mock())
    CompositeWindow.change_mapping_sort(window)
    assert window.mapping_sort_descending.get()
    window.mapping_sort.set('Design')
    CompositeWindow.change_mapping_sort(window)
    assert not window.mapping_sort_descending.get()


def test_on_count_counts_logical_pixels_once_and_excludes_permanent_fiducials():
    params = {'logical_model': {'active_bits': [1, 0, 1],
              'bit_physical_cells': [[0, 1], [2, 3], [4, 5]], 'alignment_cells': [6, 7, 8]}}
    assert digital_pixels_on('design_0001_code_007', params, '111') == 2
    assert digital_pixels_on('zero', {'digital_pixel_model': {'active_bits': [0, 0]}}) == 0
    assert digital_pixels_on('design_0001_code_010', {}) == 2  # decimal 10 is binary 1010
    assert digital_pixels_on('custom', {}, '001011') == 3
    assert digital_pixels_on('custom', {}, 'code_10') is None
    assert digital_pixels_on('custom', {'logical_model': {'active_bits': [1, 2]}}, '11') is None


@pytest.mark.parametrize('descending', [False, True])
def test_on_count_orders_zero_ties_and_missing_without_changing_mapping_values(descending):
    values = {name: {'code': Variable(code)} for name, code in
              [('three', '1011'), ('zero', '0000'), ('two_10', '0101'),
               ('two_2', '1100'), ('unknown', '')]}
    expected = (['three', 'two_2', 'two_10', 'zero', 'unknown'] if descending else
                ['zero', 'two_2', 'two_10', 'three', 'unknown'])
    assert mapping_row_order(values, {}, 'Digital pixels ON', descending) == expected
