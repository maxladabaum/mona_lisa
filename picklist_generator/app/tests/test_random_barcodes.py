from copy import deepcopy
from unittest.mock import Mock, patch

from test_rgb_synthesis import app
from test_automatic_barcodes import code, schema_four, manual_run, assert_binary_transfers
from test_storage_copy import paste
from test_barcode_registry import store_record


def test_automatic_and_pasted_assignments_follow_random_permutation(app):
    with patch('barcode_registry.random.shuffle', side_effect=lambda values: values.reverse()) as shuffle:
        source = manual_run(app, automatic_assignment=True)
        assert source['barcode_record']['bits'] == '1111'
        app._copy_selected_storage()
        paste(app, ('Random copies', 96, 'A01'))
        paste(app, ('Random copies', 96, 'A01'))
        assert [run['barcode_record']['bits'] for run in app._storage_items()] == ['1111', '1110', '1101']
        assert shuffle.call_count == 3
    for run in app._storage_items():
        assert_binary_transfers(run)


def test_repeated_clicks_shuffle_available_codes_without_reserving_previews(app):
    guard = app.barcode_guard
    guard.apply_schema(schema_four(), 4)
    stored = code('1111', identity='stored', experiment='Other pool', schema=schema_four())
    app.storage_state['items'].append(dict(id='stored', barcode_record=stored))
    store_record(app, code('1110', identity='reserved', experiment=guard.experiment.get(), schema=schema_four()))
    guard.sync_storage()
    before = deepcopy((app.storage_state, guard.registry.state))
    view = next(v for v in app.set_views if v.title == guard.source.get())
    view.variables['U-Apt_H09-03_R1'].set(True)
    # Control the permutation to prove selection uses shuffled, not ascending, codes.
    with patch('barcode_registry.random.shuffle', side_effect=lambda values: values.reverse()) as shuffle, \
         patch('barcode_guard_view.messagebox.showerror') as error:
        results = []
        for _ in range(3):
            guard.select_unused()
            results.append(guard.check_manual()['bits'])
        assert results == ['1101', '1100', '1101']
        assert shuffle.call_count == 3
        error.assert_not_called()
    assert view.variables['U-Apt_H09-03_R1'].get()
    assert (app.storage_state, guard.registry.state) == before


def test_random_choice_is_preserved_during_automatic_preparation(app):
    guard = app.barcode_guard
    guard.apply_schema(schema_four(), 4)
    guard.auto_assign.set(True)
    with patch('barcode_registry.random.shuffle', side_effect=lambda values: values.reverse()):
        guard.select_unused()
    chosen = guard.check_manual()['bits']
    assert chosen == '1111'
    app.destination_wells.set('A01,A02,A03,A04')
    with patch('picklist_app.messagebox.showerror') as error, \
         patch('picklist_app.simpledialog.askstring', return_value='Random barcode'):
        app._make_picklist()
        app.generate(Mock(), Mock())
        assert app.last_barcode_record['bits'] == chosen
        app._add_latest_to_storage()
        app.generate(Mock(), Mock())
        assert app.last_barcode_record['bits'] != chosen
        error.assert_not_called()


def test_only_remaining_current_code_reports_no_alternative_without_changes(app):
    guard = app.barcode_guard
    guard.apply_schema(schema_four(), 4)
    for n in range(1, 16):
        store_record(app, code(format(n, '04b'), identity=str(n), experiment=guard.experiment.get(), schema=schema_four()))
    guard.assign_unique()
    assert guard.check_manual()['bits'] == '0000'
    before = deepcopy((guard.fractions(), guard.registry.state))
    with patch('barcode_guard_view.messagebox.showerror') as error:
        guard.select_unused()
        error.assert_called_once()
        assert 'No different unused barcode' in error.call_args.args[1]
    assert (guard.fractions(), guard.registry.state) == before
