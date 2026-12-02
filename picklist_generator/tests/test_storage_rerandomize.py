from copy import deepcopy
import json
from unittest.mock import Mock, patch

import pytest

import picklist_app
from barcode_registry import storage_records
from image_encoding import default_barcode_schema
from storage_rerandomize import rerandomize_storage
from test_rgb_synthesis import app
from test_automatic_barcodes import assert_binary_transfers
from test_barcode_comments import assert_saved_roles
from test_barcode_registry import entry


def stored_eight_bit_runs(app, count=3):
    guard = app.barcode_guard
    guard.apply_schema(default_barcode_schema(8), 8)
    guard.enabled.set(True)
    guard.auto_assign.set(True)
    app.manual_final_volume.set('400')
    app.max_volume.set('1000')
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    view.desired_concentration_nm.set('50')
    view.variables['U-Apt_H09-03_R1'].set(True)
    view.site_fractions['U-Apt_H09-03_R1'] = .5
    view.variables['D-Biotin_H01-01'].set(True)
    with patch('barcode_registry.random.shuffle', new=lambda values: None):
        for n in range(count):
            with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Run {}'.format(n)):
                app.generate(Mock(), Mock())
                app._add_latest_to_storage()
                error.assert_not_called()
    return app._storage_items()


def test_selected_old_codes_return_to_full_pool_and_saved_designs_match(app):
    original = stored_eight_bit_runs(app)
    reserved = entry('11111111', id='external', schema=original[0]['barcode_record']['schema'],
                     experiment=original[0]['barcode_record']['experiment'])
    app.barcode_guard.registry.reserve([reserved])
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    selected = {run['id'] for run in original[:2]}
    # Explicitly swap the two selected codes; the third remains protected.
    def order(values):
        values[:] = [2, 255, 1, 0, *range(3, 255)]
    updates = []
    with patch('barcode_registry.random.shuffle', side_effect=order):
        items, plates, registry = rerandomize_storage(original, selected, app.barcode_guard.registry, app.plate_state,
                                                      progress=lambda completed, text: updates.append((completed, text)))
    assert updates[0][0] == 0
    assert updates[-1][0] == len(selected)
    assert [n for n, _ in updates] == sorted(n for n, _ in updates)
    assert any('Run 1' in text for _, text in updates)
    assert [run['barcode_record']['bits'] for run in items] == ['00000001', '00000000', '00000010']
    assert items[2] == original[2]
    assert len(registry['entries']) == len(before[2]['entries'])
    assert registry['events'][-1]['action'] == 'rerandomize_storage'
    for old, new in zip(original[:2], items[:2]):
        assert old['id'] == new['id']
        assert old['run_name'] == new['run_name']
        assert old['destination_wells'] == new['destination_wells']
        assert_binary_transfers(new)
        assert_saved_roles(new)
        sites = {s['name']: s for s in new['replacement_plan']['sites']}
        assert sites['U-Apt_H09-03_R1']['fraction'] == .5
        assert sites['D-Biotin_H01-01']['fraction'] == 1
    for plate, state in plates['plates'].items():
        expected = sum(row['Transfer Volume'] for run in items for row in run['picklist'] if row['Destination Plate Name'] == plate)
        assert sum(w['volume_nL'] for w in state['wells'].values()) == expected
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before


def test_save_failure_rolls_back_all_state_files(app):
    stored_eight_bit_runs(app, 1)
    app._select_all_storage()
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    real_save = picklist_app.save_json
    failed = False
    def fail_storage_once(path, value):
        nonlocal failed
        if path == picklist_app.STORAGE_STATE_PATH and not failed:
            failed = True
            raise OSError('disk full')
        real_save(path, value)
    with patch('picklist_app.messagebox.askyesno', return_value=True), \
         patch('picklist_app.save_json', side_effect=fail_storage_once), \
         patch('picklist_app.messagebox.showerror') as error:
        app._rerandomize_storage_barcodes()
        error.assert_called_once()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    for path, value in zip((picklist_app.STORAGE_STATE_PATH, picklist_app.PLATE_STATE_PATH, app.barcode_guard.registry.path), before):
        assert json.loads(path.read_text()) == json.loads(json.dumps(value))


def test_button_saves_backups_updates_clipboard_and_repeat_does_not_consume_codes(app):
    original = deepcopy(stored_eight_bit_runs(app, 2))
    app._select_all_storage()
    app._copy_selected_storage()
    for _ in range(2):
        with patch('picklist_app.messagebox.askyesno', return_value=True), patch('picklist_app.messagebox.showerror') as error:
            app.storage_rerandomize_button.invoke()
            error.assert_not_called()
        assert len(app.barcode_guard.registry.entries) == 2
        assert len({r['bits'] for r in storage_records(app._storage_items())}) == 2
        assert app.storage_clipboard == app._storage_items()
        assert not app._rerandomizing_barcodes
        assert str(app.storage_rerandomize_button['state']) == 'normal'
    saved = json.loads(picklist_app.STORAGE_STATE_PATH.read_text())
    assert [r['barcode_record']['bits'] for r in saved['items']] == [r['barcode_record']['bits'] for r in app._storage_items()]
    backups = list(picklist_app.STORAGE_STATE_PATH.parent.glob('rerandomize_backups/*/' + picklist_app.STORAGE_STATE_PATH.name))
    assert len(backups) == 2
    assert any(json.loads(p.read_text())['items'] == json.loads(json.dumps(original)) for p in backups)


def test_cancel_and_insufficient_existing_wells_are_atomic(app):
    runs = stored_eight_bit_runs(app, 1)
    app._select_all_storage()
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    with patch('picklist_app.messagebox.askyesno', return_value=False), patch('picklist_app.messagebox.showerror') as error:
        app._rerandomize_storage_barcodes()
        error.assert_not_called()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    assert not app._rerandomizing_barcodes
    limited = deepcopy(runs)
    limited[0]['replacement_plan']['max_destination_volume_ul'] = sum(r['Transfer Volume'] for r in runs[0]['picklist']) / 1000 + .1
    with patch('barcode_registry.random.shuffle', side_effect=lambda values: values.reverse()):
        with pytest.raises(ValueError, match='existing wells'):
            rerandomize_storage(limited, {limited[0]['id']}, app.barcode_guard.registry, app.plate_state)
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
