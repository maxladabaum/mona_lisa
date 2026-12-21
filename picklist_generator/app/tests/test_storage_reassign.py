from collections import Counter
from copy import deepcopy
import json
from unittest.mock import patch

import pytest

import picklist_app
from app_state import destination_wells, record_transfers, clear_plate
from barcode_registry import BarcodeRegistry
from image_encoding import default_barcode_schema
from storage_reassign import reassign_storage
from test_barcode_registry import entry, prepare_rgb
from test_rgb_synthesis import app


def stored_runs(tmp_path, count=240):
    runs = []
    for index, well in enumerate(destination_wells()[:count]):
        record = entry(format(index, '08b'), id=str(index), schema=default_barcode_schema(8))
        record.update(run_name='Run {}'.format(index), destination_plate_name='Destination[1]', destination_wells=[well])
        runs.append(dict(id=str(index), source_run_id=str(index), run_name=record['run_name'],
                         destination_plate_name='Destination[1]', destination_plate_size=384,
                         destination_wells=[well], barcode_record=record,
                         picklist=[{'Destination Plate Name': 'Destination[1]', 'Destination Well': well,
                                    'Source Plate Name': 'Source', 'Source Well': 'A01', 'Transfer Volume': 25}],
                         mixing_recipe=[{'Reagent': 'Water', 'Volume_uL': 10}]))
    state = {'plates': {}}
    record_transfers(state, [row for run in runs for row in run['picklist']])
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    registry.reconcile_storage([r['barcode_record'] for r in runs], save=False)
    return runs, state, registry


def test_240_runs_repack_into_three_96_well_plates_preserving_identities(tmp_path):
    runs, state, registry = stored_runs(tmp_path)
    before = deepcopy((runs, state, registry.state))
    moved, plates, reservations = reassign_storage(runs, {r['id'] for r in runs}, registry, state,
                                                  'Destination[1]', 96)
    assert (runs, state, registry.state) == before
    assert Counter(r['destination_plate_name'] for r in moved) == {
        'Destination[1]': 96, 'Destination[2]': 96, 'Destination[3]': 48}
    expected = [row + '{:02d}'.format(column) for column in range(1, 13) for row in 'ABCDEFGH']
    assert [r['destination_wells'][0] for r in moved] == expected * 2 + expected[:48]
    for old, new in zip(runs, moved):
        for field in ('id', 'source_run_id', 'run_name', 'mixing_recipe'):
            assert old[field] == new[field]
        assert old['barcode_record']['bits'] == new['barcode_record']['bits']
        assert new['barcode_record']['destination_wells'] == new['destination_wells']
        assert new['barcode_record']['destination_plate_name'] == new['destination_plate_name']
        assert new['picklist'][0]['Transfer Volume'] == 25
        assert new['destination_plate_size'] == 96
    assert len(reservations['entries']) == 240
    for plate in plates['plates'].values():
        assert set(plate['wells']) <= set(destination_wells(96))
        assert plate['plate_size'] == 96
        assert all(v['transfer_count'] == 1 and v['volume_nL'] == 25 for v in plate['wells'].values())


def test_partial_move_preserves_other_runs_usage_and_skips_occupied_wells(tmp_path):
    runs, state, registry = stored_runs(tmp_path, 3)
    state['plates']['New[1]'] = {'wells': {'A01': {'transfer_count': 0, 'volume_nL': 0}}}
    state['plates']['Destination[1]']['wells']['A01']['transfer_count'] += 1
    state['plates']['Destination[1]']['wells']['A01']['volume_nL'] += 50
    moved, plates, _ = reassign_storage(runs, {'0'}, registry, state, 'New[1]', 96)
    assert moved[1:] == runs[1:]
    assert moved[0]['destination_wells'] == ['B01']
    assert plates['plates']['Destination[1]']['wells']['A01']['volume_nL'] == 50
    assert plates['plates']['New[1]']['wells']['A01']['transfer_count'] == 0
    with pytest.raises(ValueError, match='different plate size'):
        reassign_storage(runs, {'0'}, registry, state, 'Destination[1]', 96)


def test_reassign_after_plate_clear_restores_reservations(tmp_path):
    runs, state, registry = stored_runs(tmp_path, 2)
    clear_plate(state, 'Destination[1]', runs)
    moved, plates, _ = reassign_storage(runs, {'0', '1'}, registry, state, 'Destination[1]', 96)
    assert not plates['released_storage_reservations']['Destination[1]']
    assert len(plates['plates']['Destination[1]']['wells']) == 2
    assert [r['destination_wells'] for r in moved] == [['A01'], ['B01']]


def test_multiwell_design_stays_together_and_preserves_perwell_transfers(tmp_path):
    runs, state, registry = stored_runs(tmp_path, 2)
    runs[0]['destination_wells'].append('A03')
    runs[0]['picklist'].append(dict(runs[0]['picklist'][0], **{'Destination Well': 'A03', 'Transfer Volume': 50}))
    record_transfers(state, runs[0]['picklist'][1:])
    moved, _, _ = reassign_storage(runs, {'0', '1'}, registry, state, 'New[1]', 96, 'H12')
    assert [r['destination_plate_name'] for r in moved] == ['New[2]', 'New[2]']
    assert moved[0]['destination_wells'] == ['A01', 'B01']
    assert [r['Transfer Volume'] for r in moved[0]['picklist']] == [25, 50]
    assert moved[1]['destination_wells'] == ['C01']


def test_column_order_respects_start_and_occupied_wells_on_following_plates(tmp_path):
    runs, state, registry = stored_runs(tmp_path, 12)
    state['plates']['New[1]'] = {'wells': {'H11': {}}}
    state['plates']['New[2]'] = {'wells': {'B01': {}}}
    moved, _, _ = reassign_storage(runs, {r['id'] for r in runs}, registry, state, 'New[1]', 96, 'G11')
    assert [r['destination_wells'][0] for r in moved] == [
        'G11', 'A12', 'B12', 'C12', 'D12', 'E12', 'F12', 'G12', 'H12', 'A01', 'C01', 'D01']
    assert [r['destination_plate_name'] for r in moved] == ['New[1]'] * 9 + ['New[2]'] * 3


@pytest.mark.parametrize('outcome', ['cancel_dialog', 'cancel_review', 'save_failure', 'save'])
def test_rgb_gui_reassignment_is_transactional_and_exports_current_destinations(app, tmp_path, outcome):
    rgb = prepare_rgb(app, tmp_path)
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._store()
        error.assert_not_called()
    app._select_all_storage(); app._copy_selected_storage()
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    previous_runs = deepcopy(rgb.runs)
    result = None if outcome == 'cancel_dialog' else ('Moved[1]', 96, 'A01')
    real_save = picklist_app.save_json
    failed = False
    def save(path, value):
        nonlocal failed
        if outcome == 'save_failure' and path == picklist_app.STORAGE_STATE_PATH and not failed:
            failed = True
            raise OSError('disk full')
        real_save(path, value)
    with patch('picklist_app.StorageReassignDialog') as dialog, \
         patch('picklist_app.messagebox.askyesno', return_value=outcome != 'cancel_review'), \
         patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.save_json', side_effect=save):
        dialog.return_value.result = result
        app.storage_reassign_button.invoke()
        assert error.call_count == (1 if outcome == 'save_failure' else 0)
    if outcome != 'save':
        assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
        assert rgb.runs == previous_runs
        if outcome == 'save_failure':
            for path, original in zip((picklist_app.STORAGE_STATE_PATH, picklist_app.PLATE_STATE_PATH, app.barcode_guard.registry.path), before):
                assert json.loads(path.read_text()) == json.loads(json.dumps(original))
        return
    assert not rgb.runs and not rgb.snapshot
    assert app.storage_clipboard == app._storage_items()
    assert app._destination_view_size('Moved[1]') == 96
    for old, new in zip(before[0]['items'], app._storage_items()):
        for key in ('image_design', 'image_batch_id', 'mixing_recipe', 'id', 'source_run_id'):
            assert old[key] == new[key]
        assert old['barcode_record']['bits'] == new['barcode_record']['bits']
    output = tmp_path / 'export'; output.mkdir()
    with patch('picklist_app.choose_new_export_directory', return_value=output), \
         patch('picklist_app.messagebox.showinfo'), patch('picklist_app.messagebox.showerror') as error:
        app._generate_combined_storage()
        error.assert_not_called()
    for filename in ('storage_manifest.json', 'image_manifest.json'):
        document = json.loads((output / filename).read_text())
        assert all(r['destination_plate_name'] == 'Moved[1]' and r['destination_plate_size'] == 96 for r in document['runs'])
    templates = json.loads((output / 'alignment_templates/manifest.json').read_text())
    assert all(t['destination_plate_name'] == 'Moved[1]' for t in templates['templates'])
    assert list(tmp_path.glob('reassign_backups/*/STORAGE_STATE_PATH.json'))
