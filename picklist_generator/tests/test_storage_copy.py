"""Storage copies retain synthesis data and acquire independent well reservations."""
from copy import deepcopy
import csv
import json
from unittest.mock import patch

import pytest

import picklist_app
from app_state import destination_wells, occupied_destination_wells, save_json
from barcode_registry import BarcodeRegistry
from destination_assignment import automatic_destination_wells, assignment_slots, export_plate_picklists
from storage_copy import copy_storage_runs
from test_barcode_registry import prepare_rgb
from test_rgb_synthesis import app


def sample(name='Sample', wells=('A01', 'A02')):
    return dict(id=name, source_run_id=name+'-source', run_name=name, destination_plate_name='Plate',
                destination_plate_size=96, destination_wells=list(wells), created_utc='2026-12-01T00:00:00Z',
                source_picklist_path='original.csv', source_recipe_path='recipe.csv',
                selection_panels=[{'selected': ['site']}], design_names=['site'],
                picklist=[{'Source Plate Name': 'Source[1]', 'Source Plate Type': '384PP_AQ_BP',
                           'Source Well': 'P24', 'Sample Comments': 'ACGT', 'Transfer Volume': 25 + i * 25,
                           'Destination Plate Name': 'Plate', 'Destination Well': well,
                           'function': 'body', 'site_location': ['H01', '01']} for i, well in enumerate(wells)],
                mixing_recipe=[{'Reagent': 'Staple mix', 'Volume_uL': 0.075}, {'Reagent': 'Water', 'Volume_uL': 99.925}])


def load_samples(app, runs):
    # Synthetic fixtures here exercise allocation/persistence only. Actual barcode
    # transfers are covered with real synthesis inputs in the RGB and assignment tests.
    app.barcode_guard.assign_storage_codes = lambda copies, _size: copies
    app.storage_state['items'] = deepcopy(runs)
    save_json(picklist_app.STORAGE_STATE_PATH, app.storage_state)
    app._refresh_storage_tree()
    app._select_all_storage()
    app._copy_selected_storage()


def automatic(parent, runs, plate, used, start, size):
    return automatic_destination_wells(len(assignment_slots(runs)), used, start, size)


def paste(app, destination=('Plate', 96, 'A01'), chooser=automatic):
    with patch('picklist_app.StoragePasteDialog') as dialog, \
         patch('picklist_app.choose_destination_wells', side_effect=chooser), \
         patch('picklist_app.messagebox.showerror') as error:
        result = (*destination, None) if destination is not None and len(destination) == 3 else destination
        dialog.return_value.result = (*result, '', '') if result is not None and len(result) == 4 else result
        app._paste_storage()
        error.assert_not_called()


def test_copies_have_new_identity_without_changing_designs():
    originals = [sample()]
    before = deepcopy(originals)
    copies = copy_storage_runs(originals, ['Sample (copy)'])
    copied = copies[0]
    assert originals == before
    assert copied['run_name'] == 'Sample (copy 2)'
    assert copied['id'] != originals[0]['id']
    assert copied['source_run_id'] != originals[0]['source_run_id']
    assert copied['copied_from_run_id'] == originals[0]['id']
    assert copied['source_picklist_path'] == copied['source_recipe_path'] == ''
    for field in ('picklist', 'mixing_recipe', 'selection_panels', 'design_names'):
        assert copied[field] == originals[0][field]
        assert copied[field] is not originals[0][field]


def test_paste_skips_usage_and_reservations_and_repeated_pastes_persist(app, tmp_path):
    originals = [sample(), sample('Second', ('A03',))]
    load_samples(app, originals)
    app.plate_state = {'plates': {'Plate': {'wells': {'A04': {'transfer_count': 1, 'volume_nL': 25}}}}}
    paste(app)
    first = deepcopy(app._storage_items()[2:])
    assert [run['destination_wells'] for run in first] == [['A05', 'A06'], ['A07']]
    assert app._storage_items()[:2] == originals
    for original, copied in zip(originals, first):
        assert original['mixing_recipe'] == copied['mixing_recipe']
        mapping = dict(zip(original['destination_wells'], copied['destination_wells']))
        assert copied['picklist'] == [dict(row, **{'Destination Well': mapping[row['Destination Well']]}) for row in original['picklist']]
    assert set(app.storage_tree.selection()) == {run['id'] for run in first}
    paste(app)
    assert [run['destination_wells'] for run in app._storage_items()[4:]] == [['A08', 'A09'], ['A10']]
    assert len({run['id'] for run in app._storage_items()}) == 6
    assert app._storage_items()[4]['run_name'] == 'Sample (copy 2)'
    assert 'A10' in occupied_destination_wells(app.plate_state, 'Plate', app._storage_items())
    reloaded = picklist_app.PicklistApp()
    reloaded.withdraw()
    try:
        assert reloaded._storage_items() == app._storage_items()
        exports = export_plate_picklists(tmp_path, reloaded._storage_items())
        with (tmp_path / exports[0]['picklist']).open() as handle:
            rows = list(csv.DictReader(handle))
        assert {row['Destination Well'] for row in rows} == set(destination_wells(96)[:3] + destination_wells(96)[4:10])
    finally:
        reloaded.destroy()


@pytest.mark.parametrize('size,last_well', [(96, 'H12'), (384, 'P24')])
def test_paste_rolls_over_without_splitting_a_design(app, size, last_well):
    load_samples(app, [sample()])
    paste(app, ('New[1]', size, last_well))
    copied = app._storage_items()[-1]
    assert copied['destination_plate_name'] == 'New[2]'
    assert copied['destination_plate_size'] == size
    assert copied['destination_wells'] == ['A01', 'A02']
    assert {row['Destination Plate Name'] for row in copied['picklist']} == {'New[2]'}


def test_manual_well_choice_and_cancellation_do_not_change_originals(app):
    load_samples(app, [sample()])
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    paste(app, destination=None)
    paste(app, chooser=lambda *args: None)
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    paste(app, chooser=lambda *args: ['H12', 'B03'])
    assert app._storage_items()[-1]['destination_wells'] == ['H12', 'B03']
    assert app._storage_items()[0] == before[0]['items'][0]


def test_removed_source_still_gets_different_wells_and_clipboard_is_a_snapshot(app):
    load_samples(app, [sample()])
    app._storage_items()[0]['mixing_recipe'][0]['Volume_uL'] = 999
    app.storage_state['items'] = []
    paste(app)
    copied = app._storage_items()[0]
    assert copied['destination_wells'] == ['A03', 'A04']
    assert copied['mixing_recipe'][0]['Volume_uL'] == 0.075


def test_cancelling_second_plate_keeps_entire_paste_uncommitted(app):
    load_samples(app, [sample('First', ('A01',)), sample('Second', ('A02',))])
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    choices = iter([['H12'], None])
    paste(app, ('New[1]', 96, 'H12'), chooser=lambda *args: next(choices))
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before


def test_write_failure_restores_storage_plate_and_registry(app):
    load_samples(app, [sample()])
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    original_save = picklist_app.save_json
    failed = False
    def fail_once(path, data):
        nonlocal failed
        if path == picklist_app.STORAGE_STATE_PATH and not failed:
            failed = True
            raise OSError('write failure')
        return original_save(path, data)
    with patch('picklist_app.StoragePasteDialog') as dialog, \
         patch('picklist_app.choose_destination_wells', side_effect=automatic), \
         patch('picklist_app.save_json', side_effect=fail_once), \
         patch('picklist_app.messagebox.showerror') as error:
        dialog.return_value.result = ('Plate', 96, 'A01', None, '', '')
        app._paste_storage()
        error.assert_called_once()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    assert json.loads(picklist_app.STORAGE_STATE_PATH.read_text()) == before[0]
    assert json.loads(picklist_app.PLATE_STATE_PATH.read_text()) == before[1]


def test_rgb_copies_get_new_barcodes_and_keep_original_registry_locations(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    rgb._store()
    originals = deepcopy(app._storage_items())
    records = deepcopy(app.barcode_guard.registry.entries)
    app._select_all_storage()
    app._copy_selected_storage()
    paste(app, ('Replicates', 96, 'B01'))
    assert app._storage_items()[:3] == originals
    assert app.barcode_guard.registry.entries[:3] == records
    assert len(app.barcode_guard.registry.entries) == 6
    for source, copied in zip(originals, app._storage_items()[3:]):
        assert copied['image_design']['image_sites'] == source['image_design']['image_sites']
        assert copied['image_design']['bits'] != source['image_design']['bits']
        assert 'replicate_of' not in copied['barcode_record']
        assert copied['barcode_record']['destination_plate_name'] == 'Replicates'
        assert copied['barcode_record']['destination_wells'] == copied['destination_wells']
    # A copy of a copy also receives a fresh code, reservation and location.
    app._copy_selected_storage()
    paste(app, ('Replicates', 96, 'B01'))
    assert len(app.barcode_guard.registry.entries) == 9
    assert len({r['bits'] for r in app.barcode_guard.registry.entries}) == 9
    assert len({run['source_run_id'] for run in app._storage_items()}) == 9
    unrelated = deepcopy(records[0]); unrelated['id'] = 'unrelated'
    with pytest.raises(ValueError, match='Already used'):
        app.barcode_guard.registry.check(unrelated)
    reloaded = BarcodeRegistry(app.barcode_guard.registry.path)
    for candidate in reloaded.entries:
        reloaded.check(candidate)
    imported = BarcodeRegistry(tmp_path / 'imported_registry.json')
    imported.import_payload(reloaded.state, 'Imported pool')
    for candidate in imported.entries:
        imported.check(candidate)


def test_copy_shortcut_and_paste_destination_dialog(app):
    load_samples(app, [sample()])
    app.storage_clipboard = []
    app.storage_tree.event_generate('<<Copy>>')
    assert len(app.storage_clipboard) == 1
    errors = []
    def interact():
        try:
            dialog = next(w for w in app.winfo_children() if isinstance(w, picklist_app.StoragePasteDialog))
            dialog.plate.set('Chosen plate')
            dialog.size.set('96')
            dialog.start.set('b3')
            dialog.name_prefix.set('Batch 2 - ')
            dialog.name_suffix.set(' - 50nM')
            assert dialog.name_preview.get() == 'Copied name: Batch 2 - Sample - 50nM'
            dialog.ok()
        except BaseException as exc:
            errors.append(exc)
            for widget in app.winfo_children():
                if isinstance(widget, picklist_app.StoragePasteDialog):
                    widget.cancel()
    app.after(100, interact)
    with patch('picklist_app.choose_destination_wells', side_effect=automatic), \
         patch('picklist_app.messagebox.showerror') as error:
        app.storage_tree.event_generate('<<Paste>>')
        error.assert_not_called()
    assert not errors
    assert app._storage_items()[-1]['destination_plate_name'] == 'Chosen plate'
    assert app._storage_items()[-1]['run_name'] == 'Batch 2 - Sample - 50nM'
    assert app._storage_items()[-1]['destination_wells'] == ['B03', 'B04']
