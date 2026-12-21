from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from barcode_registry import BarcodeRegistry, storage_records
from image_encoding import default_barcode_schema
from test_barcode_registry import entry, prepare_rgb
from test_rgb_synthesis import app


def test_reconciliation_releases_every_absent_identity_and_restores_stored_records(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    kept = entry('000001', 'kept')
    old_same_code = entry('000001', 'obsolete')
    other_pool = entry('000010', 'other', experiment='other pool')
    registry.reserve([old_same_code, other_pool])
    changes = registry.reconcile_storage([kept])
    assert changes == dict(added=1, updated=0, released=2)
    assert {r['id'] for r in registry.entries if not r['released']} == {'kept'}
    with pytest.raises(ValueError, match='Already used'):
        registry.check(entry('000001', 'new'))
    registry.release(next(r for r in registry.entries if r['id'] == 'kept'))
    registry.reconcile_storage([kept])
    assert not next(r for r in registry.entries if r['id'] == 'kept')['released']
    before = deepcopy(registry.state)
    with patch.object(registry, 'save') as save:
        assert registry.reconcile_storage([kept]) == dict(added=0, updated=0, released=0)
        save.assert_not_called()
    assert registry.state == before
    registry.reconcile_storage([])
    reloaded = BarcodeRegistry(registry.path)
    assert all(r['released'] for r in reloaded.entries)
    reloaded.check(entry('000001', 'new'))


def test_reconciliation_failure_keeps_saved_and_in_memory_protection(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    registry.reserve([entry()])
    before = deepcopy(registry.state)
    contents = registry.path.read_bytes()
    with patch.object(registry, 'save', side_effect=OSError('disk full')):
        with pytest.raises(OSError):
            registry.reconcile_storage([])
    assert registry.state == before
    assert registry.path.read_bytes() == contents


def test_empty_storage_restores_capacity_for_240_rgb_codes(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    schema = default_barcode_schema(8)
    registry.reserve([entry(format(n, '08b'), str(n), schema=schema) for n in range(256)])
    assert registry.reconcile_storage([])['released'] == 256
    batch = [entry(format(n, '08b'), 'new' + str(n), schema=schema) for n in range(240)]
    for index, candidate in enumerate(batch):
        registry.check(candidate, batch[:index])
    duplicate = deepcopy(batch[0])
    duplicate['id'] = 'duplicate'
    with pytest.raises(ValueError, match='Already used'):
        registry.check(duplicate, batch)


def test_startup_releases_old_reservations_without_changing_storage(tmp_path, monkeypatch):
    import picklist_app
    for name in ('CONFIG_PATH', 'PLATE_STATE_PATH', 'STORAGE_STATE_PATH'):
        monkeypatch.setattr(picklist_app, name, tmp_path / (name + '.json'))
    picklist_app.STORAGE_STATE_PATH.write_text(json.dumps({'items': []}))
    registry_path = tmp_path / 'barcode_registry.json'
    BarcodeRegistry(registry_path).reserve([entry(experiment='Default')])
    instance = picklist_app.PicklistApp()
    instance.withdraw()
    try:
        assert not instance._storage_items()
        assert all(r['released'] for r in instance.barcode_guard.registry.entries)
        assert all(r['released'] for r in BarcodeRegistry(registry_path).entries)
    finally:
        instance.destroy()


def test_rgb_removal_releases_codes_even_after_plate_deletion_and_copy(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._store()
        error.assert_not_called()
    app._select_all_storage()
    app._copy_selected_storage()
    stored = deepcopy(app._storage_items())
    app._inspected_plate = stored[0]['destination_plate_name']
    with patch('picklist_app.messagebox.askyesno', return_value=True):
        app._delete_destination_plate()
    assert app._storage_items() == stored
    assert all(not r['released'] for r in app.barcode_guard.registry.entries)
    with patch('picklist_app.messagebox.askyesno', return_value=True):
        app._remove_selected_storage()
    assert not app._storage_items()
    assert app.storage_clipboard  # Clipboard history does not reserve codes.
    assert all(r['released'] for r in BarcodeRegistry(app.barcode_guard.registry.path).entries)
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._prepare()
        error.assert_not_called()
    assert len(rgb.runs) == 3
    assert not any(not r['released'] for r in app.barcode_guard.registry.entries)


def test_failed_storage_removal_keeps_codes_reserved(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    rgb._store()
    app._select_all_storage()
    before = deepcopy(app.storage_state)
    with patch('picklist_app.messagebox.askyesno', return_value=True), \
         patch('picklist_app.save_json', side_effect=OSError('disk full')), \
         patch('picklist_app.messagebox.showerror') as error:
        app._remove_selected_storage()
        error.assert_called_once()
    assert app.storage_state == before
    assert all(not r['released'] for r in app.barcode_guard.registry.entries)


def test_save_only_and_failed_store_do_not_reserve_rgb_codes(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    app.barcode_guard.reserve_runs(rgb.runs)  # Same preflight as Save image batch.
    assert not any(not r['released'] for r in app.barcode_guard.registry.entries)
    with patch('rgb_image_view.save_json', side_effect=OSError('disk full')), \
         patch('rgb_image_view.messagebox.showerror') as error:
        rgb._store()
        error.assert_called_once()
    assert not app._storage_items()
    assert not any(not r['released'] for r in app.barcode_guard.registry.entries)
