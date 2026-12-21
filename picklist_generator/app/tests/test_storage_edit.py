from copy import deepcopy
import json
from unittest.mock import patch
from types import SimpleNamespace

import pytest

import picklist_app
from app_state import clear_plate
from storage_edit import stage_replacement
from test_rgb_synthesis import app
from test_automatic_barcodes import manual_run


def generate(app):
    with patch('picklist_app.messagebox.showerror') as error:
        app._make_picklist()
        app.generate(app.main_tabs, app.preview_page)
        error.assert_not_called()
    assert app.last_picklist


def store(app):
    with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Stored design'):
        app._add_latest_to_storage()
        error.assert_not_called()
    return deepcopy(app._storage_items()[0])


def edit(app, original):
    tabs = app.main_tabs.tabs()
    panels = app.replacement_set_tabs.tabs()
    windows = tuple(app.winfo_children())
    app.storage_tree.selection_set(original['id'])
    with patch('picklist_app.messagebox.showerror') as error:
        app._edit_selected_storage()
        error.assert_not_called()
    assert app.main_tabs.select() == str(app.replacement_page)
    assert app.editing_storage_run == original
    assert app.main_tabs.tabs() == tabs
    assert app.replacement_set_tabs.tabs() == panels
    assert tuple(app.winfo_children()) == windows
    assert {name for view in app.set_views for name in view.selected()} == set(original['design_names']) - {'MK_fold_flexible_hinge_mixture'}


@pytest.mark.parametrize('action', ['double_click', 'enter'])
def test_storage_shortcuts_return_to_existing_replacements(app, action):
    original, view = mk_run(app)
    app.clear_all_selections()
    app.main_tabs.select(next(tab for tab in app.main_tabs.tabs()
                              if app.main_tabs.tab(tab, 'text') == '5. Storage'))
    tabs = app.main_tabs.tabs()
    windows = tuple(app.winfo_children())
    app.storage_tree.selection_set(original['id'])
    with patch.object(app, '_open_saved_results') as popup, patch('picklist_app.messagebox.showerror') as error:
        if action == 'double_click':
            with patch.object(app.storage_tree, 'identify_region', return_value='cell'), patch.object(app.storage_tree, 'identify_row', return_value=original['id']):
                assert app._edit_storage_row(SimpleNamespace(x=1, y=1)) == 'break'
        else:
            assert app._edit_selected_storage(SimpleNamespace()) == 'break'
        popup.assert_not_called()
        error.assert_not_called()
    assert app.main_tabs.select() == str(app.replacement_page)
    assert app.main_tabs.tabs() == tabs
    assert tuple(app.winfo_children()) == windows
    assert view.variables['MK_fold_Book1_1U1'].get()
    low = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    assert any(low.variables[name].get() for name in low.variables if name.startswith('D-Biotin_'))


def mk_run(app):
    app.base_plate.set('LowConc base plate — 20 µM (interleaved)')
    app.manual_final_volume.set('10')
    app.manual_scaffold_target.set('5')
    app.scaffold.set('100,1,0,0')
    app.hinge_type.set(picklist_app.MANUAL_HINGE_TYPES['mk_fold_mixture'])
    view = next(v for v in app.set_views if v.title == 'MK_fold')
    view.variables['MK_fold_Book1_1U1'].set(True)
    view.site_concentrations_nm['MK_fold_Book1_1U1'] = 100
    view.site_fractions['MK_fold_Book1_1U1'] = .5
    low = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    low.desired_concentration_nm.set('50')
    low.variables[next(n for n in low.variables if n.startswith('D-Biotin_'))].set(True)
    generate(app)
    return store(app), view


@pytest.mark.parametrize('legacy', [False, True])
def test_reopen_and_replace_mk_fold_run_preserves_inputs_and_identity(app, legacy):
    original, view = mk_run(app)
    if legacy:
        app._storage_items()[0].pop('editor_sources')
        original.pop('editor_sources')
    usage = deepcopy(app.plate_state)
    app.clear_all_selections()
    app.base_plate.set('Base plate — 200 µM')
    app.manual_final_volume.set('100')
    app.scaffold.set('400,1,0,0')
    edit(app, original)
    assert app._storage_items() == [original]
    assert app.plate_state == usage
    generate(app)
    assert app.last_picklist == original['picklist']
    assert app.last_mix == original['mixing_recipe']
    assert app.last_selection_panels == original['selection_panels']
    assert str(app.send_storage_button['text']) == 'Update stored run'
    assert str(app.save_run_button['state']) == 'disabled'
    # Add a real new extension, then regenerate and replace.
    view.variables['MK_fold_Book1_1U5'].set(True)
    app._selections_changed()
    generate(app)
    updated = store(app)
    assert len(app._storage_items()) == 1
    assert updated['id'] == original['id']
    assert updated['created_utc'] == original['created_utc']
    assert updated['run_name'] == original['run_name']
    assert updated['source_run_id'] != original['source_run_id']
    assert updated['picklist'] != original['picklist']
    assert updated['source_picklist_path'] == updated['source_recipe_path'] == ''
    assert 'MK_fold_Book1_1U5' in updated['design_names']
    wells = app.plate_state['plates'][updated['destination_plate_name']]['wells']
    assert sum(w['transfer_count'] for w in wells.values()) == len(updated['picklist'])
    assert sum(w['volume_nL'] for w in wells.values()) == sum(r['Transfer Volume'] for r in updated['picklist'])
    assert json.loads(picklist_app.STORAGE_STATE_PATH.read_text())['items'][0]['id'] == original['id']
    assert str(app.save_run_button['state']) == 'normal'
    with patch('picklist_app.messagebox.showinfo'):
        app._add_latest_to_storage()
    assert len(app._storage_items()) == 1
    edit(app, updated)
    generate(app)
    assert app.last_picklist == updated['picklist']


def test_cancel_leaves_storage_and_usage_unchanged(app):
    original, view = mk_run(app)
    usage = deepcopy(app.plate_state)
    edit(app, original)
    view.variables['MK_fold_Book1_1U5'].set(True)
    generate(app)
    app._cancel_storage_edit()
    assert app.editing_storage_run is None
    assert not app.last_picklist
    assert app._storage_items() == [original]
    assert app.plate_state == usage


@pytest.mark.parametrize('change_code', [False, True])
def test_reopen_keeps_own_barcode_reserved_and_reuses_it(app, change_code):
    original = deepcopy(manual_run(app, automatic_assignment=True))
    edit(app, original)
    assert app.barcode_guard.enabled.get()
    assert not app.barcode_guard.auto_assign.get()
    assert len([r for r in app.barcode_guard.registry.entries if not r.get('released')]) == 1
    generate(app)
    assert app.last_barcode_record['bits'] == original['barcode_record']['bits']
    assert app.last_barcode_record['id'] == original['barcode_record']['id']
    if change_code:
        app.barcode_guard.assign_unique(randomize=True)
        generate(app)
        assert app.last_barcode_record['bits'] != original['barcode_record']['bits']
    updated = store(app)
    assert (updated['barcode_record']['bits'] == original['barcode_record']['bits']) is not change_code
    assert len([r for r in app.barcode_guard.registry.entries if not r.get('released')]) == 1


@pytest.mark.parametrize('failure', ['changed', 'removed', 'write'])
def test_failed_update_keeps_original_storage_and_draft(app, monkeypatch, failure):
    original, _ = mk_run(app)
    edit(app, original)
    generate(app)
    if failure == 'changed':
        app._storage_items()[0]['run_name'] = 'Renamed elsewhere'
    elif failure == 'removed':
        app.storage_state['items'] = []
    else:
        save = picklist_app.save_json
        failed = False
        def fail_once(path, value):
            nonlocal failed
            if path == picklist_app.STORAGE_STATE_PATH and not failed:
                failed = True
                raise OSError('disk full')
            return save(path, value)
        monkeypatch.setattr(picklist_app, 'save_json', fail_once)
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    with patch('picklist_app.messagebox.showerror') as error:
        app._add_latest_to_storage()
        error.assert_called_once()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    assert app.editing_storage_run == original
    assert not app.last_run_stored
    if failure == 'write':
        assert json.loads(picklist_app.STORAGE_STATE_PATH.read_text()) == json.loads(json.dumps(before[0]))
        assert json.loads(picklist_app.PLATE_STATE_PATH.read_text()) == before[1]


def test_cleared_plate_does_not_get_reoccupied_by_edit(app):
    original, _ = mk_run(app)
    clear_plate(app.plate_state, original['destination_plate_name'], app._storage_items())
    edit(app, original)
    generate(app)
    store(app)
    assert not app.plate_state['plates'].get(original['destination_plate_name'], {}).get('wells')


def test_move_rejects_another_runs_destination(app):
    original, _ = mk_run(app)
    other = deepcopy(original)
    other.update(id='other', destination_plate_name='Occupied', destination_wells=['A01'])
    updated = deepcopy(original)
    updated.update(destination_plate_name='Occupied', destination_wells=['A01'])
    for row in updated['picklist']:
        row.update({'Destination Plate Name': 'Occupied', 'Destination Well': 'A01'})
    before = deepcopy(app.plate_state)
    with pytest.raises(ValueError, match='occupied'):
        stage_replacement([original, other], original, updated, app.plate_state, app.barcode_guard.registry)
    assert app.plate_state == before


def test_smart_combined_lock_round_trip(app):
    from test_smart_common_locks import setup_views, click
    locks, r1 = setup_views(app, 'LowConc PAINT R1')
    plain = next(iter(locks.smart_variants))
    click(locks, plain)
    click(r1, 'U-Apt_H05-12_R1')
    generate(app)
    original = store(app)
    edit(app, original)
    generate(app)
    assert app.last_picklist == original['picklist']


def test_missing_saved_inputs_leave_current_editor_untouched(app):
    original, view = mk_run(app)
    app._storage_items()[0].pop('replacement_plan')
    app.storage_tree.selection_set(original['id'])
    before = view.selected()
    with patch('picklist_app.messagebox.showerror') as error:
        app._edit_selected_storage()
        error.assert_called_once()
    assert view.selected() == before
    assert app.editing_storage_run is None


def test_restored_targets_keep_panel_defaults_editable(app):
    original, view = mk_run(app)
    edit(app, original)
    low = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    name = low.selected()[0]
    assert low.site_target(name) == 50
    low.desired_concentration_nm.set('100')
    assert low.site_target(name) == 100
    # An explicit override remains independent of its panel default.
    view.desired_concentration_nm.set('150')
    assert view.site_target('MK_fold_Book1_1U1') == 100


@pytest.mark.parametrize('book', ['Book 2', 'Book 5'])
def test_legacy_mk_run_restores_its_book(app, book):
    _, view = mk_run(app)
    app.storage_state['items'] = []
    view.book_var.set(book)
    generate(app)
    original = store(app)
    app._storage_items()[0].pop('editor_sources')
    original.pop('editor_sources')
    view.book_var.set('Book 1')
    edit(app, original)
    assert view.book_var.get() == book
    generate(app)
    assert app.last_picklist == original['picklist']
