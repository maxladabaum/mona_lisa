from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from test_rgb_synthesis import app
from test_destination_well_inspection import load, event_for
from test_storage_copy import sample


def select_plate(app, name):
    app.destination_plate_list.selection_set(name)
    app._select_destination_plate()


def test_all_plates_browsable_with_saved_format_and_well_results(app):
    load(app, 384, 'H12')
    app.plate_state['plates']['Recorded only'] = {'wells': {'P24': {'volume_nL': 25}}}
    app._refresh_plate_view()
    assert set(app.destination_plate_list.get_children()) == {'Plate', 'Other', 'Recorded only', 'Destination[1]'}
    before = (app.destination_plate.get(), app.destination_plate_size.get(), app.destination_wells.get())
    select_plate(app, 'Other')
    assert app.plate_view.current_plate == 'Other'
    assert app.plate_view.plate_size == 96
    assert app.destination_plate_list.item('Other', 'values') == ('Other', '96', '2')
    assert not app.plate_view.canvas.find_withtag('P24')
    app.plate_view._clicked(event_for(app.plate_view, 'H12'))
    assert app.destination_selection_view.run['id'] == 'other-plate'
    app.plate_view._double_clicked(event_for(app.plate_view, 'H12'))
    assert app.storage_results_window.destination.get() == 'Other · H12'
    app._flush_config()
    assert app.plate_view.current_plate == 'Other'
    assert (app.destination_plate.get(), app.destination_plate_size.get(), app.destination_wells.get()) == before
    select_plate(app, 'Recorded only')
    assert app.plate_view.plate_size == 384
    assert app.plate_view.canvas.find_withtag('P24')
    assert app.destination_selection_view.run is None


def test_storage_refresh_adds_overflow_plate_without_changing_view(app):
    load(app, 96, 'H12')
    select_plate(app, 'Other')
    run = sample('Overflow', ('A01',))
    run['destination_plate_name'] = 'Plate [2]'
    for row in run['picklist']:
        row['Destination Plate Name'] = 'Plate [2]'
    app.storage_state['items'].append(run)
    app._refresh_storage_tree()
    assert 'Plate [2]' in app.destination_plate_list.get_children()
    assert app.plate_view.current_plate == 'Other'
    select_plate(app, 'Plate [2]')
    assert app.plate_view.plate_size == 96
    app.destination_format_buttons[384].invoke()
    assert app.plate_view.plate_size == 384
    assert app.destination_plate_size.get() == '96'
    select_plate(app, 'Other')
    assert app.plate_view.plate_size == 96
    select_plate(app, 'Plate [2]')
    assert app.plate_view.plate_size == 384


def test_fresh_plate_and_well_edits_target_selected_plate(app):
    load(app, 96, 'H12')
    app.plate_state['plates']['Plate']['wells'] = {'A01': {'volume_nL': 25}}
    app.plate_state['plates']['Other'] = {'wells': {'H12': {'volume_nL': 50}}}
    select_plate(app, 'Other')
    app._save_destination_well('Other', 'H12', 'Label', True)
    assert app.plate_state['plates']['Other']['labels']['H12'] == 'Label'
    original = deepcopy(app.plate_state['plates']['Plate'])
    settings = (app.destination_plate.get(), app.destination_wells.get())
    with patch('picklist_app.messagebox.askyesno', return_value=True) as question:
        app._start_fresh_plate()
        assert "'Other'" in question.call_args.args[1]
    assert app.plate_view.current_plate == 'Other'
    assert app.plate_state['plates']['Other']['wells'] == {}
    assert app.plate_state['plates']['Plate'] == original
    assert app.plate_state['released_storage_reservations']['Other'] == ['other-plate']
    assert (app.destination_plate.get(), app.destination_wells.get()) == settings


def overview_event(overview, plate, well):
    item = next(item for item, pair in overview.well_items.items()
                if pair == (plate, well) and overview.canvas.type(item) == 'rectangle')
    x1, y1, x2, y2 = overview.canvas.coords(item)
    return SimpleNamespace(x=(x1+x2)/2 - overview.canvas.canvasx(0),
                           y=(y1+y2)/2 - overview.canvas.canvasy(0))


def test_all_maps_concurrently_keep_correct_well_clicks_and_toggle(app):
    load(app, 384, 'H12')
    before = deepcopy(app.storage_state)
    settings = (app.destination_plate.get(), app.destination_plate_size.get(), app.destination_wells.get())
    app.show_all_plates_button.invoke()
    overview = app.all_plates_view
    assert overview.winfo_manager() == 'pack'
    assert app.plate_view.winfo_manager() == ''
    assert {p['name'] for p in overview.plates} == set(app.destination_plate_list.get_children())
    assert {p['name']: p['size'] for p in overview.plates}['Other'] == 96
    assert ('Plate', 'P24') in overview.well_items.values()
    assert ('Other', 'P24') not in overview.well_items.values()
    # Maps include stored reservations even without recorded transfer counters.
    assert 'H12' in next(p['wells'] for p in overview.plates if p['name'] == 'Other')
    with patch.object(overview.canvas, 'winfo_width', return_value=1200):
        overview.draw()
        first, second = [p['name'] for p in overview.plates[:2]]
        assert overview_event(overview, second, 'A01').x > overview_event(overview, first, 'A01').x + 500
    overview.canvas.yview_moveto(.5)
    overview._clicked(overview_event(overview, 'Other', 'H12'))
    assert app.destination_selection_view.run['id'] == 'other-plate'
    assert app.destination_plate_list.selection() == ('Other',)
    assert overview.selected == ('Other', 'H12')
    overview._double_clicked(overview_event(overview, 'Plate', 'H12'))
    assert app.storage_results_window.destination.get() == 'Plate · H12'
    assert (app.destination_plate.get(), app.destination_plate_size.get(), app.destination_wells.get()) == settings
    assert app.storage_state == before
    app.show_all_plates_button.invoke()
    assert overview.winfo_manager() == ''
    assert app.plate_view.winfo_manager() == 'pack'
    assert app.plate_view.selected_well == 'H12'


def test_all_maps_refresh_new_plates_and_ignore_card_background_clicks(app):
    load(app, 96, 'H12')
    app.show_all_plates_button.invoke()
    app.plate_state['plates']['New plate'] = {'wells': {'P24': {'volume_nL': 50}}}
    app._refresh_plate_view()
    overview = app.all_plates_view
    assert ('New plate', 'P24') in overview.well_items.values()
    with patch.object(app, '_open_saved_results') as open_results:
        overview._double_clicked(SimpleNamespace(x=1, y=1))
        open_results.assert_not_called()
    with patch('picklist_app.messagebox.showinfo') as info:
        overview._double_clicked(overview_event(overview, 'Other', 'B01'))
        info.assert_called_once()
    assert app.destination_selection_view.run is None


def test_delete_selected_plate_persists_without_deleting_stored_runs(app):
    import picklist_app
    from app_state import save_json, occupied_destination_wells
    load(app, 96, 'H12')
    app.plate_state['plates']['Other'] = {'wells': {'H12': {'volume_nL': 50}}, 'labels': {'H12': 'label'}}
    app._flush_config()
    save_json(picklist_app.STORAGE_STATE_PATH, app.storage_state)
    before = deepcopy(app.storage_state)
    other_plate = deepcopy(app.plate_state['plates']['Plate'])
    app.show_all_plates_button.invoke()
    select_plate(app, 'Other')
    app._select_overview_well('Other', 'H12')
    with patch('picklist_app.messagebox.askyesno', return_value=True) as question:
        app.delete_plate_button.invoke()
    assert "'Other'" in question.call_args.args[1]
    assert 'Other' not in app.destination_plate_list.get_children()
    assert 'Other' not in {p['name'] for p in app.all_plates_view.plates}
    assert 'Other' not in app.plate_state['plates']
    assert app.plate_state['plates']['Plate'] == other_plate
    assert not occupied_destination_wells(app.plate_state, 'Other', app._storage_items())
    assert app.storage_state == before
    assert app.destination_selection_view.run is None
    app._refresh_storage_tree()
    assert 'Other' not in app.destination_plate_list.get_children()
    reopened = picklist_app.PicklistApp()
    reopened.withdraw()
    try:
        assert 'Other' not in reopened.destination_plate_list.get_children()
        assert reopened.storage_state == before
    finally:
        reopened.destroy()


def test_delete_cancel_and_save_failure_leave_plate_untouched(app):
    load(app, 96, 'H12')
    select_plate(app, 'Other')
    before = deepcopy(app.plate_state)
    with patch('picklist_app.messagebox.askyesno', return_value=False):
        app._delete_destination_plate()
    assert app.plate_state == before
    with patch('picklist_app.messagebox.askyesno', return_value=True), \
         patch('picklist_app.save_json', side_effect=OSError('Disk full')), \
         patch('picklist_app.messagebox.showerror') as error:
        app._delete_destination_plate()
        error.assert_called_once()
    assert app.plate_state == before
    assert app._inspected_plate == 'Other'
    assert 'Other' in app.destination_plate_list.get_children()


def test_delete_last_plate_shows_empty_state_and_new_synthesis_restores_it(app):
    from app_state import record_transfers
    app.plate_state = {'plates': {}}
    app.storage_state['items'] = []
    app.destination_plate.set('Only plate')
    app._refresh_plate_view()
    app.show_all_plates_button.invoke()
    with patch('picklist_app.messagebox.askyesno', return_value=True):
        app._delete_destination_plate()
    assert not app.destination_plate_list.get_children()
    assert app.all_plates_view.plates == []
    assert app.no_plates_label.winfo_manager() == 'pack'
    assert str(app.delete_plate_button['state']) == 'disabled'
    app.show_all_plates_button.invoke()
    app._flush_config()
    assert not app.destination_plate_list.get_children()
    record_transfers(app.plate_state, [{'Destination Plate Name': 'Only plate', 'Destination Well': 'A01', 'Transfer Volume': 25}])
    app._refresh_plate_view()
    assert app.destination_plate_list.get_children() == ('Only plate',)
    assert app.plate_view.current_plate == 'Only plate'
    assert app.no_plates_label.winfo_manager() == ''
    assert str(app.delete_plate_button['state']) == 'normal'
