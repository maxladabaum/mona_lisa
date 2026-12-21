from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from test_rgb_synthesis import app
from test_storage_copy import sample


def event_for(view, well):
    x = view.LEFT + (int(well[1:]) - .5) * view.CELL_WIDTH
    y = view.TOP + (ord(well[0]) - ord('A') + .5) * view.CELL_HEIGHT
    return SimpleNamespace(x=x - view.canvas.canvasx(0), y=y - view.canvas.canvasy(0))


def load(app, size, well):
    run = sample(wells=('A01', well))
    run['selection_panels'] = [dict(group='LowConc PAINT R1', label='U-Apt', rows=['H01'],
        columns=['01'], active=[['H01', '01']], selected=[['H01', '01']],
        selected_names=['U-Apt_H01-01_R1'], site_fractions={'U-Apt_H01-01_R1': .5})]
    other_plate = deepcopy(run)
    other_plate.update(id='other-plate', destination_plate_name='Other')
    for row in other_plate['picklist']:
        row['Destination Plate Name'] = 'Other'
    app.storage_state['items'] = [run, other_plate]
    app.destination_plate.set('Plate')
    app.destination_plate_size.set(str(size))
    app._refresh_plate_view()
    return run


@pytest.mark.parametrize('size, well', [(96, 'H12'), (384, 'P24')])
def test_well_click_diagram_double_click_filtered_picklist(app, size, well):
    run = load(app, size, well)
    before = deepcopy((app.storage_state, app.plate_state))
    view = app.plate_view
    assert view.canvas.bind('<Double-1>')
    view._clicked(event_for(view, 'A01'))
    assert app.destination_selection_view.run is run
    assert len(app.destination_selection_view.canvas.find_withtag('selected')) == 1
    assert app.destination_runs == [run]
    assert not hasattr(app, 'storage_results_window')
    # Double-click resolves the clicked cell even if another well was selected.
    view._double_clicked(event_for(view, well))
    result = app.storage_results_window
    assert result.destination_options[result.destination.get()] == ('Plate', well)
    assert len(result.pick_tree.get_children()) == 1
    assert result.pick_tree.item(result.pick_tree.get_children()[0], 'values') == tuple(
        str(run['picklist'][1].get(column, '')) for column in result.pick_tree['columns'])
    assert result.run['mixing_recipe'] == run['mixing_recipe']
    assert (app.storage_state, app.plate_state) == before


def test_shared_well_run_picker_empty_cells_and_plate_switch(app):
    run = load(app, 96, 'H12')
    second = deepcopy(run)
    second.update(id='second', run_name='Second')
    app.storage_state['items'].append(second)
    view = app.plate_view
    view._clicked(event_for(view, 'H12'))
    assert app.destination_runs == [run, second]
    app.destination_run_picker.current(1)
    app._preview_destination_run()
    view._double_clicked(event_for(view, 'H12'))
    assert app.storage_results_window.run['id'] == 'second'
    # An unused well clears the old diagram and cannot open another well's data.
    view._clicked(event_for(view, 'B01'))
    assert app.destination_selection_view.run is None
    assert str(app.destination_picklist_button['state']) == 'disabled'
    with patch('picklist_app.messagebox.showinfo') as info:
        view._double_clicked(event_for(view, 'B01'))
        info.assert_called_once()
    with patch.object(app, '_open_saved_results') as open_results:
        view._double_clicked(SimpleNamespace(x=0, y=0))
        view._double_clicked(event_for(view, 'I01'))
        open_results.assert_not_called()
    view._clicked(event_for(view, 'H12'))
    app.destination_plate.set('Other')
    app._refresh_plate_view()
    assert app.destination_selection_view.run is None
    assert not app.destination_runs
    view._clicked(event_for(view, 'H12'))
    assert app.destination_selection_view.run['id'] == 'other-plate'
