from copy import deepcopy

from test_rgb_synthesis import app
from test_automatic_barcodes import manual_run
from test_barcode_registry import prepare_rgb
from test_storage_copy import paste
import pytest


def test_saved_manual_selection_and_multiple_row_focus(app):
    run = manual_run(app, automatic_assignment=True)
    other = deepcopy(run)
    other.update(id='other', run_name='Other run')
    app.storage_state['items'].append(other)
    before = deepcopy(app.storage_state)
    app._refresh_storage_tree()
    app.storage_tree.selection_set(run['id'], 'other')
    app.storage_tree.focus(run['id'])
    app._update_storage_preview()
    preview = app.storage_selection_view
    assert preview.run is run
    panel = preview.panels[0]
    assert len(preview.canvas.find_withtag('selected')) == len(panel['selected'])
    assert preview._roles(panel)['H15-12'] == 'Fiducial'
    assert preview.canvas.itemcget('site_H15_12', 'outline') == '#c084fc'
    # Live editor changes must never change the saved diagram.
    app.clear_all_selections()
    app._update_storage_preview()
    assert len(preview.canvas.find_withtag('selected')) == len(panel['selected'])
    app.storage_tree.focus('other')
    app._update_storage_preview()
    assert preview.run is other
    assert set(app.storage_tree.selection()) == {run['id'], 'other'}
    assert app.storage_state == before
    app.storage_tree.selection_remove(app.storage_tree.selection())
    app._update_storage_preview()
    assert preview.run is None
    assert not preview.canvas.find_withtag('selected')


def test_rgb_snapshot_fraction_and_biotin_face(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    run = deepcopy(rgb.runs[0])
    panel = run['selection_panels'][0]
    name = panel['selected_names'][-1]
    panel['site_fractions'][name] = .5
    run['image_design']['site_fractions'][name] = .5
    before = deepcopy(run)
    preview = app.storage_selection_view
    preview.show_run(run)
    panel = preview.panels[0]
    assert len(preview.canvas.find_withtag('selected')) == len(panel['selected'])
    barcode_site = run['image_design']['barcode_sites'][0][0]
    assert preview.canvas.itemcget('site_{}_{}'.format(*barcode_site), 'outline') == '#ffbf47'
    # Fractional replacements have a dimmer fill than fully ON sites.
    fractions = panel['site_fractions']
    partial = next(p for p, name in zip(panel['selected'], panel['selected_names']) if 0 < fractions[name] < 1)
    full = next(p for p, name in zip(panel['selected'], panel['selected_names']) if fractions[name] == 1)
    assert preview.canvas.itemcget('site_{}_{}'.format(*partial), 'fill') != preview.canvas.itemcget('site_{}_{}'.format(*full), 'fill')
    biotin = next(i for i, p in enumerate(preview.panels) if p['group'] == 'D-Biotin')
    preview.panel_choice.current(biotin)
    preview.draw()
    assert not preview._roles(preview.panels[biotin])
    assert len(preview.canvas.find_withtag('selected')) == 8
    assert run == before
    # Legacy RGB runs can recover a diagram from the saved design itself.
    run.pop('selection_panels')
    preview.show_run(run)
    assert preview.panels[0]['site_fractions'] == run['image_design']['site_fractions']


@pytest.mark.parametrize('keep_context', [True, False])
def test_existing_split_barcode_panels_display_together(app, keep_context):
    from barcode_registry import layout, location
    from selection_snapshots import merged_selection_panels
    manual_run(app, automatic_assignment=True)
    app._copy_selected_storage()
    paste(app, ('Copies', 96, 'A01'))
    run = deepcopy(app._storage_items()[-1])
    complete = run['selection_panels'][0]
    record = run['barcode_record']
    controlled = {site for group in layout(record['schema'], record['bit_count']) for site in group}
    controlled.update(record['schema'].get('always_on_sites', []))
    # Recreate the format saved by the old copy/paste implementation.
    panels = []
    for barcode in (False, True):
        panel = deepcopy(complete)
        pairs = [(name, position) for name, position in zip(panel['selected_names'], panel['selected'])
                 if (location(name) in controlled) == barcode]
        panel['selected_names'] = [name for name, _ in pairs]
        panel['selected'] = [position for _, position in pairs]
        if barcode:
            panel['label'] = 'Barcode ' + run['barcode_record']['bits']
        for field in ('site_fractions', 'site_concentrations_nm'):
            panel[field] = {name: value for name, value in panel[field].items() if name in panel['selected_names']}
        panels.append(panel)
    panels[0]['site_fractions']['U-Apt_H09-03_R1'] = .5
    biotin = deepcopy(complete)
    biotin.update(label='D-Biotin', selected_names=['D-Biotin_H15-12'], selected=[['H15', '12']],
                  site_fractions={'D-Biotin_H15-12': 1}, site_concentrations_nm={'D-Biotin_H15-12': 25})
    run['selection_panels'] = [*panels, biotin]
    if not keep_context:
        run.pop('barcode_assignment')
    before = deepcopy(run)
    for preview in (app.storage_selection_view, app.destination_selection_view):
        preview.show_run(run)
        assert len(preview.panels) == 2
        combined = preview.panels[0]
        assert combined['label'] == 'U-Apt R1'
        assert set(combined['selected_names']) == set(complete['selected_names'])
        assert combined['site_fractions']['U-Apt_H09-03_R1'] == .5
        assert all(combined['site_concentrations_nm'][name] == complete['site_concentrations_nm'][name]
                   for name in complete['selected_names'])
        assert len(preview.canvas.find_withtag('selected')) == len(complete['selected_names'])
        assert preview.canvas.itemcget('site_H15_12', 'fill') != '#15191d'
        assert preview.panels[1] == biotin
        assert merged_selection_panels(preview.panels) == preview.panels
    assert run == before
