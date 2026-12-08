from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

import picklist_app
from barcode_registry import BarcodeRegistry, record, layout, check_storage_unique
from image_encoding import default_barcode_schema, BARCODE_SCHEMA_KEYS
from test_barcode_registry import prepare_rgb
from test_rgb_synthesis import app
from test_storage_copy import paste, automatic


def schema_two():
    schema = default_barcode_schema()
    schema[BARCODE_SCHEMA_KEYS[2]] = [dict(bit=1, sites=['H01-11']), dict(bit=2, sites=['H03-11'])]
    schema['always_on_sites'] = ['H15-12']
    return schema


def schema_four():
    schema = default_barcode_schema(4)
    schema['bits_4'] = [dict(bit=i + 1, sites=[site]) for i, site in enumerate(
        ['H01-11', 'H03-11', 'H05-11', 'H07-11'])]
    schema['always_on_sites'] = ['H15-12']
    return schema


def code(bits='00', identity='original', experiment='Pool', schema=None):
    schema = schema or schema_two()
    fractions = {site: float(bit) for bit, sites in zip(bits, layout(schema, len(bits))) for site in sites}
    fractions.update({site: 1.0 for site in schema.get('always_on_sites', [])})
    return record(schema, len(bits), fractions, experiment, identity, identity, 'Plate', ['A01'])


def assert_binary_transfers(run):
    from barcode_registry import location
    entry = run['barcode_record']
    controlled = {position for group in layout(entry['schema'], entry['bit_count']) for position in group}
    controlled.update(entry['schema'].get('always_on_sites', []))
    actual = {}
    for row in run['picklist']:
        key = row['Source Plate Name'], row['Source Well']
        actual[key] = actual.get(key, 0) + row['Transfer Volume']
    plan = run['replacement_plan']
    found = set()
    for site in plan['sites']:
        position = site.get('position') or location(site['name'])
        if position not in controlled:
            continue
        found.add(position)
        bit = entry['fractions'][position]
        assert bit in (0, 1)
        for kind, scale in [('original', 1 - bit), ('replacement', bit)]:
            source = site[kind]
            if source:
                expected = site[kind + '_full_volume_nl'] * scale * plan['transfers_per_source']
                assert actual.get((source['Source Plate Name'], source['Source Well']), 0) == pytest.approx(expected)
    assert found == controlled
    assert run['mixing_recipe'][0]['Volume_uL'] == pytest.approx(sum(actual.values()) / 1000)


def manual_run(app, name='Manual', automatic_assignment=False):
    guard = app.barcode_guard
    guard.apply_schema(schema_four(), 4)
    guard.auto_assign.set(automatic_assignment)
    guard.enabled.set(automatic_assignment)
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    view.variables['U-Apt_H09-03_R1'].set(True)
    app.destination_wells.set('A01,A02,A03,A04')
    with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value=name):
        app.generate(Mock(), Mock())
        app._add_latest_to_storage()
        error.assert_not_called()
    return app._storage_items()[-1]


def test_allocator_excludes_storage_in_all_experiments_and_pending_batch(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    stored = [code('00', experiment='Elsewhere'), code('01', identity='second', experiment='Another')]
    stored[1]['released'] = True  # Still present in Storage: cannot reuse it.
    first = registry.unused_record(code(identity='copy'), stored)
    assert first['bits'] == '10'
    second = registry.unused_record(code(identity='copy2'), stored, [first])
    assert second['bits'] == '11'
    with pytest.raises(ValueError, match='All codes'):
        registry.unused_record(code(identity='copy3'), stored, [first, second])
    assert not registry.entries


def test_physical_pattern_conflicts_survive_reordered_bit_groups(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    stored = code('01', experiment='Other')
    schema = schema_two()
    schema['bits_2'][0]['sites'], schema['bits_2'][1]['sites'] = schema['bits_2'][1]['sites'], schema['bits_2'][0]['sites']
    # Binary 10 in the reordered schema lights the same physical site as original 01.
    with pytest.raises(ValueError, match='Already used'):
        check_storage_unique(code('10', identity='new', schema=schema), [stored])
    with pytest.raises(ValueError, match='Already used'):
        check_storage_unique(code('01', identity='new', schema=schema), [stored])


def test_sparse_large_schema_does_not_enumerate_whole_space(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    schema = default_barcode_schema()
    stored = code('0' * 48, schema=schema)
    assigned = registry.unused_record(code('0' * 48, identity='new', schema=schema), [stored])
    assert assigned['bits'] == '0' * 47 + '1'


def test_manual_automatic_assignment_advances_and_persists(app):
    original = manual_run(app, automatic_assignment=True)
    first_bits = original['barcode_record']['bits']
    assert original['barcode_assignment']
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    assert view.variables['U-Apt_H09-03_R1'].get()
    # A stored code must be replaced before the collision check.
    with patch('picklist_app.messagebox.showerror') as error:
        app._make_picklist()
        error.assert_not_called()
    second_bits = app.barcode_guard.check_manual()['bits']
    assert second_bits != first_bits
    with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Second'):
        app.generate(Mock(), Mock()); app._add_latest_to_storage()
        error.assert_not_called()
    assert [r['barcode_record']['bits'] for r in app._storage_items()] == [first_bits, second_bits]
    assert app.storage_tree.set(app._storage_items()[-1]['id'], 'Barcode') == second_bits
    app._flush_config()
    reopened = picklist_app.PicklistApp(); reopened.withdraw()
    try:
        assert reopened.barcode_guard.auto_assign.get()
        reopened.barcode_guard.assign_unique()
        assert reopened.barcode_guard.check_manual()['bits'] not in {first_bits, second_bits}
    finally:
        reopened.destroy()


def test_manual_button_avoids_other_pool_storage_even_after_registry_release(app):
    original = manual_run(app, automatic_assignment=True)
    app.barcode_guard.registry.release(app.barcode_guard.registry.entries[0])
    app.barcode_guard.experiment.set('New pool')
    app.barcode_guard.select_unused()
    assert app.barcode_guard.check_manual()['bits'] != original['barcode_record']['bits']


def test_unbarcoded_manual_copies_receive_unique_physical_codes(app):
    source = manual_run(app)
    assert source['barcode_record'] is None
    before = deepcopy(source)
    app._copy_selected_storage()
    paste(app, ('Copies', 96, 'B01'))
    first = app._storage_items()[-1]
    assert len(first['barcode_record']['bits']) == 4
    assert_binary_transfers(first)
    paste(app, ('Copies', 96, 'B01'))
    second = app._storage_items()[-1]
    assert second['barcode_record']['bits'] != first['barcode_record']['bits']
    assert_binary_transfers(second)
    assert app._storage_items()[0] == before
    assert sum(row['Volume_uL'] for row in second['mixing_recipe']) == pytest.approx(100)
    assert first['destination_wells'] != second['destination_wells']


def test_barcode_batch_exhaustion_and_cancel_are_atomic(app):
    source = manual_run(app, automatic_assignment=True)
    # Only fifteen codes remain. Sixteen copies must fail as one batch.
    app.storage_clipboard = [deepcopy(source) for _ in range(16)]
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    with patch('picklist_app.StoragePasteDialog') as dialog, patch('picklist_app.choose_destination_wells') as picker, \
         patch('picklist_app.messagebox.showerror') as error:
        dialog.return_value.result = ('Copies', 96, 'A01', None, '', '')
        app._paste_storage()
        assert 'All codes' in error.call_args.args[1]
        picker.assert_not_called()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    app.storage_clipboard = [source]
    paste(app, ('Copies', 96, 'A01'), chooser=lambda *args: None)
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    paste(app, ('Copies', 96, 'A01'))
    assert app._storage_items()[-1]['barcode_record']['bits'] != source['barcode_record']['bits']


def test_manual_assignment_keeps_other_panels_at_same_grid_position(app):
    source = manual_run(app)
    other = dict(group='D-Biotin', label='Other face', selected_names=['D-Biotin_H01-11'],
                 selected=[['H01', '11']], site_fractions={'D-Biotin_H01-11': 1.0},
                 site_concentrations_nm={'D-Biotin_H01-11': 50.0})
    source['selection_panels'].append(deepcopy(other))
    app._copy_selected_storage()
    paste(app, ('Copies', 96, 'A01'))
    copied = app._storage_items()[-1]
    assert other in copied['selection_panels']
    assert 'D-Biotin_H01-11' in copied['design_names']


def test_repeated_manual_copies_keep_barcode_on_standard_extension_panel(app):
    from barcode_registry import location
    source = manual_run(app, automatic_assignment=True)
    before = deepcopy(source)
    for index in range(2):
        app._copy_selected_storage()
        paste(app, ('Copies', 96, 'A01'))
        copied = app._storage_items()[-1]
        assert_binary_transfers(copied)
        assert len(copied['selection_panels']) == 1
        panel = copied['selection_panels'][0]
        assert panel['label'] == 'U-Apt R1'
        assert 'U-Apt_H09-03_R1' in panel['selected_names']
        entry = copied['barcode_record']
        positions = {location(name) for name in panel['selected_names']}
        assert positions == {'H09-03'} | {site for site, fraction in entry['fractions'].items() if fraction > 0}
        for name in panel['selected_names']:
            if location(name) in entry['fractions']:
                assert panel['site_fractions'][name] == 1
        app.storage_tree.selection_set(copied['id'])
    assert source == before


def test_rgb_copies_update_bits_codebook_and_actual_transfers(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    rgb._store()
    source = deepcopy(app._storage_items())
    app._select_all_storage(); app._copy_selected_storage()
    paste(app, ('RGB copies', 96, 'C01'))
    copies = app._storage_items()[3:]
    assert len({r['barcode_record']['bits'] for r in app._storage_items()}) == 6
    for original, copied in zip(source, copies):
        assert_binary_transfers(copied)
        assert copied['image_design']['image_sites'] == original['image_design']['image_sites']
        assert copied['image_design']['bits'] == list(map(int, copied['barcode_record']['bits']))
        assert copied['image_design']['barcode_code'] == int(copied['barcode_record']['bits'], 2)
        assert copied['image_design']['barcode_assignment'] == 'storage_auto'
        assert copied['d_biotin'] == original['d_biotin']
        assert 'replicate_of' not in copied['barcode_record']
        assert 'alignment_simulation' not in copied
    assert app._storage_items()[:3] == source


def test_assignment_preserves_even_parity(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    template = code('000000000', schema=default_barcode_schema())
    used = []
    for index in range(12):
        template['id'] = str(index)
        candidate = registry.unused_record(template, (), used, even_parity=True)
        assert sum(map(int, candidate['bits'])) % 2 == 0
        used.append(candidate)
    assert len({entry['bits'] for entry in used}) == 12


def test_missing_legacy_inputs_are_not_silently_copied_with_old_code(app):
    old = dict(id='old', run_name='Old run', destination_plate_name='Plate', destination_wells=['A01'],
               picklist=[{'Destination Plate Name': 'Plate', 'Destination Well': 'A01', 'Transfer Volume': 25}],
               mixing_recipe=[{'Reagent': 'Water', 'Volume_uL': 100}])
    app.storage_clipboard = [old]
    with patch('picklist_app.StoragePasteDialog') as dialog, patch('picklist_app.messagebox.showerror') as error:
        dialog.return_value.result = ('New', 96, 'A01', None, '', '')
        app._paste_storage()
        assert 'Generate and store' in error.call_args.args[1]
    assert not app._storage_items()


def test_code_collision_arriving_during_picker_aborts_paste(app):
    source = manual_run(app, automatic_assignment=True)
    app._copy_selected_storage()
    def interrupted_picker(parent, runs, plate, used, start, size):
        conflict = code(runs[0]['barcode_record']['bits'], identity='external', experiment='Another pool', schema=schema_four())
        app.storage_state['items'].append(dict(id='external', run_name='External', barcode_record=conflict,
                                              destination_plate_name='Elsewhere', destination_wells=['A01']))
        return automatic(parent, runs, plate, used, start, size)
    registry_before = deepcopy(app.barcode_guard.registry.state)
    with patch('picklist_app.StoragePasteDialog') as dialog, \
         patch('picklist_app.choose_destination_wells', side_effect=interrupted_picker), \
         patch('picklist_app.messagebox.showerror') as error:
        dialog.return_value.result = ('Copies', 96, 'A01', None, '', '')
        app._paste_storage()
        assert 'Already used in Storage' in error.call_args.args[1]
    assert len(app._storage_items()) == 2
    assert app._storage_items()[0] == source
    assert app.barcode_guard.registry.entries[:len(registry_before['entries'])] == registry_before['entries']
    assert {r['id'] for r in app.barcode_guard.registry.entries if not r['released']} == {
        run['barcode_record']['id'] for run in app._storage_items()}
