from copy import deepcopy
from unittest.mock import Mock, patch

from PIL import Image

import picklist_app
from barcode_registry import from_rgb, layout, location
from image_encoding import (CHANNELS,
                            compile_designs, default_barcode_schema, geometry, site_name)
from shared_barcodes import SharedBarcodes
from test_rgb_synthesis import app


EXPECTED_BITS = [
    ['H01-11', 'H03-11'], ['H13-11', 'H15-11'], ['H07-10', 'H09-10'],
    ['H01-09', 'H03-09'], ['H13-09', 'H15-09'], ['H07-08', 'H09-08'],
    ['H01-07', 'H03-07'], ['H13-07', 'H15-07']]
EXPECTED_FIDUCIALS = {'H07-12', 'H09-12', 'H01-01', 'H03-01', 'H13-01', 'H15-01'}


def test_eight_bit_sites_match_reference_and_compile_binary_sources():
    schema = default_barcode_schema(8)
    assert layout(schema, 8) == EXPECTED_BITS
    assert set(schema['always_on_sites']) == EXPECTED_FIDUCIALS
    key = 'bits_8_fixed_tiles_1x1'
    info = geometry(key)
    assert info['columns'] == 5
    designs = compile_designs([[[0, 0, 0]] * 5 for _ in range(8)], 50, {c: 1 for c in CHANNELS}, key)
    for design in designs:
        assert {tuple(s) for s in design['always_on_sites']} == {tuple(s.split('-')) for s in EXPECTED_FIDUCIALS}
        assert all(design['site_fractions'][site_name(*s.split('-'))] == 1 for s in EXPECTED_FIDUCIALS)
        assert all(s['column'] in ['02', '03', '04', '05', '06'] for s in design['image_sites'])
        for bit, sites in zip(design['bits'], EXPECTED_BITS):
            assert all(design['site_fractions'][site_name(*s.split('-'))] == bit for s in sites)


def test_migration_prefers_rgb_and_preserves_lower_layouts_after_restart():
    legacy = default_barcode_schema()
    legacy['six_bit'][0]['sites'] = ['H07-10', 'H09-10']
    legacy['always_on_sites'] = ['H01-12', 'H03-12', 'H07-01', 'H09-01', 'H13-12', 'H15-12']
    config = {'image_barcode_schema': deepcopy(legacy), 'manual_barcode_schema': default_barcode_schema()}
    shared = SharedBarcodes(config)
    assert shared.schema(6) == legacy
    assert shared.schema(7) == legacy
    shared.save(8, shared.schema(8))
    reopened = SharedBarcodes(config)
    assert reopened.schema(6) == legacy
    assert reopened.schema(7) == legacy
    assert layout(reopened.schema(8), 8) == EXPECTED_BITS
    assert set(reopened.schema(8)['always_on_sites']) == EXPECTED_FIDUCIALS


def test_migration_updates_old_generated_eight_bits_but_keeps_custom():
    legacy = default_barcode_schema(8)
    sites = [f'H{row:02d}-{column:02d}' for column in range(12, 6, -1) for row in range(1, 16, 2)]
    legacy['bits_8'] = [{'bit': i + 1, 'sites': sites[i::8]} for i in range(8)]
    assert layout(SharedBarcodes({'image_barcode_schema': legacy}).schema(8), 8) == EXPECTED_BITS
    legacy = default_barcode_schema(8)
    legacy['bits_8'][0]['sites'] = ['H05-12']
    assert SharedBarcodes({'image_barcode_schema': legacy}).schema(8) == legacy


def test_tabs_sync_both_directions_keep_lower_layout_and_reload(app):
    rgb, guard = app.rgb_image_view, app.barcode_guard
    lower = deepcopy(rgb.barcode_schema)
    columns = rgb._active_columns()
    rgb.barcode_bit_count.set('8'); rgb._bit_count_changed()
    assert guard.count.get() == '8'
    assert guard.schema == rgb.barcode_schema
    assert layout(guard.schema, 8) == EXPECTED_BITS
    assert rgb._active_columns() == ['06', '05', '04', '03', '02']
    custom = deepcopy(guard.schema)
    custom['name'] = 'Shared custom eight'
    custom['bits_8'][0]['sites'] = ['H01-10', 'H03-10']
    guard.apply_schema(custom, 8)
    assert rgb.barcode_schema == guard.schema == custom
    guard.count.set('6')
    assert rgb.barcode_bit_count.get() == '6'
    assert rgb.barcode_schema == guard.schema == lower
    assert rgb._active_columns() == columns
    guard.count.set('8')
    assert rgb.barcode_schema == guard.schema == custom
    app._flush_config()
    reopened = picklist_app.PicklistApp(); reopened.withdraw()
    try:
        assert reopened.barcode_guard.count.get() == '8'
        assert reopened.barcode_guard.schema == reopened.rgb_image_view.barcode_schema == custom
        reopened.barcode_guard.count.set('6')
        assert reopened.rgb_image_view.barcode_schema == lower
        assert reopened.rgb_image_view._active_columns() == columns
    finally:
        reopened.destroy()


def test_shared_eight_bit_layout_reaches_rgb_and_manual_picklists(app, tmp_path):
    rgb, guard = app.rgb_image_view, app.barcode_guard
    guard.count.set('8')
    rgb.tile_count.set('1'); rgb._tile_count_changed()
    rgb.auto_export_templates.set(False)
    rgb.optimize_enabled.set(False); rgb.alignment_enabled.set(False)
    path = tmp_path / 'black.png'; Image.new('RGB', (5, 8), 'black').save(path)
    rgb.image_path.set(str(path))
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._load(); rgb._prepare()
        error.assert_not_called()
    assert len(rgb.runs) == 3
    for run in rgb.runs:
        entry = from_rgb(run, guard.experiment.get())
        assert layout(entry['schema'], 8) == EXPECTED_BITS
        assert set(entry['schema']['always_on_sites']) == EXPECTED_FIDUCIALS
        sources = {(r['Source Plate Name'], r['Source Well']): r['Transfer Volume'] for r in run['picklist']}
        found = set()
        for site in run['replacement_plan']['sites']:
            position = location(site['name'])
            if position in EXPECTED_FIDUCIALS:
                found.add(position)
                source = site['replacement']
                assert sources[source['Source Plate Name'], source['Source Well']] == site['replacement_full_volume_nl']
        assert found == EXPECTED_FIDUCIALS
    guard.assign_unique()
    source_view, names, controlled = guard.assignment_source()
    for position in controlled:
        source_view.variables[names[position]].set(True)
        source_view.site_fractions[names[position]] = 1.0
    app.destination_wells.set('A01,A02,A03,A04')
    with patch('picklist_app.messagebox.showerror') as error:
        app.generate(Mock(), Mock())
        error.assert_not_called()
    assert layout(app.last_barcode_record['schema'], 8) == EXPECTED_BITS
    assert app.last_barcode_record['bits'] == '11111111'
    assert all(app.last_barcode_record['fractions'][site] == 1 for site in EXPECTED_FIDUCIALS)
    transfers = {}
    for row in app.last_picklist:
        key = row['Source Plate Name'], row['Source Well']
        transfers[key] = transfers.get(key, 0) + row['Transfer Volume']
    found = set()
    for site in app.last_replacement_plan['sites']:
        if location(site['name']) in controlled:
            found.add(location(site['name']))
            source = site['replacement']
            assert transfers[source['Source Plate Name'], source['Source Well']] == (
                site['replacement_full_volume_nl'] * app.last_replacement_plan['transfers_per_source'])
    assert found == controlled


def test_refreshing_unchanged_rgb_layout_preserves_manual_preview(app):
    with patch.object(app, '_invalidate_preview') as invalidate:
        app.rgb_image_view._update_scheme_controls()
        invalidate.assert_not_called()


def test_switching_to_eight_bits_removes_old_manual_corner_fiducials(app):
    guard, rgb = app.barcode_guard, app.rgb_image_view
    schema = default_barcode_schema(6)
    schema['always_on_sites'] = ['H01-12', 'H03-12', 'H13-12', 'H15-12']
    guard.apply_schema(schema, 6)
    guard.assign_unique()
    view = next(v for v in app.set_views if v.title == guard.source.get())
    unrelated = 'U-Apt_H09-03_R1'
    view.variables[unrelated].set(True)
    assert view.variables['U-Apt_H01-12_R1'].get()
    guard.count.set('8')
    guard.assign_unique()
    assert view.variables[unrelated].get()
    for site in schema['always_on_sites']:
        assert not view.variables[site_name(*site.split('-'))].get()
    for site in EXPECTED_FIDUCIALS:
        assert view.variables[site_name(*site.split('-'))].get()
    assert guard.schema == rgb.barcode_schema


def test_reset_eight_bit_layout_reserves_column_one(app):
    rgb = app.rgb_image_view
    rgb.barcode_bit_count.set('8'); rgb._bit_count_changed()
    custom = deepcopy(rgb.barcode_schema)
    custom['always_on_sites'] = []
    rgb._apply_barcode_schema(custom)
    rgb.active_row_vars['01'].set(True)
    rgb._active_canvas_changed('01')
    rgb._apply_barcode_schema(default_barcode_schema(8))
    assert '01' not in rgb._active_columns()
    assert app.barcode_guard.schema == rgb.barcode_schema
