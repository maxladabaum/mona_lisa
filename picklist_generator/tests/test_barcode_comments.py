from copy import deepcopy
import csv
from unittest.mock import patch

from barcode_comments import annotate_picklist_comments, annotate_run_comments
from barcode_registry import layout, location
from destination_assignment import export_plate_picklists
from test_automatic_barcodes import manual_run
from test_barcode_registry import prepare_rgb
from test_rgb_synthesis import app
from test_storage_copy import paste


def assert_saved_roles(run):
    entry = run['barcode_record']
    bits = {site: number for number, group in enumerate(layout(entry['schema'], entry['bit_count']), 1) for site in group}
    fiducials = set(entry['schema'].get('always_on_sites', []))
    sources = {}
    for row in run['picklist']:
        sources.setdefault((row['Source Plate Name'], row['Source Well']), []).append(row)
    found = set()
    for plan in (run.get('replacement_plan'), run.get('barcode_assignment')):
        for site in (plan or {}).get('sites', []):
            position = site.get('position') or location(site['name'])
            if position not in bits and position not in fiducials:
                continue
            kind = 'replacement' if entry['fractions'].get(position, 0) else 'original'
            source = site[kind]
            assert source is not None
            expected = ('Fiducial (always ON)' if position in fiducials else
                        'Barcode bit {} ({})'.format(bits[position], 'ON' if kind == 'replacement' else 'OFF; body staple'))
            assert sources[source['Source Plate Name'], source['Source Well']]
            for row in sources[source['Source Plate Name'], source['Source Well']]:
                assert row['Sample Comments'].startswith('Role: ' + expected + ' | ')
            found.add(position)
    assert found == set(bits) | fiducials


def test_annotation_uses_physical_sources_and_aliases_and_is_idempotent():
    original = dict(**{'Source Plate Name': 'Body', 'Source Well': 'P24', 'Sample Comments': 'Tab: Base | Sequence: AAA'})
    replacement = dict(**{'Source Plate Name': 'PAINT', 'Source Well': 'B03', 'Sample Comments': 'Tab: miRNA | Staple: Alias | Sequence: TTT'})
    unrelated = dict(**{'Source Plate Name': 'Biotin', 'Source Well': 'B03', 'Sample Comments': 'GGG'})
    plan = {'sites': [dict(name='Alias', position='H01-11', original=original, replacement=replacement)]}
    rows = deepcopy([original, replacement, unrelated])
    before = deepcopy(rows)
    groups = [['H01-11'], ['H03-11']]
    annotate_picklist_comments(rows, [plan], groups)
    assert rows[0]['Sample Comments'] == 'Role: Barcode bit 1 (OFF; body staple) | ' + before[0]['Sample Comments']
    assert rows[1]['Sample Comments'] == 'Role: Barcode bit 1 (ON) | ' + before[1]['Sample Comments']
    assert rows[2] == unrelated
    assert original['Sample Comments'] == rows[0]['Sample Comments']
    once = deepcopy((rows, plan))
    annotate_picklist_comments(rows, [plan], groups)
    assert (rows, plan) == once
    annotate_picklist_comments(rows, [plan], groups[::-1])
    assert 'Barcode bit 2 (ON)' in rows[1]['Sample Comments']
    assert rows[1]['Sample Comments'].count('Role:') == 1


@patch('barcode_registry.random.shuffle', new=lambda values: None)
def test_manual_comments_cover_off_bits_fiducials_and_copied_on_bits(app):
    original = manual_run(app, automatic_assignment=True)
    assert original['barcode_record']['bits'] == '0000'
    assert_saved_roles(original)
    app._copy_selected_storage()
    paste(app, ('Copies', 96, 'B01'))
    copied = app._storage_items()[-1]
    assert copied['barcode_record']['bits'] == '0001'
    assert_saved_roles(copied)
    assert any('Barcode bit 4 (ON)' in row['Sample Comments'] for row in copied['picklist'])
    assert_saved_roles(original)


def test_rgb_eight_bit_comments_survive_copy_and_csv_export(app, tmp_path):
    app.barcode_guard.count.set('8')
    rgb = prepare_rgb(app, tmp_path)
    rgb._store()
    for run in app._storage_items():
        assert_saved_roles(run)
        for row in run['picklist']:
            if row['function'] == 'biotin':
                assert row['Sample Comments'].startswith('Role: Biotin | ')
            elif '; image site)' in row['function']:
                assert 'Role:' not in row['Sample Comments']
    app._select_all_storage(); app._copy_selected_storage()
    paste(app, ('Copies', 96, 'B01'))
    copies = app._storage_items()[3:]
    for run in copies:
        assert_saved_roles(run)
    before = deepcopy(copies)
    exports = export_plate_picklists(tmp_path, copies)
    with (tmp_path / exports[0]['picklist']).open() as handle:
        exported = list(csv.DictReader(handle))
    assert [row['Sample Comments'] for row in exported] == [row['Sample Comments'] for run in copies for row in run['picklist']]
    assert copies == before
    # Historical RGB rows can be annotated from saved roles/locations, even
    # without complete synthesis plans, while leaving the stored data intact.
    legacy = deepcopy(copies[0])
    legacy.pop('replacement_plan')
    for row in legacy['picklist']:
        row['Sample Comments'] = ' | '.join(part for part in row['Sample Comments'].split(' | ') if not part.startswith('Role:'))
    legacy_before = deepcopy(legacy)
    exports = export_plate_picklists(tmp_path, [legacy])
    with (tmp_path / exports[0]['picklist']).open() as handle:
        exported = list(csv.DictReader(handle))
    assert [row['Sample Comments'] for row in exported] == [row['Sample Comments'] for row in copies[0]['picklist']]
    assert legacy == legacy_before


def test_unbarcoded_manual_runs_are_not_labeled_from_future_paste_schema(app):
    run = manual_run(app, automatic_assignment=False)
    assert run['barcode_assignment']
    assert run['barcode_record'] is None
    before = deepcopy(run)
    annotate_run_comments(run)
    assert run == before
    assert not any('Role:' in row['Sample Comments'] for row in run['picklist'])
