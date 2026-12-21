"""Physical destination limits and complete RGB exports across multiple plates."""
import csv
import json
from copy import deepcopy
from unittest.mock import patch

import pytest
from PIL import Image

from app_state import destination_wells, next_unused_wells, record_transfers, unused_wells_from
from destination_assignment import (allocate_destination_plates, assign_destination_wells,
                                    automatic_destination_wells, export_plate_picklists, plate_run_groups)
from image_encoding import CHANNELS, compile_designs, geometry, prepare_runs
from picklist_core import PICKLIST_COLUMNS, valid_well_list
from test_image_encoding import SHEETS, SETTINGS, MIXING
from test_rgb_run_settings import app


@pytest.fixture(scope='module')
def rgb_designs():
    info = geometry('tiles_16x8')
    pixels = [[[255, 128, 0] for _ in range(info['columns'])] for _ in range(info['rows'])]
    return compile_designs(pixels, 25, {color: 1 for color in CHANNELS}, 'tiles_16x8')


def prepare(designs, size=96, available=None, occupied=None, capacity=12.5):
    return prepare_runs(designs, SHEETS / 'book_base.csv',
                        {color: (SHEETS / 'PAINT_R1_replace.csv', 'SourcePlate6[6]') for color in CHANNELS},
                        destination_wells(size) if available is None else available,
                        dict(SETTINGS, destination_plate_name='Destination[1]', max_destination_volume_ul=capacity),
                        MIXING, destination_plate_size=size, occupied_wells=occupied)


@pytest.mark.parametrize('count, expected', [(96, [96]), (97, [96, 1]), (192, [96, 96]), (193, [96, 96, 1])])
def test_rgb_plate_boundaries_and_csv_coverage(rgb_designs, tmp_path, count, expected):
    runs = prepare(rgb_designs[:count])
    assert [len(group) for group in plate_run_groups(runs).values()] == expected
    assert [run['run_name'] for run in runs] == [design['name'] for design in rgb_designs[:count]]
    exports = export_plate_picklists(tmp_path, runs)
    assert [entry['well_count'] for entry in exports] == expected
    assert (tmp_path / 'picklist_combined.csv').exists() == (len(expected) == 1)
    exported = []
    for entry in exports:
        with (tmp_path / entry['picklist']).open() as handle:
            rows = list(csv.DictReader(handle))
        assert {row['Destination Plate Name'] for row in rows} == {entry['destination_plate_name']}
        assert {row['Destination Well'] for row in rows} <= set(destination_wells(96))
        exported.extend(rows)
    assert exported == [{key: str(row[key]) for key in PICKLIST_COLUMNS} for run in runs for row in run['picklist']]
    if count > 96:
        assert runs[95]['destination_wells'] == ['H12']
        assert runs[96]['destination_wells'] == ['A01']
        assert runs[96]['destination_plate_name'] == 'Destination[2]'


def test_384_default_layout_is_preserved(rgb_designs):
    runs = prepare(rgb_designs[:97], size=384)
    assert list(plate_run_groups(runs)) == ['Destination[1]']
    assert runs[24]['destination_wells'] == ['B01']


def test_96_validation_and_unused_well_allocation():
    assert len(destination_wells(96)) == 96
    assert valid_well_list('a1 H12', 96) == ['A01', 'H12']
    for text in ('I01', 'A13', 'P24'):
        with pytest.raises(ValueError, match='96-well'):
            valid_well_list(text, 96)
    assert automatic_destination_wells(2, {'A12'}, 'a11', 96) == ['A11', 'B01']
    with pytest.raises(ValueError, match='Not enough'):
        automatic_destination_wells(2, (), 'H12', 96)
    state = {'plates': {'Plate': {'wells': {well: {} for well in destination_wells(96)[:-1]}}}}
    assert next_unused_wells(state, 'Plate', 3, 96) == ['H12']
    with pytest.raises(ValueError, match='96-well'):
        unused_wells_from(state, 'Plate', 'I01', 1, 96)
    with pytest.raises(ValueError, match='valid destination'):
        assign_destination_wells([{'run_name': 'test', 'destination_wells': ['A01']}], ['A13'], plate_size=96)


def test_multiwell_designs_stay_together_and_respect_all_plate_reservations(rgb_designs):
    occupied = lambda plate: {'Destination[2]': set(destination_wells(96)), 'Destination[3]': {'A01'}}.get(plate, set())
    baseline = prepare(rgb_designs[:3], capacity=1)
    runs = prepare(rgb_designs[:3], available=['H12'], occupied=occupied, capacity=1)
    assert all(run['destination_plate_name'] == 'Destination[3]' for run in runs)
    assert runs[0]['destination_wells'][0] == 'A02'
    pairs = []
    for run, original in zip(runs, baseline):
        assert len(run['destination_wells']) > 1
        assert run['mixing_recipe'] == original['mixing_recipe']
        assert len(run['picklist']) == len(original['picklist'])
        assert sum(row['Transfer Volume'] for row in run['picklist']) == sum(row['Transfer Volume'] for row in original['picklist'])
        pairs.extend((run['destination_plate_name'], well) for well in run['destination_wells'])
    assert len(set(pairs)) == len(pairs)
    state = {}
    record_transfers(state, [row for run in runs for row in run['picklist']])
    assert set(state['plates']['Destination[3]']['wells']) == {well for _, well in pairs}


def test_design_larger_than_one_plate_is_rejected_without_mutation():
    runs = [{'run_name': 'oversized', 'destination_wells': destination_wells(384)[:97]}]
    before = deepcopy(runs)
    with pytest.raises(ValueError, match='cannot fit'):
        allocate_destination_plates(runs, 'Plate', 96, destination_wells(96))
    assert runs == before


def test_rgb_ui_prepares_exports_and_stores_multiple_96_well_plates(app, tmp_path):
    view = app.rgb_image_view
    view.auto_export_templates.set(False)
    view.alignment_enabled.set(False)
    view.optimize_enabled.set(False)
    view.destination_plate_size.set('96')
    view.max_volume.set('50')  # Keep each design in one well for the 96/12 boundary check.
    view.barcode_bit_count.set('9')
    view._bit_count_changed()
    view.tile_count.set('36')
    view._tile_count_changed()
    path = tmp_path / 'image.png'
    Image.new('RGB', (24, 32), 'white').save(path)
    view.image_path.set(str(path))
    with patch('rgb_image_view.messagebox.showerror') as error:
        view._load()
        view._prepare()
        error.assert_not_called()
        assert len(view.runs) == 108
        assert [len(group) for group in plate_run_groups(view.runs).values()] == [96, 12]
        view._store()
        error.assert_not_called()
        assert len(app._storage_items()) == 108
        assert {run['destination_plate_size'] for run in app._storage_items()} == {96}
        output = tmp_path / 'export'
        with patch('rgb_image_view.filedialog.askdirectory', return_value=str(output)):
            view._export()
        error.assert_not_called()
    manifest_path = next(output.glob('*/image_manifest.json'))
    manifest = json.loads(manifest_path.read_text())
    assert [plate['well_count'] for plate in manifest['destination_plates']] == [96, 12]
    assert len(manifest['runs']) == 108
    assert not (manifest_path.parent / 'picklist_combined.csv').exists()
    assert len(list(manifest_path.parent.glob('picklist_plate_*.csv'))) == 2
    assert len(app.plate_state['plates']['Destination[1]']['wells']) == 96
    assert len(app.plate_state['plates']['Destination[2]']['wells']) == 12
    view.destination_plate_size.set('384')
    assert view.runs == []


def test_plate_size_controls_persist_independently_and_render_96_wells(app):
    import picklist_app
    app.destination_plate_size.set('96')
    app.rgb_image_view.destination_plate_size.set('384')
    app._flush_config()
    assert app.plate_view.canvas.find_withtag('H12')
    assert not app.plate_view.canvas.find_withtag('A13')
    assert not app.plate_view.canvas.find_withtag('I01')
    reopened = picklist_app.PicklistApp()
    reopened.withdraw()
    try:
        assert reopened.destination_plate_size.get() == '96'
        assert reopened.rgb_image_view.destination_plate_size.get() == '384'
    finally:
        reopened.destroy()
