from copy import deepcopy
import csv
import json
from unittest.mock import patch

from image_encoding import default_barcode_schema
from storage_manifest import export_storage_manifest
from test_barcode_registry import entry, prepare_rgb
from test_rgb_synthesis import app
from test_storage_copy import sample


def export(app, output):
    app.output_root.set(str(output))
    output.mkdir(parents=True, exist_ok=True)
    with patch('picklist_app.choose_new_export_directory', return_value=output), \
         patch('picklist_app.messagebox.showinfo'), patch('picklist_app.messagebox.showerror') as error:
        app._generate_combined_storage()
        error.assert_not_called()
    return json.loads((output / 'storage_manifest.json').read_text())


def test_combined_export_maps_selected_runs_across_plates_and_preserves_zeroes(app, tmp_path):
    first = sample('Run, "one"')
    first['picklist'].extend([dict(first['picklist'][0], **{'Transfer Volume': volume}) for volume in (25, 50)])
    second = sample('Run two', ('A01',))
    second['destination_plate_name'] = 'Second plate'
    for row in second['picklist']:
        row['Destination Plate Name'] = 'Second plate'
        row['Transfer Volume'] = 200
    for run, bits in ((first, '00000001'), (second, '11111110')):
        run['barcode_record'] = entry(bits, id=run['id'], schema=default_barcode_schema(8))
    app.storage_state['items'] = [first, second, sample('Not selected', ('H12',))]
    app._refresh_storage_tree()
    app.storage_tree.selection_set(first['id'], second['id'])
    before = deepcopy(app.storage_state)
    output = tmp_path / 'export'
    manifest = export(app, output)
    assert manifest['format'] == 'origami-storage-export-v1'
    assert [r['run_name'] for r in manifest['runs']] == [first['run_name'], second['run_name']]
    assert [r['barcode'] for r in manifest['runs']] == ['00000001', '11111110']
    assert manifest['runs'][0]['barcode_record']['schema'] == first['barcode_record']['schema']
    assert manifest['runs'][0]['destination_well_volumes'] == [
        dict(destination_well='A01', transfer_count=3, transfer_volume_nl=100, transfer_volume_ul=.1),
        dict(destination_well='A02', transfer_count=1, transfer_volume_nl=50, transfer_volume_ul=.05)]
    assert manifest['runs'][0]['total_transfer_volume_nl'] == 150
    assert manifest['runs'][0]['total_transfer_volume_ul'] == .15
    by_plate = {plate['destination_plate_name']: plate for plate in manifest['destination_plates']}
    assert by_plate['Plate']['well_volumes'] == manifest['runs'][0]['destination_well_volumes']
    assert by_plate['Plate']['total_transfer_volume_nl'] == 150
    assert by_plate['Second plate']['total_transfer_volume_nl'] == 200
    assert by_plate['Second plate']['total_transfer_volume_ul'] == .2
    for original, run in zip((first, second), manifest['runs']):
        assert run['destination_wells'] == original['destination_wells']
        assert run['selection_panels'] == original['selection_panels']
        assert (output / run['picklist']).exists()
        assert (output / run['mixing_recipe']).exists()
        assert run['mixing_recipe'].startswith('mixing_recipes/')
    with (output / 'barcode_run_map.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r['Run name'], r['Barcode'], r['Destination plate'], r['Destination well']) for r in rows] == [
        (first['run_name'], '00000001', 'Plate', 'A01'),
        (first['run_name'], '00000001', 'Plate', 'A02'),
        (second['run_name'], '11111110', 'Second plate', 'A01')]
    assert [float(r['Transfer volume (nL)']) for r in rows] == [100, 50, 200]
    assert [float(r['Transfer volume (uL)']) for r in rows] == [.1, .05, .2]
    assert all(r['Mixing recipe file'].startswith('mixing_recipes/') and
               (output / r['Mixing recipe file']).is_file() for r in rows)
    # Reconcile every reported well total against the actual exported picklists.
    for plate in manifest['destination_plates']:
        with (output / plate['picklist']).open() as handle:
            transfers = list(csv.DictReader(handle))
        for well in plate['well_volumes']:
            assert well['transfer_volume_nl'] == sum(float(t['Transfer Volume']) for t in transfers
                                                    if t['Destination Well'] == well['destination_well'])
    assert app.storage_state == before
    # A later export uses the current barcode and replaces the manifest's scope.
    first['barcode_record'] = entry('01010101', id=first['id'], schema=default_barcode_schema(8))
    first['picklist'][0]['Transfer Volume'] = 75
    app.storage_tree.selection_set(first['id'])
    latest = export(app, output)
    assert len(latest['runs']) == 1
    assert latest['runs'][0]['barcode'] == '01010101'
    assert latest['runs'][0]['picklist'] == 'picklist_combined.csv'
    assert latest['runs'][0]['total_transfer_volume_nl'] == 200
    assert latest['destination_plates'][0]['total_transfer_volume_ul'] == .2
    assert len(json.loads((output / 'destination_plates.json').read_text())['destination_plates']) == 1


def test_manifest_marks_missing_barcodes_without_using_assignment_schema(app, tmp_path):
    run = sample()
    run['barcode_assignment'] = {'schema': default_barcode_schema(8)}
    app.storage_state['items'] = [run]
    app._refresh_storage_tree()
    manifest = export(app, tmp_path / 'unbarcoded')
    assert manifest['runs'][0]['barcode'] is None
    assert manifest['runs'][0]['barcode_record'] is None
    assert manifest['runs'][0]['barcode_status'] == 'not saved'


def test_rgb_legacy_design_keeps_codebook_and_saved_fractions(app, tmp_path):
    rgb = prepare_rgb(app, tmp_path)
    run = deepcopy(rgb.runs[0])
    run.pop('barcode_record', None)
    before = deepcopy(run)
    plate = run['destination_plate_name']
    manifest = export_storage_manifest(tmp_path, [run],
        [{'destination_plate_name': plate, 'picklist': 'picklist_combined.csv'}], ['recipe.csv'])
    exported = manifest['runs'][0]
    assert exported['barcode'] == ''.join(map(str, run['image_design']['bits']))
    assert exported['image_design'] == run['image_design']
    assert exported['selection_panels'] == run['selection_panels']
    assert exported['synthesis_settings']['mixing'] == run['replacement_plan']['mixing']
    assert run == before
