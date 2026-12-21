from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from image_encoding import reconstruct, site_name
from storage_rgb_export import prepare_storage_image_batches, export_storage_image_batches
from test_alignment_template_export import batch


def stored_batch():
    snapshot, runs = batch()
    for index, (design, run) in enumerate(zip(snapshot['designs'], runs)):
        run.update(id=str(index), source_run_id=str(index), image_batch_id='test',
                   image_design=deepcopy(design), image_geometry=deepcopy(snapshot['geometry']),
                   image_source='/no-longer-present/image.png', destination_wells=['A{:02d}'.format(index + 1)])
    return snapshot, runs


def export(tmp_path, runs, saved=None):
    batches = prepare_storage_image_batches(runs, saved)
    plates = [dict(destination_plate_name='Destination[1]', picklist='picklist_combined.csv')]
    recipes = ['mixing_recipes/recipe_{}.csv'.format(i) for i in range(len(runs))]
    for name in [*recipes, 'picklist_combined.csv']:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('')
    entries = export_storage_image_batches(tmp_path, batches, plates, recipes, runs)
    return entries, [json.loads((tmp_path / entry['image_manifest']).read_text()) for entry in entries]


def test_legacy_complete_bundle_loads_in_paint_and_preserves_storage(tmp_path, monkeypatch):
    _, runs = stored_batch()
    before = deepcopy(runs)
    entries, documents = export(tmp_path, runs)
    assert runs == before
    assert len(entries) == 1 and entries[0]['image_manifest'] == 'image_manifest.json'
    document = documents[0]
    assert not document['storage_export']['partial_batch']
    assert document['designs'] == [run['image_design'] for run in runs]
    assert document['quantized_rgb'] == reconstruct(document['designs'])
    for name in ('pixel_assignments.csv', 'binned_rgb.png', 'binned_rgb_physical.png',
                 'quantized_rgb.png', 'quantized_rgb_physical.png', 'gaussian_reconstruction.png',
                 'gaussian_reconstruction_density.npz', 'alignment_templates/manifest.json', 'RGB_README.txt'):
        assert (tmp_path / name).is_file()
    with np.load(tmp_path / 'gaussian_reconstruction_density.npz') as density:
        assert np.isfinite(density['density']).all()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'paint_analysis' / 'app'))
    from origami_composite import saved_rgb_batch_mapping
    grid = np.array([[x*9.9 + (10 if x >= 6 else 0), y*5.1] for x in range(12) for y in range(8)])
    templates = json.loads((tmp_path / 'alignment_templates/manifest.json').read_text())
    names = [Path(entry['png']).stem for entry in templates['templates']]
    _, codes, mappings, _ = saved_rgb_batch_mapping(document, names, grid, {})
    assert len(codes) == len(mappings) == len(runs)
    for name, design in zip(names, document['designs']):
        assert mappings[name]['code'] == ''.join(map(str, design['bits']))
        assert mappings[name]['x_shift_nm'] == design['x_shift_nm']
        assert mappings[name]['y_shift_nm'] == design['y_shift_nm']
        assert mappings[name]['color'] == {'R1 R': 'Red', 'R1 G': 'Green', 'R1 B': 'Blue'}[design['color']]


def test_partial_current_codes_override_saved_snapshot_and_renamed_designs(tmp_path):
    snapshot, runs = stored_batch()
    snapshot['binned_rgb'] = [[[10, 20, 30] for _ in range(24)] for _ in range(32)]
    selected = runs[:2]
    # Simulate stored barcode reassignment; the original header/codebook is stale.
    for run, code in zip(selected, [63, 62]):
        design = run['image_design']
        design['bits'] = [int(bit) for bit in format(code, '06b')]
        design['barcode_code'] = code
        for bit, group in zip(design['bits'], design['barcode_sites']):
            for row, column in group:
                design['site_fractions'][site_name(row, column)] = bit
        run['run_name'] = 'renamed_' + run['run_name']
    entries, documents = export(tmp_path, selected, {'test': snapshot})
    doc = documents[0]
    assert entries[0]['partial_batch']
    assert [d['barcode_code'] for d in doc['designs']] == [63, 62]
    assert [d['code'] for d in doc['geometry']['codebook']] == [63, 62]
    assert doc['geometry']['reserved_code_count'] == 62
    assert [d['name'] for d in doc['designs']] == [r['run_name'] for r in selected]
    assert doc['binned_rgb'] == snapshot['binned_rgb']
    assert all(pixel[1:] == [0, 0] for row in doc['quantized_rgb'] for pixel in row)
    assert len(doc['runs']) == 2


def test_multiple_images_and_copies_get_separate_bundles_with_valid_links(tmp_path):
    _, runs = stored_batch()
    original = runs[0]
    other = deepcopy(runs[1]); other['image_batch_id'] = 'other'
    copied = deepcopy(original)
    copied.update(id='copy', run_name='copied', copied_from_run_id=original['id'], copied_from_image_batch_id='test')
    copied.pop('image_batch_id')
    manual = dict(id='manual', run_name='manual')
    entries, documents = export(tmp_path, [original, other, copied, manual])
    assert len(entries) == 3
    for index, (entry, document) in enumerate(zip(entries, documents), 1):
        assert entry['image_manifest'] == 'rgb_batches/batch_{:02d}/image_manifest.json'.format(index)
        folder = (tmp_path / entry['image_manifest']).parent
        assert (folder / document['destination_plates'][0]['picklist']).is_file()
        assert (folder / document['storage_export']['mixing_recipes'][0]['file']).is_file()
        assert len(document['designs']) == len(document['runs']) == 1
    assert prepare_storage_image_batches([manual]) == []


def test_saved_alignment_previews_are_exported(tmp_path):
    from alignment_reconstruction import AlignmentModel, AlignmentSettings
    _, runs = stored_batch()
    matching = [runs[i]['image_design'] for i in (0, 16, 32)]
    model = AlignmentModel(matching, AlignmentSettings(), 5, 1, seed=42)
    runs = runs[:1]
    runs[0]['alignment_simulation'] = model.expected(matching).metadata
    runs[0]['alignment_example_seed'] = 123
    runs[0]['gaussian_reconstruction'] = deepcopy(runs[0]['alignment_simulation'])
    export(tmp_path, runs)
    assert all((tmp_path / name).is_file() for name in
               ('alignment_example.png', 'alignment_example_density.npz', 'ideal_alignment.png'))
    with np.load(tmp_path / 'gaussian_reconstruction_density.npz') as density:
        assert not density['density'][..., 1:].any()


@pytest.mark.parametrize('field', ['barcode_code', 'barcode_record'])
def test_inconsistent_barcode_metadata_cannot_silently_export(field):
    _, runs = stored_batch()
    if field == 'barcode_code':
        runs[0]['image_design']['barcode_code'] = 63
    else:
        runs[0]['barcode_record'] = {'bits': '111111'}
    with pytest.raises(ValueError, match='metadata disagrees'):
        prepare_storage_image_batches(runs)
