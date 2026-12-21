from copy import deepcopy
import json
from unittest.mock import Mock, patch

import pytest

import picklist_app
from barcode_registry import storage_records
from image_encoding import default_barcode_schema
from storage_rerandomize import rerandomize_storage
from test_rgb_synthesis import app
from test_automatic_barcodes import assert_binary_transfers
from test_barcode_comments import assert_saved_roles
from test_barcode_registry import entry


def stored_eight_bit_runs(app, count=3):
    guard = app.barcode_guard
    guard.apply_schema(default_barcode_schema(8), 8)
    guard.enabled.set(True)
    guard.auto_assign.set(True)
    app.manual_final_volume.set('400')
    app.max_volume.set('1000')
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    view.desired_concentration_nm.set('50')
    view.variables['U-Apt_H09-03_R1'].set(True)
    view.site_fractions['U-Apt_H09-03_R1'] = .5
    view.variables['D-Biotin_H01-01'].set(True)
    with patch('barcode_registry.random.shuffle', new=lambda values: None):
        for n in range(count):
            with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Run {}'.format(n)):
                app.generate(Mock(), Mock())
                app._add_latest_to_storage()
                error.assert_not_called()
    return app._storage_items()


def test_selected_old_codes_return_to_full_pool_and_saved_designs_match(app):
    original = stored_eight_bit_runs(app)
    reserved = entry('11111111', id='external', schema=original[0]['barcode_record']['schema'],
                     experiment=original[0]['barcode_record']['experiment'])
    app.barcode_guard.registry.reserve([reserved])
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    selected = {run['id'] for run in original[:2]}
    # The obsolete external reservation is released; the unselected third run stays protected.
    def order(values):
        values[:] = [2, 255, 1, 0, *range(3, 255)]
    updates = []
    with patch('barcode_registry.random.shuffle', side_effect=order):
        items, plates, registry = rerandomize_storage(original, selected, app.barcode_guard.registry, app.plate_state,
                                                      progress=lambda completed, text: updates.append((completed, text)))
    assert updates[0][0] == 0
    assert updates[-1][0] == len(selected)
    assert [n for n, _ in updates] == sorted(n for n, _ in updates)
    assert any('Run 1' in text for _, text in updates)
    assert [run['barcode_record']['bits'] for run in items] == ['11111111', '00000001', '00000010']
    assert next(r for r in registry['entries'] if r['id'] == 'external')['released']
    assert items[2] == original[2]
    assert len(registry['entries']) == len(before[2]['entries'])
    assert registry['events'][-1]['action'] == 'rerandomize_storage'
    for old, new in zip(original[:2], items[:2]):
        assert old['id'] == new['id']
        assert old['run_name'] == new['run_name']
        assert old['destination_wells'] == new['destination_wells']
        assert_binary_transfers(new)
        assert_saved_roles(new)
        sites = {s['name']: s for s in new['replacement_plan']['sites']}
        assert sites['U-Apt_H09-03_R1']['fraction'] == .5
        assert sites['D-Biotin_H01-01']['fraction'] == 1
    for plate, state in plates['plates'].items():
        expected = sum(row['Transfer Volume'] for run in items for row in run['picklist'] if row['Destination Plate Name'] == plate)
        assert sum(w['volume_nL'] for w in state['wells'].values()) == expected
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before


def test_save_failure_rolls_back_all_state_files(app):
    stored_eight_bit_runs(app, 1)
    app._select_all_storage()
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    real_save = picklist_app.save_json
    failed = False
    def fail_storage_once(path, value):
        nonlocal failed
        if path == picklist_app.STORAGE_STATE_PATH and not failed:
            failed = True
            raise OSError('disk full')
        real_save(path, value)
    with patch('picklist_app.messagebox.askyesno', return_value=True), \
         patch('picklist_app.save_json', side_effect=fail_storage_once), \
         patch('picklist_app.messagebox.showerror') as error:
        app._rerandomize_storage_barcodes()
        error.assert_called_once()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    for path, value in zip((picklist_app.STORAGE_STATE_PATH, picklist_app.PLATE_STATE_PATH, app.barcode_guard.registry.path), before):
        assert json.loads(path.read_text()) == json.loads(json.dumps(value))


def test_button_saves_backups_updates_clipboard_and_repeat_does_not_consume_codes(app):
    original = deepcopy(stored_eight_bit_runs(app, 2))
    app._select_all_storage()
    app._copy_selected_storage()
    for _ in range(2):
        with patch('picklist_app.messagebox.askyesno', return_value=True), patch('picklist_app.messagebox.showerror') as error:
            app.storage_rerandomize_button.invoke()
            error.assert_not_called()
        assert len(app.barcode_guard.registry.entries) == 2
        assert len({r['bits'] for r in storage_records(app._storage_items())}) == 2
        assert app.storage_clipboard == app._storage_items()
        assert not app._rerandomizing_barcodes
        assert str(app.storage_rerandomize_button['state']) == 'normal'
    saved = json.loads(picklist_app.STORAGE_STATE_PATH.read_text())
    assert [r['barcode_record']['bits'] for r in saved['items']] == [r['barcode_record']['bits'] for r in app._storage_items()]
    backups = list(picklist_app.STORAGE_STATE_PATH.parent.glob('rerandomize_backups/*/' + picklist_app.STORAGE_STATE_PATH.name))
    assert len(backups) == 2
    assert any(json.loads(p.read_text())['items'] == json.loads(json.dumps(original)) for p in backups)


def test_cancel_and_insufficient_existing_wells_are_atomic(app):
    runs = stored_eight_bit_runs(app, 1)
    app._select_all_storage()
    before = deepcopy((app.storage_state, app.plate_state, app.barcode_guard.registry.state))
    with patch('picklist_app.messagebox.askyesno', return_value=False), patch('picklist_app.messagebox.showerror') as error:
        app._rerandomize_storage_barcodes()
        error.assert_not_called()
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before
    assert not app._rerandomizing_barcodes
    limited = deepcopy(runs)
    limited[0]['replacement_plan']['max_destination_volume_ul'] = sum(r['Transfer Volume'] for r in runs[0]['picklist']) / 1000 + .1
    with patch('barcode_registry.random.shuffle', side_effect=lambda values: values.reverse()):
        with pytest.raises(ValueError, match='existing wells'):
            rerandomize_storage(limited, {limited[0]['id']}, app.barcode_guard.registry, app.plate_state)
    assert (app.storage_state, app.plate_state, app.barcode_guard.registry.state) == before


@pytest.mark.parametrize('selected_count', [1, 3])
def test_rgb_rerandomization_refreshes_full_storage_bundle(app, tmp_path, selected_count, monkeypatch):
    import csv
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from alignment_reconstruction import AlignmentModel, AlignmentSettings

    rgb = app.rgb_image_view
    rgb.auto_export_templates.set(False)
    rgb.optimize_enabled.set(False)
    rgb.alignment_enabled.set(False)
    rgb.barcode_bit_count.set('8'); rgb._bit_count_changed()
    rgb.tile_count.set('1'); rgb._tile_count_changed()
    rgb.max_volume.set('1000')
    rgb.gaussian_fwhm.set('5.5'); rgb.gaussian_exposure.set('2.3')
    source = tmp_path / 'source.png'
    Image.new('RGB', (6, 8), (100, 150, 200)).save(source)
    rgb.image_path.set(str(source))
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._load(); rgb._prepare()
        error.assert_not_called()
    assert len(rgb.runs) == 3
    model = AlignmentModel(rgb.snapshot['designs'], AlignmentSettings(), 5.5, 2.3, seed=42)
    rgb.snapshot['alignment_simulation'] = model.expected(rgb.snapshot['designs']).metadata
    rgb.snapshot['alignment_example_seed'] = 123
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._store()
        error.assert_not_called()
    before = deepcopy(app._storage_items())

    def export_folder(name):
        output = tmp_path / name; output.mkdir()
        app._select_all_storage()
        with patch('picklist_app.choose_new_export_directory', return_value=output), \
             patch('picklist_app.messagebox.showinfo'), patch('picklist_app.messagebox.showerror') as error:
            app._generate_combined_storage()
            error.assert_not_called()
        return output

    initial = export_folder('before')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'paint_analysis' / 'app'))
    from origami_composite import saved_rgb_batch_mapping
    from paint_analysis_gui import load_custom_template_metadata, logical_bit_model_from_metadata
    for iteration, first_code in enumerate((255, 200)):
        selected_ids = [run['id'] for run in before[:selected_count]]
        app.storage_tree.selection_set(selected_ids)
        def order(values):
            preferred = list(range(first_code, first_code - 3, -1))
            values[:] = preferred + [value for value in values if value not in preferred]
        with patch('barcode_registry.random.shuffle', side_effect=order), \
             patch('picklist_app.messagebox.askyesno', return_value=True), \
             patch('picklist_app.messagebox.showerror') as error:
            app._rerandomize_storage_barcodes()
            error.assert_not_called()
        assert not rgb.runs and not rgb.snapshot
        assert str(rgb.export_button['state']) == 'disabled'
        assert str(rgb.recipe_export_button['state']) == 'disabled'
        current = app._storage_items()
        codes = [run['image_design']['barcode_code'] for run in current]
        assert codes[:selected_count] == list(range(first_code, first_code - selected_count, -1))
        for old, new in zip(before, current):
            assert old['image_design']['image_sites'] == new['image_design']['image_sites']
            assert old['destination_wells'] == new['destination_wells']
            for field in ('gaussian_reconstruction', 'alignment_simulation', 'alignment_example_seed'):
                assert old[field] == new[field]
            assert [entry['code'] for entry in new['image_geometry']['codebook']] == codes
            assert_binary_transfers(new)
            assert_saved_roles(new)
        batch_id = current[0]['image_batch_id']
        assert [e['code'] for e in app.storage_state['rgb_batches'][batch_id]['geometry']['codebook']] == codes
        assert [r['barcode_record']['bits'] for r in current[selected_count:]] == [r['barcode_record']['bits'] for r in before[selected_count:]]
        persisted = json.loads(picklist_app.STORAGE_STATE_PATH.read_text())
        assert persisted['rgb_batches'] == json.loads(json.dumps(app.storage_state['rgb_batches']))
        # Export uses persisted state, without relying on the old RGB tab snapshot.
        app.storage_state = persisted
        output = export_folder('after_{}'.format(iteration))
        image = json.loads((output / 'image_manifest.json').read_text())
        storage = json.loads((output / 'storage_manifest.json').read_text())
        templates = json.loads((output / 'alignment_templates/manifest.json').read_text())
        assert len(storage['rgb_batches']) == 1  # A partial reassignment remains one complete image.
        assert not image['storage_export']['partial_batch']
        assert [d['barcode_code'] for d in image['designs']] == codes
        assert [d['code'] for d in image['geometry']['codebook']] == codes
        assert image['gaussian_reconstruction']['fwhm_nm'] == 5.5
        assert image['gaussian_reconstruction']['exposure'] == 2.3
        with (output / 'pixel_assignments.csv').open() as handle:
            assignments = list(csv.DictReader(handle))
        for run, entry in zip(current, templates['templates']):
            bits = run['barcode_record']['bits']
            assert ''.join(map(str, entry['bits'])) == bits
            metadata = load_custom_template_metadata(output / 'alignment_templates' / entry['png'])
            assert list(logical_bit_model_from_metadata(metadata)['active_bits']) == [bit == '1' for bit in bits]
            rows = [row for row in assignments if row['design'] == run['run_name']]
            assert rows and all(row['barcode_bits'] == bits for row in rows)
            record = next(r for r in storage['runs'] if r['id'] == run['id'])
            assert record['barcode'] == bits
            with (output / record['mixing_recipe']).open() as handle:
                recipe = list(csv.DictReader(handle))
            assert [float(r['Volume_uL']) for r in recipe] == pytest.approx([r['Volume_uL'] for r in run['mixing_recipe']])
        with (output / 'barcode_run_map.csv').open() as handle:
            assert {r['Barcode'] for r in csv.DictReader(handle)} == {r['barcode_record']['bits'] for r in current}
        grid = np.array([[x*9.9+(10 if x>=6 else 0), y*5.1] for x in range(12) for y in range(8)])
        names = [Path(entry['png']).stem for entry in templates['templates']]
        _, _, mappings, _ = saved_rgb_batch_mapping(image, names, grid, {})
        for name, run in zip(names, current):
            assert mappings[name]['code'] == run['barcode_record']['bits']
            for axis in ('x_shift_nm', 'y_shift_nm'):
                assert mappings[name][axis] == run['image_design'][axis]
        for filename in ('quantized_rgb.png', 'gaussian_reconstruction.png', 'alignment_example.png'):
            assert (output / filename).read_bytes() == (initial / filename).read_bytes()
