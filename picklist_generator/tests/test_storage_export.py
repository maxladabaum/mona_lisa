"""Source omissions preserve recipe composition and leave stored designs intact."""
import csv
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from storage_export import prepare_storage_export, source_choices, master_mix_tables
from picklist_core import calculate_mixing_volumes, parse_source2
from pathlib import Path
from test_rgb_synthesis import app


def run(name='Test', plate='Destination'):
    rows = [dict(zip(('Source Plate Name', 'Source Well', 'Destination Plate Name',
                      'Destination Well', 'Transfer Volume', 'Sample Comments'), values))
            for values in [
                ('Source1', 'A01', plate, 'A01', 100, 'Role: Fiducial (always ON)'),
                ('Source1', 'B01', plate, 'A01', 200, 'Role: Biotin'),
                ('Source2', 'A01', plate, 'A02', 300, 'Body'),
            ]]
    mixing = dict(staple=[200000, 1, 0, 0], scaffold=[400, .1, 0, 0],
                  te_10x=[0, 10, 0, 0], magnesium=[0, 0, 100, 0], sodium=[0, 0, 0, 100],
                  desired=[10, 20, 40, 1, 12, 5])
    return dict(run_name=name, destination_plate_name=plate, destination_wells=['A01', 'A02'],
                replacement_plan=dict(mixing=mixing, sites=[
                    dict(name='Test staple ' + row['Source Well'], replacement=deepcopy(row), original=None,
                         original_full_volume_nl=100, replacement_full_volume_nl=100) for row in rows[:2]]),
                picklist=rows, mixing_recipe=calculate_mixing_volumes(number_of_staples=300, **mixing))


def test_omissions_are_plate_specific_and_scale_to_recipe_aliquot():
    runs = [run(), run('Second', 'Other destination')]
    before = deepcopy(runs)
    result = prepare_storage_export(runs, {('Source1', 'a1'), ('Source1', 'B01')})
    assert runs == before
    for original, exported in zip(runs, result):
        assert exported['picklist'] == original['picklist'][2:]
        assert exported['mixing_recipe'][0]['Volume_uL'] == pytest.approx(.15)
        additions = exported['mixing_recipe'][1:3]
        assert [r['Volume_uL'] for r in additions] == pytest.approx([.05, .1])
        assert all('Master mix staple (200 uM): Source1' in r['Reagent'] for r in additions)
        assert [r['Volume_uL'] for r in exported['mixing_recipe'][3:]] == pytest.approx([r['Volume_uL'] for r in original['mixing_recipe'][1:]])
        assert sum(r['Volume_uL'] for r in exported['mixing_recipe']) == pytest.approx(10)
        assert exported['source_exclusions']['omitted_transfers'] == original['picklist'][:2]


def test_default_export_and_unmatched_sources_preserve_contents():
    original = [run()]
    assert prepare_storage_export(original) == original
    assert prepare_storage_export(original, {('Other', 'A01')}) == original
    assert len(source_choices(original)) == 3
    assert 'Fiducial' in source_choices(original)[0][1]


def test_conflicts_are_detected_before_excluding_the_conflicting_well():
    first, second = run(), run('Second')
    second['picklist'] = [second['picklist'][0]]
    with pytest.raises(ValueError, match='both use destination'):
        prepare_storage_export([first, second], {('Source1', 'A01')})


def test_invalid_exclusions_and_recipe_fail_without_mutation():
    original = [run()]
    before = deepcopy(original)
    with pytest.raises(ValueError, match='every transfer'):
        prepare_storage_export(original, {('Source1', 'A01'), ('Source1', 'B01'), ('Source2', 'A01')})
    assert original == before
    original[0]['mixing_recipe'] = [{'Reagent': 'Water', 'Volume_uL': 10}]
    with pytest.raises(ValueError, match='expected one'):
        prepare_storage_export(original, {('Source1', 'A01')})


def test_combined_export_files_and_cancellation(tmp_path):
    from picklist_app import PicklistApp
    runs = [run(), run('Second', 'Other destination')]
    before = deepcopy(runs)
    app = SimpleNamespace(_selected_storage_items=lambda: runs,
                          storage_state={},
                          _shared_export_directory=Mock(return_value=tmp_path),
                          output_root=Mock(get=Mock(return_value=str(tmp_path))),
                          storage_omit_sources=Mock(get=Mock(return_value=True)),
                          storage_status=Mock())
    with patch('picklist_app.choose_excluded_sources', return_value=None), \
         patch('picklist_app.messagebox.showerror') as error:
        PicklistApp._generate_combined_storage(app)
        error.assert_not_called()
        app._shared_export_directory.assert_not_called()
    with patch('picklist_app.choose_excluded_sources', return_value={('Source1', 'A01'), ('Source1', 'B01')}), \
         patch('picklist_app.choose_new_export_directory', return_value=tmp_path), \
         patch('picklist_app.messagebox.showinfo'), patch('picklist_app.messagebox.showerror') as error:
        PicklistApp._generate_combined_storage(app)
        error.assert_not_called()
    manifest = json.loads((tmp_path / 'storage_manifest.json').read_text())
    for record in manifest['runs']:
        assert record['total_transfer_volume_nl'] == 300
        assert record['destination_wells'] == ['A01', 'A02']
        assert record['destination_well_volumes'][0]['transfer_volume_nl'] == 0
        assert len(record['source_exclusions']['sources']) == 2
        with (tmp_path / record['picklist']).open() as handle:
            transfers = list(csv.DictReader(handle))
        assert [(r['Source Plate Name'], r['Source Well']) for r in transfers] == [('Source2', 'A01')]
        with (tmp_path / record['mixing_recipe']).open() as handle:
            recipe = list(csv.DictReader(handle))
        assert sum(float(r['Volume_uL']) for r in recipe) == pytest.approx(10)
    with (tmp_path / 'barcode_run_map.csv').open() as handle:
        assert [float(r['Transfer volume (nL)']) for r in csv.DictReader(handle)] == [0, 300, 0, 300]
    assert runs == before
    assert manifest['master_mix']['run_count'] == 2
    assert manifest['master_mix']['destination_well_count'] == 4
    assert manifest['master_mix']['total_manual_additions_ul'] == pytest.approx(19.7)
    with (tmp_path / 'master_mix_recipe.csv').open() as handle:
        master = list(csv.DictReader(handle))
    assert sum(float(row['Total required (uL)']) for row in master) == pytest.approx(19.7)
    for row in master:
        assert float(row['Common mix batch 125% (uL)']) == pytest.approx(1.25 * float(row['Common mix batch (uL)']))
    assert sum(float(row['Common mix batch 125% (uL)']) for row in master) == pytest.approx(
        manifest['master_mix']['common_mix_batch_125_percent_ul'])
    assert manifest['master_mix']['common_mix_optional_excess_percent'] == 25
    assert not any(row['Reagent'] == 'Staple mix (from picklist)' for row in master)
    assert (tmp_path / 'master_mix_per_run.csv').exists()
    assert (tmp_path / 'master_mix_README.txt').exists()


def test_200um_conversion_preserves_dna_buffer_and_final_volume():
    original = run()
    for site in original['replacement_plan']['sites']:
        site['replacement_full_volume_nl'] = 1000  # Original sources are 20 µM.
    exported = prepare_storage_export([original], {('Source1', 'A01'), ('Source1', 'B01')})[0]
    recipe = exported['mixing_recipe']
    additions = exported['source_exclusions']['sources']
    assert [r['recipe_volume_ul'] for r in additions] == pytest.approx([.005, .01])
    assert all(r['original_stock_um'] == 20 and r['stock_concentration_um'] == 200 for r in additions)
    assert sum(r['Volume_uL'] for r in recipe) == pytest.approx(10)
    # Source DNA amount is conserved (stock uM * aliquot uL).
    assert .15 * 20 == pytest.approx(sum(r['recipe_volume_ul'] * 200 for r in additions))
    old = {r['Reagent']: r['Volume_uL'] for r in original['mixing_recipe']}
    new = {r['Reagent']: r['Volume_uL'] for r in recipe}
    assert new['10X TE'] - old['10X TE'] == pytest.approx(.135 / 10)
    assert new['DI Water'] - old['DI Water'] == pytest.approx(.135 * .9)
    assert (.15 + .015) + new['Scaffold'] * .1 + new['10X TE'] * 10 == pytest.approx(10)


@pytest.mark.parametrize('filename,source_plate,source_well,stock_plate', [
    ('lowconc_D_biotin_additions.csv', 'Book_Ref_20uM[8]', 'P17', 'SourcePlate5[5]'),
    ('PAINT_R1_replace.csv', 'R1_PAINT_20uM[7]', 'B02', 'SourcePlate6[6]'),
])
def test_known_200um_stock_wells(filename, source_plate, source_well, stock_plate):
    original = run()
    row = parse_source2(Path(__file__).resolve().parents[1] / 'replacement_sheets' / filename)[0][0]
    source = original['picklist'][0]
    source.update({'Source Plate Name': source_plate, 'Source Well': source_well,
                   'Sample Comments': 'Staple: {} | Sequence: {}'.format(row['Name'], row['Sequence'])})
    site = original['replacement_plan']['sites'][0]
    site.update(name=row['Name'], replacement=deepcopy(source), replacement_full_volume_nl=1000)
    addition = prepare_storage_export([original], {(source_plate, source_well)})[0]['source_exclusions']['sources'][0]
    assert addition['stock_plate_name'] == stock_plate
    assert addition['stock_well'] == 'B02'
    assert addition['recipe_volume_ul'] == pytest.approx(.005)
    assert addition['source_plate_name'] == source_plate
    assert addition['source_well'] == source_well


def test_unknown_concentration_is_rejected_and_unknown_stock_location_is_explicit():
    original = run()
    original['replacement_plan']['sites'][0]['replacement_full_volume_nl'] = 1000
    addition = prepare_storage_export([original], {('Source1', 'A01')})[0]['source_exclusions']['sources'][0]
    assert addition['stock_plate_name'] == addition['stock_well'] == ''
    assert 'not recorded' in addition['stock_note']
    original['replacement_plan'].pop('mixing')
    with pytest.raises(ValueError, match='lacks saved stock/mixing'):
        prepare_storage_export([original], {('Source1', 'A01')})


def test_batch_totals_common_mix_and_topups_count_each_pooled_run_once():
    first, second = run(), run('Other', 'Second plate')
    # A source used only by one run must stay out of the shared mix.
    exported = prepare_storage_export([first, second], {('Source1', 'A01')})
    exported[1]['mixing_recipe'][-1]['Volume_uL'] -= 1
    exported[1]['mixing_recipe'][1]['Volume_uL'] = 0
    tables = master_mix_tables(exported)
    for row in tables['rows']:
        assert row['Common mix batch (uL)'] == pytest.approx(2 * row['Common mix per run (uL)'])
        assert row['Common mix batch 125% (uL)'] == pytest.approx(1.25 * row['Common mix batch (uL)'])
        assert row['Total required (uL)'] == pytest.approx(row['Common mix batch (uL)'] + row['Additional across runs (uL)'])
    staple = next(row for row in tables['rows'] if row['Stock concentration (uM)'] == 200)
    assert staple['Common mix batch (uL)'] == 0
    assert staple['Total required (uL)'] == pytest.approx(.05)
    water = next(row for row in tables['rows'] if row['Reagent'] == 'DI Water')
    assert water['Additional across runs (uL)'] == pytest.approx(1)
    for recipe in exported:
        total = sum(row['Volume_uL'] for row in recipe['mixing_recipe'] if row['Reagent'] != 'Staple mix (from picklist)')
        allocations = [row for row in tables['per_run'] if row['Run'] == recipe['run_name']]
        assert sum(row['From common mix (uL)'] + row['Add separately (uL)'] for row in allocations) == pytest.approx(total)
    assert tables['summary']['run_count'] == 2
    assert tables['summary']['destination_well_count'] == 4


def test_rgb_image_storage_exports_200um_master_mix(app, tmp_path):
    from PIL import Image
    from test_rgb_fiducials import schema
    from storage_export import source_key

    rgb = app.rgb_image_view
    rgb.auto_export_templates.set(False)
    rgb.optimize_enabled.set(False)
    rgb.alignment_enabled.set(False)
    rgb.tile_count.set('1')
    rgb._tile_count_changed()
    rgb.active_row_vars['01'].set(False)
    rgb._active_canvas_changed('01')
    rgb._apply_barcode_schema(schema())
    path = tmp_path / 'rgb.png'
    Image.new('RGB', (5, 8), (100, 150, 200)).save(path)
    rgb.image_path.set(str(path))
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._load()
        rgb._prepare()
        error.assert_not_called()
    assert len(rgb.runs) == 3
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb._store()
        error.assert_not_called()
    stored = deepcopy(app._storage_items())
    choices = source_choices(stored)
    fiducials = {key for key, comments in choices if 'Role: Fiducial (always ON)' in comments}
    biotin = {key for key, comments in choices if 'Role: Biotin' in comments}
    assert fiducials and len(biotin) == 8
    excluded = fiducials | biotin
    app._select_all_storage()
    app.storage_omit_sources.set(True)
    output = tmp_path / 'rgb_master_mix'
    output.mkdir()
    app.output_root.set(str(output))
    with patch('picklist_app.choose_excluded_sources', return_value=excluded), \
         patch('picklist_app.choose_new_export_directory', return_value=output), \
         patch('picklist_app.messagebox.showinfo'), patch('picklist_app.messagebox.showerror') as error:
        app._generate_combined_storage()
        error.assert_not_called()
    manifest = json.loads((output / 'storage_manifest.json').read_text())
    assert manifest['master_mix']['run_count'] == 3
    image_manifest = json.loads((output / manifest['rgb_batches'][0]['image_manifest']).read_text())
    assert len(image_manifest['designs']) == 3
    assert image_manifest['designs'] == [r['image_design'] for r in stored]
    assert not list(output.glob('*/picklist.csv'))  # No duplicate, unfiltered RGB transfers.
    for original, exported in zip(stored, manifest['runs']):
        assert exported['image_design'] == original['image_design']
        with (output / exported['picklist']).open() as handle:
            assert not any(source_key(row) in excluded for row in csv.DictReader(handle))
        additions = exported['source_exclusions']['sources']
        assert all(row['stock_concentration_um'] == 200 for row in additions)
        assert all(row['stock_plate_name'] and row['stock_well'] for row in additions)
        for row in additions:
            old_volume = row['omitted_transfer_volume_nl'] / 1000
            assert row['recipe_volume_ul'] * 200 == pytest.approx(old_volume * row['original_stock_um'])
        with (output / exported['mixing_recipe']).open() as handle:
            total = sum(float(row['Volume_uL']) for row in csv.DictReader(handle))
        assert total == pytest.approx(sum(row['Volume_uL'] for row in original['mixing_recipe']))
    with (output / 'master_mix_recipe.csv').open() as handle:
        total = sum(float(row['Total required (uL)']) for row in csv.DictReader(handle))
    assert total == pytest.approx(manifest['master_mix']['total_manual_additions_ul'])
    assert app._storage_items() == stored


@pytest.mark.parametrize('cancel', [False, True])
def test_source_chooser_preserves_omissions_across_filters(cancel):
    import tkinter as tk
    from tkinter import ttk
    from storage_export import choose_excluded_sources
    root = tk.Tk()
    root.withdraw()
    errors = []

    def interact():
        try:
            dialog = next(w for w in root.winfo_children() if isinstance(w, tk.Toplevel))
            dialog.query.set('Fiducial')
            assert len(dialog.tree.get_children()) == 1
            dialog.select_shown()
            dialog.query.set('Biotin')
            dialog.select_shown()
            assert dialog.selected == {('Source1', 'A01'), ('Source1', 'B01')}
            dialog.query.set('Source2')
            assert len(dialog.tree.get_children()) == 1
            if cancel:
                dialog.cancel()
            else:
                dialog.ok()
        except BaseException as exc:
            errors.append(exc)
            root.destroy()

    root.after(100, interact)
    try:
        result = choose_excluded_sources(root, [run()])
        assert not errors
        assert result == (None if cancel else {('Source1', 'A01'), ('Source1', 'B01')})
    finally:
        if root.winfo_exists():
            root.destroy()
