from copy import deepcopy
from unittest.mock import Mock, patch

import pytest
from PIL import Image

import picklist_app
from app_state import destination_wells
from picklist_core import ReplacementSelection, generate_picklist, calculate_mixing_volumes
from storage_copy import change_replacement_percentage, parse_replacement_percentage, available_replacement_percentages
from test_image_encoding import MIXING
from test_rgb_synthesis import app
from test_storage_copy import paste


def stored_run(tmp_path, fraction=1, capacity=2, repeats=1):
    base = tmp_path / 'base.csv'
    base.write_text('Well Position,Sequence Name,Sequence\nA01,one,AAA\nA02,two,CCC\nA03,three,GGG\n')
    replacement = tmp_path / 'replacement.csv'
    replacement.write_text('Well,Name,Sequence,Replace Well\nB01,site,TTT,A01\n')
    plan = {}
    rows = generate_picklist(base, [ReplacementSelection(replacement, ['site'], 'Replacement',
        replacement_fraction=fraction, concentration_nm=20000, desired_concentration_nm=50)],
        destination_wells(96), transfer_volume_nl=100, max_destination_volume_ul=capacity,
        transfers_per_source=repeats, replacement_plan=plan)
    mixing = deepcopy(MIXING)
    mixing['desired'][0] = 400 * repeats
    plan['mixing'] = mixing
    recipe = calculate_mixing_volumes(number_of_staples=sum(r['Transfer Volume'] for r in rows) / (100 * repeats), **mixing)
    return dict(run_name='Test run', picklist=rows, mixing_recipe=recipe, replacement_plan=plan,
                destination_plate_name='Destination[1]', destination_wells=list(dict.fromkeys(r['Destination Well'] for r in rows)),
                selection_panels=[dict(selected_names=['site'], site_fractions={'site': fraction})])


@pytest.mark.parametrize('value', ['-1', '101', 'nan', 'inf', 'abc'])
def test_invalid_percentage(value):
    with pytest.raises(ValueError, match='percentage'):
        parse_replacement_percentage(value)


@pytest.mark.parametrize('percentage,original,replacement', [(0, 100, 0), (25, 75, 250), (50, 50, 500), (75, 25, 750), (100, 0, 1000)])
@pytest.mark.parametrize('repeats', [1, 2])
def test_saved_stocks_determine_both_transfers_and_rebalanced_recipe(tmp_path, percentage, original, replacement, repeats):
    run = stored_run(tmp_path, repeats=repeats)
    before = deepcopy(run)
    # Editing depends on the stored inputs, even if the source CSVs change/disappear.
    (tmp_path / 'base.csv').unlink()
    (tmp_path / 'replacement.csv').unlink()
    updated = change_replacement_percentage(run, percentage, 96)
    assert run == before
    assert sum(r['Transfer Volume'] for r in updated['picklist'] if r['Source Well'] == 'A01') == original * repeats
    assert sum(r['Transfer Volume'] for r in updated['picklist'] if r['Source Well'] == 'B01') == replacement * repeats
    assert updated['mixing_recipe'][0]['Volume_uL'] == pytest.approx((200 + original + replacement) * repeats / 1000)
    assert sum(row['Volume_uL'] for row in updated['mixing_recipe']) == pytest.approx(400 * repeats)
    assert updated['selection_panels'][0]['site_fractions']['site'] == percentage / 100
    assert all(row['Volume_uL'] >= 0 for row in updated['mixing_recipe'])
    for component in (1, 2, 3):
        stocks = [updated['replacement_plan']['mixing'][key] for key in ('staple', 'scaffold', 'te_10x', 'magnesium', 'sodium')]
        achieved = sum(row['Volume_uL'] * stock[component] for row, stock in zip(updated['mixing_recipe'], stocks)) / (400 * repeats)
        assert achieved == pytest.approx(MIXING['desired'][component + 2])


def test_repeated_edits_from_zero_restore_replacement_and_repack_wells(tmp_path):
    run = stored_run(tmp_path, fraction=0, capacity=1)
    assert len(run['destination_wells']) == 1
    changed = change_replacement_percentage(run, 100, 96)
    assert len(changed['destination_wells']) == 2
    changed = change_replacement_percentage(changed, 50, 96)
    assert len(changed['destination_wells']) == 1
    assert next(r['Transfer Volume'] for r in changed['picklist'] if r['Source Well'] == 'B01') == 500


def test_incompatible_percentage_and_infeasible_recipe_do_not_mutate_run(tmp_path):
    run = stored_run(tmp_path)
    before = deepcopy(run)
    with pytest.raises(ValueError, match='increments'):
        change_replacement_percentage(run, 33, 96)
    assert run == before
    run['replacement_plan']['mixing']['desired'][3] = 0
    with pytest.raises(ValueError, match='TE carried'):
        change_replacement_percentage(run, 50, 96)


def test_legacy_rows_still_copy_unchanged_but_do_not_guess_missing_inputs():
    run = dict(run_name='Legacy', picklist=[{'Transfer Volume': 25}], mixing_recipe=[])
    assert change_replacement_percentage(run, None, 96) == run
    with pytest.raises(ValueError, match='Generate and store'):
        change_replacement_percentage(run, 50, 96)
    assert parse_replacement_percentage('  ') is None


def test_manual_barcode_sites_are_not_changed_by_percentage_override(tmp_path):
    from test_barcode_registry import entry
    run = stored_run(tmp_path)
    run['replacement_plan']['sites'][0]['name'] = 'U-Apt_H01-11_R1'
    run['barcode_record'] = entry()
    changed = change_replacement_percentage(run, 50, 96)
    assert changed == run


def test_manual_store_and_paste_uses_saved_settings_and_persists_percent(app):
    app.manual_final_volume.set('400')
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    view.desired_concentration_nm.set('50')
    name = 'U-Apt_H09-03_R1'
    view.variables[name].set(True)
    app.destination_wells.set('A01,A02,A03,A04')
    with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Manual'):
        app.generate(Mock(), Mock())
        app._add_latest_to_storage()
        error.assert_not_called()
    original = deepcopy(app._storage_items()[0])
    app._copy_selected_storage()
    app.manual_final_volume.set('100')
    view.desired_concentration_nm.set('25')
    app.base_path.set('source-file-changed.csv')
    paste(app, ('New plate', 96, 'A01', 50))
    copied = app._storage_items()[-1]
    assert app._storage_items()[0] == original
    assert copied['replacement_percentage'] == 50
    assert copied['replacement_plan']['sites'][0]['fraction'] == .5
    assert sum(r['Volume_uL'] for r in copied['mixing_recipe']) == pytest.approx(400)
    # A random barcode may add ON bits, so the total mix need not decrease.
    assert copied['mixing_recipe'][0]['Volume_uL'] == pytest.approx(
        sum(row['Transfer Volume'] for row in copied['picklist']) / 1000)
    reopened = picklist_app.PicklistApp()
    reopened.withdraw()
    try:
        assert reopened._storage_items()[-1]['replacement_percentage'] == 50
        assert reopened._storage_items()[-1]['replacement_plan'] == copied['replacement_plan']
    finally:
        reopened.destroy()


@pytest.mark.parametrize('initial, percentage', [(1, 0), (1, 25), (1, None), (.5, 50), (.5, None)])
def test_manual_paste_keeps_biotin_full_and_restores_older_partial_copies(app, initial, percentage):
    from test_automatic_barcodes import assert_binary_transfers
    app.manual_final_volume.set('400')
    view = next(v for v in app.set_views if v.title == 'LowConc PAINT R1')
    view.desired_concentration_nm.set('50')
    image_name = 'U-Apt_H09-03_R1'
    view.variables[image_name].set(True)
    biotin_names = {name for name in view.variables if name.startswith('D-Biotin_')}
    for name in biotin_names:
        view.variables[name].set(True)
        view.site_fractions[name] = initial
        # At 12.5 nM, biotin previously restricted the dropdown to 0/100%.
        view.site_concentrations_nm[name] = 12.5 if initial == 1 else 50
    app.destination_wells.set('A01,A02,A03,A04')
    with patch('picklist_app.messagebox.showerror') as error, patch('picklist_app.simpledialog.askstring', return_value='Biotin'):
        app.generate(Mock(), Mock())
        app._add_latest_to_storage()
        error.assert_not_called()
    original = deepcopy(app._storage_items()[0])
    assert available_replacement_percentages([original]) == [0, 25, 50, 75, 100]
    app._copy_selected_storage()
    paste(app, ('Biotin copies', 96, 'A01', percentage))
    copied = app._storage_items()[-1]
    assert app._storage_items()[0] == original
    assert_binary_transfers(copied)
    def source_key(row):
        return row['Source Plate Name'], row['Source Well']
    transfers = {}
    for row in copied['picklist']:
        key = source_key(row)
        transfers[key] = transfers.get(key, 0) + row['Transfer Volume']
    sites = {site['name']: site for site in copied['replacement_plan']['sites']}
    assert sites[image_name]['fraction'] == (1 if percentage is None else percentage / 100)
    for name in biotin_names:
        site = sites[name]
        assert site['fraction'] == 1
        assert transfers[source_key(site['replacement'])] == site['replacement_full_volume_nl']
        assert transfers.get(source_key(site['original']), 0) == 0
    panel = next(p for p in copied['selection_panels'] if p['label'] == 'D-Biotin')
    assert set(panel['selected_names']) == biotin_names
    assert all(panel['site_fractions'][name] == 1 for name in biotin_names)
    assert copied['mixing_recipe'][0]['Volume_uL'] == pytest.approx(sum(transfers.values()) / 1000)
    assert sum(row['Volume_uL'] for row in copied['mixing_recipe']) == pytest.approx(400)


def test_rgb_percentage_changes_image_sites_with_fresh_barcodes_and_unchanged_biotin(app, tmp_path):
    view = app.rgb_image_view
    view.auto_export_templates.set(False)
    view.optimize_enabled.set(False)
    view.alignment_enabled.set(False)
    view.final_volume.set('400')
    view.tile_count.set('1'); view._tile_count_changed()
    image = tmp_path / 'image.png'; Image.new('RGB', (6, 8), (255, 0, 0)).save(image)
    view.image_path.set(str(image))
    with patch('rgb_image_view.messagebox.showerror') as error:
        view._load(); view._prepare(); view._store()
        error.assert_not_called()
    original = deepcopy(app._storage_items())
    app._select_all_storage(); app._copy_selected_storage()
    paste(app, ('Adjusted RGB', 96, 'A01', 50))
    assert app._storage_items()[:3] == original
    for source, copied in zip(original, app._storage_items()[3:]):
        assert source['image_design']['bits'] != copied['image_design']['bits']
        assert source['barcode_record']['on_sites'] != copied['barcode_record']['on_sites']
        assert copied['d_biotin'] == source['d_biotin']
        def protected(rows):
            return {(r['Source Plate Name'], r['Source Well']): r['Transfer Volume'] for r in rows
                    if r.get('function') == 'biotin'}
        assert protected(source['picklist']) == protected(copied['picklist'])
        for old_site, new_site in zip(source['image_design']['image_sites'], copied['image_design']['image_sites']):
            assert new_site['replacement_fraction'] == (.5 if old_site['replacement_fraction'] > 0 else 0)
        if any(site['replacement_fraction'] > 0 for site in source['image_design']['image_sites']):
            assert 'gaussian_reconstruction' not in copied
    assert len(app.barcode_guard.registry.entries) == 6


def test_paste_percentage_dialog_offers_only_saved_volume_options(app, tmp_path):
    errors = []
    def interact():
        dialog = next(w for w in app.winfo_children() if isinstance(w, picklist_app.StoragePasteDialog))
        try:
            assert str(dialog.percentage_picker['state']) == 'readonly'
            assert tuple(dialog.percentage_picker['values']) == ('Keep original', '0%', '25%', '50%', '75%', '100%')
            assert dialog.replacement_percentage.get() == 'Keep original'
            assert dialog.validate()
            assert dialog.result[3] is None
            dialog.replacement_percentage.set('120')
            with patch('picklist_app.messagebox.showerror') as error:
                assert not dialog.validate()
                error.assert_called_once()
            dialog.replacement_percentage.set('50%')
            dialog.ok()
        except BaseException as exc:
            errors.append(exc)
            dialog.cancel()
    app.after(100, interact)
    dialog = picklist_app.StoragePasteDialog(app, 'Plate', 96, [stored_run(tmp_path)])
    assert not errors
    assert dialog.result == ('Plate', 96, 'A01', 50, '', '')


@pytest.mark.parametrize('original,replacement,minimum,expected', [
    (25, 250, 25, [0, 100]),
    (100, 1000, 25, [0, 25, 50, 75, 100]),
    (100, 100, 50, [0, 50, 100]),
    (75, 750, 25, [0, 100 / 3, 200 / 3, 100]),
    (12.5, 125, 25, [100]),
])
def test_available_percentages_obey_both_source_volumes(tmp_path, original, replacement, minimum, expected):
    from picklist_core import valid_transfer
    run = stored_run(tmp_path)
    plan = run['replacement_plan']
    plan['minimum_transfer_nl'] = minimum
    site = plan['sites'][0]
    site.update(original_full_volume_nl=original, replacement_full_volume_nl=replacement)
    before = deepcopy(run)
    options = available_replacement_percentages([run])
    assert options == pytest.approx(expected)
    for percentage in options:
        changed = change_replacement_percentage(run, percentage, 96)
        assert all(valid_transfer(row['Transfer Volume'], minimum, 25) for row in changed['picklist'])
    assert run == before


def test_options_intersect_all_copied_runs_and_site_overrides(tmp_path):
    first = stored_run(tmp_path)
    second = deepcopy(first)
    second['replacement_plan']['sites'][0].update(original_full_volume_nl=150, replacement_full_volume_nl=1500)
    assert available_replacement_percentages([first, second]) == [0, 50, 100]
    other_site = deepcopy(first['replacement_plan']['sites'][0])
    other_site.update(name='different target', original_full_volume_nl=25, replacement_full_volume_nl=250)
    first['replacement_plan']['sites'].append(other_site)
    assert available_replacement_percentages([first, second]) == [0, 100]


def test_options_ignore_barcode_fiducial_and_noneditable_sites(tmp_path):
    from test_barcode_registry import entry
    run = stored_run(tmp_path)
    protected = deepcopy(run['replacement_plan']['sites'][0])
    protected.update(name='barcode alias', position='H01-11', original_full_volume_nl=25, replacement_full_volume_nl=250)
    run['replacement_plan']['sites'].append(protected)
    run['barcode_record'] = entry()
    assert available_replacement_percentages([run]) == [0, 25, 50, 75, 100]
    changed = change_replacement_percentage(run, 50, 96)
    assert changed['replacement_plan']['sites'][1] == protected
    run['barcode_assignment'] = run.pop('barcode_record')
    assert available_replacement_percentages([run]) == [0, 25, 50, 75, 100]
    run.pop('barcode_assignment')
    protected['editable'] = False
    assert available_replacement_percentages([run]) == [0, 25, 50, 75, 100]


def test_missing_inputs_and_no_editable_sites_only_allow_keep(tmp_path):
    run = stored_run(tmp_path)
    assert available_replacement_percentages([run, {'run_name': 'Legacy'}]) == []
    run['replacement_plan']['sites'][0]['editable'] = False
    assert available_replacement_percentages([run]) == []
    assert available_replacement_percentages([]) == []


def test_fractional_percentage_labels_retain_exact_values(app, tmp_path):
    run = stored_run(tmp_path)
    run['replacement_plan']['sites'][0].update(original_full_volume_nl=75, replacement_full_volume_nl=750)
    errors = []
    def interact():
        dialog = next(w for w in app.winfo_children() if isinstance(w, picklist_app.StoragePasteDialog))
        try:
            assert '33.33333333%' in dialog.percentage_picker['values']
            dialog.replacement_percentage.set('33.33333333%')
            dialog.ok()
        except BaseException as exc:
            errors.append(exc); dialog.cancel()
    app.after(100, interact)
    dialog = picklist_app.StoragePasteDialog(app, 'Plate', 96, [run])
    assert not errors
    assert dialog.result[3] == pytest.approx(100 / 3)
    assert dialog.result[3] != float('33.33333333')
    change_replacement_percentage(run, dialog.result[3], 96)
