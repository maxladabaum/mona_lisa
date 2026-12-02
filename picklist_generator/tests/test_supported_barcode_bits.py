from copy import deepcopy
import json
from unittest.mock import patch

import pytest

import picklist_app
from barcode_registry import BarcodeRegistry, record
from barcode_template_schema import from_template, to_template
from image_encoding import BARCODE_SCHEMA_KEYS, SELECTABLE_SCHEMES, default_barcode_schema
from rgb_image_view import EncodingComparison
from storage_copy import assign_fresh_barcodes
from test_rgb_synthesis import app


def test_both_readonly_selectors_offer_only_supported_counts(app):
    rgb, guard = app.rgb_image_view, app.barcode_guard
    for widget in (rgb.bit_count_picker, guard.bit_count_picker):
        assert tuple(map(str, widget['values'])) == ('4', '5', '6', '7', '8')
        assert str(widget['state']) == 'readonly'
    for count in ('4', '5', '6', '7', '8'):
        rgb.barcode_bit_count.set(count); rgb._bit_count_changed()
        assert guard.count.get() == count
        assert all(SELECTABLE_SCHEMES[key].bit_count == int(count) for key in rgb._display_scheme_ids)


@pytest.mark.parametrize('count', ['2', '3', '9', '48', 'bad'])
def test_manual_invalid_count_restores_shared_selection(app, count):
    rgb, guard = app.rgb_image_view, app.barcode_guard
    before = deepcopy(rgb.barcode_schema)
    with patch('rgb_image_view.messagebox.showerror') as error:
        guard.count.set(count)
        error.assert_called_once()
    assert guard.count.get() == rgb.barcode_bit_count.get() == '6'
    assert guard.schema == rgb.barcode_schema == before


@pytest.mark.parametrize('count', [2, 3, 9, 48])
def test_unsupported_schema_and_template_imports_are_rejected_without_changes(app, count):
    rgb, guard = app.rgb_image_view, app.barcode_guard
    key = BARCODE_SCHEMA_KEYS[count]
    legacy = default_barcode_schema(count)
    payload = dict(version=1, name='Unsupported', **{key: legacy[key]})
    before = deepcopy(rgb.barcode_schema)
    for apply in (rgb._apply_schema_payload, guard.apply_schema):
        with pytest.raises(ValueError, match='4, 5, 6, 7, or 8'):
            apply(payload)
    with pytest.raises(ValueError, match='4, 5, 6, 7, or 8'):
        from_template(to_template(legacy, count))
    assert guard.schema == rgb.barcode_schema == before
    assert guard.count.get() == rgb.barcode_bit_count.get() == '6'


def test_nine_bit_scheme_cannot_be_selected_or_offered_in_comparison(app):
    rgb = app.rgb_image_view
    previous = rgb._scheme_id()
    with patch('rgb_image_view.messagebox.showerror') as error:
        rgb.scheme.set(SELECTABLE_SCHEMES['nine_fixed_16x8'].label)
        error.assert_called_once()
    assert rgb._scheme_id() == previous
    comparison = EncodingComparison(rgb)
    try:
        assert comparison.buttons
        assert all(SELECTABLE_SCHEMES[key].bit_count in (4, 5, 6, 7, 8) for key in comparison.buttons)
    finally:
        comparison.destroy()


@pytest.mark.parametrize('saved_scheme', ['nine_fixed_16x8', 'bits_48_fixed_tiles_1x1', 'bits_2_fixed_tiles_1x1'])
def test_unsupported_saved_settings_reopen_with_supported_count(tmp_path, monkeypatch, saved_scheme):
    for name in ('CONFIG_PATH', 'PLATE_STATE_PATH', 'STORAGE_STATE_PATH'):
        monkeypatch.setattr(picklist_app, name, tmp_path / (name + '.json'))
    picklist_app.CONFIG_PATH.write_text(json.dumps(dict(image_encoding_scheme=saved_scheme, manual_barcode_bits=9)))
    instance = picklist_app.PicklistApp(); instance.withdraw()
    try:
        rgb, guard = instance.rgb_image_view, instance.barcode_guard
        assert int(guard.count.get()) in (4, 5, 6, 7, 8)
        assert guard.count.get() == rgb.barcode_bit_count.get()
        assert instance.config['image_encoding_scheme'] == rgb._scheme_id()
    finally:
        instance.destroy()


def test_paste_cannot_resynthesize_unsupported_stored_barcode(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    legacy = record(default_barcode_schema(), 9, {}, 'Pool', 'new', 'Legacy')
    run = dict(source_run_id='new', run_name='Legacy copy', barcode_record=legacy,
               replacement_plan={'mixing': {'saved': True}})
    before = deepcopy(run)
    with pytest.raises(ValueError, match='4, 5, 6, 7, or 8'):
        assign_fresh_barcodes([run], registry, [], 96)
    assert run == before
    assert registry.entries == []
