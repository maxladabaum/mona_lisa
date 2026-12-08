from copy import deepcopy
from unittest.mock import patch

import pytest

from export_directory import choose_new_export_directory, create_named_output_directory
from test_rgb_synthesis import app


@pytest.mark.parametrize('name', ['', ' ', '.', '..', '../outside', '/absolute', 'a/b', 'a\\b', 'bad:name', 'bad\nname'])
def test_invalid_names_do_not_create_folders(tmp_path, name):
    with pytest.raises(ValueError):
        create_named_output_directory(tmp_path, name)
    assert not list(tmp_path.iterdir())


def test_existing_folder_is_never_reused(tmp_path):
    directory = create_named_output_directory(tmp_path, 'RGB run 240')
    existing = directory / 'picklist.csv'
    existing.write_text('original')
    with pytest.raises(FileExistsError):
        create_named_output_directory(tmp_path, 'RGB run 240')
    assert existing.read_text() == 'original'


@pytest.mark.parametrize('cancel_parent', [True, False])
def test_cancel_creates_nothing(tmp_path, cancel_parent):
    with patch('export_directory.filedialog.askdirectory', return_value='' if cancel_parent else str(tmp_path)), \
         patch('export_directory.ask_export_name', return_value=None) as name:
        assert choose_new_export_directory(None, tmp_path) is None
        if cancel_parent:
            name.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_invalid_and_existing_names_can_be_corrected(tmp_path):
    existing = create_named_output_directory(tmp_path, 'Existing')
    with patch('export_directory.filedialog.askdirectory', return_value=str(tmp_path)), \
         patch('export_directory.ask_export_name', side_effect=['../bad', 'Existing', 'New batch']), \
         patch('export_directory.messagebox.showerror') as error:
        output = choose_new_export_directory(None, tmp_path)
    assert output == tmp_path / 'New batch'
    assert output.is_dir() and existing.is_dir()
    assert error.call_count == 2


def test_manual_picklist_uses_chosen_named_folder_and_cancel_preserves_run(app, tmp_path):
    from test_automatic_barcodes import manual_run
    manual_run(app)
    before = deepcopy((app.storage_state, app.plate_state, app.last_picklist))
    app.output_root.set(str(tmp_path / 'unused_default'))
    parent = tmp_path / 'chosen'
    parent.mkdir()
    with patch('export_directory.filedialog.askdirectory', return_value=str(parent)), \
         patch('export_directory.ask_export_name', return_value=None), \
         patch('picklist_app.messagebox.showerror') as error:
        app._save_latest_run()
        error.assert_not_called()
    assert not app.last_run_saved
    assert (app.storage_state, app.plate_state, app.last_picklist) == before
    assert not list(parent.iterdir())
    with patch('export_directory.filedialog.askdirectory', return_value=str(parent)), \
         patch('export_directory.ask_export_name', return_value='My picklist'), \
         patch('picklist_app.messagebox.showerror') as error:
        app._save_latest_run()
        error.assert_not_called()
    assert app.last_run_saved
    assert (parent / 'My picklist' / 'picklist_combined.csv').exists()
    assert (parent / 'My picklist' / 'mixing_recipe.csv').exists()
    assert not (tmp_path / 'unused_default').exists()


def test_cancel_combined_export_preserves_storage_and_creates_nothing(app, tmp_path):
    from test_automatic_barcodes import manual_run
    manual_run(app)
    before = deepcopy((app.storage_state, app.plate_state))
    output = tmp_path / 'unused_default'
    app.output_root.set(str(output))
    with patch('export_directory.filedialog.askdirectory', return_value=str(tmp_path)), \
         patch('export_directory.ask_export_name', return_value=None), \
         patch('picklist_app.messagebox.showerror') as error:
        app._generate_combined_storage()
        error.assert_not_called()
    assert (app.storage_state, app.plate_state) == before
    assert not output.exists()
    assert not list(tmp_path.glob('*.csv'))


def test_cancel_rgb_export_leaves_prepared_batch_unsaved(app, tmp_path):
    from test_barcode_registry import prepare_rgb
    rgb = prepare_rgb(app, tmp_path)
    before = deepcopy((rgb.runs, app.storage_state, app.plate_state))
    with patch('export_directory.filedialog.askdirectory', return_value=str(tmp_path)), \
         patch('export_directory.ask_export_name', return_value=None), \
         patch('rgb_image_view.messagebox.showerror') as error:
        rgb._export()
        error.assert_not_called()
    assert not rgb.saved and not rgb.committed
    assert (rgb.runs, app.storage_state, app.plate_state) == before
    assert not list(tmp_path.glob('*/image_manifest.json'))


def test_rgb_batch_manifest_and_picklists_share_named_folder(app, tmp_path):
    from test_barcode_registry import prepare_rgb
    rgb = prepare_rgb(app, tmp_path)
    chosen_parent = tmp_path / 'Chosen exports'
    chosen_parent.mkdir()
    with patch('export_directory.filedialog.askdirectory', return_value=str(chosen_parent)), \
         patch('export_directory.ask_export_name', return_value='RGB experiment'), \
         patch('rgb_image_view.messagebox.showerror') as error:
        rgb._export()
        error.assert_not_called()
    output = chosen_parent / 'RGB experiment'
    assert rgb.saved
    assert (output / 'image_manifest.json').exists()
    assert (output / 'picklist_combined.csv').exists()
    assert len(list(output.glob('*/picklist.csv'))) == 3
