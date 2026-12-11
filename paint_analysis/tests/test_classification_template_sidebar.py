from pathlib import Path
from unittest.mock import Mock
import tkinter as tk
from tkinter import ttk

import numpy as np

import paint_analysis_gui as gui


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def test_many_templates_keep_sidebar_bounded_and_full_list_accessible(monkeypatch):
    monkeypatch.setattr(tk, '_default_root', tk._default_root)
    monkeypatch.setenv('PAINT_ANALYSIS_DISABLE_DEVELOPMENT_CACHE', '1')
    app = gui.PaintAnalysisApp()
    app.withdraw()
    app._remember_file_dialog_dir = Mock()
    monkeypatch.setattr(gui, 'load_custom_template_image', lambda path: np.zeros((2, 2)))
    monkeypatch.setattr(gui, 'load_custom_template_metadata', lambda path: dict(
        width_px=2, height_px=2, rows=8, columns=12, spacing_x_nm=10., spacing_y_nm=5.,
        margin_nm=20., pixel_size_x_nm=150., pixel_size_y_nm=75.))
    paths = tuple(f'/templates/design_{index:04d}_long_classification_template_name.png'
                  for index in range(512))
    monkeypatch.setattr(gui.filedialog, 'askopenfilenames', lambda **kwargs: paths)
    try:
        app._show_origami_stage('Identify')
        app.update_idletasks()
        initial_height = app.origami_settings_content.winfo_reqheight()
        app._load_multiple_origami_custom_templates()
        app.update_idletasks()
        summary = app.origami_classification_template_summary_label
        assert summary.cget('text') == '512 calibrated classification templates loaded.'
        assert summary.winfo_reqheight() < 80
        assert app.origami_settings_content.winfo_reqheight() <= initial_height + 50
        assert len(app.origami_custom_templates) == 512
        assert app.origami_custom_templates[-1]['path'] == Path(paths[-1])
        assert not app.origami_template_list_button.instate(['disabled'])

        # This is also the format restored from older analysis archives. The
        # original full identity stays available without reaching the sidebar.
        original_names = app.origami_custom_template_name.get()
        assert len(original_names) > 20_000
        app.origami_custom_template_name.set(original_names)
        app.update_idletasks()
        assert summary.winfo_reqheight() < 80
        baseline = app._origami_identification_snapshot()
        app.origami_custom_templates[-1]['name'] = 'replacement template'
        app.origami_custom_template_name.set(original_names + ', replacement template')
        assert app._origami_identification_snapshot() != baseline

        app.origami_template_list_button.invoke()
        window = app.origami_template_list_window
        window.update_idletasks()
        listing = next(w for w in descendants(window) if isinstance(w, ttk.Treeview))
        rows = listing.get_children()
        assert len(rows) == 512
        assert listing.item(rows[-1], 'values') == ('replacement template', paths[-1])
        listing.see(rows[-1])
        window.update_idletasks()
        assert listing.yview()[0] > .9
        assert window.winfo_height() < 600
        # Reopening reuses a single current list, without accumulating windows.
        app.origami_template_list_button.invoke()
        assert not window.winfo_exists()
        assert app.origami_template_list_window.winfo_exists()
        app.origami_custom_templates = []
        app.origami_custom_template_name.set('No custom template loaded')
        assert app.origami_template_list_button.instate(['disabled'])
    finally:
        app.destroy()
