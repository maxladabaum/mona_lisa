"""Large mapping failures must leave reconstruction controls accessible."""
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from types import SimpleNamespace

import pytest

from error_dialog import show_analysis_error
from origami_composite import reconstruction_mapping_issues
from test_composite_export_progress import window_method


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


@pytest.mark.parametrize('dismiss', ['Close', '<Escape>', '<Return>'])
def test_hundreds_of_mapping_errors_stay_scrollable_and_dismissible(dismiss):
    previous = tk._default_root
    root = tk.Tk()
    root.geometry('300x100')
    try:
        root.status = tk.StringVar(root)
        root.row_widgets = {}
        issues = [(f'design_{i:04d}', 'Choose Red, Green or Blue, or uncheck Include.')
                  for i in range(256)]
        show = window_method('show_mapping_issues', {'show_analysis_error': show_analysis_error})
        dialog = show(root, issues)
        dialog.update()
        assert dialog.title() == 'Incomplete barcode mappings'
        assert dialog.winfo_height() <= 440
        assert dialog.winfo_width() <= 760
        assert len(root.status.get()) < 200
        assert '256' in root.status.get()
        widgets = list(descendants(dialog))
        text = next(widget for widget in widgets if isinstance(widget, ScrolledText))
        details = text.get('1.0', 'end-1c')
        assert all(f'Template "{name}": {reason}' in details for name, reason in issues)
        assert text.yview()[1] < 1.0
        buttons = {widget.cget('text'): widget for widget in widgets if isinstance(widget, ttk.Button)}
        close = buttons['Close']
        assert close.winfo_ismapped()
        assert close.winfo_rooty() + close.winfo_height() <= dialog.winfo_rooty() + dialog.winfo_height()
        buttons['Copy details'].invoke()
        assert root.clipboard_get() == details
        if dismiss == 'Close':
            close.invoke()
        else:
            dialog.focus_force()
            dialog.update()
            dialog.event_generate(dismiss)
            root.update()
        assert not dialog.winfo_exists()
        assert root.winfo_exists()
    finally:
        root.destroy()
        tk._default_root = previous


def test_mapping_summary_stays_short_and_updates_after_corrections():
    summaries = []
    mappings = {f'design_{i:04d}': {'include': True, 'color': ''} for i in range(256)}
    window = SimpleNamespace(rows=mappings, mapping_values=lambda: mappings,
                             mapping_summary=SimpleNamespace(set=summaries.append))
    update = window_method('update_mapping_summary',
                           {'reconstruction_mapping_issues': reconstruction_mapping_issues})
    update(window)
    assert len(summaries[-1]) < 120
    assert '256 templates need mapping attention' in summaries[-1]
    for row in mappings.values():
        row['include'] = False
    update(window)
    assert 'All included mappings are ready' in summaries[-1]
