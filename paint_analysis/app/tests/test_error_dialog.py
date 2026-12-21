import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
import pytest

from error_dialog import show_analysis_error
from workspace_tab import WorkspaceTab


@pytest.mark.parametrize('from_tab', [False, True])
def test_long_traceback_is_a_popup_scrollable_bounded_and_copied_in_full(from_tab):
    previous = tk._default_root
    root = tk.Tk()
    root.withdraw()
    try:
        root.notebook = ttk.Notebook(root)
        root.notebook.pack(fill='both', expand=True)
        root.notebook.add(ttk.Frame(root.notebook), text='Classification')
        parent = WorkspaceTab(root) if from_tab else root
        tabs, selected = root.notebook.tabs(), root.notebook.select()
        message = "A very long error message\n" * 100
        details = "Traceback (most recent call last):\n" + "  stack frame\n" * 1000
        dialog = show_analysis_error(parent, message, details)
        dialog.update_idletasks()
        assert isinstance(dialog, tk.Toplevel)
        assert str(dialog.transient()) == str(root)
        assert root.notebook.tabs() == tabs
        assert root.notebook.select() == selected
        assert dialog.winfo_width() <= 760
        assert dialog.winfo_height() <= 440

        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)

        widgets = list(descendants(dialog))
        text = next(widget for widget in widgets if isinstance(widget, ScrolledText))
        assert text.get("1.0", "end-1c") == f"{message}\n\n{details}"
        assert str(text.cget("state")) == "disabled"
        assert text.yview()[1] < 1.0
        buttons = {widget.cget("text"): widget for widget in widgets if isinstance(widget, ttk.Button)}
        buttons["Copy details"].invoke()
        assert root.clipboard_get() == f"{message}\n\n{details}"
        buttons["Close"].invoke()
        assert not dialog.winfo_exists()
        assert root.notebook.tabs() == tabs
        assert root.notebook.select() == selected
    finally:
        root.destroy()
        tk._default_root = previous
