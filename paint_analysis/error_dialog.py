"""Error tabs with selectable, scrollable diagnostic details."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from workspace_tab import WorkspaceTab
from tkinter.scrolledtext import ScrolledText


def show_analysis_error(
    parent: tk.Misc, message: str, details: str, *, title: str = "Analysis error"
) -> WorkspaceTab:
    dialog = WorkspaceTab(parent)
    dialog.title(title)
    dialog.transient(parent)
    width = min(760, max(1, parent.winfo_screenwidth() - 80))
    height = min(440, max(1, parent.winfo_screenheight() - 120))
    dialog.geometry(f"{width}x{height}")
    dialog.columnconfigure(0, weight=1)
    dialog.rowconfigure(1, weight=1)

    # Exception messages can themselves contain many lines. The complete
    # message remains in the scrollable text and clipboard payload below.
    summary = " ".join(message.split()) or "An unexpected error occurred."
    if len(summary) > 240:
        summary = summary[:237] + "…"
    ttk.Label(dialog, text=summary, wraplength=max(1, width - 32)).grid(
        row=0, column=0, sticky="ew", padx=16, pady=(16, 8)
    )
    full_details = f"{message}\n\n{details}" if details else message
    text = ScrolledText(dialog, wrap="word", width=1, height=1)
    text.grid(row=1, column=0, sticky="nsew", padx=16, pady=8)
    text.insert("1.0", full_details)
    text.configure(state="disabled")

    buttons = ttk.Frame(dialog)
    buttons.grid(row=2, column=0, sticky="ew", padx=16, pady=(8, 16))

    def copy_details() -> None:
        dialog.clipboard_clear()
        dialog.clipboard_append(full_details)

    ttk.Button(buttons, text="Copy details", command=copy_details).pack(side="left")
    close = ttk.Button(buttons, text="Close", command=dialog.destroy)
    close.pack(side="right")
    dialog.bind("<Escape>", lambda _event: dialog.destroy())
    dialog.bind("<Return>", lambda _event: dialog.destroy())
    close.focus_set()
    return dialog
