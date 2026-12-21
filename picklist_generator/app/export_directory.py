"""Choose a parent and create a new, explicitly named export folder."""
from pathlib import Path
import re
from tkinter import filedialog, messagebox
from tkinter.simpledialog import askstring as ask_export_name


def create_named_output_directory(parent, name):
    name = name.strip()
    if (not name or name in ('.', '..') or name.endswith('.') or
            re.search(r'[<>:"/\\|?*\x00-\x1f]', name)):
        raise ValueError('Enter a folder name, without path separators or special characters such as /, \\, or :.')
    directory = Path(parent).expanduser() / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def choose_new_export_directory(parent, initialdir):
    folder = filedialog.askdirectory(parent=parent, title='Choose where to create the export folder',
                                     initialdir=str(initialdir))
    if not folder:
        return None
    while True:
        name = ask_export_name('Name export folder', 'New folder name:', parent=parent)
        if name is None:
            return None
        try:
            return create_named_output_directory(folder, name)
        except FileExistsError:
            messagebox.showerror('Folder already exists', 'Choose a new folder name to keep previous exports intact.', parent=parent)
        except ValueError as exc:
            messagebox.showerror('Invalid folder name', str(exc), parent=parent)
