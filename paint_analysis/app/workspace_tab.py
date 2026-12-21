"""Closable application views hosted in the main notebook, never a Toplevel."""
import tkinter as tk
from tkinter import ttk


def tab_selector(parent, notebook):
    """Keep every tab reachable when the notebook's tab strip fills up."""
    button = ttk.Menubutton(parent, text='All tabs')
    menu = tk.Menu(button, tearoff=False)
    button.configure(menu=menu)

    def refresh():
        menu.delete(0, 'end')
        for tab in notebook.tabs():
            if notebook.tab(tab, 'state') == 'hidden':
                continue
            menu.add_command(label=notebook.tab(tab, 'text'),
                             command=lambda tab=tab: notebook.select(tab))

    menu.configure(postcommand=refresh)
    return button


def workspace_notebook(parent):
    node = parent
    while node is not None:
        for key in ('workspace_notebook', 'notebook'):
            notebook = vars(node).get(key)
            if isinstance(notebook, ttk.Notebook) and notebook.winfo_exists():
                return notebook
        node = getattr(node, 'master', None)
    # Standalone tools and tests can use the same tab implementation.
    root = parent.winfo_toplevel()
    notebook = ttk.Notebook(root)
    notebook.pack(fill='both', expand=True)
    root.workspace_notebook = notebook
    return notebook


class _TabContainer(ttk.Frame):
    being_destroyed = False

    def destroy(self):
        self.being_destroyed = True
        super().destroy()


class WorkspaceTab(ttk.Frame):
    """A content frame with the lifecycle API used by existing tool windows.

    The outer frame owns a Close tab header. Content is separate so callers can
    use either pack or grid. Logical parents retain ownership of child tabs.
    """
    def __init__(self, parent):
        self.workspace_parent = parent
        self.workspace_notebook = workspace_notebook(parent)
        self._previous_tab = self.workspace_notebook.select()
        self._tab_container = _TabContainer(self.workspace_notebook)
        self._destroying = False
        self._close_callback = None
        self._workspace_children = set()
        header = ttk.Frame(self._tab_container, padding=(8, 4))
        header.pack(side='top', fill='x')
        self._title_label = ttk.Label(header, text='New view')
        self._title_label.pack(side='left')
        self.close_tab_button = ttk.Button(header, text='Close tab', command=self.request_close)
        self.close_tab_button.pack(side='right')
        tab_selector(header, self.workspace_notebook).pack(side='right', padx=8)
        super().__init__(self._tab_container)
        self.pack(fill='both', expand=True)
        parent.__dict__.setdefault('_workspace_children', set()).add(self)
        self.workspace_notebook.add(self._tab_container, text='New view')
        self.workspace_notebook.select(self._tab_container)

    def title(self, text=None):
        if text is None:
            return self._title_label.cget('text')
        self._title_label.configure(text=text)
        base = text if len(text) <= 28 else text[:27]+'…'
        existing = {self.workspace_notebook.tab(tab, 'text') for tab in self.workspace_notebook.tabs()
                    if tab != str(self._tab_container)}
        label, number = base, 2
        while label in existing:
            label = f'{base} ({number})'
            number += 1
        self.workspace_notebook.tab(self._tab_container, text=label)

    def protocol(self, name, callback=None):
        if name != 'WM_DELETE_WINDOW':
            raise ValueError(f'Unsupported tab protocol: {name}')
        if callback is not None:
            self._close_callback = callback
        return self._close_callback

    def request_close(self):
        if self._close_callback is not None:
            self._close_callback()
        else:
            self.destroy()

    def lift(self, aboveThis=None):
        self.workspace_notebook.add(self._tab_container)
        self.workspace_notebook.select(self._tab_container)

    deiconify = lift

    def withdraw(self):
        self.workspace_notebook.hide(self._tab_container)

    # Window-manager hints have no effect on an in-app tab. Existing close
    # guards still control dismissal; tabs never grab input from other tabs.
    def geometry(self, value=None):
        return f'{self.winfo_width()}x{self.winfo_height()}'

    def minsize(self, *args): pass
    def resizable(self, *args): pass
    def transient(self, *args): pass
    def grab_set(self): pass
    def grab_release(self): pass

    def destroy(self):
        if self._destroying:
            return
        self._destroying = True
        for child in tuple(self._workspace_children):
            child.destroy()
        self.workspace_parent.__dict__.get('_workspace_children', set()).discard(self)
        notebook = self.workspace_notebook
        if notebook.winfo_exists():
            selected = notebook.select() == str(self._tab_container)
            if selected:
                parent_tab = getattr(self.workspace_parent, '_tab_container', None)
                target = str(parent_tab) if parent_tab is not None else self._previous_tab
                if target in notebook.tabs() and target != str(self._tab_container):
                    notebook.select(target)
            if str(self._tab_container) in notebook.tabs():
                notebook.forget(self._tab_container)
        super().destroy()
        if not self._tab_container.being_destroyed and self._tab_container.winfo_exists():
            self._tab_container.destroy()
