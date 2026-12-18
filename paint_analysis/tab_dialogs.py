"""Native notification popups and tab-based interactive controls."""
import tkinter as tk
from tkinter import ttk, messagebox

from workspace_tab import WorkspaceTab


def _parent(options):
    return options.get('parent') or tk._get_default_root('open a dialog tab')


def _message(kind, title, message, options):
    # Interactive tools are frames in the notebook; native message boxes need
    # the containing application window as their owner.
    options = dict(options)
    if options.get('parent') is not None:
        options['parent'] = options['parent'].winfo_toplevel()
    return getattr(messagebox, kind)(title=title, message=message, **options)


def showinfo(title=None, message=None, **options):
    return _message('showinfo', title or 'Information', message or '', options)


def showwarning(title=None, message=None, **options):
    return _message('showwarning', title or 'Warning', message or '', options)


def showerror(title=None, message=None, **options):
    return _message('showerror', title or 'Error', message or '', options)


def askyesnocancel(title=None, message=None, **options):
    return _message('askyesnocancel', title or 'Confirm', message or '', options)


def askyesno(title=None, message=None, **options):
    return _message('askyesno', title or 'Confirm', message or '', options)


def askinteger(title, prompt, **options):
    parent = _parent(options)
    tab = WorkspaceTab(parent)
    tab.title(title)
    ttk.Label(tab, text=prompt, wraplength=650, padding=12).pack(anchor='w')
    value = tk.StringVar(tab, value=str(options.get('initialvalue', '')))
    entry = ttk.Entry(tab, textvariable=value, width=20)
    entry.pack(anchor='w', padx=12)
    error = tk.StringVar(tab)
    ttk.Label(tab, textvariable=error, padding=12).pack(anchor='w')
    result = [None]
    def accept(_event=None):
        try:
            number = int(value.get())
            if options.get('minvalue') is not None and number < options['minvalue']:
                raise ValueError(f"Enter at least {options['minvalue']}.")
            if options.get('maxvalue') is not None and number > options['maxvalue']:
                raise ValueError(f"Enter at most {options['maxvalue']}.")
        except ValueError as exc:
            error.set(str(exc) if 'Enter' in str(exc) else 'Enter a whole number.')
            return
        result[0] = number
        tab.destroy()
    controls = ttk.Frame(tab, padding=12)
    controls.pack(anchor='w')
    ttk.Button(controls, text='OK', command=accept).pack(side='left')
    ttk.Button(controls, text='Cancel', command=tab.destroy).pack(side='left', padx=6)
    entry.bind('<Return>', accept)
    entry.focus_set()
    parent.wait_window(tab)
    return result[0]


def askcolor(color=None, **options):
    parent = _parent(options)
    tab = WorkspaceTab(parent)
    tab.title(options.get('title', 'Choose color'))
    initial = color or '#ffffff'
    if isinstance(initial, (tuple, list)):
        initial = '#%02x%02x%02x' % tuple(int(v) for v in initial)
    rgb = [v/257 for v in parent.winfo_rgb(initial)]
    value = tk.StringVar(tab, value=initial)
    preview = tk.Label(tab, background=initial, width=30, height=4)
    preview.pack(anchor='w', padx=12, pady=12)
    channels = [tk.DoubleVar(tab, value=v) for v in rgb]
    def changed(_value=None):
        text = '#%02x%02x%02x' % tuple(round(v.get()) for v in channels)
        value.set(text)
        preview.configure(background=text)
    for name, variable in zip(('Red', 'Green', 'Blue'), channels):
        row = ttk.Frame(tab, padding=(12, 4))
        row.pack(anchor='w')
        ttk.Label(row, text=name, width=8).pack(side='left')
        ttk.Scale(row, from_=0, to=255, variable=variable, command=changed, length=300).pack(side='left')
    entry = ttk.Entry(tab, textvariable=value, width=20)
    entry.pack(anchor='w', padx=12, pady=8)
    error = tk.StringVar(tab)
    ttk.Label(tab, textvariable=error, padding=12).pack(anchor='w')
    result = [(None, None)]
    def accept(_event=None):
        try:
            rgb = tuple(round(v/257) for v in tab.winfo_rgb(value.get()))
        except tk.TclError:
            error.set('Enter a color name or a hexadecimal color such as #00ff80.')
            return
        result[0] = (rgb, '#%02x%02x%02x' % rgb)
        tab.destroy()
    controls = ttk.Frame(tab, padding=12)
    controls.pack(anchor='w')
    ttk.Button(controls, text='Apply', command=accept).pack(side='left')
    ttk.Button(controls, text='Cancel', command=tab.destroy).pack(side='left', padx=6)
    entry.bind('<Return>', accept)
    parent.wait_window(tab)
    return result[0]
