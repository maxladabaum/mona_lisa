from threading import Event, get_ident
import tkinter as tk
from tkinter import ttk

import pytest

from task_progress import run_with_progress


def test_progress_updates_while_worker_runs_and_window_cleans_up():
    root = tk.Tk()
    root.withdraw()
    main_thread = get_ident()
    tick = Event()
    errors = []

    def inspect():
        try:
            window = next(w for w in root.winfo_children() if isinstance(w, tk.Toplevel))
            frame = window.winfo_children()[0]
            bar = next(w for w in frame.winfo_children() if isinstance(w, ttk.Progressbar))
            assert float(bar['value']) == 1
            assert float(bar['maximum']) == 3
            assert root.grab_current() == window
        except BaseException as exc:
            errors.append(exc)
        finally:
            tick.set()

    def work(progress):
        assert get_ident() != main_thread
        progress(1, 'One run finished')
        assert tick.wait(3), 'The Tk event loop did not run during background work'
        progress(3, 'Complete')
        return 'result'

    root.after(100, inspect)
    try:
        assert run_with_progress(root, 'Working', 3, work) == 'result'
        assert not errors
        assert not root.winfo_children()
        assert root.grab_current() is None
    finally:
        root.destroy()


def test_worker_error_closes_progress_and_returns_error_to_caller():
    root = tk.Tk()
    root.withdraw()
    def work(progress):
        progress(0, 'Starting')
        raise ValueError('No available code')
    try:
        with pytest.raises(ValueError, match='No available code'):
            run_with_progress(root, 'Working', 2, work)
        assert not root.winfo_children()
        assert root.grab_current() is None
    finally:
        root.destroy()
