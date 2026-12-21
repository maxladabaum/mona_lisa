"""Run non-Tk work while a modal progress window keeps the GUI responsive."""
from queue import Empty, SimpleQueue
from threading import Thread
import gc
import tkinter as tk
from tkinter import ttk


def run_with_progress(parent, title, total, work):
    window = tk.Toplevel(parent)
    window.title(title)
    window.transient(parent.winfo_toplevel())
    window.resizable(False, False)
    window.protocol('WM_DELETE_WINDOW', lambda: None)
    frame = ttk.Frame(window, padding=18)
    frame.pack(fill='both', expand=True)
    status = ttk.Label(frame, text='Preparing…', width=64, wraplength=460)
    status.pack(anchor='w')
    bar = ttk.Progressbar(frame, mode='determinate', maximum=max(1, total), length=460)
    bar.pack(fill='x', pady=(12, 4))
    counter = ttk.Label(frame, text='0 / {}'.format(total))
    counter.pack(anchor='e')
    window.grab_set()
    messages = SimpleQueue()
    outcome = []

    def report(completed, text):
        messages.put(('progress', (completed, text)))

    def run():
        try:
            messages.put(('done', work(report)))
        except Exception as exc:
            messages.put(('error', exc))

    def poll():
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind != 'progress':
                    outcome.append((kind, value))
                    window.grab_release()
                    window.destroy()
                    return
                completed, text = value
                bar.configure(value=completed)
                status.configure(text=text)
                counter.configure(text='{} / {}'.format(completed, total))
        except Empty:
            pass
        window.after(40, poll)

    # Dispose of unreachable Tk objects from earlier windows on the GUI thread,
    # before allocations in the worker can trigger their finalizers.
    gc.collect()
    Thread(target=run, daemon=True, name='barcode-rerandomize').start()
    window.after(40, poll)
    parent.wait_window(window)
    if not outcome:
        raise RuntimeError('The progress window closed before the operation completed.')
    kind, value = outcome[0]
    if kind == 'error':
        raise value
    return value
