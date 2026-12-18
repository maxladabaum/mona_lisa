"""Scrollable threshold contact sheet with only visible thumbnails in memory."""
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk
from threshold_sweep import threshold_text


class ThresholdGallery(ttk.Frame):
    def __init__(self, parent, sweep_tab):
        super().__init__(parent)
        self.owner = sweep_tab
        self.columns = tk.StringVar(self, 'Auto')
        self.summary = tk.StringVar(self, 'Run a sweep and build images to compare thresholds here.')
        controls = ttk.Frame(self, padding=6)
        controls.pack(fill='x')
        ttk.Label(controls, text='Columns:').pack(side='left')
        choice = ttk.Combobox(controls, textvariable=self.columns, values=('Auto', 2, 3, 4, 5, 6, 8),
                              state='readonly', width=6)
        choice.pack(side='left', padx=6)
        choice.bind('<<ComboboxSelected>>', lambda event: self.refresh())
        ttk.Button(controls, text='Build all images', command=sweep_tab.build_all).pack(side='left')
        ttk.Label(self, textvariable=self.summary, wraplength=1200, padding=(6, 0)).pack(fill='x')
        viewport = ttk.Frame(self)
        viewport.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(viewport, background='white', highlightthickness=0)
        vertical = ttk.Scrollbar(viewport, orient='vertical', command=self.scroll)
        horizontal = ttk.Scrollbar(viewport, orient='horizontal', command=self.scroll_x)
        self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        viewport.rowconfigure(0, weight=1)
        viewport.columnconfigure(0, weight=1)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        vertical.grid(row=0, column=1, sticky='ns')
        horizontal.grid(row=1, column=0, sticky='ew')
        self.canvas.bind('<Configure>', lambda event: self.refresh())
        self.canvas.bind('<Map>', lambda event: self.refresh())
        self.canvas.bind('<MouseWheel>', self.wheel)
        self.canvas.bind('<Button-4>', lambda event: self.scroll('scroll', -1, 'units'))
        self.canvas.bind('<Button-5>', lambda event: self.scroll('scroll', 1, 'units'))
        self.canvas.bind('<Button-1>', self.select)
        self._pending = None
        self._photos = []
        self._columns = 1
        self._cell_width = 220
        self._cell_height = 300
        self.bind('<Destroy>', self.on_destroy, add='+')

    def refresh(self):
        if self._pending is None and self.winfo_viewable():
            self._pending = self.after_idle(self.draw)

    def scroll(self, *args):
        self.canvas.yview(*args)
        self.refresh()

    def scroll_x(self, *args):
        self.canvas.xview(*args)
        self.refresh()

    def wheel(self, event):
        steps = -int(event.delta / 120) if abs(event.delta) >= 120 else -int(event.delta)
        self.scroll('scroll', steps, 'units')
        return 'break'

    def draw(self):
        self._pending = None
        self.canvas.delete('all')
        self._photos.clear()
        sweep, cache = self.owner.sweep, self.owner.images
        if sweep is None:
            self.summary.set('Run a sweep and build images to compare thresholds here.')
            self.canvas.configure(scrollregion=(0, 0, 1, 1))
            return
        width = max(1, self.canvas.winfo_width())
        columns = max(1, width // 220) if self.columns.get() == 'Auto' else int(self.columns.get())
        self._columns = columns
        self._cell_width = max(100, width / columns)
        total = len(sweep.thresholds)
        rows = math.ceil((total+1) / columns)
        self.canvas.configure(scrollregion=(0, 0, columns*self._cell_width, rows*self._cell_height))
        built = len(cache.images) if cache is not None else 0
        scored = len(cache.metrics) if cache is not None else 0
        self.summary.set(f'{built}/{total} threshold images built · {scored} scored. '
                         'Green = lowest scored NRMSE; blue = selected. Click a threshold for details. ' +
                         ('Measured white point per image; total RGB normalized per image.'
                          if self.owner.active_display_percentile is not None else 'Independent per-image maximum.'))
        top = self.canvas.canvasy(0)
        bottom = self.canvas.canvasy(self.canvas.winfo_height())
        first = max(0, int(top // self._cell_height)-1)
        last = min(rows, int(bottom // self._cell_height)+2)
        best = cache.best_row() if cache is not None else None
        selected = self.owner.selected.get()
        for position in range(first*columns, min(last*columns, total+1)):
            row = position-1  # The first tile is the fixed simulated reference.
            x = (position % columns)*self._cell_width
            y = (position // columns)*self._cell_height
            path = None
            if position == 0:
                title = 'Simulated reference'
                if cache is not None and cache.reference is not None:
                    title += f'\nFWHM {cache.reference.fwhm:g} nm'
                    path = cache.reference_path
                detail = 'Build an image with a loaded manifest.'
                color = '#777777'
            else:
                title = f'ON threshold {threshold_text(sweep.thresholds[row])}'
                if cache is not None:
                    path = cache.comparisons.get(row, cache.images.get(row))
                    score = cache.metrics.get(row)
                    if score is not None:
                        title += f"\nRGB NRMSE {score['nrmse_percent']:.2f}%"
                    elif path is not None:
                        title += '\nNRMSE unavailable'
                detail = cache.errors.get(row, 'Not built yet') if cache is not None else 'Not built yet'
                color = '#19813b' if row == best else ('#167bc1' if threshold_text(sweep.thresholds[row]) == selected else '#cccccc')
                if row == best:
                    title += ' · lowest'
            self.canvas.create_rectangle(x+4, y+4, x+self._cell_width-4, y+self._cell_height-4,
                                         outline=color, width=3)
            self.canvas.create_text(x+self._cell_width/2, y+32, text=title,
                                    width=self._cell_width-18, justify='center', font=('TkDefaultFont', 10))
            if path is not None:
                try:
                    array, capped = cache.display_image(None if position == 0 else row, comparison=position != 0)
                    thumbnail = Image.fromarray(array)
                    thumbnail.thumbnail((max(1, int(self._cell_width-20)), 224), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(thumbnail, master=self.canvas)
                    self._photos.append(photo)
                    self.canvas.create_image(x+self._cell_width/2, y+178, image=photo)
                    self.canvas.create_text(x+self._cell_width/2, y+282,
                        text=f'{capped:.2f}% pixels capped' if capped is not None else 'Per-image maximum',
                        font=('TkDefaultFont', 9), fill='#666666')
                    continue
                except (OSError, ValueError) as exc:
                    detail = 'Preview unavailable: ' + str(exc)
            self.canvas.create_text(x+self._cell_width/2, y+170, text=detail,
                                    width=self._cell_width-22, justify='center', fill='#666666')

    def select(self, event):
        if self.owner.sweep is None:
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        position = int(y // self._cell_height)*self._columns + int(x // self._cell_width)
        row = position-1
        if not 0 <= row < len(self.owner.sweep.thresholds):
            return
        self.owner.selected.set(threshold_text(self.owner.sweep.thresholds[row]))
        self.owner.refresh()
        scored = self.owner.images is not None and row in self.owner.images.metrics
        self.owner.views.select(self.owner.rmse_page if scored else self.owner.reconstruction_page)

    def on_destroy(self, event):
        if event.widget is self and self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
