"""Scrollable overview of all destination plates with interactive well maps."""
import tkinter as tk
from tkinter import ttk

from app_state import destination_geometry


class DestinationPlateOverview(ttk.Frame):
    def __init__(self, parent, select_well, open_well):
        super().__init__(parent)
        self.select_well, self.open_well = select_well, open_well
        self.plates = []
        self.selected = None
        self.capacity_nl = 12500
        self.well_items = {}
        self.canvas = tk.Canvas(self, background='#f5f5f5', highlightthickness=0)
        bar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _event: self.draw())
        self.canvas.bind('<Button-1>', self._clicked)
        self.canvas.bind('<Double-1>', self._double_clicked)
        self.canvas.bind('<MouseWheel>', self._scroll)

    def _scroll(self, event):
        if event.delta:
            step = -1 if event.delta > 0 else 1
            self.canvas.yview_scroll(step * max(1, abs(event.delta) // 120), 'units')
        return 'break'

    def show_plates(self, plates, capacity_ul, selected):
        self.plates = plates
        self.capacity_nl = max(1, int(capacity_ul * 1000))
        self.selected = selected
        self.draw()

    def draw(self):
        canvas = self.canvas
        canvas.delete('all')
        self.well_items = {}
        width = max(300, canvas.winfo_width())
        across = max(1, width // 500)
        card_width = width / across
        y, row_height = 0, 0
        for index, plate in enumerate(self.plates):
            if index and index % across == 0:
                y += row_height
                row_height = 0
            left = (index % across) * card_width
            rows, columns = destination_geometry(plate['size'])
            pitch_x = (card_width - 56) / len(columns)
            pitch_y = min(30, max(17, pitch_x * .7))
            height = 83 + len(rows) * pitch_y
            row_height = max(row_height, height)
            canvas.create_rectangle(left + 6, y + 6, left + card_width - 6, y + height - 6,
                                    fill='white', outline='#c4cbd1')
            canvas.create_text(left + 16, y + 20, anchor='w', text=plate['name'],
                               width=card_width - 32, font=('TkDefaultFont', 11, 'bold'))
            visible = {'{}{:02d}'.format(row, col) for row in rows for col in columns}
            used = len(set(plate['wells']) & visible)
            canvas.create_text(left + 16, y + 40, anchor='w',
                               text='{} wells · {} used · {} available'.format(plate['size'], used, plate['size'] - used))
            for column in columns:
                canvas.create_text(left + 38 + (column - .5) * pitch_x, y + 61,
                                   text='{:02d}'.format(column), font=('TkDefaultFont', 8))
            for r, row in enumerate(rows):
                cy = y + 72 + (r + .5) * pitch_y
                canvas.create_text(left + 23, cy, text=row, font=('TkDefaultFont', 8))
                for column in columns:
                    well = '{}{:02d}'.format(row, column)
                    cx = left + 38 + (column - .5) * pitch_x
                    usage = plate['wells'].get(well)
                    entered = well in plate['entered']
                    fill = ('#f3a35c' if entered and usage is not None else '#fff2a8' if entered else
                            '#3182bd' if usage is not None and int(usage.get('volume_nL', 0)) >= self.capacity_nl else
                            '#9ecae1' if usage is not None else '#ffffff')
                    selected = self.selected == (plate['name'], well)
                    rectangle = canvas.create_rectangle(cx-pitch_x/2+1, cy-pitch_y/2+1,
                        cx+pitch_x/2-1, cy+pitch_y/2-1, fill=fill,
                        outline='#d62728' if selected else '#59636b', width=2 if selected else 1)
                    label = str(plate['labels'].get(well, well))
                    limit = max(2, int(pitch_x / 6))
                    label = label if len(label) <= limit else label[:limit-1] + '…'
                    text = canvas.create_text(cx, cy, text=label, font=('TkDefaultFont', 7))
                    self.well_items[rectangle] = self.well_items[text] = (plate['name'], well)
        canvas.configure(scrollregion=(0, 0, width, y + row_height))

    def _event_well(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for item in reversed(self.canvas.find_overlapping(x, y, x, y)):
            if item in self.well_items:
                return self.well_items[item]

    def _clicked(self, event):
        well = self._event_well(event)
        if well:
            self.select_well(*well)

    def _double_clicked(self, event):
        well = self._event_well(event)
        if well:
            self.select_well(*well)
            self.open_well()
            return 'break'
