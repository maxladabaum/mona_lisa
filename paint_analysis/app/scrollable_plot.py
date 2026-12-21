"""A scrollable viewport that keeps Matplotlib panels at readable sizes."""
import math
import tkinter as tk
from tkinter import ttk


def minimum_plot_size(view, hitboxes, axes, available_width=1100):
    if view in ('Individual origami gallery', 'Individual site assignments') and hitboxes:
        columns = len({box[0] for box in hitboxes})
        rows = len({box[2] for box in hitboxes})
        box = hitboxes[0]
        aspect = (box[3]-box[2]) / max(1, box[1]-box[0])
        return available_width, max(700, math.ceil(rows*max(130, min(280, max(100, (available_width-100)/columns))*aspect)+220))
    rows = columns = 1
    for axis in axes:
        spec = axis.get_subplotspec()
        if spec is not None:
            grid = spec.get_gridspec()
            rows, columns = max(rows, grid.nrows), max(columns, grid.ncols)
    return available_width, max(700, rows*300)


class ScrollablePlot(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.viewport = tk.Canvas(self, highlightthickness=0, width=1, height=1)
        self.viewport.grid(row=0, column=0, sticky='nsew')
        vertical = ttk.Scrollbar(self, orient='vertical', command=self.viewport.yview)
        self.vertical = vertical
        self.scrolling_enabled = True
        vertical.grid(row=0, column=1, sticky='ns')
        self.viewport.configure(yscrollcommand=vertical.set)
        self.minimum = (1100, 700)
        self.item = None
        self.viewport.bind('<Configure>', self._resize)

    def attach(self, widget, *, follow_content=False):
        self.content = widget if follow_content else None
        if follow_content:
            widget.bind('<Configure>', self._resize, add='+')
        self.item = self.viewport.create_window(0, 0, anchor='nw', window=widget)
        for target in (widget, self.viewport):
            target.bind('<MouseWheel>', self._wheel)
            target.bind('<Shift-MouseWheel>', self._wheel)
            target.bind('<Button-4>', lambda event: self._wheel(event, direction=-1))
            target.bind('<Button-5>', lambda event: self._wheel(event, direction=1))
        self._resize()

    def bind_page_wheel(self, widget):
        # A private tag routes wheel gestures over controls and plots to the page.
        tag = f'ScrollablePageWheel{id(self)}'
        self.bind_class(tag, '<MouseWheel>', self._wheel)
        self.bind_class(tag, '<Shift-MouseWheel>', self._wheel)
        self.bind_class(tag, '<Button-4>', lambda event: self._wheel(event, direction=-1))
        self.bind_class(tag, '<Button-5>', lambda event: self._wheel(event, direction=1))
        def visit(child):
            child.bindtags((tag,) + tuple(t for t in child.bindtags() if t != tag))
            for nested in child.winfo_children():
                visit(nested)
        visit(widget)

    def set_minimum(self, width, height):
        size = (int(width), int(height))
        if size != self.minimum:
            self.minimum = size
            self._resize()

    def set_scrolling_enabled(self, enabled):
        """Fit short workflows to the viewport instead of the content minimum."""
        self.scrolling_enabled = bool(enabled)
        if enabled:
            self.vertical.grid()
        else:
            self.vertical.grid_remove()
            self.viewport.yview_moveto(0)
        self._resize()

    def _resize(self, _event=None):
        if self.item is None:
            return
        content = getattr(self, 'content', None)
        requested = (content.winfo_reqwidth(), content.winfo_reqheight()) if content is not None else (0, 0)
        width = max(1, self.viewport.winfo_width())
        height = max(self.minimum[1], self.viewport.winfo_height(), requested[1])
        if not getattr(self, 'scrolling_enabled', True):
            height = max(1, self.viewport.winfo_height())
        self.viewport.itemconfigure(self.item, width=width, height=height)
        self.viewport.configure(scrollregion=(0, 0, width, height))

    def _wheel(self, event, horizontal=False, direction=None):
        if not getattr(self, 'scrolling_enabled', True):
            return
        if direction is None:
            delta = getattr(event, 'delta', 0)
            if not delta:
                return
            direction = -max(1, int(abs(delta)/120)) if delta > 0 else max(1, int(abs(delta)/120))
        self.viewport.yview_scroll(direction, 'units')
        return 'break'


class WrappingControls(ttk.Frame):
    """Wrap a row of controls to the actual available width."""
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.configure(width=1)
        self.bind('<Configure>', self._layout)
        self.after_idle(self._layout)

    def _layout(self, _event=None):
        width = max(1, self.winfo_width())
        if width < 20:
            return
        x = y = row_height = 0
        for child in self.winfo_children():
            if isinstance(child, ttk.Label):
                child.configure(wraplength=max(60, width-12))
            w, h = min(child.winfo_reqwidth(), width-8), child.winfo_reqheight()
            if x and x+w > width:
                x = 0
                y += row_height+4
                row_height = 0
            if child.winfo_manager() == 'pack':
                child.pack_forget()
            child.place(x=x, y=y, width=w, height=h)
            x += w+6
            row_height = max(row_height, h)
        height = y+row_height+4
        if self.winfo_reqheight() != height:
            self.configure(height=height)


def parse_plot_height(value):
    """Return an explicit height, or None for automatic layout."""
    text = str(value).strip().lower()
    if text == 'auto':
        return None
    try:
        height = int(text)
    except (ValueError, TypeError):
        raise ValueError('Plot view height must be a positive whole number of pixels or auto.') from None
    if height <= 0:
        raise ValueError('Plot view height must be a positive whole number of pixels or auto.')
    return height
