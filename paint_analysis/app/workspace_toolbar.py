"""Matplotlib navigation with subplot settings hosted in a workspace tab."""
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.widgets import SubplotTool

from workspace_tab import WorkspaceTab


class WorkspaceToolbar(NavigationToolbar2Tk):
    def configure_subplots(self, *args):
        existing = getattr(self, '_subplot_tab', None)
        if existing is not None and existing.winfo_exists():
            existing.lift()
            return self.subplot_tool

        parent = self.master
        while not isinstance(parent, WorkspaceTab) and parent.master is not None:
            parent = parent.master
        tab = self._subplot_tab = WorkspaceTab(parent)
        tab.title('Subplot settings')
        figure = Figure(figsize=(6, 3))
        figure.subplots_adjust(top=0.9)
        canvas = FigureCanvasTkAgg(figure, master=tab)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        self.subplot_tool = SubplotTool(self.canvas.figure, figure)
        canvas.draw_idle()

        def source_destroyed(event):
            if event.widget is self and tab.winfo_exists():
                tab.destroy()

        binding = self.bind('<Destroy>', source_destroyed, add='+')

        def tab_destroyed(event):
            if event.widget is tab:
                self._subplot_tab = None
                self.subplot_tool = None
                if self.winfo_exists():
                    self.unbind('<Destroy>', binding)

        tab.bind('<Destroy>', tab_destroyed, add='+')
        return self.subplot_tool
