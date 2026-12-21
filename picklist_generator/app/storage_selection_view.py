"""Read-only diagrams of the selection snapshots saved with stored runs."""
import tkinter as tk
from tkinter import ttk

from barcode_registry import layout, location
from image_encoding import selection_panel
from selection_snapshots import merged_selection_panels


class StorageSelectionView(ttk.LabelFrame):
    def __init__(self, master):
        super().__init__(master, text="Saved extension diagram", padding=8)
        self.run = None
        self.panels = []
        self.title = tk.StringVar(value="Select a stored row to view its extensions.")
        ttk.Label(self, textvariable=self.title).pack(fill="x")
        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=4)
        ttk.Label(controls, text="Extension panel").pack(side="left")
        self.panel_choice = ttk.Combobox(controls, state="disabled", width=48)
        self.panel_choice.pack(side="left", padx=8)
        self.panel_choice.bind("<<ComboboxSelected>>", lambda _event: self.draw())
        ttk.Label(controls, text="Filled = selected • Brightness = replacement % • Amber = barcode • Purple = fiducial").pack(side="left")
        self.canvas = tk.Canvas(self, height=245, background="#15191d", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.detail = tk.StringVar(value="Hover over a site for its sequence, percentage, and target concentration.")
        ttk.Label(self, textvariable=self.detail).pack(fill="x", pady=(4, 0))

    def show_run(self, run):
        self.run = run
        panels = merged_selection_panels((run or {}).get('selection_panels', []),
                                        ((run or {}).get('barcode_assignment') or {}).get('panels', []))
        self.panels = [panel for panel in panels
                       if panel.get("rows") and panel.get("columns")]
        if not self.panels and (run or {}).get("image_design"):
            self.panels = [selection_panel(run["image_design"])]
        if run:
            self.title.set("{} • {} • {}".format(run.get("run_name", "Stored run"),
                           run.get("destination_plate_name", ""), ", ".join(run.get("destination_wells", []))))
        else:
            self.title.set("Select a stored row to view its extensions.")
        self.panel_choice.configure(values=["{} — {}".format(p.get("group", ""), p.get("label", ""))
                                            for p in self.panels],
                                    state="readonly" if self.panels else "disabled")
        self.panel_choice.set("")
        if self.panels:
            self.panel_choice.current(0)
        self.draw()

    def _roles(self, panel):
        # Barcode sites live on the U-Apt/U-PAINT face, never on biotin or
        # another extension that happens to share the same row and column.
        names = panel.get("selected_names", [])
        if not any(location(name) for name in names):
            return {}
        record = self.run.get("barcode_record")
        design = self.run.get("image_design", {})
        if record:
            groups = layout(record["schema"], record["bit_count"])
            fiducials = record["schema"].get("always_on_sites", [])
        else:
            groups = [["-".join(site) for site in group] for group in design.get("barcode_sites", [])]
            fiducials = ["-".join(site) for site in design.get("always_on_sites", [])]
        roles = {site: "Barcode bit {}".format(i) for i, group in enumerate(groups, 1) for site in group}
        roles.update({site: "Fiducial" for site in fiducials})
        return roles

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        self.detail.set("Hover over a site for its sequence, percentage, and target concentration.")
        if not self.panels:
            canvas.create_text(24, 30, anchor="nw", fill="#eeeeee", text=(
                "No selection diagram was saved with this run." if self.run else "Select a stored row to view its extensions."))
            return
        panel = self.panels[max(0, self.panel_choice.current())]
        # Saved columns are already in display order, including mirrored panels.
        rows, columns = list(map(str, panel["rows"])), list(map(str, panel["columns"]))
        selected = {tuple(map(str, p)) for p in panel.get("selected", []) if isinstance(p, (list, tuple)) and len(p) == 2}
        active = {tuple(map(str, p)) for p in panel.get("active", [])}
        names = {tuple(map(str, p)): name for p, name in zip(panel.get("selected", []), panel.get("selected_names", []))
                 if isinstance(p, (list, tuple)) and len(p) == 2}
        fractions, targets = panel.get("site_fractions", {}), panel.get("site_concentrations_nm", {})
        roles = self._roles(panel)
        pitch_x, pitch_y = float(panel.get("spacing_x_nm") or 9.9), float(panel.get("spacing_y_nm") or 5.1)
        xs = [i * pitch_x + (10 if len(columns) == 12 and i >= 6 else 0) for i in range(len(columns))]
        ys = [i * pitch_y for i in range(len(rows))]
        width, height = max(300, canvas.winfo_width()), max(160, canvas.winfo_height())
        scale = min((width - 100) / (xs[-1] + pitch_x), (height - 55) / (ys[-1] + pitch_y), 7)
        radius = min(pitch_x, pitch_y) * scale * .40
        left, top = 60, 34
        color = {"R1 R": (255, 70, 70), "R1 G": (40, 255, 90), "R1 B": (90, 130, 255)}.get(panel.get("group"), (0, 255, 255))
        for c, column in enumerate(columns):
            canvas.create_text(left + xs[c] * scale, 14, text=column, fill="#eeeeee")
        for r, row in enumerate(rows):
            y = top + ys[r] * scale
            canvas.create_text(left - 24, y, text=row, anchor="e", fill="#eeeeee")
            for c, column in enumerate(columns):
                x, position = left + xs[c] * scale, (row, column)
                name = names.get(position, "")
                fraction = float(fractions.get(name, 1)) if position in selected else 0
                shade = max(0, min(1, fraction))
                fill = "#{:02x}{:02x}{:02x}".format(*(round(bg + (fg - bg) * shade) for bg, fg in zip((21, 25, 29), color)))
                role = "Biotin" if name.startswith("D-Biotin_") else roles.get("-".join(position), "Extension")
                tag = "site_{}_{}".format(row, column)
                outline = "#c084fc" if role == "Fiducial" else "#ffbf47" if role.startswith("Barcode") else "#88949f"
                canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=fill, outline=outline,
                                   width=2 if role != "Extension" else 1, tags=(tag, "selected" if position in selected else "unselected"))
                if position not in active and position not in selected:
                    canvas.create_line(x-radius/2, y, x+radius/2, y, fill="#64707b", tags=tag)
                detail = "{} — {} | {}".format("-".join(position), role, name or "Not selected")
                if position in selected:
                    detail += " | {:g}% replacement".format(fraction * 100)
                    if name in targets:
                        detail += " | {:g} nM target".format(targets[name])
                canvas.tag_bind(tag, "<Enter>", lambda _event, text=detail: self.detail.set(text))
