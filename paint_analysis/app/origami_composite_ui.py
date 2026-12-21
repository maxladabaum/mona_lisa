"""Independent reconstruction editor attached to the PAINT Origami tab."""
from crash_tracking import record as record_diagnostic
from dataclasses import asdict
import gc
import json
import queue
import threading
from pathlib import Path
import tkinter as tk
from workspace_tab import WorkspaceTab
from tkinter import filedialog, ttk
import tab_dialogs as messagebox
from error_dialog import show_analysis_error

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from workspace_toolbar import WorkspaceToolbar as NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from binary_occupancy import (MODES, OccupancySettings, reconstruct_occupancy, export_occupancy,
                              occupancy_figure, export_subsampling)
from reconstruction_analysis import load_reconstruction_from_analysis
from composite_session import REGION_KEYS, save_reconstruction_session, load_reconstruction_session
from origami_composite import image_region_weights, image_region_preview_points, RegionPreviewCancelled, _progress_heartbeat, CompositeSettings, encoding_codebook, reconstruct_composite, export_composite, reconstruction_mapping_issues, reorient_composite, saved_rgb_batch_mapping, image_region_defaults, validated_image_region_defaults
from origami_composite import check_reconstruction_disk_headroom, manifest_column_positions, marker_exclusion_weights
from template_sort import TEMPLATE_SORT_FIELDS, order_template_mappings
from scrollable_plot import parse_plot_height


def mapping_row_order(rows, counts, field, descending=False, template_params=None):
    """Display order only; preserve mapping identities and reconstruction order."""
    values = {name: {key: var.get() for key, var in row.items()} for name, row in rows.items()}
    return order_template_mappings(values, counts, field, descending, template_params)


class CompositeWindow(WorkspaceTab):
    def __init__(self, owner, grid_points, alignment_points):
        super().__init__(owner)
        self.owner, self.grid_points, self.alignment_points = owner, grid_points, alignment_points
        self.title('Origami · Reconstruct composite image')
        self.geometry('1180x850')
        self.result = None
        self.reconstruction_owner = None
        self.batch_manifest = None
        self._closed = False
        self.busy = False
        self.preview_cancel = None
        self.codebook = {}
        self.geometry_settings = {}
        self.rows = {}
        self.row_widgets = {}
        self.events = queue.Queue()
        self.status = tk.StringVar(value='Assign each template a color and XY shift, then check the image region.')
        self.variables = {}
        self.region_widgets = {}
        self.source_scope = tk.StringVar(value='')
        # Keep progress visible even when the controls/preview are scrolled.
        ttk.Label(self, textvariable=self.status, wraplength=1120, anchor='w', relief='sunken').pack(side='bottom', fill='x', padx=6, pady=4)
        # Keep the controls and a full-size preview in one scrollable page.
        viewport = ttk.Frame(self)
        viewport.pack(fill='both', expand=True)
        viewport.rowconfigure(0, weight=1)
        viewport.columnconfigure(0, weight=1)
        self.page_canvas = tk.Canvas(viewport, highlightthickness=0, yscrollincrement=24)
        self.page_canvas.grid(row=0, column=0, sticky='nsew')
        page_vertical = ttk.Scrollbar(viewport, orient='vertical', command=self.page_canvas.yview)
        page_vertical.grid(row=0, column=1, sticky='ns')
        page_horizontal = ttk.Scrollbar(viewport, orient='horizontal', command=self.page_canvas.xview)
        page_horizontal.grid(row=1, column=0, sticky='ew')
        self.page_canvas.configure(yscrollcommand=page_vertical.set, xscrollcommand=page_horizontal.set)
        self.page = ttk.Frame(self.page_canvas)
        self.page_window = self.page_canvas.create_window((0, 0), window=self.page, anchor='nw')
        self.page.bind('<Configure>', self.resize_page)
        self.page_canvas.bind('<Configure>', self.resize_page)
        self.bind('<MouseWheel>', self.scroll_page)
        self.bind('<Button-4>', self.scroll_page)
        self.bind('<Button-5>', self.scroll_page)
        ttk.Label(self.page, textvariable=self.source_scope, wraplength=1120).pack(fill='x', padx=12, pady=3)
        controls = ttk.Frame(self.page, padding=8)
        controls.pack(fill='x')
        for label, command in [('Load barcode templates…', self.load_templates),
                               ('Load manifest', self.load_picklist_batch),
                               ('Load image encoding settings…', self.load_encoding),
                               ('Load mappings…', self.load_mappings), ('Save mappings…', self.save_mappings)]:
            ttk.Button(controls, text=label, command=command).pack(side='left', padx=3)
        sessions = ttk.Frame(self.page, padding=8)
        sessions.pack(fill='x')
        ttk.Button(sessions, text='Save reconstruction session…', command=self.save_session).pack(side='left', padx=3)
        ttk.Button(sessions, text='Open reconstruction session…', command=self.load_session).pack(side='left', padx=3)
        self.on_threshold_sweep_button = ttk.Button(sessions, text='ON threshold sweep…', command=self.open_threshold_sweep)
        self.on_threshold_sweep_button.pack(side='left', padx=3)
        ttk.Button(sessions, text='ADC Characterization…', command=self.open_adc_characterization).pack(side='left', padx=3)
        ttk.Label(sessions, text='ON threshold:').pack(side='left', padx=(10, 3))
        self.on_threshold = tk.StringVar(value='')
        threshold_entry = ttk.Entry(sessions, textvariable=self.on_threshold, width=8)
        self.on_threshold_entry = threshold_entry
        threshold_entry.pack(side='left', padx=3)
        threshold_entry.bind('<Return>', lambda event: self.apply_on_threshold())
        self.on_threshold_apply_button = ttk.Button(sessions, text='Apply threshold', command=self.apply_on_threshold)
        self.on_threshold_apply_button.pack(side='left', padx=3)
        self.analysis_source_rows = []
        self.analysis_pool = None
        source_box = ttk.LabelFrame(self.page, text='Completed analyses for one reconstruction', padding=6)
        source_box.pack(fill='x', padx=8, pady=4)
        source_actions = ttk.Frame(source_box)
        source_actions.pack(fill='x')
        ttk.Button(source_actions, text='Add completed analyses…', command=self.add_analysis_sources).pack(side='left', padx=3)
        ttk.Button(source_actions, text='Apply file thresholds', command=self.apply_analysis_sources).pack(side='left', padx=3)
        ttk.Button(source_actions, text='Use current Classification', command=self.use_current_classification).pack(side='left', padx=3)
        ttk.Label(source_box, text='Files listed here are pooled. Set each ON threshold separately, or use “saved”. '
                  'After applying, Build composite uses the combined accepted origami.', wraplength=1120).pack(fill='x')
        self.analysis_source_table = ttk.Frame(source_box)
        self.analysis_source_table.pack(fill='x')
        ttk.Label(self.page, text='Load image_manifest.json from a saved RGB picklist batch to fill color, XY placement, and image region. Unmatched templates need manual mapping.').pack(anchor='w', padx=12)
        sort_controls = ttk.Frame(self.page)
        sort_controls.pack(fill='x', padx=12, pady=4)
        self.mapping_sort = tk.StringVar(value='Design')
        self.mapping_sort_descending = tk.BooleanVar(value=False)
        ttk.Label(sort_controls, text='Sort by').pack(side='left', padx=(0, 6))
        sort_choice = ttk.Combobox(sort_controls, textvariable=self.mapping_sort,
                                  values=TEMPLATE_SORT_FIELDS,
                                  state='readonly', width=18)
        sort_choice.pack(side='left')
        sort_choice.bind('<<ComboboxSelected>>', self.change_mapping_sort)
        ttk.Checkbutton(sort_controls, text='Descending', variable=self.mapping_sort_descending,
                        command=self.sort_mapping_rows).pack(side='left', padx=8)
        container = ttk.Frame(self.page)
        container.pack(fill='x', padx=10)
        horizontal = ttk.Scrollbar(container, orient='horizontal')
        horizontal.pack(side='bottom', fill='x')
        canvas = tk.Canvas(container, height=150, highlightthickness=0)
        self.table_canvas = canvas
        self.mapping_summary = tk.StringVar(value='')
        scrollbar = ttk.Scrollbar(container, orient='vertical', command=canvas.yview)
        self.table = ttk.Frame(canvas)
        item = canvas.create_window((0, 0), window=self.table, anchor='nw')
        horizontal.configure(command=canvas.xview)
        canvas.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        self.table_window = item
        canvas.pack(side='left', fill='x', expand=True)
        scrollbar.pack(side='right', fill='y')
        self.table.bind('<Configure>', self.resize_mapping_table)
        canvas.bind('<Configure>', self.resize_mapping_table)
        ttk.Label(self.page, textvariable=self.mapping_summary, wraplength=1120).pack(fill='x', padx=12, pady=3)
        self.refresh_templates()
        bulk_mirrors = ttk.Frame(self.page)
        bulk_mirrors.pack(fill='x', padx=12, pady=3)
        ttk.Label(bulk_mirrors, text='Mirror all sections before XY placement:').pack(side='left', padx=(0, 6))
        for label, horizontal, vertical in [('None', False, False), ('Left ↔ right', True, False),
                                            ('Top ↔ bottom', False, True), ('Both axes', True, True)]:
            ttk.Button(bulk_mirrors, text=label,
                       command=lambda x=horizontal, y=vertical: self.set_all_section_mirrors(x, y)).pack(side='left', padx=3)
        ttk.Label(self.page, text='Each barcode: rotate clockwise, then mirror left/right or top/bottom; XY shifts place its transformed upper-left corner. Rebuild after changes.').pack(anchor='w', padx=12)
        ttk.Label(self.page, text='Brightness ×: 1 = unchanged, 0.5 = half, 2 = double, 0 = no signal. RGB scales all sections together to the brightest pixel.').pack(anchor='w', padx=12)
        ttk.Label(self.page, text='Excluded fill %: uncheck Include and enter 50 for a uniform half-brightness replacement in that section’s color. Blank leaves it excluded. Fills are synthetic and recorded in exports.', wraplength=1120).pack(anchor='w', padx=12)
        geometry_box = ttk.LabelFrame(self.page, text='Image-side rectangle in aligned coordinates (X right, Y up)', padding=6)
        geometry_box.pack(fill='x', padx=10, pady=5)
        params = self.first_params()
        grid = self.full_grid(params)
        left, right = float(grid[:, 0].min()), float(grid[:, 0].max())
        bottom, top = float(grid[:, 1].min()), float(grid[:, 1].max())
        sx, sy = float(params.get('spacing_x_nm', 9.9)), float(params.get('spacing_y_nm', 5.1))
        defaults = dict(left_nm=(left + right) / 2, top_nm=top + sy / 2,
                        width_nm=(right - left + sx) / 2, height_nm=top - bottom + sy,
                        pixel_nm=1, sigma_nm=1.5, global_sigma_nm=0, exclusion_radius_nm=2, rotation_deg=0,
                        blend_width_nm=0, blend_height_nm=0)
        labels = [('left_nm', 'Left X (nm)'), ('top_nm', 'Top Y (nm)'), ('width_nm', 'Width (nm)'),
                  ('height_nm', 'Height (nm)'), ('pixel_nm', 'Output pixel (nm)'), ('sigma_nm', 'Per-section Gaussian σ (nm)'),
                  ('exclusion_radius_nm', 'Marker exclusion σ (nm)'), ('rotation_deg', 'Whole image rotation (°)'),
                  ('global_sigma_nm', 'Whole-image Gaussian σ (nm)'),
                  ('blend_width_nm', 'Overlap total width (nm)'), ('blend_height_nm', 'Overlap total height (nm)')]
        for i, (key, label) in enumerate(labels):
            var = tk.StringVar(value=f'{defaults[key]:g}')
            self.variables[key] = var
            ttk.Label(geometry_box, text=label).grid(row=i // 4 * 2, column=i % 4, sticky='w', padx=5)
            if key == 'rotation_deg':
                widget = ttk.Combobox(geometry_box, textvariable=var, values=(0,90,180,270), state='readonly', width=16)
                var.trace_add('write', self.update_display_orientation)
            else:
                widget = ttk.Entry(geometry_box, textvariable=var, width=18)
                var.trace_add('write', self.invalidate)
            if key in REGION_KEYS:
                self.region_widgets[key] = widget
            widget.grid(row=i // 4 * 2 + 1, column=i % 4, sticky='ew', padx=5)
        self.normalization = tk.StringVar(value='origami')
        self.normalization.trace_add('write', self.invalidate)
        sampling_box = ttk.Frame(geometry_box)
        sampling_box.grid(row=6, column=0, columnspan=4, sticky='ew', pady=5)
        sampling_options = ttk.Frame(sampling_box)
        sampling_options.pack(anchor='w')
        ttk.Label(sampling_options, text='Normalization:').pack(side='left', padx=(0, 6))
        for value, label in (('sum', 'Summed signal'), ('origami', 'Average signal per origami within each species'),
                             ('fiducial', 'Fiducial brightness')):
            ttk.Radiobutton(sampling_options, text=label, variable=self.normalization, value=value).pack(side='left', padx=4)
        ttk.Label(geometry_box, text='Positive decoded shifts move right/down in the composite. Preview the rectangle before building; exclude barcode and fiducial signal.').grid(row=7, column=0, columnspan=4, sticky='w')
        ttk.Label(geometry_box, text='Whole-image smoothing blends across section boundaries after assembly. Set σ to 0 to disable; rebuild after changes.').grid(row=8, column=0, columnspan=4, sticky='w')
        ttk.Label(geometry_box, text='Overlap uses total dimensions, not added margins: height 45 → total height 55 adds 5 nm per side. 0 follows normal size; Gaussian tails reach 3σ at the edges.').grid(row=9, column=0, columnspan=4, sticky='w')
        ttk.Button(geometry_box, text='Use manifest image region', command=self.restore_manifest_region).grid(
            row=11, column=0, columnspan=4, sticky='w', pady=4)
        self.normalize_overlap = tk.BooleanVar(value=False)
        self.normalize_overlap.trace_add('write', self.invalidate)
        ttk.Checkbutton(geometry_box, text='Normalize overlapping sections (optional; off adds Gaussian-weighted signals)',
                        variable=self.normalize_overlap).grid(row=10, column=0, columnspan=4, sticky='w', pady=5)
        bootstrap_box = ttk.Frame(sampling_box)
        bootstrap_box.pack(fill='x', pady=(4, 0))
        self.bootstrap_enabled = tk.BooleanVar(value=False)
        self.bootstrap_count = tk.StringVar(value='250')
        self.bootstrap_seed = tk.StringVar(value='0')
        self.fiducial_radius = tk.StringVar(value='3')
        self.fiducial_radius.trace_add('write', self.invalidate)
        for variable in (self.bootstrap_enabled, self.bootstrap_count, self.bootstrap_seed):
            variable.trace_add('write', self.invalidate)
        ttk.Checkbutton(sampling_options, text='Bootstrap (sample with replacement)', variable=self.bootstrap_enabled).pack(side='left', padx=(20, 0))
        ttk.Label(bootstrap_box, text='Draws per template (N)').grid(row=0, column=0, padx=4)
        ttk.Entry(bootstrap_box, textvariable=self.bootstrap_count, width=10).grid(row=0, column=1, padx=4)
        ttk.Label(bootstrap_box, text='Random seed').grid(row=0, column=2, padx=4)
        ttk.Entry(bootstrap_box, textvariable=self.bootstrap_seed, width=12).grid(row=0, column=3, padx=4)
        ttk.Button(bootstrap_box, text='New draw + build', command=self.new_bootstrap_draw).grid(row=0, column=4, padx=8)
        ttk.Label(bootstrap_box, text='Fiducial radius (nm)').grid(row=0, column=5, padx=4)
        ttk.Entry(bootstrap_box, textvariable=self.fiducial_radius, width=8).grid(row=0, column=6, padx=4)
        ttk.Label(bootstrap_box, text='Build composite repeats the same seed. New draw changes it. Each template with observations gets N draws; '
                  'zero-accepted templates stay missing. Draws reuse real origami, not new independent measurements.',
                  wraplength=1100).grid(row=1, column=0, columnspan=5, sticky='w', pady=4)
        ttk.Label(bootstrap_box, text='Fiducial normalization replaces count averaging: pooled image signal / pooled fiducial signal per permanent site. '
                  'Uses manifest always-ON sites within the selected radius, without background subtraction; works with bootstrap sampling.',
                  wraplength=1100).grid(row=2, column=0, columnspan=7, sticky='w', pady=4)
        occupancy_box = ttk.LabelFrame(self.page, text='Reconstruction method', padding=6)
        occupancy_box.pack(fill='x', padx=10, pady=5)
        self.reconstruction_mode = tk.StringVar(value=MODES[0])
        ttk.Combobox(occupancy_box, textvariable=self.reconstruction_mode, values=MODES,
                     state='readonly', width=32).grid(row=0, column=0, columnspan=2, sticky='w')
        self.reconstruction_mode.trace_add('write', self.invalidate)
        self.occupancy_variables = {}
        self.occupancy_advanced = {}
        for i, (key, label, default) in enumerate((('radius_nm', 'ROI radius (nm)', '2'),
                ('min_localizations', 'ON count threshold', '3'),
                ('uncertainty_margin', 'Uncertain count margin (0 = off)', '0'),
                ('overlay_density_per_on', 'Calibrated overlay density per ON (optional)', ''))):
            var = tk.StringVar(value=default)
            self.occupancy_variables[key] = var
            var.trace_add('write', self.invalidate)
            ttk.Label(occupancy_box, text=label).grid(row=1, column=i, sticky='w', padx=4)
            ttk.Entry(occupancy_box, textvariable=var, width=20).grid(row=2, column=i, sticky='w', padx=4)
        self.occupancy_variables['gaussian_fwhm_nm'] = tk.StringVar(value='')
        self.occupancy_variables['gaussian_fwhm_nm'].trace_add('write', self.invalidate)
        ttk.Label(occupancy_box, text='Occupancy Gaussian FWHM (nm; blank = saved picklist)').grid(row=3, column=0, columnspan=2, sticky='w', padx=4)
        ttk.Entry(occupancy_box, textvariable=self.occupancy_variables['gaussian_fwhm_nm'], width=20).grid(row=3, column=2, sticky='w', padx=4)
        ttk.Button(occupancy_box, text='Load occupancy settings JSON…', command=self.load_occupancy_settings).grid(row=0, column=2)
        ttk.Label(occupancy_box, text='Occupancy images use Gaussian spots and saved picklist display settings. Site occupancy retains the measured ON/valid fractions.').grid(row=4, column=0, columnspan=4, sticky='w')
        diagnostics = ttk.Frame(self.page)
        diagnostics.pack(fill='x', padx=10)
        self.occupancy_barcode = tk.StringVar(value='')
        self.occupancy_position = tk.StringVar(value='1')
        ttk.Label(diagnostics, text='Diagnostic template:').pack(side='left')
        self.occupancy_barcode_selector = ttk.Combobox(diagnostics, textvariable=self.occupancy_barcode, state='readonly', width=35)
        self.occupancy_barcode_selector.pack(side='left', padx=4)
        self.occupancy_barcode_selector.bind('<<ComboboxSelected>>', lambda e: self.plot_result())
        ttk.Label(diagnostics, text='Site number (manifest order):').pack(side='left')
        ttk.Spinbox(diagnostics, from_=1, to=96, textvariable=self.occupancy_position, width=5, command=self.plot_result).pack(side='left')
        ttk.Button(diagnostics, text='Export sample-count study…', command=self.export_sample_study).pack(side='left', padx=5)
        heatmap_controls = ttk.Frame(self.page)
        heatmap_controls.pack(fill='x', padx=10, pady=3)
        ttk.Button(heatmap_controls, text='Template heatmaps', command=self.show_template_heatmaps).pack(side='left', padx=3)
        self.occupancy_show_grid = tk.BooleanVar(value=True)
        self.occupancy_show_values = tk.BooleanVar(value=True)
        self.occupancy_full_grid = tk.BooleanVar(value=False)
        ttk.Checkbutton(heatmap_controls, text='Overlay origami grid', variable=self.occupancy_show_grid,
                        command=self.plot_result).pack(side='left', padx=6)
        ttk.Checkbutton(heatmap_controls, text='Show site occupancy values', variable=self.occupancy_show_values,
                        command=self.plot_result).pack(side='left', padx=6)
        ttk.Checkbutton(heatmap_controls, text='Full origami context', variable=self.occupancy_full_grid,
                        command=self.plot_result).pack(side='left', padx=6)
        ttk.Label(heatmap_controls, text='Uses the Diagnostic template selected above.').pack(side='left', padx=6)
        actions = ttk.Frame(self.page)
        actions.pack(fill='x', padx=10)
        ttk.Button(actions, text='Preview image region', command=self.preview_region).pack(side='left', padx=3)
        ttk.Button(actions, text='Cancel preview', command=self.cancel_region_preview).pack(side='left', padx=3)
        ttk.Button(actions, text='Build composite', command=self.build).pack(side='left', padx=3)
        ttk.Button(actions, text='Export PNGs + densities + report…', command=self.export).pack(side='left', padx=3)
        self.view = tk.StringVar(value='Composite')
        selector = ttk.Combobox(actions, textvariable=self.view, values=('Composite', 'Red', 'Green', 'Blue', 'Coverage', 'Comparison', 'Individual sites', 'Count distributions', 'Template heatmaps', 'Barcode maps', 'Target errors', 'Site occupancy'), state='readonly', width=14)
        selector.pack(side='left', padx=8)
        selector.bind('<<ComboboxSelected>>', lambda e: self.plot_result())
        orientation_bar = ttk.Frame(self.page)
        orientation_bar.pack(fill='x', padx=10, pady=(5,0))
        ttk.Label(orientation_bar, text='Whole image:').pack(side='left', padx=3)
        ttk.Button(orientation_bar, text='Rotate left 90°', command=lambda: self.rotate_display(-90)).pack(side='left', padx=3)
        ttk.Button(orientation_bar, text='Rotate right 90°', command=lambda: self.rotate_display(90)).pack(side='left', padx=3)
        self.mirror_x = tk.BooleanVar(value=False)
        self.mirror_y = tk.BooleanVar(value=False)
        for text, variable in (('Mirror left ↔ right', self.mirror_x), ('Mirror top ↔ bottom', self.mirror_y)):
            ttk.Checkbutton(orientation_bar, text=text, variable=variable).pack(side='left', padx=6)
            variable.trace_add('write', self.update_display_orientation)
        ttk.Button(orientation_bar, text='Reset orientation', command=self.reset_display_orientation).pack(side='left', padx=3)
        ttk.Button(orientation_bar, text='Density RMSE…', command=self.open_density_rmse).pack(side='left', padx=8)
        display_bar = ttk.Frame(self.page)
        display_bar.pack(fill='x', padx=10, pady=4)
        self.display_percentile = tk.StringVar(value='2')
        self.display_white_enabled = tk.BooleanVar(value=True)
        self.active_display_percentile = 99.
        self.display_white_status = tk.StringVar(value='Display only. Lower log values brighten; raw signal and NRMSE stay unchanged.')
        ttk.Checkbutton(display_bar, text='Measured display white point', variable=self.display_white_enabled,
                        command=self.apply_display_white_point).pack(side='left')
        display_entry = ttk.Entry(display_bar, textvariable=self.display_percentile, width=6)
        display_entry.pack(side='left', padx=4)
        display_entry.bind('<Return>', lambda event: self.apply_display_white_point())
        ttk.Label(display_bar, text='log tail (2 = 99%, 3 = 99.9%, max = 100%)').pack(side='left')
        ttk.Button(display_bar, text='Apply display', command=self.apply_display_white_point).pack(side='left', padx=6)
        ttk.Label(self.page, textvariable=self.display_white_status, wraplength=1100).pack(fill='x', padx=12)
        height_controls = ttk.Frame(self.page)
        height_controls.pack(fill='x', padx=10, pady=4)
        self.plot_height = tk.StringVar(self, 'auto')
        ttk.Label(height_controls, text='Plot area height (px):').pack(side='left')
        self.plot_height_entry = ttk.Entry(height_controls, textvariable=self.plot_height, width=8)
        self.plot_height_entry.pack(side='left', padx=6)
        self.plot_height_entry.bind('<Return>', lambda event: self.apply_plot_height())
        ttk.Button(height_controls, text='Apply height', command=self.apply_plot_height).pack(side='left')
        ttk.Button(height_controls, text='Show plots', command=self.reveal_preview).pack(side='left', padx=6)
        ttk.Label(height_controls, text='All reconstruction views. Enter auto for 760 px.').pack(side='left')
        self.figure = Figure(figsize=(10, 7.6), dpi=100, layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.page)
        self.canvas.get_tk_widget().configure(height=760)
        self.canvas.get_tk_widget().pack(fill='x')
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.page, pack_toolbar=False)
        self.toolbar.pack(fill='x')
        self.canvas.mpl_connect('button_press_event', self.inspect_reconstruction_click)
        self._inspection_axes = {}
        ttk.Label(self.page, text='Click the reconstructed image to inspect the designs assigned to that tile and their measured / simulated aligned densities. '
                  'Turn off toolbar Pan or Zoom first.', wraplength=1100).pack(anchor='w', padx=10, pady=4)
        saved = getattr(owner, 'origami_composite_configuration', None)
        if saved:
            self.apply_configuration(saved)
        manifest = getattr(owner, 'origami_image_manifest', None)
        if manifest is not None and manifest != self.batch_manifest:
            try:
                self.apply_picklist_manifest(manifest, 'Classification manifest')
            except (ValueError, KeyError, TypeError) as exc:
                self.status.set(f'Classification manifest could not be applied: {exc}')
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.poll_after_id = self.after(100, self.poll)

    @property
    def data_owner(self):
        return self.reconstruction_owner or self.owner

    def resize_page(self, _event=None):
        self.page_canvas.itemconfigure(
            self.page_window, width=max(self.page_canvas.winfo_width(), self.page.winfo_reqwidth()))
        self.page_canvas.configure(scrollregion=self.page_canvas.bbox('all'))

    def scroll_page(self, event):
        if getattr(event, 'num', None) in (4, 5):
            amount = -1 if event.num == 4 else 1
        elif event.delta:
            amount = int(-event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
        else:
            return
        self.page_canvas.yview_scroll(amount, 'units')
        return 'break'

    def reveal_preview(self):
        self.page.update_idletasks()
        self.resize_page()
        self.page_canvas.yview_moveto(
            self.canvas.get_tk_widget().winfo_y() / max(1, self.page.winfo_height()))

    def apply_plot_height(self):
        try:
            height = parse_plot_height(self.plot_height.get())
        except ValueError as exc:
            messagebox.showerror('Invalid plot height', str(exc), parent=self)
            return
        self.plot_height.set('auto' if height is None else str(height))
        self.canvas.get_tk_widget().configure(height=760 if height is None else height)
        self.after_idle(self.reveal_preview)

    def first_params(self):
        results = self.data_owner.origami_multi_template_results
        if results:
            return next(iter(results.values()))['params']
        templates = self.data_owner.origami_custom_templates
        return templates[0] if templates else dict(rows=8, columns=12, spacing_x_nm=9.9, spacing_y_nm=5.1)

    def full_grid(self, params):
        if '_reconstruction_grid_nm' in params:
            return np.asarray(params['_reconstruction_grid_nm'], dtype=float)
        return self.grid_points(int(params.get('rows', 8)), int(params.get('columns', 12)),
                                float(params.get('spacing_x_nm', 9.9)), float(params.get('spacing_y_nm', 5.1)), params)

    def invalidate(self, *args):
        if self.__dict__.get('_bulk_mapping_update', False):
            return
        self.result = None
        self.update_mapping_summary()
        if hasattr(self, 'status'):
            self.status.set('Mapping or geometry changed. Build the composite to update the preview and exports.')

    def refresh_templates(self):
        self.sync_on_threshold()
        preview = self.first_params().get('_checkpoint_preview')
        self.source_scope.set(
            f"Partial analysis: {preview['completed']}/{preview['planned']} tiles. Composite uses completed tiles only."
            if preview else '')
        if self.reconstruction_owner is not None:
            self.source_scope.set('Standalone reconstruction: ' + self.reconstruction_owner.reconstruction_path + '\n' + self.source_scope.get())
        previous = self.mapping_values() if self.rows else {}
        for child in self.table.winfo_children():
            child.destroy()
        self.rows = {}
        self.row_widgets = {}
        self.mapping_accepted_counts = {}
        for col, label in enumerate(('Include', 'Barcode template', 'Code / binary codebook entry', 'Color', 'X shift (nm)', 'Y shift (nm)', 'Rotate CW (°)', 'Mirror ↔', 'Mirror ↕', 'Brightness ×', 'Excluded fill %', 'Accepted')):
            ttk.Label(self.table, text=label).grid(row=0, column=col, padx=5, sticky='w')
        templates = self.data_owner.origami_custom_templates
        names = list(dict.fromkeys([str(t['name']) for t in templates] + list(self.data_owner.origami_multi_template_results)))
        for row, name in enumerate(names, 1):
            saved = previous.get(name, {})
            values = dict(include=tk.BooleanVar(value=saved.get('include', True)),
                          code=tk.StringVar(value=saved.get('code', '')),
                          color=tk.StringVar(value=saved.get('color', '')),
                          x_shift_nm=tk.StringVar(value=saved.get('x_shift_nm', '0')),
                          y_shift_nm=tk.StringVar(value=saved.get('y_shift_nm', '0')),
                          rotation_deg=tk.StringVar(value=saved.get('rotation_deg', '0')),
                          mirror_x=tk.BooleanVar(value=saved.get('mirror_x', False)),
                          mirror_y=tk.BooleanVar(value=saved.get('mirror_y', False)),
                          brightness=tk.StringVar(value=saved.get('brightness', '1')),
                          fill_percent=tk.StringVar(value=saved.get('fill_percent', '')))
            self.rows[name] = values
            values['code']._applied_code = values['code'].get()
            ttk.Checkbutton(self.table, variable=values['include']).grid(row=row, column=0)
            ttk.Label(self.table, text=name).grid(row=row, column=1, sticky='w', padx=5)
            codes = ttk.Combobox(self.table, textvariable=values['code'], values=tuple(self.codebook), width=16)
            codes.grid(row=row, column=2, padx=5)
            color_picker = ttk.Combobox(self.table, textvariable=values['color'], values=('Red', 'Green', 'Blue'), state='readonly', width=9)
            color_picker.grid(row=row, column=3)
            self.row_widgets[name] = color_picker
            for col, key in ((4, 'x_shift_nm'), (5, 'y_shift_nm')):
                ttk.Entry(self.table, textvariable=values[key], width=8).grid(row=row, column=col, padx=5)
            ttk.Combobox(self.table, textvariable=values['rotation_deg'], values=(0, 90, 180, 270),
                         state='readonly', width=5).grid(row=row, column=6, padx=5)
            for col, key in ((7, 'mirror_x'), (8, 'mirror_y')):
                ttk.Checkbutton(self.table, variable=values[key]).grid(row=row, column=col)
            ttk.Entry(self.table, textvariable=values['brightness'], width=8).grid(row=row, column=9, padx=5)
            ttk.Entry(self.table, textvariable=values['fill_percent'], width=8).grid(row=row, column=10, padx=5)
            payload = self.data_owner.origami_multi_template_results.get(name)
            count = int(np.count_nonzero(payload['picks'].accepted_mask)) if payload else 'Run Step 4'
            self.mapping_accepted_counts[name] = count if payload else None
            ttk.Label(self.table, text=str(count)).grid(row=row, column=11, padx=5)
            for var in values.values():
                var.trace_add('write', self.invalidate)
        self.mapping_row_slots = [
            {int(widget.grid_info()['column']): widget for widget in self.table.grid_slaves(row=row)}
            for row in range(1, len(names) + 1)]
        self.sort_mapping_rows()
        for widget in (self.table_canvas, self.table, *self.table.winfo_children()):
            widget.bind('<MouseWheel>', self.scroll_mapping_table)
            widget.bind('<Button-4>', lambda e: self.table_canvas.yview_scroll(-1, 'units'))
            widget.bind('<Button-5>', lambda e: self.table_canvas.yview_scroll(1, 'units'))
        self.invalidate()

    def change_mapping_sort(self, _event=None):
        self.mapping_sort_descending.set(self.mapping_sort.get() == 'Accepted')
        self.sort_mapping_rows()

    def sort_mapping_rows(self):
        params = None
        if self.mapping_sort.get() == 'Digital pixels ON':
            params = {str(t['name']): t for t in self.data_owner.origami_custom_templates}
            params.update({name: entry.get('params', {})
                           for name, entry in self.data_owner.origami_multi_template_results.items()})
        names = mapping_row_order(self.rows, self.mapping_accepted_counts,
                                  self.mapping_sort.get(), self.mapping_sort_descending.get(), params)
        # Keep native Tk controls in fixed display slots and bind the complete
        # row on every sort. All cells and edit callbacks must follow the same
        # template, including columns that are not used as the sort key.
        text_fields = {2: 'code', 3: 'color', 4: 'x_shift_nm', 5: 'y_shift_nm',
                       6: 'rotation_deg', 9: 'brightness', 10: 'fill_percent'}
        check_fields = {0: 'include', 7: 'mirror_x', 8: 'mirror_y'}
        self.row_widgets = {}
        for name, cells in zip(names, self.mapping_row_slots):
            values = self.rows[name]
            cells[1].configure(text=name)
            count = self.mapping_accepted_counts.get(name)
            cells[11].configure(text=str(count) if count is not None else 'Run Step 4')
            for column, key in text_fields.items():
                cells[column].configure(textvariable=values[key])
            for column, key in check_fields.items():
                cells[column].configure(variable=values[key])
            cells[2].bind('<<ComboboxSelected>>', lambda event, n=name: self.apply_code(n))
            cells[2].bind('<FocusOut>', lambda event, n=name: self.apply_code(n, only_if_new=True))
            self.row_widgets[name] = cells[3]
        self.table_canvas.yview_moveto(0)

    def resize_mapping_table(self, _event=None):
        self.table_canvas.itemconfigure(self.table_window,
                                        width=max(self.table_canvas.winfo_width(), self.table.winfo_reqwidth()))
        self.table_canvas.configure(scrollregion=self.table_canvas.bbox('all'),
                                    height=min(260, max(80, self.table.winfo_reqheight())))

    def scroll_mapping_table(self, event):
        if event.delta:
            amount = int(-event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
            self.table_canvas.yview_scroll(amount, 'units')
        return 'break'

    def update_mapping_summary(self):
        mappings = self.mapping_values()
        included = sum(bool(row.get('include', True)) for row in mappings.values())
        issues = reconstruction_mapping_issues(self.rows, mappings)
        names = list(dict.fromkeys(name for name, _ in issues))
        text = f'{len(self.rows)} templates · {included} included'
        text += (f' · {len(names)} templates need mapping attention') if names else ' · All included mappings are ready'
        self.mapping_summary.set(text)

    def show_mapping_issues(self, issues):
        if not issues:
            return
        message = '\n'.join(f'Template "{name}": {reason}' for name, reason in issues)
        count = len({name for name, _ in issues})
        summary = (f'Check barcode mappings: {count} template(s) need attention. '
                   'Load a saved RGB picklist batch to fill mappings, or correct the listed rows.')
        self.status.set(summary)
        widget = self.row_widgets.get(issues[0][0])
        if widget is not None:
            self.table.update_idletasks()
            self.table_canvas.yview_moveto(max(0, widget.winfo_y()-5) / max(1, self.table.winfo_reqheight()))
            widget.focus_set()
        return show_analysis_error(self, summary, message, title='Incomplete barcode mappings')

    def apply_code(self, name, only_if_new=False):
        row = self.rows[name]
        code = row['code'].get().strip()
        if only_if_new and getattr(row['code'], '_applied_code', None) == code:
            return
        if code in self.codebook:
            for key in ('color', 'x_shift_nm', 'y_shift_nm'):
                row[key].set(self.codebook[code][key])
            row['code']._applied_code = code
        if self.mapping_sort.get() == 'Code':
            self.sort_mapping_rows()

    def set_all_section_mirrors(self, horizontal, vertical):
        """Set every row's existing mirror flags, preserving barcode placement."""
        self._bulk_mapping_update = True
        try:
            for row in self.rows.values():
                row['mirror_x'].set(horizontal)
                row['mirror_y'].set(vertical)
        finally:
            self._bulk_mapping_update = False
            self.invalidate()
        self.status.set(f'Section mirrors updated for {len(self.rows)} templates. Click Build composite to apply before XY placement.')

    def rotate_display(self, degrees):
        # Keep the buttons visually clockwise/counterclockwise even with one
        # reflection enabled; reflections reverse the sense of rotation.
        if self.mirror_x.get() != self.mirror_y.get():
            degrees = -degrees
        self.variables['rotation_deg'].set((int(float(self.variables['rotation_deg'].get())) + degrees) % 360)

    def reset_display_orientation(self):
        self.variables['rotation_deg'].set(0)
        self.mirror_x.set(False)
        self.mirror_y.set(False)

    def update_display_orientation(self, *_args):
        if self.result is None:
            return
        try:
            rotation = float(self.variables['rotation_deg'].get())
            self.result = reorient_composite(self.result, rotation, self.mirror_x.get(), self.mirror_y.get())
            self.data_owner.origami_composite_configuration = self.configuration()
            self.plot_result()
            self.status.set('Composite orientation updated. PNG and numerical exports use this orientation; no reconstruction rerun is needed.')
        except (ValueError, tk.TclError) as exc:
            self.status.set(str(exc))

    def mapping_values(self):
        return {name: {key: var.get() for key, var in row.items()} for name, row in self.rows.items()}

    def settings(self):
        values = {key: float(var.get()) for key, var in self.variables.items()}
        normalization = self.normalization.get()
        if normalization not in ('sum', 'origami', 'fiducial'):
            raise ValueError('Choose one normalization: summed signal, average per origami, or fiducial brightness.')
        count, seed = 0, 0
        if self.bootstrap_enabled.get():
            try:
                count, seed = int(self.bootstrap_count.get()), int(self.bootstrap_seed.get())
            except ValueError:
                raise ValueError('Bootstrap draws and seed must be whole numbers.') from None
            if count <= 0:
                raise ValueError('Bootstrap draws per template must be at least 1.')
        settings = CompositeSettings(**values, bootstrap_count=count, bootstrap_seed=seed,
            fiducial_normalization=normalization == 'fiducial', fiducial_radius_nm=float(self.fiducial_radius.get()),
            normalize_overlap=self.normalize_overlap.get(), average_species=normalization == 'origami', mirror_x=self.mirror_x.get(), mirror_y=self.mirror_y.get())
        settings.validate()
        from origami_composite import validate_source_isolation
        validate_source_isolation(self.data_owner.origami_multi_template_results, settings)
        if self.reconstruction_owner is not None and self.reconstruction_owner.reconstruction_region is not None:
            region = self.reconstruction_owner.reconstruction_region
            if any(getattr(settings, key) != region[key] for key in REGION_KEYS):
                raise ValueError('This reconstruction session has a fixed image region. Save a new session from the full analysis to change it.')
        return settings

    def configuration(self):
        return dict(format='paint-composite-mappings-v1', mappings=self.mapping_values(),
                    settings=asdict(self.settings()), reconstruction_mode=self.reconstruction_mode.get(),
                    occupancy_settings=asdict(self.occupancy_settings()), geometry=self.geometry_settings,
                    codebook=self.codebook, rgb_batch_manifest=self.batch_manifest,
                    display_white_point_percentile=getattr(self, 'active_display_percentile', 99.),
                    analysis_sources=getattr(self.data_owner, 'reconstruction_analysis_sources', []))

    def apply_configuration(self, document):
        if document.get('format') != 'paint-composite-mappings-v1':
            raise ValueError('This is not a saved composite mapping file.')
        settings = CompositeSettings(**document['settings'])
        settings.validate()
        if self.reconstruction_owner is not None and self.reconstruction_owner.reconstruction_region is not None:
            region = self.reconstruction_owner.reconstruction_region
            if any(getattr(settings, key) != region[key] for key in REGION_KEYS):
                raise ValueError('These mappings use a different image region than the reconstruction session.')
        mode = document.get('reconstruction_mode', MODES[0])
        if mode not in MODES:
            raise ValueError('Unknown reconstruction mode in mapping settings.')
        self.reconstruction_mode.set(mode)
        self.apply_occupancy_settings(document.get('occupancy_settings', {}))
        if hasattr(self, 'display_percentile'):
            from display_white_point import validate_percentile, percentile_log_white_point
            value = document.get('display_white_point_percentile', 99.)
            value = validate_percentile(value) if value is not None else None
            self.active_display_percentile = value
            self.display_white_enabled.set(value is not None)
            self.display_percentile.set(percentile_log_white_point(value if value is not None else 99))
        self.batch_manifest = document.get('rgb_batch_manifest')
        self.codebook = document.get('codebook', {})
        self.geometry_settings = document.get('geometry', {})
        self.refresh_templates()
        for name, values in document['mappings'].items():
            if name in self.rows:
                for key, var in self.rows[name].items():
                    var.set(values.get(key, {'rotation_deg': 0, 'mirror_x': False, 'mirror_y': False, 'brightness': 1, 'fill_percent': ''}.get(key, var.get())))
                self.rows[name]['code']._applied_code = values['code']
        for key, var in self.variables.items():
            var.set(getattr(settings, key))
        # Older files could have both flags set; fiducial scaling took precedence.
        self.normalization.set('fiducial' if settings.fiducial_normalization else 'origami' if settings.average_species else 'sum')
        self.fiducial_radius.set(str(settings.fiducial_radius_nm))
        self.bootstrap_enabled.set(settings.bootstrap_count > 0)
        self.bootstrap_count.set(str(settings.bootstrap_count or 250))
        self.bootstrap_seed.set(str(settings.bootstrap_seed))
        self.normalize_overlap.set(settings.normalize_overlap)
        self.mirror_x.set(settings.mirror_x)
        self.mirror_y.set(settings.mirror_y)
        self.sort_mapping_rows()
        missing = set(document['mappings']) - set(self.rows)
        for widget in self.region_widgets.values():
            widget.configure(state='readonly' if self.reconstruction_owner is not None and self.reconstruction_owner.reconstruction_region is not None else 'normal')
        self.status.set('Mappings loaded.' + (f' {len(missing)} saved templates are not currently loaded.' if missing else ''))

    def open_adc_characterization(self):
        from adc_ui import ADCCharacterizationTab
        return ADCCharacterizationTab(self)

    def open_threshold_sweep(self):
        if getattr(self.data_owner, 'reconstruction_analysis_sources', None):
            self.status.set('Use the per-file threshold controls for combined analyses. Open an individual analysis to run its threshold sweep.')
            return
        from threshold_sweep_ui import ThresholdSweepTab
        return ThresholdSweepTab(self)

    def sync_on_threshold(self):
        from threshold_sweep import original_on_thresholds, threshold_text
        if not hasattr(self, 'on_threshold'):
            return
        combined = bool(getattr(self.data_owner, 'reconstruction_analysis_sources', None))
        for name in ('on_threshold_entry', 'on_threshold_apply_button', 'on_threshold_sweep_button'):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.state(['disabled'] if combined else ['!disabled'])
        if combined:
            self.on_threshold.set('per file')
            return
        values = set(original_on_thresholds(self.data_owner.origami_multi_template_results).values())
        self.on_threshold.set(threshold_text(next(iter(values))) if len(values) == 1 and None not in values
                              else 'mixed' if len(values) > 1 else '')

    def apply_on_threshold(self):
        if getattr(self.data_owner, 'reconstruction_analysis_sources', None):
            self.status.set('Set the ON threshold for each file below, then Apply file thresholds.')
            return
        from threshold_sweep import threshold_range_spec, sweep_thresholds, load_sweep_measurements
        if (self.busy or self.owner.origami_identification_running
                or getattr(self.owner, 'analysis_io_busy', False) or getattr(self.owner, 'active_worker_count', 0)
                or getattr(self.owner, 'session_load_in_progress', False)):
            self.status.set('Wait for analysis or reconstruction to finish before applying an ON threshold.')
            return
        try:
            value = self.on_threshold.get()
            threshold_range_spec(value, value)
        except ValueError as exc:
            messagebox.showerror('Invalid ON threshold', str(exc), parent=self)
            return
        target = self.data_owner
        original = target.origami_multi_template_results
        if not original:
            messagebox.showinfo('No classification', 'Load a completed analysis before changing the ON threshold.', parent=self)
            return
        self.busy = True
        full_analysis = target is self.owner
        if full_analysis:
            self.owner.analysis_io_busy = True
            self._on_threshold_applying_owner = self.owner
        self.status.set(f'Reclassifying saved barcode measurements at ON threshold {value}…')
        def work():
            try:
                inputs = target
                progress = lambda text: self.events.put(('progress', text))
                try:
                    sweep = sweep_thresholds(original, value, value, progress)
                except ValueError:
                    if full_analysis:
                        raise
                    path = getattr(target, 'reconstruction_path', '')
                    if not path or Path(path).suffix != '.paintanalysis':
                        raise ValueError('This session does not contain all candidate measurements. '
                            'Open the original completed .paintanalysis file (or use ON threshold sweep → Open completed analysis) first.') from None
                    inputs = load_sweep_measurements(path, progress, include_source=True, grid_builder=self.full_grid)
                    sweep = sweep_thresholds(inputs.origami_multi_template_results, value, value, progress)
                prepared = None
                if full_analysis:
                    from threshold_application import prepare_classification
                    prepared = prepare_classification(sweep, 0, original, progress)
                if not self._closed:
                    self.events.put(('on_threshold_applied', (target, original, inputs, sweep, prepared)))
            except Exception as exc:
                if not self._closed:
                    self.events.put(('error', str(exc)))
            finally:
                if full_analysis and self._closed:
                    self.owner.analysis_io_busy = False
        threading.Thread(target=work, daemon=True).start()

    def restore_analysis_sources(self, specs):
        from threshold_sweep import threshold_text
        self.analysis_source_rows = [dict(path=item['path'], threshold=tk.StringVar(self,
            value='saved' if item.get('threshold') is None else threshold_text(item['threshold'])), metadata=item)
            for item in specs]
        self.draw_analysis_sources()

    def draw_analysis_sources(self):
        from threshold_sweep import threshold_text
        for child in self.analysis_source_table.winfo_children():
            child.destroy()
        if not self.analysis_source_rows:
            ttk.Label(self.analysis_source_table, text='No file pool selected; using the currently loaded reconstruction source.').grid(sticky='w')
            return
        for column, text in enumerate(('Analysis file', 'Originally saved ON', 'Use ON threshold', 'Accepted', '')):
            ttk.Label(self.analysis_source_table, text=text).grid(row=0, column=column, sticky='w', padx=5)
        for index, item in enumerate(self.analysis_source_rows, 1):
            original = set(item.get('metadata', {}).get('original_on_thresholds', {}).values())
            label = ', '.join(threshold_text(value) if value is not None else 'unknown'
                              for value in sorted(original, key=lambda v: -1 if v is None else v)) or 'Load to read'
            ttk.Label(self.analysis_source_table, text=item['path'], wraplength=620).grid(row=index, column=0, sticky='w', padx=5)
            ttk.Label(self.analysis_source_table, text=label).grid(row=index, column=1, sticky='w', padx=5)
            entry = ttk.Entry(self.analysis_source_table, textvariable=item['threshold'], width=10)
            item['entry'] = entry
            entry.grid(row=index, column=2, sticky='w', padx=5)
            entry.bind('<Return>', lambda event: self.apply_analysis_sources())
            counts = item.get('metadata', {}).get('accepted_counts')
            ttk.Label(self.analysis_source_table, text=f'{sum(counts.values()):,}' if counts is not None else '—').grid(row=index, column=3, padx=5)
            ttk.Button(self.analysis_source_table, text='Remove', command=lambda row=item: self.remove_analysis_source(row)).grid(row=index, column=4, padx=5)

    def add_analysis_sources(self):
        if self.busy:
            self.status.set('Wait for the current reconstruction operation to finish.')
            return
        paths = filedialog.askopenfilenames(parent=self, title='Combine completed PAINT analyses',
                                            filetypes=[('Completed PAINT analyses', '*.paintanalysis')])
        if not paths:
            return
        existing = {str(Path(item['path']).resolve()) for item in self.analysis_source_rows}
        if not existing and self.reconstruction_owner is not None:
            current = getattr(self.reconstruction_owner, 'reconstruction_path', '')
            if Path(current).suffix == '.paintanalysis':
                paths = (current, *paths)
        for path in paths:
            path = str(Path(path).resolve())
            if path not in existing:
                self.analysis_source_rows.append(dict(path=path, threshold=tk.StringVar(self, value='saved'), metadata={}))
                existing.add(path)
        self.draw_analysis_sources()
        self.apply_analysis_sources()

    def remove_analysis_source(self, item):
        if self.busy:
            return
        self.analysis_source_rows.remove(item)
        self.draw_analysis_sources()
        self.status.set('Source list changed. Apply file thresholds to update the pool, or Use current Classification.')

    def apply_analysis_sources(self):
        if (self.busy or getattr(self.owner, 'analysis_io_busy', False)
                or getattr(self.owner, 'session_load_in_progress', False)
                or getattr(self.owner, 'active_worker_count', 0)
                or self.owner.origami_identification_running):
            self.status.set('Wait for the current operation before combining analysis files.')
            return
        from combined_reconstruction import CombinedAnalysisPool, source_spec
        try:
            specs = [source_spec(item['path'], item['threshold'].get()) for item in self.analysis_source_rows]
            if not specs:
                raise ValueError('Add at least one completed analysis file.')
        except ValueError as exc:
            messagebox.showerror('Cannot combine analyses', str(exc), parent=self)
            return
        if self.analysis_pool is None:
            self.analysis_pool = CombinedAnalysisPool()
        self.busy = True
        for item in self.analysis_source_rows:
            item['entry'].state(['disabled'])
        self.status.set('Loading per-file digital measurements and preparing the combined reconstruction…')
        pool = self.analysis_pool
        current_configuration = None
        current_path = getattr(self.data_owner, 'reconstruction_path', '')
        if Path(current_path).suffix == '.paintanalysis' and specs[0]['path'] == str(Path(current_path).resolve()):
            try:
                current_configuration = self.configuration()
            except (ValueError, tk.TclError):
                pass
        def work():
            try:
                combined = pool.combine(specs, lambda text: self.events.put(('progress', text)), self.full_grid)
                if current_configuration is not None:
                    combined.origami_composite_configuration = dict(current_configuration,
                        analysis_sources=combined.reconstruction_analysis_sources)
                if not self._closed:
                    self.events.put(('combined_analyses', combined))
            except Exception as exc:
                if not self._closed:
                    self.events.put(('error', str(exc)))
            finally:
                if self._closed:
                    pool.close()
        threading.Thread(target=work, daemon=True).start()

    def use_current_classification(self):
        if self.busy:
            return
        if not self.owner.origami_multi_template_results:
            self.status.set('Load an analysis in Classification first.')
            return
        self.reconstruction_owner = None
        if self.analysis_pool is not None:
            self.analysis_pool.close()
            self.analysis_pool = None
        self.restore_analysis_sources([])
        for widget in self.region_widgets.values():
            widget.configure(state='normal')
        self.refresh_templates()
        self.invalidate()
        self.result_inputs = None
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.set('Using the current Classification results. Build composite to update the image.')

    def install_on_threshold(self, target, original, inputs, sweep, prepared):
        if self.data_owner is not target or target.origami_multi_template_results is not original:
            raise ValueError('Analysis changed while applying the threshold. Apply it again to the current analysis.')
        if prepared is not None:
            from threshold_application import install_classification
            install_classification(self.owner, prepared)
            self.lift()
        else:
            inputs.origami_multi_template_results = sweep.reusable_result_at(0)
            inputs.origami_multi_template_counts = dict(zip(sweep.names, map(int, sweep.counts[0])))
            inputs.origami_multi_template_unclassified_count = int(np.isin(sweep.statuses[0], (1, 2, 3, 7)).sum())
            self.reconstruction_owner = inputs
        self.refresh_templates()
        self.invalidate()
        self.result_inputs = None
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.set(f'Applied ON threshold {self.on_threshold.get()}: {int(sweep.counts[0].sum()):,} assigned. '
                        'Build composite to display the reconstruction with these assignments.')

    def restore_manifest_region(self, *, manifest=None, rebuild=False):
        """Restore extraction geometry without resetting colors or placements."""
        if self.busy:
            self.status.set('Wait for the current reconstruction operation to finish.')
            return False
        try:
            document = manifest or self.batch_manifest or getattr(self.data_owner, 'origami_image_manifest', None)
            geometry = document.get('geometry') if document else self.geometry_settings
            if not geometry:
                raise ValueError('Load an image manifest before restoring its image region.')
            entries = self.data_owner.origami_multi_template_results
            params_list = [entry['params'] for entry in entries.values()] or [self.first_params()]
            regions = [validated_image_region_defaults(geometry, self.full_grid(params), params)
                       for params in params_list]
            keys = ('left_nm', 'top_nm', 'width_nm', 'height_nm')
            region = {key: regions[0][key] for key in keys}
            if any(not np.allclose([item[key] for key in keys], list(region.values())) for item in regions):
                raise ValueError('Templates use different alignment frames; one image rectangle cannot cover them consistently.')
            owner = self.reconstruction_owner
            if owner is not None and owner.reconstruction_region is not None:
                if any(not np.isclose(region[key], owner.reconstruction_region[key]) for key in keys):
                    raise ValueError('This compact reconstruction contains only its saved extraction region. '
                                     'Open the original analysis, choose Use manifest image region, then rebuild and save a new reconstruction.')
            self._bulk_mapping_update = True
            try:
                for key, value in region.items():
                    self.variables[key].set(str(value))
            finally:
                self._bulk_mapping_update = False
            self.invalidate()
            self.status.set(f"Manifest image region restored: {region['width_nm']:g} × {region['height_nm']:g} nm. "
                            'Build composite to update the reconstruction.')
            if rebuild:
                self.lift()
                self.build()
            return True
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror('Cannot restore image region', str(exc), parent=self)
            return False

    def load_templates(self):
        if self.busy:
            return
        if self.reconstruction_owner is not None:
            self.status.set('This session contains saved identifications. Switch to Classification to use the full analysis.')
            return
        self.owner._load_multiple_origami_custom_templates()
        self.refresh_templates()
        self.status.set('Templates loaded. Run Steps 1–4 in the Origami tab before reconstruction.')

    def load_picklist_batch(self):
        path = filedialog.askopenfilename(parent=self, title='Load manifest (image_manifest.json)', filetypes=[('RGB batch manifest', '*.json')])
        if not path:
            return
        try:
            document=json.loads(Path(path).read_text())
            self.apply_picklist_manifest(document, Path(path).name)
        except Exception as exc:
            messagebox.showerror('Cannot load RGB picklist batch',str(exc),parent=self)

    def apply_picklist_manifest(self, document, label='Image manifest'):
        params=self.first_params()
        geometry,codebook,mappings,defaults=saved_rgb_batch_mapping(document,self.rows,self.full_grid(params),params)
        if not self.rows:
            raise ValueError('Load the barcode classification templates first, then load the saved RGB batch.')
        self.batch_manifest = document
        self.geometry_settings,self.codebook=geometry,codebook
        self.refresh_templates()
        for name,row in self.rows.items():
            # Prevent unrelated control origami from inheriting old placements.
            row['fill_percent'].set('')
            row['include'].set(name in mappings)
            if name in mappings:
                for key,var in row.items():
                    var.set(mappings[name].get(key, '' if key == 'fill_percent' else var.get()))
                row['code']._applied_code=mappings[name]['code']
            else:
                row['code'].set('')
                row['color'].set('')
        for key,value in defaults.items():
            if self.reconstruction_owner is None or self.reconstruction_owner.reconstruction_region is None or key not in REGION_KEYS:
                self.variables[key].set(value)
        self.mirror_x.set(False)
        self.mirror_y.set(False)
        self.sort_mapping_rows()
        self.invalidate()
        missing=len(self.rows)-len(mappings)
        self.status.set(f'Loaded {label}: mapped {len(mappings)} templates; {missing} unmatched templates excluded. '
                        f'{len(codebook)-len(mappings)} batch designs not matched. Check the image-region preview; renamed templates can select a code manually.')

    def load_encoding(self):
        path = filedialog.askopenfilename(parent=self, title='Load image encoding settings', filetypes=[('JSON', '*.json')])
        if not path:
            return
        try:
            geometry, codebook = encoding_codebook(json.loads(Path(path).read_text()))
            sx, sy = float(geometry['site_pitch_x_nm']), float(geometry['site_pitch_y_nm'])
            params = self.first_params()
            grid = self.full_grid(params)
            if not (np.isclose(float(params.get('spacing_x_nm', sx)), sx) and np.isclose(float(params.get('spacing_y_nm', sy)), sy)):
                raise ValueError('Encoding site pitch differs from the loaded template. Load compatible templates first.')
            origin = geometry['image_origin_from_C12_H01_nm']
            expected_span = [np.ptp(manifest_column_positions(geometry)), 7 * sy]
            if not np.allclose(np.ptp(grid, axis=0), expected_span, atol=.05):
                raise ValueError('Encoding geometry requires the full 12-column, 8-row origami lattice, including its central gap. Load compatible templates, or enter the image rectangle and shifts manually.')
            defaults = image_region_defaults(geometry, grid, params)
            self.geometry_settings, self.codebook = geometry, codebook
            self.refresh_templates()
            for key, value in defaults.items():
                if self.reconstruction_owner is None or self.reconstruction_owner.reconstruction_region is None or key not in REGION_KEYS:
                    self.variables[key].set(value)
            for name in self.rows:
                self.apply_code(name)
            self.status.set(f'Loaded {len(codebook)} codes. Select the matching code for each template; color and shifts remain editable. Check the image-region preview.')
        except Exception as exc:
            messagebox.showerror('Cannot load encoding settings', str(exc), parent=self)

    def load_mappings(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[('JSON', '*.json')])
        if path:
            try:
                self.apply_configuration(json.loads(Path(path).read_text()))
            except Exception as exc:
                messagebox.showerror('Cannot load mappings', str(exc), parent=self)

    def save_mappings(self):
        try:
            document = self.configuration()
            path = filedialog.asksaveasfilename(parent=self, defaultextension='.json', initialfile='barcode_image_mappings.json')
            if path:
                Path(path).write_text(json.dumps(document, indent=2) + '\n')
                self.data_owner.origami_composite_configuration = document
        except Exception as exc:
            messagebox.showerror('Cannot save mappings', str(exc), parent=self)

    def exclusions(self, results, progress=None):
        excluded = {}
        for index, (name, payload) in enumerate(results.items(), 1):
            if progress:
                progress(f'Preparing exclusion sites: {name} ({index}/{len(results)} templates)')
            params = payload['params']
            if '_reconstruction_exclusions_nm' in params:
                excluded[name] = np.asarray(params['_reconstruction_exclusions_nm'], dtype=float).reshape(-1, 2)
                continue
            sites = [self.alignment_points(np.empty((0, 2)), params)]
            model = params.get('logical_model') or {}
            cells = sorted({int(i) for group in model.get('bit_physical_cells', ()) for i in group})
            if cells:
                sites.append(self.full_grid(params)[cells])
            excluded[name] = np.concatenate(sites).reshape(-1, 2)
        return excluded

    def cancel_region_preview(self):
        if self.preview_cancel is not None:
            self.preview_cancel.set()
            self.status.set('Stopping image-region preview…')

    def preview_region(self):
        if self.busy:
            return
        try:
            settings = self.settings()
            results = self.data_owner.origami_multi_template_results
            source = self.data_owner.origami_source_points_nm
            fallback_params = self.first_params()
            cancel = threading.Event()
            self.preview_cancel = cancel
            self.busy = True
            self.status.set('Preparing image-region preview…')
            def work():
                try:
                    with _progress_heartbeat(lambda text: self.events.put(('progress', text))) as report:
                        report('Selecting an accepted origami for the image-region preview…')
                        selected = None
                        for name, payload in results.items():
                            if cancel.is_set():
                                raise RegionPreviewCancelled()
                            mask = payload['picks'].accepted_mask
                            if np.any(mask):
                                selected = (name, payload, int(np.argmax(mask)))
                                break
                        # Match grid and marker sites to the selected example.
                        name, payload = (selected[:2] if selected else
                                         next(iter(results.items()), (None, None)))
                        params = payload['params'] if payload is not None else fallback_params
                        grid = self.full_grid(params)
                        sites = (self.exclusions({name: payload}, report)[name]
                                 if payload is not None else np.empty((0, 2)))
                        points, count = np.empty((0, 2)), 0
                        regions = getattr(payload['picks'], 'regions', ()) if selected else ()
                        has_saved_crop = selected is not None and len(regions) > selected[2]
                        if has_saved_crop:
                            # Geometry previews need only the selected saved
                            # crop. Never traverse the full acquisition here.
                            points, count = image_region_preview_points(
                                regions[selected[2]], payload['picks'].rectangle_corners_nm[selected[2]], grid, settings,
                                report, cancel.is_set)
                        if cancel.is_set():
                            raise RegionPreviewCancelled()
                        preview = dict(settings=settings, results=results, source=source, grid=grid,
                                       sites=sites, points=points, count=count, example=name if selected else None,
                                       has_saved_crop=has_saved_crop)
                    if not self._closed:
                        self.events.put(('region_preview', preview))
                except RegionPreviewCancelled:
                    if not self._closed:
                        self.events.put(('preview_cancelled', None))
                except Exception as exc:
                    if not self._closed:
                        self.events.put(('preview_error', str(exc)))
            threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.busy = False
            self.preview_cancel = None
            self.status.set('Preview failed: ' + str(exc))
            messagebox.showerror('Cannot preview region', str(exc), parent=self)

    def show_region_preview(self, preview):
        try:
            current_settings = self.settings()
        except (ValueError, tk.TclError):
            current_settings = None
        if (preview['settings'] != current_settings
                or preview['results'] is not self.data_owner.origami_multi_template_results
                or preview['source'] is not self.data_owner.origami_source_points_nm):
            self.status.set('Inputs changed during preview. Click Preview image region again.')
            return
        self.status.set('Drawing image-region preview…')
        self.update_idletasks()
        settings = preview['settings']
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.scatter(*preview['grid'].T, s=12, color='gray', label='Physical lattice')
        if preview.get('has_saved_crop') and len(preview['points']):
            weights = image_region_weights(preview['points'], preview['sites'], settings)
            colors = np.zeros((len(weights), 4))
            colors[:, :3] = [.12, .47, .71]
            colors[:, 3] = .25 * weights
            ax.scatter(*preview['points'].T, s=2, color=colors,
                       label='Saved classification crop (Gaussian weighted): ' + preview['example'])
        if len(preview['sites']):
            ax.scatter(*preview['sites'].T, marker='x', color='red', label='Marker sites (excluded throughout image region)')
        ax.add_patch(Rectangle((settings.left_nm, settings.top_nm - settings.height_nm), settings.width_nm,
                               settings.height_nm, fill=False, edgecolor='limegreen', linewidth=2,
                               label='Image extraction region'))
        mx, my = settings.blend_margin
        if mx or my:
            ax.add_patch(Rectangle((settings.left_nm - mx, settings.top_nm - settings.height_nm - my),
                                   *settings.blend_size, fill=False, edgecolor='orange', linestyle='--',
                                   label='Overlap blend rectangle (3σ)'))
        ax.set(xlabel='Aligned X (nm)', ylabel='Aligned Y (nm)', title=f'Image-side extraction · marker exclusion σ = {settings.exclusion_radius_nm:g} nm')
        ax.set_aspect('equal')
        ax.legend(fontsize=8)
        ax.autoscale_view()
        if len(preview['sites']) and settings.exclusion_radius_nm > 0:
            # Display the same nearest-marker Gaussian used by reconstruction.
            # A bounded raster needs only marker coordinates, never source data.
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            xs = xmin + (np.arange(512) + .5) * (xmax - xmin) / 512
            ys = ymin + (np.arange(512) + .5) * (ymax - ymin) / 512
            xx, yy = np.meshgrid(xs, ys)
            suppression = 1 - marker_exclusion_weights(
                np.column_stack((xx.ravel(), yy.ravel())), preview['sites'], settings.exclusion_radius_nm)
            cmap = LinearSegmentedColormap.from_list('marker_suppression', [(1, 0, 0, 0), (1, 0, 0, .65)])
            overlay = ax.imshow(suppression.reshape(512, 512), extent=(xmin, xmax, ymin, ymax),
                                origin='lower', cmap=cmap, vmin=0, vmax=1, zorder=0)
            bar = self.figure.colorbar(overlay, ax=ax, fraction=.035, pad=.03)
            bar.set_ticks([0, .25, .5, .75, 1], labels=['0%', '25%', '50%', '75%', '100%'])
            bar.set_label('Marker signal removed (Gaussian)')
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
        elif settings.exclusion_radius_nm == 0:
            ax.set_title('Image-side extraction · marker exclusion disabled (σ = 0 nm)')
        self.canvas.draw_idle()
        self.reveal_preview()
        if preview['example'] is None:
            self.status.set('No accepted origami; showing image-region geometry only.')
        elif not preview.get('has_saved_crop'):
            self.status.set(f"Preview ready: {preview['example']}; showing saved geometry. "
                            "Source localizations are read when building the reconstruction.")
        else:
            self.status.set(f"Preview ready: {preview['example']}; showing {len(preview['points']):,} "
                            f"of {preview['count']:,} nearby saved-crop localizations. "
                            "Image signal outside the classification crop is read when building the reconstruction.")

    def occupancy_settings(self):
        values = dict(self.occupancy_advanced)
        for key, var in self.occupancy_variables.items():
            text = var.get().strip()
            values[key] = None if key in ('overlay_density_per_on', 'gaussian_fwhm_nm') and not text else float(text)
        settings = OccupancySettings(**values)
        settings.validate()
        return settings

    def apply_occupancy_settings(self, values):
        settings = OccupancySettings(**values)
        settings.validate()
        values = asdict(settings)
        self.occupancy_advanced = {key: value for key, value in values.items() if key not in self.occupancy_variables}
        for key, var in self.occupancy_variables.items():
            var.set('' if values[key] is None else str(values[key]))

    def load_occupancy_settings(self):
        path = filedialog.askopenfilename(parent=self, title='Occupancy classification settings', filetypes=[('JSON', '*.json')])
        if not path:
            return
        try:
            self.apply_occupancy_settings(json.loads(Path(path).read_text()))
            self.invalidate()
        except Exception as exc:
            messagebox.showerror('Cannot load occupancy settings', str(exc), parent=self)

    def export_sample_study(self):
        if self.busy or self.result is None or 'populations' not in self.result:
            self.status.set('Build Binary Occupancy or Compare Both before exporting a sample-count study.')
            return
        path = filedialog.asksaveasfilename(parent=self, title='Sample-count study', defaultextension='.json', filetypes=[('JSON', '*.json')])
        if not path:
            return
        result = self.result
        self.busy = True
        def work():
            try:
                export_subsampling(result, path, progress=lambda text: self.events.put(('progress', text)))
                self.events.put(('sample_exported', path))
            except Exception as exc:
                self.events.put(('export_error', str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def new_bootstrap_draw(self):
        if self.busy:
            return
        try:
            seed = int(self.bootstrap_seed.get())
        except ValueError:
            self.status.set('Bootstrap seed must be a whole number.')
            return
        self.bootstrap_enabled.set(True)
        self.bootstrap_seed.set(str((seed + 1) % 2**32))
        self.build()

    def build(self):
        record_diagnostic("composite_build_requested")
        if self.busy:
            return
        self.status.set('Validating classification and capturing composite settings…')
        self.update_idletasks()
        try:
            if (getattr(self, 'analysis_source_rows', None)
                    or getattr(self.data_owner, 'reconstruction_analysis_sources', None)):
                from combined_reconstruction import source_spec
                requested = [source_spec(item['path'], item['threshold'].get()) for item in self.analysis_source_rows]
                applied = [source_spec(item['path'], item.get('threshold')) for item in
                           getattr(self.data_owner, 'reconstruction_analysis_sources', [])]
                if requested != applied:
                    raise ValueError('The file list or its ON thresholds changed. Click Apply file thresholds before building.')
            if self.data_owner.origami_identification_running:
                raise ValueError('Wait for classification to finish before reconstruction.')
            baseline = self.data_owner.origami_identification_baseline
            if baseline is not None and self.data_owner._origami_identification_snapshot() != baseline:
                raise ValueError('Identification settings changed. Rerun classification before reconstruction.')
            settings = self.settings()
            results = self.data_owner.origami_multi_template_results
            if not results:
                raise ValueError('Run Step 4 to classify templates before reconstruction.')
            if set(results) - set(self.rows):
                self.refresh_templates()
                raise ValueError('Classification templates changed. Review their mappings before building.')
            mappings = self.mapping_values()
            issues = reconstruction_mapping_issues(results, mappings)
            if issues:
                self.show_mapping_issues(issues)
                return
            source = self.data_owner.origami_source_points_nm
            configuration = self.configuration()
            reconstruction_mode = self.reconstruction_mode.get()
            if settings.fiducial_normalization and reconstruction_mode == MODES[1]:
                raise ValueError('Fiducial brightness normalization applies to localization signal. Choose Localization Overlay or Compare Both; binary occupancy remains ON/valid.')
            classifier = self.occupancy_settings() if reconstruction_mode != MODES[0] else None
            manifest = self.batch_manifest
            grids = {name: self.full_grid(payload['params']) for name, payload in results.items()} if classifier or settings.fiducial_normalization or manifest else None
            unclassified_count = int(self.data_owner.origami_multi_template_unclassified_count)
            source_path = str(self.data_owner.origami_loaded_source_path)
            self.data_owner.origami_composite_configuration = configuration
            check_reconstruction_disk_headroom()
            self.busy = True
            self.result = None
            self.result_inputs = None
            self.figure.clear()
            self.canvas.draw_idle()
            # Matplotlib axes contain cycles; release old preview arrays before
            # starting another allocation-heavy reconstruction worker.
            gc.collect()
            self.status.set('Extracting image-side localizations from accepted origami…')
            def work():
                try:
                    progress = lambda text: self.events.put(('progress', text))
                    with _progress_heartbeat(progress) as report:
                        exclusions = self.exclusions(results, report)
                        references = None
                        if settings.fiducial_normalization:
                            from fiducial_normalization import prepare_fiducial_references
                            references = prepare_fiducial_references(source, results, mappings, settings, manifest, grids, report)
                    if reconstruction_mode == MODES[0]:
                        result = reconstruct_composite(source, results, mappings, settings, exclusions, progress, references)
                    else:
                        result = reconstruct_occupancy(source, results, mappings, settings, manifest, grids,
                            classifier, exclusions, compare=reconstruction_mode == MODES[2], progress=progress, fiducial_references=references)
                    display_result = result.get('overlay') if 'populations' in result else result
                    progress('Finalizing source and mapping metadata…')
                    result['report']['unclassified_origami'] = unclassified_count
                    result['report']['source'] = source_path
                    result['report']['analysis_sources'] = configuration.get('analysis_sources', [])
                    result['report']['encoding_codes_without_observed_species'] = sorted(
                        set(configuration['codebook']) - {s.get('code', '') for s in result['report']['species'] if not s['missing']})
                    if not self._closed:
                        self.events.put(('result', (result, configuration, results, source)))
                except Exception as exc:
                    if not self._closed:
                        self.events.put(('error', str(exc)))
            threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.busy = False
            self.status.set('Reconstruction failed: ' + str(exc))
            messagebox.showerror('Cannot reconstruct', str(exc), parent=self)

    def poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                record_diagnostic('composite_event', kind=kind, message=payload if kind in ('progress', 'error') else 'result ready')
                if kind == 'progress':
                    self.status.set(payload)
                elif kind in ('region_preview', 'preview_cancelled', 'preview_error'):
                    cancelled = self.preview_cancel is not None and self.preview_cancel.is_set()
                    self.busy = False
                    self.preview_cancel = None
                    if kind == 'preview_cancelled' or cancelled:
                        self.status.set('Image-region preview cancelled.')
                    elif kind == 'preview_error':
                        self.status.set('Preview failed: ' + payload)
                        messagebox.showerror('Cannot preview region', payload, parent=self)
                    else:
                        try:
                            self.show_region_preview(payload)
                        except Exception as exc:
                            self.status.set('Preview failed: ' + str(exc))
                            messagebox.showerror('Cannot preview region', str(exc), parent=self)
                elif kind == 'design_classification':
                    self.busy = False
                    analysis, prepared, name, error = payload
                    try:
                        if error:
                            raise ValueError(error)
                        self.owner._install_origami_analysis(analysis, render=False)
                        self.owner.analysis_io_busy = False
                        if prepared is not None:
                            from threshold_application import install_classification
                            install_classification(self.owner, prepared)
                        self.select_classification_design(name)
                        self.status.set(f'Opened {name} in Classification.')
                    except Exception as exc:
                        messagebox.showerror('Cannot open design', str(exc), parent=self)
                    finally:
                        self.owner.analysis_io_busy = False
                elif kind == 'combined_analyses':
                    self.busy = False
                    try:
                        first_pool = not getattr(self.data_owner, 'reconstruction_analysis_sources', None)
                        if first_pool:
                            self.install_analysis_reconstruction(payload)
                        else:
                            self.reconstruction_owner = payload
                            self.restore_analysis_sources(payload.reconstruction_analysis_sources)
                            for widget in self.region_widgets.values():
                                widget.configure(state='normal')
                            self.refresh_templates()
                            self.invalidate()
                            self.figure.clear()
                            self.canvas.draw_idle()
                        self.restore_analysis_sources(payload.reconstruction_analysis_sources)
                        self.result_inputs = None
                        self.status.set(f'Combined {len(payload.reconstruction_analysis_sources)} files with their own ON thresholds. '
                                        'Review the shared mappings and normalization, then Build composite.')
                    except Exception as exc:
                        for item in self.analysis_source_rows:
                            item['entry'].state(['!disabled'])
                        self.status.set('Cannot install combined analyses: ' + str(exc))
                        messagebox.showerror('Cannot combine analyses', str(exc), parent=self)
                elif kind == 'on_threshold_applied':
                    self.busy = False
                    try:
                        self.install_on_threshold(*payload)
                    except Exception as exc:
                        self.status.set('Cannot apply threshold: ' + str(exc))
                        messagebox.showerror('Cannot apply threshold', str(exc), parent=self)
                    finally:
                        applying = self.__dict__.pop('_on_threshold_applying_owner', None)
                        if applying is not None:
                            applying.analysis_io_busy = False
                elif kind == 'analysis_reconstruction_loaded':
                    self.busy = False
                    try:
                        self.install_analysis_reconstruction(payload)
                    except Exception as exc:
                        self.status.set('Cannot apply reconstruction inputs: ' + str(exc))
                        messagebox.showerror('Cannot apply reconstruction inputs', str(exc), parent=self)
                elif kind == 'session_loaded':
                    self.busy = False
                    self.result = None
                    self.result_inputs = None
                    self.reconstruction_owner = payload
                    if self.analysis_pool is not None:
                        self.analysis_pool.close()
                        self.analysis_pool = None
                    self.restore_analysis_sources(getattr(payload, 'reconstruction_analysis_sources', []))
                    self._bulk_mapping_update = True
                    try:
                        self.status.set('Applying saved RGB mappings and reconstruction settings…')
                        self.update_idletasks()
                        self.apply_configuration(payload.origami_composite_configuration)
                    except Exception as exc:
                        self.finish_session_dialog()
                        self.status.set('Cannot apply reconstruction session: ' + str(exc))
                        messagebox.showerror('Cannot apply reconstruction session', str(exc), parent=self)
                    else:
                        self.finish_session_dialog()
                        self.status.set('Reconstruction session loaded. RGB batch mappings applied; saved image region is fixed. Click Build composite.')
                    finally:
                        self._bulk_mapping_update = False
                elif kind == 'session_saved':
                    self.finish_session_dialog()
                    self.busy = False
                    self.status.set('Reconstruction session saved: ' + payload + '. Reopen it directly after restarting; no full analysis load is needed.')
                elif kind == 'session_error':
                    self.finish_session_dialog()
                    self.busy = False
                    self.status.set('Reconstruction session failed: ' + payload)
                    messagebox.showerror('Cannot open/save reconstruction session', payload, parent=self)
                elif kind == 'sample_exported':
                    self.busy = False
                    self.status.set('Saved reproducible sample-count reconstructions, metrics and plot: ' + payload)
                elif kind == 'exported':
                    self.busy = False
                    self.status.set('Saved PNG images, numerical arrays and report; occupancy exports also include individual, summary and error CSV tables.')
                elif kind == 'export_error':
                    self.busy = False
                    self.status.set('Export failed: ' + payload)
                    messagebox.showerror('Cannot export composite', payload, parent=self)
                elif kind == 'error':
                    self.busy = False
                    for item in getattr(self, 'analysis_source_rows', ()):
                        item['entry'].state(['!disabled'])
                    applying = self.__dict__.pop('_on_threshold_applying_owner', None)
                    if applying is not None:
                        applying.analysis_io_busy = False
                    self.status.set('Reconstruction failed: ' + payload)
                    messagebox.showerror('Cannot reconstruct', payload, parent=self)
                else:
                    self.busy = False
                    result, configuration, results, source = payload
                    try:
                        current_configuration = self.configuration()
                    except (ValueError, tk.TclError):
                        current_configuration = None
                    if (configuration != current_configuration or results is not self.data_owner.origami_multi_template_results
                            or source is not self.data_owner.origami_source_points_nm):
                        self.status.set('Inputs changed during reconstruction. Build again to use the updated inputs.')
                        continue
                    result['report']['mapping_configuration'] = configuration
                    self.result = result
                    self.result_inputs = (results, source)
                    species = result['report']['species']
                    self.status.set('Drawing composite preview…')
                    self.update_idletasks()
                    self.plot_result()
                    self.reveal_preview()
                    self.status.set(f"{sum(s['accepted_origami'] for s in species)} origami; {sum(s['missing'] for s in species)} missing species. "
                                    f"{len(result['report'].get('synthetic_replacements', []))} synthetic replacements. Per-template counts are included in the exported report.")
                    bootstrap = result['report'].get('bootstrap', {})
                    if bootstrap.get('enabled'):
                        self.status.set(self.status.get() + f" Bootstrap: {bootstrap['count_per_template']:,} draws per observed template; seed {bootstrap['seed']}.")
        except queue.Empty:
            pass
        self.poll_after_id = self.after(100, self.poll)

    def show_template_heatmaps(self):
        if self.result is None or 'populations' not in self.result:
            self.status.set('Build Binary Occupancy or Compare Both, then select a Diagnostic template to inspect its heatmaps.')
            return
        self.view.set('Template heatmaps')
        self.plot_result()
        self.reveal_preview()

    def plot_result(self):
        self._inspection_axes = {}
        self._inspection_marker = None
        if self.result is None:
            return
        display_result = self.result.get('overlay') if 'populations' in self.result else self.result
        if display_result is not None:
            from display_white_point import apply_to_composite
            percentile = getattr(self, 'active_display_percentile', None)
            try:
                display_note = apply_to_composite(display_result, percentile)
            except ValueError as exc:
                apply_to_composite(display_result, None)
                display_note = str(exc) + ' Using per-image maximum.'
            if hasattr(self, 'display_white_status'):
                self.display_white_status.set(display_note)
        elif hasattr(self, 'display_white_status'):
            self.display_white_status.set('White-point scaling applies to localization overlays. Binary occupancy values are unchanged.')
        if 'populations' in self.result:
            keys = list(self.result['populations'])
            self.occupancy_barcode_selector.configure(values=keys)
            if self.occupancy_barcode.get() not in keys:
                self.occupancy_barcode.set(keys[0])
            try:
                position = max(0, int(self.occupancy_position.get()) - 1)
            except ValueError:
                position = 0
            occupancy_figure(self.result, self.view.get(), self.occupancy_barcode.get(), position, self.figure,
                             show_grid=self.occupancy_show_grid.get(), show_values=self.occupancy_show_values.get(),
                             full_grid=self.occupancy_full_grid.get())
            mode = self.view.get()
            if mode in ('Composite', 'Red', 'Green', 'Blue', 'Coverage', 'Site occupancy'):
                self._inspection_axes[self.figure.axes[0]] = (self.result, mode not in ('Coverage', 'Site occupancy'),
                    mode if mode in ('Red', 'Green', 'Blue') else None)
            elif mode == 'Comparison' and 'overlay' in self.result:
                self._inspection_axes[self.figure.axes[0]] = (self.result['overlay'], False, None)
                self._inspection_axes[self.figure.axes[1]] = (self.result, True, None)
            self.canvas.draw_idle()
            return
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        mode = self.view.get()
        if mode not in ('Composite', 'Red', 'Green', 'Blue', 'Coverage'):
            ax.text(.1, .5, 'Select Binary Occupancy or Compare Both and rebuild for diagnostics.')
            self.canvas.draw_idle()
            return
        image = self.result['rgb']
        if mode == 'Coverage':
            image = self.result['coverage'].sum(axis=2)
        elif mode != 'Composite':
            channel = ('Red', 'Green', 'Blue').index(mode)
            image = np.zeros_like(image)
            image[:, :, channel] = self.result['rgb'][:, :, channel]
        px = self.result['report']['output_pixel_nm']
        ax.imshow(image, origin='upper', extent=(0, image.shape[1] * px, image.shape[0] * px, 0))
        self._inspection_axes[ax] = (self.result, False, mode if mode in ('Red', 'Green', 'Blue') else None)
        ax.grid(False, which='both')
        ax.set(xlabel='Display X (nm)', ylabel='Display Y (nm)', title=mode + (' · extraction-region coverage' if mode == 'Coverage' else ' · shared RGB brightness scale'))
        bootstrap = self.result['report'].get('bootstrap', {})
        if self.result['report'].get('normalization') == 'fiducial brightness':
            ax.set_title(ax.get_title() + ' · fiducial normalized')
        if bootstrap.get('enabled'):
            ax.set_title(ax.get_title() + f"\nBootstrap: {bootstrap['count_per_template']:,} draws/template · seed {bootstrap['seed']}")
        self.canvas.draw_idle()

    def apply_display_white_point(self):
        if self.busy:
            self.status.set('Wait for the current operation before changing the display white point.')
            return
        from display_white_point import log_white_point_percentile, white_point, normalized_density
        try:
            value = log_white_point_percentile(self.display_percentile.get()) if self.display_white_enabled.get() else None
            target = (self.result.get('overlay') if 'populations' in self.result else self.result) if self.result else None
            if value is not None and target is not None and np.any(target['density'] > 0):
                white_point(np.max(normalized_density(target['density']), axis=2), value)
        except ValueError as exc:
            messagebox.showerror('Invalid display white point', str(exc), parent=self)
            return
        self.active_display_percentile = value
        self.plot_result()
        self.status.set('Display white point updated. Raw densities, barcode assignments, and RMSE are unchanged.')

    def open_density_rmse(self, fwhm=None):
        from density_rmse_ui import open_density_rmse
        try:
            region = self.result['report']['settings'] if self.result is not None else asdict(self.settings())
        except (ValueError, tk.TclError) as exc:
            self.status.set(f'Cannot evaluate density error: {exc}')
            return
        variable = getattr(self.owner, 'origami_expected_fwhm_nm', None)
        open_density_rmse(self, self.data_owner, self.full_grid, manifest=self.batch_manifest,
                          mappings=self.mapping_values(), image_region=region,
                          fwhm=fwhm if fwhm is not None else (variable.get() if variable is not None else None))

    def inspect_reconstruction_click(self, event):
        if (self.result is None or event.button != 1 or event.xdata is None or event.ydata is None
                or self.toolbar.mode or event.inaxes not in self._inspection_axes):
            return
        from reconstruction_inspector import canonical_pixel, contributing_templates, ReconstructionInspector
        result, gaussian, channel = self._inspection_axes[event.inaxes]
        image = event.inaxes.images[0]
        height, width = image.get_array().shape[:2]
        left, right, bottom, top = image.get_extent()
        column = int(np.floor((event.xdata - left) / (right - left) * width))
        y0, y1 = (top, bottom) if image.origin == 'upper' else (bottom, top)
        row = int(np.floor((event.ydata - y0) / (y1 - y0) * height))
        point = canonical_pixel(result, row, column, (height, width), gaussian)
        if point is None:
            return
        marker = self.__dict__.get('_inspection_marker')
        if marker is not None and marker.axes is not None:
            marker.remove()
        self._inspection_marker, = event.inaxes.plot(event.xdata, event.ydata, marker='+',
            color='cyan', markersize=13, markeredgewidth=1.8, linestyle='none')
        self.canvas.draw_idle()
        # Include every color at the clicked section so the inspector can
        # compare the full RGB stack even when opened from a channel view.
        configuration = self.result['report'].get('mapping_configuration', {})
        manifest = (configuration.get('rgb_batch_manifest') or self.batch_manifest
                    or getattr(self.data_owner, 'origami_image_manifest', None))
        geometry = (manifest or {}).get('geometry') or configuration.get('geometry')
        hits = contributing_templates(result, point, gaussian=gaussian, geometry=geometry)
        results = self.data_owner.origami_multi_template_results
        grids = {}
        for hit in hits:
            entry = results.get(hit['template'])
            params = entry['params'] if entry else self.first_params()
            grids[hit['template']] = self.full_grid(params)
        variable = getattr(self.owner, 'origami_expected_fwhm_nm', None)
        self._reconstruction_inspector = ReconstructionInspector(self, hits, point, results,
            getattr(self.data_owner, 'origami_multi_template_overlay_results', {}), grids, manifest,
            variable.get() if variable is not None else None, configuration.get('mappings'),
            image_region=result['report']['settings'],
            fiducial_references=result.get('overlay', result)['report'].get('fiducial_references'))

    def open_design_classification(self, name, source_path='', inspected_results=None):
        app = self.owner
        if (self.busy or app.origami_identification_running or getattr(app, 'analysis_io_busy', False)
                or getattr(app, 'active_worker_count', 0) or getattr(app, 'session_load_in_progress', False)):
            messagebox.showinfo('Analysis busy', 'Wait for the current operation to finish.', parent=self)
            return
        if inspected_results is not self.data_owner.origami_multi_template_results:
            messagebox.showinfo('Reconstruction changed', 'Open the design from the current reconstruction again.', parent=self)
            return
        if self.data_owner is app:
            self.select_classification_design(name)
            return
        sources = getattr(self.data_owner, 'reconstruction_analysis_sources', [])
        spec = next((item for item in sources if item['path'] == source_path), None)
        path = Path(source_path or getattr(self.data_owner, 'reconstruction_path', ''))
        if path.suffix != '.paintanalysis' or not path.is_file():
            messagebox.showinfo('Full analysis needed', 'Open the original completed .paintanalysis file to inspect all Classification views.', parent=self)
            return
        threshold = spec.get('threshold') if spec else None
        if not sources:
            from threshold_sweep import original_on_thresholds
            threshold = original_on_thresholds(inspected_results).get(name)
        records = app._analysis_record_types()
        self.busy = app.analysis_io_busy = True
        self.status.set('Loading full analysis for Classification…')
        def work():
            try:
                analysis = app._read_origami_analysis_file(path, records,
                    status_callback=lambda update: self.events.put(('progress', str(update.get('stage', 'Loading analysis')))))
                results = analysis['state']['origami_multi_template_results']
                if name not in results:
                    raise ValueError(f'{name} is not present in this analysis file. Select another file.')
                prepared = None
                if threshold is not None:
                    from threshold_sweep import sweep_thresholds
                    from threshold_application import prepare_classification
                    sweep = sweep_thresholds(results, threshold, threshold)
                    prepared = prepare_classification(sweep, 0, results,
                        lambda text: self.events.put(('progress', text)))
                self.events.put(('design_classification', (analysis, prepared, name, None)))
            except Exception as exc:
                self.events.put(('design_classification', (None, None, name, str(exc))))
            finally:
                if self._closed:
                    app.analysis_io_busy = False
        threading.Thread(target=work, daemon=True).start()

    def select_classification_design(self, name):
        app = self.owner
        if name not in app.origami_multi_template_results:
            raise ValueError(f'{name} is not present in Classification.')
        app.origami_template_result_view.set(name)
        app._show_origami_stage('Identify')
        app._on_origami_template_result_selection()
        from paint_analysis_gui import ORIGAMI_TAB
        app.notebook.select(ORIGAMI_TAB)

    def load_analysis_reconstruction(self, path, filter_series=None):
        if self.busy:
            self.status.set('Wait for the current reconstruction operation to finish.')
            return
        self.busy = True
        self.status.set('Loading only reconstruction inputs from analysis…')
        def work():
            try:
                inputs = load_reconstruction_from_analysis(
                    path, lambda text: self.events.put(('progress', text)), filter_series)
                if not self._closed:
                    self.events.put(('analysis_reconstruction_loaded', inputs))
            except Exception as exc:
                if not self._closed:
                    self.events.put(('session_error', str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def install_analysis_reconstruction(self, inputs):
        self.result = None
        self.result_inputs = None
        self.reconstruction_owner = inputs
        if not getattr(inputs, 'reconstruction_analysis_sources', None) and getattr(self, 'analysis_pool', None) is not None:
            self.analysis_pool.close()
            self.analysis_pool = None
        if hasattr(self, 'analysis_source_table'):
            self.restore_analysis_sources(getattr(inputs, 'reconstruction_analysis_sources', []))
        self._bulk_mapping_update = True
        try:
            self.rows = {}
            self.codebook = {}
            self.geometry_settings = {}
            self.batch_manifest = None
            configuration = inputs.origami_composite_configuration
            if configuration:
                self.apply_configuration(configuration)
            else:
                self.refresh_templates()
                params = self.first_params()
                grid = self.full_grid(params)
                sx, sy = float(params.get('spacing_x_nm', 9.9)), float(params.get('spacing_y_nm', 5.1))
                left, right = grid[:, 0].min(), grid[:, 0].max()
                bottom, top = grid[:, 1].min(), grid[:, 1].max()
                defaults = CompositeSettings(left_nm=(left + right) / 2, top_nm=top + sy / 2,
                                             width_nm=(right - left + sx) / 2, height_nm=top - bottom + sy)
                for key, variable in self.variables.items():
                    variable.set(getattr(defaults, key))
                self.normalization.set('origami')
                self.normalize_overlap.set(False)
                self.mirror_x.set(False)
                self.mirror_y.set(False)
                for widget in self.region_widgets.values():
                    widget.configure(state='normal')
            manifest = getattr(inputs, 'origami_image_manifest', None)
            if manifest is not None and manifest != self.batch_manifest:
                self.apply_picklist_manifest(manifest, 'Saved classification manifest')
            self.figure.clear()
            self.canvas.draw_idle()
        finally:
            self._bulk_mapping_update = False
        self.status.set('Reconstruction inputs loaded without restoring the full analysis. '
                        + ('Saved RGB mappings restored. ' if self.batch_manifest else 'Load the RGB picklist batch manifest. ')
                        + 'Define the image region, then Build composite or Save reconstruction session for faster reopening.')

    def load_session(self, path=None):
        if self.busy:
            return
        if path is None:
            path = filedialog.askopenfilename(parent=self, title='Open standalone reconstruction session',
                                              filetypes=[('Reconstruction session', '*.paintrecon')])
        if not path:
            return
        self.busy = True
        self.status.set('Opening reconstruction session…')
        try:
            self.show_session_dialog(loading=True)
        except Exception as exc:
            self.busy = False
            self.finish_session_dialog()
            self.status.set('Cannot open reconstruction session: ' + str(exc))
            messagebox.showerror('Cannot open reconstruction session', str(exc), parent=self)
            return
        def work():
            try:
                loaded = load_reconstruction_session(path, lambda text: self.events.put(('progress', text)))
                if not self._closed:
                    self.events.put(('session_loaded', loaded))
            except Exception as exc:
                if not self._closed:
                    self.events.put(('session_error', str(exc)))
        try:
            threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.busy = False
            self.finish_session_dialog()
            self.status.set('Cannot open reconstruction session: ' + str(exc))
            messagebox.showerror('Cannot open reconstruction session', str(exc), parent=self)

    def show_session_dialog(self, loading=False):
        self.session_io_busy = True
        dialog = WorkspaceTab(self)
        self.session_dialog = dialog
        dialog.title('Loading reconstruction session' if loading else 'Saving reconstruction session')
        dialog.transient(self)
        dialog.resizable(False, False)
        dialog.protocol('WM_DELETE_WINDOW', self.prevent_close_during_session_io)
        ttk.Label(dialog, text='Loading...' if loading else 'Saving...', font=('TkDefaultFont', 14)).pack(padx=25, pady=(20, 10))
        ttk.Label(dialog, text='Please wait. This tab will close when loading is complete.' if loading else 'Please wait. This tab will close when saving is complete.').pack(padx=25, pady=(0, 10))
        ttk.Label(dialog, textvariable=self.status, wraplength=460).pack(padx=25, pady=(0, 15))
        progress = ttk.Progressbar(dialog, mode='indeterminate', length=400)
        self.session_progress = progress
        progress.pack(padx=25, pady=(0, 20))
        progress.start()
        dialog.grab_set()
        dialog.focus_set()

    def prevent_close_during_session_io(self):
        if not self.__dict__.get('session_io_busy', False):
            return False
        dialog = self.__dict__.get('session_dialog')
        if dialog is not None:
            dialog.lift()
            dialog.bell()
        return True

    def finish_session_dialog(self):
        self.session_io_busy = False
        progress = self.__dict__.pop('session_progress', None)
        if progress is not None:
            progress.stop()
        dialog = self.__dict__.pop('session_dialog', None)
        if dialog is not None:
            dialog.grab_release()
            dialog.destroy()

    def save_session(self):
        if self.busy:
            return
        try:
            data = self.data_owner
            if data.origami_identification_running:
                raise ValueError('Wait for classification to finish before saving a reconstruction session.')
            if (data.origami_identification_baseline is not None
                    and data._origami_identification_snapshot() != data.origami_identification_baseline):
                raise ValueError('Identification settings changed. Rerun classification before saving.')
            results = data.origami_multi_template_results
            if not results:
                raise ValueError('Run Step 4 to classify templates before saving a reconstruction session.')
            if not self.batch_manifest:
                region_values = {key: self.variables[key].get() for key in REGION_KEYS}
                self.load_picklist_batch()
                # Saving uses the region the user defined, even when importing
                # the required batch manifest as part of this action.
                for key, value in region_values.items():
                    self.variables[key].set(value)
                if not self.batch_manifest:
                    self.status.set('Load the RGB picklist batch to include it in the reconstruction session.')
                    return
            configuration = self.configuration()
            issues = reconstruction_mapping_issues(results, configuration['mappings'])
            if issues:
                self.show_mapping_issues(issues)
                return
            path = filedialog.asksaveasfilename(parent=self, title='Save standalone reconstruction session',
                                               defaultextension='.paintrecon', initialfile='image_reconstruction.paintrecon',
                                               filetypes=[('Reconstruction session', '*.paintrecon')])
            if not path:
                return
            source = data.origami_source_points_nm
            source_path = str(data.origami_loaded_source_path)
            unclassified_count = int(data.origami_multi_template_unclassified_count)
            self.busy = True
            self.status.set('Preparing reconstruction session…')
            self.show_session_dialog()
            def work():
                try:
                    progress = lambda text: self.events.put(('progress', text))
                    with _progress_heartbeat(progress) as report:
                        exclusions = self.exclusions(results, report)
                        report('Preparing saved template geometry…')
                        grids = {name: self.full_grid(result['params']) for name, result in results.items()}
                    save_reconstruction_session(path, source, results, configuration, exclusions, grids,
                                                source_path, unclassified_count, progress)
                    if not self._closed:
                        self.events.put(('session_saved', path))
                except Exception as exc:
                    if not self._closed:
                        self.events.put(('session_error', str(exc)))
            threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.busy = False
            self.finish_session_dialog()
            self.status.set('Cannot save reconstruction session: ' + str(exc))
            messagebox.showerror('Cannot save reconstruction session', str(exc), parent=self)

    def export(self):
        if self.busy:
            return
        try:
            if self.result is None:
                raise ValueError('Build the composite before exporting.')
            if (self.result_inputs[0] is not self.data_owner.origami_multi_template_results
                    or self.result_inputs[1] is not self.data_owner.origami_source_points_nm):
                raise ValueError('Classification or source changed. Build the composite again.')
            baseline = self.data_owner.origami_identification_baseline
            if baseline is not None and self.data_owner._origami_identification_snapshot() != baseline:
                raise ValueError('Identification settings changed. Rerun classification and rebuild before export.')
            path = filedialog.asksaveasfilename(parent=self, defaultextension='.png', initialfile='origami_composite.png', filetypes=[('PNG', '*.png')])
            if path:
                result = self.result
                self.busy = True
                self.status.set('Preparing composite export…')
                def work():
                    try:
                        (export_occupancy if 'populations' in result else export_composite)(result, path, lambda text: self.events.put(('progress', text)))
                        if not self._closed:
                            self.events.put(('exported', None))
                    except Exception as exc:
                        if not self._closed:
                            self.events.put(('export_error', str(exc)))
                threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.busy = False
            self.status.set('Export failed: ' + str(exc))
            messagebox.showerror('Cannot export composite', str(exc), parent=self)

    def close(self):
        if self.__dict__.get('session_io_busy', False):
            self.prevent_close_during_session_io()
            return
        try:
            self.data_owner.origami_composite_configuration = self.configuration()
        except (ValueError, tk.TclError):
            pass
        self._closed = True
        if getattr(self, 'analysis_pool', None) is not None and not self.busy:
            self.analysis_pool.close()
        inspector = self.__dict__.get('_reconstruction_inspector')
        if inspector is not None and not inspector.closed:
            inspector.close()
        cancel = self.__dict__.get('preview_cancel')
        if cancel is not None:
            cancel.set()
        self.after_cancel(self.poll_after_id)
        self.result = None
        self.result_inputs = None
        self.reconstruction_owner = None
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        if getattr(self.owner, 'origami_composite_window', None) is self:
            self.owner.origami_composite_window = None
        self.destroy()
