"""Interactive fixed-alignment threshold experiments in a workspace tab."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import queue
import re
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from workspace_tab import WorkspaceTab
from workspace_toolbar import WorkspaceToolbar
from threshold_sweep import STATUS, SweepCancelled, sweep_thresholds, load_sweep_measurements, check_cancel
from threshold_sweep import original_threshold_label, threshold_range_spec, threshold_text
from threshold_reconstruction import SweepReconstruction
from template_sort import TEMPLATE_SORT_FIELDS, order_template_mappings
from threshold_gallery import ThresholdGallery
from scrollable_plot import ScrollablePlot, parse_plot_height
import tab_dialogs as messagebox


def histogram_order(sweep, row, mappings, field, descending=False):
    """Return display indices; retain the assignment/codebook column identities."""
    if field == 'Original order':
        indices = np.arange(len(sweep.names))
        return indices[::-1] if descending else indices
    rows, params = {}, {}
    for name in sweep.names:
        params[name] = sweep.results.get(name, {}).get('params', {})
        model = params[name].get('logical_model') or params[name].get('digital_pixel_model') or {}
        bits = model.get('active_bits')
        values = {}
        if bits is not None and len(bits) and all(bit in (0, 1) for bit in bits):
            values['code'] = ''.join(str(int(bit)) for bit in bits)
        else:
            match = re.fullmatch(r'design_[0-9]+_code_([0-9]+)', name)
            if match:
                values['code'] = format(int(match[1]), 'b')
        values.update(mappings.get(name, {}))
        rows[name] = values
    names = order_template_mappings(rows, dict(zip(sweep.names, sweep.counts[row])), field, descending, params)
    indices = {name: index for index, name in enumerate(sweep.names)}
    return np.array([indices[name] for name in names])


class ThresholdSweepTab(WorkspaceTab):
    def __init__(self, parent):
        super().__init__(parent)
        self.title('Barcode ON threshold sweep')
        self.reconstruction = parent
        self.sweep = None
        self.images = None
        self.busy = False
        self.loading_analysis = False
        self.applying_owner = None
        self.closed = False
        self.cancelled = threading.Event()
        self.events = queue.Queue()
        self.progress_lock = threading.Lock()
        self.last_progress_time = 0.
        self.build_started = None
        self.build_state = None
        self.select_best_after_build = False
        self.start_value = tk.StringVar(self, '5')
        self.stop_value = tk.StringVar(self, '15')
        self.step_value = tk.StringVar(self, '1')
        self.selected = tk.StringVar(self)
        self.page_number = tk.IntVar(self, 1)
        self.all_designs = tk.BooleanVar(self, True)
        self.histogram_page_label = tk.StringVar(self)
        self.histogram_sort = tk.StringVar(self, 'Original order')
        self.histogram_descending = tk.BooleanVar(self, False)
        self.candidate = tk.StringVar(self, '0')
        self.status = tk.StringVar(self, 'Enter an ON-threshold range and step size, then Run sweep. The end is included only if reached by the step.')
        self.summary = tk.StringVar(self)
        self.fwhm = tk.StringVar(self, 'manifest')
        self.active_display_percentile = getattr(parent, 'active_display_percentile', 99.)
        from display_white_point import percentile_log_white_point
        self.display_percentile = tk.StringVar(self, percentile_log_white_point(self.active_display_percentile or 99))
        self.display_white_enabled = tk.BooleanVar(self, self.active_display_percentile is not None)
        self.normalization = tk.StringVar(self, 'origami')
        self.bootstrap_enabled = tk.BooleanVar(self, False)
        self.bootstrap_count = tk.StringVar(self, '250')
        self.bootstrap_seed = tk.StringVar(self, '0')
        self.fiducial_radius = tk.StringVar(self, '3')
        self.normalize_overlap = tk.BooleanVar(self, False)
        self.normalization_widgets = []
        self.source_label = tk.StringVar(self, value=str(getattr(parent.data_owner, 'reconstruction_path', '') or 'Current analysis'))
        self.page_scroll = ScrollablePlot(self)
        self.page_scroll.pack(fill='both', expand=True)
        self.page_scroll.set_minimum(1, 1)
        self.page = ttk.Frame(self.page_scroll.viewport)
        self.page_scroll.attach(self.page, follow_content=True)
        source_controls = ttk.Frame(self.page, padding=8)
        source_controls.pack(fill='x')
        ttk.Button(source_controls, text='Open completed analysis…', command=self.open_analysis).pack(side='left')
        ttk.Button(source_controls, text='Reconstruction settings / manifest…', command=parent.lift).pack(side='left', padx=6)
        ttk.Label(source_controls, textvariable=self.source_label, wraplength=700).pack(side='left', padx=6)
        self.original_threshold = tk.StringVar(self, value=original_threshold_label(parent.data_owner.origami_multi_template_results))
        ttk.Label(self.page, textvariable=self.original_threshold, wraplength=1200).pack(fill='x', padx=8)
        controls = ttk.Frame(self.page, padding=8)
        controls.pack(fill='x')
        ttk.Label(controls, text='Min locs / group position:').pack(side='left')
        ttk.Entry(controls, textvariable=self.start_value, width=6).pack(side='left', padx=4)
        ttk.Label(controls, text='through').pack(side='left')
        ttk.Entry(controls, textvariable=self.stop_value, width=6).pack(side='left', padx=4)
        ttk.Label(controls, text='Step:').pack(side='left')
        ttk.Entry(controls, textvariable=self.step_value, width=6).pack(side='left', padx=4)
        self.run_button = ttk.Button(controls, text='Run sweep', command=self.run)
        self.run_button.pack(side='left', padx=6)
        ttk.Button(controls, text='Cancel', command=self.cancelled.set).pack(side='left')
        ttk.Button(controls, text='Export sweep…', command=self.export).pack(side='right')
        ttk.Label(self.page, text='Reuses saved group counts. Alignment, prominence, other QC gates, duplicate and tile-halo exclusions stay fixed. '
                  'Images use Localization overlay with the reconstruction mapping and geometry, and the normalization controls below. '
                  'This tests digital decoding only; Step 2 is not refitted.', wraplength=1200).pack(fill='x', padx=8)
        selected = ttk.Frame(self.page, padding=8)
        selected.pack(fill='x')
        ttk.Label(selected, text='View threshold:').pack(side='left')
        self.threshold_box = ttk.Combobox(selected, textvariable=self.selected, state='readonly', width=8)
        self.threshold_box.pack(side='left', padx=6)
        self.threshold_box.bind('<<ComboboxSelected>>', lambda event: self.refresh())
        ttk.Button(selected, text='Build selected image', command=self.build_selected).pack(side='left', padx=4)
        ttk.Button(selected, text='Build all images', command=self.build_all).pack(side='left', padx=4)
        ttk.Button(selected, text='Apply threshold to Classification', command=self.apply_classification).pack(side='left', padx=8)
        simulation_controls = ttk.Frame(self.page, padding=(8, 0))
        simulation_controls.pack(fill='x')
        ttk.Label(simulation_controls, text='Simulated FWHM (nm):').pack(side='left')
        self.fwhm_entry = ttk.Entry(simulation_controls, textvariable=self.fwhm, width=10)
        self.fwhm_entry.pack(side='left', padx=6)
        self.fwhm_entry.bind('<Return>', lambda event: self.apply_fwhm())
        ttk.Button(simulation_controls, text='Apply FWHM', command=self.apply_fwhm).pack(side='left', padx=4)
        ttk.Button(simulation_controls, text='Use manifest', command=self.use_manifest_fwhm).pack(side='left', padx=4)
        ttk.Button(simulation_controls, text='Go to lowest NRMSE', command=self.select_best).pack(side='left')
        ttk.Label(simulation_controls, text='Fixed full-manifest RGB reference; one brightness normalization across all colors.').pack(side='left', padx=8)
        normalization_box = ttk.LabelFrame(self.page, text='Reconstruction normalization for this sweep', padding=5)
        normalization_box.pack(fill='x', padx=8, pady=4)
        for column, (value, label) in enumerate((('sum', 'Summed signal'),
                ('origami', 'Average signal per origami within each species'), ('fiducial', 'Fiducial brightness'))):
            widget = ttk.Radiobutton(normalization_box, text=label, variable=self.normalization, value=value)
            widget.grid(row=0, column=column, sticky='w', padx=4)
            self.normalization_widgets.append(widget)
        actions = ttk.Frame(normalization_box)
        actions.grid(row=0, column=3, sticky='w')
        ttk.Button(actions, text='Apply normalization', command=self.apply_normalization).pack(side='left', padx=4)
        ttk.Button(actions, text='Copy from reconstruction', command=self.copy_normalization).pack(side='left', padx=4)
        sampling = ttk.Frame(normalization_box)
        sampling.grid(row=1, column=0, columnspan=4, sticky='w', pady=3)
        widget = ttk.Checkbutton(sampling, text='Bootstrap (with replacement)', variable=self.bootstrap_enabled)
        widget.pack(side='left', padx=4)
        self.normalization_widgets.append(widget)
        for label, variable in (('Draws per template (N)', self.bootstrap_count), ('Random seed', self.bootstrap_seed),
                                ('Fiducial radius (nm)', self.fiducial_radius)):
            ttk.Label(sampling, text=label).pack(side='left', padx=(8, 4))
            widget = ttk.Entry(sampling, textvariable=variable, width=8)
            widget.pack(side='left')
            self.normalization_widgets.append(widget)
        widget = ttk.Checkbutton(sampling, text='Normalize overlapping sections', variable=self.normalize_overlap)
        widget.pack(side='left', padx=8)
        self.normalization_widgets.append(widget)
        ttk.Label(normalization_box, text='Initial choices come from reconstruction. Edits here apply only to this sweep; Apply updates all built images and scores.',
                  wraplength=1150).grid(row=2, column=0, columnspan=4, sticky='w', padx=4)
        display_controls = ttk.Frame(self.page, padding=(8, 4))
        display_controls.pack(fill='x')
        ttk.Checkbutton(display_controls, text='Measured display white point', variable=self.display_white_enabled,
                        command=self.apply_display_white_point).pack(side='left')
        display_entry = ttk.Entry(display_controls, textvariable=self.display_percentile, width=6)
        display_entry.pack(side='left', padx=4)
        display_entry.bind('<Return>', lambda event: self.apply_display_white_point())
        ttk.Label(display_controls, text='log tail (2 = 99%, 3 = 99.9%, max = 100%)').pack(side='left')
        ttk.Button(display_controls, text='Apply display', command=self.apply_display_white_point).pack(side='left', padx=6)
        ttk.Label(display_controls, text='Lower values brighten. Display only; RGB ratios and NRMSE are preserved.').pack(side='left')
        height_controls = ttk.Frame(self.page, padding=(8, 4))
        height_controls.pack(fill='x')
        self.plot_height = tk.StringVar(self, 'auto')
        ttk.Label(height_controls, text='Plot area height (px):').pack(side='left')
        self.plot_height_entry = ttk.Entry(height_controls, textvariable=self.plot_height, width=8)
        self.plot_height_entry.pack(side='left', padx=6)
        self.plot_height_entry.bind('<Return>', lambda event: self.apply_plot_height())
        ttk.Button(height_controls, text='Apply height', command=self.apply_plot_height).pack(side='left')
        ttk.Button(height_controls, text='Show plots', command=self.show_plots).pack(side='left', padx=6)
        ttk.Label(height_controls, text='All sweep views. Enter auto for 700 px; scroll the page to see the full plot.').pack(side='left')
        ttk.Label(self.page, textvariable=self.summary, wraplength=1200).pack(fill='x', padx=8)
        self.build_summary = tk.StringVar(self)
        ttk.Label(self.page, textvariable=self.build_summary, wraplength=1200).pack(fill='x', padx=8)
        self.build_progress = ttk.Progressbar(self.page, mode='determinate', maximum=1)
        self.build_progress.pack(fill='x', padx=8, pady=3)
        ttk.Label(self.page, textvariable=self.status, wraplength=1200, padding=8, relief='sunken').pack(fill='x')
        histogram_controls = ttk.Frame(self.page, padding=(8, 4))
        histogram_controls.pack(fill='x')
        ttk.Label(histogram_controls, text='Design counts:').pack(side='left', padx=(0, 6))
        ttk.Checkbutton(histogram_controls, text='All types on one page', variable=self.all_designs,
                        command=self.refresh).pack(side='left', padx=(0, 8))
        self.previous_page = ttk.Button(histogram_controls, text='◀ Previous', command=lambda: self.change_histogram_page(-1))
        self.previous_page.pack(side='left')
        ttk.Label(histogram_controls, text='Page').pack(side='left', padx=4)
        self.page_box = ttk.Spinbox(histogram_controls, from_=1, to=1, textvariable=self.page_number, width=5, command=self.refresh)
        self.page_box.pack(side='left')
        self.page_box.bind('<Return>', lambda event: self.refresh())
        self.page_box.bind('<FocusOut>', lambda event: self.refresh())
        self.next_page = ttk.Button(histogram_controls, text='Next ▶', command=lambda: self.change_histogram_page(1))
        self.next_page.pack(side='left', padx=4)
        ttk.Label(histogram_controls, textvariable=self.histogram_page_label).pack(side='left', padx=4)
        sort_controls = ttk.Frame(self.page, padding=(8, 0))
        sort_controls.pack(fill='x')
        ttk.Label(sort_controls, text='Sort designs by:').pack(side='left', padx=(0, 6))
        sort_box = ttk.Combobox(sort_controls, textvariable=self.histogram_sort,
                               values=('Original order', *TEMPLATE_SORT_FIELDS), state='readonly', width=18)
        sort_box.pack(side='left')
        sort_box.bind('<<ComboboxSelected>>', self.change_histogram_sort)
        ttk.Checkbutton(sort_controls, text='Descending', variable=self.histogram_descending,
                        command=self.change_histogram_sort).pack(side='left', padx=8)
        ttk.Label(sort_controls, text='Accepted uses the selected ON threshold. Both count charts use this order.').pack(side='left')
        self.plot_area = ttk.Frame(self.page, height=700)
        self.plot_area.pack(fill='x', pady=6)
        self.plot_area.pack_propagate(False)
        notebook = ttk.Notebook(self.plot_area)
        self.views = notebook
        notebook.pack(fill='both', expand=True)
        compare = ttk.Frame(notebook)
        self.reconstruction_page = compare
        all_counts = ttk.Frame(notebook)
        trajectory = ttk.Frame(notebook)
        notebook.add(compare, text='Reconstruction and type counts')
        notebook.add(all_counts, text='Counts across thresholds')
        notebook.add(trajectory, text='Origami codes')
        self.rmse_page = ttk.Frame(notebook)
        notebook.add(self.rmse_page, text='Full-image RGB RMSE')
        self.rmse_status = tk.StringVar(self, 'Build images to compare with the simulated RGB image.')
        ttk.Label(self.rmse_page, textvariable=self.rmse_status, wraplength=1200, padding=6).pack(fill='x')
        self.rmse_figure = Figure(figsize=(12, 7), layout='constrained')
        self.rmse_canvas = FigureCanvasTkAgg(self.rmse_figure, master=self.rmse_page)
        self.rmse_toolbar = WorkspaceToolbar(self.rmse_canvas, self.rmse_page)
        self.rmse_toolbar.pack(side='bottom', fill='x')
        self.rmse_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.rmse_canvas.mpl_connect('button_press_event', self.pick_metric_threshold)
        self.gallery = ThresholdGallery(notebook, self)
        notebook.add(self.gallery, text='All threshold images')
        self.figure = Figure(figsize=(12, 5), layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=compare)
        WorkspaceToolbar(self.canvas, compare).pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.count_figure = Figure(figsize=(12, 5), layout='constrained')
        self.count_canvas = FigureCanvasTkAgg(self.count_figure, master=all_counts)
        WorkspaceToolbar(self.count_canvas, all_counts).pack(side='bottom', fill='x')
        self.count_canvas.get_tk_widget().pack(fill='both', expand=True)
        choice = ttk.Frame(trajectory, padding=8)
        choice.pack(fill='x')
        ttk.Label(choice, text='Candidate ID:').pack(side='left')
        entry = ttk.Entry(choice, textvariable=self.candidate, width=12)
        entry.pack(side='left', padx=6)
        entry.bind('<Return>', lambda event: self.show_candidate())
        ttk.Button(choice, text='Show codes at every threshold', command=self.show_candidate).pack(side='left')
        self.bit_order = tk.StringVar(self)
        ttk.Label(trajectory, textvariable=self.bit_order, wraplength=1200).pack(fill='x', padx=8)
        tree_frame = ttk.Frame(trajectory)
        tree_frame.pack(fill='both', expand=True)
        self.codes = ttk.Treeview(tree_frame, columns=('threshold', 'code', 'template', 'status'), show='headings')
        for key, label in zip(self.codes['columns'], ('ON threshold', 'Observed code', 'Assigned template', 'Outcome')):
            self.codes.heading(key, text=label)
        scrollbar = ttk.Scrollbar(tree_frame, orient='vertical', command=self.codes.yview)
        self.codes.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.codes.pack(fill='both', expand=True)
        try:
            self.load_normalization(parent.settings())
        except (ValueError, tk.TclError):
            self.status.set('Check the sweep normalization controls before building images; the reconstruction settings are incomplete.')
        for control in self.page.winfo_children():
            if control is not self.plot_area:
                self.page_scroll.bind_page_wheel(control)
        self.poll_id = self.after(100, self.poll)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<Destroy>', self.on_destroy, add='+')

    def apply_plot_height(self):
        try:
            height = parse_plot_height(self.plot_height.get())
        except ValueError as exc:
            messagebox.showerror('Invalid plot height', str(exc), parent=self)
            return
        self.plot_height.set('auto' if height is None else str(height))
        self.plot_area.configure(height=700 if height is None else height)
        self.after_idle(self.show_plots)

    def show_plots(self):
        self.update_idletasks()
        self.page_scroll._resize()
        self.page_scroll.viewport.yview_moveto(self.plot_area.winfo_y() / max(1, self.page.winfo_height()))

    def launch(self, operation):
        if self.busy:
            return False
        self.busy = True
        self.cancelled.clear()
        self.run_button.state(['disabled'])
        self.fwhm_entry.state(['disabled'])
        for widget in self.normalization_widgets:
            widget.state(['disabled'])
        def work():
            try:
                operation()
            except SweepCancelled:
                self.events.put(('status', 'Cancelled. Completed sweep results and images remain available.'))
            except Exception as exc:
                self.events.put(('error', str(exc)))
            finally:
                self.events.put(('done', None))
                if self.closed and self.applying_owner is not None:
                    self.applying_owner.analysis_io_busy = False
                    self.applying_owner = None
                if self.closed and self.images is not None:
                    self.images.close()
        threading.Thread(target=work, daemon=True).start()
        return True

    def progress(self, text):
        # Rendering reports every origami; keep the UI queue responsive.
        with self.progress_lock:
            now = time.monotonic()
            if now - self.last_progress_time >= .1:
                self.last_progress_time = now
                self.events.put(('status', text))

    def open_analysis(self, path=None):
        if self.busy or self.reconstruction.busy:
            return
        if path is None:
            path = filedialog.askopenfilename(parent=self, title='Open completed analysis for threshold sweep',
                filetypes=[('Completed PAINT analysis', '*.paintanalysis')])
        if not path:
            return
        self.loading_analysis = True
        self.reconstruction.busy = True
        self.status.set('Loading saved candidate measurements and reconstruction coordinates…')
        def work():
            owner = load_sweep_measurements(path, self.progress, self.cancelled.is_set,
                include_source=True, grid_builder=self.reconstruction.full_grid)
            check_cancel(self.cancelled.is_set)
            self.events.put(('analysis', owner))
        self.launch(work)

    def run(self):
        if self.busy:
            return
        parent = self.reconstruction
        if parent.busy or parent.data_owner.origami_identification_running:
            self.status.set('Wait for classification or reconstruction to finish first.')
            return
        try:
            start, stop, step = self.start_value.get(), self.stop_value.get(), self.step_value.get()
            threshold_range_spec(start, stop, step)
        except ValueError:
            messagebox.showerror('Invalid range', 'Enter finite positive values with start ≤ end and step > 0, such as 5–15 with step 0.5.', parent=self)
            return
        owner = parent.data_owner
        self.sweep_owner = owner
        results = dict(owner.origami_multi_template_results)
        self.original_threshold.set(original_threshold_label(results))
        path = getattr(owner, 'reconstruction_path', '')
        source = owner.origami_source_points_nm
        self.status.set('Reading saved digital-group measurements…')
        def work():
            if (results and not next(iter(results.values()))['params'].get('digital_pixel_ids')
                    and path and Path(path).suffix == '.paintanalysis'):
                inputs = load_sweep_measurements(path, self.progress, self.cancelled.is_set, grid_builder=parent.full_grid)
            else:
                inputs = results
            sweep = sweep_thresholds(inputs, start, stop, self.progress, self.cancelled.is_set, step=step)
            sweep.source_path = str(path or getattr(owner, 'origami_loaded_source_path', ''))
            self.events.put(('sweep', (sweep, source)))
        self.launch(work)

    def selected_row(self):
        return int(np.flatnonzero(self.sweep.thresholds == float(self.selected.get()))[0])

    def apply_display_white_point(self):
        if self.busy:
            self.status.set('Wait for the current operation before changing the display white point.')
            return
        from display_white_point import log_white_point_percentile, reference_peaks, white_point
        try:
            value = log_white_point_percentile(self.display_percentile.get()) if self.display_white_enabled.get() else None
        except ValueError as exc:
            messagebox.showerror('Invalid display white point', str(exc), parent=self)
            return
        self.active_display_percentile = value
        if self.images is not None:
            self.images.display_percentile = value
        self.refresh()
        self.status.set('Display white point updated. No rebuilding or NRMSE recalculation is needed.')

    def apply_classification(self):
        if self.busy:
            self.status.set('Wait for the current sweep operation to finish before applying a threshold.')
            return
        if self.sweep is None:
            self.status.set('Run a sweep and select the threshold to apply first.')
            return
        app = self.reconstruction.owner
        if (self.reconstruction.busy or app.origami_identification_running
                or getattr(app, 'analysis_io_busy', False) or getattr(app, 'active_worker_count', 0)
                or getattr(app, 'session_load_in_progress', False)):
            self.status.set('Wait for analysis or reconstruction to finish before applying a threshold.')
            return
        from threshold_application import prepare_classification
        try:
            row = self.selected_row()
            sweep = self.sweep
            full_results = app.origami_multi_template_results
            path = None
            if self.sweep_owner is not app:
                path = Path(sweep.source_path)
                if path.suffix != '.paintanalysis' or not path.is_file():
                    raise ValueError('Open the full completed .paintanalysis file for this sweep to enable all Classification views.')
            elif any(full_results.get(name) is not entry for name, entry in sweep.results.items()):
                # Applying again is safe only if the sweep still describes this source.
                if getattr(self, 'applied_results', None) is not full_results:
                    raise ValueError('The loaded classification has changed since this sweep. Run a new sweep first.')
            records = app._analysis_record_types() if path else None
        except Exception as exc:
            messagebox.showerror('Cannot apply threshold', str(exc), parent=self)
            return
        self.applying_owner = app
        app.analysis_io_busy = True
        self.status.set('Loading the full saved analysis for Classification…' if path else 'Updating all barcode assignments and diagnostics…')
        def work():
            analysis = None
            results = full_results
            if path:
                analysis = app._read_origami_analysis_file(path, records,
                    status_callback=lambda update: self.progress(str(update.get('stage', 'Loading analysis'))))
                if 'checkpoint_version' in analysis:
                    raise ValueError('Apply the threshold to a completed analysis, not a tiled-run checkpoint.')
                results = analysis['state']['origami_multi_template_results']
            prepared = prepare_classification(sweep, row, results, self.progress, self.cancelled.is_set)
            self.events.put(('classification', (analysis, prepared)))
        self.launch(work)

    def change_histogram_page(self, delta):
        if self.sweep is None or self.all_designs.get():
            return
        try:
            page = self.page_number.get()
        except tk.TclError:
            page = 1
        self.page_number.set(max(1, min(page + delta, (len(self.sweep.names)+11)//12)))
        self.refresh()

    def change_histogram_sort(self, event=None):
        if event is not None:
            self.histogram_descending.set(self.histogram_sort.get() == 'Accepted')
        self.page_number.set(1)
        self.refresh()

    def refresh(self):
        if self.sweep is None:
            return
        try:
            row = self.selected_row()
        except (ValueError, tk.TclError, IndexError):
            return
        pages = (len(self.sweep.names)+11)//12
        try:
            page = min(max(1, int(self.page_number.get())), pages)
        except (ValueError, tk.TclError):
            page = 1
        self.page_number.set(page)
        show_all = self.all_designs.get()
        begin, end = (0, len(self.sweep.names)) if show_all else ((page-1)*12, min(page*12, len(self.sweep.names)))
        mappings = self.images.mappings if self.images is not None else self.reconstruction.mapping_values()
        order = histogram_order(self.sweep, row, mappings, self.histogram_sort.get(), self.histogram_descending.get())
        indices = order[begin:end]
        names = [self.sweep.names[index] for index in indices]
        page_label = f'All {len(self.sweep.names)} designs' if show_all else f'Page {page}/{pages} · designs {begin+1}–{end} of {len(self.sweep.names)}'
        self.histogram_page_label.set(page_label)
        self.page_box.configure(to=pages, state='disabled' if show_all else 'normal')
        self.previous_page.state(['disabled'] if show_all or page <= 1 else ['!disabled'])
        self.next_page.state(['disabled'] if show_all or page >= pages else ['!disabled'])
        threshold = float(self.sweep.thresholds[row])
        threshold_label = threshold_text(threshold)
        summary = np.bincount(self.sweep.statuses[row], minlength=len(STATUS))
        self.summary.set(f'Threshold {threshold_label}: ' + ' · '.join(f'{label}: {count:,}' for label, count in zip(STATUS, summary)) +
                         '\nDisplay: ' + ('per-image measured white point after total-RGB normalization.'
                             if self.active_display_percentile is not None else 'independent per-image maximum.'))
        self.figure.clear()
        image_axis, count_axis = self.figure.subplots(1, 2)
        if self.images is not None and row in self.images.images:
            array, capped = self.images.display_image(row)
            pixel = self.images.settings.pixel_nm
            image_axis.imshow(array, origin='upper', extent=(0, array.shape[1]*pixel, array.shape[0]*pixel, 0))
            image_axis.set(xlabel='Display X (nm)', ylabel='Display Y (nm)', title=f'Reconstruction · ON ≥ {threshold_label}')
            if capped is not None:
                image_axis.set_title(image_axis.get_title() + f'\n{capped:.2f}% of pixels capped at the display white point')
            elif self.active_display_percentile is not None:
                image_axis.set_title(image_axis.get_title() + '\nPer-image maximum: measured percentile unavailable')
        else:
            text = self.images.errors.get(row, '') if self.images is not None else ''
            waiting = ('Building image…\nPreparing source data, reconstructing, and scoring.\nProgress is shown above the plots.'
                       if self.busy and self.build_started is not None else 'Build selected image or Build all images')
            image_axis.text(.5, .5, text or waiting, ha='center', va='center', wrap=True, transform=image_axis.transAxes)
            image_axis.set_axis_off()
        values = self.sweep.counts[row, indices]
        count_axis.bar(np.arange(len(values)), values)
        label_indices = np.arange(0, len(values), max(1, (len(values)+23)//24))
        count_axis.set_xticks(label_indices, [names[i] for i in label_indices], rotation=60, ha='right', fontsize=8)
        def count_coordinates(x, y):
            index = int(np.floor(x + .5))
            return f'{names[index]}: {values[index]:,} assigned origami' if 0 <= index < len(values) else ''
        count_axis.format_coord = count_coordinates
        count_axis.set(ylim=(0, max(1, self.sweep.counts[:, indices].max())*1.15), ylabel='Assigned origami',
                       xlabel='Design (hover for name and count)', title=f'Type counts · threshold {threshold_label}\n{page_label}')
        self.canvas.draw_idle()
        self.count_figure.clear()
        heat, totals = self.count_figure.subplots(1, 2, gridspec_kw={'width_ratios': [2, 1]})
        matrix = self.sweep.counts[:, indices].T
        marks = heat.imshow(matrix, aspect='auto', origin='upper', vmin=0,
                            vmax=max(1, self.sweep.counts.max()), interpolation='nearest')
        step = max(1, len(self.sweep.thresholds)//15)
        ticks = np.arange(0, len(self.sweep.thresholds), step)
        heat.set_xticks(ticks, [threshold_text(value) for value in self.sweep.thresholds[ticks]])
        heat.set_yticks(label_indices, [names[i] for i in label_indices], fontsize=8)
        heat.set(xlabel='ON threshold', title=f'Type counts across thresholds\n{page_label}')
        self.count_figure.colorbar(marks, ax=heat, label='Assigned origami')
        for status in (0, 1, 2, 3):
            totals.plot(self.sweep.thresholds, np.sum(self.sweep.statuses == status, axis=1), label=STATUS[status])
        totals.axvline(threshold, color='gray', linestyle=':')
        totals.set(xlabel='ON threshold', ylabel='Origami', title='Assignment outcomes')
        totals.legend(fontsize=8)
        self.count_canvas.draw_idle()
        self.refresh_metrics(row)
        self.gallery.refresh()

    def refresh_metrics(self, row):
        self.rmse_figure.clear()
        grid = self.rmse_figure.add_gridspec(2, 3, height_ratios=(2, 1))
        panels = [self.rmse_figure.add_subplot(grid[0, i]) for i in range(3)]
        self.metric_curve = self.rmse_figure.add_subplot(grid[1, :])
        cache = self.images
        score = cache.metrics.get(row) if cache else None
        best = cache.best_row() if cache else None
        if score is not None:
            self.rmse_status.set(f"Threshold {threshold_text(self.sweep.thresholds[row])}: RGB NRMSE {score['nrmse_percent']:.2f}% · simulated FWHM {cache.reference.fwhm:g} nm. "
                f"Lowest among {len(cache.metrics)} scored thresholds: {threshold_text(self.sweep.thresholds[best])} "
                f"({cache.metrics[best]['nrmse_percent']:.2f}%). Missing designs remain in the reference.")
        else:
            error = (cache.score_errors.get(row) or cache.errors.get(row)) if cache else None
            self.rmse_status.set(error or 'Build images to compare full-image RGB error across thresholds.')
        for axis, label in zip(panels, ('Measured reconstruction', 'Simulated full image', 'RGB error magnitude')):
            axis.set_title(label)
            axis.set_axis_off()
        if cache and row in cache.comparisons:
            display, capped = cache.display_image(row, comparison=True)
            panels[0].imshow(display, origin='upper')
            if capped is not None:
                panels[0].set_title(f'Measured reconstruction\n{capped:.2f}% of pixels capped')
        elif cache and row in cache.images:
            # A missing simulation must not hide a successfully built image.
            panels[0].imshow(cache.display_image(row)[0], origin='upper')
        if cache and cache.reference_path is not None:
            display, capped = cache.display_image(reference_row=row)
            panels[1].imshow(display, origin='upper')
            if capped is not None:
                panels[1].set_title(f'Simulated full image\n{capped:.2f}% of pixels capped')
        if cache and row in cache.error_maps:
            marks = panels[2].imshow(np.load(cache.error_maps[row]), origin='upper', cmap='inferno',
                                    vmin=0, vmax=max(cache.error_max, 1))
            self.rmse_figure.colorbar(marks, ax=panels[2], label='Local normalized RGB error (%)')
        values = [cache.metrics[i]['nrmse_percent'] if cache and i in cache.metrics else np.nan
                  for i in range(len(self.sweep.thresholds))]
        self.metric_curve.plot(self.sweep.thresholds, values, 'o-')
        self.metric_curve.axvline(self.sweep.thresholds[row], color='gray', linestyle=':')
        if best is not None:
            self.metric_curve.plot(self.sweep.thresholds[best], values[best], 'o', color='green', markersize=9)
        self.metric_curve.set(xlabel='ON threshold (click a point to select)', ylabel='Full-image RGB NRMSE (%)')
        self.rmse_canvas.draw_idle()

    def select_best(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before selecting the lowest NRMSE.')
            return
        if self.images is not None:
            built_rows = sorted(self.images.images)
            try:
                changed = self.initialize_images()
            except Exception as exc:
                self.status.set('Cannot compare current reconstruction mappings: ' + str(exc))
                messagebox.showerror('Cannot compare current mappings', str(exc), parent=self)
                return
            if changed and built_rows:
                self.build_rows(built_rows, select_best_after=True)
                self.status.set('Reconstruction mappings/settings changed. Rebuilding previously built thresholds and the simulated reference before selecting lowest NRMSE.')
                self.views.select(self.rmse_page)
                return
        best = self.images.best_row() if self.images else None
        if best is None:
            self.status.set('Build images with a loaded manifest to rank thresholds by full-image RGB NRMSE.')
            return
        self.selected.set(threshold_text(self.sweep.thresholds[best]))
        self.refresh()
        self.views.select(self.rmse_page)

    def pick_metric_threshold(self, event):
        if (self.sweep is None or event.button != 1 or self.rmse_toolbar.mode
                or event.inaxes is not getattr(self, 'metric_curve', None) or event.xdata is None):
            return
        row = int(np.argmin(np.abs(self.sweep.thresholds-event.xdata)))
        self.selected.set(threshold_text(self.sweep.thresholds[row]))
        self.refresh()

    def show_candidate(self):
        if self.sweep is None:
            return
        try:
            matches = np.flatnonzero(self.sweep.candidate_ids == int(self.candidate.get()))
            if not len(matches):
                raise ValueError()
        except ValueError:
            self.status.set('Enter a candidate ID present in this sweep; IDs are listed in the CSV export.')
            return
        index = matches[0]
        self.codes.delete(*self.codes.get_children())
        self.bit_order.set('Bit order: ' + ', '.join(self.sweep.bit_ids))
        for row, threshold in enumerate(self.sweep.thresholds):
            assignment = self.sweep.assignments[row, index]
            self.codes.insert('', 'end', values=(threshold_text(threshold), self.sweep.code(row, index),
                self.sweep.names[assignment] if assignment >= 0 else '—', STATUS[self.sweep.statuses[row, index]]))

    def initialize_images(self):
        parent = self.reconstruction
        settings = self.image_settings()
        mappings = deepcopy(parent.mapping_values())
        manifest = deepcopy(parent.batch_manifest)
        from classification_design import design_fwhm_nm
        fwhm = design_fwhm_nm(manifest or {}, self.fwhm.get())
        if (self.images is not None and self.images.settings == settings
                and self.images.mappings == mappings and self.images.manifest == manifest):
            if self.images.fwhm == fwhm:
                return False
            self.images.reset_simulation(fwhm)
            return True
        from origami_composite import reconstruction_mapping_issues
        issues = reconstruction_mapping_issues(self.sweep.results, mappings)
        if issues:
            raise ValueError('Configure the reconstruction mappings first: ' +
                             '; '.join(f'{name}: {reason}' for name, reason in issues[:3]))
        grids = {name: parent.full_grid(entry['params']) for name, entry in self.sweep.results.items()}
        exclusions = parent.exclusions(self.sweep.results)
        changed = self.images is not None
        if changed:
            self.images.close()
        self.images = SweepReconstruction(self.sweep, self.source, settings, mappings, manifest, grids, exclusions, fwhm=fwhm)
        self.images.display_percentile = self.active_display_percentile
        return changed

    def load_normalization(self, settings):
        self.normalization.set('fiducial' if settings.fiducial_normalization else
                               'origami' if settings.average_species else 'sum')
        self.bootstrap_enabled.set(bool(settings.bootstrap_count))
        self.bootstrap_count.set(str(settings.bootstrap_count or 250))
        self.bootstrap_seed.set(str(settings.bootstrap_seed))
        self.fiducial_radius.set(f'{settings.fiducial_radius_nm:g}')
        self.normalize_overlap.set(settings.normalize_overlap)

    def image_settings(self):
        normalization = self.normalization.get()
        if normalization not in ('sum', 'origami', 'fiducial'):
            raise ValueError('Choose summed signal, average per origami, or fiducial brightness.')
        count, seed = 0, 0
        if self.bootstrap_enabled.get():
            try:
                count, seed = int(self.bootstrap_count.get()), int(self.bootstrap_seed.get())
            except ValueError:
                raise ValueError('Bootstrap draws and seed must be whole numbers.') from None
            if count <= 0:
                raise ValueError('Bootstrap draws per template must be at least 1.')
        settings = replace(self.reconstruction.settings(), average_species=normalization == 'origami',
            fiducial_normalization=normalization == 'fiducial', fiducial_radius_nm=float(self.fiducial_radius.get()),
            bootstrap_count=count, bootstrap_seed=seed, normalize_overlap=self.normalize_overlap.get())
        settings.validate()
        return settings

    def copy_normalization(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before changing normalization.')
            return
        try:
            self.load_normalization(self.reconstruction.settings())
        except Exception as exc:
            messagebox.showerror('Cannot copy normalization', str(exc), parent=self)
            return
        self.status.set('Copied normalization and bootstrap settings from reconstruction. Click Apply normalization or build images to use them.')

    def apply_normalization(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before changing normalization.')
            return
        try:
            self.image_settings()
            rows = sorted(self.images.images) if self.images is not None else []
            changed = self.initialize_images() if self.images is not None else False
        except Exception as exc:
            self.status.set('Cannot apply normalization: ' + str(exc))
            messagebox.showerror('Cannot apply normalization', str(exc), parent=self)
            return
        if changed and rows:
            self.build_rows(rows)
            self.status.set(f'Rebuilding {len(rows)} threshold images and RGB RMSE scores with the sweep normalization settings.')
        else:
            self.status.set('Normalization is set for this sweep. ' + ('Built images already use these settings.' if rows else 'Build images to apply it.'))

    def apply_fwhm(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before changing simulated FWHM.')
            return
        from classification_design import design_fwhm_nm
        try:
            width = design_fwhm_nm(self.reconstruction.batch_manifest or {}, self.fwhm.get())
            rows = sorted(self.images.images) if self.images is not None else []
            changed = self.initialize_images() if self.images is not None else False
        except Exception as exc:
            self.status.set('Cannot apply simulated FWHM: ' + str(exc))
            messagebox.showerror('Cannot apply simulated FWHM', str(exc), parent=self)
            return
        if changed and rows:
            self.build_rows(rows)
            self.status.set(f'Updating simulation and RGB RMSE for {len(rows)} built thresholds at FWHM {width:g} nm.')
            self.views.select(self.rmse_page)
        else:
            self.status.set(f'Simulated FWHM: {width:g} nm. ' + ('Built images already use this width.' if rows else 'This width will be used when you build images.'))

    def use_manifest_fwhm(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before changing simulated FWHM.')
            return
        self.fwhm.set('manifest')
        self.apply_fwhm()

    def build_rows(self, rows, *, select_best_after=False):
        if self.busy:
            self.status.set('An operation is already running. Follow its progress above, or Cancel and wait before starting another build.')
            return
        if self.sweep is None:
            self.status.set('Run sweep first, then choose a threshold and build its image.')
            return
        rows = list(rows)
        if not rows:
            return
        self.status.set('Preparing threshold image builds…')
        self.update_idletasks()
        try:
            self.initialize_images()
        except Exception as exc:
            messagebox.showerror('Cannot reconstruct sweep', str(exc), parent=self)
            self.status.set('Cannot reconstruct sweep: ' + str(exc))
            return
        self.build_started = time.monotonic()
        self.select_best_after_build = select_best_after
        self.build_state = (0, len(rows), threshold_text(self.sweep.thresholds[rows[0]]))
        self.build_progress.configure(maximum=len(rows), value=0)
        self.build_summary.set(f'0/{len(rows)} thresholds processed · Starting ON threshold {threshold_text(self.sweep.thresholds[rows[0]])}')
        def work():
            for completed, row in enumerate(rows):
                check_cancel(self.cancelled.is_set)
                threshold = threshold_text(self.sweep.thresholds[row])
                self.events.put(('build_progress', (completed, len(rows), threshold)))
                self.events.put(('status', f'Image {completed+1}/{len(rows)} · ON threshold {threshold}: '
                                 + ('Using cached image…' if row in self.images.images else 'Starting reconstruction…')))
                try:
                    self.images.build(row, lambda text: self.progress(f'Image {completed+1}/{len(rows)} · ON threshold {threshold}: {text}'), self.cancelled.is_set)
                    self.images.errors.pop(row, None)
                except ValueError as exc:
                    self.images.errors[row] = str(exc)
                self.events.put(('image', row))
                self.events.put(('build_progress', (completed+1, len(rows), None)))
            self.events.put(('status', f'Images ready: {len(self.images.images)}; unavailable: {len(self.images.errors)}. '
                          'Select a threshold to compare. Mapping/settings changes invalidate cached images on the next build or lowest-NRMSE selection.'))
        self.launch(work)
        self.refresh()

    def build_selected(self):
        self.views.select(self.reconstruction_page)
        if self.sweep is None or self.busy:
            self.build_rows([])
            return
        try:
            row = self.selected_row()
        except (ValueError, IndexError):
            self.status.set('Choose a threshold from View threshold before building an image.')
            return
        self.build_rows([row])

    def build_all(self):
        if self.sweep is not None:
            self.build_rows(range(len(self.sweep.thresholds)))

    def export(self):
        if self.sweep is None or self.busy:
            return
        directory = filedialog.askdirectory(parent=self, title='Choose folder for threshold sweep export')
        if not directory:
            return
        def work():
            target = Path(tempfile.mkdtemp(prefix='threshold-sweep-', dir=directory))
            incomplete = target / 'EXPORT_INCOMPLETE.txt'
            incomplete.write_text('This export has not finished. It may contain partial results.\n')
            self.sweep.export(target, self.cancelled.is_set)
            if self.images is not None:
                self.images.export(target, self.cancelled.is_set)
            incomplete.unlink()
            self.progress(f'Exported per-origami codes, type counts, sweep settings, and built images to {target}')
        self.launch(work)

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'status': self.status.set(value)
                elif kind == 'build_progress':
                    self.build_state = value
                    self.build_progress.configure(value=value[0])
                elif kind == 'error':
                    self.select_best_after_build = False
                    self.status.set(value)
                    messagebox.showerror('Threshold sweep', value, parent=self)
                elif kind == 'done':
                    if self.applying_owner is not None:
                        self.applying_owner.analysis_io_busy = False
                        self.applying_owner = None
                    if self.loading_analysis:
                        self.reconstruction.busy = False
                        self.loading_analysis = False
                    self.busy = False
                    self.run_button.state(['!disabled'])
                    self.fwhm_entry.state(['!disabled'])
                    for widget in self.normalization_widgets:
                        widget.state(['!disabled'])
                    choose_best = self.select_best_after_build
                    self.select_best_after_build = False
                    if choose_best and not self.cancelled.is_set():
                        self.select_best()
                elif kind == 'classification':
                    from threshold_application import install_classification
                    analysis, prepared = value
                    app = self.applying_owner
                    try:
                        if analysis is not None:
                            app._install_origami_analysis(analysis, render=False)
                        app.analysis_io_busy = False
                        install_classification(app, prepared)
                        self.applied_results = app.origami_multi_template_results
                        self.sweep_owner = app
                        self.reconstruction.reconstruction_owner = None
                        self.reconstruction.refresh_templates()
                        self.reconstruction.invalidate()
                        self.status.set(app.status.get())
                    except Exception as exc:
                        self.status.set('Could not apply threshold: ' + str(exc))
                        messagebox.showerror('Cannot apply threshold', str(exc), parent=self)
                elif kind == 'analysis':
                    try:
                        self.reconstruction.install_analysis_reconstruction(value)
                        self.load_normalization(self.reconstruction.settings())
                        if self.images is not None: self.images.close()
                        self.sweep, self.images = None, None
                        self.build_state = self.build_started = None
                        self.build_summary.set('')
                        self.build_progress.configure(value=0)
                        self.fwhm_entry.state(['!disabled'])
                        self.source_label.set(value.reconstruction_path)
                        self.original_threshold.set(original_threshold_label(value.origami_multi_template_results))
                        for figure, canvas in ((self.figure, self.canvas), (self.count_figure, self.count_canvas),
                                               (self.rmse_figure, self.rmse_canvas)):
                            figure.clear()
                            canvas.draw_idle()
                        self.codes.delete(*self.codes.get_children())
                        self.summary.set('')
                        self.histogram_page_label.set('Run sweep to display design counts.')
                        self.gallery.refresh()
                        self.threshold_box.configure(values=())
                        self.status.set('Completed analysis loaded. Check Reconstruction settings / manifest, then Run sweep and Build all images.')
                    except Exception as exc:
                        self.status.set(str(exc))
                        messagebox.showerror('Cannot open completed analysis', str(exc), parent=self)
                elif kind == 'sweep':
                    if self.images is not None: self.images.close()
                    self.images = None
                    self.build_state = self.build_started = None
                    self.build_summary.set('')
                    self.build_progress.configure(value=0)
                    self.fwhm_entry.state(['!disabled'])
                    self.sweep, self.source = value
                    self.original_threshold.set(original_threshold_label(self.sweep.results))
                    self.source_label.set(self.sweep.source_path or 'Current analysis')
                    self.threshold_box.configure(values=[threshold_text(v) for v in self.sweep.thresholds])
                    self.selected.set(threshold_text(self.sweep.thresholds[0]))
                    self.page_number.set(1)
                    self.page_box.configure(to=max(1, (len(self.sweep.names)+11)//12))
                    self.candidate.set(str(self.sweep.candidate_ids[0]))
                    self.refresh()
                    self.show_candidate()
                    self.status.set(f'Sweep complete: {len(self.sweep.candidate_ids):,} origami × '
                                    f'{len(self.sweep.thresholds)} thresholds. Build images when ready.')
                elif kind == 'image': self.refresh()
        except queue.Empty:
            pass
        if self.build_state is not None and self.build_started is not None:
            completed, total, threshold = self.build_state
            elapsed = int(time.monotonic() - self.build_started)
            current = f' · Building ON threshold {threshold}' if threshold is not None and self.busy else ''
            ready = len(self.images.images) if self.images is not None else 0
            failed = len(self.images.errors) if self.images is not None else 0
            self.build_summary.set(f'{completed}/{total} thresholds processed · {ready} images ready · {failed} unavailable'
                                   f'{current} · Elapsed {elapsed//60}:{elapsed%60:02d}')
            if not self.busy:
                self.build_started = None
        if not self.closed:
            self.poll_id = self.after(100, self.poll)

    def stop(self):
        if self.closed:
            return
        self.closed = True
        if self.loading_analysis:
            self.reconstruction.busy = False
        self.cancelled.set()
        self.after_cancel(self.poll_id)
        if not self.busy and self.images is not None:
            self.images.close()

    def close(self):
        if self.applying_owner is not None:
            self.cancelled.set()
            self.status.set('Cancelling classification update; wait for the current read to finish before closing.')
            return
        self.stop()
        self.destroy()

    def on_destroy(self, event):
        if event.widget is self:
            self.stop()
