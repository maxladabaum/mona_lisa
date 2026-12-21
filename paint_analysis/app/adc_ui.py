"""ADC characterization workspace with cancellable numerical workers."""
from copy import copy, deepcopy
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from adc_analysis import (SITE_IDS, FAMILIES, INTERPRETATION, parse_manifest, site_rows,
    fit_calibration, sampling_analysis, export_study)
from adc_measurement import measure_study, threshold_sensitivity
from adc_plots import PLOTS, draw_plot
from binary_occupancy import OccupancySettings
from threshold_sweep import load_sweep_measurements, SweepCancelled, threshold_range_spec
from workspace_tab import WorkspaceTab
from workspace_toolbar import WorkspaceToolbar
import tab_dialogs as messagebox


def positive_integers(text):
    try:
        values = [int(x.strip()) for x in text.split(',')]
    except ValueError:
        raise ValueError('Enter comma-separated positive integers.') from None
    if not values or min(values) < 1:
        raise ValueError('Enter comma-separated positive integers.')
    return sorted(set(values))


class ADCCharacterizationTab(WorkspaceTab):
    def __init__(self, parent):
        super().__init__(parent)
        self.title('ADC Characterization')
        self.reconstruction = parent
        self.owner = None
        self.study = None
        self.inputs = None
        self.manifest = None
        self.manifest_path = ''
        self.busy = False
        self.closed = False
        self.cancelled = threading.Event()
        self.events = queue.Queue()
        self.last_progress = 0.
        self.status = tk.StringVar(self, 'Load the ADC storage manifest and a completed pooled analysis, then Measure sites.')
        self.source_label = tk.StringVar(self, 'Source: current reconstruction analysis')
        self.manifest_label = tk.StringVar(self, 'No ADC storage manifest loaded')
        self.radius = tk.StringVar(self, '2')
        self.analog = tk.StringVar(self, '3')
        self.margin = tk.StringVar(self, '0')
        self.sizes = tk.StringVar(self, '10,20,50,100,200,500')
        self.repeats = tk.StringVar(self, '100')
        self.seed = tk.StringVar(self, '0')
        self.held_out = tk.StringVar(self, '2')
        self.training_family = tk.StringVar(self, 'full')
        self.barcode_start = tk.StringVar(self, '5')
        self.barcode_stop = tk.StringVar(self, '15')
        self.barcode_step = tk.StringVar(self, '1')
        self.analog_grid = tk.StringVar(self, '1,2,3,5,8')
        self.family = tk.StringVar(self, 'All')
        self.preparation = tk.StringVar(self, 'All')
        self.fraction = tk.StringVar(self, 'All')
        self.site = tk.StringVar(self, 'All')
        self.mode = tk.StringVar(self, 'raw')
        self.isolated_index = 0
        self.actions = []

        source = ttk.Frame(self, padding=5)
        source.pack(fill='x')
        self.button(source, 'Load ADC manifest…', self.load_manifest)
        self.button(source, 'Open completed analysis…', self.open_analysis)
        self.button(source, 'Use reconstruction analysis', self.use_current)
        self.button(source, 'Export all plots/data…', self.export)
        ttk.Button(source, text='Cancel', command=self.cancelled.set).pack(side='right', padx=4)
        ttk.Label(self, textvariable=self.manifest_label, wraplength=1150).pack(fill='x', padx=8)
        ttk.Label(self, textvariable=self.source_label, wraplength=1150).pack(fill='x', padx=8)

        options = ttk.Notebook(self)
        options.pack(fill='x', padx=5, pady=4)
        measurement = ttk.Frame(options, padding=6)
        sampling = ttk.Frame(options, padding=6)
        thresholds = ttk.Frame(options, padding=6)
        options.add(measurement, text='Measurement')
        options.add(sampling, text='Sampling and calibration')
        options.add(thresholds, text='Threshold sensitivity')
        bar = ttk.Frame(measurement); bar.pack(fill='x')
        self.entry(bar, 'Site radius (nm)', self.radius)
        self.entry(bar, 'Analog ON count', self.analog)
        self.entry(bar, 'Uncertain margin', self.margin)
        self.button(bar, 'Measure sites', self.measure)
        ttk.Label(measurement, text='Uses saved barcode assignments and poses. Extraction covers the 40 analog sites. '
            'Shared signal and ambiguous orientations remain uncertain; unknown observations are never OFF.', wraplength=1100).pack(fill='x', pady=4)
        bar = ttk.Frame(sampling); bar.pack(fill='x')
        self.entry(bar, 'Sample counts', self.sizes, 24)
        self.entry(bar, 'Repeats', self.repeats)
        self.entry(bar, 'Seed', self.seed)
        self.button(bar, 'Run sampling', self.sample)
        bar = ttk.Frame(sampling); bar.pack(fill='x', pady=4)
        self.combo(bar, 'Held-out prep', self.held_out, ('0','1','2'), 4)
        self.combo(bar, 'Training patterns', self.training_family, ('full','checkerboard','sparse','All'), 14)
        self.button(bar, 'Fit held-out calibration', self.calibrate)
        ttk.Label(sampling, text='Linear inverse per position; no clipping. Other preparations train the model. '
            'Sampling uses all positions and a fixed nonempty class cohort per family; saved assignments remain fixed.', wraplength=1100).pack(fill='x')
        bar = ttk.Frame(thresholds); bar.pack(fill='x')
        for label, var in [('Barcode start', self.barcode_start), ('Stop', self.barcode_stop), ('Step', self.barcode_step)]:
            self.entry(bar, label, var)
        self.entry(bar, 'Analog counts', self.analog_grid, 18)
        self.button(bar, 'Run threshold grid', self.thresholds)
        ttk.Label(thresholds, text='Uses the measured study’s source, site radius and uncertainty margin. '
            'Rereads assignments from saved digital evidence; alignment/QC stay fixed. '
            'Threshold selection is exploratory and should be frozen before validation.', wraplength=1100).pack(fill='x', pady=4)

        filters = ttk.Frame(self, padding=4); filters.pack(fill='x')
        for label, var, choices, width in [('Pattern', self.family, ('All',)+FAMILIES, 13),
                ('Prep', self.preparation, ('All','0','1','2'), 5),
                ('Fraction', self.fraction, ('All','0','0.2','0.4','0.6','0.8','1'), 6),
                ('Position', self.site, ('All',)+SITE_IDS, 10),
                ('View', self.mode, ('raw','held-out calibrated'), 20)]:
            box = self.combo(filters, label, var, choices, width)
            box.bind('<<ComboboxSelected>>', lambda event: self.refresh())
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True, padx=5)
        self.figures, self.canvases = {}, {}
        for title in PLOTS:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=title)
            figure = Figure(figsize=(11, 5.5), layout='constrained')
            canvas = FigureCanvasTkAgg(figure, master=frame)
            canvas.get_tk_widget().pack(fill='both', expand=True)
            WorkspaceToolbar(canvas, frame).pack(fill='x')
            self.figures[title], self.canvases[title] = figure, canvas
        self.canvases['Isolated response'].mpl_connect('button_press_event', self.pick_isolated)
        self.notebook.bind('<<NotebookTabChanged>>', lambda event: self.refresh())
        ttk.Label(self, textvariable=self.status, wraplength=1150, padding=6).pack(fill='x')
        ttk.Label(self, text='Apparent crosstalk includes assembly, spatial readout and barcode assignment effects. '
            'Prep 0/1/2 are independently folded and differently barcoded; barcode identity is inferred.', wraplength=1150).pack(fill='x', padx=8)
        self.poll_id = self.after(100, self.poll)

    def button(self, parent, label, command):
        widget = ttk.Button(parent, text=label, command=command)
        widget.pack(side='left', padx=3)
        self.actions.append(widget)
        return widget

    def entry(self, parent, label, var, width=6):
        ttk.Label(parent, text=label).pack(side='left', padx=(6,2))
        ttk.Entry(parent, textvariable=var, width=width).pack(side='left')

    def combo(self, parent, label, var, values, width):
        ttk.Label(parent, text=label).pack(side='left', padx=(6,2))
        box = ttk.Combobox(parent, textvariable=var, values=values, state='readonly', width=width)
        box.pack(side='left')
        return box

    def progress(self, text):
        if self.cancelled.is_set(): raise InterruptedError('Cancelled.')
        now = time.monotonic()
        if now-self.last_progress > .15:
            self.last_progress = now
            self.events.put(('status', text))

    def launch(self, label, operation, kind):
        if self.busy: return
        self.busy = True
        self.cancelled.clear()
        self.status.set(label)
        for button in self.actions: button.state(['disabled'])
        def work():
            try:
                value = operation()
                if self.cancelled.is_set(): raise InterruptedError('Cancelled; previous results retained.')
                self.events.put((kind, value))
            except (InterruptedError, SweepCancelled):
                self.events.put(('status', 'Cancelled; previous completed results retained. An interrupted export may contain partial files.'))
            except Exception as exc:
                self.events.put(('error', f'{type(exc).__name__}: {exc}'))
            finally:
                self.events.put(('done', None))
        threading.Thread(target=work, daemon=True).start()

    def load_manifest(self, path=None):
        if self.busy: return
        path = path or filedialog.askopenfilename(parent=self, title='Load ADC storage_manifest.json', filetypes=[('JSON','*.json')])
        if not path: return
        try:
            document = json.loads(Path(path).read_text())
            designs = parse_manifest(document)
        except Exception as exc:
            messagebox.showerror('Cannot load ADC manifest', str(exc), parent=self); return
        self.manifest, self.manifest_path = document, str(path)
        self.manifest_label.set(f'{len(designs)} programmed populations · {path}')
        self.study = self.inputs = None
        self.refresh()

    def open_analysis(self, path=None):
        if self.busy: return
        path = path or filedialog.askopenfilename(parent=self, title='Open completed pooled analysis', filetypes=[('Completed PAINT analysis','*.paintanalysis')])
        if path:
            self.launch('Loading complete barcode evidence and source coordinates…',
                lambda: load_sweep_measurements(path, self.progress, self.cancelled.is_set,
                    include_source=True, grid_builder=self.reconstruction.full_grid), 'owner')

    def use_current(self):
        if self.busy: return
        self.owner = None
        self.study = self.inputs = None
        self.source_label.set('Source: current reconstruction analysis')
        self.refresh()

    def snapshot(self):
        if self.manifest is None: raise ValueError('Load the ADC storage_manifest.json first.')
        owner = self.owner or self.reconstruction.data_owner
        if self.reconstruction.busy or getattr(owner, 'origami_identification_running', False) or getattr(owner, 'analysis_io_busy', False):
            raise ValueError('Wait for classification or analysis loading to finish.')
        if getattr(owner, 'reconstruction_region', None) is not None:
            raise ValueError('This compact reconstruction contains only a saved extraction region. '
                             'Open the completed .paintanalysis here to measure the full analog canvas.')
        results = {}
        for name, entry in owner.origami_multi_template_results.items():
            picks = copy(entry['picks'])
            picks.accepted_mask = np.array(picks.accepted_mask, copy=True)
            results[name] = dict(entry, picks=picks, params=dict(entry.get('params', {})))
        grids = {name: self.reconstruction.full_grid(entry['params']) for name, entry in results.items()}
        return dict(manifest=deepcopy(self.manifest), results=results,
            source=owner.origami_source_points_nm, grids=grids,
            mappings={} if self.owner else self.reconstruction.mapping_values(),
            source_path=str(getattr(owner, 'reconstruction_path', '') or getattr(owner, 'origami_loaded_source_path', '')))

    def measure(self):
        if self.busy: return
        try:
            inputs = self.snapshot()
            classifier = OccupancySettings(radius_nm=float(self.radius.get()), min_localizations=int(self.analog.get()),
                uncertainty_margin=int(self.margin.get()), diagnostic_origami=0)
            classifier.validate()
        except Exception as exc:
            self.status.set(str(exc)); return
        manifest_path = self.manifest_path
        def work():
            study = measure_study(**inputs, classifier=classifier, progress=self.progress, cancelled=self.cancelled.is_set)
            study.metadata['manifest_path'] = manifest_path
            return study, inputs
        self.launch('Measuring analog sites…', work, 'study')

    def sample(self):
        if self.busy: return
        if self.study is None: self.status.set('Measure sites first.'); return
        try:
            sizes, repeats, seed = positive_integers(self.sizes.get()), int(self.repeats.get()), int(self.seed.get())
            calibrated = self.mode.get() != 'raw'
            if repeats < 2 or seed < 0: raise ValueError('Use at least two repeats and a nonnegative seed.')
        except ValueError as exc: self.status.set(str(exc)); return
        study = self.study
        self.launch('Sampling whole origami…', lambda: sampling_analysis(study, sizes, repeats, seed,
            calibrated, self.progress, self.cancelled.is_set), 'sampling')

    def calibrate(self):
        if self.busy: return
        if self.study is None: self.status.set('Measure sites first.'); return
        held_out, family, study = int(self.held_out.get()), self.training_family.get(), self.study
        self.launch('Fitting on training preparations only…', lambda: fit_calibration(study, held_out, family), 'calibration')

    def thresholds(self):
        if self.busy: return
        if self.study is None: self.status.set('Measure sites first.'); return
        try:
            start, stop, step = self.barcode_start.get(), self.barcode_stop.get(), self.barcode_step.get()
            _, _, count = threshold_range_spec(start, stop, step)
            analog = positive_integers(self.analog_grid.get())
            if count*len(analog) > 400: raise ValueError('Use at most 400 threshold combinations per run.')
        except ValueError as exc: self.status.set(str(exc)); return
        inputs = {k:v for k,v in self.inputs.items() if k != 'source_path'}
        classifier = self.study.metadata['classifier']
        self.launch('Testing barcode and analog thresholds…', lambda: threshold_sensitivity(**inputs,
            barcode_start=start, barcode_stop=stop, barcode_step=step, analog_thresholds=analog,
            radius_nm=classifier['radius_nm'], margin=classifier['uncertainty_margin'],
            progress=self.progress, cancelled=self.cancelled.is_set), 'sensitivity')

    def view(self):
        return dict(family=self.family.get(), preparation=self.preparation.get(), fraction=self.fraction.get(),
                    site=self.site.get(), mode=self.mode.get(), isolated_index=self.isolated_index)

    def refresh(self):
        if self.closed or not hasattr(self, 'notebook'): return
        title = PLOTS[self.notebook.index(self.notebook.select())]
        figure = self.figures[title]
        if self.study is None or (self.mode.get() != 'raw' and not self.study.calibration):
            figure.clear()
            axis = figure.subplots()
            axis.text(.5,.5, 'Load the ADC manifest and measure sites to begin.' if self.study is None
                else 'Fit a held-out calibration or switch to the raw view.', ha='center', va='center')
            axis.set_axis_off()
        else:
            draw_plot(self.study, title, self.view(), figure)
        self.canvases[title].draw_idle()

    def pick_isolated(self, event):
        axes = self.figures['Isolated response'].axes
        if axes and event.inaxes is axes[0] and event.ydata is not None:
            self.isolated_index = max(0, min(39, int(round(event.ydata))))
            self.refresh()

    def export(self, directory=None):
        if self.busy: return
        if self.study is None: self.status.set('Measure sites first.'); return
        directory = directory or filedialog.askdirectory(parent=self, title='Choose ADC export parent folder')
        if not directory: return
        destination = Path(tempfile.mkdtemp(prefix='adc-characterization-', dir=directory))
        study, view = self.study, self.view()
        def work():
            figures = {}
            for i, plot in enumerate(PLOTS, 1):
                self.progress(f'Preparing figure {i}/6')
                figures[f'{i:02d}_'+plot.lower().replace(' ', '_').replace('–','_')] = draw_plot(study, plot, view)
            return export_study(study, destination, figures, view, self.progress)
        self.launch('Exporting numerical data and figures…', work, 'export')

    def poll(self):
        if self.closed: return
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind in ('status','error'): self.status.set(value)
                elif kind == 'owner':
                    self.owner = value
                    self.study = self.inputs = None
                    self.source_label.set('Source: '+str(value.reconstruction_path))
                    self.status.set('Analysis loaded; measure sites to start.')
                elif kind == 'study':
                    self.study, self.inputs = value
                    self.mode.set('raw')
                    count = sum(len(p['states']) for p in self.study.populations.values())
                    observed = sum(bool(len(p['states'])) for p in self.study.populations.values())
                    self.status.set(f'{count:,} assigned origami · {observed}/{len(self.study.designs)} observed classes. '+INTERPRETATION)
                elif kind == 'sampling':
                    modes = {r['mode'] for r in value}
                    self.study.sampling = [r for r in self.study.sampling if r['mode'] not in modes]+value
                    self.status.set(f'Sampling complete: {len(value)} family/count combinations. Bands condition on the saved finite dataset.')
                elif kind == 'calibration':
                    self.study.calibration = value
                    self.study.sampling = [r for r in self.study.sampling if r['mode'] == 'raw']
                    self.mode.set('held-out calibrated')
                    self.status.set(f"Calibration fitted without preparation {value['held_out']}; displaying held-out predictions. Raw occupancy remains available.")
                elif kind == 'sensitivity':
                    self.study.sensitivity, self.study.sensitivity_sites = value
                    self.status.set(f'Threshold analysis complete: {len(value[0])} combinations. No classification settings were applied.')
                elif kind == 'export': self.status.set(f'Exported data, settings, PDF, SVG and PNG figures to {value}')
                elif kind == 'done':
                    self.busy = False
                    for button in self.actions: button.state(['!disabled'])
                    self.refresh()
        except queue.Empty: pass
        self.poll_id = self.after(100, self.poll)

    def destroy(self):
        self.closed = True
        self.cancelled.set()
        if getattr(self, 'poll_id', None):
            self.after_cancel(self.poll_id)
        super().destroy()
