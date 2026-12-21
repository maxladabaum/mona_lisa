"""Tk queue editor; scientific work and archive I/O stay on one worker thread."""
from pathlib import Path
import queue
import threading
import traceback
import tkinter as tk
from workspace_tab import WorkspaceTab
from tkinter import filedialog, ttk
import tab_dialogs as messagebox

from image_analysis_queue import ImageAnalysisQueue, read_queue_pairs, validate_pairs
from error_dialog import show_analysis_error


class ImageQueueWindow(WorkspaceTab):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Multi-image tiled analysis queue")
        self.geometry("1100x600")
        self.minsize(700, 420)
        self.transient(app)
        self.grab_set()
        self.running = False
        self.batch = None
        self.pairs = []
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.status = tk.StringVar(self, "Add each localization file with its own drift CSV, or import an image,drift CSV list.")
        self.location = tk.StringVar(self, "A new output folder is created when you start the queue.")
        self.width_um = tk.DoubleVar(self, 110.)
        self.height_um = tk.DoubleVar(self, 110.)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        ttk.Label(self, text="One shared set of validated classification settings · one checkpoint folder per image",
                  padding=10).grid(row=0, column=0, sticky="w")
        toolbar = ttk.Frame(self, padding=(10, 0))
        toolbar.grid(row=1, column=0, sticky="ew")
        self.edit_buttons = []
        for text, command in (("Add image + drift…", self.add_pair), ("Import pairs CSV…", self.import_pairs),
                              ("Remove", self.remove), ("Move up", lambda: self.move(-1)),
                              ("Move down", lambda: self.move(1))):
            button = ttk.Button(toolbar, text=text, command=command)
            button.pack(side="left", padx=(0, 5))
            self.edit_buttons.append(button)
        self.open_button = ttk.Button(toolbar, text="Open saved queue…", command=self.open_queue)
        self.open_button.pack(side="right")
        table_frame = ttk.Frame(self, padding=10)
        table_frame.grid(row=2, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(table_frame, columns=("image", "drift", "status", "message"), show="headings", selectmode="browse")
        for name, width in (("image", 240), ("drift", 220), ("status", 85), ("message", 350)):
            self.table.heading(name, text=name.capitalize())
            self.table.column(name, width=width, minwidth=60)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.table.configure(xscrollcommand=horizontal.set)
        geometry = ttk.Frame(self, padding=(10, 0))
        geometry.grid(row=3, column=0, sticky="w")
        ttk.Label(geometry, text="Field size for each image (µm):").pack(side="left")
        self.geometry_entries = []
        for variable in (self.width_um, self.height_um):
            entry = ttk.Entry(geometry, textvariable=variable, width=8)
            entry.pack(side="left", padx=5)
            self.geometry_entries.append(entry)
        ttk.Label(geometry, text="width × height; tile size comes from the validated ROI").pack(side="left")
        ttk.Label(self, textvariable=self.status, wraplength=1030, padding=10).grid(row=4, column=0, sticky="ew")
        ttk.Label(self, textvariable=self.location, wraplength=1030, padding=(10, 0)).grid(row=5, column=0, sticky="ew")
        actions = ttk.Frame(self, padding=10)
        actions.grid(row=6, column=0, sticky="ew")
        self.start_button = ttk.Button(actions, text="Start queue…", command=self.start)
        self.start_button.pack(side="left")
        self.pause_button = ttk.Button(actions, text="Pause after current tile", command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=5)
        self.view_button = ttk.Button(actions, text="View selected image…", command=self.view, state="disabled")
        self.view_button.pack(side="left", padx=5)
        self.replace_button = ttk.Button(actions, text="Replace unstarted pair…", command=self.replace_pair, state="disabled")
        self.replace_button.pack(side="left", padx=5)
        ttk.Button(actions, text="Selected details", command=self.details).pack(side="left", padx=5)
        self.close_button = ttk.Button(actions, text="Close", command=self.close)
        self.close_button.pack(side="right")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = self.after(100, self.poll)

    def selected(self):
        values = self.table.selection()
        return int(values[0]) if values else None

    def redraw(self):
        selected = self.selected()
        self.table.delete(*self.table.get_children())
        rows = self.batch.manifest["jobs"] if self.batch else [dict(image=i, drift=d, status="pending", message="Waiting") for i, d in self.pairs]
        for index, job in enumerate(rows):
            self.table.insert("", "end", iid=str(index), values=(job["image"], job["drift"], job["status"], job.get("message", "")))
        if rows:
            self.table.selection_set(str(min(selected or 0, len(rows) - 1)))
        self.controls()

    def controls(self):
        for control in (*self.edit_buttons, *self.geometry_entries):
            control.state(["disabled" if self.running or self.batch else "!disabled"])
        self.open_button.state(["disabled" if self.running else "!disabled"])
        self.start_button.configure(text="Resume queue" if self.batch else "Start queue…")
        complete = self.batch is not None and all(j["status"] == "completed" for j in self.batch.manifest["jobs"])
        self.start_button.state(["disabled" if self.running or complete else "!disabled"])
        self.pause_button.state(["!disabled" if self.running and not self.stop.is_set() else "disabled"])
        self.view_button.state(["!disabled" if self.batch and not self.running else "disabled"])
        self.replace_button.state(["!disabled" if self.batch and not self.running else "disabled"])

    def add_pair(self):
        image = filedialog.askopenfilename(parent=self, title="Choose localization image", filetypes=[("Localizations", "*.csv *.h5 *.hdf5")])
        if not image:
            return
        drift = filedialog.askopenfilename(parent=self, title=f"Drift correction for {Path(image).name}", filetypes=[("Drift CSV", "*.csv")])
        if drift:
            self.add_pairs([(image, drift)])

    def add_pairs(self, pairs):
        try:
            validate_pairs(self.pairs + pairs)
            self.pairs.extend(pairs)
            self.redraw()
        except Exception as exc:
            messagebox.showerror("Invalid image/drift pair", str(exc), parent=self)

    def import_pairs(self):
        path = filedialog.askopenfilename(parent=self, title="CSV with image,drift columns", filetypes=[("CSV", "*.csv")])
        if path:
            try:
                self.add_pairs(read_queue_pairs(path))
            except Exception as exc:
                messagebox.showerror("Cannot import queue", str(exc), parent=self)

    def remove(self):
        index = self.selected()
        if index is not None:
            del self.pairs[index]
            self.redraw()

    def move(self, delta):
        index = self.selected()
        if index is not None and 0 <= index + delta < len(self.pairs):
            self.pairs[index], self.pairs[index + delta] = self.pairs[index + delta], self.pairs[index]
            self.redraw()
            self.table.selection_set(str(index + delta))

    def open_queue(self):
        directory = filedialog.askdirectory(parent=self, title="Select a paint-queue folder", mustexist=True)
        if directory:
            try:
                self.batch = ImageAnalysisQueue.open(directory)
                size = self.batch.manifest.get("field_size_nm")
                if size:
                    self.width_um.set(size[0] / 1000)
                    self.height_um.set(size[1] / 1000)
                self.location.set(str(directory))
                self.status.set("Saved settings will be reused. Resume retries the interrupted image and skips completed images.")
                self.redraw()
            except Exception as exc:
                messagebox.showerror("Cannot open queue", str(exc), parent=self)

    def replace_pair(self):
        index = self.selected()
        if index is None or self.running or self.batch is None:
            return
        image = filedialog.askopenfilename(parent=self, title="Choose localization image for this unstarted entry", filetypes=[("Localizations", "*.csv *.h5 *.hdf5")])
        if not image:
            return
        drift = filedialog.askopenfilename(parent=self, title=f"Drift correction for {Path(image).name}", filetypes=[("Drift CSV", "*.csv")])
        if drift:
            try:
                self.batch.replace_unstarted_pair(index, image, drift)
                self.redraw()
            except Exception as exc:
                messagebox.showerror("Cannot replace input pair", str(exc), parent=self)

    def start(self):
        configuration = None
        destination = None
        try:
            if self.batch is None:
                validate_pairs(self.pairs)
                configuration = self.app._image_queue_configuration((self.width_um.get(), self.height_um.get()))
                if configuration is None:
                    return
                destination = filedialog.askdirectory(parent=self, title="Choose queue output location (external drive recommended)", mustexist=True)
                if not destination:
                    return
        except Exception as exc:
            messagebox.showerror("Cannot start queue", str(exc), parent=self)
            return
        self.stop.clear()
        self.running = True
        self.controls()
        self.status.set("Starting sequential image analysis…")

        def work():
            try:
                if self.batch is None:
                    self.batch = ImageAnalysisQueue.create(destination, self.pairs, configuration)
                    self.events.put(("created", str(self.batch.directory)))
                outcome = self.batch.run(self.app._analysis_record_types(), self.app._prepare_queued_image,
                    self.app._process_queued_image, self.stop,
                    lambda index, job: self.events.put(("job", (index, job))))
                self.events.put(("finished", outcome))
            except Exception as exc:
                self.events.put(("error", (str(exc), traceback.format_exc())))
        threading.Thread(target=work, name="image-analysis-queue", daemon=True).start()

    def pause(self):
        self.stop.set()
        self.status.set("Pause requested. Finishing the current tile or image preparation and saving progress…")
        self.controls()

    def poll(self):
        # Coalesce rapid numerical progress messages to one UI update per tick.
        latest = {}
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "job":
                index, job = payload
                latest[index] = job
            elif kind == "created":
                self.location.set(payload)
                self.redraw()
            elif kind == "finished":
                self.running = False
                self.status.set({"completed": "Queue complete. Per-image counts: summary.csv. Combined counts: total_counts.csv. Select an image to view its tiled results.",
                                 "paused": "Queue paused. Resume continues from the saved tiles.",
                                 "failed": "Queue stopped on an error. Select the failed image and open Selected details. Fix the cause, then Resume."}[payload])
                self.redraw()
            elif kind == "error":
                self.running = False
                self.controls()
                self.status.set(payload[0])
                show_analysis_error(self, *payload, title="Image queue error")
        for index, job in latest.items():
            if self.table.exists(str(index)):
                self.table.item(str(index), values=(job["image"], job["drift"], job["status"], job.get("message", "")))
            if self.running:
                self.status.set(f"Image {index + 1}/{len(self.batch.manifest['jobs'])} · {Path(job['image']).name} · {job.get('message', '')}")
        self.poll_id = self.after(100, self.poll)

    def details(self):
        index = self.selected()
        if index is None:
            return
        if self.batch:
            job = self.batch.manifest["jobs"][index]
            details = f"Image: {job['image']}\nDrift: {job['drift']}\nOutput: {self.batch.directory / job['output']}\n\n{job.get('error') or job.get('message', '')}"
        else:
            details = f"Image: {self.pairs[index][0]}\nDrift: {self.pairs[index][1]}"
        show_analysis_error(self, "Image queue entry", details, title="Image queue details")

    def view(self):
        index = self.selected()
        if index is None or self.running or self.batch is None:
            return
        directory = self.batch.directory / self.batch.manifest["jobs"][index]["output"]
        if not (directory / "run.paintanalysis").exists():
            messagebox.showinfo("No saved results", "This image has not been prepared yet.", parent=self)
            return
        app = self.app
        self.close()
        app._origami_analysis_io(loading=True, selected_path=directory / "run.paintanalysis", checkpoint_action="preview")

    def close(self):
        if self.running:
            messagebox.showinfo("Queue running", "Use Pause after current tile before closing this tab.", parent=self)
            return
        self.grab_release()
        self.after_cancel(self.poll_id)
        self.destroy()
