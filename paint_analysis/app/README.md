# DNA PAINT Picasso-Style ROI Analyzer

For installation, a feature overview, and the complete picklist-to-analysis
workflow, start with the [repository user guide](../../README.md). This manual
provides detailed controls, algorithms, and export conventions.

Mona Lisa edition, synced with the standard local repository at `a0c23d0`
(2026-10-11). Retains composite reconstruction, vertical template mirroring,
0°/180° orientation checks and ambiguity exclusion, and coarse-detection overlays.
These coexist with standard session archives, tiled checkpoints, classification
compute backends, horizontal mirroring, calibrated brightness, and explicit dark
groups. Vertical mirroring also reflects dark groups; tiled results retain the
Mona Lisa orientation diagnostics.

## Folder layout

The main `paint_analysis/` folder contains the `.command` and `.cmd` launchers.
Supporting files, this manual, and tests live in `app/`. Run the Python commands
below from `app/` with the application environment active. Launchers are opened
from the main folder.

## Optional classification acceleration

Step 2 alignment automatically uses up to four CPU worker processes for batches
of at least eight origami candidates, including each window of a tiled run.
Workers fit independent candidates using the same rotations, refinements,
dark checks, and orientation rules, then return results in original candidate
order. The process pool is reused across tiles; only small candidate batches
are sent to workers, not the full localization table. Progress reports completed
candidates. Pause/checkpoint behavior still operates at tile boundaries.

Set `PAINT_ALIGNMENT_WORKERS=1` before launching to use serial alignment, or set
it to another positive integer to choose a worker limit. The default is at most
four, leaving one logical CPU available where possible. Native numerical
libraries use one thread in each worker to avoid oversubscription. Small batches
and `PAINT_CLASSIFICATION_COMPUTE=reference` remain serial. If worker startup or
a process fails, that alignment retries serially. Extra processes require some
additional RAM; the first parallel call includes process startup time.

To measure serial versus parallel alignment with synthetic custom-template
particles and verify identical poses, images, orientation decisions, and history:

```sh
python benchmark_alignment.py --candidates 50 --workers 1 2 4 --repeats 3 --output ../.gpu-results/alignment.json
```

The CPU and optional CUDA optimizations from `paint_analysis_dongsung` are
available in the normal application. Normal launches use the optimized **CPU**
backend and do not require CuPy. The current dark-group alignment checks,
180° retry, separate bright/dark display switches, and cached dark-mask drawing
remain available.

Set `PAINT_CLASSIFICATION_COMPUTE` before launching:

| Value | Behavior |
| --- | --- |
| `cpu` (default) | Vectorized site measurements, cached template trees, and reused centroids. |
| `auto` | Use CUDA where supported; retry on CPU if initialization or a GPU operation fails. |
| `gpu` | Require CUDA for GPU-eligible operations; report failures instead of silently falling back. |
| `reference` | Use the original numerical paths for comparisons against optimized processing. |

GPU-eligible work includes large Step 1 Gaussian/FFT maps, Step 3 distance and
digital-group batches, and large overlay filters. Step 2 pose selection,
including the dark-check/180° retry, stays on CPU to preserve orientation
choices. Step 4 uses the same classification rules; tiled runs reuse these
operations. Values near digital ON/OFF thresholds are rechecked on CPU.
Picasso G5M fitting and drift correction are unchanged.

The CUDA backend requires a compatible NVIDIA GPU; it does not accelerate an
Apple GPU. CPU optimizations and plotting improvements also apply on Macs.
The plotting changes cache full-field contrast, prepare it in workers where
possible, limit queue-processing time, avoid overlay-triggered zoom loops,
and skip unnecessary header layouts. Sidebar wheel scrolling also works over
canvas padding. Step 3 reports its remaining work before reaching 100%.

For an optional Windows CUDA environment (separate from the normal app runtime):

```powershell
python -m venv ../.gpu-venv
..\.gpu-venv\Scripts\python.exe -m pip install -r requirements-gpu.txt pytest
```

`requirements-gpu.txt` retains the fork's CUDA 13 CuPy dependency. Launch with
**run_paint_gpu.cmd** for `auto`, or **run_paint_reference.cmd** for comparison.
These launchers keep runtime state and diagnostics in `.gpu-state`. Existing
normal launchers are unchanged.
Set `PAINT_CLASSIFICATION_LOG` to a JSONL path to record operation timings,
backend counts, and stack traces for workers running longer than 30 seconds.

The synthetic benchmark does not read experimental data:

```sh
python benchmark_classification.py --modes reference cpu auto --output ../.gpu-results/cpu-benchmark.json
```

On a CUDA machine, omit `--modes` to include forced GPU tests. For strict GPU
regression checks, set `PAINT_REQUIRE_GPU_TESTS=1` and run
`python -m pytest tests/test_classification_compute.py -q`. GPU tests otherwise
skip when CUDA is unavailable. The optional Windows UI regression is enabled
with `PAINT_TEST_WINDOWS_GUI=1` and runs via
`python -m pytest tests/test_classification_display_windows.py -q`.

Benchmarks exclude warm-up, compare numerical results and classification calls,
and report timings by stage. They supplement comparisons on experimental data;
speedups depend on dataset size and hardware.

This GUI is now map-first:

1. Load a Picasso `.h5`/`.hdf5` file or a localization `.csv` file.
2. Apply drift correction: `none`, `rcc`, or `aim`.
3. Render the stored corrected localization table using Picasso's `picasso.render.render`.
4. Drag a rectangle on the rendered map to select an ROI.
5. Generate histograms from only the corrected localizations inside that ROI.

All histogram analysis is performed after the selected drift correction. If correction method is `none`, the loaded coordinates are treated as the corrected table.

## Start

On Windows, double-click:

```text
run_paint.cmd
```

The Windows launcher automatically installs a compatible per-user copy of
Python when needed. `run_paint_gui.cmd` remains available as an alias.

On macOS, double-click:

```text
run_paint_gui.command
```

If macOS says the file is not executable, open Terminal in the main `paint_analysis/` folder once and run:

```bash
chmod +x run_paint_gui.command
```

The launcher creates a private Python environment outside the Git repository and
installs dependencies, including `picassosr`. Its default location is:

- macOS: `~/Library/Application Support/PaintAnalysis/venv`
- Windows: `%LOCALAPPDATA%\PaintAnalysis\venv`

The app's machine-specific state, such as the most recently opened data
directory and Python's generated bytecode cache, is stored alongside that
environment instead of in this repository.
Set `PAINT_ANALYSIS_HOME` before launching to use a different local location.
Both launchers safely reuse the same external environment on later runs. The
macOS launcher requires Python 3.10 or newer. On Windows, an existing Python
3.10 through 3.14 installation is reused when it includes the standard
environment and GUI components. Otherwise, the launcher installs Python 3.12
side by side for the current user using the signed installer from python.org.
The installation is not added to `PATH`, so other installed Python versions,
projects, and packages are not changed.

Localization data (`.csv`, `.h5`, and `.hdf5`), virtual environments, Python caches, and
editor metadata are ignored by Git. CSV exports are written only to the location
you choose in the save dialog.

CSV imports accept Picasso-style `frame`, `x`, and `y` columns as well as exports
whose headers use `frameIndex`, `x (nm)`, and `y (nm)`. Common photon, background,
PSF-width, localization-precision, and channel columns are imported when present.
Nanometer coordinates and PSF widths are converted to Picasso pixel units using
the companion YAML `Pixelsize`, or 130 nm/pixel when no metadata is available.
Large CSV and HDF5 imports show determinate progress beneath the selected file
name. CSV imports use Arrow's parallel parser and read the file once. Only recognized
localization columns are retained; parsed buffers are released column by column
as writable arrays are prepared, avoiding a second full table in memory. Older
environments without Arrow use the chunked pandas loader. The normal launcher
installs Arrow automatically from `requirements.txt`.

## Save an ROI as a localization CSV

Use **Select Whole Image** in the sidebar ROI panel to select the full loaded
image bounds in one click. For a previously cropped file, this uses its saved
crop bounds. The selection applies to ROI analysis and exports.

Drag a rectangle on the raw map immediately after loading, or on the corrected
map after applying drift correction. In the sidebar ROI panel, choose **Save Raw
ROI CSV** or **Save Corrected ROI CSV** and choose a new filename. Each button
selects localizations within the rectangle using that version's coordinates,
including points on the boundary. Coordinates stay in the original reference
frame; the crop does not move the origin or renumber frames. Histogram filters
and linking do not affect these exports.

**Save Filtered ROI CSV**, directly below **Save Corrected ROI CSV**, exports the
last applied histogram filter result within the current ROI. Click **Apply
Histogram Filters** first; the export retains that result's frame range and
enabled filters, using the selected raw, corrected, or linked map coordinates.
Raw and corrected filtered exports preserve the original CSV fields and units.
Linked filtered exports contain the aggregated event fields in Picasso pixel
units. Changes to filter controls take effect after applying the filters again.

ROI exports preserve original frame numbers, but their `Frames` metadata ends
at the last saved frame plus one. For example, keeping frames 0–30,000 from a
50,000-frame recording produces a 30,001-frame drift timeline. The original
duration is retained separately as `Acquisition frames`. Loading older ROI
exports applies the same correction in memory without rewriting their files;
previously computed corrections with an overly long timeline should be rerun.

For CSV inputs, the export retains every original column, column order, extra
text fields, and coordinate units. Raw exports preserve the original field
values; corrected exports replace only coordinate fields with corrected values.
The original CSV must remain available. Raw, corrected, and filtered exports use
Arrow's streaming parser and CSV writer, retaining original text fields without
converting the entire source into Python strings. Filtered exports reuse their
selection across batches. Environments without Arrow use the pandas fallback.
Export runs in the background and streams rows in chunks so it does not load
another full copy of a large CSV. A companion
YAML preserves pixel size, acquisition dimensions, and the selected ROI bounds.
Reloading the subset opens the map at those ROI bounds, and the map toolbar Home
button returns to that region. Original coordinates stay unchanged. Older exports
with filenames ending in `_raw_roi` or `_corrected_roi` automatically use their
localization bounds with a small margin.
HDF5 inputs export the loaded numeric fields as a CSV in Picasso pixel units.
An empty selection produces a header-only CSV. The source file is protected
against overwriting.

Localization tables, drift corrections, and rendered maps are retained only for
what is currently open, with one optional fast-restart snapshot described below.
The app no longer creates automatic HDF5 session snapshots
or restores an earlier correction when a CSV is opened. Old automatic snapshots
in the PaintAnalysis `development-session-cache` directory are removed on startup.
Save results explicitly with **Save Analysis…** (`.paintanalysis`), **Save Drift CSV…**,
or an ROI CSV export before closing or replacing the session. Saved analysis files,
CSV exports, and tile recovery checkpoints are not disposable caches.

### Optional fast restart

In Classification, **Fast restart — current analysis only** provides:

- **Cache now** prepares one snapshot of the currently loaded analysis and
  enables **Cache current analysis on close** so later changes are captured
  before a normal exit.
- **Cache current analysis on close** prepares or refreshes that snapshot before
  closing. It replaces the usual save prompt while enabled. If caching fails,
  the app stays open and the previous snapshot remains intact. Uncheck it to
  return to the normal Save Analysis prompt.
- **Reopen cached** restores that snapshot after launching the app. It restores
  the loaded localization tables, drift, classifications, alignment results,
  built overlays, manifest, plot selection and display settings. A partially
  loaded analysis remains partial; unvisited tiles are not added.
- **Clear restart cache** removes the snapshot and turns off caching on close,
  while leaving the open analysis and user-saved files intact. If the open
  analysis is still using its mapped storage, that space is released when the
  analysis closes or is replaced.

Only one snapshot is retained. Loading another source or analysis clears the
previous restart snapshot; creating a new snapshot replaces it atomically.
Use **Save Analysis…** for results you want to keep after switching analyses.
The cache is stored in the app state directory's `fast-restart/current.paintanalysis`
(normally `~/Library/Application Support/PaintAnalysis/fast-restart` on macOS),
and the controls show its size and last update time. It is uncompressed and can
be larger than a saved analysis archive. Caching preserves at least 16 GiB of
free space and needs room for the replacement before releasing the old snapshot.
Interrupted temporary writes are cleaned up on startup or the next cache operation.

Reopening maps the prepared arrays directly from this file, without extracting
arrays again, rereading tiles, or repeating their aggregation. It still restores
metadata and redraws the selected plot; data pages are read as needed. Edits to
mapped data stay in the running session until the cache is refreshed. This is
an explicit opt-in restart aid, not a history of previous sessions or an
automatic crash recovery save. The first launch of the updated app still needs
the ordinary analysis load before you can prepare its first restart cache.

## Save and reopen Origami analysis

Use **Save Analysis…** and **Load Analysis…** in the Classification
tab. After completing ROI or whole-image analysis, save a `.paintanalysis`
file. Closing the app with Origami results open prompts to save, close without
saving, or cancel. Choosing save closes only after a successful write; canceling
the file dialog or a failed save keeps the app open.

Load it in a later session to restore classifications, aligned particles,
digital-pixel measurements, excluded/unclassified results, and any overlays
already built. The selected classification, plot view, gallery page, and selected
particle are restored when available. Use the Classification and View controls
to inspect other saved results. Completed threshold-sweep tables are preserved; older saves can regenerate them
from saved measurements without repeating detection or classification.

When opening a tiled run's `run.paintanalysis` with **Load Analysis…**, choose
**Load first N windows…** to inspect only a specified number of completed spatial
windows, in saved tile order. Missing or unreadable tiles are skipped. Remaining
tile files are not loaded, and the view is marked as partial. The shared source
data still loads first. Saved windows load before source-row indexing, which then
scans coordinates in chunks and writes index entries only for loaded windows.
This option does not apply to a standalone analysis archive.
The saved run remains intact for a later full load or resume.

The archive embeds localization tables, detection/classification template images,
digital-group schemas, mirror/brightness settings, analysis parameters, and the
custom type-count axis order. Original source and template files are not required
to browse the saved analysis. Plots may render again on demand, but detection,
alignment, and classification do not rerun during loading. Overlays that had not
been built before saving can still be built from the saved aligned localizations.

To identify missing barcodes in a saved analysis, load the analysis, load the new
barcode templates in Step 4, then click **Classify Unclassified Only** beside the
Save/Load Analysis controls. Only previously unclassified particles are compared
with those templates. Existing class assignments and counts are preserved, and
new matches are added to the results; excluded particles and suppressed duplicates
are left alone. You can load just the missing templates, without reloading the
original classes. This uses saved alignment, digital measurements, thresholds,
and mirror settings without repeating detection, alignment, or digital-site
measurement. Saved tiled results are supported when they contain the full
measurements and consistent candidate ordering. Incompatible templates or missing
saved measurements produce an error instead of rerunning earlier steps. Save the
updated analysis under a new name to keep the original results.

Saving/loading runs in the background with a progress dialog. Loading shows a
percentage based on archive data read and records restored, including recovery
snapshots opened through **Resume Tiled Analysis…**. Large full-image
archives can take time and disk space because they include the source data.
The GUI extracts large arrays sequentially in bounded chunks to a shared file
and opens them through one read-only memory map. Working storage normally lives
in `.analysis-cache` beside the archive. On macOS, snapshots on another drive use
`~/Library/Caches/PaintAnalysis/open-analyses` when the full extraction fits while
leaving at least 16 GiB free. There is no separate 8 GiB snapshot cutoff; larger
snapshots can use the SSD when space permits. Otherwise they use the archive
drive. When reading and writing different drives, large-array decompression is
pipelined with output writes using bounded buffers. All-zero output blocks use
sparse storage, and array headers are parsed during extraction instead of
reread afterward. ZIP CRC validation remains enabled.
Tile archives up to 64 MiB are read into a bounded buffer to avoid repeated
disk seeks. Combining tiles packs distinct row histories into shared files,
avoiding hundreds of separate memory-map opens on external drives. Source-table columns reuse that
storage rather than copying the full table into RAM. Each open analysis owns
its temporary arrays: files are removed automatically when their last live view
is released, including on session replacement or app exit. Reopening rebuilds
them; these files do not retain previous analysis sessions.
Metadata and subsequent analysis operations still need RAM.
Projected tile loads reuse scalar sequences already checked while locating
array references, avoiding a second Python pass over large probability vectors.
Periodic cleanup during saved-tile previews collects recent objects rather than
rescanning the accumulated results every ten tiles; automatic full collection
remains enabled. Partial source tables reuse buffered column writers. Source
tables and XY output use temporary SSD storage when their size and the free-space
reserve permit, and XY conversion reuses a bounded numeric buffer.
Folder loading defers the initial snapshot plot until the requested tiles have
loaded. Source previews count into one histogram and reuse the current preview
in memory when switching views; no preview is saved as a historical cache.
Saved diagnostic results are rebound without rebuilding the candidate audit
until a view needs it. New saves also retain identical NumPy storage views once,
including shared DataFrame columns, so later loads avoid duplicate array data.
Diagnostics record array-preparation and record-decoding durations separately.
The load dialog reports progress for the current stage: metadata bytes read,
array headers opened (or array bytes extracted), and result records restored.
Each stage has its own percentage; this is not an estimate of elapsed time.
Metadata parsing, preparation, cleanup, and validation show a busy indicator
with the stage name because those operations have no reliable completion count.
Saves replace the destination only after writing successfully. Files use a
versioned ZIP archive of JSON and NumPy arrays, without executable pickle data.
These temporary working files do not replace an explicit saved analysis.

### Recover an interrupted tiled analysis

**Analyze Whole Image as Tiles** and **Analyze N Tiles** ask for a checkpoint
destination before starting. Choose a folder on an external drive if desired.
The app creates a separate `paint-tiles-…` recovery folder there and displays its
path below the tiled-analysis controls.

Before processing tiles, the app saves a `run.paintanalysis` snapshot containing
the source localization data, templates, settings, tile boundaries, and selected
tile indices. It then saves each completed nonempty tile to its own file using
an atomic replacement. If the app crashes, completed tile files remain usable;
the tile that was still processing may need to run again. Empty tiles are skipped
quickly from the saved source data.

When **Analyze Whole Image as Tiles** finishes successfully, the app automatically
saves `completed.paintanalysis` in that same recovery folder. A resumed full-image
run does this when it finishes too, including queued images. This is a permanent,
self-contained saved analysis containing the source data, drift correction,
templates, image manifest, and final combined results. It uses an uncompressed,
directly mapped layout: opening it skips array extraction and tile aggregation.
Use **Load Analysis… → completed.paintanalysis** for normal viewing; keep
`run.paintanalysis` and the tile files for recovery or resuming computation.
Multi-template completed files initially show type counts for a quick first view.

Final saves keep per-candidate scores, probabilities, digital-group measurements,
and ON/OFF flags in disk-backed numeric arrays. Assembly bookkeeping is released
before saving, and JSON metadata is written in chunks to avoid whole-document
string and byte copies. Existing tile checkpoints receive the same numeric
packing when resumed; their saved files are not changed. After an interrupted
final save, restart the app and choose **Resume Tiled Analysis…** with the same
recovery folder to reuse completed tiles and retry the final save.

The automatic file is larger than a compressed manual save. Saving runs in the
background with a written-size status and preserves 16 GiB of free space on its
destination drive. The file is replaced atomically only after the new save
succeeds. If saving fails, the results remain available in the app, a warning is
shown, and tile checkpoints and any previous completed save remain intact.
Interrupted temporary files are cleaned on the next automatic save. Pausing,
viewing completed tiles, or analyzing only a subset does not create or overwrite
this completed file. It is separate from the optional single-session restart
cache and is not removed when another image is opened.

After restarting, click **Resume Tiled Analysis…** in the Classification tab and
select that `paint-tiles-…` folder. The app restores the saved dataset and settings,
reuses completed tiles, and processes the remaining ones. Original CSV and template
files are not required. You can also use **Load Analysis…** to open the folder's
`run.paintanalysis` file; it offers **View completed tiles** or **Resume analysis**.
Individual `tile-…` files are not standalone analysis sessions.
Current settings are replaced by the saved run settings;
start a new run to use different thresholds or templates. If checkpoint writing
fails, for example because the drive is full, the run stops and previously saved
tiles are retained. Free space or copy the entire recovery folder to a larger
drive, then resume from that folder.

To inspect progress without continuing the run, click **View Completed Tiles…**
and select the recovery folder. Only completed, readable tile checkpoints are
combined; unfinished tiles are not analyzed or counted as unclassified. Count
plots, galleries, aligned-density plots, and other views use this completed subset.
Graphs display **PARTIAL ANALYSIS — completed/planned tiles** when tiles are missing
(empty tiles require no checkpoint and count as available). This label remains
when saving/reloading the partial analysis. Checkpoint files remain unchanged.
Use **Resume Tiled Analysis…** with the original recovery folder when ready to
continue; the initial saved settings are restored and missing tiles are processed.

New and resumed tiled analyses combine results incrementally on disk. Each tile is read or analyzed, appended
to `.combined-cache/active-*` inside the recovery folder, then its decoded payload
is released. Combined numeric arrays (including regions, alignment images,
site evidence, and source coordinates) are opened as memory-mapped arrays for
viewing. Completed-tile previews open with the type-count plot.
Shared alignment arrays are written once per tile and referenced by all barcode
templates that use them. When reopening saved tiles, the aggregate loads static
template images/settings once, then skips those repeated arrays in later tiles.
Per-particle data, geometry validation, and the first available alignment
reference are preserved. Individual tile archives remain complete and unchanged.
Existing tiles' numeric classification lists are converted directly to arrays
during loading, avoiding a separate rebuild of millions of scalar tuples before
combining. Their allocation is included in the parallel reader's memory budget.
Combining also reuses already converted shared matrices and scans scalar metadata
without a Python callback for every value. Newly written tile checkpoints store
these values as ordinary numeric arrays and save identical arrays only once per
tile. ON/OFF flags retain boolean storage and other numeric values retain float64
precision. They remain readable by the existing
archive format. Existing checkpoint files are not rewritten; the smaller format
benefits newly analyzed tiles.
**Parallel saved tile loading**, below the Classification analysis-file controls,
is enabled by default. When opening completed tiles or an analysis folder, one
initial tile establishes shared settings, then two independent workers read,
decode, deduplicate, and prepare tile arrays in their own temporary files. A
worker takes another tile when it finishes, without waiting for an earlier tile
to finish. Only metadata and small summaries return to the main process; large
arrays stay in the worker files. Ordered bookkeeping preserves candidate order,
counts, template geometry, and the first available alignment reference. The
final merge copies independent file ranges concurrently into disjoint output
positions, then opens shared read-only arrays for display. Temporary files are
owned by the current open result and disappear after its last mapped view closes.
On macOS, worker files use the internal SSD when an 8 GiB working budget fits
while leaving 16 GiB free. Each of the two worker files is capped at 4 GiB; when
one reaches its cap, that lane continues in the checkpoint folder. An incomplete
append at the cap is rolled back before retrying the same decoded tile externally.
This keeps simultaneous checkpoint reads from competing with temporary writes
on the external drive without accumulating persistent session caches.

At most two preparation jobs run at once, with metadata for at most eight tiles
ahead of the ordered bookkeeping. Progress reports completed preparations, which
can finish out of order. Very large merge plans merge row histories in source
file order with a bounded heap, keeping one pending range per history.
Missing/corrupt tiles, requested window limits, and worker failures retain the
same recovery behavior; original checkpoints are never rewritten. Resuming an
unfinished analysis uses parallel reading followed by incremental combining as
newly analyzed tiles are checkpointed. Turn the option off to use one compressed
read ahead and incremental combining; performance depends on the drive and tile
contents. Each worker uses a frozen snapshot of template settings for its job.
Parallel jobs are limited to 64 MiB compressed, 32 MiB of JSON, and 64 MiB of
needed expanded arrays per tile. Larger tiles fall back to the existing
single-tile reader. Pending data and workers are released before final array
assembly, including after a pause or window limit, and on errors. No extra
persistent cache is created. Interactive Python hosts that cannot spawn workers
use two threads; a failed process pool falls back to the single-tile reader.
Tile appends use one buffered array stream instead of
opening thousands of per-template files. At the end, each distinct combined row
array is materialized once and shared through read-only memory maps. Templates
that diverge on later tiles retain their own correct row histories. This reduces
duplicate writes without holding the full run in RAM or changing recovery files.
Restart the app to use this cache implementation; existing checkpoints can be
resumed without recomputing completed tiles.
During a tiled run, **Pause after Current Tile & Preview** finishes and checkpoints
the current nonempty tile, then prepares a partial result from the tiles already
combined in this session. If requested during startup/indexing, it finishes the
first nonempty tile before pausing. Preparing the preview can take time; wait for
the **Paused** message. Use **6 · Reconstruct Composite Image…** to build or export
an image from those results. The composite editor labels the partial tile count.
**Continue Paused Analysis** continues in the same app using the original run
settings and source already in memory. It reads and combines saved tiles again,
but computes only missing tiles. Wait for composite building/export to finish
before continuing. Pausing on the final tile completes the run normally. After
closing the app, use **Resume Tiled Analysis…** with the checkpoint folder instead.
Shared nested classification metadata is retained once across templates during
aggregation and finalization, avoiding repeated Python container copies. Loading
checkpoints reports archive-reading progress separately from the time spent
combining each tile, so disk reading does not appear as a data-release stall.
Source-to-tile indexing groups at most 100,000 rows at a time into buffered
per-tile files, then assembles the index sequentially on disk. The buffers use
at most about 32 MiB across tiles. This avoids scattered writes through a large
memory map on external drives. Coordinates are converted to nanometers only for the
current tile; indexing no longer sorts or retains full-image coordinate arrays
in RAM. Tile boundaries and localization order within each tile are unchanged.
When every lattice tile has been loaded successfully, the completed preview
reuses the full source table and skips source-row indexing entirely. Missing,
corrupt, or deliberately omitted tiles still require an index for the loaded
windows. On macOS, temporary index buckets use SSD scratch when the estimated
size fits the same 8 GiB cap and 16 GiB free-space reserve as snapshot loading;
otherwise they stay on the checkpoint drive. Buckets are removed immediately
after building the index, including on errors. The final read-only index stays
with the current aggregate. Progress is reported only when its percentage changes.
Finalization reports separate progress for opening templates, preparing source
columns, and writing XY coordinates. The 81–85% interval advances by combined
array bytes copied, including large histories shared by every template. Copies
use at most 4 MiB at a time, with no multi-megabyte read-ahead for tiny arrays.
Byte progress continues updating even within the same integer percentage.
When guarded SSD storage is available, the loader
reads the original array store in disk order and writes the planned row layout
to a shared SSD file, reading shared chunks once even when histories diverge.
Those read-only arrays remain only while the current result uses them. The same
8 GiB cap and 16 GiB free-space reserve apply; otherwise output stays beside the
checkpoints. Large plans retain source-order reads using a heap bounded by the
number of histories rather than the number of tile chunks. Routine
template-opening diagnostics are emitted at major
stages and at most every quarter-second between them, rather than for every
small field. A synthetic 384 MiB packing test on the Toshiba drive fell from
20.7 seconds to 1.6 seconds with identical output; full-run timings depend on
data and available storage. Selected source rows are gathered in chunks
of at most 100,000 rows per column; numeric columns stay memory-mapped rather
than allocating a full table copy. Text and extension-type columns still use RAM.

The combined cache requires additional space on the checkpoint drive. It is
disposable, not a replacement for the atomic tile archives: an interrupted merge
can be rebuilt from those archives without repeating completed analysis. Each
merge uses a new temporary directory so existing views keep valid data. Its
files are removed when the last view is released. Scratch from a crashed process
is cleaned when that cache location is opened again. Older `.combined-cache`
and `.preview-cache` folders can be removed while the app is closed; saved tile
archives remain sufficient to rebuild the results. Source tables, metadata, and
some alignment/plot calculations still use RAM, so this is not a fully bounded
memory pipeline.

Once the run finishes, use **Save Analysis…** to save the normal analysis session.
Recovery folders are retained until you delete them, so you can also recover from
a crash during final aggregation or before saving the final session. Delete the
recovery folder only after saving and checking the final analysis. Checkpoints
protect progress but do not make the pipeline fully disk-backed: source data and
combined results still consume RAM.

### Queue tiled analysis across multiple images

Use **Image Queue…**, beside **Save Analysis…** and **Load Analysis…** in the
Classification tab, to process several acquisitions of the same sample. The
**Multi-image Analysis Queue…** shortcut is also available in Identify Step 5.
Validate Steps 1–4 on one image first. Each queue uses a saved copy of those
classification templates, thresholds, alignment settings, source filters, and
ROI tile dimensions for every image.

1. Add each localization file (`.csv`, `.h5`, or `.hdf5`) with its corresponding
   drift CSV using **Add image + drift…**. Use **Move up/down** to set the order.
   Alternatively, **Import pairs CSV…** accepts `image,drift` columns. Relative
   paths resolve against the CSV's directory:

   ```csv
   image,drift
   image_1.hdf5,image_1_drift.csv
   image_2.hdf5,image_2_drift.csv
   ```

2. Set the physical field width and height; the default is **110 × 110 µm**.
   Each image uses its own pixel calibration from its metadata, with the
   validated image's calibration as fallback. The queue uses the same ROI tile
   size and includes partial tiles along the field edges.
3. Click **Start queue…** and choose an output location. An external drive is
   useful for large datasets. A new `paint-queue-*` folder stores the queue,
   shared settings, and one subfolder per acquisition.

For each image, the queue reads the original localizations, applies that image's
drift file, rebuilds linked events if the validated source uses linking, and runs
tiled classification. Drift files must cover the acquisition's frame range.
Another image's corrected data and detections are not
used. Image pairs run sequentially; completed images' arrays are released before
the next image is prepared.

**Pause after current tile** saves progress. **Open saved queue… → Resume queue**
reopens a queue after restarting the app, skips completed images, and restores
saved tiles for the interrupted image. An error, including low startup-disk
space, stops the queue and leaves later images pending. **Selected details**
shows the cause. **Replace unstarted pair…** can correct a bad input pair before
its image snapshot has been saved. Once a snapshot exists, resuming uses its
embedded coordinates and drift correction; use a new queue to change those inputs.

**View selected image…** opens that acquisition's saved tiled results. Its output
folder is also compatible with **View Completed Tiles…** and **Resume Tiled
Analysis…**. `summary.csv` records per-image class counts; `total_counts.csv`
sums counts from completed images only. These are pooled observations across
acquisitions; image coordinates and per-image results remain separate.

## Render And Drift

The map uses Picasso Render directly:

```python
picasso.render.render(...)
```

Correction methods:

- `none`: use loaded coordinates.
- `rcc`: call Picasso RCC directly, optionally after Fourier lattice suppression.
- `aim`: call `picasso.aim.aim`.
- `file`: load a CSV containing one x/y drift value per frame and subtract that
  drift from every localization in the corresponding frame. Use `Load Drift CSV`,
  then `Apply Drift Correction`. Columns such as `Frame`, `x-drift (nm)`, and
  `y-drift (nm)` are recognized; optional z drift is applied when both files
  contain z values. Nanometer drift is converted using the localization pixel size.

After correction, click **Save Drift CSV…** in the Drift Correction panel to export
the current trace as `Frame`, `x-drift (nm)`, `y-drift (nm)`, and optional
`z-drift (nm)`. The export preserves frame numbers and the displacement actually
subtracted during correction; it does not reset the trace to zero.
The CSV starts with a `# paint-analysis-drift-metadata:` JSON comment recording
the applied method and settings (segmentation, AIM distances, RCC lattice pitch),
source file, pixel calibration, frame count, application/export timestamps, and
filtered-selection context when used. Settings are captured when correction
runs, so later control edits do not change the metadata of an existing trace.
Imported drift metadata is retained as provenance. Older sessions without
recorded settings are explicitly marked as unavailable.
The app and multi-image queue accept both these files and older plain CSVs.
For external Python analysis, use `pandas.read_csv(path, comment="#")` to skip
the metadata comment and read the numerical table.

Click **Show Drift Plot**, directly below **Apply Drift Correction**, to open a
window plotting x drift (blue) and y drift (orange, dashed) against frame number
in nanometers. An open plot updates after each correction. It shows the actual
displacement subtracted from the raw coordinates, preserving the trace's offset
and sign, and uses the loaded file's camera pixel size. Its toolbar supports zoom,
pan, and saving the figure. This works for RCC, AIM, filtered drift estimates,
imported drift CSVs, and restored corrections. Loading a new file or applying
`none` clears the previous trace.

To estimate drift using histogram-filtered localizations:

1. Apply an initial correction (choose `none` to start from raw coordinates).
2. Set the histogram gates, ROI scope, and frame range. Choose **Raw map** or
   **Corrected map** as the filtered map source, then **Apply Histogram Filters**.
3. Choose `rcc` or `aim` and click **Apply Drift from Filtered Locs**.

This uses the exact selection from the last applied filters, looks up those
localizations in the original raw table, and estimates a new drift trace. The
trace is applied once to **all original localizations**, replacing the previous
correction. The correction label reports how many localizations were used.
Changing a gate requires applying the histogram filters again before rerunning.
Linked-event maps are not supported as drift-estimation sources. Filters must
retain localizations throughout the recording; empty time segments produce an
error asking you to widen the selection or adjust segmentation. If AIM's first
retained localization is after frame zero, earlier frames use its first estimated
drift value. After correction, reapply histogram filters to rebuild the filtered
map. The normal **Apply Drift Correction** button always uses all localizations.

To estimate drift from a spatial crop and apply it to the full acquisition:

1. Load the full localization file and select a rectangle on the raw map.
2. Set **Segmentation**, **AIM intersect (nm)**, and **AIM ROI (nm)** as usual.
3. Click **AIM from ROI → Whole Image** in the Drift Correction panel.

This button automatically selects AIM, estimates drift using only raw localizations
inside the rectangle, and applies the trace to every original localization. It
replaces any earlier correction and ignores histogram filters. No cropped file or
drift file needs to be saved or reopened. Selection runs in the background in
chunks, and applying the drift also uses bounded chunks for large acquisitions.
The full acquisition timeline is retained; choose an ROI with localizations in
every time segment. Empty segments produce an error asking for a larger ROI or
different segmentation. Frames before the first retained localization use the
first estimated AIM drift value. The selected rectangle remains available for
adjustment and rerunning.

Use **Show Drift Plot** to inspect the result or **Save Drift CSV…** to export it;
the trace metadata includes the ROI bounds and localization count. To reuse a
saved trace on another file, use **Load Drift CSV** and **Apply Drift Correction**.
Both datasets must use the same acquisition frame numbering, and the trace must
cover every target frame. Drift traces restored from saved analysis sessions can
also be exported.

`Segmentation` is frames per drift segment. `RCC lattice pitch (nm)` locates the lattice
directions in the summed Fourier spectrum and removes narrow notches at the fundamental
frequency and its harmonics before RCC. The default is 700 nm. Filtering affects only the
temporary correlation images, not the localization coordinates. Set the pitch to `0` to use
unfiltered Picasso RCC. AIM also uses `AIM intersect (nm)` and `AIM ROI (nm)`.
RCC lattice suppression accumulates Fourier power one segment at a time, then
filters each segment in place using the shared notch mask. Its FFT workspace
scales with one image rather than the full time stack, and progress reports both
passes. The rendered segment stack still needs to fit in memory.
For large localization files, AIM evaluates trial shifts sequentially to bound
memory use, using the same Picasso intersection counts and search settings.
No localizations are sampled or discarded. This can take longer than parallel
execution. Drift estimation carries only coordinate/precision columns; the
returned table retains all original acquisition columns. The raw and corrected
datasets stay in memory for the current session; no automatic disk snapshots are
written. Both datasets still need to fit in memory.

Drift correction and rendering are separate actions. With dynamic zoom rendering
disabled, changing `Render pixel`, `Render blur`, or `Min blur` and pressing
`Render Map` re-renders the current corrected localization table without
rerunning RCC/AIM.

`Dynamic zoom rendering` is enabled by default. After zooming or panning on the
raw, corrected, linked, or filtered map, the visible viewport is rerendered after
a short debounce. Filtered-map rerenders reuse the exact localization subset
produced by the last applied histogram filters. The app chooses approximately one render pixel per on-screen plot
pixel and progressively refines the data resolution as you zoom, down to a
minimum of 1 nm/render pixel. This keeps very large full-field views responsive
without sacrificing high-resolution ROI inspection. Disable this option to use
the fixed `Render pixel` value instead. The `Render pixel` field is updated to
show every automatically selected resolution. Entering a value and clicking an
explicit Render Map button always uses that value for that render, even while
dynamic zoom rendering remains enabled; the next zoom or pan resumes automatic
sizing. The toolbar Home button restores the full acquisition field, even after
a viewport-only rerender.

To inspect motion over the acquisition, set **Render Settings → Map color by →
Frame**. The active raw, corrected, or linked map refreshes immediately;
the corresponding Render button also applies the selection. Each localization
contributes its original `frame` color to the rendered image, with an acquisition
frame colorbar. **Frame colormap** offers turbo (default), viridis, plasma,
cividis, and coolwarm. Frame colors use the full localization table's minimum
and maximum finite frame numbers and stay fixed during zooming and panning.
Frame and Density use the same render-pixel grid, viewport, blur, and minimum
blur width. Every visible localization contributes; overlapping colors blend
according to their spatial kernel weights. Colors are assigned before blending,
so overlapping early and late frames are not recolored as an intermediate frame.
The spatial raster is prepared in the render worker and cached for fast redraws,
ROI interaction, and contrast changes. The first render may take extra time to
compile the color-accumulation kernels.

Frame mode supports ROI selection and the plot toolbar's image export. The raw
map's cyan localization preview is suppressed so it does not cover frame colors;
the ROI rectangle remains visible. Auto density, the density multiplier, and
manual density limits adjust image brightness against the black background using
the same blurred density image as Density mode. With the same data and settings,
the automatic contrast limits match between modes. Frame display luminance also
follows Density mode's magma brightness curve, so early/late frame hues and mixed
colors do not dim equally dense structures. Frame colors are adjusted toward
black or white in linear RGB; bright highlights become paler to reach the target
brightness without clipping color channels. Empty background remains black.
This display adjustment applies to Raw, Corrected, and Linked views; it leaves
the underlying densities and frame-color mixtures unchanged. The acquisition-frame
colorbar stays fixed as brightness changes. As in Density mode, `smooth` blurs by one
render pixel and ignores minimum blur; `gaussian`, `gaussian_iso`, and `convolve`
use minimum blur in camera-pixel units. Linked maps use each collapsed event's
start frame for color and one contribution per event for density. Their frame
scale covers the complete linked-event table and stays fixed while zooming.
Filtered maps retain their density display. Select **Density** to return to the usual Picasso rendering. This is a
display option only: it does not change localization coordinates or drift correction.

`Min density` and `Max density` define which localization density per rendered
super-resolution pixel maps to the low and high ends of the colormap. Enable
`Auto density (histogram)` to derive robust contrast limits from a histogram of
populated, finite render pixels. Its upper limit retains at least 99.9% of the
populated brightness distribution and adds highlight headroom so the highest
retained bin does not render as saturated white. Only the rarest 0.1% bright
outliers may clip. Log-spaced bins are used for long-tailed images so isolated
extreme pixels do not make the rest of the map too dark. Empty background pixels
are excluded. The computed
limits are written into the `Min density` and `Max density` fields after every
map render; disable automatic density to enter fixed values manually.
The `Density multiplier` slider scales both automatic limits from 0.1× to 10×
and updates the current cached map immediately without rerendering localization
data. Values above 1× raise the density ceiling and reduce highlight saturation;
values below 1× brighten lower-density structure.

## ROI Histograms

After selecting an ROI on the corrected map, the following plots are generated only from corrected localizations in the ROI:

- photons per localization
- localization precision
- frame number
- fitted PSF sigma x/y
- fitted local background
- nearest-neighbor distance
- linked binding-event length in frames or ms
- linked localizations per event
- linked photons per event

Use `Show Corrected Map` to return to the map after viewing a histogram.

**Plot Histogram** shows a loading bar with an overall percentage from the start.
Preparation reports its own percentage and processed rows; linked-event building
and histogram binning report completed counts. Metric calculations, bin selection,
and summary statistics run in the background, with the current stage shown in
the tab. The bar holds at the completed percentage during calculations that do
not expose intermediate counts. It reaches 100% after the histogram is drawn.
The plot button is disabled while running and becomes available again on
completion or error.

## Temporal Metrics

The `Temporal` tab plots a selected localization or linked-event metric over
frame windows. A progress bar below **Plot Temporal Metric** shows an overall
percentage from the start. Preparation reports its own percentage and processed
row count as ROI/frame filtering and column copying run in chunks. Unrestricted
plots reuse loaded data without making full-table preparation copies. During
sorting the bar holds at the completed percentage; window calculation then
reports the completed window count. Percentages track work, not remaining time.
Linked-event plots also report event building and the unlinked comparison trace.
The plot button is disabled until the plot finishes or an error occurs.

Temporal settings use additional columns when the window is wide. The annotation
editor starts collapsed; **Show annotations** opens it and **Hide annotations**
closes the editor without removing annotations from the plot. The plot keeps a
minimum readable height and scrolls in shorter windows, with axes and margins
adjusting automatically as the window resizes.

Use **Show annotations**, then `Vertical frame annotations` to enter a frame and arbitrary
text such as `power 20% exposure 100ms`, then click `Add / Update`. The plot
shows a dashed vertical line at that frame with the supplied text. Adding the
same frame again updates its label. Select annotations in the list to edit or
remove them, or use `Clear all`. Annotation changes update the displayed plot
without recalculating the temporal metric and remain overlaid when the metric
is replotted.

## Linking

Linking has its own settings panel. `Exposure`, `Link radius`, and `Max gap` control event linking after drift correction and ROI selection.

- `Run Linking Analysis` plots a 2x2 summary of event length, event length in ms, localizations per event, and photons per event.
- `Render Linked Map` renders the cached collapsed events on the Linked tab using the chosen raw or corrected coordinates and linking scope. `Map color by` selects event density or event-start-frame colors. Render pixel size, all blur modes, minimum blur, automatic/manual density contrast, and the density multiplier work in both modes. ROI selection, dynamic zoom, and toolbar image export are supported; changing color mode or frame colormap refreshes the active Linked view.

## Origami Overlay And Site Occupancy

After drift correction, linking, and optional histogram filtering, open the
`Origami Overlay` tab. The default source
is `Corrected localizations`; linked events can be preferable when one
binding event contributes one point instead of allowing repeated blinking to
dominate a docking site. Run linking with `Whole image`, or with a selected ROI
that contains all origamis you want to compare, before starting the overlay.

The workflow is deliberately staged so identification can be inspected and
tuned before alignment:

The overlay stage is also split for performance. `Build Fast Overlay (no G5M)`
uses the image-aligned origamis and assigns localizations directly to their
nearest expected grid site. This is sufficient for the combined aligned-density
image and provides immediate approximate site-count and occupancy statistics.
`Refine Current Overlay with G5M` is optional and runs Picasso model-selection
clustering on each already aligned origami when component-level G5M statistics
or diagnostics are required. Whole-image tiled analysis stops at the fast
overlay by default, so G5M is never an unavoidable part of validating or
processing a large field.

For fields too large to identify in one pass, select a representative ROI,
enable `Use selected ROI`, load the source, and run `Identify Origami` until the
accepted footprints look correct. `Analyze Whole Image as Tiles` then uses
that validated ROI's width and height as both tile size and x/y step. The tile
lattice is anchored to the validation ROI and extended across the acquisition;
only tiles that fit completely inside the image are processed. Identification
settings from the validated run are frozen for every tile, accepted origamis
are aggregated, and one combined docking-site overlay/statistical analysis is
produced. Each tile is analyzed with a template-sized halo of neighboring source
points, but only candidates centered in that tile's non-overlapping core are
retained; origami crossing tile boundaries are therefore neither truncated nor
counted twice. Processing is sequential by tile to bound image-working memory, while
source points are spatially indexed once for efficient lookup. If the selected
source uses linked events, linking must first be run with `Whole image`.

To analyze a bounded sample instead, enter `Tiles to analyze` and click
`Analyze N Distributed Tiles`. The app deterministically spreads up to N picks
across the complete tile lattice using farthest-point spatial sampling, so the
sample covers the acquisition rather than taking the first N tiles from one
corner. If N is at least the number of available complete tiles, every tile is
analyzed. Counts and occupancy statistics from this action describe only the
selected tiles; they are not extrapolated to the unanalyzed portion of the
image. `Analyze Whole Image as Tiles` remains available for an exhaustive
run.

Before either tiled analysis, click `Inspect Random ROI` repeatedly to spot-check
other complete ROI-sized tiles. Each click chooses a previously unseen random
tile, applies the frozen source filters and identification settings from the
validated ROI, and displays its accepted and rejected candidate footprints with
the optional theoretical-site overlay. Random inspection does not replace the
validated ROI, alter its settings, or build an overlay; after every available
tile has been visited, sampling begins a new randomized cycle.

The Classification tab opens with a Source layout that fits the window without
vertical scrolling. Source settings sit above the preview, and the common
actions (including Save/Load Analysis, reconstruction, manifest, and restart
cache controls) remain visible alongside it. Identify and Overlay use a
collapsible settings sidebar; only the selected stage is shown. Their current
stage's primary action remains pinned below the settings. Identify settings
scroll and are visibly divided into numbered workflow
groups: coarse candidate detection, template and footprint, rigid alignment,
individual site detection, final acceptance filters, and QC/display controls
that do not filter candidates. Overlay-stage G5M, rendering, and gallery
controls remain in their own section. The
app-wide rendering sidebar is hidden while this tab is open. `Plot Only` hides
the Origami workflow sidebar, `Full Screen` hides surrounding application
controls while keeping the view selectors, QC/display settings (including
digital-group ON/OFF), page controls, and plot toolbar visible. `Exit Full Screen`
or Escape restores the normal layout. `Open Plot Tab` opens a snapshot in a new
tab with its own navigation toolbar. Reconstruction, design inspections, density
RMSE rankings, drift plots, the image queue, subplot settings, and interactive
controls open as tabs in the main notebook. Simple notifications, warnings,
and confirmation questions (including save prompts) use native popups. **All tabs** lets you switch views when
the tab strip fills up. Use **Close tab** to dismiss a view; closing Reconstruction
also closes its dependent inspection/ranking tabs. Multiple inspected sections
can remain open for comparison. Save/load tabs retain their close protection
until the operation finishes. File pickers continue to use the system dialog.
Hover compact controls for setting help, or use each
stage's reset button to restore its defaults. CSV and paged-gallery PDF exports
are available at the bottom of the Overlay stage after an overlay is built.

1. Click `Load Source Data` to display the selected corrected or linked points,
   optionally restricted to the rectangular ROI selected on a map. This preview
   uses the same Picasso renderer and the current map `Render pixel`, `Render
   blur`, `Min blur`, and density-limit settings, so corrected localizations
   have the same visual appearance as the Corrected Map.
2. Click `Identify Origami`. The app bins the coordinates onto a coarse spatial
   grid, smooths the density by one bin, ignores bins below `Min density
   contrast`, and connects nearby supported bins into candidate regions. This
   stage does not require density in the center of an object. With a custom
   template, bins along a hollow or sparse shape are joined across the configured
   docking-site pitch, allowing the arms of an L to form one candidate without
   filling its empty interior. It then
   renders each candidate into a small fixed-size image and aligns those images
   independently to a synthetic image of the configured rows, columns, and x/y
   spacing using a multi-hypothesis rotation search plus bounded linear FFT
   translation correlation. Polar-correlation peaks and a broad principal-axis
   neighborhood are retained; translation is optimized for every hypothesis,
   and translation is refined to subpixel precision without circular image
   wraparound. For sparse origami, each pose is ranked using its strongest
   independently supported sites, with full-template correlation used only as
   a tie-breaker. Identification then measures localization-density
   enrichment inside disks around the expected sites relative to the explicit
   negative space between those disks. It also compares a nonnegative sparse
   mixture of fixed grid-site peaks with one adaptively fitted shared site width
   against one broad elliptical-blob model using BIC as an informational QC
   statistic. BIC is evaluated on a
   fixed 2 nm physical scoring grid and uses independent resolution elements,
   so alignment-thumbnail resolution and oversampled neighboring pixels do not
   exaggerate the result. It measures every pairwise distance between supported-site
   centroids and rejects candidates whose largest spacing error exceeds the
   configured limit. Sparse site prominence, row/column coverage, and site spacing
   classify each candidate without using other
   candidates in the ROI. No docking-site
   clustering is performed during identification. Only points inside the aligned grid-sized footprint plus
   `Image margin` are retained. The progress bar advances through density-map
   preparation, per-candidate thumbnail rendering, each candidate in every
   alignment pass, fitted-pose application, site-gap measurement, and the
   per-candidate prominence, spacing, and ΔBIC QC calculations. Change the identification
   settings and click `Identify Origami` repeatedly until the boxes look right.
   If none pass, the plot and status bar report the minimum, median, and maximum
   region point counts so the limits can be chosen from the actual data.

`Pick bin` affects only the fast coarse candidate search. `Alignment pixel`
controls the candidate-image sampling, but each thumbnail is capped at 128 by 128
pixels; the app automatically coarsens the requested pixel size for a larger
footprint. This bounds memory and FFT work per candidate, making thousands of
origamis practical. `Alignment passes` defaults to 3. A later pass estimates
and corrects residual rotation against the same fixed theoretical template;
additional passes increase runtime linearly.

The first alignment pass keeps several separated translation peaks for every
rotation rather than trusting only the strongest whole-image match. It also
retains coarse hypotheses across the complete 180-degree rotational range for
the symmetric synthetic grid and the full 360-degree range for a custom image,
so an asymmetric template preserves its directional orientation and a nearby
object cannot remove the target orientation from consideration. Each hypothesis
is then rigidly refined from grid-supported site centroids only.
Pose selection rewards distributed supported sites, precise centroids, and a
high inlier fraction; unrelated localizations do not participate in the rigid
refit and are cropped after the winning pose is chosen.

The `Alignment template` control can replace the simulated full-grid image with
a custom barcode raster. Choose `Custom image`, then load a PNG, TIFF, or JPEG.
Templates must use bright pixels for expected localization signal and a dark
background; grayscale is preferred, while RGB/RGBA files are converted to
luminance and transparency is respected. Templates exported by Picklist
Generator embed their x/y nanometres-per-pixel calibration in the PNG and write
the same geometry to a same-name JSON sidecar. Loading one automatically restores
its rows, columns, site spacing, margin, and pixel calibration. The current
Picklist Generator defaults use uniform 10.909 nm column and 5.714 nm row
spacing, giving a 120 × 40 nm span between the outer site centers; the image
margin is blank physical padding around those sites. For older images,
set `Template pixel x / y (nm)` manually. Raster top remains physical top after
loading. Calibrated Picklist Generator images are additionally reflected across
the y-axis (left–right, `x → −x`) to reconcile column numbering: template
columns `c1, c2, …, c12` correspond to PAINT R1 replacements `12, 11, …, 1`.
This reverses columns while preserving row identity; the raster-to-y-up
conversion is a separate coordinate conversion.
The same reflection applies to fiducials, digital-group site columns, evidence
sites, and nonuniform column offsets; bit names and ON/OFF states stay the same.
Uncalibrated custom images retain their left–right orientation.
After updating from the earlier convention, reload the detection template,
Step 3 digital-group JSON, and classification templates, then rerun from Step 1.
Avoid
labels, scale bars, and unrelated decorations because every
visible feature participates in correlation. Image resolution is not itself a
physical calibration. Custom
templates use extra thumbnail canvas so off-center signal, including an L whose
localization median lies near its elbow, is not cropped before pose fitting.

After **Load Source Data**, Classification switches to **2 Identify**. The
**Run Step 1 · Inspect Candidates** button is at the top of **1 · Coarse candidate
detection**; the detection settings are directly below it. If the sidebar is
hidden in Plot Only mode, use **Show Controls** to restore it.

The Identify workflow has five ordered checkpoints. Step 1 contains all detection inputs:
load a calibrated shared fiducial image with **Load Detection Template**, review
the displayed calibration, and set the bin size, density threshold, recovery
distance, and minimum point count. **Run Step 1** detects bounded candidates from
the fiducials and opens their density/component map. **Clear Template · Use
Density Detection** selects the connected-bin fallback and enables Signal gap.
Changing the template or detection settings requires rerunning Step 1. Each connected active-bin cluster
(the blue outline) belongs to at most one candidate. Template-guided detection
can group disconnected fiducials into one candidate, but cannot split or reuse
a connected cluster for several fits. It retains the whole cluster as the
alignment input, including signal outside the initial template proposal.
Step 2 reuses the template selected in Step 1, fits it once per candidate, locks rotation and translation, and displays every fitted pose.
Image-template fits always require independent fiducial support at both ends:
the template is split at the midpoint of its widest axis, and at least half
the marks in each half (rounded up) must meet **Pose min locs / site** within
**Pose site radius**. Each localization contributes to only its nearest mark.
This requirement remains active when correlation and optional corner gates are off.
Fiducial scoring also remains active when later site-measurement gates are disabled.
Interior refinement is discarded if it loses established fiducial support or
increases any supported mark's residual by more than 0.25 nm. Residuals use the
closest required number of localizations, so excess brightness does not add weight.

After rerunning Step 2, select a candidate and choose **Alignment stages** in
the panel selector. It shows the initial fit, fiducial refinement, whole-lattice
refinement, lattice-centroid refinement, and final fit on matching source-coordinate
axes. Each panel reports supported/required marks at both ends and whether the
proposed adjustment was retained or discarded. Older results require rerunning
Step 2 to populate this history.

**Max overlap (%)** in Step 2 sets the permitted intersection as a percentage
of the smaller active footprint. It defaults to **0%** (reject any overlap);
100% allows all overlaps. Both fits are rejected above the threshold, even if
their individual correlations pass. The
check uses the rotated rectangles and excludes image margins. Rejections remain
in effect during classification and are labeled as overlapping footprints.
This detects overlap between recovered fits; a superposition represented by only
one recovered candidate can still escape this check. Rerun Step 2 and subsequent
steps to apply the overlap check to previously fitted candidates. Step 3
loads one standalone Picklist Generator logical-bit JSON, measures physical sites
on the locked candidates, and converts their evidence into the shared digital
pixel groups. Step 4 loads two or more classification template images; their JSON
metadata supplies each class's active-bit combination, while the separately
loaded Step 3 schema supplies the common group definitions. It then applies the
acceptance gates and fits every digital outcome without repeating pose fitting.
The alignment image, group JSON, and class templates must use compatible physical
grid dimensions. The alignment pattern may also be one of the classes. Step 5
optionally applies the validated workflow to distributed tiles or the whole image.
Each of the five steps has its own persistent progress bar and status line. Only
the active step advances; completed steps remain at 100% so cached workflow state
is visible while later steps run.

The minimum-point cutoff is displayed in Steps 1 and 4; both controls edit the
same value. Step 2 similarly displays the site radius, localizations-per-site
floor, and supported-site count used by its sparse-pose selection. Those controls
are synchronized with their later-step copies. A Step 1 candidate map is reused while
its pick-bin, density, connection-distance, minimum-point, source, and point-count signature is
unchanged. The original `Identify Origami` action remains a one-click shortcut
through classification after all three inputs have been loaded.
Logical-bit templates retain their physical lattice only for registration and
measurement. The Picklist Generator now starts without predefined groups: the
user selects and names arbitrary digital-bit and alignment-only site groups.
The metadata format supports any grid dimensions, bit names, physical-site
groups, evidence-site subsets, and alignment-only groups. Its colored PNG is
converted to equal-intensity grayscale for alignment, so display color cannot
bias a group. Every logical bit contributes
once regardless of its physical size, and a missing extension changes only a
fraction of one bit. The logical on/off likelihood determines the winning
template. Older templates without logical metadata use the lightweight
physical-cell agreement score. Adaptive bright/dark agreement remains available
as a diagnostic and optional gate, but logical templates do not repeat
physical-cell separation after their bit probabilities have been computed.
Image correlation remains a secondary pose/quality measurement. A footprint-scaled
non-maximum-suppression pass then removes weaker nearby fits when one physical
origami was split into multiple coarse candidates. During one multi-template run,
all templates reuse spatial candidates, thumbnails, polar transforms, and
principal-axis measurements. Connected components below the configured minimum
point count are discarded before thumbnail rendering because footprint fitting
can only remove points; they therefore cannot become valid candidates.
Display-only grid-vs-blob ΔBIC fitting is deferred in this
mode because it does not affect acceptance or classification. The per-template
probabilities shown for decisions are normalized only over fits that passed all
gates; diagnostics retain separate raw pre-gate probabilities. `Origami type counts`
plots the assigned count for every template plus an unclassified count. Full
template names wrap beneath the bars, with at most 12 types per page (fewer in
narrow plots). Use the arrows, page number and **Go**, or **First page** below
the plot to navigate. Pages retain the custom x-axis order and share the same
count scale; the title reports totals across all types. The
`Classification view` selector switches the identification overview to one
template at a time; building the fast overlay from that selection produces its
own aligned-density, gallery, site-assignment, and occupancy views. Completed
per-template overlays are cached while switching between classified types. To
count the complete image rather than the selected ROI, disable the source ROI
option before loading Origami source data.

Select **All templates** under Classification and **Aligned density** under View
to compare classifications in a labeled grid, with up to four panels per row.
Each panel shows the template name, assigned count, and mean density per origami
with its own color scale. Display overlay toggles apply to each panel using that
template's group definitions. Uncheck **Show legends** in the display controls
to hide legends without hiding overlays or color scales. This preference is saved
with the analysis and also applies to other Classification plots.
Choose **Overlay colormap** in the display controls to use any registered Matplotlib
colormap (including reversed `_r` palettes) for aligned density, site heatmaps,
density galleries, and selected-origami density detail. **Default** keeps each
plot’s original palette. The selection is saved with the analysis.
Enable **White digital pixels** to show digital-pixel masks in white and alignment
fiducials in a separate color on aligned overlays and galleries. This enables the
bright and alignment overlays. Use **Fiducial color…** to choose the fiducial color
(cyan by default). Density retains the selected colormap and ON/OFF diagnostic
colors remain unchanged. Both preferences are saved with the analysis.
For **Individual origami gallery**, use **Origami per panel** beside the plot to
show 1, 4, 9, 16, 25, 64, 100, or 256 origami. **Gallery resolution** offers
1× (the original resolution), 2×, and 4× as many pixels per side. Higher
resolution preserves the physical field of view and blur, uses more memory,
and also applies to gallery PDF exports. Both settings are saved with the analysis.
Panels follow the type-count x-axis order; empty
classifications show “No assigned origami”. Missing overlays build one at a time
from saved aligned localizations, including in loaded analysis sessions.

Choose **Open vs closed** for a stacked percentage bar per bit scheme. Templates
ending in `_open` and `_closed` are paired by their shared prefix, for example
`bit1_open` and `bit1_closed`. Matching ignores case and differences between spaces,
hyphens, and underscores. `_on` also means open; `_off` and `_close` mean closed,
so `bit2_open` pairs with `bit2_off`. Alias use is noted in the plot and status.
Multiple templates for the same scheme/state contribute their combined counts.
Each percentage uses that pair's assigned counts:
open / (open + closed) and closed / (open + closed). The total sample count appears
above each bar. Unclassified particles, unrecognized suffixes, and schemes
without both states are excluded. Pairs with zero assignments show “no data”.
**Type-count x-axis order…** also controls scheme order, using the first occurrence
of either state. The view works with loaded analysis sessions.

With a custom image, that raster drives rotation, translation, and the reported
correlation, including dark barcode locations as negative-space evidence. Each
separate bright component in the image also defines a theoretical docking site
for localization counts, prominence, detected-site assignment, coverage, and
spacing checks. The configured rows, columns, spacing, and margin define the
physical scale and outer crop rather than adding unmarked sites to the overlay.
Keep the correlation gate enabled to reject candidates that do not resemble the
uploaded barcode. The Template and Overlay panels in the individual match
inspector display the exact resampled raster and extracted sites used for scoring.

`Correlation threshold` is the normalized image similarity to the complete
synthetic grid template and defaults to `0.30`. `Use correlation acceptance
gate` is enabled by default, so candidates below that value are rejected.
Correlation remains visible as a QC metric and the gate can be disabled when
full-grid similarity should not affect acceptance. `Site mask radius` defines
positive disks around theoretical sites.
Each site is supported when it has at least `Min locs / site` and exceeds `Min
site prominence`. Starting at the expected grid location, the algorithm finds a
nearby local maximum in a Gaussian-smoothed localization-density estimate. Site
prominence is the fractional density drop from that peak to the high-density end
of a surrounding boundary. A dim but isolated peak can therefore pass even when
other sites are much brighter, while a shoulder or arbitrary grid location in a
smooth broad blob has low prominence. The localization-count floor remains an
independent safeguard against interpreting one-point fluctuations as sites.
The default gate
requires at least five supported sites spanning two rows and two columns; the
other seven sites may be empty without reducing that support score. `Max
spacing error` defaults to `8 nm` and requires every pair of supported-site
centroids to retain its corresponding theoretical grid distance within that
tolerance. This checks grid geometry without treating unoccupied sites as
failures. Site-gap contrast is calculated as an informational comparison of
localizations inside the site disks with those in the intervening space. It is
not an acceptance gate because broad but distinguishable sites can place valid
signal outside those disks. Grid-vs-blob ΔBIC is displayed for QC only because
its strength depends on localization count and on how closely sites follow its
shared-width Gaussian model. Site prominence, grid coverage, spacing, and the
optional correlation gate determine acceptance instead. The
preview shows one canonical set of hollow docking-site markers for custom
templates and rectangular crop boundaries for simulated grids. The custom
raster's Gaussian contours are not drawn a second time over those sites.
Labels report correlation, supported-site
count, site-gap contrast, ΔBIC, rotation, and point count. In the
overview, every rejected candidate also receives a bold red `FAIL:` line that
lists each missed gate and its threshold; disabled gates are omitted. In the
identified-template view, click a footprint to inspect its exact correlation
contributions plus lime supported sites, gray unsupported sites, and amber
penalized negative-space regions. The theoretical grid overlay is the only
identification overlay enabled by default and can still be toggled with `Show
theoretical overlay`. Detected sites and text statistics start disabled. A
rejected fit remains visible in Step 2–3 inspection previews when overlays are
enabled, including digital-group ON/OFF and expected dark space. A notice
distinguishes these from accepted fits; enable `Show text statistics` for
individual failure reasons. Final classification views still hide rejected
fits unless diagnostic text or corner support is enabled. A
separate `Show detected sites overlay` control draws filled lime markers only at grid
locations that pass both `Min locs / site` and `Min site prominence` for that
individual origami. Filled markers are placed at the measured assigned-site
centroids rather than at the ideal coordinates; thin lime segments connect them
to their hollow theoretical grid targets. `Show site decision labels` adds the
assigned-localization count and peak-prominence value at every expected site.
Passing sites are lime; orange means too few assigned localizations, magenta
means insufficient prominence, and red means both tests failed. Each failed
label includes the measured value and active threshold. On crowded overviews,
failed sites remain marked with colored crosses and the text appears after
zooming to 12 or fewer candidate footprints. It can be displayed with or without
the hollow full-grid overlay. `Show prominence sampling` exposes the exact
measurement geometry: cyan diamonds mark the locally selected density peaks,
dashed cyan rings show the 32-point boundary used for comparison, and magenta
squares mark the boundary samples nearest the 90th-percentile reference. The
magenta line connects each selected peak to that reference sample. Because this
overlay is detailed, it appears only when 12 or fewer candidates are visible.
Per-site counts, prominence geometry, decisions, and measured centroids are
cached in the identification result; toggling these displays does not recompute
the KDE measurements on the GUI thread.
Left/Right arrow keys and the bottom
arrow buttons navigate ROI-sized validation/inspection windows rather than
individual template matches; previously inspected windows are retained for
backward navigation. `Validation ROI` returns to the original validated window.
The same ROI navigation is available in `Coarse identification density`, where
each window displays its own cached picker density and labeled candidate footprints.
Zooming or panning either the loaded-source preview or the identified-template
view rerenders the visible density from the exact filtered or linked source
localizations. Its sampling follows
the displayed viewport down to 1 nm/pixel, while the cached fitted footprints
and theoretical-site overlays are redrawn over the new image. Every viewport
render also recalculates its display-density limits from the populated pixels,
so zoomed regions do not retain the full-ROI contrast range. The Origami toolbar
Home button restores the original validation/inspection extent and immediately
rerenders that complete viewport rather than stretching the last zoom tile.
Loading source data likewise rerenders once the Classification tab is visible, so its
initial resolution is based on the Origami canvas rather than the map tab where
the ROI was selected.
The plot toolbar's Home, Back, and Forward actions trigger the same rerender
after restoring their saved viewport.
`Show text statistics` independently hides or displays the candidate ID, point
count, fitted angle, and correlation annotation beside every visible footprint,
regardless of how many candidates are present in the ROI window.
Rejected candidates are included so their failure can be inspected rather than
hidden. `Show theoretical
overlay` draws the expected docking-site grid at every fitted candidate pose in
the overview and can be toggled without rerunning identification.
3. Click `Build Fast Overlay (no G5M)` to reuse the cached image-aligned
   coordinates. No rectangle refit or rotational search is repeated. The fast
   overlay reuses identification's `Site mask radius`, `Min locs / site`, and
   `Min site prominence`: only supported sites are occupied, and points
   are assigned to their nearest supported expected site. A lone background
   localization can therefore no longer create an occupied site.
   Optionally click `Refine Current Overlay with G5M` afterward to replace those
   direct assignments with per-origami Picasso G5M components. Because a
   rectangular grid has an unavoidable 180°
   ambiguity, every physical origami contributes both its selected pose and its
   180° counterpart at half weight. This makes density, mean counts, occupancy,
   completeness, galleries, and CSV statistics invariant to arbitrary 180°
   choices without doubling the reported origami count. Per-site occupancy
   weights are therefore `0`, `0.5`, or `1` for an individual origami.
4. Choose a result from the `View` menu above the plot. Cached results redraw
   immediately without a separate render button. The viewer displays one
   selected result at a time. After identification, `View Coarse
   Density Map` (also available as `Coarse identification density` in the Plot menu)
   shows labeled candidate footprints on a brightness-scaled density overview.
   Click a footprint or its C-number to inspect that candidate's localizations
   and coarse fiducial template in the right panel; yellow marks the selection.
   These are Step 1 candidates, pending Step 2 alignment. `Show density threshold`
   optionally adds the cyan threshold contours and is off by default. Older saved
   results without coarse poses show localization bounds instead. The other choices include the cached identification with a dynamically rerendered template-match density preview,
   preview, paged individual aligned origamis, per-origami site assignments,
   a selected-origami detail view, aligned density, integrated density per site, mean site counts,
   or site occupancy. `Integrated density per site`
   sums the displayed, blurred aligned-density pixels within `Site radius` of
   every expected position. It includes unmatched source points and provides a
   direct diagnostic for distinguishing spatial broadening from G5M assignment
   effects. The individual-origami gallery labels every accepted origami
   with the same ID used by the CSV export and its source-point count. Each
   gallery tile is brightness-normalized independently so lower-count origamis
   remain visible. Both individual gallery views show only the single cached
   orientation used for that origami's assignment, making their tiles directly
   comparable. Equal-weight 0°/180° duplication is applied only to population
   density and statistics. Switching between `Identified origami template matches` and the
   overlay/statistics choices only redraws cached results; it does not rerun
   identification, image alignment, G5M, or alignment.

To compare an averaged origami against its programmed design, use **Load Image
Manifest…** beside the Classification tab's Save/Load Analysis controls, then
choose **Aligned density**. The measured density appears on the left and the
simulated aligned density on the right, with linked coordinates and zoom. The
simulation sums unit-integral Gaussian spots using the same kernel as the
picklist generator's RGB Image preview. Canvas signal is weighted by programmed
replacement fraction; barcode and permanent fiducial sites contribute their
ON/OFF states. Both panels use the same pixel grid and colormap. The simulated
colorbar reports relative signal per nm²; the measured colorbar retains mean
localization counts per bin, with separate intensity scales for shape comparison.
**Simulated FWHM (nm)** uses `manifest` by default: the manifest's Gaussian width,
or 7.5 nm when absent. Enter a positive width and press Enter to redraw only the
comparison; this display setting is included in saved analyses. Gaussian tails
are cropped at the viewport, without wrapping or edge renormalization. This is
the ideal spot model, without added photon noise or residual rigid-alignment
errors. It follows the saved template's mirrors,
calibrated spacing and central gap, and applies 0°/180° averaging when the measured
overlay does. A mismatched or missing barcode design is identified explicitly.
**All templates** displays six comparison pairs per page, using the existing
page arrows and Go control. **Clear manifest** returns to density-only plots.
The manifest is embedded in **Save Analysis…**, restored on reopen, and reused
when opening Reconstruction, including reconstruction-only analysis loading.
Picklist CSVs and the original image file are not required for these comparisons.

Use **Barcode order** in the Classification display controls to choose
**ON-bit distance (closest first)** or **ON-bit count, then distance**. These sort
the type-count chart, Classification selector, and all-template aligned-density
gallery. Distance is the mean pairwise separation in nm between the physical
centers of ON logical bits (each bit counts once); canvas sites and permanent
fiducials are excluded. The count-first option compares compactness within each
ON-bit count. Labels show the count and spacing. Patterns with fewer than two ON
bits show `spacing N/A` and follow measurable patterns in closest-first order;
missing geometry follows those, with Unclassified last. Geometry comes from the
saved template, or from the loaded image manifest when template metadata is
absent. This changes only display order, and is retained in saved analyses.
**Manual / export order** restores the existing order; **Type-count x-axis
order…** lets you rearrange it manually.

Use **Classification sort** below the View and Classification selectors to order
the template dropdown and **Origami type counts** histogram by **Design**, **Code**, **Accepted**, **Color**, **X shift**,
**Y shift**, or **Digital pixels ON**. Check **Descending** to reverse the order; Accepted defaults to
highest first. Color and shifts use current reconstruction mappings, saved
mappings, or the loaded image manifest. Missing values stay last, **All templates**
stays first, and **Unclassified** stays last. Sorting preserves the selected
template and its data. Changing the field or direction redraws the histogram
and returns it to the first page. Choose **Barcode order** to follow the shared barcode
display order described above. The sort choice and direction are saved with the analysis.
**Digital pixels ON** counts ON logical barcode pixels, excluding permanent
fiducials, and is also available in Reconstruction's **Sort by** menu. It defaults
to fewest first; **Descending** puts the most ON pixels first. Unknown counts stay last.

For an overview of all barcode counts, enable **All types on one page** in the
Classification display controls while viewing **Origami type counts**. Every
type and Unclassified appears together, following the selected barcode order.
Large sets use spaced labels; zoom in with the plot toolbar to reveal individual
labels and counts. Point at a bar to read its full name, count, and probability
sum in the toolbar. Disable the option to return to paged counts. The choice is
included in saved analyses.

For large populations, the individual and site-assignment galleries render only
the current page (64 origamis by default) instead of allocating one enormous
mosaic. Page sizes of 25, 64, 100, and 256 are available. Galleries can be
sorted by source position, localization count, alignment RMS, grid match, or
occupied-site count and filtered by minimum grid-match percentage and maximum
alignment RMS. `QC sample` deterministically selects representative values
across all of those quality distributions. Click a tile for a full-resolution
single-origami detail view, then use `Back to Gallery` to return.
`Export Paged Gallery PDF` writes the current gallery type, sort, and quality
selection one page at a time, avoiding a full-population mosaic in memory.

Gallery filtering never changes population statistics or CSV exports. Aligned
density uses all accepted origamis with bounded-memory chunked accumulation and
is cached for reuse by `Integrated density per site`. Mean counts, occupancy,
and completeness likewise use the complete accepted population. On the
identified-footprint preview, at most 500 visible outlines are drawn at once;
zooming or panning dynamically replaces them with footprints in the current
view. Text labels follow the `Show text statistics` checkbox without an
additional candidate-count cutoff.

Changing the source, active histogram filters, or ROI does not silently replace
the displayed points; click `Load Source Data` again to refresh them.

For a 3-by-4 design, set rows to `3`, columns to `4`, and enter the actual
x/y docking-site spacing. `Pick bin size` controls the coarse detection grid.
`Connect distance` controls how far to recover localizations around bright bins.
With a calibrated **shared alignment template** loaded in Step 1, detection searches
for the template's bright fiducials at different positions and rotations. Each
connected coarse cluster can contribute to only one candidate. Interior darkness is neutral, so full and
empty-center origami use the same detection geometry. Nearby objects are not
joined by a chain of bright bins. The coarse search requires support near at
least 70% of the fiducial sites; later alignment and classification still apply.
Load the shared fiducial template and rerun Step 1 after changing it.

Without a shared alignment template, `Signal gap` joins connected bright bins
before the minimum candidate-point filter. Large values can merge neighboring
origami, so this fallback is unsuitable when inter-object gaps are smaller than
an empty interior. Both distance controls default to 20 nm. `Signal gap` is
ignored by shared-fiducial detection. Both detection modes apply to Step 1,
shared multi-template candidates, and tiled analysis, and retain the minimum
density and total candidate-point limits. During overlay,
Picasso G5M is run separately on every accepted origami. This is Picasso's
Gaussian Mixture Modeling with Modifications for Molecular Mapping method; the
installed Picasso package does not contain a separate algorithm named D5M.
G5M searches the number of Gaussian components using BIC, initializes with
KMeans++, enforces component-resolution and minimum-localization checks, and
constrains component widths with `G5M sigma min/max`. `G5M min locs` is the
minimum number of localizations per retained component. `G5M BIC patience` is
the number of consecutive component counts without improvement before the
search stops. `Site match radius` is the maximum distance from a fitted G5M
component center to an expected grid position. A site is occupied only when a
matched G5M component is present. G5M assigns every localization to a retained
component rather than producing a DBSCAN-style noise class; components outside
the site-match radius are excluded from occupancy. Site counts are the numbers
of source points assigned to matched components.

The initial origami settings match the example corrected-localization workflow:
corrected localizations, selected ROI enabled, 5 nm pick bins, 20 nm connection
distance, 0.10 minimum density contrast, 100–1,000 points, a 3-by-4 grid with
20 nm x/y spacing, a 20 nm image margin, 7.5 nm site-mask radius, 1 nm
alignment pixels, three alignment passes, minimum
site prominence 0.10, three localizations per supported site, five supported sites
spanning at least two rows and two columns, and a 0.30
correlation threshold with its acceptance gate enabled. Supported-site spacing
must match the theoretical grid within 6 nm. Overlay refinement uses
1–8 nm G5M sigma bounds, 20
minimum localizations per G5M component, BIC patience 3, 7.5 nm site-match
radius, and mirrored picks disabled. This produces a 100 × 80 nm analysis
footprint for the default grid.

The Identify panel exposes the alignment image margin, requested alignment pixel
size, maximum alignment-image diagonal (128 pixels by default), and alignment
passes. The effective alignment pixel size is the larger of the requested value
and the footprint diagonal divided by the maximum alignment pixels; the plot
title reports that effective value. Increasing the maximum permits finer
alignment at the cost of memory and processing time.

`Min density contrast` is normalized from `0` to `1` using the same linear
automatic contrast convention used for map display (`1` is the bright end of
the scale). Only bins at or above this value seed origami identification. Raise
it to suppress sparse background bridges; lower it if dim real origamis vanish.
Enable `Show density threshold` to see this cutoff as cyan contours in the
identification preview. Original
coordinates near each dense object—not the binned coordinates—are retained for
alignment and site counting. The default is `0.10`; tune it for each dataset's
contrast.

All origamis accepted in the identification preview are included in the
overlay. Alignment RMS and grid-match fraction are reported as quality
diagnostics and exported to CSV; they do not silently discard visually approved
origamis. Cross-correlation establishes their shared rotation before any G5M
site model is evaluated.

Overlay rendering has dedicated controls and does not inherit the map's render
pixel setting. `Overlay pixel` requests the density-image pixel size,
`Overlay padding` extends the view beyond the expected outer docking sites, and
`Overlay blur sigma` applies Gaussian smoothing in nanometers. The display
range is derived from the configured grid plus padding, so distant background
points cannot make the overlay coarse. The plot title reports the actual x/y
pixel size, blur, and number of aligned points inside the displayed range. Site
statistics still use the aligned coordinates directly and are not changed by
these display settings. The defaults are 0.5 nm pixels, 20 nm padding, and a
1 nm Gaussian blur sigma.

`Export Site CSVs` creates one table with per-origami site counts and another
with site-level means, standard deviations, and occupancy fractions. Because a
symmetric grid has no intrinsic top-left marker, its absolute 180-degree
orientation is arbitrary. The template alignment keeps a shared missing-site
pattern consistent, but assigning that pattern to a physical corner requires a
fiducial or another asymmetric feature. Enable mirrored picks only if origamis
can genuinely appear face-up and face-down in the experiment.

### Corner support diagnostics

Enable **Show corner support diagnostics** in the Origami plot's **QC and display**
bar after fitting alignment. In the candidate overview, zoom to 12 or fewer
candidates to see the required corner marks and their exact counting circles.
Green marks pass and red marks fail. A label such as `C2: 2/3 FAIL` means two
localizations were counted where at least three are required. The overlay uses
saved fit settings and the same cropped aligned points as the acceptance test.
It also appears in the candidate-image and overlay panels of individual fit
inspection. Overview diagnostics reveal rejected candidates even when **Show
text statistics** is off; toggling diagnostics does not rerun fitting or change
acceptance. The All templates overview shows diagnostics for its displayed
assigned fits; select a template to inspect its rejected fits.

### Mirror all Origami templates

In **Origami → Identify → Step 1**, enable **Mirror all templates left–right**
when the template orientation is reflected relative to your localization image.
This global setting reflects the detection/alignment image, digital-pixel JSON
site groups, and all classification templates together, including asymmetric
column offsets and alignment marks. Group IDs, ON/OFF patterns, and brightness
factors remain attached to their groups. The default is off.

Rerun **Steps 1–4** after changing the setting. Existing results keep the
orientation used when they were computed; cached alignment and digital
measurements are not reused across different mirror settings. Tiled analysis
uses the orientation of its saved identification run. Original template files
are unchanged, and turning the option off restores their normal loaded
orientation. The separate **Allow mirrored orientations** overlay setting
continues to control orientation fitting.

### Per-group brightness calibration

Picklist Generator supports a positive `brightness_factor` on each entry in
`logical_bits`. In its group editor, set **Brightness factor**, click **Update
group**, then save the schema JSON. The default is `1`; older JSON files without
this field retain their previous behavior. The factor also travels in exported
PNG template metadata and JSON sidecars.

Step 3 computes `adjusted support = weighted localizations / (group positions ×
brightness_factor)`. A factor of `2` requires twice the usual signal, while
`0.2` permits one-fifth. For example, at a support floor of 3, their raw weighted
support floors per position are 6 and 0.6 respectively. The probability and
prominence checks still apply, using the adjusted evidence. Factors do not
change localization coordinates, site radius, or alignment requirements.

Load the updated JSON with **Load Digital Pixel Groups JSON…**, then rerun
Steps 3 and 4. The loaded Step 3 schema supplies the factors for classification
regardless of factors embedded in older classification templates. Inspection
statistics show adjusted support and the factor when it differs from 1; saved
group support and downstream QC use this same adjusted scale.

### Combine completed analyses for reconstruction

In Reconstruction, use **Add completed analyses…** under **Completed analyses
for one reconstruction** to select multiple `.paintanalysis` files. Each file
has its own **Use ON threshold** field: enter a positive number (fractions are
supported), or `saved` to keep that file's saved assignments. The table shows
the originally saved thresholds and accepted counts. Click **Apply file
thresholds**, review the shared color/code/placement mappings, then **Build
composite**. Remove a source and apply again to exclude it. **Use current
Classification** returns to the analysis loaded in Classification.

Files must have compatible definitions for templates with the same name.
The first file supplies the initial reconstruction settings and mappings;
review these if the files were saved with different mappings. Accepted origami
are pooled by template. Per-origami averaging and pooled fiducial normalization
use the combined population; bootstrap N draws N origami per template from that
population, not N from each file. Acquisition coordinates remain isolated, so
overlapping microscope coordinates in separate files do not mix their signal.
Threshold changes reuse the prepared coordinates and saved digital measurements
without repeating alignment. The original files and Classification are unchanged.

Reconstruction sessions and export reports retain the source paths and applied
thresholds. A saved `.paintrecon` can rebuild the pooled image without opening
the original files, but changing file thresholds requires the original
`.paintanalysis` files because rejected candidates are not in the compact
session. The global threshold and sweep controls are disabled for a file pool;
use each file's threshold field or open an individual file for a sweep.

### ON-threshold sweep with fixed alignment

Classification also provides **Aligned origami boundary filter — all designs**.
Check **Use full grid bounds** to automatically use the full template grid,
including image and barcode regions. Uncheck it to edit Left/Right X and
Bottom/Top Y manually in aligned nanometers. Automatic bounds are refreshed
when applying; the choice is saved with the filter. **Padding nm** expands all four sides. Enable the filter, set
**Max outside %**, and click **Apply boundary filter**. A candidate is excluded
when the fraction of its raw saved aligned localizations outside this rectangle
exceeds that percentage. Points exactly on the boundary count as inside; empty
or invalid crops fail. The cyan gallery outline shows the padded rectangle.
This uses the entire saved candidate crop, not the reconstructed image region;
localizations outside the saved crop are not available for this test.

Enable **Show boundary filter**, directly below **Show digital-group ON/OFF**,
to color gallery image borders green for boundary pass and red for boundary
fail. The display uses saved candidate IDs and the last applied boundary filter;
editing the filter fields does not change the colors until applied. Candidates
rejected only by the boundary filter remain in their assigned design galleries,
but do not contribute to accepted counts, aggregate densities, or reconstruction.
They are also available under **Unclassified**, where a green border means another
classification condition failed. No border is drawn when the
boundary filter has not been applied or is disabled.

Applying updates all designs at the current ON threshold without refitting.
Threshold changes and sweeps preserve this QC gate. Uncheck Enable and apply
again to restore the previous QC eligibility, without restoring candidates
rejected by other gates. Save Analysis preserves the boundary and measurements.
Build the reconstruction again to use the updated classifications; a separately
loaded reconstruction file must be refreshed from the updated analysis.

On loading a completed analysis, Classification restores the ON threshold from
the saved classification result parameters when all templates share one value.
These parameters take precedence over stale saved controls. Loading preserves
the saved assignments; changing the entry only reclassifies after **Apply ON
threshold** is clicked.

For one threshold without a sweep, enter a positive value (including fractions)
in **ON threshold**, beside **ON threshold sweep…** in the reconstruction tab,
and click **Apply threshold** or press Enter. The field initially shows the
loaded threshold (`mixed` if templates differ). Accepted counts update using
saved measurements; click **Build composite** to render the new assignments.
With the full analysis loaded, Classification is updated too. Standalone inputs
are updated locally; when measurements are missing, the app reads all candidate
measurements from the original `.paintanalysis` file. A compact `.paintrecon`
alone cannot recover candidates excluded at its original threshold.

After selecting a threshold, click **Apply threshold to Classification** in the
sweep tab. This replaces all candidate barcode assignments with that sweep row,
including previously unclassified candidates, while keeping alignment, measured
group counts, QC gates, duplicate exclusions, and tile-halo exclusions fixed.
The app switches to Classification; its template selector, type counts, digital
calls, audits, galleries, and lazily rebuilt aligned-density plots use the new
threshold. Fractional thresholds are preserved. If the sweep was opened through
a lightweight reconstruction load, the full completed analysis is loaded first
to provide the saved crops needed by these views. **Save Analysis** preserves the
updated classification; applying does not overwrite the original saved file.

Click **Sweep ON threshold…** below the Step 3 controls, or **ON threshold
sweep…** in Reconstruction. To reanalyze older data, use **Open completed
analysis…** in the sweep tab and select the saved **.paintanalysis** file. This
loads its saved candidate measurements and reconstruction coordinates without
rerunning detection or alignment. **Reconstruction settings / manifest…** opens
the reconstruction tab to load the corresponding image manifest and review
normalization, geometry, and mappings. You can also use results from the current
analysis after Steps 3–4. Enter a positive threshold range and **Step** (default **1**),
then click **Run sweep**. For example, **5 through 30**, **Step 3** evaluates
**5, 8, 11, 14, 17, 20, 23, 26, 29**. The upper limit is included only when reached
by the step. Fractional starts, ends, and steps are supported: **5 through 6**,
**Step 0.5** evaluates **5, 5.5, 6**. Decimal stepping avoids accumulated
floating-point endpoint drift. Images, codes, filenames, CSV/JSON exports, and RMSE rankings
use these selected thresholds. This produces one observed
code and assignment outcome per origami per threshold, including candidates
that were previously unclassified. The original analysis remains unchanged.
The sweep tab displays the **Original saved ON threshold** from the loaded
classification parameters, independently of the sweep range or selected result.
If templates used different thresholds, these are listed; missing saved values
are marked unavailable. Exports record the original threshold for each template
in `sweep.json`.

The sweep reads the saved brightness-adjusted localization support per group
position; it does not detect or align localizations again. Older files without
saved group counts can recover them once from saved aligned crops when their
group schema, site radius, and acceptance information are available. It recomputes
ON probabilities at every threshold, retains the saved prominence threshold,
and applies the same exact digital-code lookup. Unknown and ambiguous patterns
remain unclassified. Alignment, QC, existing duplicate exclusions, and tile-halo
exclusions are held fixed. Thus this is a decoding sensitivity experiment,
not a full rerun of Step 2 with its shared localization-support setting changed.
A threshold-dependent assignment is not a ground-truth barcode identification.

- **View threshold** updates the type-count histogram and any built image.
  The **Design counts** row provides **Previous**, **Next**, a page number,
  and **All types on one page**, enabled by default. It reports the visible design range and total.
  Uncheck it to browse pages of 12 designs. All-types mode includes every design, including zero counts,
  in both the histogram and heatmap. Dense views show fewer axis labels;
  hover over a histogram bar to read its design name and count in the plot toolbar.
  The vertical count scale stays fixed across thresholds for each page.
  **Sort designs by** offers Design, Code, Accepted, Digital pixels ON, Color,
  X shift, and Y shift, with a **Descending** toggle and **Original order** reset.
  Accepted sorts by counts at the selected ON threshold. Both the histogram and
  heatmap follow the same order before pagination; sorting does not change
  assignments, reconstructed images, or exported data. Missing metadata sorts last.
- **Counts across thresholds** shows a type-count heatmap and curves for assigned,
  unknown-code, ambiguous-code, and QC-rejected populations.
- **Origami codes** shows a selected candidate's code and outcome at every
  threshold; the bit order is displayed explicitly.
- **All threshold images** shows a scrollable contact sheet with the simulated
  reference and every threshold in numerical order. Built images show their
  RGB NRMSE; unbuilt thresholds are labeled. Green marks the lowest scored
  error, and blue marks the selected threshold. Choose the number of columns
  or leave it automatic; click a thumbnail to open that threshold's detailed
  comparison. Only visible thumbnail rows are loaded, keeping gallery memory
  bounded. The gallery uses the same display white point as the detailed views.
- **Measured display white point** defaults to log tail **2** (99th percentile).
  Enter 3 for 99.9%, 7 for 99.99999%, or `max` for the measured maximum.
  Each measured image uses its own percentile of the maximum RGB channel per
  pixel, including black pixels. The simulation comparison uses the selected
  measured image's point after total-RGB normalization. Lower values brighten.
  Pixels
  above that intensity are capped using one factor for all three channels, so
  RGB ratios are preserved apart from 8-bit rounding. Views report the fraction
  capped. **Apply display** updates all views immediately without rebuilding or
  changing raw signal, assignments, RMSE, or threshold ranking. Uncheck it for
  independent per-image maximum scaling; this is also the labeled fallback when
  the requested percentile lies in the black background. Exported previews reflect the selected display
  scale and record its settings; normalized float32 display densities are saved
  separately. The normal reconstruction tab has the same control below the
  orientation controls, with display settings recorded in the export report.
- **Reconstruction normalization for this sweep** provides mutually exclusive
  **Summed signal**, **Average signal per origami within each species**, and
  **Fiducial brightness** choices, plus bootstrap draws/seed, fiducial radius,
  and overlap normalization. Initial values come from the reconstruction tab
  (or the completed analysis opened here). Changes remain local to the sweep.
  **Copy from reconstruction** copies the current reconstruction preferences;
  **Apply normalization** rebuilds previously built images and their RGB NRMSE
  scores. Barcode decoding and counts do not need to be rerun.
- **Build selected image** and **Build all images** reconstruct Localization
  overlays using the reconstruction editor's mapping and geometry, and the
  sweep's own normalization and bootstrap controls. These settings are captured
  for each image batch.
  Changing the reconstruction mappings/settings or manifest invalidates the old
  images and scores on the next build. **Go to lowest NRMSE** detects such edits,
  rebuilds the previously built thresholds with the updated reference, then
  selects the lowest current score. Re-decoding the threshold range is not needed
  for reconstruction mapping changes. The source
  coordinates are screened and indexed once for the union of all sweep
  candidates. Fiducial reference ownership is reevaluated for each assignment.
  Fixed image-region and fiducial neighborhoods are also reused within the
  sweep, with a 128 MiB cache budget (including estimated entry overhead).
  When full, additional measurements are computed normally. Assignment-dependent
  overlap rejection, bootstrap weights, and normalization are always recomputed.
  The first image still reads/prepares the source and creates the simulated
  reference; keep the same sweep tab open to reuse this setup for later images.
  Closing the tab releases the measurement cache.
  Images are cached on disk, not retained as full density arrays in memory.
  Each threshold uses its own overall brightness scale shared across RGB.
  Progress above the plots shows thresholds processed, images ready/unavailable,
  the current ON threshold, elapsed time, and the current reconstruction or RMSE
  stage. The bar counts processed thresholds, not estimated time; the first
  image also prepares the shared source index and simulated reference. Cached
  images are reused, and cancellation retains completed images.
- **Plot area height (px)** sets the height of all sweep views, including
  **All threshold images**. Enter a positive whole number and click **Apply height**
  or press Enter; `auto` restores 700 pixels. The whole sweep page scrolls so
  controls cannot squeeze the plots into a thin strip. **Show plots** scrolls
  directly to the plots. Changing the height does not rebuild images or scores.
- **Full-image RGB RMSE** compares each measured reconstruction with a fixed
  simulation of the entire manifest. It displays measured/simulated images,
  an error map, and **RGB NRMSE versus ON threshold**. Click a point on the curve
  or use **Go to lowest NRMSE** to inspect the best of the scored thresholds.
  Explicit reconstruction barcode assignments select the simulated design even
  when a template's original name or bits refer to a different design. Physical
  alignment mirrors are restored before section placement, as in measured
  reconstruction. Histogram sorting changes neither image nor score.
  Set **Simulated FWHM (nm)** to a positive width and click **Apply FWHM** (or
  press Enter) to update simulations and RMSE for all previously built thresholds.
  **Use manifest** restores the manifest/default width. The field remains editable
  after builds; it is disabled only while an operation is running. Changing only
  this width reuses the source index and localization neighborhood cache, so the
  acquisition does not need to be read again. Unbuilt thresholds use the new
  width when built. Measured density is unaffected by the simulation width.
  Missing designs stay in the reference, including designs outside the measured
  canvas; they are never removed from the score as acceptance changes. The
  simulation assumes one ideal origami per design and uses programmed site
  fractions, section placement/orientation, smoothing, brightness multipliers,
  and (if enabled) simulated fiducial normalization. Synthetic section fills
  must be disabled for scoring measured signal.
- **Simulated FWHM (nm)** accepts a positive width or `manifest`. The width is
  fixed at the first image build; run a new sweep to change it. Scores use the
  numerical densities before RGB preview scaling or 8-bit quantization. Each
  full RGB image is normalized by its total signal across all pixels and all
  three colors. NRMSE is 100 × RMS(normalized measured − normalized simulated)
  / RMS(normalized simulated). This removes overall brightness but preserves
  color balance. The per-pixel error map uses the same denominator; its RMS is
  the overall NRMSE. Error maps share one scale across built thresholds. This
  is a linear signal comparison, not a perceptual color-distance metric.
- **Export sweep…** writes every candidate's code, assignment, and rejection
  reason, type counts, range/bit-order metadata, and all built PNG/NumPy images
  with reconstruction settings into a new export folder. **full_image_rmse.csv**
  includes RMSE/NRMSE, accepted counts, signal shares, and unavailable-score
  reasons. The simulated reference and error maps are exported too; settings
  retain the manifest, simulation width, and normalization definition. Cancelling an export
  leaves an explicit incomplete marker. Tab closure releases temporary images;
  export first to retain them.

When a completed **.paintanalysis** is opened through Reconstruction, the sweep
selectively loads all candidate poses and digital measurements, including
rejected candidates. It reads localization crops only if needed to recover
missing group counts; detection images are not loaded. Files missing both group
measurements and aligned crops, or the original acceptance information, cannot
support a faithful sweep and report what is missing.
A compact **.paintrecon** file alone does not contain the full rejected population;
open the completed analysis to sweep it. Classification result arrays are bounded
at 256 MiB; very large ranges request a smaller range. Cancellation and progress
updates are available during computation and image building.

### Exact digital-pixel classification

Step 4 matches the complete ON/OFF pattern measured in Step 3 to the classification
templates by digital-pixel ID. Candidates rejected by Step 2 alignment (including
its correlation, point-count, fiducial, corner, and overlap gates) are excluded
before lookup. They do not contribute to class counts, unclassified counts or
galleries, or digital-group audit denominators. Saved candidate IDs remain
available for alignment inspection, with an explicit excluded-alignment status.
Rerun Step 4 to update previously saved lookup results. ON uses the same probability, minimum support,
and minimum prominence thresholds as the displayed digital-group decisions.
Every expected ON and OFF pixel must match. A unique matching template receives
the object, subject to the existing fit-quality gates. Unknown patterns and
ambiguous patterns matching multiple eligible templates remain unclassified.
A single loaded template also requires an exact match; there is no closest-match
fallback. Missing or nonfinite measurements cannot establish a match.

Probability and cell-pattern-correlation acceptance controls apply only to legacy
image-only classification, not to digital-pixel lookup. Digital-pixel probabilities
still describe the ON/OFF measurement, rather than confidence in a nearest
classification. Rerun Step 4 to replace existing classifications with exact
lookup results. Rerun Step 3 first if you change digital-pixel detection thresholds.

To allow alignment fits with missing corners, uncheck **Require corner support**
in **Step 2 · Fit and Inspect**, then rerun Step 2 and subsequent steps. This
removes the corner requirement from both alignment and final acceptance. Other
fit criteria still apply. **Show corner support diagnostics** remains independent;
its labels say `gate off` when corner counts are only informational. The corner
requirement is disabled by default.

In Picklist Generator, choose the **Dark (alignment)** role to define expected
empty regions. Select physical lattice sites and set **Dark mask radius (nm)**;
the union of those circles is the negative-space mask. Dark groups are always
alignment constraints, not barcode bits, and are stored in the PNG metadata,
sidecar JSON, and reusable group JSON without adding bright spots to the raster.
They cannot occupy the same physical sites as bright groups.

Load the newly exported detection/alignment template in Step 1. Steps 1 and 2
find poses using bright fiducials. At the end of Step 2, the fitted pose must pass
a dark check: localization density in the union of dark masks divided by the
median density of supported bright sites must not exceed **Max dark / bright
(%)**. The initial default is 25%; this is a starting setting, not a calibrated
threshold for every dataset.

If the original pose passes, it is retained without a reversal search. If it
fails, Step 2 searches around a 180° flip, allowing ±10° rotation and ±10 nm in
each translation axis. This retry optimizes bright alignment only. The resulting
bright fit must then pass the dark check and existing bright-fit requirements.
If neither pose passes, the candidate is rejected; the original pose remains
visible for inspection. Darkness never steers the bright-fitting objective.
If the alignment template has no dark groups, explicit dark groups in the loaded
Digital Pixel Groups JSON are used instead. Templates without dark groups retain
bright-only alignment: spaces between digital pixels are no longer inferred.

Enable **Show theoretical overlay dark** to display the authored dark masks as blue
shading with diagonal hatching on fitted candidates, aligned densities, and gallery
tiles. **Alignment stages** shows the dark/bright ratio and threshold for the
original dark check and any reversed-pose check. Rerun **Steps 1–4** after changing dark groups, radius, or calibration.

The bright and dark overlays have separate display switches. After Step 2 both
are enabled by default; after Step 4 classification only bright is enabled.
These switches do not change alignment or classification.

After exact lookup, **Show theoretical overlay bright** also draws unclassified objects
as grey hollow site markers at their locked fitted poses. These markers represent
the measured ON digital groups plus alignment sites, rather than an arbitrarily
chosen classification template. They appear with text statistics off, in both
All templates and individual-template overviews. Grey × markers still mark the
unclassified centers. Overview drawing is limited to 500 visible unclassified
objects and refreshes when zooming or panning. Rerun Step 4 for previously computed
results to populate the saved overlay geometry.

Whole-image tiling, limited-tile analysis, and random ROI inspection use saved
ROI-file bounds rather than the original acquisition dimensions. Tile positions
retain the validation ROI's grid alignment and absolute coordinates. Whole-image
analysis clips partial edge tiles to the saved region; limited and random runs
use only fully fitting tiles. Older default-named ROI exports use the same
inferred bounds as their initial map view. Empty tiles inside the saved region
can still occur and are skipped.

### Classification QC audits

After Step 4, choose **Digital-group threshold audit** or **Unmatched-pattern
audit** in the View menu. These use the saved shared-candidate measurements;
changing controls alone does not change the audit. Rerun the relevant measurement
and classification steps to audit new thresholds.

- **Digital-group threshold audit** compares final ON fractions with the reference
  for the sample mixture (code3 at twice the concentration of other templates). It counts support, ON-score, and
  relative-prominence failures separately, including support-pass/prominence-fail
  cases. Failures can overlap. Invalid candidates are excluded from denominators.
- **Unmatched-pattern audit** shows the 20 most frequent unmatched bit patterns,
  their distance in differing groups to the nearest templates, and all nearest
  ties. The all-ON template comparison lists the groups whose absence would
  produce each other template's pattern. This tests possible full-template
  dropout; it does not establish the true origin of those candidates.
- **Export Classification Audits** saves a ZIP of CSVs: candidates and their saved
  assignments/QC measurements; per-candidate group evidence, thresholds and gate
  decisions; group summaries by cohort; distances to every template with missing
  and extra groups; all unmatched patterns; and all-ON dropout comparisons.
  `metadata.json` records group order and thresholds. Candidate IDs are one-based
  indices in the saved shared candidate list. Join tables by `candidate_id` for
  spatial or count-dependent QC using the exported coordinates and fit metrics.

Audits do not change assignments, infer truth from nearest patterns, or enforce
equal prevalence. The mixture expectation is only a reference. They require
consistent shared measurements across templates and cannot measure objects
missed during coarse detection; detection bias still needs independent labeled
or simulated controls. Support-only scores are diagnostic scores, not calibrated
class probabilities.

Choose **Unclassified** in the Classification selector to inspect candidates that
were not assigned to any template, including QC rejections and unmatched patterns.
The selection supports the footprint overview, individual galleries and details,
aligned density, site summaries, and digital-pixel spatial heatmap. It uses the
saved shared alignment and a separate display overlay; class assignments and counts
are unchanged. Reference sites in these plots are not a winning template. Only
unclassified footprints are shown, including when text statistics is enabled.

Expected plots use relative template concentrations **1:1:1:2:1:1** for
`align_fid`, `code1`, `code2`, `code3`, `code4`, and `full`. Template names
are matched without regard to case, spaces, underscores, or hyphens. Weights
are normalized over loaded templates. The group bias heatmap and threshold
audit recompute expected ON fractions from the template patterns; template-count
markers use the total assigned plus unclassified count as the denominator.
Audit metadata records the normalized fractions. These references do not alter
classification scores, gates, or assignments.

Classification galleries and aligned-density ON rates use the saved Step 3/4
measurements. They do not remeasure group calls on a separately adjusted gallery
pose. Classification overlays preserve the saved translation and orientation,
including during G5M site clustering. Individual detail views show the saved
candidate ID and classification/rejection reason; gallery text statistics also
show that reason. Missing or stale measurement mappings are labeled unavailable
rather than replaced by newly measured calls. Restart the app and rebuild older
classification overlays to remove their previous display-only translations.

### Investigating unclassified origami

After classification, choose **Unclassified** and open the individual gallery.
The **Unclassified investigation** section provides a **Gallery rejection group**
selector: exact-pattern QC rejections, correlation/overlap/point-limit subgroups,
unmatched patterns grouped by number of differing groups, ambiguous matches,
invalid measurements, and near-full candidates with one or two groups OFF.
These filters only change the displayed subset. Thumbnail captions include the
saved candidate ID and a short disposition; text statistics adds the full reason.

Click a thumbnail, then **Digital bit derivation** to see the original aligned
localizations, site measurement regions, saved group calls, support/score/prominence
values alongside their thresholds, groups missing from a full match, and other
failed QC gates. It does not reinterpret a nearest template as the true type.

Choose **Unclassified evidence distributions** from View to inspect continuous
support and prominence distributions. Red lines mark the saved thresholds.
Support uses a symmetric-log x axis to show small values and long tails together;
the linear region includes the support threshold. These distributions include
groups that are legitimately OFF, so below-threshold values alone do not prove
signal dropout.

For **Threshold sensitivity**, select support or prominence in the investigation
section, optionally enter comma-separated threshold values, and click **Run
threshold sweep**. Blank values produce nine automatic settings around the saved
threshold; the saved setting is always included. Each run varies only one digital
threshold, using the same measurements and fixed non-digital QC eligibility.
The plots show predicted class counts, recoveries, lost assignments, and switches
relative to the saved assignments. No settings or assignments are applied.

A sweep must reproduce the saved classification at its baseline before it runs.
If older results lack QC eligibility, rerun classification/whole-image analysis
as prompted. This also avoids presenting guesses about missing gate records.
**Export Classification Audits** includes review groups and, after a successful
sweep, `threshold_transitions.csv` (every candidate at every tested threshold)
and `threshold_counts.csv`. Join the transition table to `candidates.csv` by
`candidate_id` to locate individual changed candidates. Recoveries are proposed
assignments, not verified correct classifications; mixture ratios are not used
to optimize the sweep.

### Picklist template image orientation

New Picklist Generator exports display descending columns, matching PAINT R1.
Both PNG embedded calibration and the JSON sidecar record `image_mirrored_x`:
`true` means the horizontal reflection is already in the raster; `false` means
analysis must reflect it. Calibrated legacy files without this flag retain the
previous reflection behavior. Uncalibrated images are unchanged. Logical site
IDs and column offsets remain canonical C1..Cn in exported metadata and are
converted independently, so pre-mirroring the image does not move group labels
to different physical sites.

### Reconstruct an image from decoded origami

In **Origami → Identify**, open **6 · Reconstruct Composite Image…**. This uses
barcode classification to place the *measured image-side localizations* into
RGB channels. Barcode and image signal must be in the same loaded coordinate
system. Run the existing detection, alignment, digital-pixel measurement and
classification steps first; tiled classification results are also supported.

Use **Plot area height (px)** above the reconstruction plot to change its height.
Click **Apply height** or press Enter; `auto` restores 760 pixels. This applies
to every reconstruction view without rebuilding the image. The page scrolls,
and **Show plots** jumps directly to the plot.

1. Load calibrated barcode images with **Load Classification Templates…** in
   Step 4, or **Load barcode templates…** in the reconstruction window. The
   templates still need the usual calibration and digital-group metadata.
2. Assign each included template **Red**, **Green**, or **Blue**, and enter its
   **X shift (nm)** and **Y shift (nm)**. A separate settings file is optional.
   The template identifies the code; the editable code field can record its
   binary value or your own label. Duplicate nonempty codes are rejected.
   Use **Sort by → Design / Code / Accepted / Digital pixels ON / Color / X shift / Y shift** above
   the mapping table and **Descending** to reverse the order. Accepted defaults
   to highest first. Colors sort alphabetically; shifts sort numerically.
   Digital pixels ON counts ON logical barcode pixels, excluding permanent fiducials.
   Sorting preserves mapping edits and the current reconstruction.

   To reconstruct a bootstrap draw, enable **Bootstrap (sample with replacement)**
   next to **Average signal per origami within each species**, enter **Draws per template (N)** and a
   **Random seed**, then click **Build composite**. For N=250, a template with
   124 accepted origami and one with 34 each contribute 250 draws with replacement
   from their own accepted population. N can also be smaller than the real count.
   Templates with no accepted origami remain missing. When per-species averaging
   is enabled, each sampled template is divided by N; otherwise its sampled
   contributions are summed. **New draw + build** advances the seed and rebuilds.
   The same seed, candidate IDs, and template name reproduce the same draws,
   including after table sorting or reopening a saved reconstruction session.

   Sampling applies to localization overlays, binary occupancy, and Compare Both;
   both methods use the same draw in Compare Both. Whole origami are sampled after
   acceptance and physical overlap exclusion. Repeats use multiplicity weights,
   without copying localization arrays or mistaking repeated draws for overlapping
   physical origami. Settings and exports record N, seed, real accepted counts,
   unique sampled counts, original candidate IDs, and draw multiplicities.
   Binary occupancy retains the original per-origami matrices and exports their
   multiplicities; its ON/valid counts use those multiplicities. A single bootstrap
   draw does not provide a new independent-sample standard error, so that field is
   unavailable for bootstrap occupancy results. Increasing N does not create new
   experimental observations or correct missed/misclassified barcodes.

   Click inspection uses the same bootstrap draw when individual aligned crops
   are available. Compact sessions that retain only an averaged aligned preview
   can still build bootstrap reconstructions from saved poses and image-region
   coordinates, but cannot resample that average for full-template inspection;
   open the full analysis for that view. The inspector's **Original-data RMSE…**
   button continues to rank the original accepted populations.

   **Normalization** allows exactly one choice: **Summed signal**, **Average signal
   per origami within each species**, or **Fiducial brightness**. Bootstrap is a
   separate sampling option and can be combined with any one choice. Older saved
   settings with both normalization flags enabled reopen as **Fiducial brightness**,
   matching their previous effective behavior. For fiducial normalization, the divisor
   is the pooled localization count at permanent fiducials, divided by the number
   of physical fiducial sites. Thus the reconstructed signal is
   `sum(w_i * image_i) / (sum(w_i * sum_j fiducial_counts_ij) / K)`, where K is the
   number of permanent sites and w_i is the bootstrap multiplicity (or 1).
   This pools observations before division; it does not give an individual origami
   with a dim fiducial an unusually large weight. Brightness multipliers still
   apply after normalization.

   Reference sites come only from the image manifest's **always_on_sites**.
   **Fiducial radius (nm)** defaults to 3 nm. Localizations are assigned once to
   the nearest physical grid site and must lie within that radius of a permanent
   site. Barcode/image-site assignments and reference localizations shared by
   accepted origami are excluded. “Brightness” here means integrated localization
   count, not photon intensity; no background subtraction is performed. A zero
   pooled reference or missing site definitions produces an explicit error.
   The image-region inspector applies the measured references and the equivalent
   apertures in the simulation. It reports mean fiducial counts per site/origami;
   pattern NRMSE remains independent of overall gain, while RGB scores reflect
   the fiducial-normalized channel balance.

   Saving a reconstruction session with this option enabled stores the per-origami
   fiducial counts, site positions, and radius. Reopening can normalize and generate
   new bootstrap draws without rereading fiducial coordinates. Changing the saved
   radius, or enabling this option in an older image-region-only session, requires
   opening the original analysis in Reconstruction and saving a new session.
   Export reports retain the reference counts and actual divisors. In **Compare
   Both**, fiducial normalization applies to the localization overlay; binary
   occupancy remains ON/valid. Select Localization Overlay or Compare Both to use
   this option, rather than Binary Occupancy alone.

   Click a reconstructed image to inspect the designs assigned to that tile. A cyan cross
   marks the selected location. A new inspection tab shows that location's designs together
   (normally one red, one green, and one blue design).
   Its title uses the section's saved X/Y placement offsets, so different click
   positions within the same section have the same base title. Click coordinates
   remain in the tab's details. Selection uses the manifest's nominal tile size
   when available, so an enlarged extraction rectangle, blend margins, or smoothing
   tails do not add neighboring tiles. Without saved design geometry, selection
   uses the extraction rectangle without smoothing or blend margins. Genuinely
   overlapping nominal design tiles can still show more than three designs.
   Each design has a column in its assigned RGB color, with measured aligned
   density above and the manifest simulation below. The final column shows their
   combined RGB overlays. The inspector supports RGB channels,
   coverage, occupancy, and both image panels in Compare Both, including display
   rotations and mirrors. Turn off toolbar Pan or Zoom before clicking.

   All plots use the same physical coordinates; decoded section placements are
   not applied to this full-template comparison. Each row uses one brightness
   scale for the separate designs and combined overlay, preserving their relative
   strengths and assigned brightness multipliers. Measured and simulated rows
   use separate overall scales because their intensity units differ. Every plot
   shows the saved image-extraction rectangle in cyan, and each design's title
   includes its accepted count and image-region pattern NRMSE when available. Missing
   data is labeled. A horizontal scrollbar keeps larger groups readable without
   switching between individual and combined views.

   A localization-count histogram below each simulated design shows the spread
   across the individual origami contributing to its aligned density. **Histogram
   counts** switches between **Full aligned template** (within the plotted density
   bounds) and **Image region** (inside the cyan rectangle). Counts are raw events
   before smoothing, intensity/fiducial normalization, or 180° symmetrization;
   zero-localization observations are retained. The panels use common count bins
   and axis scales, and report the number of observations, mean, and median. The
   dashed line marks the mean. With bootstrap sampling, histogram heights count
   draw multiplicities and labels distinguish draws from unique sampled origami.
   Classification overlays use their actual contributing aligned point lists,
   including any additional overlay filtering. Scroll down to see the histograms.

   Histogram calculation reads individual saved aligned crops once and caches
   only count vectors; changing histogram area or simulation FWHM does not scan
   the source acquisition again. New reconstruction sessions retain these count
   vectors alongside the averaged density preview. Older sessions containing only
   an average cannot establish a distribution; open the full analysis, or resave
   from individual aligned data, when counts are marked unavailable.

   **Image-region RGB NRMSE** compares the combined linear RGB densities inside
   the cyan rectangle. Each RGB image is normalized by its total signal across
   all three channels together, preserving red:green:blue balance while removing
   overall brightness. The score uses the same NRMSE formula as the per-design
   comparison, averaged over spatial bins and all three channels. For example,
   a green design with the correct pattern but half the expected relative signal
   can have zero pattern error and nonzero RGB error. Both scores can exceed 100%.
   The inspector also shows measured and simulated integrated **signal shares**
   for R/G/B and their signed differences in percentage points. These describe
   signal balance, not perceptual color distance. RGB scores describe the full
   aligned image regions of the selected designs, not the clicked pixel or the
   entire placed reconstruction. Missing contributors or incomplete region
   coverage make the RGB score unavailable instead of silently scoring a partial
   comparison. Overlay plot titles retain the score and shares when saved.

   Adjust **Simulated FWHM (nm)** in the inspector and press Enter or **Apply**
   to update every simulated design, the simulated RGB overlay, and the
   image-region pattern/RGB NRMSE values and channel shares. Leaving the field
   also applies a valid width.
   **Use manifest** restores the saved Gaussian width (7.5 nm when absent).
   Measured densities are reused, and **Density RMSE…** opens with the applied
   width so the ranking matches the inspector's simulation.

   Matches identify the clicked design tile, not exact per-pixel intensity fractions.
   Gaussian occupancy views use the same nominal pixel cells as occupancy views.
   Synthetic fills
   and missing occupancy observations are labeled separately. Measured plots use
   cached classification overlays or accepted saved aligned crops without scanning
   source coordinates. Newly saved reconstruction sessions retain compact density
   previews when those crops are available. Older compact sessions that contain
   only poses cannot show full measured aligned density; open the full analysis
   for those plots. Simulated plots require a compatible image manifest.

   **Density RMSE…** (available in Classification, Reconstruction, and the click
   inspector) ranks all loaded designs by decreasing normalized RMSE. It defaults
   to **Image region**, the area inside the extraction rectangle; **Full aligned
   template** is optional. The simulation uses the measured density's exact bin
   grid and saved 180° symmetrization, with the manifest FWHM or the specified
   override. Both signals are normalized to unit integral within the scored area.
   RMSE is `sqrt(mean((measured_normalized - simulated_normalized)^2))`;
   NRMSE is `100 * RMSE / sqrt(mean(simulated_normalized^2))`. NRMSE measures
   pattern mismatch independently of total signal and may exceed 100%. No
   translations, rotations, background offsets, or widths are fitted.

   Select a ranked design to compare its normalized measurement, simulation, and
   signed residual with common axes. The table includes accepted-origami counts
   because sampling noise also affects error. Missing densities, zero signal,
   incompatible manifests, and rectangles outside the saved density bounds are
   listed as unavailable rather than scored as zero. **Export CSV…** saves the
   ranking, counts, score area, rectangle bounds, FWHM, bin sizes, symmetrization,
   and normalization definition. Evaluation reads saved aligned data one design
   at a time; it does not scan source localizations or retain all residual images.
3. Alternatively, load the Picklist Generator's `image_manifest.json` using
   **Load image encoding settings…**. This contains the codebook and geometry.
   Select the matching binary code for each template to prefill its color and
   physical shifts. The fields remain editable. Assignments are explicit so
   arbitrary logical-group names cannot silently change barcode bit order.
   Tile placement is included in the imported physical shifts. Save and reload
   assignments and rendering settings with **Save mappings… / Load mappings…**;
   mappings are matched to template names.
4. Check **Preview image region**. The rectangle uses the centered alignment
   frame: X points right and Y points up. Set its left X, top Y, width and height
   to enclose only the image side. Manual defaults propose the right half of
   the physical lattice. Encoding settings supply the standard 6 × 8 image-side
   geometry and clockwise display rotation; review these against the loaded
   template. The preview shows an accepted example when one is available.
5. **Build composite** transforms source localizations with each accepted
   origami's locked pose, extracts the image rectangle, converts Y to downward,
   and applies the decoded XY shift. Positive shifts move right/down. Extraction
   reads the source data, including signal outside the barcode classification
   crop. Only signal in the overlap extension near known barcode-group sites and
   alignment fiducials is attenuated using Gaussian marker exclusion; the normal
   image rectangle is unaffected. Source localizations inside multiple accepted
   image regions are excluded from every contribution to avoid double counting.
6. By default, signal is averaged over accepted origami *within each species*,
   including copies with no image-side localizations. Disable that option for
   summed signal. Set output pixel size, Gaussian smoothing sigma, and rotation
   as needed. RGB channels share one brightness reference. This is localization
   density, not calibrated molecular occupancy or a fit to the original image.
7. Inspect the RGB composite, individual channels, contribution counts and
   **Coverage**. Coverage counts observed species' extraction rectangles; it
   does not claim that every theoretical image site was measured. Missing
   loaded species and encoding codes with no observed species are recorded in
   the report. Exclude templates with the table checkboxes to inspect selected
   species separately. Unclassified and rejected origami never contribute.
8. **Export PNG + densities + report…** saves the displayed composite, a same-name
   NPZ containing unclipped floating-point RGB density, coverage and pixel size,
   and a JSON report containing all mappings, geometry, per-species counts and
   per-candidate image localization counts. The NPZ is in the final display
   orientation. The report retains the pre-rotation origin and clockwise
   rotation and display mirrors. Mapping or extraction edits require rebuilding before export.

The reconstruction window keeps its mapping configuration when closed within
one app session; save a mappings JSON to reuse it after restarting. Templates
without a mapping, incompatible encoding pitch, nonfinite shifts, and excessively
large output rasters produce actionable errors. Reconstruction runs in a worker
thread and does not alter the saved barcode classifications.

### Automatic 0° / 180° orientation check

Step 2 now has **Check 0° / 180° orientation**, enabled by default for custom
fiducial templates, and **Min 180° score gap**, initially `0.05`. Restart PAINT
and rerun **Steps 2, 3 and 4** to apply this to existing detections. Changing
these controls invalidates the alignment cache. Simulated grids retain their
existing alignment behavior.

After the initial pose search and refinement, the check independently fits the
saved orientation and its half-turn using the same uncropped candidate signal.
Both fits allow up to ±4° angular correction and a small translation (half the
site radius, bounded to 0.5–4 nm). The final decision uses a 0–1 fiducial contrast
score that averages:

- Support at all expected fiducial sites.
- Support at the fiducial sites that differ under a half-turn.
- Absence of signal at the half-turned counterparts of those distinguishing
  sites, where the reference fiducial pattern is dark.

Support is a Gaussian proximity score, capped using the configured minimum
localizations per site. Extra brightness at a common corner cannot outweigh a
missing distinguishing site simply by adding many more localizations. The score
is a geometric comparison, **not a calibrated probability**; expected dark
counterparts should not contain unrelated designed signal.

A half-turn is applied only when its score wins by more than the configured gap.
If the scores are too close, the pose is marked **orientation ambiguous** and
excluded from classification, even when its barcode would match a known class.
A perfectly symmetric fiducial is always ambiguous with this check enabled.
Lowering the gap accepts weaker orientation evidence; disabling the check
restores the previous behavior. Neither option recovers missing orientation
information.

Corrected angles, footprint corners, localization coordinates, alignment images
and correlations are updated together before barcode measurement. The result
summary and candidate inspection report corrections and ambiguity. Classification
audit exports include both refined fiducial scores, both raster correlations,
the score gap, and corrected/ambiguous flags, including tiled results. The paired
columns `0` and `180` refer to the pose **before** this final check. Raster
correlations are diagnostics; full-image brightness does not decide the winner.
The existing **180° orientation check** view remains a separate, read-only
comparison around the final saved pose.


### Mirror the fiducial vertically

**Mirror fiducial vertically (top ↔ bottom)** appears in both Step 1 (coarse
candidate detection) and Step 2 (fit alignment template). The two checkboxes
share one setting, off by default. Enable it when the experimental reference
needs a vertical reflection relative to the imported fiducial. It is a global
reference choice, not a per-origami mirror search; the 0°/180° check still runs
against the selected reference.

The setting flips the loaded fiducial raster and detection sites, along with
classification-template rasters, digital-group physical/evidence sites and
alignment-group sites. Column order is unchanged: C12 remains left and C1 right
for calibrated 12-column generator templates. Logical bit IDs and ON/OFF states
are preserved. Source localization coordinates and PNG/JSON files are unchanged.

After changing the setting, rerun **Steps 1–4**. Candidate and alignment caches
cannot reuse the previous reference orientation. Tiled runs use the same saved
setting. Composite reconstruction undoes this local vertical reflection before
applying decoded color/XY placement, and records it in the reconstruction report.


### Composite display orientation and mapping validation

Each barcode row has **Rotate CW (°)** (0, 90, 180, or 270), **Mirror ↔**
(left/right), and **Mirror ↕** (top/bottom). These transform only that barcode's
image section. The section rotates first, then mirrors in its rotated axes;
its transformed upper-left corner is placed at the row's XY shift. A 90° or
270° turn exchanges the section's width and height. Change these settings and
click **Build composite** to update the preview and exports. Saved mappings and
reports include the per-barcode settings; older mappings default to no section
rotation or mirroring. The table scrolls horizontally when needed.

Each barcode also has a **Brightness ×** multiplier: `1` keeps its contribution,
`0.5` halves it, `2` doubles it, and `0` removes its signal from the composite.
Use **Build composite** after editing. Multipliers apply after species averaging
and smoothing, before adding the sections together, including sections sharing
a color. PNG previews and exports use the weighted signal; NPZ density arrays
also contain weighted signal, while coverage and localization counts remain
unchanged. Mappings and reports record brightness; older mappings default to
`1`. RGB uses one shared maximum, so these controls adjust relative contributions;
scaling every section equally does not change the auto-scaled RGB image.

The **Whole image** controls include **Rotate left 90°**, **Rotate right 90°**,
**Mirror left ↔ right**, **Mirror top ↔ bottom**, and **Reset orientation**.
These controls update a built composite immediately, without repeating origami
extraction. Quarter-turns and reflections preserve the numerical density values;
RGB channels and coverage receive the same transformation. PNG and NPZ exports
use the displayed orientation, and saved mappings/JSON reports record the
rotation and mirror settings. Display mirrors apply after rotation, in the
current display axes. Rotation buttons turn the displayed image in the named
direction even when a mirror is enabled. These controls are separate from the
fiducial-mirroring option in identification.

The mapping table now expands to show small template collections and supports
mouse-wheel scrolling for larger ones. A visible summary lists templates needing
attention. Build checks included mappings before starting reconstruction, names
every incomplete template, and scrolls to the first affected row. Choose a color
and finite XY shifts for that row, or uncheck **Include**. A blank code field is
valid when assigning color and shifts manually.

### Reconstruct from a saved RGB picklist batch

In **Reconstruct Composite Image**, load the classification templates, then use
**Load manifest** and select `image_manifest.json` from the
Picklist Generator's **Save image batch** folder. The manifest supplies barcode,
RGB channel, XY placement, active image columns, and whole-image rotation.
A plain Echo transfer CSV does not contain the RGB placement information.

Original design names and exported `design_0001_code_048`-style template names
are matched automatically. Exported template names match by barcode code even
when the design number or zero padding differs between batches. Unmatched
templates (including manual controls) are excluded; renamed templates can be
assigned a code from the imported codebook
and explicitly included. Check **Preview image region**, then **Build composite**.
The five-column active canvas is supported. **Save mappings** preserves the
resolved mappings and geometry for later use.

When importing a saved RGB batch or image encoding settings, the image extraction
rectangle follows the left–right and top–bottom identification mirrors saved
with the analysis. Reconstruction restores design orientation before applying
per-design placement. Per-design and whole-image display mirrors operate after
extraction and do not reposition that rectangle. After updating from an older
version, reload the batch/encoding settings to replace manually adjusted rectangle
coordinates, preview the image region, and rebuild the composite.

ROI selection counts corrected localizations in chunks and highlights a
reproducible sample of at most 20,000 matching raw coordinates. The preview avoids
full-table copies and full raw-index lookup tables; selection memory is bounded
by the 250,000-row scan chunk and preview size. Counts remain exact, and ROI
analysis/CSV export continue to use all selected localizations. Large files still
require a linear scan, so selection may take a moment even for a small ROI.

Classification source loading selects ROI rows in bounded chunks before copying
selected data, and constructs a contiguous nanometre coordinate array directly.
Full selections reuse the existing localization table without a deep copy;
classification treats that source table as read-only. Histogram filters retain
their original dataset-wide semantics (neighbor/event filters can still be
memory intensive). Sources above one million selected rows use chunked density
binning without blur for the load and zoom previews. Source previews are limited
to approximately 2,000 pixels per axis. These display limits do not subsample
classification coordinates or change analysis/export data. Full-image loading
still needs 16 bytes per selected point for its float64 XY coordinate array;
select a smaller ROI and enable Use ROI to reduce that cost.

### Crash diagnostics

The GUI starts a local flight recorder automatically. On macOS its files are in
`~/Library/Application Support/PaintAnalysis/diagnostics/`; setting
`PAINT_ANALYSIS_HOME` relocates this directory along with the other application
support files. The launcher prints the diagnostics path at startup.

- `latest.json`: process/run ID, latest action, timestamp, peak process RSS where
  supported, free space on the diagnostics volume, and clean-exit status.
- `events.jsonl`: timestamped actions, worker messages, archive member/table load
  stages, validation, plot restoration, and caught/uncaught exception tracebacks.
  History rolls over at approximately 5 MB into `events.previous.jsonl`.
- `stacks.txt`: all Python thread stacks sampled every ten seconds.
- `fatal.txt`: Python fatal-signal tracebacks when the runtime can produce them.
- `previous-run-*`: copies preserved at the next startup, before new logs begin.

Records contain file paths, UI control labels, and diagnostic metadata, not
localization arrays or image contents. Nothing is uploaded. Logging failures do
not interrupt analysis. A forced kill cannot execute a final handler: an absent
clean-exit marker indicates an interrupted run, not proof of an out-of-memory
kill. The last event and sampled stacks narrow the failing operation but cannot
promise the exact instruction at the instant of SIGKILL. Keep the diagnostics
folder when reporting an unexpected exit, preferably before restarting twice.

Tiled aggregation stores the dense candidate-by-template probability matrices as
shared, read-only float64 arrays on the checkpoint drive. Identical matrices in
one tile share storage even when they were decoded as different Python objects;
different tile histories remain separate. Archive readers/writers release their
internal reference tables immediately. Composite overlap tracking uses one byte
per retained source localization, saturating at “shared.” Reconstruction scans
source coordinates in 100,000-row chunks, validates them, and keeps only points
within the circumscribed image-region circles of accepted origami in included
templates. A small index of region centers drives this scan; the localization
index is then built only over retained points. This avoids a full-acquisition
float64 copy and spatial index for sparse accepted regions, including when the
source is memory-mapped. Progress reports scanned and retained localization
counts. Exact extraction boundaries, exclusions, and shared-signal rejection
are unchanged. Dense regions covering most of the source still require a large
localization index.

On macOS the crash recorder now includes `physical_footprint_bytes` from the OS
alongside `resident_bytes` and peak RSS. Footprint accounting covers compressed
memory that the earlier RSS-only log missed. These fields improve diagnosis;
they are not a guarantee that a large analysis will fit in available memory.

### Load reconstruction directly from a saved analysis

Use **Load reconstruction from analysis** next to **Load Analysis…** in the
Origami sidebar. Select a normal `.paintanalysis` file or the `run.paintanalysis`
inside a tiled-run folder. This opens a reconstruction-only view and leaves the
main analysis untouched; it does not restore plots, galleries, overlays, candidate
crops, localization tables, or classification probability matrices.

For a normal analysis, the loader reads source XY coordinates, accepted saved
poses, marker/grid geometry, and any saved reconstruction configuration. For a
tiled run, it reads only the planned, completed `tile-*.paintanalysis` files,
checks their run identity and bounds, and combines accepted poses. Keep those
files beside `run.paintanalysis`. The source comes from the run's full-field XY
columns with the saved pixel scale and source filters applied, rather than from
the validation ROI. Extra source columns are read only when a saved filter needs
them. Partial runs include completed-tile signal and show their saved-tile count;
missing tiles are not analyzed. Single-template detection-only checkpoints are
not substitutes for barcode classifications.

Required numeric arrays of at least 1 MB use temporary working files beside the
archive in `.analysis-cache`, owned by the currently open reconstruction. Smaller
arrays stay in memory: caching every tiny acceptance mask as a separate file can
cost tens of seconds per tile on external drives. Tile archives up to 64 MB are
read sequentially into a bounded buffer before selecting reconstruction inputs,
avoiding hundreds of disk seeks; larger archives remain streamed from disk.
Derived XY coordinates live only while the reconstruction is open; reopening
rebuilds them. Loading still has to decompress required coordinates and read
the archive's metadata; it skips decoding unrelated array payloads. Progress
separately identifies sequential tile reads, metadata decoding, accepted-pose
extraction, and source-coordinate preparation, with long-operation activity
updates. Working files are removed when their last live view is released.

Older analyses did not save the RGB manifest or reconstruction mappings. For
these, load **Load manifest** after import and define the image
region. New analysis saves retain an existing reconstruction configuration and
embedded manifest, which this loader restores automatically. Choose **Save
reconstruction session…** to convert the imported inputs to the compact,
fixed-region `.paintrecon` format described below.

### Fast standalone reconstruction sessions

After **Load reconstruction from analysis** (or a normal analysis load), open
**6 · Reconstruct Composite Image…** if needed, load
**Load manifest**, and set the image-side rectangle. Use
**Save reconstruction session…** to write a single `.paintrecon` file. If the
batch manifest has not been loaded yet, saving opens its file picker first and
keeps the region currently defined in the reconstruction window.

After restarting the application, open **6 · Reconstruct Composite Image…**
directly and choose **Open reconstruction session…**. **Do not load the full
analysis first.** The saved identifications, RGB batch manifest, exact per-template
mappings (including manual adjustments), exclusion sites, and rendering settings
are restored automatically. Click **Build composite** to use the current code.
Opening a reconstruction session does not replace any analysis in the main window.
Close the reconstruction window to return to that analysis.

The session keeps only coordinates near the **fixed image region**, along with
accepted poses and their original candidate IDs. It retains nearby points for
all identified templates, including currently excluded templates, so inclusion
can still be changed. Duplicate localizations and shared-signal rejection are
preserved. Classification images, candidate crops, and probability matrices are
omitted. Coordinates are stored uncompressed and memory-mapped on open; loading
does not decompress or read the full source into memory. The one-time save still
scans the original source and reports progress.

The saved region's left, top, width, and height are read-only when reopened.
Brightness, RGB placement, section/display orientation, output pixel size,
smoothing, averaging, and marker exclusion σ remain editable. To change the
extraction rectangle, use **Load reconstruction from analysis** again and save a
new session with the desired region. Re-saving an
open session requires a different filename. Saving is atomic and leaves an
existing file intact if it fails. The embedded manifest means the original RGB
batch folder is not needed to reopen the reconstruction.

If an inspection reports that the image region exceeds the saved density bounds,
use **Use manifest image region + rebuild** in the inspection tab, or **Use manifest
image region** in the reconstruction geometry controls. This restores only the
extraction rectangle; colors, placements, normalization, and display rotation stay
as configured. The old inspection closes after the repair; click the rebuilt image
to inspect the corrected section. Custom image regions are never silently clamped.
Compact reconstruction sessions with a different fixed extraction region need to
be recreated from the original analysis, because missing coordinates cannot be
recovered from an averaged preview. **Diagnostic details** opens a scrollable tab
with the requested and available bounds and all affected designs. Oversized regions
are clipped for display without changing the requested scoring region.

### Responsive image-region preview

**Preview image region** uses saved template geometry without scanning the
acquisition. It immediately shows the grid, exclusion markers, image extraction
rectangle, and overlap for the selected accepted origami's template.

When the analysis includes that origami's saved classification crop, the preview
also shows up to 20,000 reproducibly sampled points from that crop. The label and
count describe saved-crop points only; image signal outside the classification
crop is read when building the reconstruction. Reconstruction-only inputs that
contain poses but no crops show geometry only, as does a preview with no accepted
origami. Composite reconstruction still uses all eligible source localizations.

Crop preparation runs on a background worker. **Cancel preview** stops it between
chunks; closing the window also requests cancellation. Changed inputs invalidate
an in-flight preview so an old region is not displayed as current.

### Composite progress reporting

Build reports validation, exclusion-site and extraction-region preparation,
source scanning and indexing, overlap tracking, raster allocation, per-template
rendering/smoothing/assembly, global smoothing, orientation, RGB scaling, report
creation, and preview drawing. Counted work reports completed rows or origami.
Background build and export operations also emit elapsed-time updates every
second while a library operation has no finer progress information; these are
activity indicators, not estimated percentages. Completion is shown after the
preview is drawn. Export runs in a background worker and reports each of its four
outputs, including compressed numerical data. Failure stops periodic updates and
leaves an error status rather than an apparently unfinished stage.

### Uniform replacement for an excluded color section

To replace an unreliable template's section with a constant color, uncheck its
**Include** box and enter a value in **Excluded fill %**. For example, set the
green template at `(0, 40.8)` to **50** for uniform half-brightness green throughout
its image rectangle. Leave the field blank for ordinary exclusion. The setting
is ignored while **Include** is checked, so the measured template is then used.

A fill affects only that section's selected color channel and uses the measured
composite's shared display reference: 50% exports as green 128 on the 0–255 scale.
Fills are applied after smoothing so the section remains uniform, then follow
whole-image rotation and mirrors. Other color channels are unchanged. At least
one included template with accepted origami is still required; if all measured
signal is zero, the reference is one density unit. Overlapping synthetic fills in
the same channel are rejected.

PNG and numerical density exports include the replacement. Coverage, source
localization counts, and accepted-origami counts remain measured; synthetic
replacements are listed explicitly in the JSON report with their location,
percentage, pixel count, and assigned density. Mapping files and reconstruction
sessions retain the fill setting. Rebuild after editing it.

### Composite smoothing controls

The reconstruction window has two independent Gaussian widths, both in nm:

- **Per-section Gaussian σ** (`sigma_nm`) smooths each species' density before
  its weighted contribution is added to the composite.
- **Whole-image Gaussian σ** (`global_sigma_nm`) smooths the assembled density
  after all species have been added, separately for each RGB channel, before
  display brightness scaling. Zero disables this step and is the default for
  older saved configurations.

Rebuild after changing either setting. PNG previews/exports and exported numerical
densities use both settings; coverage remains an unsmoothed geometric count.
The output includes padding for both Gaussian kernels. Whole-image smoothing can
soften section boundaries but also softens detail. Because these operations are
linear and the existing section filter is not clipped at section boundaries,
their combined effect is approximately a Gaussian of width
`sqrt(sigma_nm**2 + global_sigma_nm**2)` (apart from discretization/truncation).
It does not selectively correct seams or replace missing channel measurements.

Marker exclusion applies throughout the normal image rectangle and any overlap
extension, including when no overlap extension is used. It uses a Gaussian falloff
instead of a hard radius. The control
**Marker exclusion σ (nm)** sets the width: a localization at distance d from the
nearest excluded barcode/fiducial site contributes `1 - exp(-d² / (2σ²))`.
Signal is zero at the site, about 39% at 1σ, 86% at 2σ, and 99% at 3σ.
Set σ to zero to disable exclusion. Overlapping marker neighborhoods use the
nearest site rather than multiplying weights. The region preview shows a red
Gaussian overlay with a **Marker signal removed** percentage scale (stronger red
means more suppression), and fades points with the reconstruction weights.
The overlay also appears in geometry-only previews without reading source
localizations. Set the exclusion σ and preview again to see its width change.
Exported density uses weighted localization counts,
and reports include both raw retained counts and weighted counts. Existing saved
`exclusion_radius_nm` values now specify σ when rebuilding a composite.
The full-image simulated reference uses the same exclusion. Rebuild saved
reconstructions (and threshold-sweep images) to apply this behavior to their pixels.

The image-side geometry also has **Overlap blend width (nm)** and **Overlap
blend height (nm)**. These define a second rectangle centered on the normal
rectangle; zero follows the corresponding normal dimension and disables the
extension on that axis. For example, normal height 45 nm with blend height 55 nm
collects an additional 5 nm above and below. Nonzero blend dimensions must be
at least the normal dimensions. Decoded XY shifts still place the normal
rectangle's upper-left corner.

Localizations inside the normal rectangle retain full blend weight. Outside,
the weight falls as a Gaussian of distance from that rectangle, with each added
margin spanning three standard deviations (about 1.1% weight at its outer
edge). Horizontal and vertical weights multiply at corners, and marker
exclusion weights multiply with the blend weight only outside the normal rectangle. Rotations and mirrors carry
these extended tails with the section. The preview outlines the blend rectangle
in dashed orange and fades example localizations with the same weights.

By default, adjacent sections simply add their Gaussian-weighted signals,
without overlap normalization. The **Normalize overlapping sections** checkbox
is optional and defaults to off, including when loading older settings that do
not contain this option. When enabled, same-channel signal is divided by the
larger of one and the summed geometric blend weights. This normalization follows
per-section smoothing and precedes whole-image smoothing. The choice is saved
with reconstruction sessions and mappings and recorded in exported reports. Coverage still describes normal rectangles. The safeguard rejecting
physical source localizations belonging to multiple accepted origami remains
active; that is separate from blending decoded sections in the output image.

New `.paintrecon` saves retain coordinates for the expanded extraction region
and lock both normal and blend geometry on reload. Older saves open with blend
extensions disabled: load reconstruction from the original analysis to choose
a larger region, then save a new reconstruction file. Saved mapping settings
and exported reports include the blend dimensions and weighting convention.

To reopen a `.paintrecon` session on a fresh launch, use **Open reconstruction
session…** directly below the analysis save/load controls in the Origami tab.
This entry opens the composite editor and loads the selected session in the
background; no source data or full analysis needs to be loaded first. Then
click **Build composite** to regenerate the image.

For large datasets, reopening only the reconstruction session avoids retaining
the full analysis alongside reconstruction. Source filtering uses packed masks
and one output coordinate array, and extraction buffers are released before
final image processing. The spatial index still grows with the number of retained
localizations. On macOS, reconstruction checks for at least 2 GiB of startup-disk
space before building and during source preparation; it stops with recovery
instructions if space falls below that threshold. This reserves some swap
headroom but does not guarantee enough memory for every dataset. Free startup-disk
space before retrying, even if the dataset itself lives on an external drive.

## ADC Characterization

Open **ADC Characterization…** from the digital-pixel controls or the reconstruction
workspace. This workspace characterizes pooled, barcode-assigned origami using
the programmed inputs in the sweep's **storage_manifest.json**. An RGB image
manifest or codebook alone is not sufficient. It supports the 40-position canvas
H01–H15 (odd rows), columns C06–C02, and the `full`, `skip1`, `skip2`, `isolated`,
and `empty` families, including `copy1_` and `copy2_` preparations. Fractions come
from the physical site records, not percentages inferred from run names.

1. Load the ADC storage manifest. Load a completed `.paintanalysis` through
   **Open completed analysis…**, or choose **Use reconstruction analysis** for
   the reconstruction workspace's current full source. A compact reconstruction
   session with only a saved extraction region is rejected; open its completed
   analysis to avoid treating unsaved portions of the canvas as OFF.
2. Set the analog-site radius, ON localization count, and optional uncertainty
   margin, then **Measure sites**. The tool reuses saved poses and barcode
   assignments and extracts the analog region from full source coordinates.
   Each localization goes to at most one nearest analog site within the radius.
   Shared localizations and ambiguous orientations are uncertain. Missing
   observations never become OFF votes. Measurement settings in this workspace
   do not change the main reconstruction or Classification settings.
3. Inspect **Input–output**, **Spatial error**, and **Pattern density**. Filters
   select pattern family, preparation, input fraction, and physical position.
   Prep 0 is the original set; preps 1 and 2 correspond to `copy1_` and `copy2_`.
   Position maps always use C06 → C02 left-to-right and H01 → H15 top-to-bottom,
   including when the alignment is mirrored. Error uses absolute fraction units
   (displayed as percentage points), without per-design brightness normalization.
4. In **Isolated response**, click any row of the 40 × 40 response matrix to
   inspect its 8 × 5 canvas. This view uses the preparation filter and all isolated
   controls; family, fraction, and position filters do not apply. It describes
   the combined assembly/readout/decoding response, not a barcode confusion matrix.
5. Under **Sampling and calibration**, enter particle counts, repeat count, and
   a nonnegative seed, then **Run sampling**. Entire origami are subsampled without
   replacement, preserving correlations among their sites. Each family uses a
   fixed cohort of nonempty assigned classes. Its range is capped at the smallest
   available class; missing classes are omitted and recorded. Each reported point
   scores sites observed in every repeat and reports that coverage. The plot shows
   RMSE against the programmed targets, RMS per-site sampling SD, and coverage.
   Bands are the 2.5–97.5 percentiles across subsets, not uncertainty about true
   barcode identities. Subsampling precision reaches zero at the complete saved
   sample; this does not imply zero experimental uncertainty or bias.
6. Optionally **Fit held-out calibration**. Choose one preparation to withhold
   and which pattern families supply training data. Each physical position gets
   a linear fit `measured = intercept + slope * programmed`, using equal weight
   per observed training design/site and at least three distinct input levels.
   Only other preparations train the model. The inverse is evaluated on the
   held-out preparation, including its other pattern families. Nonpositive/flat
   responses remain unavailable. Predictions are not clipped to 0–1: extrapolated
   values remain visible. Training ranges and coefficients are exported. Switch
   between **raw** and **held-out calibrated** views; sampling uses that mode and
   all its positions/preparations. Recalibration invalidates calibrated sampling.
7. Under **Threshold sensitivity**, set a barcode-threshold range/step and a list
   of positive integer analog thresholds. **Run threshold grid** reclassifies the
   full saved candidate population at each barcode threshold while preserving
   alignment, prominence, QC, duplicate and tile-halo decisions. Analog counts
   and shared-signal ownership are recomputed for each reassigned population;
   the study's measured site radius and uncertainty margin stay fixed. Compact
   reconstructions without the full candidate evidence cannot run this analysis;
   open the completed analysis instead. The heatmaps show raw RMSE on the same
   observed design/site cohort across the grid, retained particles, valid
   particle/site observations, and observed design/site coverage. All patterns
   and preparations participate; display filters do not change this grid.
   All-observed-site scores are also exported. Threshold exploration is not an
   independent validation: freeze thresholds before evaluating held-out data.

**Export all plots/data…** creates a fresh directory containing all six figures
as PDF, SVG and PNG, per-site raw and (when fitted) held-out calibrated CSVs,
the exact plotted group summaries, sampling tables, threshold summary and
per-site tables, calibration coefficients, the original manifest, and
`particles.npz` with per-origami counts, states, uncertainty reasons and candidate
IDs. `settings.json` records source, extraction and classification settings,
physical site order, filters, sampling seeds, cohort codes, calibration split,
coverage, and interpretation. Figures reflect the selected view; the raw per-site
table always contains every programmed class. Unrun analyses export explanatory
placeholder figures and empty tables. Cancellation leaves previous completed
results intact; an interrupted export can leave partial files in its new folder.

These experiments identify populations through inferred barcodes. Apparent
OFF-site signal can arise from assembly, spatial assignment, or barcode errors.
No plot estimates an independently validated barcode error rate. Differences
between preparations include both folding and barcode-dependent effects. Wilson
intervals exported for raw occupancies condition on assigned, valid particles;
they are not confidence intervals for calibrated predictions or synthesis yield.

## Binary occupancy reconstruction

The composite editor now offers **Localization Overlay (Existing)** (the default),
**Binary Occupancy (New)**, and **Compare Both**. Both paths use the same Step 4
barcode assignments, accepted origami, source coordinates, and rigid alignment
footprints. Detection, decoding, alignment, and classification are not rerun.

The existing path in `origami_composite.py` extracts image-side localizations from
`origami_source_points_nm` using `OrigamiPickResult.rectangle_corners_nm` and
`accepted_mask`. This is necessary because saved `aligned_regions` can contain
only the barcode crop. It accumulates weighted localizations, optionally averages
per species, smooths, applies brightness multipliers and overlap settings, and
scales RGB by one maximum across all channels. These operations remain unchanged.

The new path in `binary_occupancy.py` branches after those assignments and poses.
It uses the saved RGB manifest's `image_sites`, physical H-row/C-column labels,
`bits`, `pixel_x`/`pixel_y`, pixel edges, and programmed `replacement_fraction`.
It restores design coordinates from the same full physical grid, including the
central 10 nm gap and alignment-template mirrors. Output cells use the existing
section rotation/mirrors, barcode XY shifts, RGB selections, and final display
orientation. The image is rendered by `occupancy_rendering.py` as a sum of circular
Gaussian spots at the manifest's physical `x_nm`/`y_nm` coordinates. Each spot's
integrated signal is proportional to its measured occupancy. Interleaved phases
retain their programmed site positions. The separate **Site occupancy** view
shows the unrendered fractions in their programmed cells.

### Using the new mode

1. Complete classification, open **6 · Reconstruct Composite Image…**, and load
   **Load manifest** with its `image_manifest.json`.
2. Check the barcode mappings and image region as usual. The manifest must include
   physical analog site identifiers and pixel assignments. Encoding settings with
   only a codebook cannot establish these assignments and are insufficient for
   occupancy. The current full 12-column / 8-row design is supported; its manifest
   determines the analog-site count (40 for the five-column canvas).
3. Choose **Binary Occupancy (New)** or **Compare Both**. Set **ROI radius (nm)**,
   **ON count threshold**, and optionally **Uncertain count margin**. Defaults are
   2 nm, 3 localizations, and 0 (disabled). These are starting settings, not validated
   experimental detection limits. Use controls to choose a reproducible rule and
   keep it fixed across samples; do not tune it to match each sample's target.
   Leave **Occupancy Gaussian FWHM (nm)** blank to use the saved picklist width
   (7.5 nm if an older manifest has no width), or enter an explicit override.
   This changes rendering only, not classification or occupancy.
4. Click **Build composite**. Use the view selector for the composite, individual
   Gaussian channels, site occupancy, coverage, comparison, individual sites,
   count distributions, barcode maps, or target errors. Select a diagnostic template and a site number
   in manifest order. Individual maps show up to six molecules, ROI circles,
   counts, and blue ON / gray OFF / orange uncertain states. Count distributions
   include available programmed ON/OFF endpoint controls. The toolbar can save
   the displayed diagnostic figure.
5. Export with **Export PNGs + densities + report…**. **Export sample-count
   study…** separately runs seeded molecular subsampling and saves its results.

### Inspect one template: overlay and occupancy heatmaps

After building **Binary Occupancy (New)** or **Compare Both**, select a name in
**Diagnostic template**, then click **Template heatmaps** below it. This view is
also in the view dropdown next to Export. Changing the template updates the
heatmaps immediately without repeating reconstruction.

The two panels show only that barcode's accepted origami:

- **Localization overlay**: aligned image-region localization density, with the
  configured per-section smoothing and optional averaging per origami. Shared
  source events are excluded, just as in reconstruction. The colorbar reports
  localization density, not occupancy; RGB brightness and whole-image smoothing
  are not applied to this molecular diagnostic.
- **Gaussian occupancy**: measured fractions rendered at the physical analog-site
  positions with the selected Gaussian FWHM. Its colorbar reports integrated-site
  signal density. Numeric labels show the exact ON/valid fraction at each site;
  `?` denotes no valid observations. The color scale uses a fully ON pattern at
  this FWHM as its reference, rather than autoscaling each measured template.

**Overlay origami grid** is enabled on both heatmaps. Both use the same aligned
X/Y coordinates in nm, including the saved alignment-template mirrors. These are
molecular views before decoded image placement and final image rotation. The
orange outline marks the extraction region. Enable **Full origami context** to
see the surrounding 12-column grid; areas outside the saved image region are gray
and explicitly unmeasured, including barcode-side signal unavailable in compact
reconstruction sessions. Uncertain Gaussian regions are also gray. You can hide
site labels with **Show site occupancy values**, and zoom or save the figure with
the plot toolbar. The existing **Barcode maps** view adds a third, programmed
Gaussian target heatmap with the same grid.

### Classification and denominators

Each localization is assigned to its nearest analog site within the configured
circular radius; an event contributes to at most one site even when circles
overlap. Ties resolve to one site. No localization weighting, fluorescence fit,
concentration inversion, or machine learning is used. A site with count `L >= T`
is ON and otherwise OFF. Every accepted origami contributes at most one vote per
site, regardless of how many binding events it generated.

States are `1` (ON), `0` (OFF), or `-1` (uncertain). For each barcode/site:

```text
occupancy = number of ON observations / number of valid (ON or OFF) observations
```

Thus 140 ON observations among 200 valid origami give 0.70. In **Site occupancy**,
that maps directly to 179 in an 8-bit channel. In the Gaussian image, 0.70 is the
spot's integrated weight before the saved design weighting and display gain; its
peak brightness depends on the Gaussian width and overlapping neighboring spots. Zero valid observations produce NaN, not zero. The
summary also reports valid, excluded, and ON counts, plus the plug-in binomial
standard error `sqrt(p * (1-p) / Nvalid)`; this is not a confidence interval and
is zero at observed endpoints even with small sample sizes.

An enabled uncertainty margin `m` marks counts in `[T-m, T+m)` uncertain. Sites
are also uncertain if their ROI extends beyond the extraction region, source
localizations within their ROI are shared by multiple accepted origami, or an
available saved orientation flag reports ambiguity. The overlay's existing
shared-source exclusion rule is reused, but lost signal is not interpreted as
OFF. Explicit manual site exclusions are supported. Rejected and unclassified
origami never enter any occupancy denominator. A per-template false acceptance
mask may include candidates assigned to other barcodes; it is not a global QC
failure list. Compact reconstruction sessions retain accepted candidates only,
so they cannot recover earlier rejected candidate metadata.

**Load occupancy settings JSON…** supports per-position thresholds and explicit
uncertainty using exact manifest site names and saved candidate indices:

```json
{
  "radius_nm": 2.0,
  "min_localizations": 3,
  "uncertainty_margin": 0,
  "per_position_thresholds": {"U-Apt_H01-06_R1": 5},
  "manual_uncertain": {
    "design_0001_code_000": {"17": ["U-Apt_H01-06_R1"]}
  },
  "overlay_density_per_on": null,
  "diagnostic_origami": 6,
  "gaussian_fwhm_nm": null
}
```

Replace the example identifiers with those in your dataset. Unknown identifiers
raise errors. Settings are saved in mapping files and `.paintrecon` sessions and
recorded in export reports. Older saved mappings open in overlay mode.

### Quantitative output and comparison

The measured occupancy fractions and **Site occupancy** retain a fixed linear
0–1 scale. Their values do not depend on Gaussian rendering, gamma, brightness,
or smoothing. Multiple barcode populations intentionally mapped to the same
quantitative cell/channel pool ON and valid observation counts. Missing designs
remain in the layout even if their classification template was not loaded.
Excluded templates remain missing regardless of their overlay fill value.

**Composite**, the RGB channel views, the comparison image, and exported PNGs use
the picklist's forward rendering convention: sum unit-integral isotropic Gaussian
spots with `sigma = FWHM / sqrt(8 ln 2)`. This renders the individual site weights
directly; it does not blur the square-cell map. The manifest's `x_nm`/`y_nm` site
coordinates (or legacy pixel-edge coordinates when absent), section transforms,
and final display orientation determine the spot centers. Gaussian tails outside
the image field are cropped without wrapping or renormalization.

The saved manifest's `gaussian_reconstruction` metadata supplies FWHM,
`linear_rgb_gain` (including exposure, design-abundance and canvas-area factors),
normalization choices, and optional sRGB encoding. Saved per-design quadrant
weights or redundancy factors are applied just as in the picklist renderer.
There is no image-dependent autoscaling. Older manifests without those settings
use 7.5 nm FWHM, exposure 1, reference area `(9.9/4)*(5.1/4)` nm², direct RGB,
and no design-abundance or canvas-area compensation. Gaussian rendering uses
measured fractions, not programmed brightness predictions, and does not add the
picklist simulator's random alignment errors to already aligned measurements.
The ordinary overlay smoothing/brightness controls continue to govern only the
existing overlay. The output pixel size must resolve both the finest programmed
pixel and FWHM/4. The Gaussian raster fits the field exactly; its actual X/Y
sample pitches are recorded separately from the requested output pixel size.

Numerical fractions preserve NaN for missing observations. Gaussian pixels within
six sigma of an unmeasured site's center are missing in that channel, rather than
assuming its amplitude is zero. More distant unknown tails are neglected for the
mask only (relative kernel amplitude below exp(-18)); measured Gaussian kernels
are evaluated without truncation. An entirely unmeasured channel stays missing.
The RGB preview marks any missing channel magenta. Site-cell raster padding whose
centers lie beyond the field also remains missing. Use arrays and masks for
quantitative analysis, not the magenta preview.

**Compare Both** displays the original overlay and Gaussian occupancy images.
The R/G/B difference panels subtract the shared-maximum-normalized overlay,
resampled at matching physical coordinates, from the Gaussian linear signal
before gamma or clipping. This is a display-scale diagnostic, **not a calibrated
occupancy accuracy comparison**. The original overlay image is unchanged.

Per-site error tables remain separate: the overlay density is area-averaged in
each programmed cell and divided by its shared display maximum. An optional
independent density-per-ON calibration replaces that maximum for these per-site
numerical comparisons only. It must use the same acquisition, averaging,
brightness, smoothing, and extraction settings. It does not change the Gaussian
renderer or image difference panels, and is never fitted to the programmed targets.

Targets come from the programmed `replacement_fraction`, not the original RGB
byte or a fitted incorporation model. Outputs include overall MAE/RMSE,
per-position signed errors, per-barcode MAE/RMSE, and plots of measurement/error
against programmed fraction and barcode sample count. Missing targets or
observations are excluded and reported through the metric's valid count.
Programmed 0 and 1 sites provide endpoint false-positive/false-negative summaries
when available. Treat those as detection-error estimates only after independently
validating that the controls realize fully OFF/ON occupancy. Synthetic tests do
not validate experimental detection sensitivity or assembly yield.

### Export files and reproducible sample-count studies

For a chosen `measurement.png`, occupancy exports include:

- `measurement.png` and `measurement_comparison.png`: Gaussian reconstruction
  and comparison figure (occupancy alone when comparison was not requested).
- `measurement_sites.png`: the separate fixed 0–1 site-occupancy grid.
- `measurement.npz`: occupancy, valid-count coverage, missing masks, targets,
  `gaussian_density`, `gaussian_signal`, `gaussian_target_signal`, `gaussian_missing`,
  optional `gaussian_overlay_sampled`/`gaussian_difference` image rasters, the
  original per-site overlay/difference rasters, and numbered population matrices of
  counts, states, uncertainty reasons, candidate IDs, site IDs, physical sites,
  pixel indices, output cells, Gaussian centers/weights, thresholds, targets, and
  rejected candidate IDs. Gaussian raster coordinates and display gains are in
  the JSON report's `gaussian_rendering` object; the per-site raster uses the
  original `output_pixel_nm` and `pre_rotation_origin_nm` fields.
  Population order matches `species` in the JSON report; each matrix has one row
  per accepted origami and one column per manifest analog site.
- `measurement_individual.csv`: origami ID, barcode, candidate index, site,
  count, threshold, ON/OFF or blank uncertain state, status/reason, acceptance,
  alignment footprint, and available alignment QC metadata.
- `measurement_summary.csv`: per-barcode/site usable origami, ON, valid,
  excluded, occupancy, standard error, and programmed fraction.
- `measurement_qc_exclusions.csv`: candidates not accepted for each template.
  These are not assigned that template's barcode; entries may repeat across
  templates. Previously discarded candidates are unavailable in compact sessions.
- `measurement_errors.csv`, `measurement_barcode_errors.csv`, and
  `measurement.json`: position/barcode errors, aggregate metrics, settings,
  normalization provenance, endpoint diagnostics, and missing-population counts.
- `measurement_overlay.*`: original overlay exports when comparing both modes.

The optional sample-count study uses N=10,20,50,100,200,300, 20 repeats, seed 0.
It samples whole molecules without replacement independently within each barcode,
retaining site-to-site correlations and uncertainty. Classes with fewer than N
origami are missing for that N, not sampled with replacement or silently capped.
The JSON stores every repeat's occupancy vector, valid counts, barcode metrics,
and site-cell image metrics. A companion folder contains every Gaussian
reconstructed PNG/NPZ, preserving both rendered signals and unrendered fractions
with their separate missing masks. A plot summarizes mean error and repeat standard deviation; inspect
measured-barcode coverage alongside error because different N may include
different classes. Python callers can set sample sizes, repeats, and seed through
`subsample_occupancy` / `export_subsampling`.

The synthetic regression suite is `tests/test_binary_occupancy.py`. It covers
140/200 counting, seeded Bernoulli sampling, unequal localization multiplicities,
uncertainty denominators, overlapping ROIs/source events, missing classes,
all 40 site identities, RGB and interleaved pixel assignments, rigid alignment,
mirrors/rotations, exports, reproducible subsampling, and saved-session round trips.
It also verifies that comparison calls the existing overlay renderer unchanged.
`tests/test_occupancy_rendering.py` checks Gaussian FWHM, circular symmetry,
integrated weights, overlap, missing-data masks, transforms, and direct numerical
parity with the picklist's Gaussian renderer and display encoding.
Experimental fully ON/OFF control validation remains necessary before interpreting
intermediate fractions as accurately detected molecular occupancy.

### Corner support on completed analyses

Below the boundary filter in Classification, enable **Require corner support**,
set **Site radius (nm)** and **Min locs / corner site**, then click
**Apply corner support filter**. Every outer alignment mark must meet the count
minimum, using the same corner geometry as the original corner-support gate.
The initial settings come from the saved analysis. This checks saved aligned
localizations without refitting or changing the barcode ON threshold.

The boundary and corner filters combine independently. Disable a filter and
apply it to remove only that filter. Original alignment and other QC rejections
remain in effect. Save Analysis preserves the applied settings and decisions.

Enable **Show corner support diagnostics** for green/red circles and PASS/FAIL
counts at each corner inside the gallery image. The outer green/red border
represents only the boundary filter. Rejected candidates remain in
their design gallery but do not contribute to accepted densities or reconstruction.

The boundary filter's limit selector chooses **percentage** or **count**.
Only the selected limit is active: percentage compares the fraction of the
candidate's localizations outside the padded rectangle; count compares their
absolute number. A count limit must be a nonnegative integer. For example,
**Max outside count = 5** accepts up to five outside localizations and rejects
six or more. Saved analyses retain the mode; older analyses use percentage.

A filter statistics summary below the two filters reports pass counts and
percentages across all designs. Its common denominator is uniquely assigned
origami before boundary/corner filtering, retaining other QC and duplicate/halo
exclusions. With both filters active it also reports passing both, passing only
each filter, and failing both. Disabled filters are labeled off. The summary
updates after applying filters or the ON threshold and when loading an analysis.

The entire Classification page now uses vertical scrolling only. Controls wrap and gallery grids fit the available width. Controls, plots, navigation, and toolbar scroll together. Gallery layout follows the selected square panel count (9 = 3×3, 64 = 8×8),
including empty slots on the last page; other plot types keep
a minimum size, including space for subplot grids. Use the mouse wheel to scroll vertically. Matplotlib's toolbar still provides pan
and zoom. Corner diagnostics use compact count/minimum labels beside colored
corner circles to reduce obstruction.

When a design is selected in Classification, its filter summary appears above
the all-design totals and updates when the selection changes. The selected-design
counts cover every gallery page for that design, including boundary/corner
rejections retained for inspection, using the same pre-filter denominator.

**Plot view height (px)** beside the Classification sort controls sets the plot
height for every Classification view. Enter a positive whole number and click
**Apply height** (or press Enter). Enter **auto** to restore automatic sizing.
This controls the plot itself, excluding the controls and toolbar, and retains
vertical page scrolling. Save Analysis preserves the setting.

### Wider saved inspection crops

New analyses save an additional **40 nm on every side** of each fitted crop for
inspection. For a full completed analysis, set **Extra crop margin (nm/side)** and click **Apply crop margin**
beside the boundary-filter controls. Decimal values are supported; 0 restores
the original inspection crop. The expansion is relative to the original
crop; applying it again does not accumulate margin. It uses saved candidate
points, so it cannot recover localizations outside those original candidates.

Galleries and the boundary/corner filters use the enlarged inspection crops;
active filters are recalculated when expansion is applied. Fitted poses,
original barcode measurements, and the reconstruction signal regions are
preserved. Reconstruction still respects the updated acceptance decisions.
Use Save Analysis to retain the expanded inspection crops and filter results.

Tiled assembly retains expanded crops for every candidate across all tiles.
If an older saved analysis has an incomplete expanded-crop list, galleries use
the complete original aligned crops instead. Identification does not need to be
rerun. To restore the wider context, click **Apply crop margin** in the full
analysis and save again; the expanded crops are rebuilt from saved candidates.

Gallery rows and columns remain equal regardless of window width or tile aspect ratio.

Crop expansion reuses equal candidate points and fitted poses across designs,
even when a completed-analysis file contains separate copies of their arrays.
Progress shows the current design/total and unique expanded crop count. Use
**Cancel update** beside the expansion button to stop before installing changes;
the previous analysis remains intact.
