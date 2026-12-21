# Echo Picklist Generator

For installation, a feature overview, and the complete picklist-to-analysis
workflow, start with the [repository user guide](../../README.md). This manual
provides detailed source mappings, encoding options, and export conventions.

Version **1.0.1** — corrected PAINT P1 and PAINT R1 row-15 replacement targets.

Mona Lisa edition of the standard Echo picklist tools. The visible replacement
tabs include PAINT P1, PAINT R1, LowConc PAINT R1, and MK_fold, alongside the
auxiliary replacement sets. R1 R/G/B targets are edited
and saved exclusively in RGB Image. The RGB Image tab
retains image encoding, Gaussian/alignment optimization, tiling comparisons,
PDF exports, and similarity ranking/optimization.

Synced with the standard local repository at `bb38c05` (2026-10-11).
Manual replacements now use final concentration targets and per-site percentages.
PAINT P1 and PAINT R1 default to 250 nM. LowConc PAINT R1 defaults to 25 nM.
New RGB configurations default to 50 nM for book-base staples and R/G/B sites; the RGB barcode bits remain binary. RGB Image uses its editable per-color target directly, with no extra
excess multiplier, and defaults to a 25 nL minimum and increment. RGB uses the selected base plate stock and each color’s plate target, independently
of the manual Run & Mixing concentration fields, and validates both transfers.
Existing configuration, destination usage, and stored runs are retained.

## Folder layout

The main `picklist_generator/` folder contains `launch.command` and `launch.cmd`.
Supporting files, this manual, local JSON settings, tests, and research tools
live in `app/`. Replacement sheets and generated output remain in their existing
folders alongside `app/`; the local `.venv` also stays in the main folder.

## Start the app

Every newly prepared **RGB Image** run includes all eight PAINT P1 D-Biotin
extensions from **LowConc base plate, Book_Ref_20uM[8], P17–P24**, at the
independent **Biotin target (nM)** beside the book-base target. Load these wells at **20 µM** before executing new
picklists. Existing unmodified staples remain in the inventory but are omitted
from RGB transfers at those eight logical sites. RGB targets and barcodes are
unchanged. See the [D-Biotin loading map](../replacement_sheets/book_base_20uM_interleaved.README.md#d-biotin-loading-map)
for the exact PAINT P1-to-LowConc mapping. The source map and stock are editable
under **Sources & mixing…**; all eight are mandatory in RGB. Previously saved
picklists are unchanged: prepare a new batch to include these additions.

**LowConc PAINT R1** uses the same `PAINT_R1_replace.csv` layout, sequences,
and replacement targets as PAINT R1, with a separate source plate label
`R1_PAINT_20uM[7]`. Its stock is **20 µM (20,000 nM)**. **R1 R, R1 G, and R1 B** also use
this low-concentration plate (`R1_PAINT_20uM[7]`) and stock, including RGB Image
batches. Other replacement tabs use **200 µM (200,000 nM)**.
The **Base plate stock** selectors in **Run & Mixing Settings** and **RGB Image**
are independent and each is remembered across launches. Choose **Base plate — 200 µM**
(`book_base.csv`, `SourcePlate1[1]`) or **LowConc base plate — 20 µM**
(`book_base_20uM.csv`, `Book_Ref_20uM[8]`). The new plate definition preserves all
base wells, sequences, replacement mappings, and hinge variants; its 20 µM value
is nominal, not a measurement. Selection updates the source CSV and stock field
in that workflow. RGB selection rebuilds RGB previews and invalidates prepared runs.
With the 20 µM base and 20 µM R1 stocks, full replacement uses the same transfer
volume as the original staple (25 nL at the default base transfer).
RGB asks for **Final volume (µL) per design** and **Scaffold target (nM)**.
**Book-base staple target (nM)** is editable. The base transfer is calculated
from that target, stock concentration, and final volume. **Minimum transfer (nL)**
and **Transfer increment (nL)** are independent settings, both defaulting to 25.
A 5 nM base target from 20 µM stock requires 25 nL at 100 µL or 50 nL at 200 µL;
a 50 nL base transfer still permits 25 nL PAINT/competitor steps.
The requested final volume is preserved; incompatible droplets or recipes fail
with an explanation instead of silently reducing the synthesis volume.

Final concentration targets are used directly, so the
replacement portion requires 10× the volume of the 200 µM stock. Original-staple
volumes stay the same; larger batches may require more destination wells. Stock concentrations are shown in each tab
and in the run settings. Selecting the same target from both R1 tabs is a clash.

Each replacement tab has a **Desired staple (nM)** field, also editable in
**Run & Mixing Settings → Mixing recipe**. Values are independent per plate
and synchronized between the two locations. Mona Lisa defaults are **250 nM** for PAINT P1 and PAINT R1,
**50 nM** for auxiliary plate definitions, and **25 nM** for R1 R/B/G and LowConc PAINT R1. Every selected plate needs
a positive target; blank entries are rejected.

Transfers are calculated from each plate's desired final concentration and
stock concentration relative to the base staple target and stock. Destination
capacity, available pool volume, and the mixing recipe use the resulting
physical volumes, including the extra liquid required by dilute stocks.

Each replacement tab also has **Replacement % for new selections**. Choose a
percentage, then select extension sites. Each site remembers that percentage, so
one design can contain multiple percentages. Selected manual circles stay bright
cyan at every percentage, including 0%. Changing the picker does not alter existing selections. To change a
site, deselect it and select it again with the new percentage.

Use **New selections (nM; blank = default)** beside the percentage control to
give individual sites their own concentration. Enter a target, then click the
sites that should use it. Those overrides stay fixed when the plate default
changes. Leave the control blank to select sites that follow the plate default.
To change a site's override or reset it to the default, deselect it, set this
control, and select it again. Every selected location displays its effective
target in nM (before the replacement percentage splits it). These per-site
targets are used in transfers and recipes and retained in stored selection
reports and PDFs.

In **Run & Mixing Settings → Mixing recipe**, **Desired replacement staple
concentrations (nM)** lets you set a separate final concentration per staple for
each replacement plate. The staple nM value in the Desired vector refers to
**base staples**; each replacement plate has its own required target.
For example, set the base target to 50 nM, PAINT P1 to 50 nM, and LowConc PAINT R1
to 5 nM. With a 50 nL base transfer and the default stock concentrations, both
replacement plates transfer 50 nL per fully replaced site. The pooled aliquot
and recipe preserve these different final concentrations.

For partial replacements, the percentage splits the plate's target between
replacement and original staples: a 40% split of a 50 nM target gives 20 nM
replacement and 30 nM original. Transfers must satisfy the configured minimum and increment; adjust
the final synthesis volume, target, or percentage if needed. Editing any
target invalidates the previous preview so exports require recalculation.

Changing a target or transfer volume does not overwrite stored percentages;
incompatible splits must be resolved before generating a preview. Mixing recipes
include both portions. Stored runs and selection PDFs preserve each percentage.

Each manual tab shows a read-only **Calculated base transfer** shared with
**Run & Mixing Settings**, derived from the manual final volume and book-base target.
RGB uses independent synthesis settings. Both workflows have separate minimum
transfer and increment settings, defaulting to 25 nL. Manual tabs split each site's final target according to its retained
percentage and account for the two stock concentrations. In the R1 R/G/B tabs,
color highlight opacity shows each site's replacement percentage; barcode sites stay fully on or off.

**MK_fold** provides a **Book type** selector (Book 1–5) alongside separate
**Down** and **Up** panels. Book 1 is selected initially. Switching books
preserves selected sites on both panels, replacement percentages, and per-site
concentrations. The selected book applies to both panels.

`replacement_sheets/MK_fold_replace.csv` contains all 60 full handle sequences
from `replacement_sheets/MK4-4_NewHandle.csv`. Books 1–5 use rows **A, C, E, G,
and I**, respectively, on `MK_fold[1]`, at odd-numbered wells 01–23. The original
`myoungseok_folding.tsv` supplies body/reference metadata; its legacy **Overhang
well** addresses are not the transfer sources for this plate. Names include the
book (for example, `MK_fold_Book2_1D1`), so picklists identify the chosen version.

**Ref. Well** identifies the original-layout book-base staple to replace.
Reference wells C19 and D20 resolve to logical keys K08 and H14, so they also
work with the interleaved base plate. Down positions match the D anchor map;
Up positions match the corrected PAINT R1 map and display columns 12 → 1.
The H00 top-edge sites sit half a body-row pitch above H01. The maps use
half-pitch rows (2.55 nm) to preserve that geometry in reports and templates.
The selector shows 96 circles per panel: the usual body grid with the unused
H01/01 placeholder replaced by the H00/01 handle at its physical position.
MK_fold uses **20 µM stock** and **50 nM desired concentration**. Clash checks
and stored selection exports work as for other replacement sets; selection
reports identify the book.

Both **Down** and **Up** diagrams include five rectangular edge choices at each
of 18 positions: **Giv, Rec, Flip-Giv, Flip-Rec, polyT5**. On Down, L01–L09
run down the left side and R09–R01 run down the right; Up mirrors the sides
along with its body columns. Selections are shared between the two diagrams.
If the diagram is wider than the window, use the horizontal scrollbar at the
bottom of the Replacements area, above Selection compatibility, to reach both sides.
Selecting another choice
at the same position replaces the previous selection; click a selected box
again to omit that extension. Edge selections and their percentages and
concentrations persist when switching book types, independently of the handles.
They are optional and initially unselected.

`replacement_sheets/MK_edge_replace.csv` is imported from the supplied
`MK4-5_Master-X_20uM.csv` grid and reference table. Its 90 choices use source
rows A/C/E/G/I on the separate **MK4-5_Master-X** plate at **20 µM**; all five
choices at a position share one replacement key. The source sheet supplies no
DNA sequences, so sequence fields remain blank. Edge replacements participate
in the usual clash checks, picklist generation, and selection reports.

Select **Flexible hinge mixture (MK_fold O23, 18 staples)** in the
**Replacements → Hinge type** dropdown to supply all
18 flexible hinges from that well instead of the individual flexible or rigid
hinges on the base plate. This option is shared across Book 1–5 and also works
without selecting any folding handles. Clearing a replacement set leaves the
hinge choice unchanged. Select another hinge type to stop using the mixture.
The hinge choice and mixture stock concentration are remembered.

The editable **Mixture total stock (µM)** beside the dropdown defaults to 100, using the sheet's total
concentration and the confirmed 18-staple mixture (the sheet's `#13` label is
outdated). The calculation assumes an equimolar mixture, so the default is
100/18 µM per staple. Each hinge follows the book-base target concentration;
the folding-handle target and replacement percentage do not change this pool.
Mixture transfers round **up** to the next configured increment (25 nL by
default), also meeting the minimum transfer. For example, 90 nL becomes 100 nL;
exact multiples stay unchanged. Picklist comments record the resulting per-staple
concentration, and mixing calculations use the rounded volume. The mixture
is included in picklists, mixing calculations, selection reports, and stored
runs. Replacements targeting any of its 18 hinge sites are reported as clashes.

**miRNA** loads `replacement_sheets/miRNA_replace.csv` from the supplied Source [3]
anchor sheet, using `Well` as the source well and normalized `Replace Well` as
the base replacement key. The source plate is `SourcePlate3[3]`. Independent
target, Smart common-lock, and previous-design panels use an 8×12 grid
aligned to PAINT R1: each anchor is placed at the R1 site with the same base
replacement well. The original name's p1/p2 denotes its page and is retained;
its page-local row/column suffix is not copied directly into the R1 grid.
Columns are displayed 12 through 1, matching the R1 panel. Names, sequences,
and source wells remain intact. Toehold Lock and miR-21-DNA are excluded.

In **Replacements**, choose **Hinge type**: **Flexible hinges (original
wells)** (the default), **Rigid center connectors (F19–H24)**, or
**Flexible hinge mixture (MK_fold O23, 18 staples)**. Each option includes 18 hinges and
excludes the other set. The choice is remembered and recorded with stored runs.
The base CSV uses `Hinge Type` and `Original Well Position` to associate the
alternatives with the same replacement sites, so replacements work with either
hinge type. Staple counts and mixing volumes use only the selected set.

The source plate map also shows six no-center-connector alternatives at
J19–J24, targeting J16, I16, C02, D02, L16, and K16 respectively. These source
wells and sequences are absent from the bundled `book_base.csv`, so this
option is not yet available in the picker.

Python 3.9 or newer is required. A standard Python installer from
[python.org](https://www.python.org/downloads/) includes Tkinter, which the app
uses for its desktop interface.

- From the main `picklist_generator/` folder on macOS: double-click `launch.command`. If macOS blocks the first launch,
  Control-click it, choose **Open**, then confirm.
- Windows: double-click `launch.cmd`.
- Linux: run `bash app/launch.sh` from the main folder. If Tkinter is not installed, install your
  distribution's `python3-tk` package first.
- Terminal: run `python3 app/picklist_app.py` from the main folder.

The launchers create a local `.venv` on first use and install `app/requirements.txt`
when their image-library import check fails. Image processing, plotting, and
research features use Pillow, NumPy, Matplotlib, and SciPy. After updating an
existing environment, run `python -m pip install -r app/requirements.txt` with that
environment active to install any newly required dependencies.
Generated files default to `generated_output/`.
Every successful generation creates a new date-and-time folder, for example
`generated_output/2026-08-10_14-32-07/`, containing that run's picklist and
mixing recipe. A numeric suffix is added if two runs occur in the same second.

On first launch, the app creates three local JSON files in `app/` automatically from the
bundled `.example.json` defaults:

- `config.json` stores the most recent output paths, the wells used by the last
  successful run, the pending wells for the next run, output root, destination
  plate name, transfer settings, and last successful run.
- `destination_plate_state.json` records transfer count, volume, and last-use
  time for every destination well used by a successful generation.
- `storage_state.json` stores each named run's picklist, mixing-recipe rows, and
  replacement-panel selection metadata in the persistent Storage queue.

At startup, the most recent output paths are restored. The destination-well
field defaults to the first unused wells on the current destination plate,
using the same number of wells as the most recent entry.

Immediately after successful generation, the destination plate state records
the transfer count and volume delivered to each used well. The destination-well
field then advances to the next unused wells, and both the completed and pending
well lists are saved in `config.json`.

Use **Destination starting well** in Run & Mixing Settings to override where
automatic destination allocation begins. For example, choosing C01 skips open
wells before C01 and fills from unused wells at or after C01. A starting well
already recorded as used is rejected. The override does not change normal
unused-well behavior on the next launch. Use **Start fresh plate** on the
Destination Plate tab to clear all recorded usage for the currently named
plate after confirmation. Existing output folders are retained.
Starting fresh also releases existing stored-run destination-well reservations
for that plate name, including in the RGB manual picker. Stored runs and export
files remain intact; new runs on the fresh plate reserve their wells normally.
Prepared RGB runs targeting that plate are invalidated and must be prepared again.
Barcode reservations are separate: **Experiment / pool** in RGB run settings
identifies samples decoded together, across plates. Use a new name for an
independent decoding experiment. A fresh destination plate does not release
barcode reservations or change the pool. Barcode compatibility is checked
before the destination-well picker opens.

Choose **Destination wells / plate** in **Run & Mixing Settings** or **RGB run
settings**: **384** (default, A01–P24) or **96** (A01–H12). These settings are
remembered independently. Well validation, automatic allocation, and the plate
grids use the selected size. **Max well volume** remains a separate volume limit.

RGB preparation fills additional destination plates automatically when a batch
needs more wells than fit on one plate. For example, 108 unique origami that each
need one well use 96 wells on the first 96-well plate and 12 on the second.
Designs needing multiple wells stay together on one plate, so a plate can hold
fewer than 96 designs. Existing usage and stored reservations are respected on
every plate. Names advance from `Destination[1]` to `Destination[2]`, etc.; a
custom name such as `RGB plate` continues as `RGB plate [2]`. Starting-well
restrictions apply to the first plate. The well picker opens once per plate;
cancelling any picker leaves usage and storage unchanged.

Multi-plate image batches export `picklist_plate_001.csv`,
`picklist_plate_002.csv`, etc. Each CSV targets one physical plate and contains
at most its selected number of destination wells. `image_manifest.json` maps
each file to its plate and designs. Single-plate batches retain
`picklist_combined.csv`; individual design picklists and mixing recipes are
always retained. Storage exports also separate picklists by plate and include
`destination_plates.json` when multiple plates are exported.

## Workflow

**Run & Mixing Settings** starts greyed out. Select replacements and click the
large green **Make Picklist** button at the bottom of Replacements to check for
clashes and open the settings. Empty or conflicting selections keep settings
locked. Changing selections or a replacement CSV locks settings again until
you click **Make Picklist** and pass the check.

1. Open **Replacements** and select wells in Yaritza Extensions, Aptamers, MB,
   PAINT P1, or PAINT R1. Grey wells do not have a corresponding
   row in the selected replacement CSV.
2. To generate an identification template from a replacement design, open its
   panel and click **Make template from this panel**. This transfers the exact
   selected-position pattern to **Origami Templates**. The editor starts with
   no predefined bit groups. Select any physical sites, enter a name, and create
   either a digital-bit group or an always-on alignment group. Repeat this for
   any encoding scheme; a digital bit may contain any number or arrangement of
   physical sites, so one missing extension need not become a complete bit
   error. Adjacent replacement
   columns use a uniform 10.909 nm pitch and adjacent displayed rows use a
   uniform 5.0 nm pitch. This makes the 12×8 outer-site span 120×35 nm.
   Up-extension panels use the mirrored physical
   orientation (left-to-right columns 12 through 1), while down-extension
   panels use columns 1 through 12. Both the interactive replacement sheets
   and their exported PDF reports use this physical pitch. The default 8×12
   grid and 20 nm image margin therefore produce a 160×80 nm
   raster footprint. Choose which digital groups are ON, then click **Save
   template PNG**. The PNG colors every rendered group differently for visual
   inspection; Paint Analysis removes those annotation colors before alignment.
   Upload the resulting bright-on-dark PNG in the paint-analysis Origami identification panel. The
   PNG embeds its x/y nanometres-per-pixel calibration, and a same-name JSON
   sidecar also records the physical dimensions, alignment strokes, logical-bit
   definitions and states, and expanded physical site list; it is documentation
   and does not need to be uploaded because the same metadata is embedded in the PNG.
3. Click **Check selections** at the bottom of the Replacements tab. Any
   selections targeting the same base well turn red with an × and are listed
   in the compatibility box. Use **Save selections PDF** to export one PDF
   report containing selected replacements from every used panel, including
   panels that are not currently visible. The PDF is saved automatically in the
   configured Generated output root.
4. Open **Run & Mixing Settings**. Confirm destination wells, volumes, plate
   names, and mixing inputs.
5. Click **Generate Preview**. This calculates the picklist and mixing recipe
   without writing files, recording destination usage, or advancing wells.
6. Open **Destination Plate** to see all recorded and stored plates in the list
   on the left, including overflow plates. Each row shows the plate name, format,
   and number of occupied wells (recorded usage plus stored reservations).
   Select a plate to inspect its map without changing the destination in
   Run & Mixing Settings. New plates appear automatically when runs are stored.
   Enable **Show all plates** above the list to display every plate map together
   in a scrollable grid. Maps arrange into columns when there is enough room.
   Single-click and double-click work on every map; the shared diagram below
   shows the selected well. Disable the option to return to the selected plate's
   full map and label editor.
   Use **Plate format** to toggle between **96 wells** (8×12) and **384 wells** (16×24).
   Other stored plates initially use their saved format; format overrides for those
   views last for the current session. For the destination currently configured in
   Run & Mixing Settings, the format remains shared and saved across launches.
   **Start fresh plate** clears the selected plate. Switching views preserves recorded well usage. Previously used wells,
   wells at capacity, and the wells currently entered in Settings have distinct
   colors. Click any well for its recorded transfer and volume details and the
   extension diagram from its stored run. Double-click a well to open its saved
   picklist, initially filtered to that plate and well. If several stored runs
   share a well, use the run dropdown above the diagram to choose one, then
   double-click the well or use **Open well picklist**. Wells without a stored
   run show an empty-state message. Drag the divider to resize the diagram.
   Edit its
   **Label** and **Used** checkbox, then click **Save well**. Uncheck **Used** to
   clear that well's recorded transfers and make it available again (for example,
   after deleting an unused picklist). Labels are saved per plate; a blank label
   shows the well address. Long labels are shortened on the map and shown in full
   in the editor. Labels do not change well addresses in generated picklists.
   To remove a plate, select it and click **Delete plate…**, then confirm.
   This removes its map, labels, recorded usage, and stored-run well reservations.
   Stored runs, barcode reservations, and exported files are kept. Deleted plates
   remain absent from both views after restarting. Saving or storing a new
   synthesis to the same plate name adds it back.
7. Review the previews under **Results**. Choose **Save picklist + recipe** to
   choose a parent location and enter a name for a new export folder containing
   the individual CSV files, or choose **Send to storage** and enter a run
   name without writing those individual files. Either action records the
   destination usage and advances the wells once. You can subsequently use the
   other action on the same preview without recording the transfers twice.
8. In **Storage**, click a row to see its saved extension diagram below the table.
   Choose an **Extension panel** for runs with multiple sets, including biotin.
   Filled sites show selected extensions; brightness reflects replacement percentage.
   Hover over a site for its sequence, percentage, and target concentration.
   Amber and purple outlines mark barcode bits and fiducials. Drag the divider
   above the diagram to resize it. **View saved picklist + recipe** opens its saved results.
   To revise a replacement run, double-click its row, press Enter, or select it
   and click **Edit in Replacements**. This returns to the existing **Replacements**
   tab with the relevant extensions already selected.
   Its saved selections, site percentages, concentrations, hinge and mixing
   settings are restored. Make your changes, click **Make Picklist**, and generate
   a new preview. In **Results**, click **Update stored run** to replace that same
   Storage row, picklist, recipe and diagrams. Its name and identity are retained,
   and destination usage is updated without counting the old transfers again.
   **Cancel edit** leaves the stored run unchanged. Export again after updating;
   previously exported files are not rewritten. This editor supports replacement
   runs with saved synthesis inputs; RGB image runs use the RGB Image workflow.
   Select individual runs (Command/Ctrl-click for multiple), or
   click **Select all**, then click **Generate combined picklist + recipe**. The
   transfer rows are concatenated into one picklist per destination plate, while each run keeps
   its own mixing-recipe CSV in the **mixing_recipes/** subfolder, with the run
   name in its filename. Manifest and barcode-map recipe links include this
   relative subfolder path. Batch reagent
   totals are also exported in **master_mix_recipe.csv**. Each export asks you
   to choose a parent location and name a new folder. All picklists, recipes,
   master-mix files and manifests are written into that folder. Existing folder
   names are rejected to protect earlier exports. Cancelling either prompt
   creates no export files. **Generated output root** supplies only the initial
   picker location for picklist saving.
   To supply fiducials, biotin, or other staples through a master mix, enable
   **Omit source wells supplied in master mix** before generating. In the chooser,
   filter by plate, well, or comments (for example `Fiducial` or `Biotin`), then
   click wells to toggle omission or use **Omit all shown**. Each choice identifies
   both the source plate and well and applies to all selected runs. Cancel stops
   the export. At least one transfer must remain in each run.
   Only exported copies are filtered; stored runs are unchanged. Each recipe
   reduces **Staple mix (from picklist)** and lists the omitted source stocks as
   separate **Master mix staple (200 uM)** rows, scaled to that recipe's staple
   aliquot and converted from the saved working-stock concentration to **200 µM**.
   These stocks use the saved staple buffer composition. TE, Mg, Na and water
   are rebalanced to preserve the saved final composition and volume. Runs
   without saved stock/mixing inputs must be regenerated before this conversion.
   The manifest records omitted transfers, 200 µM stock locations, and manual addition
   volumes; its transfer totals count only the remaining Echo transfers.
   **master_mix_recipe.csv** lists the summed manual reagent volumes, including
   every omitted staple's volume, 200 µM source plate/well, and original working
   source plate/well. Standard PAINT R1 and D-Biotin stock locations are matched
   by sequence; unknown 200 µM locations are explicitly left blank and identified
   by sequence and working-source reference. Remaining Echo staples are excluded
   from these manual totals. The **Common mix batch (uL)** column gives a shared
   master mix using the minimum amount of each ingredient needed by any run;
   **master_mix_per_run.csv** lists the individual top-ups. The **Total required**
   column sums common mix and top-ups; do not pool it when amounts vary by run.
   **master_mix_README.txt** gives the common aliquot volume and instructions.
   Totals count each stored run's recipe once, even when its Echo pool spans
   multiple destination wells. A second **Common mix batch 125% (uL)** column
   provides 25% extra of every common-mix ingredient, including the 200 µM staple
   additions. Prepare either the standard or 125% batch; keep the same per-run
   aliquot and individual top-ups. Standard totals and top-ups include no excess.
   Runs that reuse the same destination plate and well cannot be combined.
   Every combined export also writes **storage_manifest.json** and
   **barcode_run_map.csv**. The JSON preserves each selected run's name and ID,
   barcode as a string (including leading zeros), barcode schema and pool,
   destination plate/wells, saved selection percentages, synthesis settings,
   and links to its picklist and recipe files. RGB runs also retain their saved
   image-design metadata. The CSV provides one row per run/well with its run
   name, barcode, plate, and output filenames. Runs without saved barcode data
   are explicitly marked in the JSON and have blank barcode fields in the CSV.
   Re-exporting writes these manifests into a new named folder using the current
   selected runs and their current barcodes, including re-randomized assignments.
   Both files report the total picklist volume delivered into each destination
   well in nL and µL. The JSON also includes totals per run and per plate.
   These totals sum the exported transfers only; separately added mixing
   reagents and any pre-existing well contents are not included.
9. Use **Generate selections PDF** in Storage to create one large PDF for the
   selected runs. Every named run starts on a new page and includes all of its
   selected replacement panels. **Select all** includes every stored run. The
   PDF is saved automatically in **Generated output root**. **Save selections PDF** in
   Replacements also uses this folder.
10. Individual CSV paths are shown in Settings; after a combined generation,
   the Storage tab reports its output folder and a confirmation shows the
    full path.

### Copy and paste stored runs

To move existing runs while keeping their barcode identities, select them in
**Storage** and click **Reassign destinations…**. Choose the first plate name,
96 or 384 wells per plate, and a starting well. Runs are assigned in Storage
order, skipping occupied wells and continuing onto numbered plates. The 96-well
plates fill down columns: A01–H01, then A02–H02, through A12–H12. A run that
uses several wells stays on one plate. For 240 single-well runs, three empty
96-well plates receive 96, 96, and 48 runs.

Review the plate allocation and save. Run names, barcode identities, RGB batch
metadata, transfer volumes, and recipes are preserved. Old reservations are
released, new destinations are saved in Storage and the barcode registry, and
the destination diagrams use the new plate sizes. A backup is saved under
`reassign_backups`; cancellation or a save failure leaves the original state.
Export again from Storage to get updated picklists, manifests, and RGB alignment
templates. Previously exported files are unchanged. An old prepared batch in the
RGB tab is cleared so it cannot export stale destination assignments.

In **Storage**, select one or more rows and click **Copy selected**, then
**Paste at new wells…**. With the table focused, ⌘C/⌘V on Mac or Ctrl+C/Ctrl+V
on Windows/Linux perform the same actions. The copied rows stay in the app's
clipboard until another copy or until the app closes, so you can paste repeatedly.

For existing 8-bit runs, select rows and click **Re-randomize barcodes…** to
replace their barcodes in place using the full 256-code pool. Selected rows'
old codes return to the pool; unselected runs and other active reservations
remain protected. Random reassignment can choose a row's previous code again.
The app rebuilds picklists, recipes, diagrams, and plate usage while preserving
other replacement percentages and keeping biotin/fiducials ON. Transfers must
fit within the existing wells; if the proposed codes need more space, nothing
is changed and you can try again or use copy/paste for new wells.
After confirmation, a backup of Storage, plate usage, and the registry is saved
under `rerandomize_backups` beside the state files. Repeated reassignment replaces
the selected reservations instead of accumulating unused reservations. Export
new picklists after reassignment; previously exported files are unchanged.
The next Storage export regenerates the image manifest/codebook, barcode map,
pixel assignments, and alignment-template PNGs/JSON using the new codes. RGB
colors, XY placements, image intensities, and saved preview/alignment settings
are preserved during barcode-only changes. Cached batch codebooks are refreshed
even when only part of a batch is reassigned. Any old prepared batch in the RGB
tab is cleared; export the updated bundle from Storage and load its new manifest
and matching templates together in PAINT Analysis.
Progress windows show the current run and completed-row count while preparing
barcodes, then backup and save progress after confirmation. The work runs in
the background so the window stays responsive. Wait for it to finish before
closing the app or starting another reassignment.

Paste opens a destination dialog, defaulting to the first copied run's plate
and plate size. Choose a plate name, **96** or **384**, and a starting well.
The following picker lets you assign wells automatically or manually. Occupied
and reserved wells, including the originals' wells, are unavailable. Batches
continue onto additional named plates when necessary, keeping each run's wells
together. Cancelling any dialog leaves Storage and plate usage unchanged.

Each pasted row is an independent stored run with a unique ID and a name such
as `Sample (copy)` or `Sample (copy 2)`, with a freshly assigned barcode. Image
and non-barcode replacement patterns are preserved. Barcode transfers, mixing
recipes, and required wells are recalculated from the saved synthesis inputs.
Destination plate/well fields are rewritten throughout the picklist. The original rows and
their saved files stay unchanged; export the copied rows from Storage to create
their new CSVs. Pasted destinations are recorded and reserved immediately.

Use the **Replacement %** dropdown in the paste dialog to choose a new
replacement fraction for the selected sites in every copied run. The available
levels use the same calculation as Replacements, based on each stored site's
original/replacement source volumes and saved minimum transfer and droplet
increment. Barcode bits, fiducials, and biotin staples are excluded from this
percentage change and its available-level calculation. Biotin staples are always
100% in pasted runs, including when copying an older row with partial biotin.
**Keep original** preserves the other sites' existing percentages, including mixed percentages. If no
common editable level is available, only **Keep original** is offered.
The original and replacement staple volumes are both recalculated using the
saved targets and stock concentrations. Mixing recipes and the number of
destination wells are recalculated too. The original final synthesis volume,
minimum transfer, transfer increment, and maximum well volume remain in effect.
Percentages requiring incompatible droplet volumes or an infeasible recipe are
rejected before any copied runs or reservations are saved.

The percentage override leaves barcode sites binary and alignment sites ON;
the fresh barcode assignment determines the new bits. For RGB runs, the override changes
only image replacement sites selected in the original run; originally off image
sites and the mandatory D-Biotin additions stay unchanged. Changed copies retain
their image-site metadata with updated fractions and transfer volumes, but drop
predictions calculated for the original intensities. A site changed to 0% can
be changed back on in a later copy.

Newly generated runs save the source details and mixing inputs needed for these
edits, so later changes to source CSVs or live app settings do not affect them.
Older stored runs without complete saved synthesis inputs and barcode ON/OFF
sources must be generated and stored again before pasting. The app rejects an
incomplete copy instead of retaining its old barcode or guessing transfers.

All pasted runs receive codes unique across every barcode in Storage, regardless
of experiment name, and across the other copies in the batch. Active registry
reservations in the original experiment are also respected. Each copy's barcode
is chosen randomly from the available codes, rather than in numeric order. A new manual run
without an assigned barcode saves the configured barcode schema/source so that
its copies can receive codes. RGB copies retain their original image geometry,
colors and image-site fractions, while updating their bits, barcode code,
selection report and source transfers. Even-parity layouts keep even parity.
The **Barcode** column in Storage displays the actual assigned code.

The entire paste is checked before saving. If no unused codes remain, no copies
or reservations are saved. The error reports how many copies could fit and
separates codes blocked by Storage/clipboard, older pool reservations, and the
pending batch. Removing a copy from
Storage does not release its recorded destination usage or barcode reservation.
In **Replacements → Registry…**, enable **Show only active reservations absent
from Storage** to review older runs. **Release reservations absent from Storage…**
can release them together after confirmation. Release them only when those
samples no longer need barcode protection in that pool. The operation keeps
Storage codes protected and retains released records in the audit log.

### Custom logical-bit encodings

The Origami Templates tab includes a visual group editor plus **Load bit schema
JSON** and **Save bit schema JSON**. There are no default groups. A schema may
use any physical grid dimensions, number of bits, bit names, and site
groupings. Physical coordinates are one-based `[row, column]` pairs.

```json
{
  "format": "paint-analysis-logical-bits-v1",
  "physical_rows": 4,
  "physical_columns": 6,
  "alignment_groups": [
    {"id": "anchor", "physical_sites": [[1, 1], [1, 2], [2, 1]]}
  ],
  "logical_bits": [
    {
      "id": "bit_a",
      "label": "Bit A",
      "physical_sites": [[2, 3], [2, 4], [2, 5]],
      "evidence_sites": [[2, 3], [2, 4], [2, 5]]
    }
  ]
}
```

`physical_sites` controls what is rendered when a bit is on.
`evidence_sites` controls which of those sites Paint Analysis aggregates when
measuring the bit and may omit ambiguous intersections. If omitted, it defaults
to `physical_sites`. Alignment groups are always rendered and never classified.
Physical sites may belong to more than one group. Their PNG colors blend, and
their physical state follows union/OR semantics: the site is bright when any
active group contains it. Paint Analysis does not use a shared bright site as
negative evidence against an overlapping group that is OFF.
Selecting a group in the table loads its sites into the physical-grid editor.
Use **Toggle bit ON/OFF** to choose whether a digital group is present in the
current template; alignment groups are always present. Saved template PNGs add
`active_logical_bits` and stable per-group display colors to the embedded copy
of the schema.

Each replacement row identifies a base `Replace Well`. The generator removes
that base well and substitutes the replacement sheet's source well. Selecting
two replacements for the same base well is rejected. Transfers are assigned to
destination wells in order, up to the configured volume capacity.

The mixing fields retain the notebook's comma-separated vector format. The
**Base staple** concentration applies to the base source plate; replacement
stock concentrations are defined separately per tab. The staple buffer values
(xTE, Mg, Na) remain shared across staple stocks; LowConc uses the same buffer
composition as the other plates.

**RGB Image and Run & Mixing Settings use the same mixing calculator.** It fixes
the staple/scaffold volumes, then jointly balances TE, Mg, and Na using the
composition entered for every stock. This includes salts carried by DNA stocks
and TE/salts carried by other buffer stocks. Non-1× TE targets are supported.
Water fills the remainder to the requested final volume.

Preparation rejects nonfinite/negative inputs, missing stocks required for a
nonzero target, DNA/buffer volumes exceeding the final volume, carried components
already exceeding a target, and stock combinations that cannot reach all three
buffer targets with nonnegative additions. Zero buffer/scaffold targets are valid
when stock carryover permits them. Redundant stock compositions are supported;
when multiple recipes work, the calculator chooses the least added stock volume.
Existing checks also enforce available staple-pool volume and Echo transfer/well
constraints. Mg/Na/TE stocks must contain 0 nM DNA. The shared staple-buffer
composition must describe all staple sources; separate buffers per staple plate
are not represented by the current inputs.

## Repository contents

- `picklist_app.py` — Tkinter desktop interface
- `picklist_core.py` — CSV parsing, replacement, transfer, and mixing logic
- `selection_report.py` — dependency-free PDF selection-report renderer
- `template_generator.py` — dependency-free grayscale PNG barcode-template renderer
- `logical_bit_schema.example.json` — editable arbitrary logical-bit schema example
- `app_state.py` — persistent configuration and destination usage helpers
- `config.example.json` — clean first-run configuration defaults
- `destination_plate_state.example.json` — clean, unused plate-state example
- `storage_state.example.json` — clean persistent-storage example
- `config.json` — local user defaults and recent-run metadata, created at runtime
- `destination_plate_state.json` — local destination-well usage, created at runtime
- `storage_state.json` — local stored-run queue, created at runtime
- `replacement_sheets/` — all bundled source/replacement CSV files
- `launch.command` / `launch.cmd` / `app/launch.sh` — platform launchers
- `tests/` — logic regression tests

The `.venv/`, generated CSVs, `config.json`, `destination_plate_state.json`,
and `storage_state.json` are intentionally ignored by Git. This keeps
each user's paths and plate history private. Commit the example JSON files so a
fresh clone always starts with an unused destination plate.

### Template image orientation

The Origami Templates editor, preview, and new PNG exports display columns
C12 → C1, matching PAINT R1 replacement ordering. Column/site IDs and logical
schemas retain their canonical numbering; changing the display does not rename
sites or bits. PNG embedded metadata and the JSON sidecar both record
`image_mirrored_x: true`. The renderer can also export canonical images with
`image_mirrored_x: false`.

Paint Analysis uses this flag to avoid reflecting an already mirrored image.
Legacy calibrated images without the flag retain the previous import behavior
(horizontal reflection). Logical sites and column offsets remain canonical in
both export orientations and are transformed independently by analysis.

### Color and shift encoding

R1 R, R1 B, and R1 G have X-shift and Y-shift dropdowns. States 0, 1, 2,
and 3 map to off/off, off/on, on/off, and on/on respectively. X uses bits
3–4; Y uses bits 5–6. These state numbers do not yet specify physical shifts
or change PAINT analysis.

Bits 1–3 occupy H01/H03/H05 at C11, C09, and C07. Bits 4–6 occupy
H11/H13/H15 at C11, C09, and C07. Bits 1–2 are fixed by the color tab:
red is on/on, blue is on/off, green is off/off. Encoded sites cannot be
toggled individually; image sites remain independently selectable.

Enable **Include this color in run** to include a color design. Selecting an
image site or choosing a shift also enables it. Unused color tabs start disabled.
**Clear set** disables that color and resets both shifts to state 0. The fixed
color-code highlights remain visible even when the color is excluded from the
run or cleared; red shows bits 1 and 2, blue shows bit 1, and green shows neither. Shift states
are included in the selection metadata saved with runs. Existing compatibility
checks still apply to overlapping replacement sites across enabled tabs.

### RGB images → selectable barcode bit counts

Choose **Image mode → Black & white** for a single grayscale channel using the
**Grayscale concentration** control. The green/blue controls are hidden, and
the design inspector uses neutral grayscale and a single gray-level column.
The physical source remains R1 R internally. Switching back to RGB restores
the three color controls. Each tile uses one design/barcode,
instead of three in RGB: the same 48 barcodes can encode 48 grayscale tiles or
16 RGB tiles. All barcode bits identify tile position; capacities are 64 tiles
at 6 bits, 128 at 7 bits, 256 at 8 bits, and 384 at 9 or more bits (the current
batch limit). Only tile layouts appear in the encoding dropdown.
Color inputs are converted to luminance; this mode retains gray levels rather
than thresholding to binary pixels. Previews are neutral grayscale and physical
picklists contain only the single selected R1 R channel. The image mode is
restored with the saved encoding scheme. Large mosaics automatically use chunked
alignment for expected previews, finite-count examples, optimization, and exports.
The 252-tile layout works at the original FWHM and alignment-error settings.
Only extreme output resolutions or unusually broad error distributions can still
exceed the output/cache budget. In that case, the app
automatically renders a Gaussian-only preview in the background at the requested
FWHM. The preview is labeled as ideal alignment. Gaussian overlap optimization and
its before/after panels remain active when enabled; only alignment uncertainty
is omitted. Exported metadata records the limitation. Tile designs remain
available for preparation and export.

Open **7. RGB Image** and choose **Barcode bits**: **4, 5, 6, 7, or 8**.
The selection applies immediately and stays synchronized with Replacements.
Schema and visual-template imports must use one of these supported counts.
Counts below 4 and above 8 cannot be selected, imported for new designs, or
used when pasting new syntheses. Historical barcode records remain readable.
Unsupported saved selections reopen with a supported count.

The encoding dropdown offers fixed-color and joint-color rectangular tile schemes.
Fixed-color codes reserve two bits for color; joint codes allow
up to `floor(2^bits / 3)` positions. Tile counts never silently increase the bit
count. The maximum tiles per color are 5, 10, 21, 42, and 85 for 4–8 bits,
respectively. Each tile uses one red, green, and blue design, so 4 tiles produce
12 runs and 16 tiles produce 48 runs. **Grid (columns × rows)** selects the
rectangular arrangement. Shift schemes are excluded from this dropdown;
saved shift schemes within the supported bit range remain readable.
Each encoding choice shows estimated usable pixels, total RGB pixels, sampling
dimensions, and run count. The selected layout repeats these counts beneath the
controls. Each RGB pixel is counted once, not three times for its color channels.

Encoding schemes and grid choices are ordered by estimated usable RGB pixel
locations, highest first. The ranking uses the uploaded image's aspect ratio,
the active canvas, and the best origami orientation for each layout. With black
padding, it discounts the padded area; crop and stretch use the full sampling
grid. Before upload, a square image is assumed. Naturally black image content
is not discarded by this capacity estimate, and uneven sampling uses average
density. Selecting a scheme still uses its existing automatic orientation.

Changing either control rebuilds the image preview and invalidates prepared runs;
the selected layout is remembered across launches. The original color bits are
preserved in six-bit layouts. Seven-bit schemes use a joint color/tile codebook. For 6×6, codes 0–35 are red, 36–71 green, and 72–107 blue;
within each color, tiles run left to right, then top to bottom. All seven bits
encode the combined identity; none are reserved as fixed color bits. Existing
layouts within the supported range keep their original encoding.
For 43–85 tiles, select eight-bit barcodes and a joint-code layout. Every
rectangular factorization of the selected count is available. At 85 tiles per
color, the batch has 255 RGB runs. On 96-well plates, one well per run requires
three plates and three plate picklists.
A seven-bit template applied to a direct tile layout automatically switches it
to the matching seven-bit joint scheme.

To create or edit the RGB barcode **visually**, click **Edit in Origami Templates…**
in RGB Image. This loads the current bit-count mapping into the existing
Origami Templates editor. Select a group, change its selected lattice sites, and
click **Update group**. Use **Digital bit** groups named **Bit 1**, **Bit 2**, etc.
for barcode bits; use **Alignment-only** groups for permanent fiducials.
Click **Apply to RGB Image** in the Templates tab when ready. You can also use
**Use Origami Templates** from RGB Image to apply a schema already in the editor.

Keep an **8-row × 12-column** physical grid: template **R1–R8** map to
**H01,H03,…,H15**, and **C1–C12** map directly to physical **01–12** even though
the display mirrors the columns. Use 4–8 digital groups, matching
the selected RGB scheme. Numbered Bit labels preserve ordering after edits;
legacy schemas with entirely unnumbered labels use their logical-bit list order.
Template bit ON/OFF checkboxes are preview choices; the RGB encoding determines
those bits for each design. Dark alignment groups do not create ON pixels.

**Load schema…** now also accepts files from **Save bit schema JSON…** in Origami
Templates, plus template metadata files containing a `logical_model`. You do not
need to edit JSON manually. RGB still validates barcode/fiducial overlaps and
requires analog fiducial rows to be excluded from the active canvas first.

Use **Barcode site schema (12–07)** in RGB Image to change which physical
sites carry each barcode bit. **Save schema…** exports the current mapping;
edit the JSON and use **Load schema…** to apply it. **Reset to standard** restores
the original mapping. A complete starting file is `barcode_schema.example.json`.
The schema is stored in configuration and copied into image manifests; reports
include the selected bit-to-site mapping. Applying a schema invalidates prepared
runs and updates previews, comparisons, and subsequent picklists. **RGB Image and
Replacements share the bit count, bit-to-site mapping, and permanent fiducials.**
Changes in either tab update the other. Each bit count remembers its own layout
and RGB canvas, so switching counts preserves previously configured lower-bit
layouts. Existing configurations use the RGB layout when reconciling the two tabs.

The standard **8-bit** layout uses two physical sites per bit:

| Bit | Column | H positions |
|---|---|---|
| 1 | 11 | H01, H03 |
| 2 | 11 | H13, H15 |
| 3 | 10 | H07, H09 |
| 4 | 09 | H01, H03 |
| 5 | 09 | H13, H15 |
| 6 | 08 | H07, H09 |
| 7 | 07 | H01, H03 |
| 8 | 07 | H13, H15 |

Its three permanent fiducial pairs are **H07/H09 in column 12** and
**H01/H03 plus H13/H15 in column 01**. The column-12 corners are unused.
RGB uses columns **06–02** for image pixels in this layout; column 01 is
reserved for fiducials. The previous generated 8-bit layout is migrated
automatically; explicitly customized 8-bit layouts are retained.

The JSON has `version: 1`, a `name`, and bit-mapping arrays: `six_bit`, `seven_bit`,
`bits_4`, `bits_5`, or `bits_8`. Legacy files may also contain unused `nine_bit`
mappings, but nine bits cannot be selected for new runs. Each active array contains
exactly that many entries of the form
`{"bit": 1, "sites": ["H01-11", "H03-11", "H05-11"]}`.
`H01-11` identifies the H01 position on displayed row 11. A bit can use one or
more sites; every assigned site follows that bit's binary 0%/100% state.
Use H01, H03, H05, H07, H09, H11, H13, or H15 with rows 07–12. Sites cannot be
repeated within a bit mapping. Omitted families use their standard
mapping. Unknown fields, incomplete bit lists, and analog-row sites are rejected.

Permanent fiducials are specified with an optional **`always_on_sites`** list:

```json
"always_on_sites": ["H07-12", "H09-12"]
```

Add that field to a barcode schema, or load the complete
`barcode_schema.fiducials.example.json`. These sites receive **100% replacement
in every RGB origami design**, independently of color, position bits, image
intensity, or optimization. They use each design's replacement plate and plate
target; they do not select a separate fixed-color source. Gold rings identify
them in the origami preview. They appear in picklists and export metadata but
are excluded from the analog-image Gaussian prediction, like barcode sites.

Fiducials must not overlap a barcode site in the selected encoding family.
A selected layout is not checked against unused bit mappings. Conflicting custom layouts can be previewed but cannot be prepared. They may use
unused sites on rows 12–07, or sites on excluded analog rows 06–01. For example,
exclude analog row 01 before loading a schema containing `H01-01`. The app
rejects preparation if an active analog row overlaps a fiducial.
The standard 8-bit schema includes the fiducials above; other standard layouts
have no permanent sites. Older custom schemas remain valid.

The standard six-bit mapping is:

| Bit | Displayed row | H positions |
|---|---|---|
| 1 | 11 | H01, H03, H05 |
| 2 | 09 | H01, H03, H05 |
| 3 | 07 | H01, H03, H05 |
| 4 | 11 | H11, H13, H15 |
| 5 | 09 | H11, H13, H15 |
| 6 | 07 | H11, H13, H15 |

The schema changes the physical sites, not the logical encoding. Fixed-color
schemes retain R=11, B=10, G=00 for bits 1–2; the remaining bits encode position.
Joint schemes encode color and position together. The geometry/codebook exported
with each batch records the exact bit meanings for its selected scheme.

Use **Active analog rows** in RGB Image to select any nonempty subset of
**06, 05, 04, 03, 02, 01**. All six are enabled initially. Unchecking **01**
changes each origami from **8×6 to 8×5 image pixels**. The top-page barcode
rows **12–07** and the number of designs stay unchanged. Excluded sites retain
original staples and receive no image replacements; the design preview marks
them with a gray slash. Interior exclusions preserve physical gaps between sites.
Selection changes rebuild sampling, tile overlays, predictions, and comparisons,
invalidate prepared runs, and apply to optimization, reports, and exported batches.
The active rows are saved across launches and recorded in export metadata.

For layouts with multiple local shifts per tile or larger barcode budgets,
choose an **Encoding scheme**. The tile-count control then shows **Use encoding scheme**:


| Scheme | Image size | Pixel spacing (nm) | Designs | Default destination wells |
|---|---|---|---|---|
| 4×4 (original) | 24×32 | 2.475 × 1.275 | 48 | 144 |
| 6×3 (nearly square pixels) | 36×24 | 1.65 × 1.70 | 54 | 162 |
| 7×3 (maximum capacity) | 42×24 | 1.4143 × 1.70 | 63 | 189 |
| 5×4 | 30×32 | 1.98 × 1.275 | 60 | 180 |

The original scheme preserves the existing two color bits, two X bits, and two
Y bits. The other three schemes use all six bits jointly:
`code = channel_index * x_states * y_states + y_shift * x_states + x_shift`,
with R=0, G=1, B=2 and bit 1 most significant. Each uses codes 0 through
`design_count - 1`; the remaining six-bit codes are reserved. For example,
7×3 uses codes 0–62 and reserves 63. The physical locations of all six bit
groups stay unchanged. In joint schemes, individual bits do not have fixed
color or axis meanings.

Switching schemes re-bins the original image, updates pixel spacing, previews,
pixel outlines, and batch size, and invalidates any prepared batch. The selected
scheme is remembered across application launches. The manual color tabs retain
their original encoding; this selector applies to the RGB image workflow.
Exports and stored designs include the scheme ID and complete decoding table.

Choose **Upload RGB image** and a fitting mode. Click **Compare original schemes**
to see all four options side by side, with each binned image above its predicted
Gaussian RGB reconstruction. Every preview uses the same physical field and display scale;
the cards list image resolution, design count, and pixel spacing. The comparison
updates with image, rotation, fit, base volume, and plate default changes.
Click **Use this scheme** on a card to apply it. Opening the comparison does not
prepare runs or change an existing prepared batch.
PNG, JPEG, TIFF, BMP, and WebP are supported. Import honors EXIF orientation
and composites transparency onto black. Use **Origami left 90°**, **Origami right
90°**, or the **Origami rotation** dropdown (0°/90°/180°/270° clockwise) to rotate
the origami under an upright image. The source image is never rotated beyond
its EXIF orientation. Quarter turns swap the field to 40.8 × 59.4 nm and swap
the displayed pixel dimensions and pitches. The upright image is fitted and
binned into this rotated field, then mapped back to the origami's staple sites.

The barcode diagram, row/column labels, affected-pixel outlines, and comparison
previews follow the rotated origami. Changing orientation refreshes previews
and requires preparing the batch again. Exports and storage explicitly record
`origami_rotation_degrees_clockwise` and a zero additional source-image rotation.
**Fit with black padding** preserves
all image content; **Center crop** fills the field without distortion; **Stretch**
uses the whole image but changes its physical aspect ratio.

The image field uses C6–C1 from left to right and H01–H15 from top to bottom.
Horizontal site pitch is **9.9 nm**, and vertical site pitch is **5.1 nm**.
All schemes cover **59.4 × 40.8 nm** when measured at pixel-cell boundaries.
Pixel pitch equals site pitch divided by the selected axis’s shift count. The
original 4×4 scheme has a center span of **56.925 × 39.525 nm**; other schemes
record their own center spans in the manifest. Previews preserve this
physical aspect ratio. Fitting occurs in physical space before area averaging.
The C7–C6 boundary gap is outside the image field and is retained in origami
coordinates; it is not added to the image pixel pitch.

For site row index `r`, column index `c` (C6 is index 0), and shift states `sx`,
`sy`, the image pixel is `(x_states*c + sx, y_states*r + sy)`. Positive shifts
point right and down. Each pixel appears exactly once in each of the three
color channels. Every design still contributes 48 image sites (6×8).

By default, sRGB values are decoded to linear-light intensity and rounded to the
nearest achievable replacement fraction. A display value of 128 corresponds to
about 21.6% intensity, not 50%. **R1 R, R1 G, and R1 B target (nM)** fields
in RGB Image control the RGB targets; there is no additional RGB excess control.
Each target now shows its available replacement percentages, recalculated live
from final synthesis volume and both original/replacement stock concentrations.
Only splits with both transfers on the 25 nL grid are listed. For 100 µL and
20 µM stocks on both sides: 5 nM allows 0%/100%, 10 nM allows 0%/50%/100%, and
25 nM allows 0%/20%/40%/60%/80%/100%. With a 200 µM original stock, 5 nM instead
allows only 100% replacement (the 0% original transfer would be 2.5 nL), so RGB
reports that both binary endpoints are unavailable. Image quantization uses the
same stock-aware droplet constraints.
Changing a color's plate default immediately rebuilds its image assignments,
previews, and open comparisons, and invalidates prepared runs. Manual per-site
percentage/concentration overrides do not replace the image assignments.

RGB calculates each source volume independently. For final volume `Vfinal` in µL,
book-base target `Cbase`, and base stock `Sbase` in nM:

- Base transfer: `1000 × Vfinal × Cbase / Sbase` nL.
- Original competitor: `1000 × Vfinal × Crgb × (1 − f) / Sbase` nL.
- PAINT replacement: `1000 × Vfinal × Crgb × f / Srgb` nL.

Every nonzero transfer must meet the configured minimum and be a multiple of the
configured increment; zero means no transfer. These constraints apply to both
sides of a replacement, standard body staples, and biotin. They also apply to
optimized assignments and reports. Increasing synthesis volume preserves targets
and can create more replacement levels. If minimum exceeds increment, available
levels can have gaps; assignments use only feasible levels.

**Biotin target (nM)** independently controls all eight D-Biotin staples. It is saved
with RGB settings and initially inherits the previously saved book-base target
(or 50 nM for new configurations). Changes to final volume or base stock do not change the biotin target. Its
transfer is `1000 × Vfinal × Cbiotin / Sbiotin` nL, using the separate 20 µM
D-Biotin stock by default. Increased volume is included in well allocation and
mixing feasibility checks. Changing the target requires preparing runs again.

Base volume is read-only; **Transfers per source** is no longer an RGB input.
The calculated volume includes all droplets in one transfer per source/site.
Both portions must satisfy the configured minimum and increment. The app reports incompatible settings
rather than silently rounding targets. Image intensities still round to the
nearest achievable replacement fraction. At 200 µL, a 50 nM RGB site can split
50/50 into 25 nL original from 200 µM stock plus 250 nL replacement from 20 µM stock.
Scaffold volume is calculated from the requested final volume, scaffold target,
and scaffold stock (editable under **Sources & mixing…**).

Barcode sites use the same plate target but always encode 0% or 100%, independently
of image intensity. By default, all six bits use three-extension groups; the barcode schema can change these sites. Other base
staples retain the base transfer volume. Image previews still model fractional
occupancy with the existing equal-channel-brightness assumption; these are not
absolute concentration-to-fluorescence calibrations.

The **Predicted RGB — Gaussian overlay** is formed by summing image-site signals
from every encoded design after applying its XY shift and RGB pseudocolor. Each
site contributes a circular Gaussian in physical nanometer coordinates, with
integrated signal proportional to its quantized replacement fraction. Barcode
sites are excluded from this image-region reconstruction. It is not a mosaic
of colored pixels or a separately normalized image for each design.

**Gaussian FWHM (nm)** is adjustable and defaults to **7.5 nm**. FWHM is the full
width at half maximum; the corresponding sigma is FWHM / 2.35482. Gaussians have
unit integral before multiplying by replacement fraction, so widening the blur
spreads signal without increasing its total amount. Overlap adds signal and
mixes colors. The field is sampled at 0.15 nm or finer for very narrow Gaussians,
and tails outside the displayed image field are cropped.

**Exposure** uses the same linear gain across all colors and comparison schemes.
No image or channel is independently normalized to its brightest pixel. The
fixed white reference is the mean density of a fully populated original 4×4
sampling lattice at 100% replacement. **Equal total signal across encoding
schemes**, enabled by default, weights each design by 48 / design count. This
prevents denser encodings from becoming brighter merely because they contain
more designs. Disable it to retain equal per-design weight; the displayed clipping percentage
makes this visible. The raw exported density retains values beyond the PNG's
white level.

This is an expected-signal model with equal representation of every design,
equal channel brightness, and perfect alignment. The FWHM can approximate your
measured effective blur; the preview does not simulate stochastic binding,
background, localization counts, or alignment errors separately.

Inspect the binned image and Gaussian reconstruction side by side, then choose
any design to see its barcode and per-site RGB values,
replacement percentages, and original/replacement transfer volumes. After preparing
runs, the inspector's **Prepared picklist** tab shows every actual transfer for the
selected design, including source and destination plates/wells, sample comments,
and volume in nL. Its **function** column identifies `standard body`, `biotin`,
`PAINT extension`, or `body-PAINT competitor`. Competitors are retained original
staples at the design's PAINT sites, including 0% replacement sites. Classification
uses logical replacement keys and actual source wells, including relocated bases.
PAINT extensions and body-PAINT competitors also show their origami helix and row
in the function column, for example `PAINT extension (H13, 02; image site)`. PAINT extensions identify
whether each location is an image site, barcode site, or fiducial site. The **Image sites** table uses the same helix and row locations.
Selecting a row in **Image sites** or a located transfer in **Prepared picklist**
highlights that helix and row with a cyan square on the design. The highlight
follows the displayed rotation. Standard body and biotin transfers use the source
sheets’ logical replacement keys to locate their sites, including relocated base
wells. Body staples without a mapped grid location show `Location unavailable for
this staple` instead of a highlight.
The adjacent **Prepared mixing recipe** tab shows the selected design's reagent
volumes in µL, explicitly identifying the required pooled staple-mix volume.
A second table sums actual picklist transfers into each destination well and
shows its collected staple-mix volume in µL. Pool these wells for that design;
the displayed recipe applies once to the pooled design, not once per well.
The summary compares required and collected staple mix and shows final synthesis
volume. Both tables follow the design selector and clear when preparation is invalidated.
Changing run settings clears this table until runs are prepared
again. The image
workflow creates independent runs rather than combining the three color tabs
into a single origami mixture. Manual designs remain available separately.

**RGB run settings** are saved independently of **Run & Mixing Settings**; manual
settings are never imported into RGB. Destination plate, maximum well volume
(default **12.5 µL**) and synthesis inputs are visible directly in RGB.
**Sources & mixing…** exposes the base/RGB source CSVs and stocks, RGB source plate
name, source plate type, hinges, mixing stocks and desired recipe, and output folder.
Calculated base volume and per-color targets remain above these controls; **Start at well**
remains beside **Prepare runs**. All are saved for the next launch. The maximum
well volume limits picklist transfers, excluding reagents added afterward.
Each recipe uses all dispensed staples at the requested final synthesis volume.
Changing RGB settings clears prepared
runs; editing manual settings leaves them intact. Both workflows still share
plate usage records and stored runs to avoid assigning occupied wells.

**Prepare N runs** automatically exports PAINT Analysis alignment templates when
**Automatically export PAINT alignment templates when preparing runs** is checked
(unchecked by default). Use **Open alignment templates** beside that checkbox to
open the resulting folder under the output root:
`rgb_alignment_templates/<batch ID>/`.

- `barcodes/`: one calibrated PNG and JSON sidecar per prepared design, containing
  its ON barcode sites and permanent fiducials. Analog image pixels are excluded.
- `fiducials/`: shared fiducial-only PNGs and JSON sidecars when fiducials are defined.
- `manifest.json`: maps each template to its design name, barcode, color, shifts,
  orientation, and allocated destination wells; records the schema and geometry.
- `barcode_schema.json`: the barcode/fiducial schema used for this batch.

Load PNGs from `barcodes/` into PAINT Analysis for barcode classification; use the
fiducial-only references for fiducial alignment. PNGs embed the same physical
calibration, mirrored-column convention, and logical-bit metadata as templates
saved from Origami Templates. They remain in the full origami coordinate frame,
not the rotated composite-image frame. All-off designs with no fiducials have
no bright alignment sites and are explicitly listed as skipped in the manifest.

**Save image batch…** also includes an `alignment_templates/` folder generated
from the prepared snapshot, even if automatic export is unchecked. Preparing or
exporting templates does not commit plate usage. Export errors leave prepared
runs available; saving the image batch retries template export. The automatic
export preference is remembered across launches.

Use the controls in **RGB Image** to configure the base plate, hinge type,
destination plate, capacity, synthesis volume, and concentration targets. RGB ignores all manual run and
mixing fields. Its editable recipe defaults to 100 µL, 10 nM scaffold, 1× TE,
12 mM Mg, and 5 mM Na, with independent book-base and RGB targets. **Prepare N runs**
opens a destination assignment popup. Choose **Assign automatically** to allocate
unused wells at or after the indicated starting well, skipping wells
already recorded or reserved by stored runs. A design can span multiple wells;
no well is shared between designs. Well counts depend on the 25 nL base transfer
default, each color’s plate target, stock concentrations, image fractions, and
capacity. Preparation validates all picklists and recipes before changing storage
or plate usage.
Changing image, fit, volumes, source sheets, or run settings invalidates a
prepared batch and requires preparation again.
Choose **Assign manually** to click wells on the selected 96- or 384-well destination plate. Each
click assigns the next run well; the popup shows the run name and numbers selected
wells in assignment order. Occupied wells are unavailable. Hover over a selected
well to review its run, click it again to remove it, or use **Undo last** /
**Clear selection**. Runs that span multiple wells receive a separate selection
for each well. Click **Use selected wells** after assigning all required wells.
Cancelling leaves any previously prepared batch intact.

**Save image batch** asks for a parent location and a new folder name, then saves
the complete batch there, including `image_manifest.json`. Existing folder names
are rejected; cancelling either prompt leaves the prepared batch available.

**Generate combined picklist + recipes** in Storage also exports the complete
RGB image bundle whenever selected runs originated from an RGB image. You do not
need to return to the RGB tab or use **Save image batch** separately. It includes
`image_manifest.json`, `alignment_templates/`, `pixel_assignments.csv`, binned and
quantized previews, Gaussian previews/density arrays, and saved alignment simulation
previews when available. Mixing recipes remain in `mixing_recipes/`, and the image
bundle refers to the combined Storage picklists with any master mix exclusions applied.

One RGB batch exports at the folder root. Multiple batches or repeat syntheses
export separately under `rgb_batches/batch_01/`, `batch_02/`, etc.; `storage_manifest.json`
and `RGB_README.txt` list their image manifests. In PAINT Analysis, load the appropriate
`image_manifest.json` and its matching alignment templates. Manual runs can be exported
alongside RGB runs without becoming part of the image reconstruction.

Exports use the selected runs' current barcode assignments, colors, and XY placements,
including codes reassigned in Storage. A partial selection exports only those designs
and marks the manifest as partial; missing designs contribute zero to reconstructed
previews. Older stored RGB runs also work without the original source image file:
source samples are recovered from stored pixels. If older/edited runs no longer have
their original preview settings, Gaussian previews use defaults, recorded in the
manifest. Newly stored batches retain their batch-wide source arrays and settings.

For recipes alone, use **Save mixing recipe batch…** beside **Save image batch…**
after preparing runs. It creates a dated folder with one `mixing_recipe.csv` per
design and a `mixing_recipe_batch.csv` listing all recipes with their design names,
destination plates, and wells. Recipes remain separate; the batch CSV does not
pool reagents across designs. This export does not reserve wells or mark the
image batch saved, and remains available after saving the full image batch.

The full image batch contains:

- One Echo picklist per destination plate, plus one picklist and mixing recipe per design.
- `pixel_assignments.csv` with every pixel/channel/site/shift and its volumes.
- `image_manifest.json` with geometry, bit definitions, RGB arrays, settings,
  the selected scheme and full codebook, per-site percentages, and destination assignments.
- `gaussian_reconstruction.png`, the predicted composite in upright-image coordinates.
- `gaussian_reconstruction_density.npz`, the unclipped floating-point RGB density
  and raster pixel sizes in nm. The manifest records Gaussian width, exposure,
  shared intensity reference, coordinate origin, and model assumptions.
- Binned and quantized PNGs (per-site intensity references, not predicted appearance)
  at the chosen scheme’s image dimensions, plus `*_physical.png` previews displaying
  rectangular pixels at the correct aspect ratio. Use the manifest for nm units;
  the raw PNGs display square pixels in ordinary image viewers. All PNG previews
  keep the source image upright. Version 2 manifests keep JSON RGB arrays in
  origami-local coordinates and include separate upright-display dimensions.
  Pixel assignments include both local `pixel_x/y`, `x_nm/y_nm` and upright
  `display_pixel_x/y`, `display_x_nm/y_nm`; shifts and barcode definitions remain
  in origami coordinates. Display nm coordinates are relative to the upright
  image's upper-left pixel center.

**Send N runs to storage** stores each design separately with its geometry and
pixel metadata. Save and storage both record destination usage, once per batch.
PAINT analysis is not modified; exported shifts and nm coordinates provide the
mapping for its later reconstruction workflow.

Image import and Gaussian reconstruction require **Pillow and NumPy**
(`python -m pip install -r app/requirements.txt` in the application environment).
The supplied launchers install missing dependencies.

Enable **Optimize replacement percentages for Gaussian overlap** on the RGB Image
page to fit the predicted Gaussian composite to the upright source image. The
optimizer uses physical site spacing, encoded shifts, origami rotation, the
selected FWHM (default 7.5 nm), and the shared exposure. It first solves a bounded
continuous intensity problem, rounds to the permitted 25 nL increments, then
refines the discrete assignments. Original and replacement transfers use their respective stock concentrations
and remain on the permitted molar-fraction grid; barcode bits remain unchanged.

The page shows the before and after Gaussian overlays and RGB root-mean-square
error. The objective uses unclipped RGB values at fixed exposure, so saturation
cannot hide excess signal. The best result is retained, including the original
assignment if no improvement is found. This is a local optimization and cannot
recover detail beyond the available sampling and Gaussian width. Its prediction
retains the equal-abundance, equal-channel-brightness assumptions of the preview.

With optimization enabled, **Compare original schemes** compares the optimized
reconstructions and reports each scheme's before/after error. Optimization runs
independently for every scheme, including supported four-quadrant options.
The popup follows the RGB tab's image, fit, rotation, base transfer volume,
per-color plate defaults, FWHM, exposure, linear-light processing, signal
normalization, canvas brightness compensation, and alignment settings. Its summary
shows whether optimization is enabled for all schemes, the concentration settings,
and the alignment parameters. Alignment previews show the expected result; the
random example seed only controls the separate example realization. Changes to
these image settings recalculate the assignments. Disable the option
to restore direct pixel assignment. Prepared runs, exported picklists, and stored
runs use the active assignments; the manifest records optimization settings and
error metrics. The target is the fitted source on the reconstruction raster,
using linear light by default; the reconstructed signal is encoded back to sRGB
for display and PNG export. Both Gaussian and alignment optimizers use the same
color and abundance settings as their previews.

### Residual alignment uncertainty

On the RGB Image page, enable **Simulate alignment uncertainty** to model imperfect
corner-fiducial alignment. Set the X and Y translation standard deviations (nm),
angular standard deviation (degrees), and observed origami count per design.
Press **Enter** in an alignment field to apply edits and run the simulation; typing
or leaving the field does not start it. The loading bar shows the current stage
and origami simulation progress while the interface remains responsive. A newer
submitted change cancels the previous job and discards its results. Count-only
changes reuse the alignment geometry and optimization matrix. An open original-scheme
comparison is marked out of date; use **Refresh comparison** to recalculate it.
Large alignment models use local raster blocks of at most 64 × 64 pixels, with
an eight-sigma Gaussian margin around the sampled transformed sites. Overlapping
contributions from neighboring tiles are accumulated in the same image, and the
optimizer uses the matching adjoint and within-origami covariance. This avoids a
full raster-by-sites matrix without changing FWHM, error distributions, sampling
seeds, or tile boundaries. Chunked metadata records the backend, cutoff, raster
pitch, and stored matrix bytes. Both training and independent validation use the
same chunking rules. Preview jobs retain progress reporting and cancellation.
The initial 1 nm / 1 nm / 1° errors and 20 origami/design are illustrative inputs,
not measured instrument performance. Zero errors are valid. Independent,
zero-mean Gaussian errors are assumed; systematic bias, correlated corner-fitting
errors, and deformation are not modeled in this version.

One residual rigid transform moves all image sites on each origami together.
The decoded XY shift is added **after** that transform, followed by the display
rotation and pseudocoloring. X/Y error axes are the aligned origami axes. The
fiducial alignment center is editable in nm relative to the unshifted C6 H01
image site. Its default is the center of the full staple grid, including the
middle column gap: X = −9.95 nm, Y = 17.85 nm. Enter the actual alignment center
if your corner fiducials define a different one.

The alignment comparison shows ideal alignment, a sampled ensemble mean, and a
finite-count example. **New alignment example** generates another independent
realization without changing the assignments. Each design's signal is divided
by its origami count so changing count changes uncertainty rather than exposure.
These examples isolate alignment error: site intensities remain fractional;
random staple occupancy, photon noise, and differing design abundances are not
simulated. The alignment renderer uses a 0.75 nm sampling target for small
fields and an adaptive pitch for larger mosaics, always resolving FWHM with at
least four samples. This is separate from the ideal preview's
0.15 nm raster. Very narrow widths that would exceed the alignment model's
memory limit are rejected with an explanatory message.

With replacement optimization also enabled, the objective is:

`error of the expected image + (1 + extra variability penalty) × alignment variance`

The variance includes the correlation between sites on the same origami and
scales inversely with the number of independent origami per design. A penalty of
zero already minimizes expected finite-count squared error; a positive penalty
adds a preference for consistency and may trade off mean image fidelity. Thirty-two
reproducible, antithetically paired Gaussian transforms estimate the moments.
Continuous bounded optimization and discrete 25 nL refinement preserve barcode
bits and total site volumes. The original assignment is retained if its training
objective is better. This is an approximate local optimization, not a guarantee
of improved performance for every realization or actual instrument.

An independent set of 32 transforms evaluates the result. The before/after
**held-out RMSE** is reported without being used to select the solution; it can
occasionally get worse. Scheme comparison uses the same uncertainty settings
and reports these validation results for each scheme. Settings, model seeds,
validation metrics, and the example seed are included in batch metadata and
stored runs. Exports include `ideal_alignment.png`, `alignment_example.png`,
its raw density NPZ, and the expected alignment reconstruction in the existing
`gaussian_reconstruction.png` / density NPZ files. Changing settings or requesting
a new example invalidates a previously prepared batch so its saved metadata and
preview remain consistent.

### Comparing supported image schemes

**Compare original schemes** includes only layouts with 4–8 barcode bits.
Unsupported nine-bit layouts are no longer offered. The main bit selector and
schema/template imports enforce the same limit.

Cards report bit count, staples per bit, parity, physical sampling pitch, and
minimum destination-well count. Alignment-enabled comparisons also report total
origami count at the selected count per design. Shared exposure and fixed total
design weight are the default brightness convention. More designs still imply
more observed origami at the chosen count per design; brightness weighting does
not change that observation budget or physically change mixture volumes. Compare clipping and optimized
errors accordingly. Finer sampling does not override Gaussian width or alignment
uncertainty. Large alignment problems avoid constructing a full quadratic-size Hessian.

All schemes can be previewed regardless of plate capacity. Batch preparation
continues onto additional destination plates when needed, respecting the
selected 96- or 384-well format. A single design must fit on one plate; its wells
are kept together for pooling. All recipes and assignments are validated before
recording transfers.


### Linear-light processing and comparable brightness

The RGB Image page enables **Linear-light image processing (sRGB input/output)**
and **Equal total signal across encoding schemes** by default. They are separate
controls and persist across launches. The first decodes sRGB before resampling,
alpha compositing against black, intensity assignment, and optimization. Signals
are added and errors are evaluated in linear light, then encoded back to sRGB
for previews and PNGs. Binned previews remain display RGB; quantized JSON arrays
remain per-site intensity × 255 and carry an explicit encoding label.

The second control uses a fixed scheme-dependent population weight of
`48 / number_of_designs` (equivalently `16 / shifts_per_color`). For 486 designs,
that weight is approximately 0.09877. This is an explicit equal-total-signal
comparison convention, not image-dependent auto-exposure. It does not change
barcode bits, transfer constraints, observed origami counts, or automatically
rescale physical mixing volumes. Disable it if equal amounts of every design
should contribute without normalization. Gaussian and alignment optimization,
validation, comparison, and export all use the selected convention.

Unclipped raw density NPZ files retain the sum of per-design signals, including
per-quadrant balancing weights when enabled for unequal-quadrant variants.
To obtain the modeled linear RGB signal, multiply density by the manifest's
`linear_rgb_gain`, which includes exposure, the selected population weight,
and any canvas-area exposure compensation.
Both settings and that gain are saved with each reconstruction. Legacy snapshots
without these settings continue to render using the previous direct-RGB,
equal-per-design convention.

### Four-quadrant composite with 48 types

Choose **4 quadrants — 24×32 pixels, 48 designs, 118.8×81.6 nm** in the RGB Image
scheme selector or **Compare original schemes**. This uses the existing six-bit,
three-staple-per-bit barcode layout: bits 1–2 specify color, bit 3 quadrant Y,
bit 4 quadrant X, bit 5 local X shift, and bit 6 local Y shift. There are
3 colors × 4 quadrants × 2 × 2 local shifts = 48 types; the unused color code
leaves 16 reserved codes. Each origami still has the same physical 6×8 image area.

Each quadrant samples 12×16 pixels with 4.95×2.55 nm spacing. Quadrants are placed
at offsets (0,0), (59.4,0), (0,40.8), and (59.4,40.8) nm, creating a 24×32 image
on a 118.8×81.6 nm virtual canvas. Placement is applied after residual rigid
alignment and local XY shift. Alignment rotates each physical origami around
its fiducial center; quadrant offsets do not introduce extra rotational lever
arms. Display rotation then rotates the complete composite, keeping the source
image upright. Design inspection outlines only the 48 samples contributed by
the selected design in its assigned quadrant.

Gaussian and alignment optimizers fit the complete composite, including signal
spillover across internal quadrant boundaries. Only the outer canvas boundary
crops Gaussian tails. Codebooks, manifests, design names, and assignment CSVs
record quadrant placement and local shifts; preparing/exporting the batch still
uses only 48 independent designs.

The comparison fits each full canvas to the same display width and lists actual
physical field dimensions. The same 7.5 nm Gaussian is half as wide relative to
the tiled canvas. At equal total signal and exposure, mean signal density is
approximately one quarter of the original field: tiling does not create photons.
**Match brightness for larger canvases** is enabled by default and applies 4×
exposure compensation to quadrants only. Leave shared exposure at 1× for a
brightness-matched comparison. Disable this option to inspect the uncompensated
signal density. The compensation is used consistently by reconstruction,
optimization, alignment validation, and export; it does not add photons or
change physical mixing volumes. The effective gain is recorded in the manifest
as `canvas_area_gain` and included in `linear_rgb_gain`. Raw density arrays stay
unmodified. Settings are saved, and older snapshots without this option retain
their uncompensated rendering.

### Quadrant variants under every six-bit family

**Compare original schemes** places each four-quadrant card directly below its
single-field six-bit parent. Scroll down to see the second row. These are
alternative codebooks, not four independent copies of the parent batch:

| Parent budget | Types | Local XY shifts: top-left / top-right / bottom-left / bottom-right |
| --- | ---: | --- |
| Original 4×4 | 48 | 2×2 / 2×2 / 2×2 / 2×2 |
| Joint 6×3 | 54 | 3×2 / 3×2 / 3×1 / 3×1 |
| Joint 7×3 | 63 | 4×2 / 3×2 / 4×1 / 3×1 |
| Joint 5×4 | 60 | 3×2 / 2×2 / 3×2 / 2×2 |

Every quadrant covers the same 59.4×40.8 nm physical region on the virtual
canvas, despite differing sample counts. Names refer to quadrants before display
rotation. The combined sample arrays retain their parent's dimensions, but
samples are not uniformly spaced in the joint quadrant variants. Import bins
each equal-area quadrant separately. Previews and physical PNGs draw the actual
cell sizes, and optimizers use actual site positions. Gaussian signals can
cross quadrant boundaries. There are no extra origami types: all codebooks
remain within 64 codes and preserve the parent's total type count.

The codebook records quadrant assignment, local shifts/counts, physical sample
centers and edges, and placement offsets. Offsets include a half-cell correction
when neighboring quadrants have different sampling pitches, so all quadrants
occupy equal physical areas without shifting the source-image boundaries.
Residual alignment transforms act on the physical origami before those offsets.
Raw sample-grid PNGs/JSON are index references; use physical PNGs or reconstructed
previews to see correct spatial proportions.

With **Equal total signal across encoding schemes** enabled, a per-design
`quadrant_normalization_weight` balances signal between quadrants with unequal
numbers of shifts. Its value is `(total shifts per color / 4) / shifts in this
quadrant`; weights sum to the original shift budget. This is reconstruction
weighting, not a change in synthesis count or mixing volumes. Alignment variance
uses the same weights. The separately controlled 4× canvas-area compensation
still applies to all quadrant schemes. Disabling signal normalization removes
quadrant balancing as well as the global design-count normalization.

For these unequal-quadrant variants, exported density arrays include the selected
per-quadrant weights; multiply by `linear_rgb_gain` for displayed linear signal.
The weights are recorded in the design and geometry metadata and assignment CSV.


### Compare XY shifts, tiles, and Gaussian widths

In **RGB Image**, choose **Compare tiling & FWHM…**. Rows are position-bit
allocations and columns are Gaussian FWHM values, initially **5, 7.5, 10 nm**.
Enter one to six comma-separated widths and click **Render comparison**.

The original fixed-color family reserves two bits for color and distributes the remaining four
bits among tile X, tile Y, local X shift, and local Y shift. There are **35**
allocations, each using **48 RGB origami types** and **768 RGB sample positions**.
The default filter shows the 16 allocations with a 24×32 sample grid;
**All allocations (427 layouts)** includes other grid aspect ratios. Filters for
each tile count and for each joint-code family isolate the tradeoffs. At one extreme all four bits
specify local shifts; at the other all four specify tile coordinates.
Each physical origami retains its original 6×8 image-site layout.

The fitted target shows tile boundaries. Previews preserve physical aspect
ratio in equally sized display boxes and include a 20 nm scale bar. Each row
lists field dimensions, sample spacing, sample counts, and the four bit budgets.
Each reconstruction reports Gaussian width relative to sample spacing,
clipping, area exposure compensation, and optimization error when enabled.
Larger mosaics spread the same signal over more area: brightness matching
applies exposure compensation equal to tile count (up to 21×), without adding
photons or modifying physical mixing volumes.

The matrix inherits the RGB tab's source image, fit, origami rotation, base
transfer volume, color plate defaults, exposure, linear-light processing,
signal normalization, brightness compensation, optimization, and alignment
settings. Only Gaussian width is overridden by each column. Optimization fits
each layout and width independently; alignment-enabled previews show the
expected aligned result. Large alignment mosaics use a coarser raster while
keeping at least four raster samples per FWHM; numerical limits are reported
in individual cells. Progress is shown while rendering. To avoid repeatedly
starting a large calculation while editing, changed settings clear the matrix;
click **Render comparison** to update it.

All 427 sweep layouts also appear in the RGB Image **Encoding scheme** dropdown.
Choose one there, or click **Use this layout** beside a comparison row, to use it
for design inspection, run preparation, picklist export, and storage. Selecting a
layout uses the main tab's FWHM. Rendering the comparison alone does not change
the active assignments or Gaussian width. **Compare original schemes** retains
the supported original-scheme comparison; **Compare tiling & FWHM** shows the new
allocation matrix.

### Exhaustive PDF report

Click **Export exhaustive PDF…** in the RGB Image tab and choose a PDF filename.
All six panels carry the same white, black-bordered pixel outlines as the binned
RGB preview. Each page identifies the representative first design whose 48 nominal
pixels are outlined; the overlay follows the physical spacing, rotation, and crop.
These guides are display annotations and do not affect predictions or scores.
The report includes every encoding-scheme dropdown entry once, automatically
choosing **0° or 90° origami rotation** to best match the upright uploaded image's
aspect ratio. This minimizes aspect-ratio padding (or center-crop loss); ties use
0°. Image EXIF orientation is respected. Each layout gets a landscape page with **Binned RGB**,
**Before optimization — Gaussian overlay**, **Predicted RGB**, **Ideal alignment**,
**Expected alignment**, and **Finite count**. With the current 438 entries, this
is **438 view pages plus a settings cover page**. Equivalent layouts under different
names are retained so every dropdown entry is represented.

The report snapshots the current image and RGB settings, including the main
FWHM, fitting mode, base volume, color plate defaults, exposure, color/brightness
options, optimization toggle, alignment settings, and finite-count seed. Each
chosen orientation is independently binned and optimized when optimization is enabled.
The source image remains upright. The multi-FWHM comparison's column widths do
not override the report's FWHM. With optimization off, before/after assignments
are identical and the report labels this explicitly.

Expected-alignment and finite-count panels always use the configured alignment
errors, even when alignment is disabled for the main prediction. Predicted RGB
uses the alignment toggle exactly as the main preview does. Ideal alignment uses
the final assignments without residual errors. Finite count simulates alignment
uncertainty only, not occupancy or photon noise. Pages include physical field
size, a 20 nm scale bar, clipping, exposure compensation, and optimization error.

Export runs in the background with a progress window and a Cancel button.
The progress bar shows percentage and completed view count, and advances through
each view's calculation and PDF-writing stages; the current stage is shown below it.
Cancellation takes effect between calculations. The report streams pages to a
temporary file and replaces the chosen destination only when complete; failure
or cancellation preserves any existing PDF. No runs are prepared, and the active
scheme, rotation, assignments, and main FWHM are unchanged.

### Regularizing Gaussian optimization

**Regularization strength** in the RGB Image tab controls how strongly optimized
replacement fractions stay near the direct, quantized image assignments. The
initial strength is **0.05**; **0** restores unregularized optimization. Increase
it to make corrections more conservative. This starting value is adjustable,
not a measured optimum for your experiment.

The objective adds `strength × mean((fraction − direct_fraction)²)` to the
image MSE (and the existing alignment-variance term when enabled). This is an
L2 penalty around the direct assignment, rather than a smoothing filter over
image edges. It discourages large compensating changes and extreme alternating
patterns while preserving the baseline image's edges. The penalty is normalized
by site count and the image loss by raster count. Barcode bits remain binary;
replacement and original volumes still use 25 nL increments and preserve the
site’s total molar target. Reported RGB/held-out RMSE excludes the regularization penalty; optimization
metadata records the strength, assignment deviation, penalty, and total objective.

The optimization target remains the **uploaded image**, fitted/cropped/padded
according to the selected mode and resampled to the reconstruction raster in
linear light when enabled. The binned RGB sets the direct-assignment baseline
and regularization reference; it is not the optimization target.

The setting is saved and applies to ordinary and alignment-aware optimizers,
all comparison schemes/FWHM columns, prepared assignments, stored/exported
optimization metadata, and exhaustive PDF exports. Changing it recalculates the
active optimized image and invalidates prepared runs. The tiling/FWHM matrix
clears until **Render comparison** is clicked. Regularization constrains the
inverse problem; it does not change the alignment sample count or eliminate
uncertainty in the alignment-error model.


PDF panels preserve the complete fitted image at its natural physical aspect
ratio. They are not cropped to a fixed landscape rectangle. With **Fit with black
padding**, only the geometrically known fitting margins are trimmed; real black
image content is retained. Unused page area stays white, with no black frame.
All six panels share the same displayed physical region and magnification, and
scale bars sit outside the images. Headers list both the full field and the
shown region. Source-fitting settings are respected: **Center crop** still crops
at the encoding stage, so use **Fit with black padding** to retain the entire
uploaded image. Display trimming does not change optimization or reconstruction.


The main RGB Image tab uses the same best-fit orientation rule as the PDF:
uploading an image or selecting a different encoding layout chooses **0° or 90°**
to minimize aspect-ratio padding/cropping. A portrait image typically selects 90°
for the original layout. The source image stays upright. Manual rotation remains
available and is preserved when changing exposure, Gaussian width, optimization,
or color-processing settings. Click **Best fit** to restore the automatic choice.


While a PDF export is running, its button reads **Show PDF export progress…**;
click it to bring a hidden or minimized progress window back without starting
a second export. Startup and save-dialog errors are displayed in the app and
leave the button usable for retry. If files were updated while the application
was open, restart it so all modules use the same version.


### Ranked image-similarity graph

Choose **Export similarity graph…** to rank all 438 dropdown layouts in one plot,
using each layout's best-fitting 0°/90° orientation. The export saves a vector
PDF, PNG, ranked CSV, and JSON settings/scores together. It has a background
progress window and cancellation, and uses the current RGB/optimization settings.
Click the same button during a calculation to reopen its progress window.

The horizontal axis is **RGB RMSE: lower is closer**. Hollow markers show direct
assignments before optimization; filled markers show final assignments. Colors
separate layouts using at most 64 origami types from those needing more, and each
label gives its count and orientation. Duplicate dropdown layouts remain visible.
This is numerical image error, not an arbitrary percentage or a perceptual metric.

With alignment enabled, scoring uses the **held-out expected alignment image**
(seed 2718), not the training-model prediction or a single finite-count example.
The score excludes finite-count variance and the regularization penalty; those
terms still affect the optimizer. Without alignment it scores the ideal prediction.
Signals are unclipped, so overbrightness is penalized. The color space follows
the linear-light checkbox. Known fitting padding is excluded, and predictions
are resampled to a common source-content raster (256 pixels on its longest side).
With **Fit with black padding**, the entire uploaded image is compared; **Center
crop** instead evaluates its fitted/cropped region, which can vary by layout.
The chart notes these conventions so blank margins cannot artificially improve
the ranking.


Joint six-bit tiling sweeps
--------------------------
The 18-, 21-, and 20-position joint-code budgets include every ordered X:Y
factorization, then every tile count from 1 to the available states on each axis.
This gives 108, 84, and 120 layouts, respectively, while retaining 54, 63, and
60 origami types. For example, the 18-position family includes 1×18, 2×9,
3×6, 6×3, 9×2, and 18×1 state grids, with all tile/shift allocations within each.
Local shifts are distributed as evenly as possible among equal-sized tiles
(for example, 7 X states across 3 tile columns gives 3, 2, and 2 local X shifts).
The sweep covers these balanced rectangular layouts; it does not enumerate
arbitrary unequal partitions or permutations of which tile gets extra shifts.
These 392 position-budget sweep entries appear in the encoding dropdown, tiling/FWHM comparison,
exhaustive PDF, and similarity graph. Family filters identify the total position
and origami budgets, independently of the chosen X:Y factorization.
Existing layout identifiers and original/four-quadrant aliases are preserved.

The original 16-position budget also has a complete sweep: **80 layouts**
across 1×16, 2×8, 4×4, 8×2, and 16×1 state grids. Each uses 48 types.
Two original color bits are preserved; the remaining four bits jointly index
the tile and local shift, allowing uneven tile partitions. The original 35
bit-allocation entries retain their existing identifiers and barcode mappings.
Choose **16 positions / 48 types (80 layouts)** in the tiling comparison.

### Run similarity optimization

**Run similarity optimization** first optimizes and ranks every dropdown scheme
at the current starting values, choosing its best-fitting 0°/90° orientation.
This analysis enables replacement optimization and alignment simulation, without
changing the active RGB tab. Other light, volume, fit, alignment-center, count,
and regularization settings are copied from the tab.

The best 20 entries retain their optimized assignments and orientation throughout
a full Cartesian sweep of X translation SD, Y translation SD, rotation SD, and
Gaussian FWHM. Each axis uses 50%, 100%, 150%, and 200% of its starting value
(up to 256 conditions per finalist). An initial error of zero remains zero;
duplicate zero-valued conditions are evaluated once. Assignments are **not**
reoptimized under each condition. Equivalent dropdown entries remain candidates.

The winner has the lowest **worst-case source-image RGB RMSE** over the grid;
mean RMSE breaks ties. Scores use the same unclipped, source-content comparison
as the similarity graph and independent stress-test alignment samples (seed 31415).
They measure the expected image, not finite-count variability or the regularization
penalty. The conclusion is conditional on this sampled uncertainty range and model.

The progress window covers both stages and supports cancellation. A completed run
saves a three-page PDF (ranking, sensitivity curves, starting settings), a ranking
PNG, nominal/robustness/sweep CSV files, and JSON with settings, rankings, and the
winning assignments. Sensitivity curves show the worst score across the other
three axes, exposing coupled errors. Unsupported simulation settings stop the run
with an error rather than silently dropping difficult conditions. The current
selected design and prepared runs are not modified.
### Digital-group brightness factors

In the template editor's **Custom digital-bit groups** tab, select a group,
enter its **Brightness factor**, and click **Update group** (or set it before
**Create group**). Save the bit schema JSON and load it in PAINT Analysis Step 3.
Use `1` for normal signal, `2` for a group expected to need twice the signal,
and `0.2` for a group that may pass with one-fifth the signal.

Each `logical_bits` entry stores an optional positive finite `brightness_factor`;
missing values default to `1`. Schema JSON, template PNG metadata, and template
JSON sidecars preserve this value. PAINT Analysis divides weighted localization
support by both the number of group positions and this factor before its usual
support, prominence, and probability checks. After loading a changed schema,
rerun analysis Steps 3 and 4. This calibration affects digital-bit detection;
it does not change rendered template spots or physical mixing volumes.

Dark alignment groups can be created in the template editor by choosing
**Role → Dark (alignment)**. Select lattice sites, enter a **Dark mask radius
(nm)**, and create or update the group. Dashed blue circles preview the expected
empty regions. Brightness factor and bit ON/OFF state apply to digital bits;
dark groups are always active alignment constraints and do not add bright spots.
Dark and bright groups cannot occupy the same lattice sites.

PNG metadata, sidecar JSON, and reusable group JSON preserve `dark_groups`, with
an `id`, one-based `physical_sites`, and positive `mask_radius_nm` for each group.
Alignment-only templates with bright and dark groups can be exported without
any digital bits. Reload the template in PAINT Analysis and rerun Steps 1–4.

The RGB image tab starts with **Simulate alignment uncertainty** enabled (X and Y
error SD **3 nm**, angle SD **3°**) and **Optimize replacement percentages**
enabled. Regularization defaults to **0.05**, with saved custom strengths retained.

In **Replacements → LowConc PAINT R1**, the **D-Biotin** panel selects the eight
20 µM extensions on **Book_Ref_20uM[8], P17–P24**. R1 selections still use
R1_PAINT_20uM[7]. The panel uses the LowConc plate default and supports per-site
concentration/percentage overrides. Selecting the same biotin replacement in
PAINT P1 and LowConc is reported as a clash.

The LowConc replacement-sheet path and source-plate label follow the active panel:
**U-Apt R1** shows `PAINT_R1_replace.csv` / R1_PAINT_20uM[7]; **D-Biotin** shows
`lowconc_D_biotin_additions.csv` / Book_Ref_20uM[8]. The D-Biotin map is read-only
in this tab so the displayed source matches the inventory-backed selection.

## Shared barcode registry for RGB and manual runs

Replacements do not require a barcode. **Use barcodes for replacements** is off
by default and remembers your choice. Leave it off for unrestricted manual
designs: no bit/fiducial checks or barcode reservations are applied. RGB barcode
protection remains active independently.

**Replacements → Barcode assignment & collision protection** loads a barcode/fiducial schema
with **Load shared schema…** (RGB schema JSON or template logical-bit JSON).
The schema and bit count stay synchronized with RGB Image. Loading a schema or successfully selecting an
unused code enables manual barcode protection. You can turn it off again without
changing your selections. Enter the matching barcode bit count. The **Experiment / pool**
name is shared with RGB Image; use the same name for all designs that will be
pooled or decoded together. Changing destination wells does not make a barcode
unique.

The status displays the manual selection’s bit string and **Available**, **Already
used**, or an invalid-bit/fiducial message. All sites within a bit must be fully
ON or fully OFF; schema fiducials must be fully ON. Checks include PAINT selections
across all replacement tabs. **Assign unique barcode** applies a free
random code to the chosen source tab, replacing only schema-controlled selections and
preserving other image-site selections. Six bits provide 64 combinations; eight
provide 256. Click the button repeatedly to try different random available codes;
each click excludes the currently displayed code. Previewed codes are not reserved.
The chosen code is retained during automatic preparation while it remains available.
If no alternative remains, the current selection is kept and a message explains why.
Exhaustion is reported rather than reusing a reserved code.

Enable **Assign a unique barcode automatically when preparing a run** to assign
a random available code when using **Make Picklist** or generating a preview. This also enables
manual barcode protection and is remembered across launches. A code remains
available to its preview until stored; subsequent runs choose another
unused code at random. Both the button and automatic preparation avoid every assigned
barcode in Storage, including other experiments. Physical bit patterns are checked as well as bit strings
so reordering groups cannot hide a collision. Choose 4–8 bits to match the schema.

**Storage is the repository for used codes.** RGB preparation and barcode-enabled
manual picklist generation check the codes of stored runs. Storing a run reserves
its code; removing it from Storage releases the reservation automatically. Saving
picklists, image batches, or recipes without storing the runs does not reserve codes.
The app reconciles the registry on startup, after Storage changes, and before barcode
checks, releasing old saved/imported reservations that have no matching stored run.
Codes still in Storage stay protected, even if a registry entry was previously
released manually. RGB records without explicit barcode metadata are reconstructed
in their saved experiment (or `Default` for older runs). Older manual runs without
barcode metadata must be regenerated and stored with barcodes to protect their codes.

**Import barcode history…** accepts `image_manifest.json` and exported registry JSON,
adding their records to the currently named experiment's history. RGB manifests
include source run identities, schema, bits, and destinations. Reimporting the
same runs does not duplicate reservations. Imported records absent from Storage
are released automatically; importing history alone does not reserve codes.

**Registry…** lists reservations with run, code, destination plate/wells, origin,
and release state. **Export registry…** writes a portable log. **Show released
history only** filters the audit log. Release is automatic when runs leave Storage;
no separate registry cleanup is needed. Deleting or resetting a destination plate
keeps its stored runs, so their codes remain used until those runs are removed from
Storage. Clipboard copies do not independently reserve codes. Local reservations and release history persist in
`barcode_registry.json` beside `storage_state.json`.

The comparison uses physical bit-site groups and ON sites, not schema names or
integer code labels. Renaming/reordering bits or changing fiducials cannot hide
a duplicate. Different physical bit layouts in the same experiment are blocked
as incompatible, because uniqueness across different decoders is not established.
Use separate experiment names only for samples that are actually kept separate.

## Manual replacement synthesis settings

### Independent miRNA panels

The miRNA tab contains separate panels from `dongsung_mi_rna.xlsx`:

- **miR-21, miR-141, miR-155, miR-210, miR-223:** three target-specific locks
  per panel on page 1, mapped to R1 positions H07-01, H09-01, and H11-01.
  Their original page-local names contain p1.H7-2, p1.H9-2, and p1.H11-2.
  Source wells are columns 2, 4,
  and 6 of rows C, D, E, F, and G, respectively.
- **Smart common locks (p2):** C8, C10, C12 by default, mapped to H05-12,
  H07-12, H09-12. Overlapping PAINT R1 selections convert these to C14, C16,
  C18, respectively. The source names retain p2.H7-3, p2.H9-3, p2.H11-3.
- The two **previous row-B panels**: page 1 maps to H03–H13 at column 02;
  page 2 maps to H01–H11 at column 12 (odd helices only).

Only one panel is displayed at a time. Every site starts unselected; each is
selected individually. Browsing panels changes only the view and preserves the
user's explicit selections. Unavailable positions show grey × marks. **Clear
set** removes all selections in the miRNA tab.

Select R1 sites in the existing **PAINT R1** or **LowConc PAINT R1** tab. When a
selected Smart common lock and a selected R1 staple replace the same base well,
the app upgrades the lock to its combined lock + R1 variant. Both sites remain
visibly selected; the R1 site is labeled **via lock**. Only the combined staple
is generated, with no separate R1 transfer. This works in either selection order
and across both R1 tabs. The Smart panel displays the source-well conversion.
A plain lock alone stays plain; R1 alone stays R1.

The combined staple retains the common lock's selected concentration and
replacement percentage, including per-site overrides. Transfer volume uses the
miRNA stock (200 µM by default), even for LowConc PAINT R1 overlaps. Results,
exports, and barcode checks use the combined staple. The original R1 settings
are retained: deselecting the lock restores standalone R1 with those settings;
deselecting R1 returns the lock to its plain variant. Clear set removes that
tab's choices and recalculates any remaining Smart conversions.

Other conflicting replacements still use the normal compatibility check. There
is no shared R1 grid inside the miRNA tab, and no target locks are selected
automatically. All miRNA panels use SourcePlate3[3].

All panels preserve the **Name** column, including the page designation. Display
coordinates are determined by matching `Replace Well` to the PAINT R1 sheet,
including both row and column; the same mirrored orientation is used for both.
An unmatched replacement well causes an error instead of a guessed position.
The workbook's C21 base well maps to logical replacement key A08 (`Original Well
Position` in the original base sheet). The imported CSV preserves C21 in
`Workbook Replace Well` and uses A08 in `Replace Well`, removing the base staple
at physical C21 on the original plate or E21 on the interleaved plate.
Anchor rows H–L are retained in the source CSV for reference; only the five
requested miRNA targets have target panels. Toehold-lock (`_TL`) wells are excluded.

### Synthesis controls

The **Replacements** tab now exposes **Manual synthesis per run**: book-base plate,
actual base-stock concentration and source CSV, final volume, book-base target,
scaffold target, minimum transfer, and transfer increment. **Calculated base
transfer** is read-only in every manual tab and in Run & Mixing Settings. The
synthesis fields and mixing-vector fields synchronize in both directions. Manual
settings are persisted separately from RGB settings.

The same calculation used for RGB determines each manual source volume:
`1000 × final volume (µL) × target (nM) / stock (nM)`. The plate target is split
between replacement and original competitor according to the selected percentage.
Minimum and increment both default to 25 nL and apply independently to each
nonzero body, PAINT, competitor, or biotin transfer. A 50 nL calculated base volume
does not change the 25 nL increment. The manual repeat multiplier is retired;
one prepared run collects the staples for one complete synthesis recipe.

For 20 µM base and R1 stocks, 100 µL final volume, 5 nM book-base target, and 20 nM
R1 site target: base transfers are 25 nL, full R1-site transfer is 100 nL, and
replacement levels are 0%, 25%, 50%, 75%, and 100%. At 200 µL the base transfer
becomes 50 nL and the R1 levels use 12.5% steps, still dispensing 25 nL increments.
Existing selections retain their percentages and overrides; warnings identify
sites that become infeasible instead of silently rounding their targets. If no
levels are possible, the percentage selector is empty and new selection is blocked.
The shared mixing solver validates the final recipe and uses all collected staples.

Run & Mixing Settings shows synthesis volume, book-base/scaffold targets, and
replacement-site defaults as read-only summaries from Replacements. Use **Edit
synthesis / replacement targets…** to return to their controls. Stock-solution
concentrations and **Final buffer target [×TE, Mg mM, Na mM]** remain editable in
Run & Mixing Settings; editing the buffer preserves the DNA targets and volume.

### Split–pool encoding research

The **RGB Image → Split–pool encoding analysis** subtab compares PCA,
additive, irreversible ON-only, and ON/OFF models using current image targets,
CSV/NumPy input, or synthetic datasets. Click **Visualize analysis** to explore
model comparisons, reconstruction heatmaps, analog canvases, sampling errors,
and learning curves directly in the window. Saving a plot is optional; full
parameter, assignment, metric, and figure exports remain available through the CLI.
See [split_pool_encoding/README.md](split_pool_encoding/README.md) for the CLI,
configuration, validation, and scientific limits. These are simulation outputs,
not calibrated liquid-handler instructions.

The **Branch walkthrough** plot follows the selected design's assigned digital
code through each split–pool round. Select a channel and X/Y location (or design
index) to see all K-vector amounts combined in each branch, the accumulated ON
signal, and target/final expected analog canvases. Physical fits show actual
25 nL transfers and use their realized ON/OFF capture probabilities; earlier OFF
occupancy blocks later ON capture. Synthetic matrices appear as analog-position
strips because they have no spatial layout. Additive fits are labeled signed
references; PCA has no branch history. Use Image Monte Carlo for finite-count
sampling of the final signal.

RGB split–pool analysis uses one digital barcode space across **all** designs,
including every color: rounds = max(1, ceil(log2(total designs))). Colors cannot
reuse addresses. Each color library is fitted from the remaining available
addresses, reserving its chosen addresses before the next color is fitted;
this also applies to 25 nL refinement and K sweeps. This sequential allocation
is collision-free but is not a joint optimization of assignments across colors.
Rerun analysis to replace cached fits made with the former per-color address space.

**Well trajectory** follows the selected channel and X/Y design location through
its assigned digital code. Stacked bars show K-vector transfers into each round's
selected branch well, with an exact-volume heatmap below (hover for nL). Unused
vectors are omitted. Gray shows final branch volume not contributed by K vectors;
the model does not separately specify buffer versus incoming fluid. Branch wells
are logical shared destinations, not physical plate coordinates or individual
wells dedicated to each design. Volumes are per-round recipes, not cumulative
retained liquid across pooling steps. This plot requires a fitted 25 nL recipe.

**Full synthesis** shows one population containing all RGB designs and both branch wells in every round:
ON/OFF stocks prepare a shared K-well library, the starting population splits,
each branch lists its specific K stocks (K1, K2, …) and transfer volumes, both branches pool, and the population
resplits for the next round. Hover over branch wells for exact K transfer
amounts and over preparation for per-vector source totals. Use the toolbar zoom
for long workflows. Split–pool fits all RGB targets together with one shared
K library and one global address assignment; 40 designs per color means 120
designs in a single population. Color selectors only choose detail views.
Independent-well mode retains separate destinations. Arrows describe logical population routing, not a fully specified
fluid-handling protocol: recovery, washing, carryover, and resplit volumes have
not been modeled. Individual site preparation recipes remain in Transfer recipe.

### Black-and-white redundancy

In the RGB tab, select **Black & white**, enter **Redundancy (unique barcodes per location)**, and press Enter. The default is 1. Each copy carries the same grayscale image sites at the same position, with a distinct barcode and separately prepared synthesis run. For example, 16 tiles with redundancy 3 require 48 unique designs. The setting is saved with the encoding scheme and included in exported geometry and design metadata.

The total must fit the selected barcode bit count and the 384-design limit. Reduce the tile count or increase Barcode bits if needed. Previews average redundant contributions to preserve brightness; Gaussian optimization applies the same optimized gray levels to each copy. Redundancy can average independent transfer errors, but does not remove systematic errors shared by all copies.
