"""Import MK_fold sources and locate them by their reference base wells."""

import csv
import re
from pathlib import Path

from picklist_core import parse_source2
from template_generator import EXTENSION_COLUMN_SPACING_NM, EXTENSION_ROW_SPACING_NM


PLATE_NAME = "MK_fold[1]"
BOOK_ROWS = {"Book {}".format(i): row for i, row in enumerate("ACEGI", 1)}
EDGE_PLATE_NAME = "MK4-5_Master-X"
EDGE_FILENAME = "MK_edge_replace.csv"
EDGE_CHOICES = dict(zip("ACEGI", ("Giv", "Rec", "Flip-Giv", "Flip-Rec", "polyT5")))


def edge_position(name):
    """Return the shared edge position for a Master-X choice."""
    choice, _, position = name.rpartition("-")
    return position if choice in EDGE_CHOICES.values() and re.fullmatch(r"[LR]0[1-9]", position) else None


def import_edge_records(csv_path, sheet_dir):
    """Read the Master-X plate grid and its explicit reference-well table.

    The supplied sheet contains no sequences; leave them blank. Reference wells
    address book_base.csv and must be resolved to stable replacement keys.
    """
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        cells = [[cell.strip() for cell in row] for row in csv.reader(handle)]
    with (Path(sheet_dir) / "book_base.csv").open(encoding="utf-8-sig", newline="") as handle:
        base = {row["Well Position"]: row for row in csv.DictReader(handle)}
    references = {}
    header = next((row for row in cells if "Replace" in row and "Ref well" in row), None)
    if header is None:
        raise ValueError("MK edge sheet is missing the replacement reference table.")
    reference_columns = [header.index("Left"), header.index("Right")]
    for row in cells:
        for index in reference_columns:
            if len(row) <= index + 1:
                continue
            value = row[index]
            if re.fullmatch(r"[LR]0[1-9]", value):
                reference = row[index + 1]
                if reference not in base or value in references:
                    raise ValueError("Invalid or duplicate MK edge reference: " + value)
                references[value] = reference
    positions = {side + "{:02d}".format(i) for side in "LR" for i in range(1, 10)}
    if set(references) != positions:
        raise ValueError("MK edge sheet must map all 18 reference wells.")
    records, seen = [], set()
    for row in cells:
        if not row or row[0] not in EDGE_CHOICES:
            continue
        choice = EDGE_CHOICES[row[0]]
        for column, name in enumerate(row[1:], 1):
            if not name:
                continue
            position = edge_position(name)
            if position is None or name != choice + "-" + position or name in seen or column > 24:
                raise ValueError("Invalid or duplicate MK edge choice: " + name)
            reference = references[position]
            records.append({
                "Well": row[0] + "{:02d}".format(column), "Name": name, "Sequence": "",
                "Replace Well": base[reference].get("Original Well Position") or reference,
                "Ref. Well": reference, "Position": position, "Choice": choice,
            })
            seen.add(name)
    if seen != {choice + "-" + position for choice in EDGE_CHOICES.values() for position in positions}:
        raise ValueError("MK edge sheet must contain all five choices at all 18 positions.")
    return records


def edge_panel():
    # The right edge runs upward in the supplied top view.
    rows = ["{:02d}".format(i) for i in range(1, 10)]
    columns = [side + ":" + choice for side in "LR" for choice in EDGE_CHOICES.values()]
    names = {(row, column): column[2:] + "-" + column[0] +
             (row if column[0] == "L" else "{:02d}".format(10 - int(row)))
             for row in rows for column in columns}
    return {"label": "Edge extensions", "rows": rows, "columns": columns,
            "active": set(names), "sequence_names": names, "edge_extensions": True}


def edge_report_panels():
    """Keep each side readable on the selection report's half-page cards."""
    panels = []
    for side, order in (("L", range(1, 10)), ("R", range(9, 0, -1))):
        rows = [side + "{:02d}".format(i) for i in order]
        columns = list(EDGE_CHOICES.values())
        names = {(row, choice): choice + "-" + row for row in rows for choice in columns}
        panels.append({"label": "Edge extensions · " + ("Left" if side == "L" else "Right"),
                       "rows": rows, "columns": columns, "active": set(names), "sequence_names": names})
    return panels


def reference_sites(sheet_dir):
    """Use D anchors and the corrected R1 U map, including the top edge pair."""
    sites = {"Down": {}, "Up": {}}
    for group, filename, pattern in (
        ("Down", "yaritza_replace.csv", r"D-Apt_(H\d+)-(\d+)"),
        ("Up", "PAINT_R1_replace.csv", r"U-Apt_(H\d+)-(\d+)_R1"),
    ):
        records, _ = parse_source2(Path(sheet_dir) / filename)
        for record in records:
            match = re.fullmatch(pattern, record["Name"])
            if match:
                sites[group][record["Replace Well"]] = match.groups()
    # These top-edge staples occupy helix pair 0/1, half a body-row pitch
    # above H01. L08 is ST0[34]1[42]; K08 (now C19) is ST1[25]0[33].
    sites["Down"]["L08"] = ("H00", "01")
    sites["Up"]["K08"] = ("H00", "01")
    return sites


def import_records(tsv_path, sheet_dir):
    """Preserve supplied bodies/polarity; source wells and targets are distinct.

    Ref. Well addresses the current, original-layout book plate. Resolve its
    Original Well Position before matching maps or using a relocated base plate.
    """
    with (Path(sheet_dir) / "book_base.csv").open(encoding="utf-8-sig", newline="") as handle:
        base = {row["Well Position"]: row for row in csv.DictReader(handle)}
    sites = reference_sites(sheet_dir)
    records, source_wells, names = [], set(), set()
    group = None
    with Path(tsv_path).open(encoding="utf-8-sig", newline="") as handle:
        for cells in csv.reader(handle, delimiter="\t"):
            cells = [cell.strip() for cell in cells]
            if not any(cells):
                continue
            if cells[0] in sites and len(cells) == 5 and cells[3:] == ["Ref. Well", "Overhang well"]:
                group = cells[0]
                continue
            if group is None or len(cells) != 5:
                raise ValueError("Expected an MK_fold group header and five columns.")
            name, body, polarity, reference, source = cells
            if reference not in base:
                raise ValueError("Unknown MK_fold reference well: " + reference)
            if not re.fullmatch(r"[A-P](?:0[1-9]|1\d|2[0-4])", source):
                raise ValueError("Invalid MK_fold source well: " + source)
            if polarity not in ("3'", "5'") or not re.fullmatch(r"[ACGT]+", body):
                raise ValueError("Invalid MK_fold body or polarity: " + name)
            if source in source_wells or name in names:
                raise ValueError("Duplicate MK_fold source well or name: " + name)
            base_row = base[reference]
            target = base_row.get("Original Well Position") or reference
            if target not in sites[group]:
                raise ValueError("No {} origami site for MK_fold reference well {}.".format(group, reference))
            # Some supplied bodies omit the base staple's flanking bases.
            if body not in "".join(base_row["Sequence"].split()):
                raise ValueError("MK_fold body does not match reference well " + reference)
            row, column = sites[group][target]
            records.append({
                "Well": source, "Name": "MK_fold_" + name, "Sequence": body,
                "Replace Well": target, "Group": group, "Original Name": name,
                "Polarity": polarity, "Ref. Well": reference,
                "Origami Row": row, "Origami Column": column,
            })
            source_wells.add(source)
            names.add(name)
    if not records:
        raise ValueError("MK_fold source contains no replacements.")
    return records


def import_book_records(csv_path, sheet_dir):
    """Join the full handle sequences to the validated reference-body map."""
    references = {row["Original Name"]: row for row in
                  import_records(Path(sheet_dir) / "myoungseok_folding.tsv", sheet_dir)}
    records, seen = [], set()
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        for cells in csv.reader(handle):
            if len(cells) < 4:
                continue
            match = re.fullmatch(r"Book([1-5])_([35]') handle_(.+)", cells[3].strip())
            if not match:
                continue
            number, polarity, name = match.groups()
            book = "Book " + number
            well, sequence = cells[1].strip(), cells[2].strip()
            reference = references.get(name)
            if reference is None or polarity != reference["Polarity"]:
                raise ValueError("Unknown MK_fold handle or polarity: " + cells[3])
            body = reference["Sequence"]
            body_matches = sequence.endswith(body) if polarity == "5'" else sequence.startswith(body)
            if not re.fullmatch(r"[ACGT]+", sequence) or not body_matches:
                raise ValueError("MK_fold handle does not match reference body: " + cells[3])
            if not re.fullmatch(BOOK_ROWS[book] + r"(?:0[13579]|1[13579]|2[13])", well):
                raise ValueError("Invalid MK_fold book source well: " + well)
            if (book, name) in seen or any(row["Well"] == well for row in records):
                raise ValueError("Duplicate MK_fold book source: " + cells[3])
            seen.add((book, name))
            records.append(dict(reference, Well=well, Name="MK_fold_Book" + number + "_" + name,
                                Sequence=sequence, Book=book))
    if seen != {(book, name) for book in BOOK_ROWS for name in references}:
        raise ValueError("MK_fold plate must contain all 12 handles for each of the five books.")
    return records


def replacement_panels(sheet_dir, book="Book 1"):
    if book not in BOOK_ROWS:
        raise ValueError("Unknown MK_fold book: " + book)
    with (Path(sheet_dir) / "MK_fold_replace.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = [row for row in csv.DictReader(handle) if row["Book"] == book]
    panels = []
    for group in ("Down", "Up"):
        names = {(row["Origami Row"], row["Origami Column"]): row["Name"]
                 for row in records if row["Group"] == group}
        if len(names) != sum(row["Group"] == group for row in records):
            raise ValueError("Duplicate MK_fold location in " + group)
        # Show 96 circles: the body grid, with its unused H01/01 placeholder
        # replaced by the actual H00/01 handle. Keep physical coordinates intact.
        display_sites = {("H{:02d}".format(i), "{:02d}".format(j))
                         for i in range(1, 16, 2) for j in range(1, 13)}
        display_sites.remove(("H01", "01"))
        display_sites.add(("H00", "01"))
        panels.append({
            "label": group, "book": book, "rows": ["H{:02d}".format(i) for i in range(16)],
            "columns": ["{:02d}".format(i) for i in range(1, 13)],
            "active": set(names), "sequence_names": names,
            "display_sites": display_sites,
            "edge_extensions": True,
            "mirror_columns": group == "Up", "coordinate_system": "MK_fold reference wells",
            "spacing_x_nm": EXTENSION_COLUMN_SPACING_NM,
            # A half-pitch lattice includes H00 without shifting the body sites.
            "spacing_y_nm": EXTENSION_ROW_SPACING_NM / 2,
        })
    return panels
