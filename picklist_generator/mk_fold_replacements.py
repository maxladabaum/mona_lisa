"""Import MK_fold sources and locate them by their reference base wells."""

import csv
import re
from pathlib import Path

from picklist_core import parse_source2
from template_generator import EXTENSION_COLUMN_SPACING_NM, EXTENSION_ROW_SPACING_NM


PLATE_NAME = "MK_fold[1]"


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


def replacement_panels(sheet_dir):
    with (Path(sheet_dir) / "MK_fold_replace.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    panels = []
    for group in ("Down", "Up"):
        names = {(row["Origami Row"], row["Origami Column"]): row["Name"]
                 for row in records if row["Group"] == group}
        if len(names) != sum(row["Group"] == group for row in records):
            raise ValueError("Duplicate MK_fold location in " + group)
        panels.append({
            "label": group, "rows": ["H{:02d}".format(i) for i in range(16)],
            "columns": ["{:02d}".format(i) for i in range(1, 13)],
            "active": set(names), "sequence_names": names,
            "mirror_columns": group == "Up", "coordinate_system": "MK_fold reference wells",
            "spacing_x_nm": EXTENSION_COLUMN_SPACING_NM,
            # A half-pitch lattice includes H00 without shifting the body sites.
            "spacing_y_nm": EXTENSION_ROW_SPACING_NM / 2,
        })
    return panels
