import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mk_fold_replacements import PLATE_NAME, import_records, replacement_panels
from picklist_core import ReplacementSelection, generate_picklist, parse_source1, parse_source2


SHEETS = Path(__file__).resolve().parents[1] / "replacement_sheets"
CSV = SHEETS / "MK_fold_replace.csv"
EXPECTED = {
    "1D1": ("B01", "L08", "L08", "H00", "01"),
    "1D5": ("B05", "I15", "I15", "H13", "01"),
    "2D2": ("C02", "J13", "J13", "H01", "11"),
    "2D6": ("C06", "I13", "I13", "H15", "11"),
    "1DH2": ("D01", "B04", "B04", "H07", "05"),
    "2DH2": ("D02", "E09", "E09", "H09", "07"),
    "1U1": ("F01", "C19", "K08", "H00", "01"),
    "1U5": ("F05", "H15", "H15", "H13", "01"),
    "2U2": ("G02", "M13", "M13", "H01", "12"),
    "2U6": ("G06", "D20", "H14", "H15", "12"),
    "1UH2": ("H01", "A03", "A03", "H07", "06"),
    "2UH2": ("H02", "D09", "D09", "H09", "07"),
}


def test_import_preserves_tsv_and_resolves_reference_locations():
    records = import_records(SHEETS / "myoungseok_folding.tsv", SHEETS)
    with CSV.open() as handle:
        assert list(csv.DictReader(handle)) == records
    assert len(records) == 12
    for row in records:
        assert tuple(row[key] for key in ("Well", "Ref. Well", "Replace Well", "Origami Row", "Origami Column")) == EXPECTED[row["Original Name"]]
        assert row["Name"] == "MK_fold_" + row["Original Name"]


@pytest.mark.parametrize("old,new,message", [
    ("L08", "A01", "No Down origami site"),
    ("L08", "Z99", "Unknown MK_fold reference"),
    ("AGGGAGTTAAAGGCCGTTGATACC", "AAAA", "body does not match"),
])
def test_import_rejects_unresolved_or_mismatched_references(tmp_path, old, new, message):
    path = tmp_path / "bad.tsv"
    path.write_text((SHEETS / "myoungseok_folding.tsv").read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=message):
        import_records(path, SHEETS)


@pytest.mark.parametrize("base_file,hinge", [
    ("book_base.csv", "original"),
    ("book_base.csv", "balanced_rigid"),
    ("book_base_20uM.csv", "original"),
    ("book_base_20uM.csv", "balanced_rigid"),
    ("book_base_20uM_interleaved.csv", "balanced_rigid"),
])
def test_transfers_use_overhang_wells_and_remove_reference_staples(base_file, hinge):
    records, _ = parse_source2(CSV)
    base, base_plate = parse_source1(SHEETS / base_file, hinge)
    targets = {r["Replace Well"] for r in records}
    rows = generate_picklist(SHEETS / base_file,
        [ReplacementSelection(CSV, [r["Name"] for r in records], PLATE_NAME)],
        ["A01", "A02", "A03"], hinge_type=hinge)
    assert len(rows) == len(base)
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == PLATE_NAME} == {r["Well"] for r in records}
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == base_plate} == {
        r["Well"] for r in base if r["Replacement Well"] not in targets}


def test_existing_replacement_at_same_site_is_a_clash():
    with pytest.raises(ValueError, match="Duplicate replacement"):
        generate_picklist(SHEETS / "book_base.csv", [
            ReplacementSelection(CSV, ["MK_fold_2U6"], PLATE_NAME),
            ReplacementSelection(SHEETS / "PAINT_R1_replace.csv", ["U-Apt_H15-12_R1"], "SourcePlate6[6]"),
        ], ["A01", "A02", "A03"])


def test_physical_map_preserves_body_pitch_edge_and_up_mirror():
    from picklist_app import panel_circle_centers, panel_definitions
    from template_generator import EXTENSION_ROW_SPACING_NM
    definitions = {entry[0]: entry for entry in panel_definitions()}
    panels = replacement_panels(SHEETS)
    for panel, existing_title, prefix in ((panels[0], "Yaritza Extensions", "D-Apt_"),
                                         (panels[1], "PAINT R1", "U-Apt_")):
        centers = {n: (x, y) for n, x, y in panel_circle_centers(panel) if n}
        existing = definitions[existing_title][3][0]
        reference = {n: (x, y) for n, x, y in panel_circle_centers(existing)}
        for (row, column), name in panel["sequence_names"].items():
            if row == "H00":
                assert centers[name][1] == 0
                continue
            old_name = prefix + row + "-" + column + ("_R1" if panel["label"] == "Up" else "")
            x, y = reference[old_name]
            assert centers[name] == pytest.approx((x, y + EXTENSION_ROW_SPACING_NM / 2))
    assert panels[0]["mirror_columns"] is False
    assert panels[1]["mirror_columns"] is True


def test_gui_clicks_all_sites_and_keeps_them_in_selection_reports(tmp_path):
    import tkinter as tk
    from picklist_app import ACTIVE_REPLACEMENT_TABS, PicklistApp, SetView
    from selection_report import write_replacement_selection_pdf
    root = tk.Tk()
    try:
        assert "MK_fold" in ACTIVE_REPLACEMENT_TABS
        view = SetView(root, "MK_fold", CSV, PLATE_NAME, replacement_panels(SHEETS), selection_changed=Mock())
        assert view.selected() == []
        for panel in view.panels:
            view.panel_var.set(panel["label"])
            view._show_panel()
            root.update()
            assert len(view.circle_sites) == 6
            for name, (canvas, ring, _, _) in view.circle_sites.items():
                x1, y1, x2, y2 = canvas.coords(ring)
                # Invoke the actual canvas click binding, including nearest-site hit testing.
                canvas.event_generate("<Button-1>", x=round((x1+x2)/2), y=round((y1+y2)/2))
                assert view.variables[name].get()
        assert len(view.selected()) == 12
        snapshots = PicklistApp._replacement_selection_panels(SimpleNamespace(set_views=[view]))
        assert sum(len(p["selected_names"]) for p in snapshots) == 12
        assert all(p["spacing_y_nm"] == 2.55 for p in snapshots)
        assert all(("H00", "01") in p["selected"] for p in snapshots)
        from picklist_app import OrigamiTemplateView, panel_template_positions
        editor = Mock()
        panel = view.panels[1]
        sites = panel_template_positions(panel, {"MK_fold_1U1", "MK_fold_2U6"})
        OrigamiTemplateView.load_replacement_panel(editor, "MK_fold", panel, sites)
        editor.spacing_y_var.set.assert_called_once_with("2.55")
        editor._rebuild_grid.assert_called_once_with(selected_sites={(0, 0), (15, 11)})
        pdf = tmp_path / "selections.pdf"
        write_replacement_selection_pdf(pdf, snapshots)
        assert pdf.read_bytes().startswith(b"%PDF")
        view.clear()
        assert view.selected() == []
    finally:
        root.destroy()


def test_app_generates_mk_fold_picklist_with_relocated_base(tmp_path, monkeypatch):
    from unittest.mock import patch
    import picklist_app
    for setting in ("CONFIG_PATH", "PLATE_STATE_PATH", "STORAGE_STATE_PATH"):
        monkeypatch.setattr(picklist_app, setting, tmp_path / (setting + ".json"))
    app = picklist_app.PicklistApp()
    app.withdraw()
    try:
        app.barcode_guard.enabled.set(False)
        app.base_plate.set("LowConc base plate — 20 µM (interleaved)")
        app.manual_final_volume.set("100")
        app.manual_base_target.set("5")
        app.manual_scaffold_target.set("1")
        view = next(v for v in app.set_views if v.title == "MK_fold")
        assert view.concentration_nm == 200000
        assert view.desired_concentration_nm.get() == "50"
        view.replacement_percentage.set("100%")
        for name in view.variables:
            view.variables[name].set(True)
            view._on_square_toggled(name)
        assert len(view.selected()) == 12
        assert app.check_selections()
        with patch("picklist_app.messagebox.showerror") as error:
            app._make_picklist()
            app.generate(app.main_tabs, app.preview_page)
            error.assert_not_called()
        sources = [row for row in app.last_picklist if row["Source Plate Name"] == PLATE_NAME]
        assert {row["Source Well"] for row in sources} == {values[0] for values in EXPECTED.values()}
        assert all(row["Transfer Volume"] == 25 for row in sources)
        assert all("Tab: MK_fold" in row["Sample Comments"] for row in sources)
        assert sum(len(p["selected_names"]) for p in app.last_selection_panels) == 12
    finally:
        app.destroy()
