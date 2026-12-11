import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mk_fold_replacements import BOOK_ROWS, PLATE_NAME, import_book_records, import_records, replacement_panels
from picklist_core import HingeMixtureSelection, ReplacementSelection, generate_picklist, parse_source1, parse_source2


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
    records = [row for row in records if row["Name"].startswith("MK_fold_Book1_")]
    base, base_plate = parse_source1(SHEETS / base_file, hinge)
    targets = {r["Replace Well"] for r in records}
    rows = generate_picklist(SHEETS / base_file,
        [ReplacementSelection(CSV, [r["Name"] for r in records], PLATE_NAME)],
        ["A01", "A02", "A03"], hinge_type=hinge)
    assert len(rows) == len(base)
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == PLATE_NAME} == {r["Well"] for r in records}
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == base_plate} == {
        r["Well"] for r in base if r["Replacement Well"] not in targets}


@pytest.mark.parametrize("book", range(1, 6))
def test_existing_replacement_at_same_site_is_a_clash(book):
    with pytest.raises(ValueError, match="Duplicate replacement"):
        generate_picklist(SHEETS / "book_base.csv", [
            ReplacementSelection(CSV, ["MK_fold_Book{}_2U6".format(book)], PLATE_NAME),
            ReplacementSelection(SHEETS / "PAINT_R1_replace.csv", ["U-Apt_H15-12_R1"], "SourcePlate6[6]"),
        ], ["A01", "A02", "A03"])


@pytest.mark.parametrize("book", BOOK_ROWS)
def test_physical_map_preserves_body_pitch_edge_and_up_mirror(book):
    from picklist_app import panel_circle_centers, panel_definitions
    from template_generator import EXTENSION_ROW_SPACING_NM
    definitions = {entry[0]: entry for entry in panel_definitions()}
    panels = replacement_panels(SHEETS, book)
    for panel, existing_title, prefix in ((panels[0], "Yaritza Extensions", "D-Apt_"),
                                         (panels[1], "PAINT R1", "U-Apt_")):
        centers = {n: (x, y) for n, x, y in panel_circle_centers(panel) if n}
        assert len(panel["display_sites"]) == 96
        assert panel["active"] <= panel["display_sites"]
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
        for panel in view.panels[:2]:
            view.panel_var.set(panel["label"])
            view._show_panel()
            root.update()
            assert len(view.circle_sites) == 96
            canvas = next(iter(view.circle_sites.values()))[0]
            assert len(canvas.find_withtag("site_ring")) == 96
            for name, (canvas, ring, _, _) in view.circle_sites.items():
                if not name.startswith("MK_fold_Book"):
                    continue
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
        sites = panel_template_positions(panel, {"MK_fold_Book1_1U1", "MK_fold_Book1_2U6"})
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


def test_mk_fold_selected_circles_stay_blue_at_every_percentage():
    import tkinter as tk
    from picklist_app import SetView
    root = tk.Tk()
    root.withdraw()
    try:
        view = SetView(root, "MK_fold", CSV, PLATE_NAME, replacement_panels(SHEETS))
        view.base_transfer_volume.set("250")
        name = next(iter(view.circle_sites))
        for percentage in (0, 10, 50, 100):
            view.replacement_percentage.set(f"{percentage}%")
            view.variables[name].set(True)
            view._on_square_toggled(name)
            assert view.variables[name].get()
            assert view.site_fractions[name] == percentage / 100
            view.panel_var.set("Up")
            view._show_panel()
            view.panel_var.set("Down")
            view._show_panel()
            canvas, ring, dot, _ = view.circle_sites[name]
            assert canvas.itemcget(ring, "fill") == "#00ffff"
            assert canvas.itemcget(ring, "outline") == "#00ffff"
            assert canvas.itemcget(dot, "state") == "hidden"
            assert canvas.itemcget(f"target_{ring}", "fill") == "black"
            view.mark_conflicts({name})
            assert canvas.itemcget(ring, "fill") == "#00ffff"
            assert canvas.itemcget(ring, "outline") == view.CONFLICT_BG
            view.variables[name].set(False)
            view._on_square_toggled(name)
            assert canvas.itemcget(ring, "fill") == ""
    finally:
        root.destroy()


@pytest.mark.parametrize("book,source_row", BOOK_ROWS.items())
def test_app_generates_mk_fold_picklist_with_relocated_base(tmp_path, monkeypatch, book, source_row):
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
        view.book_var.set(book)
        assert view.concentration_nm == 20000
        assert view.desired_concentration_nm.get() == "50"
        view.replacement_percentage.set("100%")
        for name in view.variables:
            if not name.startswith("MK_fold_Book"):
                continue
            view.variables[name].set(True)
            view._on_square_toggled(name)
        assert len(view.selected()) == 12
        assert app.check_selections()
        with patch("picklist_app.messagebox.showerror") as error:
            app._make_picklist()
            app.generate(app.main_tabs, app.preview_page)
            error.assert_not_called()
        sources = [row for row in app.last_picklist if row["Source Plate Name"] == PLATE_NAME]
        assert {row["Source Well"] for row in sources} == {source_row + "{:02d}".format(i) for i in range(1, 24, 2)}
        assert all(row["Transfer Volume"] == 250 for row in sources)
        assert all("Tab: MK_fold" in row["Sample Comments"] for row in sources)
        assert all(book.replace(" ", "") in row["Sample Comments"] for row in sources)
        assert sum(len(p["selected_names"]) for p in app.last_selection_panels) == 12
        view.book_var.set("Book 2" if book == "Book 1" else "Book 1")
        assert app.last_picklist == []
    finally:
        app.destroy()


def test_hinge_dropdown_remembers_mixture_with_interleaved_base(tmp_path, monkeypatch):
    import picklist_app
    for setting in ("CONFIG_PATH", "PLATE_STATE_PATH", "STORAGE_STATE_PATH"):
        monkeypatch.setattr(picklist_app, setting, tmp_path / (setting + ".json"))
    app = picklist_app.PicklistApp()
    app.withdraw()
    try:
        label = picklist_app.MANUAL_HINGE_TYPES["mk_fold_mixture"]
        assert label in app.hinge_picker["values"]
        app.hinge_type.set(label)
        app.hinge_mixture_stock_um.set("180")
        app.base_plate.set("LowConc base plate — 20 µM (interleaved)")
        assert app._selected_hinge_type() == "mk_fold_mixture"
        app._flush_config()
    finally:
        app.destroy()
    app = picklist_app.PicklistApp()
    app.withdraw()
    try:
        assert app._selected_hinge_type() == "mk_fold_mixture"
        assert app._selected_hinge_mixture().concentration_nm == 10000
        assert str(app.hinge_mixture_stock_entry["state"]) == "normal"
        app.hinge_type.set(picklist_app.HINGE_TYPES["balanced_rigid"])
        assert app._selected_hinge_mixture() is None
    finally:
        app.destroy()


def test_book_import_preserves_every_supplied_sequence_and_source():
    records = import_book_records(SHEETS / "MK4-4_NewHandle.csv", SHEETS)
    with CSV.open() as handle:
        assert list(csv.DictReader(handle)) == records
    assert len(records) == 60
    for book, source_row in BOOK_ROWS.items():
        variants = [row for row in records if row["Book"] == book]
        assert {row["Well"] for row in variants} == {
            source_row + "{:02d}".format(i) for i in range(1, 24, 2)}
        for row in variants:
            assert tuple(row[key] for key in ("Ref. Well", "Replace Well", "Origami Row", "Origami Column")) == EXPECTED[row["Original Name"]][1:]
    assert next(row for row in records if row["Well"] == "I13")["Sequence"] == "AGGGAGTTAAAGGCCGTTGATACCTTCCTTAAGAGTTCA"


@pytest.mark.parametrize("book,source_row", BOOK_ROWS.items())
def test_book_switch_preserves_both_panels_and_routes_transfers(book, source_row):
    import tkinter as tk
    from picklist_app import PicklistApp, SetView
    root = tk.Tk()
    try:
        changed = Mock()
        view = SetView(root, "MK_fold", CSV, PLATE_NAME, replacement_panels(SHEETS), selection_changed=changed)
        assert tuple(view.book_picker["values"]) == tuple(BOOK_ROWS)
        assert view.book_var.get() == "Book 1"
        for name in ("MK_fold_Book1_1D1", "MK_fold_Book1_2U6"):
            view.variables[name].set(True)
            view.site_fractions[name] = 0.5
            view.site_concentrations_nm[name] = 75.0
        view.panel_var.set("Up")
        view._show_panel()
        view.book_var.set(book)
        root.update()
        prefix = "MK_fold_" + book.replace(" ", "") + "_"
        assert set(view.selected()) == {prefix + "1D1", prefix + "2U6"}
        assert view.panel_var.get() == "Up"
        assert len(view.variables) == 102
        assert len(view.circle_sites) == 96
        assert view.site_fractions == {name: 0.5 for name in view.selected()}
        assert view.site_concentrations_nm == {name: 75.0 for name in view.selected()}
        changed.assert_called_once()
        rows = generate_picklist(SHEETS / "book_base_20uM_interleaved.csv",
            [ReplacementSelection(CSV, view.selected(), PLATE_NAME)],
            ["A01", "A02", "A03"], hinge_type="balanced_rigid")
        assert {row["Source Well"] for row in rows if row["Source Plate Name"] == PLATE_NAME} == {source_row + "13", source_row + "21"}
        snapshots = PicklistApp._replacement_selection_panels(SimpleNamespace(set_views=[view]))
        assert {panel["group"] for panel in snapshots} == {"MK_fold · " + book}
        assert {name for panel in snapshots for name in panel["selected_names"]} == set(view.selected())
        view.clear()
        assert view.selected() == []
    finally:
        root.destroy()


@pytest.mark.parametrize("base_file,stock,volume", [
    ("book_base.csv", 200000, 900),
    ("book_base_20uM.csv", 20000, 90),
    ("book_base_20uM_interleaved.csv", 20000, 90),
])
@pytest.mark.parametrize("hinge", ["original", "balanced_rigid"])
def test_hinge_mixture_replaces_all_hinges_at_per_staple_concentration(base_file, stock, volume, hinge):
    base, base_plate = parse_source1(SHEETS / base_file, "balanced_rigid")
    plan = {}
    rows = generate_picklist(SHEETS / base_file, [], ["A01", "A02"],
        hinge_type=hinge, transfer_volume_nl=25, base_concentration_nm=stock,
        transfer_increment_nl=2.5, replacement_plan=plan,
        hinge_mixture=HingeMixtureSelection(PLATE_NAME, "O23"))
    assert {row["Source Well"] for row in rows if row["Source Plate Name"] == base_plate} == {
        row["Well"] for row in base if not row["Hinge Type"]}
    mixture = [row for row in rows if row["Source Plate Name"] == PLATE_NAME]
    assert len(mixture) == 1
    assert mixture[0]["Source Well"] == "O23"
    assert mixture[0]["Transfer Volume"] == volume
    assert "18 staples" in mixture[0]["Sample Comments"]
    assert len(rows) == len(base) - 18 + 1
    assert len(plan["hinge_mixture"]["replaced_wells"]) == 18
    assert plan["hinge_mixture"]["total_concentration_nm"] == 100000


def test_hinge_mixture_rejects_clashes_and_invalid_stock(tmp_path):
    path = tmp_path / "hinge.csv"
    path.write_text("Well,Name,Sequence,Replace Well\nA01,hinge,ACGT,I01\n")
    mixture = HingeMixtureSelection(PLATE_NAME, "O23")
    with pytest.raises(ValueError, match="conflicts with the flexible hinge mixture"):
        generate_picklist(SHEETS / "book_base.csv",
            [ReplacementSelection(path, ["hinge"], "Other")], ["A01"], hinge_mixture=mixture)
    with pytest.raises(ValueError, match="finite and positive"):
        generate_picklist(SHEETS / "book_base.csv", [], ["A01"],
            hinge_mixture=HingeMixtureSelection(PLATE_NAME, "O23", 0))


@pytest.mark.parametrize("required,minimum,increment,expected", [
    (90, 25, 25, 100),
    (100, 25, 25, 100),
    (100.1, 25, 25, 125),
    (10, 25, 25, 25),
    (10, 30, 25, 50),
    (90, 25, 2.5, 90),
    (90.1, 25, 2.5, 92.5),
])
def test_hinge_mixture_rounds_up_and_records_actual_dose(required, minimum, increment, expected):
    plan = {}
    rows = generate_picklist(SHEETS / "book_base_20uM_interleaved.csv", [], ["A01", "A02"],
        transfer_volume_nl=50, base_concentration_nm=20000,
        minimum_transfer_nl=minimum, transfer_increment_nl=increment, replacement_plan=plan,
        hinge_mixture=HingeMixtureSelection(PLATE_NAME, "O23", 50 * 20000 * 18 / required))
    mixture = next(row for row in rows if row["Source Plate Name"] == PLATE_NAME)
    assert mixture["Transfer Volume"] == expected
    assert plan["hinge_mixture"]["transfer_volume_nl"] == expected
    assert plan["hinge_mixture"]["required_volume_nl"] == pytest.approx(required)
    assert plan["hinge_mixture"]["delivered_concentration_nm"] == pytest.approx(50 * expected / required)


def test_app_hinge_mixture_alone_and_with_books(tmp_path, monkeypatch):
    from unittest.mock import patch
    import picklist_app
    for setting in ("CONFIG_PATH", "PLATE_STATE_PATH", "STORAGE_STATE_PATH"):
        monkeypatch.setattr(picklist_app, setting, tmp_path / (setting + ".json"))
    app = picklist_app.PicklistApp()
    app.withdraw()
    try:
        app.barcode_guard.enabled.set(False)
        app.manual_final_volume.set("100")
        app.manual_base_target.set("50")
        app.manual_scaffold_target.set("1")
        view = next(v for v in app.set_views if v.title == "MK_fold")
        assert not hasattr(view, "hinge_mixture_enabled")
        app.hinge_type.set(picklist_app.MANUAL_HINGE_TYPES["mk_fold_mixture"])
        assert str(app.hinge_mixture_stock_entry["state"]) == "normal"
        assert app.check_selections()
        with patch("picklist_app.messagebox.showerror") as error:
            app._make_picklist()
            app.generate(app.main_tabs, app.preview_page)
            error.assert_not_called()
        mixture = next(row for row in app.last_picklist if row["Source Plate Name"] == PLATE_NAME)
        assert mixture["Source Well"] == "O23"
        assert mixture["Transfer Volume"] == 900
        assert app.last_hinge_type == "mk_fold_mixture"
        assert app.last_selection_panels[0]["selected"] == [("O", "23")]
        assert app.last_replacement_plan["hinge_mixture"]["staple_count"] == 18
        view.book_var.set("Book 5")
        assert app._selected_hinge_type() == "mk_fold_mixture"
        assert app.last_picklist == []
        view.variables["MK_fold_Book5_1D1"].set(True)
        view._on_square_toggled("MK_fold_Book5_1D1")
        with patch("picklist_app.messagebox.showerror") as error:
            app.generate(app.main_tabs, app.preview_page)
            error.assert_not_called()
        assert {row["Source Well"] for row in app.last_picklist if row["Source Plate Name"] == PLATE_NAME} == {"O23", "I13"}
        from storage_copy import change_replacement_percentage
        copied = change_replacement_percentage({
            "run_name": "MK mixture", "picklist": app.last_picklist,
            "destination_plate_name": app.destination_plate.get(),
            "replacement_plan": app.last_replacement_plan,
            "selection_panels": app.last_selection_panels,
        }, 0, 384)
        assert [row["Transfer Volume"] for row in copied["picklist"]
                if row["Source Plate Name"] == PLATE_NAME and row["Source Well"] == "O23"] == [900]
        assert all(row["Source Well"] != "I13" for row in copied["picklist"] if row["Source Plate Name"] == PLATE_NAME)
        assert not any(panel["label"].startswith("Flexible hinge mixture") for panel in
                       app._replacement_selection_panels({"MK_fold_Book5_1D1"}))
        pdf = tmp_path / "mixture.pdf"
        from selection_report import write_replacement_selection_pdf
        write_replacement_selection_pdf(pdf, app.last_selection_panels)
        assert pdf.read_bytes().startswith(b"%PDF")
        app.hinge_mixture_stock_um.set("200")
        assert app.last_picklist == []
        view.clear()
        assert app._selected_hinge_type() == "mk_fold_mixture"
        app.hinge_type.set(picklist_app.HINGE_TYPES["balanced_rigid"])
        assert app._selected_hinge_mixture() is None
        assert str(app.hinge_mixture_stock_entry["state"]) == "disabled"
        assert view.selected() == []
    finally:
        app.destroy()
