import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from mk_fold_replacements import (
    BOOK_ROWS, EDGE_CHOICES, EDGE_FILENAME, EDGE_PLATE_NAME, PLATE_NAME,
    edge_panel, edge_position, import_edge_records, replacement_panels,
)
from picklist_core import ReplacementSelection, generate_picklist, parse_source1, parse_source2


SHEETS = Path(__file__).resolve().parents[2] / "replacement_sheets"
TARGETS = dict(zip(
    [side + f"{i:02d}" for side in "LR" for i in range(1, 10)],
    ["A01", "B01", "C01", "D01", "E01", "F01", "G01", "M14", "H01",
     "J02", "F16", "I02", "H02", "L02", "K02", "G02", "F02", "E02"],
))


def test_import_matches_all_source_wells_and_shared_targets():
    records = import_edge_records(SHEETS / "MK4-5_Master-X_20uM.csv", SHEETS)
    with (SHEETS / EDGE_FILENAME).open() as handle:
        assert list(csv.DictReader(handle)) == records
    assert len(records) == 90
    assert len({row["Well"] for row in records}) == 90
    for row in records:
        position = row["Position"]
        source_row = next(key for key, value in EDGE_CHOICES.items() if value == row["Choice"])
        column = int(position[1:]) + (1 if position[0] == "L" else 12)
        assert row["Well"] == f"{source_row}{column:02d}"
        assert row["Replace Well"] == row["Ref. Well"] == TARGETS[position]
        assert row["Sequence"] == ""
    panel = edge_panel()
    for choice in EDGE_CHOICES.values():
        assert panel["sequence_names"][("01", "L:" + choice)] == choice + "-L01"
        assert panel["sequence_names"][("09", "L:" + choice)] == choice + "-L09"
        assert panel["sequence_names"][("01", "R:" + choice)] == choice + "-R09"
        assert panel["sequence_names"][("09", "R:" + choice)] == choice + "-R01"


@pytest.mark.parametrize("old,new", [("Giv-L01", "Rec-L01"), ("L01,A01", "L01,Z99")])
def test_import_rejects_invalid_choice_or_reference(tmp_path, old, new):
    source = tmp_path / "bad.csv"
    source.write_text((SHEETS / "MK4-5_Master-X_20uM.csv").read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        import_edge_records(source, SHEETS)


@pytest.mark.parametrize("base_file,hinge", [
    ("book_base.csv", "original"), ("book_base.csv", "balanced_rigid"),
    ("book_base_20uM.csv", "original"), ("book_base_20uM.csv", "balanced_rigid"),
    ("book_base_20uM_interleaved.csv", "balanced_rigid"),
])
@pytest.mark.parametrize("choice", EDGE_CHOICES.values())
def test_all_edge_transfers_replace_correct_staples(base_file, hinge, choice):
    records, _ = parse_source2(SHEETS / EDGE_FILENAME)
    selected = [row for row in records if row["Name"].rsplit("-", 1)[0] == choice]
    base, base_plate = parse_source1(SHEETS / base_file, hinge)
    rows = generate_picklist(SHEETS / base_file,
        [ReplacementSelection(SHEETS / EDGE_FILENAME, [r["Name"] for r in selected], EDGE_PLATE_NAME)],
        ["A01", "A02", "A03"], hinge_type=hinge)
    assert len(rows) == len(base)
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == EDGE_PLATE_NAME} == {
        r["Well"] for r in selected}
    assert {r["Source Well"] for r in rows if r["Source Plate Name"] == base_plate} == {
        r["Well"] for r in base if r["Replacement Well"] not in set(TARGETS.values())}


def test_duplicate_edge_choices_are_rejected_by_picklist_core():
    with pytest.raises(ValueError, match="Duplicate replacement"):
        generate_picklist(SHEETS / "book_base.csv", [ReplacementSelection(
            SHEETS / EDGE_FILENAME, ["Giv-L01", "Rec-L01"], EDGE_PLATE_NAME)], ["A01"])


def test_edge_rectangles_click_switch_deselect_and_preserve_book_settings(tmp_path):
    import tkinter as tk
    from picklist_app import PicklistApp, SetView
    from selection_report import write_replacement_selection_pdf
    root = tk.Tk()
    try:
        view = SetView(root, "MK_fold", SHEETS / "MK_fold_replace.csv", PLATE_NAME,
                       replacement_panels(SHEETS), selection_changed=Mock(), template_requested=Mock())
        root.update()
        assert tuple(view.panel_picker["values"]) == ("Down", "Up")
        assert len(view.circle_sites) == 96
        assert EDGE_PLATE_NAME in view.source_plate_label.get()
        assert str(view.template_button["state"]) == "normal"
        assert view.radius_bar.winfo_ismapped()
        assert view.selected() == []
        def click(name):
            canvas, rectangle, _, _ = view.circle_sites[name]
            assert canvas.type(rectangle) == "rectangle"
            x1, y1, x2, y2 = canvas.coords(rectangle)
            canvas.event_generate("<Motion>", x=round((x1+x2)/2), y=round((y1+y2)/2))
            canvas.event_generate("<Button-1>", x=round((x1+x2)/2), y=round((y1+y2)/2))
            root.update()
        for name in view.circle_sites:
            if not edge_position(name):
                continue
            click(name)
            assert view.variables[name].get()
            assert [n for n in view.selected() if edge_position(n) == edge_position(name)] == [name]
        assert len(view.selected()) == 18
        click("polyT5-L01")
        assert len(view.selected()) == 17
        view.clear()
        view.base_transfer_volume.set("250")
        view.new_selection_concentration.set("75")
        view.replacement_percentage.set("40%")
        click("Rec-L01")
        click("Flip-Giv-R09")
        for book in BOOK_ROWS:
            view.book_var.set(book)
            assert set(view.selected()) == {"Rec-L01", "Flip-Giv-R09"}
            assert view.site_fractions == {name: 0.4 for name in view.selected()}
            assert view.site_concentrations_nm == {name: 75 for name in view.selected()}
        view.panel_var.set("Up")
        view._show_panel()
        assert str(view.template_button["state"]) == "normal"
        assert len(view.circle_sites) == 96
        # The edge locations follow the existing Up horizontal mirror.
        def center(name):
            canvas, rectangle, _, _ = view.circle_sites[name]
            x1, y1, x2, y2 = canvas.coords(rectangle)
            return ((x1+x2)/2, (y1+y2)/2)
        assert center("Giv-R09")[0] < center("Giv-L01")[0]
        assert center("Giv-L01")[1] < center("Giv-L09")[1]
        assert center("Giv-R09")[1] < center("Giv-R01")[1]
        # An edit on Up must repaint the cached Down diagram with the same state.
        root.update()
        click("Giv-L01")
        assert not view.variables["Rec-L01"].get()
        assert len(view.selected()) == 2
        view.panel_var.set("Down")
        view._show_panel()
        assert center("Giv-L01")[0] < center("Giv-R09")[0]
        assert not view.variables["Rec-L01"].get()
        for name in view.selected():
            canvas, rectangle, _, _ = view.circle_sites[name]
            assert canvas.itemcget(rectangle, "fill") == "#00ffff"
        snapshots = PicklistApp._replacement_selection_panels(SimpleNamespace(set_views=[view]))
        assert len(snapshots) == 2
        assert snapshots[0]["selected"] == [("L01", "Giv")]
        assert snapshots[1]["selected"] == [("R09", "Flip-Giv")]
        pdf = tmp_path / "edges.pdf"
        write_replacement_selection_pdf(pdf, snapshots)
        assert b"Flip-Giv-R09" in pdf.read_bytes()
        view.clear()
        assert not view.selected()
        view.panel_var.set("Up")
        view._show_panel()
        for name in ("Giv-L01", "Flip-Giv-R09"):
            canvas, rectangle, _, _ = view.circle_sites[name]
            assert canvas.itemcget(rectangle, "fill") == ""
    finally:
        root.destroy()


def test_app_combines_edges_and_book_handles_and_detects_external_clashes(tmp_path, monkeypatch):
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
        names = [name for name in view.variables if name.startswith("MK_fold_Book1_") or name.startswith("polyT5-")]
        for name in names:
            view.variables[name].set(True)
            view._on_square_toggled(name)
        assert len(view.selected()) == 30
        assert app.check_selections()
        with patch("picklist_app.messagebox.showerror") as error:
            app.generate(app.main_tabs, app.preview_page)
            error.assert_not_called()
        edges = [r for r in app.last_picklist if r["Source Plate Name"] == EDGE_PLATE_NAME]
        assert len(edges) == 18
        assert {r["Source Well"] for r in edges} == {f"I{i:02d}" for i in list(range(2, 11)) + list(range(13, 22))}
        assert all(r["Transfer Volume"] == 250 for r in edges)
        assert all("Tab: MK_fold" in r["Sample Comments"] for r in edges)
        assert sum(len(p["selected_names"]) for p in app.last_selection_panels) == 30
        # Another tab supplying the same edge staple must still be a clash.
        path = tmp_path / "other.csv"
        path.write_text("Well,Name,Sequence,Replace Well\nA01,other,ACGT,A01\n")
        other = Mock(title="Other", path_var=SimpleNamespace(get=lambda: str(path)),
                                plate_name="Other", concentration_nm=20000, selected=lambda: ["other"],
                                mark_conflicts=Mock())
        # Keep the conflict check focused on source routing.
        app._resolve_smart_common_locks = lambda: None
        app.set_views.append(other)
        assert not app.check_selections()
        assert "polyT5-L01" in view.conflicts
    finally:
        app.destroy()


@pytest.mark.parametrize('window_size', [(960, 700), (1100, 760), (1260, 800)])
@pytest.mark.parametrize('panel,far_edge', [('Down', 'polyT5-R01'), ('Up', 'polyT5-L09')])
def test_embedded_mk_fold_edges_remain_reachable_in_narrow_window(tmp_path, monkeypatch, window_size, panel, far_edge):
    import picklist_app
    for setting in ('CONFIG_PATH', 'PLATE_STATE_PATH', 'STORAGE_STATE_PATH'):
        monkeypatch.setattr(picklist_app, setting, tmp_path / (setting + '.json'))
    app = picklist_app.PicklistApp()
    try:
        window_width, window_height = window_size
        app.geometry(f'{window_width}x{window_height}')
        view = next(v for v in app.set_views if v.title == 'MK_fold')
        app.replacement_set_tabs.select(app.set_views.index(view))
        view.panel_var.set(panel)
        view._show_panel()
        app.update()
        scroll = app.replacement_scroll.canvas
        assert scroll.xview()[1] < 1
        horizontal = next(child for child in app.replacement_scroll.winfo_children()
                          if child.winfo_class() == 'TScrollbar' and str(child['orient']) == 'horizontal')
        assert horizontal.winfo_ismapped()
        # The horizontal control stays visible even when the diagram extends
        # below the vertical viewport.
        assert horizontal.winfo_rooty() < app.winfo_rooty() + app.winfo_height()
        near_edge = 'Giv-L01' if panel == 'Down' else 'Giv-R09'
        # Exercise live resizing as well as initial layout. The clicked
        # rectangles must actually be visible on both axes, not merely accept
        # synthetic clicks at hidden canvas coordinates.
        for width, height in [window_size, (1260, 800), (960, 700)]:
            app.geometry(f'{width}x{height}')
            app.update()
            assert not app.attributes('-fullscreen')
            assert (app.winfo_width(), app.winfo_height()) == (width, height)
            for name, horizontal_fraction in [(near_edge, 0), (far_edge, 1)]:
                canvas, rectangle, _, _ = view.circle_sites[name]
                x1, y1, x2, y2 = canvas.coords(rectangle)
                bottom = canvas.winfo_rooty() - app.replacement_scroll.inner.winfo_rooty() + y2
                scroll.xview_moveto(horizontal_fraction)
                scroll.yview_moveto(max(0, bottom + 8 - scroll.winfo_height()) /
                                    app.replacement_scroll.inner.winfo_height())
                app.update()
                assert scroll.winfo_rootx() <= canvas.winfo_rootx() + x1
                assert canvas.winfo_rootx() + x2 <= scroll.winfo_rootx() + scroll.winfo_width()
                assert scroll.winfo_rooty() <= canvas.winfo_rooty() + y1
                assert canvas.winfo_rooty() + y2 <= scroll.winfo_rooty() + scroll.winfo_height()
                previous = view.variables[name].get()
                x, y = round((x1 + x2) / 2), round((y1 + y2) / 2)
                canvas.event_generate('<Motion>', x=x, y=y)
                canvas.event_generate('<Button-1>', x=x, y=y)
                app.update()
                assert view.variables[name].get() != previous
            assert horizontal.winfo_ismapped()
    finally:
        app.destroy()
