import tkinter as tk
from tkinter import ttk
from unittest.mock import Mock

import pytest

from workspace_tab import WorkspaceTab, tab_selector
import tab_dialogs


@pytest.fixture
def root():
    previous = tk._default_root
    app = tk.Tk()
    app.withdraw()
    app.notebook = ttk.Notebook(app)
    app.notebook.pack(fill='both', expand=True)
    for title in ('Raw', 'Classification'):
        app.notebook.add(ttk.Frame(app.notebook), text=title)
    app.notebook.select(1)
    yield app
    app.destroy()
    tk._default_root = previous


def test_nested_views_are_tabs_with_close_guards_and_return_to_parent(root):
    original = root.notebook.tabs()
    parent = WorkspaceTab(root)
    parent.title('Reconstruction')
    child = WorkspaceTab(parent)
    child.title('Inspection')
    assert not isinstance(parent, tk.Toplevel)
    assert not isinstance(child, tk.Toplevel)
    assert parent.winfo_toplevel() is root
    assert child.workspace_parent is parent
    assert child.workspace_notebook is root.notebook
    assert root.notebook.tabs()[:2] == original
    assert root.notebook.select() == str(child._tab_container)
    guard = Mock()
    child.protocol('WM_DELETE_WINDOW', guard)
    child.close_tab_button.invoke()
    guard.assert_called_once_with()
    assert child.winfo_exists()
    child.protocol('WM_DELETE_WINDOW', child.destroy)
    child.close_tab_button.invoke()
    assert not child.winfo_exists()
    assert root.notebook.select() == str(parent._tab_container)
    parent.close_tab_button.invoke()
    assert root.notebook.tabs() == original
    assert root.notebook.select() == original[1]


def test_multiple_inspections_remain_separate_and_parent_closure_cleans_children(root):
    parent = WorkspaceTab(root)
    first, second = WorkspaceTab(parent), WorkspaceTab(parent)
    first.title('Density RMSE'); second.title('Density RMSE')
    assert root.notebook.tab(first._tab_container, 'text') == 'Density RMSE'
    assert root.notebook.tab(second._tab_container, 'text') == 'Density RMSE (2)'
    first.lift()
    assert root.notebook.select() == str(first._tab_container)
    first.withdraw()
    assert root.notebook.tab(first._tab_container, 'state') == 'hidden'
    first.deiconify()
    assert root.notebook.select() == str(first._tab_container)
    parent.destroy()
    assert not first.winfo_exists() and not second.winfo_exists()
    assert len(root.notebook.tabs()) == 2


def test_tab_input_does_not_grab_other_tabs_and_grid_content_is_supported(root):
    tab = WorkspaceTab(root)
    ttk.Label(tab, text='Content').grid(row=0, column=0)
    tab.grab_set()
    assert root.grab_current() is None
    root.notebook.select(0)
    assert root.notebook.index(root.notebook.select()) == 0
    tab.grab_release()


def test_tab_selector_reaches_all_views_and_updates_after_closing(root):
    tabs = [WorkspaceTab(root) for _ in range(12)]
    for index, tab in enumerate(tabs):
        tab.title(f'Inspection {index}')
    selector = tab_selector(root, root.notebook)
    menu = root.nametowidget(selector.cget('menu'))
    menu.tk.call(menu.cget('postcommand'))
    assert menu.index('end') == 13
    menu.invoke(2)
    assert root.notebook.select() == str(tabs[0]._tab_container)
    tabs[-1].destroy()
    menu.tk.call(menu.cget('postcommand'))
    assert menu.index('end') == 12


def test_confirmation_uses_native_popup_and_integer_input_stays_in_tab(root, monkeypatch):
    parent = WorkspaceTab(root)
    for choice in (True, False, None):
        prompt = Mock(return_value=choice)
        monkeypatch.setattr(tab_dialogs.messagebox, "askyesnocancel", prompt)
        assert tab_dialogs.askyesnocancel("Save?", "Save analysis?", parent=parent) is choice
        prompt.assert_called_once_with(title="Save?", message="Save analysis?", parent=root)
        assert len(root.notebook.tabs()) == 3
    parent.destroy()
    def click_button(text):
        current = next(iter(root._workspace_children))
        assert isinstance(current, WorkspaceTab)
        def visit(widget):
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button) and child.cget('text') == text:
                    child.invoke()
                    return True
                if visit(child):
                    return True
            return False
        assert visit(current)
    root.after(10, lambda: click_button('OK'))
    assert tab_dialogs.askinteger('Windows', 'Number of windows', parent=root, initialvalue=12, minvalue=1) == 12
    root.after(10, lambda: next(iter(root._workspace_children)).close_tab_button.invoke())
    assert tab_dialogs.askinteger('Windows', 'Number of windows', parent=root) is None


def test_color_selection_is_a_tab(root):
    def accept():
        tab = next(iter(root._workspace_children))
        controls = next(child for child in tab.winfo_children()
                        if any(isinstance(w, ttk.Button) for w in child.winfo_children()))
        next(w for w in controls.winfo_children() if w.cget('text') == 'Apply').invoke()
    root.after(10, accept)
    rgb, color = tab_dialogs.askcolor('#ff0080', parent=root)
    assert rgb == (255, 0, 128) and color == '#ff0080'
    assert len(root.notebook.tabs()) == 2


def test_real_app_tool_views_use_main_tabs_and_close_without_removing_core_tabs():
    # macOS Tk can hang in update() after earlier tests destroy other Tk roots.
    # Exercise the application's event loop in its own process, as in normal use.
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, '-c',
         "import runpy, sys; from pytest import MonkeyPatch; "
         "runpy.run_path(sys.argv[1])['_exercise_real_app_tool_views'](MonkeyPatch())",
         __file__], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_real_app_tool_views(monkeypatch):
    import paint_analysis_gui as gui
    from reconstruction_inspector import ReconstructionInspector
    previous = tk._default_root
    monkeypatch.setenv('PAINT_ANALYSIS_DISABLE_DEVELOPMENT_CACHE', '1')
    for name in ('showinfo', 'showerror', 'showwarning'):
        monkeypatch.setattr(gui.messagebox, name, lambda *args, **kwargs: pytest.fail(str(args)))
    app = gui.PaintAnalysisApp()
    app.withdraw()
    failures = []
    app.report_callback_exception = lambda _type, value, _trace: failures.append(str(value))
    try:
        core = app.notebook.tabs()
        app.notebook.select(app.origami_tab)
        app.deiconify()
        for geometry in ('1200x850', '1000x700'):
            app.geometry(geometry)
            app.update()
            viewport = app.origami_page_scroll.viewport
            assert viewport.yview() == (0.0, 1.0)
            assert app.origami_settings_canvas.yview() == (0.0, 1.0)
            assert not app.origami_page_scroll.vertical.winfo_ismapped()
            assert not app.origami_settings_scrollbar.winfo_ismapped()
            bottom = viewport.winfo_rooty() + viewport.winfo_height()
            right = viewport.winfo_rootx() + viewport.winfo_width()
            pending = [app.origami_common_actions, app.origami_stage_frames['Source']]
            while pending:
                widget = pending.pop()
                pending.extend(widget.winfo_children())
                assert widget.winfo_ismapped()
                assert widget.winfo_rooty() >= viewport.winfo_rooty()
                assert widget.winfo_rooty() + widget.winfo_height() <= bottom
                assert widget.winfo_rootx() + widget.winfo_width() <= right
            viewport.event_generate('<MouseWheel>', delta=-120)
            app.update()
            assert viewport.yview() == (0.0, 1.0)
        app._show_origami_stage('Identify')
        app.update()
        assert app.origami_settings_scrollbar.winfo_ismapped()
        assert app.origami_settings_canvas.yview()[1] < 1
        app.origami_settings_canvas.yview_moveto(0.5)
        app.origami_page_scroll.viewport.yview_moveto(0.5)
        app._show_origami_stage('Source')
        app.update()
        assert app.origami_page_scroll.viewport.yview() == (0.0, 1.0)
        assert app.origami_settings_canvas.yview() == (0.0, 1.0)
        assert app.origami_common_actions.winfo_rooty() + app.origami_common_actions.winfo_height() <= bottom
        app._open_origami_composite()
        reconstruction = app.origami_composite_window
        assert reconstruction.workspace_notebook is app.notebook
        assert app.notebook.select() == str(reconstruction._tab_container)
        app.geometry('1200x850')
        app.deiconify()
        app.update()
        original_result = reconstruction.result
        for value, height in (('950', 950), ('400', 400), ('auto', 760)):
            reconstruction.plot_height.set(value)
            reconstruction.apply_plot_height()
            app.update()
            assert reconstruction.canvas.get_tk_widget().winfo_height() == height
            assert reconstruction.page_canvas.yview()[0] > 0
            assert reconstruction.result is original_result
        assert reconstruction.settings().bootstrap_count == 0
        reconstruction.bootstrap_enabled.set(True)
        reconstruction.bootstrap_count.set('250')
        reconstruction.bootstrap_seed.set('19')
        config = reconstruction.configuration()
        assert config['settings']['bootstrap_count'] == 250
        assert config['settings']['bootstrap_seed'] == 19
        reconstruction.bootstrap_count.set('34')
        reconstruction.apply_configuration(config)
        assert reconstruction.settings().bootstrap_count == 250
        builds = []
        monkeypatch.setattr(reconstruction, 'build', lambda: builds.append(reconstruction.settings()))
        reconstruction.new_bootstrap_draw()
        assert len(builds) == 1 and builds[0].bootstrap_seed == 20
        reconstruction.bootstrap_count.set('0')
        with pytest.raises(ValueError, match='at least 1'):
            reconstruction.settings()
        reconstruction.bootstrap_enabled.set(False)
        assert reconstruction.settings().bootstrap_count == 0
        reconstruction.normalization.set('fiducial')
        reconstruction.fiducial_radius.set('4')
        config = reconstruction.configuration()
        assert config['settings']['fiducial_normalization'] is True
        assert config['settings']['average_species'] is False
        assert config['settings']['fiducial_radius_nm'] == 4
        reconstruction.fiducial_radius.set('3')
        reconstruction.apply_configuration(config)
        assert reconstruction.settings().fiducial_radius_nm == 4
        assert reconstruction.normalization.get() == 'fiducial'
        # Legacy files with both flags enabled resolve to their effective mode.
        config['settings']['average_species'] = True
        reconstruction.apply_configuration(config)
        assert reconstruction.settings().fiducial_normalization is True
        assert reconstruction.settings().average_species is False
        reconstruction.normalization.set('sum')
        assert not reconstruction.settings().average_species
        assert not reconstruction.settings().fiducial_normalization
        reconstruction.normalization.set('origami')
        assert reconstruction.settings().average_species is True
        assert reconstruction.settings().fiducial_normalization is False
        first = ReconstructionInspector(reconstruction, [], [0, 0], {}, {}, {}, None)
        second = ReconstructionInspector(reconstruction, [], [10, 20], {}, {}, {}, None)
        reconstruction.open_density_rmse()
        rankings = [tab for tab in reconstruction._workspace_children if 'RMSE' in tab.title()]
        assert len(rankings) == 1
        app.update()
        assert not app.global_sidebar_outer.winfo_manager()
        assert first.winfo_exists() and second.winfo_exists()
        assert first.workspace_parent is reconstruction
        app._open_image_analysis_queue()
        app._pop_out_origami_plot()
        reconstruction.toolbar.configure_subplots()
        settings = reconstruction.toolbar._subplot_tab
        assert settings.workspace_parent is reconstruction
        reconstruction.toolbar.configure_subplots()
        assert reconstruction.toolbar._subplot_tab is settings
        assert app.notebook.select() == str(settings._tab_container)
        settings.close_tab_button.invoke()
        assert reconstruction.toolbar._subplot_tab is None
        reconstruction.toolbar.configure_subplots()
        settings = reconstruction.toolbar._subplot_tab
        app.update()
        assert app.notebook.tabs()[:len(core)] == core
        assert not any(isinstance(child, tk.Toplevel) for child in app.winfo_children())
        app.origami_popout_window.close_tab_button.invoke()
        assert app.origami_popout_window is None
        app.image_analysis_queue_window.close_tab_button.invoke()
        reconstruction.close_tab_button.invoke()
        assert first.closed and second.closed and rankings[0].closed
        assert not settings.winfo_exists()
        assert app.notebook.tabs() == core
        app.update()
        assert not failures
    finally:
        app.destroy()
        tk._default_root = previous
