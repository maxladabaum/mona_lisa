"""Exercise the actual post-load layout, including wide/narrow stage changes."""

import subprocess
import sys


def test_step_one_stays_visible_after_source_load_and_stage_changes():
    # Isolate macOS Tk from other tests' destroyed application roots.
    result = subprocess.run(
        [sys.executable, '-c',
         "import runpy, sys; runpy.run_path(sys.argv[1])['_exercise_source_load']()", __file__],
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_source_load():
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import numpy as np
    import pandas as pd
    import paint_analysis_gui as gui

    os.environ['PAINT_ANALYSIS_DISABLE_DEVELOPMENT_CACHE'] = '1'
    with patch.object(gui.PaintAnalysisApp, '_run_origami_candidate_stage') as run_candidates:
        app = gui.PaintAnalysisApp()
        errors = []
        app.report_callback_exception = lambda _kind, value, _tb: errors.append(str(value))
        app._schedule_origami_zoom_render = Mock()
        try:
            path = Path('step-one-source.csv')
            points = np.array([[10., 10.], [20., 20.], [30., 30.]])
            locs = pd.DataFrame({'frame': [0, 1, 2], 'x': points[:, 0], 'y': points[:, 1]})
            app.loaded = SimpleNamespace(path=path, locs=locs,
                                         info=[{'Pixelsize': 1., 'Width': 100, 'Height': 100}])
            app.corrected_locs = locs
            app.notebook.select(app.origami_tab)
            app.geometry('1400x950')
            app.update()
            assert app.origami_workflow_stage.get() == 'Source'
            payload = dict(source_path=path, points_nm=points, locs=locs,
                           source_label='Corrected localizations', source_params={},
                           render_result=dict(image=np.ones((10, 10)), extent=(0., 100., 0., 100.),
                                              min_density=0., max_density=1., blur_method='smooth'))
            app.worker_queue.put(('result', ('origami_source', payload)))
            app._poll_worker()
            app.update()
            assert app.origami_workflow_stage.get() == 'Identify'
            assert app.origami_source_points_nm is points

            def check_step_one():
                assert app.origami_sidebar.winfo_height() > 300
                assert 'n' in app.origami_sidebar.grid_info()['sticky']
                assert 's' in app.origami_sidebar.grid_info()['sticky']
                button = app.origami_run_candidates_button
                assert button.winfo_ismapped() and not button.instate(['disabled'])
                # Being mapped is insufficient: Tk can place widgets outside a
                # one-pixel frame or below either scrollable viewport.
                for viewport in (app.origami_settings_canvas, app.origami_page_scroll.viewport):
                    assert button.winfo_rooty() >= viewport.winfo_rooty()
                    assert button.winfo_rooty() + button.winfo_height() <= viewport.winfo_rooty() + viewport.winfo_height()
                run_candidates.reset_mock()
                button.invoke()
                run_candidates.assert_called_once_with()

            check_step_one()
            for geometry in ('1000x700', '1400x950'):
                app.geometry(geometry)
                app.update()
                check_step_one()
                for stage in ('Overlay', 'Source'):
                    app._show_origami_stage(stage)
                    app.update()
                    if stage == 'Overlay':
                        assert app.origami_sidebar.winfo_height() > 300
                    else:
                        assert app.origami_page_scroll.viewport.yview() == (0., 1.)
                    app._show_origami_stage('Identify')
                    app.update()
                    check_step_one()
            app._toggle_origami_sidebar()
            app.update()
            assert not app.origami_sidebar.winfo_manager()
            app._toggle_origami_sidebar()
            app.update()
            check_step_one()
            assert not errors, errors
        finally:
            app.destroy()
