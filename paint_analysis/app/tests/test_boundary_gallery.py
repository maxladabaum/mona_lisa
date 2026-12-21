from types import SimpleNamespace
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
import ast
from pathlib import Path


def window_method(name, namespace):
    path = Path(__file__).parents[1] / 'paint_analysis_gui.py'
    method = next(node for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]

import pytest


@pytest.mark.parametrize('passed,color', [(True, '#22c55e'), (False, '#ef4444')])
def test_gallery_border_uses_saved_candidate_index(passed, color):
    params = dict(boundary_settings={'enabled': True}, boundary_passed=[not passed, passed])
    method = window_method('_draw_boundary_gallery_border',
        dict(saved_gallery_classification=lambda app, result, index: (params, 1, 'saved')))
    app = SimpleNamespace(origami_show_boundary_filter=SimpleNamespace(get=lambda: True))
    axis = Figure().subplots()
    method(app, axis, object(), 0, 20, 30, 100, 50)
    assert len(axis.patches) == 1
    border = axis.patches[0]
    assert border.get_edgecolor() == to_rgba(color)
    assert border.get_xy() == (20.5, 30.5)
    assert border.get_width() == 99


@pytest.mark.parametrize('visible,evaluated', [(False, True), (True, False)])
def test_no_border_when_hidden_or_boundary_not_applied(visible, evaluated):
    method = window_method('_draw_boundary_gallery_border', dict(saved_gallery_classification=lambda *args:
        (dict(boundary_settings={'enabled': evaluated}, boundary_passed=[True]), 0, 'saved')))
    app = SimpleNamespace(origami_show_boundary_filter=SimpleNamespace(get=lambda: visible))
    axis = Figure().subplots()
    method(app, axis, object(), 0, 0, 0, 100, 50)
    assert not axis.patches
