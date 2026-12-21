from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from classification_design import DesignManifest
from test_binary_occupancy import experiment


def design_fixture():
    args = experiment(1)
    document, grid = args[4], args[5]['Red']
    for d in document['designs']:
        d['barcode_sites'] = [[['H01', '11'], ['H03', '11']], [['H13', '11'], ['H15', '11']]]
        d['always_on_sites'] = [['H07', '12'], ['H09', '12']]
    return document, grid, args[1]['Red']['params']


@pytest.mark.parametrize('mirror_x,mirror_y', [(False, False), (True, False), (False, True), (True, True)])
def test_design_sites_fractions_and_mirror_orientation(mirror_x, mirror_y):
    document, grid, params = design_fixture()
    params.update(mirror_all_templates=mirror_x, mirror_template_y=mirror_y)
    layout = DesignManifest(document).layout('Green', grid, params)
    signs = np.array([-1 if mirror_x else 1, -1 if mirror_y else 1])
    # H01-C06, in the canvas; then H01-C11 at the opposite end of the origami.
    np.testing.assert_allclose(layout['points'][0], [grid[:, 0].min()+69.4, grid[:, 1].max()] * signs)
    np.testing.assert_allclose(layout['points'][40], [grid[:, 0].min()+9.9, grid[:, 1].max()] * signs)
    np.testing.assert_allclose(layout['fractions'][[0, 40, 41, 42, 43, 44, 45]], [.7, 0, 0, 1, 1, 1, 1])
    assert layout['code'] == '01'
    assert list(layout['roles']).count('canvas') == 40


def test_matching_uses_barcode_not_export_ordinal_and_checks_saved_bits():
    document, grid, params = design_fixture()
    index = DesignManifest(document)
    assert index.find('design_9999_code_001', params)['name'] == 'Green'
    with pytest.raises(ValueError, match='No manifest design'):
        index.find('Unclassified', params)
    with pytest.raises(ValueError, match='saved classification bits'):
        index.find('Green', dict(params, logical_model={'active_bits': [1, 0]}))
    wrong = grid.copy(); wrong[:, 0] *= .97
    with pytest.raises(ValueError, match='spacing or central gap'):
        index.layout('Green', wrong, params)


def test_explicit_reconstruction_code_overrides_original_name_without_mutating_classification():
    from reconstruction_inspector import template_layout
    from fiducial_normalization import fiducial_definition
    document, grid, params = design_fixture()
    params = dict(params, logical_model=dict(active_bits=(0, 0)))
    before = deepcopy(params)
    layout = template_layout(document, 'Red', grid, params, {'code': '01'})
    assert layout['name'] == 'Green' and layout['code'] == '01'
    definition = fiducial_definition('Red', {'params': params}, grid, document, {'code': '01'})
    assert definition['layout']['name'] == 'Green'
    assert params == before
    assert DesignManifest(document).layout('Red', grid, params)['name'] == 'Red'
    with pytest.raises(ValueError, match='absent from the image manifest'):
        template_layout(document, 'Red', grid, params, {'code': '111'})


def test_symmetrized_design_preserves_weight_and_both_orientations():
    document, grid, params = design_fixture()
    index = DesignManifest(document)
    original = index.layout('Green', grid, params)
    result = index.layout('Green', grid, params, symmetrized=True)
    assert result['fractions'].sum() == pytest.approx(original['fractions'].sum())
    values = {tuple(np.round(p, 8)): v for p, v in zip(result['points'], result['fractions'])}
    for p, v in values.items():
        assert values[tuple(-np.array(p))] == pytest.approx(v)


def test_invalid_manifest_does_not_silently_show_a_wrong_design():
    document, grid, params = design_fixture()
    duplicate = deepcopy(document); duplicate['designs'].append(deepcopy(duplicate['designs'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        DesignManifest(duplicate)
    document['designs'][0]['image_sites'][0]['replacement_fraction'] = float('nan')
    with pytest.raises(ValueError, match='fractions'):
        DesignManifest(document).layout('Red', grid, params)


def app_with_manifest():
    from test_analysis_view_restore import app, populate
    from origami_analysis import align_picked_origamis
    live = populate(app())
    document, grid, params = design_fixture()
    classes = list(live.origami_multi_template_results.values())
    live.origami_multi_template_results = {}
    live.origami_multi_template_overlay_results = {}
    for name, entry in zip(('Red', 'Green'), classes):
        entry = dict(picks=replace(entry['picks'], template_points_nm=grid), params=dict(params))
        live.origami_multi_template_results[name] = entry
        accepted = [r for r, keep in zip(entry['picks'].aligned_regions, entry['picks'].accepted_mask) if keep]
        result = align_picked_origamis(accepted, rows=8, columns=12, spacing_x_nm=9.9,
            spacing_y_nm=5.1, site_radius_nm=2, prealigned=True, use_g5m=False, grid_points_nm=grid)
        settings = dict(rows=8, columns=12, spacing_x_nm=9.9, spacing_y_nm=5.1,
                        pixel_size_nm=1, padding_nm=15, blur_nm=1)
        live.origami_multi_template_overlay_results[name] = dict(result=result, render_settings=settings)
    live.origami_multi_template_counts = {n: e['picks'].accepted_count for n, e in live.origami_multi_template_results.items()}
    live.origami_pick_result = live.origami_multi_template_results['Green']['picks']
    live.origami_identification_params = dict(params)
    live.origami_template_result_view.set('Green')
    live.origami_result = live.origami_multi_template_overlay_results['Green']['result']
    live.origami_result_render_settings = settings
    live.origami_image_manifest = document
    live.origami_plot_option.set('Aligned density')
    live._draw_aligned_density_display_overlays = Mock()
    return live


@pytest.fixture(autouse=True)
def restore_tk_root():
    import tkinter as tk
    old = tk._default_root
    yield
    tk._default_root = old


def test_single_and_all_template_views_show_designs_and_shared_limits():
    live = app_with_manifest()
    live.render_origami_plot()
    measured, expected = live.origami_figure.axes[:2]
    assert 'Aligned density' in measured.get_title()
    assert 'Barcode 01' in expected.get_title()
    assert len(expected.images) == 1 and not expected.collections
    assert expected.images[0].get_array().shape == measured.images[0].get_array().shape
    assert tuple(expected.images[0].get_extent()) == tuple(measured.images[0].get_extent())
    assert measured.get_xlim() == expected.get_xlim()
    assert measured.get_ylim() == expected.get_ylim()
    expected.set_xlim(-30, 30)
    assert measured.get_xlim() == (-30, 30)
    live.origami_template_result_view.set('All templates')
    live.render_origami_plot()
    assert sum('Simulated aligned density' in a.get_title() for a in live.origami_figure.axes) == 2
    assert live._origami_navigation_mode() == 'density'
    assert live.origami_density_page_count == 1


def test_all_template_comparisons_are_paged_and_only_build_visible_overlays():
    live = app_with_manifest()
    entry = live.origami_multi_template_results['Green']
    live.origami_multi_template_results = {f'design_{i:04d}_code_001': entry for i in range(13)}
    live.origami_multi_template_overlay_results = {}
    live.overlay_origamis = Mock()
    live.origami_template_result_view.set('All templates')
    live.render_origami_plot()
    assert live.origami_density_page_count == 3
    assert len(live.origami_figure.axes) == 18  # Six measured/design pairs and six design scales.
    live.origami_density_page.set(3)
    live.render_origami_plot()
    assert len(live.origami_figure.axes) == 3
    assert live.overlay_origamis.call_args.kwargs['template_name'] == 'design_0012_code_001'


def test_manifest_is_embedded_in_analysis_and_cleared_by_legacy_restore(tmp_path):
    from analysis_session import save_analysis_session, load_analysis_session
    live = app_with_manifest()
    payload = live._capture_origami_analysis()
    path = tmp_path / 'design.paintanalysis'
    save_analysis_session(path, payload)
    reopened = load_analysis_session(path, live._analysis_record_types())
    assert reopened['state']['origami_image_manifest'] == live.origami_image_manifest
    # Install without invoking GUI overlay restoration; a legacy archive must
    # not retain the manifest from the previously open analysis.
    from test_analysis_session import fixture
    legacy = fixture()
    live._install_origami_analysis(legacy, render=False)
    assert live.origami_image_manifest is None
    assert live.origami_manifest_label.get() == 'No image manifest loaded'


def test_loader_keeps_previous_manifest_on_error_and_redraws_on_success(tmp_path, monkeypatch):
    import json
    import paint_analysis_gui as gui
    live = app_with_manifest()
    original = live.origami_image_manifest
    live._file_dialog_initial_dir = lambda: tmp_path
    live._remember_file_dialog_dir = Mock()
    live.render_origami_plot = Mock()
    path = tmp_path / 'manifest.json'
    monkeypatch.setattr(gui.filedialog, 'askopenfilename', lambda **kwargs: str(path))
    error = Mock(); monkeypatch.setattr(gui.messagebox, 'showerror', error)
    path.write_text('{}')
    live.load_classification_manifest()
    assert live.origami_image_manifest is original
    error.assert_called_once()
    live.render_origami_plot.assert_not_called()
    path.write_text(json.dumps(original))
    live.load_classification_manifest()
    assert live.origami_image_manifest_path == path
    assert '3 designs' in live.origami_manifest_label.get()
    live.render_origami_plot.assert_called_once()
    live.clear_classification_manifest()
    assert live.origami_image_manifest is None
    assert '_design_manifest_index' not in live.__dict__


def test_empty_classification_still_displays_expected_design():
    live = app_with_manifest()
    picks = replace(live.origami_pick_result, accepted_mask=np.zeros_like(live.origami_pick_result.accepted_mask))
    live.origami_pick_result = picks
    live.origami_multi_template_results['Green']['picks'] = picks
    live.origami_result = None
    live.render_origami_plot()
    assert 'Barcode 01' in live.origami_figure.axes[1].get_title()


def test_saved_manifest_is_available_to_selective_reconstruction_loader(tmp_path):
    from analysis_session import save_analysis_session
    from reconstruction_analysis import load_reconstruction_from_analysis
    live = app_with_manifest()
    path = tmp_path / 'saved.paintanalysis'
    save_analysis_session(path, live._capture_origami_analysis())
    owner = load_reconstruction_from_analysis(path)
    assert owner.origami_image_manifest == live.origami_image_manifest
    assert owner.origami_composite_configuration is None


def test_reconstruction_applies_classification_manifest_without_file_dialog():
    import tkinter as tk
    from types import SimpleNamespace
    from origami_composite_ui import CompositeWindow
    document, grid, params = design_fixture()
    variables = lambda: {k: tk.StringVar(value='') for k in (
        'code', 'color', 'x_shift_nm', 'y_shift_nm', 'include', 'rotation_deg',
        'mirror_x', 'mirror_y', 'brightness', 'fill_percent')}
    interpreter = tk.Tcl(); tk._default_root = interpreter
    window = SimpleNamespace(first_params=lambda: params, full_grid=lambda p: grid,
        rows={'Green': variables()}, refresh_templates=Mock(), reconstruction_owner=None,
        variables={k: tk.DoubleVar(value=0) for k in ('left_nm','top_nm','width_nm','height_nm','rotation_deg')},
        mirror_x=tk.BooleanVar(value=True), mirror_y=tk.BooleanVar(value=True),
        invalidate=Mock(), sort_mapping_rows=Mock(), status=tk.StringVar())
    CompositeWindow.apply_picklist_manifest(window, document, 'Classification manifest')
    assert window.batch_manifest is document
    assert window.rows['Green']['code'].get() == '01'
    assert window.rows['Green']['color'].get() == 'Green'
    assert window.variables['width_nm'].get() == pytest.approx(49.5)
    assert not window.mirror_x.get() and not window.mirror_y.get()


def test_simulated_gaussian_has_requested_fwhm_and_integrated_site_weight():
    from classification_design import simulated_design_density
    layout = dict(points=np.array([[0., 0.]]), fractions=np.array([.4]))
    image = simulated_design_density(layout, extent=(-20.125, 20.125, -20.125, 20.125),
                                     shape=(161, 161), fwhm_nm=7.5)
    assert image[80, 95] / image[80, 80] == pytest.approx(.5)
    assert image[95, 80] / image[80, 80] == pytest.approx(.5)
    assert image.sum() * .25**2 == pytest.approx(.4, abs=1e-9)
    dark = simulated_design_density(dict(layout, fractions=np.array([0.])),
                                    extent=(-20, 20, -20, 20), shape=(80, 80))
    assert not dark.any()


def test_simulation_adds_fractional_signals_without_wrapping_or_rescaling_edges():
    from classification_design import simulated_design_density
    extent = (-10, 10, -5, 5)
    shape = (100, 200)
    left = dict(points=np.array([[-10., 0.]]), fractions=np.array([.25]))
    right = dict(points=np.array([[2., 1.]]), fractions=np.array([.75]))
    both = dict(points=np.vstack([left['points'], right['points']]), fractions=np.array([.25, .75]))
    a = simulated_design_density(left, extent=extent, shape=shape, fwhm_nm=2)
    b = simulated_design_density(right, extent=extent, shape=shape, fwhm_nm=2)
    actual = simulated_design_density(both, extent=extent, shape=shape, fwhm_nm=2)
    np.testing.assert_allclose(actual, a + b, atol=1e-15)
    assert a.sum() * .1**2 == pytest.approx(.125, abs=1e-8)
    assert a[:, -1].max() < 1e-100


def test_gaussian_simulation_preserves_mirroring_and_180_degree_average():
    from classification_design import simulated_design_density
    document, grid, params = design_fixture()
    index = DesignManifest(document)
    extent = (-80, 80, -40, 40)
    render = lambda layout: simulated_design_density(layout, extent=extent, shape=(160, 320))
    base = render(index.layout('Green', grid, params))
    mirrored = render(index.layout('Green', grid, dict(params, mirror_all_templates=True)))
    np.testing.assert_allclose(mirrored, base[:, ::-1], atol=1e-14)
    averaged = render(index.layout('Green', grid, params, symmetrized=True))
    np.testing.assert_allclose(averaged, (base + base[::-1, ::-1]) / 2, atol=1e-12)


def test_manifest_width_default_override_and_invalid_inputs():
    from classification_design import design_fwhm_nm, simulated_design_density
    document = {'gaussian_reconstruction': {'fwhm_nm': 9.25}}
    assert design_fwhm_nm(document) == 9.25
    assert design_fwhm_nm(document, 'manifest') == 9.25
    assert design_fwhm_nm(document, '') == 9.25
    assert design_fwhm_nm(document, '4.5') == 4.5
    assert design_fwhm_nm({}) == 7.5
    for invalid in ('abc', 'nan', 'inf', 0, -1):
        with pytest.raises(ValueError, match='FWHM'):
            design_fwhm_nm(document, invalid)
    with pytest.raises(ValueError, match='display limit'):
        simulated_design_density(dict(points=[[0, 0]], fractions=[1]), extent=(-1, 1, -1, 1), shape=(4000, 4000))


def test_simulation_width_changes_only_expected_density_and_is_saved():
    import tkinter as tk
    live = app_with_manifest()
    live.origami_image_manifest['gaussian_reconstruction'] = {'fwhm_nm': 9.25}
    live.origami_expected_fwhm_nm = tk.StringVar(value='manifest')
    live.render_origami_plot()
    measured = np.asarray(live.origami_figure.axes[0].images[0].get_array()).copy()
    expected = np.asarray(live.origami_figure.axes[1].images[0].get_array()).copy()
    assert 'FWHM 9.25 nm' in live.origami_figure.axes[1].get_title()
    live.origami_expected_fwhm_nm.set('4.5')
    live._redraw_design_simulation()
    np.testing.assert_array_equal(live.origami_figure.axes[0].images[0].get_array(), measured)
    assert not np.allclose(live.origami_figure.axes[1].images[0].get_array(), expected)
    assert 'FWHM 4.5 nm' in live.origami_figure.axes[1].get_title()
    assert live._capture_origami_analysis()['settings']['origami_expected_fwhm_nm'] == '4.5'


def test_simulation_matches_picklist_rgb_gaussian_kernel(monkeypatch):
    from pathlib import Path
    from classification_design import simulated_design_density
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'picklist_generator' / 'app'))
    from gaussian_reconstruction import render_gaussian_overlay
    sites = [dict(x_nm=0., y_nm=0., replacement_fraction=.2),
             dict(x_nm=4.7, y_nm=5.1, replacement_fraction=.8)]
    reference = render_gaussian_overlay([dict(channel=0, image_sites=sites)], fwhm_nm=7.5)
    meta = reference.metadata
    dx, dy = meta['raster_pixel_x_nm'], meta['raster_pixel_y_nm']
    x0, y0 = meta['first_sample_x_nm'] - dx / 2, meta['first_sample_y_nm'] - dy / 2
    ny, nx = reference.density.shape[:2]
    actual = simulated_design_density(
        dict(points=[[site['x_nm'], site['y_nm']] for site in sites], fractions=[.2, .8]),
        extent=(x0, x0 + nx * dx, y0, y0 + ny * dy), shape=(ny, nx), fwhm_nm=7.5)
    np.testing.assert_allclose(actual, reference.density[..., 0], rtol=1e-12, atol=1e-15)
