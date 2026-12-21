from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from origami_composite import CompositeSettings, _orient_composite_raster, reconstruct_composite
from reconstruction_inspector import (canonical_pixel, contributing_templates, measured_density,
                                       ReconstructionInspector, stack_aligned_templates, inspection_section_offsets)
from origami_composite_ui import CompositeWindow
from test_origami_composite import settings, footprint, payload, mapping


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
@pytest.mark.parametrize('mirror_x,mirror_y', [(False, False), (True, False), (False, True), (True, True)])
def test_click_inverse_matches_every_rotated_and_mirrored_raster_bin(rotation, mirror_x, mirror_y):
    original = np.arange(15).reshape(3, 5)
    displayed = _orient_composite_raster(original, rotation, mirror_x, mirror_y)
    report = dict(settings=asdict(replace(settings(), rotation_deg=rotation, mirror_x=mirror_x, mirror_y=mirror_y)),
                  output_pixel_nm=2., pre_rotation_origin_nm=[-10., 20.])
    for row, col in np.ndindex(displayed.shape):
        y, x = np.unravel_index(displayed[row, col], original.shape)
        np.testing.assert_allclose(canonical_pixel({'report': report}, row, col, displayed.shape),
                                   [-10 + (x + .5)*2, 20 + (y + .5)*2])
    assert canonical_pixel({'report': report}, -1, 0, displayed.shape) is None


def test_hit_selection_agrees_with_actual_reconstruction_coverage_and_channels():
    source = np.array([[4.5, 3.5], [24.5, 3.5]])
    results = dict(a=payload([footprint()]), b=payload([footprint((20, 0))]),
                   missing=payload([footprint((40, 0))], [False]))
    mappings = dict(a=mapping(), b=dict(mapping('Green', 2, 1), rotation_deg=90),
                    missing=mapping('Blue', -2, -1))
    result = reconstruct_composite(source, results, mappings, replace(settings(), rotation_deg=270, mirror_x=True))
    for row, col in np.ndindex(result['coverage'].shape[:2]):
        point = canonical_pixel(result, row, col, result['coverage'].shape)
        hits = contributing_templates(result, point)
        colors = {h['color'] for h in hits}
        assert colors == {c for i, c in enumerate(('Red', 'Green', 'Blue')) if result['coverage'][row, col, i]}
        assert {h['color'] for h in contributing_templates(result, point, 'Red')} == colors & {'Red'}


def test_overlapping_sections_smoothing_missing_and_synthetic_fill():
    cfg = replace(settings(), sigma_nm=1, blend_width_nm=8)
    species = [dict(template=n, accepted_origami=2, **mapping(c, x, 0))
               for n, c, x in [('a', 'Red', 0), ('b', 'Green', 2), ('zero', 'Blue', 0)]]
    species[2]['brightness'] = 0
    result = {'report': dict(settings=asdict(cfg), species=species)}
    assert {h['template'] for h in contributing_templates(result, [3, 2])} == {'a', 'b'}
    assert not contributing_templates(result, [-5, 2])
    assert contributing_templates(result, [-5, 2], include_support=True)[0]['kind'] == 'Overlap / smoothing support'
    assert not contributing_templates(result, [-7, 2])
    result['report']['synthetic_replacements'] = [dict(template='fill', color='Red', x_shift_nm=0,
        y_shift_nm=0, width_nm=4, height_nm=4, fill_percent=25)]
    hits = contributing_templates(result, [2, 2])
    assert {h['template'] for h in hits} == {'b', 'fill'}
    assert hits[-1]['kind'] == 'Synthetic fill (25%)'


def test_occupancy_uses_gaussian_grid_and_preserves_missing_designs():
    report = dict(settings=asdict(settings()), pre_rotation_origin_nm=[0, 0], output_pixel_nm=1,
                  gaussian_rendering=dict(canonical_origin_nm=[-2, -4], canonical_pixel_nm=[.5, .25], sigma_nm=1))
    p = dict(template='a', design_name='design', channel=0, cells=np.array([[[0, 0], [4, 4]]]),
             gaussian_centers=np.array([[2, 2]]), states=np.empty((3, 1)))
    result = dict(report=report, populations={'a': p})
    np.testing.assert_allclose(canonical_pixel(result, 1, 2, (10, 10), True), [-.75, -3.625])
    assert contributing_templates(result, [2, 2], gaussian=True)[0]['template'] == 'a'
    assert not contributing_templates(result, [9, 2], gaussian=True)
    p.update(template=None, states=np.empty((0, 1)))
    assert contributing_templates(result, [2, 2])[0]['kind'] == 'Missing observations'


def test_density_reads_only_accepted_saved_crops_and_uses_cached_classification_overlay():
    class Crops:
        def __len__(self): return 3
        def __getitem__(self, index):
            assert index in (0, 2), 'Rejected crops must not be read'
            return np.array([[0., 0.], [1., 1.]])
    picks = SimpleNamespace(accepted_mask=np.array([True, False, True]), aligned_regions=Crops())
    grid = np.array([[-5., -5.], [5., 5.]])
    density = measured_density({'picks': picks}, grid)
    assert density['image'].sum() == pytest.approx(2.)
    cached = dict(image=np.ones((4, 4)), extent=(-5, 5, -5, 5))
    overlay = dict(aligned_density_render=cached, result=SimpleNamespace(symmetrized_180=True))
    rendered = measured_density({'picks': object()}, grid, overlay)
    assert rendered['image'] is cached['image']
    assert rendered['symmetrized']
    assert measured_density({'picks': SimpleNamespace(accepted_mask=[True])}, grid) is None


def test_section_identity_uses_saved_offsets_and_ignores_neighbor_smoothing_tails():
    cfg = replace(settings(), width_nm=40, height_nm=40, sigma_nm=2)
    species = [dict(template=color, accepted_origami=3, **mapping(color, 160, 120))
               for color in ('Red', 'Green', 'Blue')]
    species.append(dict(template='neighbor', accepted_origami=3, **mapping('Red', 200, 120)))
    result = dict(report=dict(settings=asdict(cfg), species=species))
    for point in ([161, 121], [179.5, 150.5], [199, 145]):
        hits = contributing_templates(result, point)
        assert inspection_section_offsets(hits) == [(160, 120)]
    assert inspection_section_offsets(contributing_templates(result, [201, 145])) == [(200, 120)]
    # A click on an exterior blur tail still identifies its contributing section.
    assert not contributing_templates(result, [157, 145])
    assert inspection_section_offsets(contributing_templates(result, [157, 145], include_support=True)) == [(160, 120)]


@pytest.mark.parametrize('section_rotation', [0, 90, 180, 270])
@pytest.mark.parametrize('geometry_source', ['manifest', 'configuration', 'argument'])
def test_oversized_extraction_selects_only_clicked_rgb_tile(section_rotation, geometry_source):
    """A 140 nm extraction height must not select three 40.8 nm design rows."""
    geometry = dict(site_pitch_x_nm=9.9, site_pitch_y_nm=5.1,
                    image_columns_left_to_right=['06', '05', '04', '03', '02'])
    cfg = replace(settings(), width_nm=49.5, height_nm=140, sigma_nm=2,
                  blend_width_nm=60, blend_height_nm=160, global_sigma_nm=2)
    transposed = section_rotation in (90, 270)
    point = [175, 236][::-1] if transposed else [175, 236]
    species = []
    for row, y in enumerate((122.4, 163.2, 204.0)):
        x, y = (y, 148.5) if transposed else (148.5, y)
        for color in ('Red', 'Green', 'Blue'):
            species.append(dict(template=f'{row}-{color}', accepted_origami=3,
                                **dict(mapping(color, x, y), rotation_deg=section_rotation)))
    result = dict(report=dict(settings=asdict(cfg), species=species))
    kwargs = {}
    if geometry_source == 'argument':
        kwargs['geometry'] = geometry
    else:
        configuration = ({'rgb_batch_manifest': {'geometry': geometry}} if geometry_source == 'manifest'
                         else {'geometry': geometry})
        result['report']['mapping_configuration'] = configuration
    assert len(contributing_templates(result, point, include_support=True, **kwargs)) == 9
    hits = contributing_templates(result, point, **kwargs)
    assert [hit['template'] for hit in hits] == ['2-Red', '2-Green', '2-Blue']
    assert inspection_section_offsets(hits) == ([(204, 148.5)] if transposed else [(148.5, 204)])


def test_clicked_tile_excludes_blur_tails_and_assigns_shared_boundary_once():
    cfg = replace(settings(), width_nm=40, height_nm=40, sigma_nm=10)
    species = [dict(template=f'{x}-{color}', accepted_origami=3, **mapping(color, x, 0))
               for x in (0, 40) for color in ('Red', 'Green', 'Blue')]
    result = dict(report=dict(settings=asdict(cfg), species=species))
    for point, x in (([39.9, 20], 0), ([40, 20], 40)):
        assert len(contributing_templates(result, point, include_support=True)) == 6
        assert {hit['template'] for hit in contributing_templates(result, point)} == {
            f'{x}-{color}' for color in ('Red', 'Green', 'Blue')}


def test_gaussian_inspection_uses_occupancy_cells_instead_of_neighbor_blur():
    report = dict(settings=asdict(settings()), gaussian_rendering=dict(sigma_nm=2))
    populations = {}
    for x in (0, 4):
        for channel, color in enumerate(('Red', 'Green', 'Blue')):
            name = f'{x}-{color}'
            populations[name] = dict(template=name, design_name=name, channel=channel,
                cells=np.array([[[x, 0], [x + 4, 4]]]), gaussian_centers=np.array([[x + 2, 2]]),
                states=np.empty((0 if color == 'Blue' else 3, 1)))
    result = dict(report=report, populations=populations)
    assert len(contributing_templates(result, [3.5, 2], gaussian=True, include_support=True)) == 6
    hits = contributing_templates(result, [3.5, 2], gaussian=True)
    assert [hit['template'] for hit in hits] == ['0-Red', '0-Green', '0-Blue']
    assert hits[-1]['kind'] == 'Missing observations'
    assert not contributing_templates(result, [-1, 2], gaussian=True)


@pytest.mark.parametrize('oversized', [False, True])
def test_click_uses_image_extent_and_ignores_zoom_colorbars_and_invalidated_results(monkeypatch, oversized):
    from matplotlib.figure import Figure
    import reconstruction_inspector
    result = dict(report=dict(settings=asdict(settings()), pre_rotation_origin_nm=[0, 0], output_pixel_nm=1,
        species=[dict(template='a', accepted_origami=1, **mapping()),
                 dict(template='b', accepted_origami=1, **mapping('Green')),
                 dict(template='c', accepted_origami=1, **mapping('Blue'))]))
    manifest = None
    if oversized:
        result['report']['settings'].update(height_nm=12, sigma_nm=2)
        manifest = dict(geometry=dict(site_pitch_x_nm=.8, site_pitch_y_nm=.5,
                                     image_columns_left_to_right=['06', '05', '04', '03', '02']))
        result['report']['species'].extend(
            dict(template=f'{y}-{color}', accepted_origami=1, **mapping(color, 0, y))
            for y in (-8, -4) for color in ('Red', 'Green', 'Blue'))
    figure = Figure()
    ax = figure.add_subplot(111)
    ax.imshow(np.zeros((4, 4, 3)), origin='upper', extent=(0, 4, 4, 0))
    results = {'a': dict(params={}), 'b': dict(params={}), 'c': dict(params={})}
    owner = SimpleNamespace(origami_multi_template_results=results)
    window = SimpleNamespace(result=result, toolbar=SimpleNamespace(mode=''), _inspection_axes={ax: (result, False, 'Red')},
        data_owner=owner, owner=owner, full_grid=lambda params: np.array([[0., 0.]]), batch_manifest=manifest, canvas=Mock())
    constructor = Mock()
    monkeypatch.setattr(reconstruction_inspector, 'ReconstructionInspector', constructor)
    event = SimpleNamespace(button=1, xdata=1.5, ydata=2.5, inaxes=ax)
    CompositeWindow.inspect_reconstruction_click(window, event)
    assert [hit['template'] for hit in constructor.call_args.args[1]] == ['a', 'b', 'c']
    assert constructor.call_args.kwargs['image_region'] == result['report']['settings']
    assert inspection_section_offsets(constructor.call_args.args[1]) == [(0, 0)]
    np.testing.assert_allclose(constructor.call_args.args[2], [1.5, 2.5])
    window.toolbar.mode = 'zoom rect'
    CompositeWindow.inspect_reconstruction_click(window, event)
    window.toolbar.mode = ''
    event.inaxes = object()
    CompositeWindow.inspect_reconstruction_click(window, event)
    window.result = None
    CompositeWindow.inspect_reconstruction_click(window, event)
    assert constructor.call_count == 1


def test_real_inspector_shows_one_design_and_overlay_without_switching_views():
    import tkinter as tk
    import time
    from test_classification_design import design_fixture
    document, grid, params = design_fixture()
    previous = tk._default_root
    root = tk.Tk(); root.withdraw()
    popup = None
    try:
        density = dict(image=np.ones((40, 60)), extent=(-80, 80, -40, 40), symmetrized=False)
        results = {'Green': {'params': params, 'picks': SimpleNamespace(accepted_mask=[True]),
                            'inspection_density': density}}
        hits = [dict(template='Green', color='Green', accepted_origami=1, kind='Measured')]
        popup = ReconstructionInspector(root, hits, [0, 0], results, {}, {'Green': grid}, document)
        popup.withdraw()
        deadline = time.monotonic() + 5
        while len(popup.figure.axes) != 5 and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        popup.canvas.draw()
        assert not hasattr(popup, 'view')
        assert not hasattr(popup, 'selector')
        axes = popup.comparison_axes
        assert axes.shape == (2, 2)
        assert 'Green' in axes[0, 0].get_title()
        assert axes[0, 0].images[0].get_array().ndim == 2
        assert axes[0, 1].images[0].get_array().shape[2] == 3
        assert axes[1, 0].images[0].get_array().shape == axes[0, 0].images[0].get_array().shape
        assert 'Simulated RGB overlay' == axes[1, 1].get_title()
    finally:
        if popup is not None: popup.close()
        root.destroy(); tk._default_root = previous


def test_new_compact_sessions_preserve_aligned_density_previews(tmp_path):
    from composite_session import save_reconstruction_session, load_reconstruction_session
    from test_composite_session import inputs
    source, results, config, exclusions, grids = inputs()
    results['red']['picks'].aligned_regions = [np.zeros((1, 2)), np.zeros((3, 2)), np.zeros((5, 2))]
    expected = measured_density(results['red'], grids['red'])
    path = tmp_path / 'inspect.paintrecon'
    save_reconstruction_session(path, source, results, config, exclusions, grids)
    restored = load_reconstruction_session(path).origami_multi_template_results['red']
    assert not hasattr(restored['picks'], 'aligned_regions')
    actual = measured_density(restored, grids['red'])
    np.testing.assert_array_equal(actual['image'], expected['image'])
    assert actual['extent'] == expected['extent']
    assert restored['inspection_counts']['full_counts'] == [3, 5]


def test_full_rgb_stack_preserves_color_balance_brightness_and_bin_area():
    hits = [dict(template=name, color=color) for name, color in [('r', 'Red'), ('g', 'Green'), ('b', 'Blue')]]
    densities = {
        'r': dict(image=np.ones((4, 4)), extent=(-2, 2, -2, 2)),
        'g': dict(image=np.ones((2, 2))*4, extent=(-2, 2, -2, 2)),
        'b': dict(image=np.ones((4, 4)), extent=(-2, 2, -2, 2)),
    }
    layouts = {name: dict(points=np.array([[0., 0.]]), fractions=np.array([1.])) for name in densities}
    mappings = dict(r=dict(brightness=1, x_shift_nm=1000, rotation_deg=90),
                    g=dict(brightness=.5), b=dict(brightness=.25))
    stack = stack_aligned_templates(hits, densities, layouts, {}, mappings, 4.)
    np.testing.assert_allclose(stack['measured'][1, 1], [1., .5, .25])
    np.testing.assert_allclose(stack['measured_rgb'][1, 1], [1., .5, .25])
    np.testing.assert_allclose(stack['simulated_rgb'][1, 1], [1., .5, .25])
    assert stack['extent'] == (-2, 2, -2, 2)  # No image-placement shifts/rotations.
    assert not stack['missing_measured'] and not stack['missing_simulated']


def test_rgb_stack_adds_same_channel_templates_and_aligns_physical_extents():
    hits = [dict(template='a', color='Red'), dict(template='b', color='Red'), dict(template='c', color='Green')]
    image = np.zeros((4, 4)); image[1, 1] = 1
    densities = {name: dict(image=image, extent=(offset, offset+4, 0, 4))
                 for name, offset in [('a', 0), ('b', 0), ('c', 10)]}
    stack = stack_aligned_templates(hits, densities, {}, {}, {}, 4.)
    assert np.unravel_index(stack['measured'][:, :, 0].argmax(), (4, 14)) == (1, 1)
    assert np.unravel_index(stack['measured'][:, :, 1].argmax(), (4, 14)) == (1, 11)
    assert stack['measured_rgb'][1, 1, 0] == 1
    assert stack['measured_rgb'][1, 11, 1] == .5
    assert stack['missing_simulated'] == ['a', 'b', 'c']
    assert not stack['simulated'].any()
    assert stack_aligned_templates(hits, densities, {}, {}, {}, 4., lambda: True) is None


def test_rgb_stack_score_rejects_missing_contributors_and_padded_region_coverage():
    from reconstruction_inspector import score_aligned_rgb_stack
    region = dict(left_nm=0, top_nm=4, width_nm=4, height_nm=4)
    stack = dict(names=['red'], measured=np.ones((4, 4, 3)), simulated=np.ones((4, 4, 3)),
                 extent=(0, 4, 0, 4), missing_measured=[], missing_simulated=[])
    densities = {'red': dict(image=np.ones((4, 4)), extent=(0, 4, 0, 4))}
    assert score_aligned_rgb_stack(stack, densities, region)['nrmse_percent'] == 0
    with pytest.raises(ValueError, match='image region'):
        score_aligned_rgb_stack(stack, densities, None)
    stack['missing_simulated'] = ['red']
    with pytest.raises(ValueError, match='Missing'):
        score_aligned_rgb_stack(stack, densities, region)
    stack['missing_simulated'] = []
    densities['red']['extent'] = (0, 2, 0, 2)
    with pytest.raises(ValueError, match='outside'):
        score_aligned_rgb_stack(stack, densities, region)


def test_real_inspector_shows_three_colored_designs_and_overlay_with_shared_scales(monkeypatch):
    import tkinter as tk
    import time
    from test_classification_design import design_fixture
    document, grid, params = design_fixture()
    previous = tk._default_root
    root = tk.Tk(); root.withdraw()
    popup = None
    try:
        hits = [dict(template=color, color=color, accepted_origami=3, kind='Measured')
                for color in ('Red', 'Green', 'Blue')]
        results = {hit['template']: dict(params=params, picks=SimpleNamespace(accepted_mask=[True, True, True]),
                   inspection_density=dict(image=np.full((40, 60), 2. if hit['color'] == 'Red' else 1.),
                       extent=(-80, 80, -40, 40), symmetrized=False)) for hit in hits}
        region = dict(left_nm=10, top_nm=12, width_nm=25, height_nm=30)
        for entry in results.values():
            entry['inspection_counts'] = dict(candidate_ids=[0, 1, 2], full_counts=[0, 10, 100], image_counts=[0, 4, 30],
                extent=entry['inspection_density']['extent'], region=region)
        popup = ReconstructionInspector(root, hits, [0, 0], results, {}, {name: grid for name in results}, document,
                                        image_region=region)
        popup.withdraw()
        deadline = time.monotonic() + 5
        while len(popup.figure.axes) != 11 and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        popup.canvas.draw()
        assert len(popup.figure.axes) == 11
        stack = popup.stack_cache
        axes = popup.comparison_axes
        assert axes.shape == (2, 4)
        assert len(popup.histogram_axes) == 3
        histogram = popup.histogram_axes['Red']
        assert sum(bar.get_height() for bar in histogram.patches) == 3
        assert 'Mean 36.7' in histogram.get_title()
        original_limits = axes[0, 0].get_xlim()
        popup.histogram_scope.set('Image region')
        popup.refresh_histograms()
        assert 'Mean 11.3' in histogram.get_title()
        assert axes[0, 0].get_xlim() == original_limits
        for row, key in enumerate(('measured', 'simulated')):
            for column, name in enumerate(('Red', 'Green', 'Blue')):
                image = axes[row, column].images[0]
                np.testing.assert_array_equal(image.get_array(), stack['components'][name][key])
                assert image.get_clim() == (0, float(np.max(stack[key])))
                rgb = np.zeros(3); rgb[column] = 1
                np.testing.assert_allclose(image.cmap(1.)[:3], rgb)
            np.testing.assert_array_equal(axes[row, -1].images[0].get_array(), stack[key+'_rgb'])
        for axis in axes.flat:
            assert len(axis.patches) == 1
            rectangle = axis.patches[0]
            assert rectangle.get_xy() == (10, -18)
            assert rectangle.get_width() == 25 and rectangle.get_height() == 30
            assert not rectangle.get_fill()
        assert all('Image pattern NRMSE ' in axes[0, i].get_title() for i in range(3))
        assert 'Image RGB NRMSE ' in axes[0, -1].get_title()
        assert 'Signal shares' in popup.rgb_summary.get()
        assert 'percentage points' in popup.rgb_summary.get()
        np.testing.assert_allclose(stack['rgb_score']['measured_share_percent'], [50, 25, 25])
        assert 'separate overall scales' in popup.status.get()
        original = stack
        cached_densities = dict(popup.density_cache)
        import reconstruction_inspector
        reread = Mock(side_effect=AssertionError('Width changes must reuse measured densities'))
        monkeypatch.setattr(reconstruction_inspector, 'measured_density', reread)

        def wait_for_width(width):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                root.update()
                if (popup.stack_cache is not None and popup.stack_cache['fwhm_nm'] == width
                        and len(popup.figure.axes) == 11
                        and f'FWHM {width:g} nm' in popup.figure._suptitle.get_text()):
                    return popup.stack_cache
                time.sleep(.01)
            pytest.fail(f'Simulation did not update to {width} nm: {popup.status.get()}')

        popup.fwhm_input.set('12')
        popup.apply_fwhm()
        widened = wait_for_width(12)
        np.testing.assert_array_equal(widened['measured'], original['measured'])
        assert not np.allclose(widened['simulated'], original['simulated'])
        assert widened['scores'] != original['scores']
        assert widened['rgb_score']['nrmse_percent'] != original['rgb_score']['nrmse_percent']
        assert all(popup.density_cache[name] is cached_densities[name] for name in cached_densities)
        assert all(widened['signal_counts'][name] is original['signal_counts'][name] for name in original['names'])
        popup.fwhm_input.set('0')
        popup.apply_fwhm()
        assert popup.stack_cache is widened
        assert 'greater than zero' in popup.status.get()
        popup.fwhm_input.set('4'); popup.apply_fwhm()
        popup.fwhm_input.set('9'); popup.apply_fwhm()
        wait_for_width(9)
        root.open_density_rmse = Mock()
        popup.open_density_rmse()
        root.open_density_rmse.assert_called_once_with(fwhm='9')
        popup.reset_fwhm()
        stack = wait_for_width(7.5)
        assert popup.fwhm_input.get() == 'manifest'
        np.testing.assert_array_equal(stack['simulated'], original['simulated'])
        reread.assert_not_called()
        popup.resize_plot(SimpleNamespace(width=400, height=500))
        assert int(popup.plot_viewport.itemcget(popup.plot_window, 'width')) >= 4*270
        assert int(popup.plot_viewport.itemcget(popup.plot_window, 'height')) >= 950
        stack['missing_measured'] = ['Red']
        popup.draw_all(stack)
        assert not popup.comparison_axes[0, 0].images
        assert 'incomplete' in popup.comparison_axes[0, -1].get_title()
        assert 'Missing measured data for 1 design' in popup.status.get()
        assert 'Missing measured data: Red' in popup.diagnostic_details
        assert 'RGB NRMSE unavailable' in popup.rgb_summary.get()
        # A bad extraction rectangle must not stretch all axes or repeat the
        # same error once per template above the plots.
        popup.image_region = dict(left_nm=-55, top_nm=70, width_nm=28, height_nm=140)
        stack['errors'] = [f'design_{i:04d}: image-region NRMSE unavailable: outside saved bounds'
                           for i in range(12)]
        popup.draw_all(stack)
        assert len(popup.status.get()) < 900
        assert 'design_0011' in popup.diagnostic_details
        assert str(popup.details_button.cget('state')) == 'normal'
        for axis in popup.comparison_axes.flat:
            np.testing.assert_allclose(axis.get_xlim(), stack['extent'][:2])
            np.testing.assert_allclose(axis.get_ylim(), stack['extent'][2:])
            assert not any(line.get_visible() for line in axis.get_xgridlines())
        popup.show_diagnostics()
        details_tab = next(iter(popup._workspace_children))
        assert details_tab.title() == 'Density comparison details'
        details_tab.destroy()
    finally:
        if popup is not None: popup.close()
        root.destroy(); tk._default_root = previous


def test_open_design_selects_classification_template_and_preserves_view():
    from test_composite_export_progress import window_method
    from paint_analysis_gui import ORIGAMI_TAB
    calls = []
    app = SimpleNamespace(origami_multi_template_results={'design_a': {}},
        origami_template_result_view=SimpleNamespace(set=lambda value: calls.append(('template', value))),
        _show_origami_stage=lambda value: calls.append(('stage', value)),
        _on_origami_template_result_selection=lambda: calls.append(('render', None)),
        notebook=SimpleNamespace(select=lambda value: calls.append(('tab', value))))
    select = window_method('select_classification_design', {})
    select(SimpleNamespace(owner=app), 'design_a')
    assert calls == [('template', 'design_a'), ('stage', 'Identify'), ('render', None), ('tab', ORIGAMI_TAB)]
