from dataclasses import replace

import numpy as np
import pytest

from origami_composite import CompositeSettings, image_region_defaults, _orient_composite_raster
from sweep_image_rmse import FullImageReference
from test_classification_design import design_fixture


def reference_fixture(rotation=0, mirror_x=False, mirror_y=False, missing=False):
    manifest, grid, params = design_fixture()
    settings = CompositeSettings(**image_region_defaults(manifest['geometry'], grid, params),
                                 pixel_nm=1, sigma_nm=0)
    settings = replace(settings, rotation_deg=rotation, mirror_x=mirror_x, mirror_y=mirror_y)
    names = ('Red', 'Green') if missing else ('Red', 'Green', 'Blue')
    results = {name: dict(params=params) for name in names}
    mappings = {name: dict(code=f'{index:02b}', color=name, x_shift_nm=0, y_shift_nm=0)
                for index, name in enumerate(names)}
    grids = {name: grid for name in names}
    orient = lambda array: _orient_composite_raster(array, rotation, mirror_x, mirror_y)
    result = dict(density=orient(np.zeros((80, 90, 3))), report=dict(pre_rotation_origin_nm=[-10., -10.]))
    reference = FullImageReference(manifest, results, mappings, grids, settings, result, fwhm=8)
    return reference, result, orient


@pytest.mark.parametrize('rotation,mirror_x,mirror_y', [(0, False, False), (90, True, False), (270, False, True), (180, True, True)])
def test_full_rgb_score_preserves_color_balance_and_ignores_only_common_gain(rotation, mirror_x, mirror_y):
    reference, result, orient = reference_fixture(rotation, mirror_x, mirror_y)
    result['density'] = orient(reference.density*7)
    score, preview, error = reference.score(result)
    assert score['nrmse_percent'] == pytest.approx(0, abs=1e-12)
    assert np.max(error) < 1e-11
    assert preview.shape == reference.preview().shape
    red_patch = reference.density.copy()
    red_patch[:, :, 0] *= 2
    result['density'] = orient(red_patch)
    score, _, error = reference.score(result)
    assert score['nrmse_percent'] > 10
    assert score['measured_share_percent'][0] > score['simulated_share_percent'][0]
    assert np.sqrt(np.mean(error**2)) == pytest.approx(score['nrmse_percent'], rel=1e-6)


def test_missing_design_is_in_reference_and_missing_channel_is_penalized():
    reference, result, orient = reference_fixture(missing=True)
    assert len(reference.sections) == 3
    assert reference.density[:, :, 2].sum() > 0
    measured = reference.density.copy()
    measured[:, :, 2] = 0
    result['density'] = orient(measured)
    score, _, _ = reference.score(result)
    assert score['nrmse_percent'] > 0
    assert score['measured_share_percent'][2] == 0
    assert score['simulated_share_percent'][2] > 0
    result['density'][:] = 0
    with pytest.raises(ValueError, match='No measured RGB signal'):
        reference.score(result)


def test_reference_stays_fixed_when_measured_signal_changes_and_rejects_changed_geometry():
    reference, result, orient = reference_fixture()
    expected = reference.density.copy()
    result['density'] = orient(expected*.25)
    reference.score(result)
    np.testing.assert_array_equal(reference.density, expected)
    result['report']['pre_rotation_origin_nm'] = [-11., -10.]
    with pytest.raises(ValueError, match='geometry changed'):
        reference.score(result)


def test_unobserved_section_outside_measured_canvas_remains_in_score():
    manifest, grid, params = design_fixture()
    manifest['designs'][-1]['x_shift_nm'] = 100.
    cfg = CompositeSettings(**image_region_defaults(manifest['geometry'], grid, params), sigma_nm=0)
    results = {name: dict(params=params) for name in ('Red', 'Green')}
    mappings = {name: dict(code=f'{i:02b}', color=name, x_shift_nm=0, y_shift_nm=0)
                for i, name in enumerate(results)}
    result = dict(density=np.zeros((80, 90, 3)), report=dict(pre_rotation_origin_nm=[-10., -10.]))
    reference = FullImageReference(manifest, results, mappings, {name: grid for name in results}, cfg, result)
    assert reference.density.shape[1] > 90
    x, y = reference.offset
    result['density'][:] = reference.density[y:y+80, x:x+90]
    score, preview, errors = reference.score(result)
    assert score['nrmse_percent'] > 0
    assert preview.shape == reference.density.shape
    assert errors[:, 100:].max() > 0


@pytest.mark.parametrize('mirror_x,mirror_y', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('fiducial', [False, True])
def test_manual_code_permutation_and_alignment_mirrors_keep_simulated_design_unscrambled(mirror_x, mirror_y, fiducial):
    manifest, grid, base = design_fixture()
    for i, design in enumerate(manifest['designs']):
        design['x_shift_nm'] = 60*i
        for site in design['image_sites']:
            site['replacement_fraction'] = 0
        design['image_sites'][i*6+2]['replacement_fraction'] = .2+.3*i
    result = dict(density=np.zeros((80, 220, 3)), report=dict(pre_rotation_origin_nm=[-10., -10.]))
    def build(remap, reflected):
        results, mappings = {}, {}
        for design in manifest['designs']:
            params = dict(base, mirror_all_templates=reflected and mirror_x,
                          mirror_template_y=reflected and mirror_y,
                          logical_model=dict(active_bits=tuple(design['bits'])))
            name = design['name']
            results[name] = dict(params=params)
            mappings[name] = dict(code=''.join(map(str, design['bits'])), color=name,
                                  x_shift_nm=design['x_shift_nm'], y_shift_nm=0,
                                  rotation_deg=90, mirror_y=True)
        cfg = CompositeSettings(**image_region_defaults(manifest['geometry'], grid, params),
                                sigma_nm=.5, fiducial_normalization=fiducial, exclusion_radius_nm=2)
        if remap:
            mappings['Red'], mappings['Green'] = mappings['Green'], mappings['Red']
        return FullImageReference(manifest, results, mappings, {name: grid for name in results}, cfg, result, fwhm=8)
    expected = build(False, False)
    actual = build(True, True)
    np.testing.assert_allclose(actual.density, expected.density, atol=1e-14, rtol=1e-10)
    assert [section['mapping']['code'] for section in actual.sections] == ['00', '01', '10']
