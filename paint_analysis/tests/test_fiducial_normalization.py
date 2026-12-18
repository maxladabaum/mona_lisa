from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from fiducial_normalization import (fiducial_definition, prepare_fiducial_references,
                                    pooled_reference, reference_counts, simulated_reference)
from origami_composite import CompositeSettings, reconstruct_composite, image_region_defaults
from test_classification_design import design_fixture
from test_origami_composite import footprint, payload, mapping


def experiment():
    manifest, grid, params = design_fixture()
    settings = CompositeSettings(**image_region_defaults(manifest['geometry'], grid, params),
                                 sigma_nm=0, fiducial_normalization=True)
    source, results, mappings, grids = [], {}, {}, {}
    gains = {'Red': [4, 8], 'Green': [2, 4, 6], 'Blue': [2]}
    for row, (name, values) in enumerate(gains.items()):
        centers = [np.array([250*i, 250*row]) for i in range(len(values))]
        results[name] = payload([footprint(center) for center in centers])
        results[name]['params'] = params.copy()
        mappings[name] = dict(mapping(name), code=f'{row:02b}')
        grids[name] = grid
        definition = fiducial_definition(name, results[name], grid, manifest, mappings[name])
        image_site = definition['layout']['points'][0]
        barcode_site = definition['layout']['points'][definition['layout']['roles'] == 'barcode'][0]
        for center, gain in zip(centers, values):
            source.extend([center + image_site] * (10*gain))
            for site in definition['sites_nm']:
                source.extend([center + site] * (5*gain))
            source.extend([center + barcode_site] * 1000)
    return np.asarray(source), results, mappings, settings, manifest, grids


def test_pooled_fiducials_remove_gain_and_count_differences_with_or_without_bootstrap():
    source, results, mappings, cfg, manifest, grids = experiment()
    reference = prepare_fiducial_references(source, results, mappings, cfg, manifest, grids)
    np.testing.assert_array_equal(reference['Red']['counts'], [[20, 20], [40, 40]])
    ordinary = reconstruct_composite(source, results, mappings, replace(cfg, fiducial_normalization=False))
    np.testing.assert_allclose(ordinary['density'].sum(axis=(0, 1)), [60, 40, 20])
    for count, seed in ((0, 0), (250, 9), (250, 10)):
        settings = replace(cfg, bootstrap_count=count, bootstrap_seed=seed)
        result = reconstruct_composite(source, results, mappings, settings, fiducial_references=reference)
        np.testing.assert_allclose(result['density'].sum(axis=(0, 1)), [2, 2, 2])
        # Fiducial scaling replaces, rather than compounds, count averaging.
        summed = reconstruct_composite(source, results, mappings, replace(settings, average_species=False), fiducial_references=reference)
        np.testing.assert_allclose(summed['density'], result['density'])
        assert result['report']['normalization'] == 'fiducial brightness'
        assert result['report']['species'][0]['fiducial_normalization']['site_count'] == 2


def test_reference_excludes_barcode_sites_and_counts_each_localization_once():
    definition = dict(grid_nm=np.array([[0., 0], [4., 0], [8., 0]]),
                      grid_indices=np.array([0, 1]))
    points = np.array([[0, 0], [4, 0], [8, 0], [2, 0]])
    counts, keep = reference_counts(points, definition, 5)
    assert counts.sum() == 3  # Two overlapping fiducial disks do not duplicate the midpoint.
    np.testing.assert_array_equal(keep, [True, True, False, True])


def test_zero_reference_errors_and_dim_individuals_are_pooled_not_divided_separately():
    reference = dict(candidate_ids=[0, 1], counts=[[0, 0], [10, 10]], sites_nm=[[0, 0], [5, 0]], radius_nm=3)
    score = pooled_reference(reference, [0, 1], [1, 1])
    assert score['divisor'] == 10 and score['reference_per_origami'] == 5
    with pytest.raises(ValueError, match='No positive'):
        pooled_reference(reference, [0, 1], [250, 0])
    with pytest.raises(ValueError, match='matching'):
        pooled_reference(reference, [1, 0], [1, 1])
    with pytest.raises(ValueError, match='matching'):
        pooled_reference(None, [0, 1], [1, 1])


def test_reference_excludes_physically_shared_fiducial_localizations():
    source, results, mappings, cfg, manifest, grids = experiment()
    results['Red']['picks'].rectangle_corners_nm[1] = results['Red']['picks'].rectangle_corners_nm[0]
    references = prepare_fiducial_references(source, results, mappings, cfg, manifest, grids)
    assert not references['Red']['counts'].any()
    with pytest.raises(ValueError, match='Red: No positive'):
        reconstruct_composite(source, results, mappings, cfg, fiducial_references=references)


def test_compact_session_preserves_reference_and_reuses_it_for_new_draws(tmp_path):
    from composite_session import save_reconstruction_session, load_reconstruction_session
    source, results, mappings, cfg, manifest, grids = experiment()
    cfg = replace(cfg, bootstrap_count=250, bootstrap_seed=7)
    configuration = dict(format='paint-composite-mappings-v1', settings=asdict(cfg), mappings=mappings,
                         rgb_batch_manifest=manifest)
    path = tmp_path / 'fiducials.paintrecon'
    save_reconstruction_session(path, source, results, configuration, {}, grids)
    owner = load_reconstruction_session(path)
    restored = owner.origami_multi_template_results
    for seed in (7, 8):
        settings = replace(cfg, bootstrap_seed=seed)
        # Empty input proves cached references do not scan the cropped source.
        references = prepare_fiducial_references(np.empty((0, 2)), restored, mappings, settings, manifest, grids)
        result = reconstruct_composite(owner.origami_source_points_nm, restored, mappings, settings, fiducial_references=references)
        np.testing.assert_allclose(result['density'].sum(axis=(0, 1)), [2, 2, 2])
    with pytest.raises(ValueError, match='different sites, radius'):
        prepare_fiducial_references(source, restored, mappings, replace(cfg, fiducial_radius_nm=4), manifest, grids)
    del restored['Red']['fiducial_reference']
    with pytest.raises(ValueError, match='older reconstruction session'):
        prepare_fiducial_references(source, restored, mappings, cfg, manifest, grids)


def test_missing_permanent_sites_fail_instead_of_using_active_barcode_bits():
    source, results, mappings, cfg, manifest, grids = experiment()
    manifest['designs'][0]['always_on_sites'] = []
    with pytest.raises(ValueError, match='no permanent'):
        prepare_fiducial_references(source, results, mappings, cfg, manifest, grids)


def test_simulation_reference_uses_same_apertures_and_tracks_gaussian_width():
    _, results, mappings, _, manifest, grids = experiment()
    definition = fiducial_definition('Red', results['Red'], grids['Red'], manifest, mappings['Red'])
    narrow, wide = (simulated_reference(definition, 3., width) for width in (4., 12.))
    assert 0 < wide < narrow < 1.1


def test_inspector_applies_fiducial_factors_to_measured_and_simulated_channels():
    from reconstruction_inspector import ReconstructionInspector
    source, results, mappings, cfg, manifest, grids = experiment()
    references = prepare_fiducial_references(source, results, mappings, cfg, manifest, grids)
    hits = [dict(template=name, color=name) for name in results]
    density = dict(image=np.ones((80, 160)), extent=(-80, 80, -40, 40), symmetrized=False)
    inspector = SimpleNamespace(manifest=manifest, fwhm=12, stack_cache=None, hits=hits, results=results,
        get_density=lambda name, cancelled: density, grids=grids, mappings=mappings,
        get_signal_counts=lambda name, density, cancelled: dict(error='No individual crops in this fixture'),
        fiducial_normalization=True, fiducial_radius=3., fiducial_references=references,
        bootstrap_count=0, bootstrap_seed=0, image_region=asdict(cfg))
    stack = ReconstructionInspector.build_stack(inspector, lambda: False)
    assert stack['normalization']['Red']['reference_per_origami'] == 30
    assert stack['normalization']['Blue']['reference_per_origami'] == 10
    np.testing.assert_allclose(stack['measured'][:, :, 2], 3*stack['measured'][:, :, 0])
    assert stack['rgb_score'] is not None


def test_binary_occupancy_is_not_silently_reinterpreted_as_localization_intensity():
    from binary_occupancy import reconstruct_occupancy
    source, results, mappings, cfg, manifest, grids = experiment()
    with pytest.raises(ValueError, match='Choose Localization Overlay or Compare Both'):
        reconstruct_occupancy(source, results, mappings, cfg, manifest, grids)
