from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bootstrap_sampling import bootstrap_weights
from origami_composite import reconstruct_composite, export_composite
from test_origami_composite import footprint, payload, mapping, settings


def unequal_inputs():
    results, mappings, source, strengths = {}, {}, [], {}
    for row, (name, count, color) in enumerate((('a', 124, 'Red'), ('b', 34, 'Green'))):
        centers = [(20*i, 30*row) for i in range(count)]
        results[name] = payload([footprint(center) for center in centers])
        mappings[name] = mapping(color)
        strengths[name] = 1 + np.arange(count) % 7
        for center, strength in zip(centers, strengths[name]):
            source.extend([np.asarray(center) + [4.5, 3.5]] * strength)
    results['missing'] = payload([footprint((0, 100))], [False])
    mappings['missing'] = mapping('Blue')
    return np.asarray(source), results, mappings, strengths


def test_every_observed_template_gets_exactly_n_draws_and_correct_weighted_image(tmp_path):
    source, results, mappings, strengths = unequal_inputs()
    config = replace(settings(), bootstrap_count=250, bootstrap_seed=91)
    result = reconstruct_composite(source, results, mappings, config)
    for channel, species in enumerate(result['report']['species'][:2]):
        name = species['template']
        weights = np.asarray(species['bootstrap_multiplicities'])
        assert species['accepted_origami'] == len(strengths[name])
        assert species['reconstruction_draws'] == weights.sum() == 250
        assert species['unique_sampled_origami'] == np.count_nonzero(weights)
        assert result['density'][:, :, channel].sum() == pytest.approx(weights @ strengths[name] / 250)
    missing = result['report']['species'][2]
    assert missing['missing'] and missing['reconstruction_draws'] == 0
    assert not result['coverage'][:, :, 2].any()
    assert result['report']['shared_localizations_excluded'] == 0
    summed = reconstruct_composite(source, results, mappings, replace(config, average_species=False))
    np.testing.assert_allclose(summed['density'], 250 * result['density'])
    assert all(np.all(results[name]['picks'].accepted_mask) for name in ('a', 'b'))
    path = tmp_path / 'bootstrap.png'
    export_composite(result, path)
    report = json.loads(path.with_suffix('.json').read_text())
    assert report['bootstrap']['seed'] == 91
    assert report['bootstrap']['count_per_template'] == 250
    assert report['species'][0]['bootstrap_multiplicities'] == result['report']['species'][0]['bootstrap_multiplicities']


def test_seed_repeats_draw_and_new_seed_changes_it_without_table_order_effects():
    ids = np.array([90, 3, 71, 22, 17])
    weights = bootstrap_weights('a', ids, 250, 5)
    np.testing.assert_array_equal(weights, bootstrap_weights('a', ids, 250, 5))
    order = np.array([4, 1, 0, 2, 3])
    np.testing.assert_array_equal(weights[order], bootstrap_weights('a', ids[order], 250, 5))
    assert not np.array_equal(weights, bootstrap_weights('a', ids, 250, 6))
    assert not np.array_equal(weights, bootstrap_weights('b', ids, 250, 5))
    assert bootstrap_weights('a', ids, 2, 5).sum() == 2
    large = bootstrap_weights('a', ids, 10_000_000, 5)
    assert large.shape == ids.shape and large.sum() == 10_000_000


def test_duplicates_do_not_trigger_physical_overlap_exclusion_or_include_rejected_origami():
    source = np.array([[4.5, 3.5], [24.5, 3.5]])
    picks = payload([footprint(), footprint((20, 0))], [True, False])
    config = replace(settings(), bootstrap_count=250)
    result = reconstruct_composite(source, {'a': picks}, {'a': mapping()}, config)
    assert result['density'].sum() == 1
    assert result['report']['shared_localizations_excluded'] == 0
    species = result['report']['species'][0]
    assert species['bootstrap_candidate_indices'] == [0]
    assert species['bootstrap_multiplicities'] == [250]
    # Real overlapping footprints must still be excluded before bootstrapping.
    overlap = reconstruct_composite(source, {'a': payload([footprint(), footprint()])}, {'a': mapping()}, config)
    assert overlap['density'].sum() == 0
    assert overlap['report']['shared_localizations_excluded'] == 1


@pytest.mark.parametrize('change', [dict(bootstrap_count=-1), dict(bootstrap_count=2.5),
    dict(bootstrap_count=True), dict(bootstrap_count=2**31), dict(bootstrap_seed=-1),
    dict(bootstrap_seed=1.5), dict(bootstrap_seed=2**32)])
def test_invalid_sampling_settings(change):
    with pytest.raises(ValueError, match='whole number'):
        replace(settings(), **change).validate()


def test_saved_session_reproduces_draw_using_original_candidate_ids(tmp_path):
    from test_composite_session import inputs, build_loaded
    from composite_session import save_reconstruction_session, load_reconstruction_session
    _, results, config, exclusions, grids = inputs()
    results['red']['picks'] = payload([footprint((-50, 0)), footprint((20, 0)), footprint((40, 0))],
                                     [False, True, True])['picks']
    results['red']['picks'].candidate_indices = np.array([90, 20, 50])
    source = np.array([[24.5, 3.5], [44.5, 3.5], [44.5, 3.5], [44.5, 3.5]])
    cfg = replace(settings(), bootstrap_count=250, bootstrap_seed=8)
    config['settings'] = asdict(cfg)
    original = reconstruct_composite(source, results, config['mappings'], cfg, exclusions)
    path = tmp_path / 'bootstrap.paintrecon'
    save_reconstruction_session(path, source, results, config, exclusions, grids)
    owner = load_reconstruction_session(path)
    restored = build_loaded(owner)
    np.testing.assert_array_equal(original['density'], restored['density'])
    assert original['report']['species'] == restored['report']['species']
    assert owner.origami_composite_configuration['settings']['bootstrap_count'] == 250


def test_occupancy_and_comparison_overlay_use_the_same_draws(tmp_path):
    from test_binary_occupancy import experiment
    from binary_occupancy import reconstruct_occupancy, export_occupancy
    source, results, mappings, cfg, manifest, grids, _ = experiment(12)
    results['Green']['picks'].accepted_mask[5:] = False
    cfg = replace(cfg, bootstrap_count=250, bootstrap_seed=21)
    result = reconstruct_occupancy(source, results, mappings, cfg, manifest, grids, compare=True)
    for species, overlay_species in zip(result['report']['species'], result['overlay']['report']['species']):
        assert species['reconstruction_draws'] == 250
        assert species['bootstrap_multiplicities'] == overlay_species['bootstrap_multiplicities']
        population = result['populations'][species['template']]
        states, weights = population['states'], population['bootstrap_multiplicities']
        np.testing.assert_array_equal(population['on'], weights @ (states == 1))
        np.testing.assert_array_equal(population['valid'], weights @ (states >= 0))
        assert np.isnan(population['standard_error']).all()
    export_occupancy(result, tmp_path / 'occupancy.png')
    arrays = np.load(tmp_path / 'occupancy.npz')
    assert arrays['population_0_bootstrap_multiplicities'].sum() == 250


def test_inspector_bootstraps_individual_crops_instead_of_cached_average():
    from reconstruction_inspector import measured_density
    grid = np.array([[-2., -2.], [2., 2.]])
    crops = [np.array([[-1., -1.]]), np.tile([[1., 1.]], (3, 1))]
    entry = dict(picks=SimpleNamespace(accepted_mask=np.ones(2, bool), aligned_regions=crops),
                 inspection_density=dict(image=np.full((4, 4), 999.), extent=(-2, 2, -2, 2), blur_nm=0))
    result = measured_density(entry, grid, sample_weights=np.array([200, 50]))
    assert result['image'].sum() == pytest.approx((200 + 50*3) / 250)
    assert result['image'][1, 1] == .8
    assert result['image'][3, 3] == .6
    del entry['picks'].aligned_regions
    with pytest.raises(ValueError, match='individual saved crops'):
        measured_density(entry, grid, sample_weights=np.array([200, 50]))
