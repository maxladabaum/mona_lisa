from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from origami_composite import reconstruct_composite
from reconstruction_neighborhoods import ReconstructionNeighborhoods
from test_origami_composite import footprint, payload, settings, mapping


@pytest.mark.parametrize('bootstrap', [0, 250])
@pytest.mark.parametrize('average', [False, True])
@pytest.mark.parametrize('blend', [0, 6])
def test_cached_neighborhoods_preserve_reassigned_overlap_markers_and_image(bootstrap, average, blend):
    source = np.array([[x, y] for x in np.arange(3.5, 10) for y in np.arange(-1.5, 6)])
    index = cKDTree(source)
    cfg = replace(settings(), sigma_nm=.7, global_sigma_nm=.5,
                  exclusion_radius_nm=1, blend_width_nm=blend, blend_height_nm=blend,
                  normalize_overlap=True, bootstrap_count=bootstrap, average_species=average)
    cache = ReconstructionNeighborhoods(index, cfg)
    mappings = dict(a=mapping(), b=dict(mapping('Green', x=2), rotation_deg=90, mirror_x=True))
    exclusions = dict(a=np.array([[4.5, 3.5]]), b=np.array([[5.5, 2.5]]))
    poses = [footprint(), footprint((1, 0))]
    for mask_a, mask_b in [([True, False], [False, True]), ([False, True], [True, False]),
                           ([True, False], [False, False]), ([True, False], [False, True])]:
        results = dict(a=payload(poses, mask_a), b=payload(poses, mask_b))
        results['b']['params'] = dict(mirror_template_y=True, mirror_all_templates=True)
        ordinary = reconstruct_composite(source, results, mappings, cfg, exclusions, source_index=index)
        cached = reconstruct_composite(source, results, mappings, cfg, exclusions,
                                       source_index=index, neighborhood_cache=cache)
        for field in ('density', 'rgb', 'coverage'):
            np.testing.assert_array_equal(cached[field], ordinary[field])
        assert cached['report'] == ordinary['report']
    assert cache.hits > cache.misses
    assert cache.bytes_used <= cache.max_bytes
    cache.clear()
    assert not cache.entries and cache.bytes_used == 0 and cache.source_index is None


def test_cache_budget_keeps_existing_measurements_and_never_reuses_wrong_geometry():
    source = np.array([[4.5, 3.5], [5.5, 2.5]])
    index = cKDTree(source)
    cfg = replace(settings(), exclusion_radius_nm=1)
    cache = ReconstructionNeighborhoods(index, cfg, max_bytes=1400)
    first = cache.image_points(footprint(), [])
    assert len(first[0]) == 2
    assert not first[0].flags.writeable
    assert cache.image_points(footprint(), []) is first
    changed = cache.image_points(footprint(), [[4.5, 3.5]])
    assert len(changed[0]) == 1
    assert len(cache.entries) == 1
    assert cache.image_points(footprint(), []) is first
    assert cache.bytes_used <= 1400
    with pytest.raises(ValueError, match='different source'):
        cache.validate(cKDTree(source.copy()), cfg)
    with pytest.raises(ValueError, match='different source'):
        cache.validate(index, replace(cfg, exclusion_radius_nm=2))
