from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from binary_occupancy import manifest_layout
from origami_composite import manifest_column_positions, saved_rgb_batch_mapping
from test_binary_occupancy import experiment


def calibrated_experiment():
    args = list(experiment(1))
    document = args[4]
    geometry = document['geometry']
    for key in ('site_pitch_x_nm', 'site_pitch_y_nm'):
        geometry[key] *= .97
    for key in ('image_origin_from_C12_H01_nm', 'pixel_edges_x_nm', 'pixel_edges_y_nm'):
        geometry[key] = (np.asarray(geometry[key]) * .97).tolist()
    geometry['column_offsets_nm'] = [0.] * 6 + [9.7] * 6
    for payload in args[1].values():
        payload['params']['spacing_x_nm'] *= .97
        payload['params']['spacing_y_nm'] *= .97
    args[5] = {name: grid * .97 for name, grid in args[5].items()}
    original = args[3]
    args[3] = replace(original, **{key: getattr(original, key) * .97
                                 for key in ('left_nm', 'top_nm', 'width_nm', 'height_nm')})
    return args


def test_scaled_manifest_loads_and_occupancy_sites_follow_scaled_grid():
    args = calibrated_experiment()
    manifest, results, mappings, grids, settings = args[4], args[1], args[2], args[5], args[3]
    _, _, mapped, defaults = saved_rgb_batch_mapping(
        manifest, results, grids['Red'], results['Red']['params'])
    assert set(mapped) == set(results)
    assert defaults['width_nm'] == pytest.approx(49.5 * .97)
    assert defaults['height_nm'] == pytest.approx(40.8 * .97)
    layout = manifest_layout(manifest, results, mappings, grids, settings)
    old = experiment(1)
    original = manifest_layout(old[4], old[1], old[2], old[5], old[3])
    for name in results:
        for key in ('cells', 'gaussian_centers'):
            np.testing.assert_allclose(layout[name][key], original[name][key] * .97, atol=1e-12)


def test_scaled_pitch_with_original_gap_is_still_rejected():
    args = calibrated_experiment()
    manifest = deepcopy(args[4])
    del manifest['geometry']['column_offsets_nm']
    with pytest.raises(ValueError, match='central gap'):
        saved_rgb_batch_mapping(manifest, args[1], args[5]['Red'], args[1]['Red']['params'])
    with pytest.raises(ValueError, match='central gap'):
        manifest_layout(manifest, args[1], args[2], args[5], args[3])


@pytest.mark.parametrize('offsets', [[0.], [float('nan')] * 12, [0.] * 6 + [-100.] * 6])
def test_invalid_manifest_column_offsets_are_rejected(offsets):
    with pytest.raises(ValueError, match='Manifest'):
        manifest_column_positions(dict(site_pitch_x_nm=9.9, column_offsets_nm=offsets))
