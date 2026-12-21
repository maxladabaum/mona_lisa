from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
import csv

import numpy as np
import pytest

from adc_analysis import SITE_IDS, parse_manifest
from adc_measurement import measure_study, measurement_layout, template_codes, threshold_sensitivity
from binary_occupancy import OccupancySettings
from origami_analysis import ideal_grid_points
from test_origami_composite import footprint
from test_adc_analysis import run


def experiment(mirror_x=False, mirror_y=False):
    manifest=dict(runs=[run('full','10000000',np.ones(40)),run('empty','00000000',np.zeros(40)),
                        run('copy1_full','01000000',np.ones(40))])
    grid=ideal_grid_points(8,12,9.9,5.1,[-5]*6+[5]*6)
    results={}
    ids=np.arange(4)
    corners=np.array([footprint((200*i,0)) for i in ids])
    evidence=np.array([[7,0,0,0,0,0,0,0],[7,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],float)
    bit_ids=tuple(f'bit{i}' for i in range(8))
    model=dict(bit_ids=bit_ids,bit_physical_cells=tuple((i,) for i in range(8)),physical_shape=(8,12))
    for name,code,accepted in [('on','10000000',[True,True,False,False]),('off','00000000',[False,False,True,True])]:
        results[name]=dict(picks=SimpleNamespace(rectangle_corners_nm=corners,accepted_mask=np.array(accepted),candidate_indices=ids),
            params=dict(mirror_all_templates=mirror_x,mirror_template_y=mirror_y,
                logical_model=dict(model,active_bits=tuple(map(int,code))), digital_pixel_model=model,
                digital_pixel_ids=bit_ids,digital_group_localization_evidence=evidence,
                digital_group_prominences=np.ones_like(evidence),min_site_evidence=0.,min_site_localizations=5,
                classification_lookup_eligible=np.ones(4,bool),classification_qc_eligible=np.ones(4,bool)))
    signs=np.array([-1 if mirror_x else 1,-1 if mirror_y else 1])
    grids={name:grid*signs for name in results}
    layout,_=measurement_layout(parse_manifest(manifest),results,grids,template_codes(results,parse_manifest(manifest)),2)
    sites=layout['10000000']['sites']
    source=np.concatenate([np.repeat(sites+[200*i,0],3 if i==0 else 12,axis=0) for i in (0,1)])
    return manifest,results,source,grids


@pytest.mark.parametrize('mx,my',[(False,False),(True,False),(False,True),(True,True)])
def test_measurement_uses_full_source_and_preserves_sites_under_mirrors(mx,my):
    args=experiment(mx,my)
    study=measure_study(*args)
    assert np.all(study.populations['10000000']['states']==1)
    assert np.all(study.populations['00000000']['states']==0)
    assert study.populations['01000000']['states'].shape==(0,40)
    assert study.populations['10000000']['counts'][0,0]==3
    assert study.populations['10000000']['counts'][1,0]==12


def test_threshold_grid_reassigns_particles_and_reports_common_coverage(tmp_path):
    args=experiment()
    rows,details=threshold_sensitivity(*args,barcode_start=5,barcode_stop=9,barcode_step=4,analog_thresholds=[3,4])
    assert len(rows)==4 and len(details)==4*3*40
    low=next(r for r in rows if r['barcode_threshold']==5 and r['analog_threshold']==3)
    high=next(r for r in rows if r['barcode_threshold']==9 and r['analog_threshold']==3)
    assert low['particles']==high['particles']==4
    assert low['observed_classes']==2 and high['observed_classes']==1
    assert low['common_sites']==high['common_sites']==40
    assert low['common_rmse']==0 and high['common_rmse']==.5
    assert args[1]['on']['picks'].accepted_mask.tolist()==[True,True,False,False]
    from adc_analysis import export_study
    from adc_plots import draw_plot
    study=measure_study(*args)
    study.sensitivity,study.sensitivity_sites=rows,details
    export_study(study,tmp_path)
    with (tmp_path/'threshold_sensitivity_sites.csv').open() as stream:
        records=list(csv.DictReader(stream))
    assert records[0]['code']=='10000000' and records[0]['site']=='H01-06'
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(draw_plot(study,'Threshold sensitivity')).draw()


def test_shared_signal_and_orientation_uncertainty_survive():
    args=list(experiment())
    for entry in args[1].values():
        entry['picks'].rectangle_corners_nm[1]=entry['picks'].rectangle_corners_nm[0]
        entry['picks'].orientation_ambiguous=np.array([False,False,True,False])
    study=measure_study(*args)
    assert np.all(study.populations['10000000']['states']==-1)
    assert np.all(study.populations['00000000']['states'][0]==-1)


def test_conflicting_codes_duplicate_assignments_and_bad_geometry_rejected():
    args=experiment()
    with pytest.raises(ValueError,match='disagrees'):
        measure_study(*args,mappings={'on':dict(code='00000000')})
    args=experiment();args[1]['off']['picks'].accepted_mask[0]=True
    with pytest.raises(ValueError,match='overlap'): measure_study(*args)
    args=experiment();args[3]['on']=args[3]['on']*2
    with pytest.raises(ValueError,match='spacing'): measure_study(*args)
    args=experiment()
    with pytest.raises(InterruptedError): measure_study(*args,cancelled=lambda:True)


@dataclass
class SavedADCPicks:
    accepted_mask: np.ndarray
    rectangle_corners_nm: np.ndarray
    candidate_indices: np.ndarray
    orientation_ambiguous: np.ndarray


def test_completed_analysis_loader_retains_orientation_exclusions(tmp_path):
    from analysis_session import save_analysis_session
    from threshold_sweep import load_sweep_measurements
    manifest,results,source,grids=experiment()
    for entry in results.values():
        p=entry['picks']
        entry['picks']=SavedADCPicks(p.accepted_mask,p.rectangle_corners_nm,p.candidate_indices,
            np.array([True,False,False,False]))
    path=tmp_path/'adc.paintanalysis'
    save_analysis_session(path,dict(state=dict(origami_multi_template_results=results,origami_source_points_nm=source)))
    owner=load_sweep_measurements(path,include_source=True)
    study=measure_study(manifest,owner.origami_multi_template_results,owner.origami_source_points_nm,grids)
    assert np.all(study.populations['10000000']['states'][0]==-1)
    assert np.all(study.populations['10000000']['states'][1]==1)
