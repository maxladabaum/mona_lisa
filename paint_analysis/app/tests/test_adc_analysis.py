from copy import deepcopy
import json

import numpy as np
import pytest

from adc_analysis import (ADCStudy, SITE_IDS, parse_manifest, fractions, site_states,
    site_rows, fit_calibration, sampling_analysis, export_study, error_metrics)
from adc_plots import PLOTS, draw_plot


def run(name, code, targets):
    fractions = {f'U-Apt_{site}_R1': float(value) for site, value in zip(SITE_IDS, targets) if value}
    return dict(run_name=name, barcode=code, selection_panels=[dict(label='U-Apt R1',
        site_fractions=fractions, selected_names=list(fractions), spacing_x_nm=9.9, spacing_y_nm=5.1)])


def study_fixture(n=100):
    runs = []
    for prep in range(3):
        for fraction in (.2,.4,.6,.8,1.):
            name = (f'copy{prep}_' if prep else '') + (f'{int(100*fraction)}_percent_full' if fraction != 1 else 'full')
            runs.append(run(name, format(len(runs), '08b'), np.full(40, fraction)))
        for isolated in range(2):
            target = np.zeros(40); target[isolated] = 1
            runs.append(run((f'copy{prep}_' if prep else '')+f'isolated_{isolated+1}', format(len(runs),'08b'), target))
    runs.append(run('empty', format(len(runs),'08b'), np.zeros(40)))
    manifest = dict(runs=runs)
    designs = parse_manifest(manifest)
    populations = {}
    rng = np.random.default_rng(719)
    for k, (code, design) in enumerate(designs.items()):
        states = np.zeros((n,40), np.int8)
        for j, target in enumerate(design['targets']):
            states[rng.permutation(n)[:int(round(n*(.1+.8*target)))], j] = 1
        populations[code] = dict(states=states, counts=states*5,
            reasons=np.full(states.shape, '', dtype='<U32'), candidate_ids=np.arange(k*n,(k+1)*n))
    return ADCStudy(designs, populations, dict(manifest=manifest))


def test_manifest_uses_physical_targets_not_percent_name_and_preserves_zeros():
    target = np.zeros(40); target[3]=.4
    designs = parse_manifest(dict(runs=[run('80_percent_skip2_1', '00000101', target)]))
    assert designs['00000101']['fraction'] == .4
    assert designs['00000101']['family'] == 'sparse'
    assert designs['00000101']['selected_sites'] == 1
    assert designs['00000101']['targets'][3] == .4
    assert designs['00000101']['targets'][0] == 0


def test_manifest_rejects_missing_targets_duplicates_and_invalid_fractions():
    document = dict(runs=[run('full','00000001',np.ones(40))])
    bad = deepcopy(document); bad['runs'] *= 2
    with pytest.raises(ValueError, match='unique'): parse_manifest(bad)
    bad = deepcopy(document); bad['runs'][0]['selection_panels'][0]['site_fractions'].pop('U-Apt_H01-06_R1')
    with pytest.raises(ValueError, match='no programmed'): parse_manifest(bad)
    bad = deepcopy(document); bad['runs'][0]['selection_panels'][0]['site_fractions']['U-Apt_H01-06_R1']=np.nan
    with pytest.raises(ValueError, match='finite'): parse_manifest(bad)


def test_missing_unknown_and_endpoint_intervals():
    states = np.zeros((4,40),np.int8)
    states[:,0]=-1; states[:,1]=1
    values,on,valid,lo,hi=fractions(states)
    assert np.isnan(values[0]) and valid[0]==0 and np.isnan(lo[0])
    assert values[1]==1 and lo[1]<1
    assert values[2]==0 and hi[2]>0
    study=study_fixture()
    code=next(iter(study.populations)); del study.populations[code]
    rows=[r for r in site_rows(study) if r['code']==code]
    assert len(rows)==40 and all(np.isnan(r['measured']) and r['valid']==0 for r in rows)


def test_threshold_changes_recompute_only_threshold_uncertainty():
    p=dict(counts=np.full((2,40),3), reasons=np.full((2,40),'',dtype='<U32'))
    p['reasons'][0,0]='threshold_band';p['reasons'][0,1]='shared_localizations'
    assert site_states(p,2)[0,0]==1
    assert site_states(p,2)[0,1]==-1
    assert (site_states(p,3,1)[:,-1]==-1).all()
    with pytest.raises(ValueError): site_states(p,1.5)


def test_calibration_generalizes_to_held_out_and_never_uses_validation():
    study=study_fixture()
    calibration=fit_calibration(study,2,'full')
    for model in calibration['models']:
        assert model['slope']==pytest.approx(.8)
        assert model['intercept']==pytest.approx(.1)
    assert not set(calibration['training_codes']) & set(calibration['validation_codes'])
    for code in calibration['validation_codes']:
        np.testing.assert_allclose(calibration['predictions'][code],study.designs[code]['targets'],atol=1e-14)
    study.calibration=calibration
    rows=site_rows(study,calibrated=True)
    assert all(np.isnan(r['measured']) for r in rows if r['preparation']!=2)
    for code in calibration['validation_codes']: study.populations[code]['states'][:]=1
    changed=fit_calibration(study,2,'full')
    assert calibration['models']==changed['models']
    assert max(next(iter(changed['predictions'].values())))>1 # no hidden clipping


def test_flat_response_cannot_be_inverted():
    study=study_fixture()
    for p in study.populations.values(): p['states'][:]=0
    with pytest.raises(ValueError,match='positive fitted response'): fit_calibration(study)


def test_whole_particle_subsampling_reproducible_capped_and_has_error_floor():
    study=study_fixture(20)
    # Perfectly correlated sites: one sample of whole rows must preserve that.
    for p in study.populations.values(): p['states'][:]=p['states'][:,0,None]
    a=sampling_analysis(study,[5,10,20,100],repeats=20,seed=11)
    b=sampling_analysis(study,[5,10,20,100],repeats=20,seed=11)
    assert a==b
    assert max(r['n'] for r in a)==20
    for family in {r['family'] for r in a}:
        assert len({r['codes'] for r in a if r['family']==family})==1
    full=[r for r in a if r['family']=='full' and r['n']==20][0]
    assert full['precision']<1e-14 and full['rmse']>0
    assert full['rmse_low']==pytest.approx(full['rmse_high'])
    with pytest.raises(InterruptedError): sampling_analysis(study,[5],cancelled=lambda:True)
    with pytest.raises(ValueError): sampling_analysis(study,[0])


def test_sampling_unknown_sites_not_silently_zero_and_empty_classes_missing():
    study=study_fixture(10)
    for p in study.populations.values(): p['states'][:,0]=-1
    code=next(iter(study.populations)); study.populations[code]['states']=np.empty((0,40),np.int8)
    output=sampling_analysis(study,[10],repeats=3)
    assert all(r['scored_sites']==39*r['classes'] for r in output)
    assert code not in next(r['codes'].split(';') for r in output if r['family']=='full')


def test_all_figures_and_reproducible_exports(tmp_path):
    study=study_fixture(20)
    study.calibration=fit_calibration(study)
    study.sampling=sampling_analysis(study,[5,20],repeats=3)
    figures={str(i):draw_plot(study,title) for i,title in enumerate(PLOTS)}
    for fig in figures.values():
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig).draw()
    export_study(study,tmp_path,{'transfer':figures['0']},view={'family':'All'})
    report=json.loads((tmp_path/'settings.json').read_text())
    assert report['site_ids']==list(SITE_IDS)
    assert report['metadata']['manifest']==study.metadata['manifest']
    assert report['calibration']['held_out']==2
    for suffix in ['pdf','svg','png']: assert (tmp_path/f'transfer.{suffix}').stat().st_size>100
    with np.load(tmp_path/'particles.npz',allow_pickle=False) as data:
        code=next(iter(study.populations))
        np.testing.assert_array_equal(data[code+'_states'],study.populations[code]['states'])
    assert 'NaN' not in (tmp_path/'settings.json').read_text()
    assert (tmp_path/'sites_calibrated.csv').exists()


def test_empty_and_calibrated_views_are_valid():
    study=study_fixture(10)
    for plot in PLOTS:
        figure=draw_plot(study,plot,{'mode':'held-out calibrated','family':'sparse','preparation':'2'})
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(figure).draw()
