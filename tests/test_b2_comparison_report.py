"""Matched CV ablations, actual confusion aggregation, integrity and missing-data reporting."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.report_b2_style import build,read_run,matched,miou
from src.utils.artifacts import write_json,sha256_file


def make_report(root,arm,offset=0):
    run=root/'jobs'/arm/'run';(run/'best').mkdir(parents=True)
    cfg=dict(protocol='source_only',training_policy='cityscapes_groupdev_dg_v2',seed=42,
        model=dict(name='segformer_b2'),train=dict(epochs=20,batch_size=2),loss=dict(name='ce'),
        selection=dict(metric='source_only'),v2=dict(pair_probability=.5),
        data=dict(train_manifest='/old/fit.csv',val_manifest='/old/dev.csv',
                  image_size=[8,16],preprocessing={},augment={}),
        style_method=dict(name=arm,strength=.25,bank_images=128,bank_size=64))
    write_json(run/'config.json',cfg);write_json(run/'best/config.json',{})
    history=[dict(epoch=i,train_loss=1/i,selection_score=.8 if i==18 else .5,
                  dev=dict(clean=dict(miou=.7))) for i in range(1,21)]
    (run/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
    write_json(run/'initialization.json',dict(weights_sha256='same initial weights',seed=42,qa=False))
    write_json(run/'best/checkpoint.json',dict(files={'model.safetensors':arm+'-frozen'}))
    write_json(root/'suite_plan.json',dict(protocol='b2_style_groupdev_v1',arms=[arm],target_data_access='none'))
    write_json(root/'suite_status.json',dict(status='suite_complete',jobs=[
        dict(arm=arm,epochs=20,best_epoch=18,clean_miou=.7,selection_score=.8,train_hours=1,total_hours=2)]))
    data=root/'shared/data';data.mkdir(parents=True)
    for name in ('fit','dev'):
        (data/(name+'_portable.csv')).write_text('image,mask,domain,split\n/a.png,/mask.png,cityscapes,train\n')
    write_json(data/'class_weights.json',dict(pixel_counts=[100]*19,image_counts=[1]*19))
    out=root/'evaluation';out.mkdir()
    frozen=dict(arm=arm,best_epoch=18,weights_sha256=arm+'-frozen',image_size=[8,16],dtype='float32',tta=False,
        config_sha256=sha256_file(run/'best/config.json'),training_config_sha256=sha256_file(run/'config.json'),
        history_sha256=sha256_file(run/'history.jsonl'))
    write_json(out/'frozen_best.json',frozen)
    write_json(out/'evaluation_status.json',dict(status='evaluation_complete',checkpoint_sha256=arm+'-frozen'))
    for scope,counts in [('official-city',dict(cityscapes=500)),('official-acdc',dict(fog=100,night=106,rain=100,snow=100))]:
        folder=out/scope;(folder/'confusions').mkdir(parents=True)
        rows=[];hashes={};matrices={};index=0
        for domain,count in counts.items():
            cms=[]
            for i in range(count):
                rows.append(dict(image=f'/data/{domain}/val/record_{i%2}/{domain}_{i:04d}.png',
                                 mask=f'/mask/{domain}_{i:04d}.png',domain=domain,split='val'))
                cm=np.eye(19,dtype=np.int64)*5;cm[0,1]=1+i%2;cm[0,0]+=offset*3
                name=f'confusions/{index:04d}.npy';np.save(folder/name,cm);hashes[name]=sha256_file(folder/name)
                cms.append(cm);index+=1
            matrices[domain]=np.stack(cms)
        with (folder/'manifest.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        def metrics(cm,n):
            union=cm.sum(0)+cm.sum(1)-np.diag(cm)
            return dict(miou=miou(cm),per_class_iou=(np.diag(cm)/union).tolist(),n_images=n)
        total=sum((v.sum(0) for v in matrices.values()))
        m=metrics(total,index);m['by_domain']={d:metrics(c.sum(0),len(c)) for d,c in matrices.items()}
        write_json(folder/'metrics.json',m)
        write_json(folder/'run-state.json',dict(status='complete',checkpoint_sha256=arm+'-frozen',
            image_size=[8,16],dtype='float32',tta=False,metrics_sha256=sha256_file(folder/'metrics.json'),
            manifest_sha256=sha256_file(folder/'manifest.csv'),cache_sha256=hashes))
    return root


@pytest.fixture(scope='module')
def reports(tmp_path_factory):
    root=tmp_path_factory.mktemp('b2-reports')
    return dict(shuffled_delta=make_report(root/'control','shuffled_delta'),
                paired_delta=make_report(root/'method','paired_delta',offset=1))


def test_matched_real_confusions_report_effect_and_missing_arms(reports,tmp_path):
    result=build(reports,tmp_path/'report',repetitions=100)
    assert result['measured_arms']==['paired_delta','shuffled_delta']
    with (tmp_path/'report/strategy_effects.csv').open(encoding='utf-8-sig') as f:effects=list(csv.DictReader(f))
    target=next(r for r in effects if r['scope']=='official-acdc')
    assert float(target['delta_miou_pp'])>0 and float(target['ci_low_pp'])>0
    with (tmp_path/'report/model_comparison.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==5
    assert next(r for r in rows if r['arm']=='shade_b2')['status']=='missing'
    assert all(not r['official_test_miou_pct'] for r in rows)
    assert (tmp_path/'report/training_curves.png').is_file()
    assert (tmp_path/'report/paired_delta_confusion.png').is_file()
    assert (tmp_path/'report.zip').is_file()
    assert 'Official ACDC test2000' in (tmp_path/'report/conclusions.txt').read_text()


def test_fairness_rejects_different_seed_or_initialization(reports):
    c=read_run('shuffled_delta',reports['shuffled_delta'])
    m=read_run('paired_delta',reports['paired_delta'])
    assert matched(c,m,bank_only=True)
    m['cfg']['seed']=7
    with pytest.raises(ValueError,match='Unmatched'):matched(c,m,bank_only=True)
    m['cfg']['seed']=42;m['initial']['weights_sha256']='different'
    with pytest.raises(ValueError,match='Unmatched'):matched(c,m,bank_only=True)


def test_changed_confusion_and_config_are_rejected(reports):
    p=reports['paired_delta']/'evaluation/official-acdc/confusions/0000.npy';original=p.read_bytes()
    try:
        p.write_bytes(b'corrupted')
        with pytest.raises(ValueError,match='confusion'):read_run('paired_delta',reports['paired_delta'])
    finally:p.write_bytes(original)
    p=reports['paired_delta']/'jobs/paired_delta/run/config.json';original=p.read_bytes()
    try:
        cfg=json.loads(original);cfg['train']['batch_size']=4;write_json(p,cfg)
        with pytest.raises(ValueError,match='source-selected'):read_run('paired_delta',reports['paired_delta'])
    finally:p.write_bytes(original)


def test_rebuilt_report_preserves_old_results_without_stale_models(reports,tmp_path):
    out=tmp_path/'report'
    build(reports,out,repetitions=100)
    assert (out/'shuffled_delta_confusion.png').is_file()
    build({'paired_delta':reports['paired_delta']},out,repetitions=100)
    assert not (out/'shuffled_delta_confusion.png').exists()
    previous=list(tmp_path.glob('report_previous_*'))
    assert any(p.is_dir() and (p/'shuffled_delta_confusion.png').exists() for p in previous)
    assert any(p.suffix=='.zip' for p in previous)
