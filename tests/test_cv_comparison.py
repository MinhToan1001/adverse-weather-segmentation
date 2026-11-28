"""Meaningful checks for scientific aggregation, paired CI and artifact integrity."""
import csv
import json

import numpy as np
import pytest

from scripts.build_cv_comparison import class_metrics, miou, paired_recording_bootstrap, read_evaluation
from src.utils.artifacts import sha256_file, write_json


def paired_fixture():
    c=np.zeros((6,19,19),dtype=np.int64)
    m=np.zeros_like(c)
    for i in range(6):
        c[i,:2,:2]=[[7+i,3],[3,7+i]]
        m[i,:2,:2]=[[9+i,1],[1,9+i]]
    common=dict(identities=[('fog',str(i)) for i in range(6)],
                groups=[('fog',str(i//2)) for i in range(6)], domains=['fog']*6)
    return dict(common,matrices=c),dict(common,matrices=m)


def test_miou_uses_summed_confusions_not_average_image_scores():
    first=np.array([[1,0],[0,1]])
    second=np.array([[0,100],[100,0]])
    assert miou(first+second) != pytest.approx((miou(first)+miou(second))/2)
    details=class_metrics(first)
    assert np.all(details['iou']==1) and np.all(details['precision']==1)


def test_paired_group_bootstrap_is_reproducible_and_rejects_reordered_images():
    c,m=paired_fixture()
    result=paired_recording_bootstrap(c,m,200)
    assert result==paired_recording_bootstrap(c,m,200)
    assert result['delta_pp']>0 and result['ci_low_pp']>0
    identical=paired_recording_bootstrap(c,c,200)
    assert identical['delta_pp']==identical['ci_low_pp']==identical['ci_high_pp']==0
    bad=dict(m,identities=list(reversed(m['identities'])))
    with pytest.raises(ValueError,match='identical ordered'):
        paired_recording_bootstrap(c,bad,200)


def test_reader_rejects_tampered_confusion_and_target_training(tmp_path):
    folder=tmp_path/'cityscapes_val'
    (folder/'confusions').mkdir(parents=True)
    matrix=np.eye(19,dtype=np.int64)
    rows=[];hashes={}
    for i in range(500):
        name=f'confusions/{i:04d}.npy'
        np.save(folder/name,matrix)
        hashes[name]=sha256_file(folder/name)
        rows.append(dict(image=f'/city/{i:04d}.png',mask=f'/mask/{i:04d}.png',domain='cityscapes',split='val'))
    with (folder/'manifest.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(folder/'run-state.json',dict(status='complete',checkpoint_sha256='weights',dtype='float32',tta=False,
        image_size=[512,1024],manifest_sha256=sha256_file(folder/'manifest.csv'),n_images=500,cache_sha256=hashes))
    summary=dict(seal=dict(target_training=False,target_weight_updates=False,weights_sha256='weights',image_size=[512,1024]),
        metrics=dict(cityscapes_val=dict(miou=1.,by_domain=dict(cityscapes=dict(miou=1.)))))
    write_json(tmp_path/'evaluation_summary.json',summary)
    assert read_evaluation(tmp_path,'cityscapes_val')['matrices'].shape==(500,19,19)
    np.save(folder/'confusions/0000.npy',matrix*2)
    with pytest.raises(ValueError,match='Confusion hash'):
        read_evaluation(tmp_path,'cityscapes_val')
    summary['seal']['target_training']=True
    write_json(tmp_path/'evaluation_summary.json',summary)
    with pytest.raises(ValueError,match='DG only'):
        read_evaluation(tmp_path,'cityscapes_val')


def test_review_notebook_has_no_training_actions():
    import ast
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'notebooks/10_cv_results_review.ipynb'
    n=json.loads(path.read_text(encoding='utf-8'))
    for cell in n['cells']:
        if cell['cell_type']=='code':
            text=''.join(cell['source']);ast.parse(text)
            assert 'subprocess' not in text and 'optimizer' not in text and 'torch' not in text
