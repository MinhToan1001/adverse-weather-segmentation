"""Test real native predictions/PNG encoding and prevent fake hidden-test scores."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image
import pytest
import torch

from test_b2_style_evaluation import suite
import scripts.export_b2_test as exporter
from src.utils.artifacts import sha256_file


def test_hidden_tests_native_encoding_complete_cache_and_no_optimizer(tmp_path,suite,monkeypatch):
    root,arm=suite;city=tmp_path/'city';acdc=tmp_path/'acdc';calls=[]
    monkeypatch.setattr(exporter,'COUNTS',{'acdc':dict(fog=1,night=1,rain=1,snow=1),'city':dict(cityscapes=1)})
    monkeypatch.setattr(exporter,'NATIVE_SIZE',{'acdc':(16,8),'city':(16,8)})
    for domain in exporter.COUNTS['acdc']:
        path=acdc/f'rgb_anon/{domain}/test/record/scene_{domain}_rgb_anon.png'
        path.parent.mkdir(parents=True);Image.new('RGB',(16,8),(30,30,30)).save(path)
    path=city/'leftImg8bit/test/city/city_000000_000000_leftImg8bit.png'
    path.parent.mkdir(parents=True);Image.new('RGB',(16,8),(30,30,30)).save(path)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(num_labels=19)
            self.scale=torch.nn.Parameter(torch.ones(()))
        def forward(self,pixel_values):
            assert not self.training and not torch.is_grad_enabled()
            calls.append(1);b,c,h,w=pixel_values.shape
            logits=torch.zeros(b,19,h//2,w//2);logits[:,0]=5*self.scale
            return SimpleNamespace(logits=logits)
    model=Model()
    monkeypatch.setattr(exporter,'load_checkpoint',lambda *a,**kw:model)
    weights=root/'jobs'/arm/'run/best/model.safetensors';before=sha256_file(weights)
    torch.set_num_threads(2)
    result=exporter.export(root,arm,city,acdc,['acdc','city'],device='cpu',input_root=tmp_path)
    assert result['status']=='predictions_complete_scores_pending_server' and result['scores'] is None
    assert len(calls)==5 and model.scale.grad is None and model.scale.item()==1
    assert sha256_file(weights)==before
    for dataset,n,value in [('acdc',4,0),('city',1,7)]:
        item=result['datasets'][dataset]
        assert item['n_images']==n and item['miou'] is None
        with ZipFile(item['archive']) as z:
            assert len(z.namelist())==n and all(name.endswith('.png') for name in z.namelist())
            for name in z.namelist():
                with z.open(name) as handle:mask=Image.open(handle);array=np.asarray(mask)
                assert array.shape==(8,16) and np.all(array==value)
                assert name.startswith('labelTrainIds/') if dataset=='acdc' else '/' not in name
    exporter.export(root,arm,city,acdc,['acdc','city'],device='cpu',input_root=tmp_path)
    assert len(calls)==5  # exact checkpoint + prediction cache reuse, no new forward
    cached=next((root/'test_predictions/acdc/labelTrainIds').rglob('*.png'));cached.write_bytes(b'changed')
    with pytest.raises(ValueError,match='cache changed'):
        exporter.export(root,arm,city,acdc,['acdc','city'],device='cpu',input_root=tmp_path)
    assert json.loads((root/'test_predictions/status.json').read_text())['status']=='export_incomplete'


def test_partial_checkpoint_rejected_before_opening_test_images(suite,monkeypatch):
    root,arm=suite;history=root/'jobs'/arm/'run/history.jsonl'
    history.write_text('\n'.join(history.read_text().splitlines()[:19]))
    monkeypatch.setattr(exporter,'test_images',lambda *a,**k:pytest.fail('Test touched before freeze'))
    with pytest.raises(ValueError,match='20 production epochs'):
        exporter.export(root,arm,'unused')


def test_incomplete_official_test_is_not_scored_or_loaded(suite,tmp_path,monkeypatch):
    root,arm=suite
    monkeypatch.setattr(exporter,'load_checkpoint',lambda *a,**k:pytest.fail('Loaded model for incomplete test'))
    with pytest.raises(ValueError,match='Incomplete official city test'):
        exporter.export(root,arm,tmp_path,datasets=['city'],device='cpu')
    status=json.loads((root/'test_predictions/status.json').read_text())
    assert status['status']=='export_incomplete' and status['scores'] is None and not status['datasets']
