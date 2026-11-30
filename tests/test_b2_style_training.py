from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from safetensors.torch import load_file
from transformers import SegformerConfig,SegformerForSemanticSegmentation

from src.data.preparation import write_manifest
from src.experiments.dg_v2 import compose
from src.research.b2_style_training import DEFAULTS,ARMS,B2StyleMethod,mix_codes,validate_method


def test_mixture_preserves_linear_std_not_geometric_and_deterministic():
    bank=torch.tensor([[1.,0.],[3.,np.log(4)]])
    a=mix_codes(bank,'shade_b2',3,99)
    assert torch.equal(a,mix_codes(bank,'shade_b2',3,99))
    w=(a[:,0]-1)/2
    torch.testing.assert_close(a[:,1].exp(),1+3*w)
    assert not torch.equal(a,mix_codes(bank,'shade_b2',3,100))


def test_real_bank_builder_enters_context_and_roundtrips_all_fit_only_banks(tmp_path,monkeypatch):
    """Exercise the bank path itself, not the mocked bank in trainer QA."""
    from types import SimpleNamespace
    import src.research.b2_style_training as style
    torch.set_num_threads(2)
    monkeypatch.setitem(style.DEFAULTS,'bank_images',2)
    monkeypatch.setitem(style.DEFAULTS,'bank_size',2)
    rows=[]
    for i in range(2):
        image=tmp_path/f'city_{i:06d}_000001_leftImg8bit.png'
        mask=tmp_path/f'city_{i:06d}_000001_gtFine_labelTrainIds.png'
        Image.fromarray(np.random.default_rng(i).integers(0,255,(32,64,3),dtype=np.uint8)).save(image)
        Image.new('L',(64,32),11).save(mask)
        rows.append(dict(image=str(image),mask=str(mask),domain='cityscapes',split='train'))
    manifest=tmp_path/'fit.csv';write_manifest(rows,manifest)
    cfg=dict(data=dict(train_manifest=str(manifest),image_size=[32,64]),model=dict(name='qa_encoder'))
    class Encoder(torch.nn.Module):
        def forward(self,x,**kwargs):
            assert not torch.is_grad_enabled()
            return SimpleNamespace(hidden_states=(torch.nn.functional.avg_pool2d(x,4),))
    directory=tmp_path/'banks'
    actual=style.make_banks(Encoder(),cfg,torch.device('cpu'),directory)
    restored=style.make_banks(Encoder(),cfg,torch.device('cpu'),directory)
    assert set(actual)==set(ARMS)
    assert all(v.shape==(2,6) and torch.isfinite(v).all() and torch.equal(v,restored[k]) for k,v in actual.items())
    meta=json.loads((directory/'bank_manifest.json').read_text())
    assert meta['identity']['target_data_access']=='none'
    assert all(m['group']!=m['partner_image'].rsplit('_',2)[0] for m in meta['members']['shuffled_delta'])
    # Safetensors tensors may keep a read-only mapping on Windows. Corrupt the
    # manifest instead of overwriting a file whose tensors are still in use.
    meta['sha256']='changed'
    (directory/'bank_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='checksum'):style.make_banks(Encoder(),cfg,torch.device('cpu'),directory)


def test_bank_rejects_target_before_opening_images(tmp_path):
    from src.research.b2_style_training import make_banks
    manifest=tmp_path/'target.csv'
    write_manifest([dict(image='missing.png',mask='missing-mask.png',domain='night',split='val')],manifest)
    cfg=dict(data=dict(train_manifest=str(manifest)),model=dict(name='qa_encoder'))
    with pytest.raises(ValueError,match='fit only'):
        make_banks(torch.nn.Identity(),cfg,torch.device('cpu'),tmp_path/'banks')


def test_actual_style_trainer_resume_matches_continuous_and_logs_losses(tmp_path,monkeypatch):
    import src.training.dg_v2 as trainer
    import src.research.b2_style_training as style
    torch.set_num_threads(2)
    def build(cfg):
        c=SegformerConfig(num_labels=19,hidden_sizes=[8,16,32,64],depths=[1]*4,
            num_attention_heads=[1,2,4,8],decoder_hidden_size=16,sr_ratios=[8,4,2,1],
            semantic_loss_ignore_index=255,drop_path_rate=.1)
        return SegformerForSemanticSegmentation(c)
    monkeypatch.setattr(trainer,'build_model',build);monkeypatch.setattr(style,'build_model',build)
    monkeypatch.setattr(trainer,'load_checkpoint',lambda path,name:SegformerForSemanticSegmentation.from_pretrained(path))
    def banks(*args,**kwargs):
        codes=torch.randn(64,16,generator=torch.Generator().manual_seed(5))*.1
        return {arm:codes for arm in ARMS}
    monkeypatch.setattr(style,'make_banks',banks)
    rows=[]
    for city in ['a','b']:
        for i in range(2):
            im=tmp_path/f'{city}_{i}.png';mask=tmp_path/f'{city}_{i}_mask.png'
            im.parent.mkdir(parents=True,exist_ok=True)
            # Different city directories enforce the real v2 overlap guard.
            im=tmp_path/city/im.name;mask=tmp_path/city/mask.name;im.parent.mkdir(exist_ok=True)
            Image.fromarray(np.random.default_rng(i).integers(0,255,(64,96,3),dtype=np.uint8)).save(im)
            Image.new('L',(96,64),11).save(mask)
            rows.append(dict(image=str(im),mask=str(mask),domain='cityscapes',split='train'))
    f=tmp_path/'fit.csv';d=tmp_path/'dev.csv';write_manifest(rows[:2],f);write_manifest(rows[2:],d)
    def config(root):
        cfg=compose('segformer_b2','baseline',f,d,None,root)
        cfg['style_method']=dict(deepcopy(DEFAULTS),name='paired_delta');cfg['_qa']=True
        cfg['model']['initialization']='random'
        cfg['train'].update(epochs=2,batch_size=2,num_workers=0,max_steps=1,gradient_accumulation_steps=1,amp=False)
        cfg['data']['image_size']=[64,96]
        return cfg
    left=config(tmp_path/'continuous');right=config(tmp_path/'resumed')
    with pytest.raises(ValueError,match='dedicated'):trainer.train_epoch_run(left,qa=True)
    trainer.train_epoch_run(left,qa=True,method=B2StyleMethod())
    trainer.train_epoch_run(right,stop_after=1,qa=True,method=B2StyleMethod())
    trainer.train_epoch_run(right,qa=True,method=B2StyleMethod())
    a=load_file(str(tmp_path/'continuous/last/model.safetensors'))
    b=load_file(str(tmp_path/'resumed/last/model.safetensors'))
    assert all(torch.equal(v,b[k]) for k,v in a.items())
    history=[json.loads(x) for x in (tmp_path/'continuous/history.jsonl').read_text().splitlines()]
    assert history==[json.loads(x) for x in (tmp_path/'resumed/history.jsonl').read_text().splitlines()]
    assert all('components' in r for r in history)
    wrong=deepcopy(left);wrong['loss']={'name':'weighted_ce'}
    with pytest.raises(ValueError,match='CE only'):validate_method(wrong,qa=True)
    wrong=deepcopy(left);wrong['style_method']['strength']=.8
    with pytest.raises(ValueError,match='frozen'):validate_method(wrong,qa=True)
