"""Mechanism, pairing, train-only fitting and checkpoint-resume checks."""
from copy import deepcopy
import json

import pytest
import torch
from safetensors.torch import save_file

from src.research.paired_style import (BANKS, StyleDecoderPilot, moments, relative_code,
    transport, candidate_codes, farthest_indices, js_consistency)
from scripts.run_paired_style_pilot import split_groups, build_banks, train_epoch, evaluate, export
from scripts.run_weather_drift import commit_epoch, restore_epoch


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_relative_transport_recovers_statistics_and_matches_magnitude():
    torch.manual_seed(4)
    clean=torch.randn(4,8,12).requires_grad_()
    labels=torch.zeros(16,24,dtype=torch.long);labels[:4]=255
    weather=clean.detach()*1.6+.7
    code=relative_code(moments(clean,labels),moments(weather,labels))
    changed=transport(clean,code,labels,True)
    torch.testing.assert_close(moments(changed,labels),moments(weather,labels),atol=2e-6,rtol=2e-6)
    valid=torch.nn.functional.interpolate((labels!=255)[None,None].float(),(8,12),mode='nearest')[0,0].bool()
    for relative,style in [(True,code),(False,moments(weather,labels))]:
        changed=transport(clean,style,labels,relative,.25)
        ratio=((changed-clean)[:,valid].square().mean()/clean[:,valid].square().mean()).sqrt()
        assert float(ratio.detach())==pytest.approx(.25,abs=1e-6)
    changed.square().mean().backward()
    assert clean.grad is not None and torch.isfinite(clean.grad).all()
    with pytest.raises(ValueError,match='valid semantic'):
        moments(clean,torch.full_like(labels,255))


def fixture_entries(tmp_path, prefix, offset=0):
    result=[]
    generator=torch.Generator().manual_seed(19+offset)
    for i in range(2):
        labels=torch.randint(0,3,(16,24),generator=generator)
        tensors={'labels':labels}
        metadata=[]
        for s in range(4):
            feature=torch.randn(4,8,12,generator=generator)+i
            tensors[f'clean.{s}']=feature
            for j,(condition,severity) in enumerate([('night',1),('rain',3),('snow',5)]):
                tensors[f'weather{j}.{s}']=feature*(.7+.2*j)+.2*j
                if s==0:metadata.append(dict(condition=condition,severity=severity))
        path=tmp_path/f'{prefix}{i}.safetensors';save_file(tensors,str(path))
        result.append(dict(path=str(path),image=f'{prefix}{i}.png',group=f'{prefix}{i}',weather=metadata))
    return result


def test_banks_are_fit_only_and_shuffling_changes_recording(tmp_path):
    fit,held=fixture_entries(tmp_path,'fit'),fixture_entries(tmp_path,'held',10)
    first=tmp_path/'one';second=tmp_path/'two';first.mkdir();second.mkdir()
    banks=build_banks(fit,held,0,4,42,first)
    held_changed=fixture_entries(tmp_path,'newheld',20)
    rebuilt=build_banks(fit,held_changed,0,4,42,second)
    assert all(torch.equal(banks[k],rebuilt[k]) for k in BANKS)
    membership=json.loads((first/'bank_members.json').read_text())
    assert all(r['image']!=r['partner_image'] for r in membership['shuffled_delta'])
    indices=farthest_indices(torch.zeros(12,8),8,42)
    assert len(set(indices.tolist()))==8


class TinyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__();self.classifier=torch.nn.Conv2d(4,19,1)
    def forward(self,features):return self.classifier(features[0])


def test_decoder_gradient_and_epoch_resume_are_exact(tmp_path):
    entries=fixture_entries(tmp_path,'fit')
    torch.manual_seed(2)
    base=TinyDecoder()
    bank=torch.randn(4,8)*.1
    settings=dict(seed=42,bank_size=4,stage=0,strength=.25,consistency_weight=.1)
    model=StyleDecoderPilot(base)
    initial=deepcopy(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    one=train_epoch(model,entries,bank,'paired_delta',optimizer,'cpu',1,settings)
    assert any(not torch.equal(v,initial[k]) for k,v in model.state_dict().items())
    directory=tmp_path/'checkpoints';directory.mkdir()
    commit_epoch(model,optimizer,directory,1,dict(epoch=1,train=one),'plan')
    train_epoch(model,entries,bank,'paired_delta',optimizer,'cpu',2,settings)
    restored=StyleDecoderPilot(base)
    resumed_optimizer=torch.optim.AdamW(restored.parameters(),lr=1e-3)
    assert restore_epoch(restored,resumed_optimizer,directory,'plan',torch.device('cpu'))==1
    train_epoch(restored,entries,bank,'paired_delta',resumed_optimizer,'cpu',2,settings)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    values=evaluate(restored,entries,'cpu')
    assert values['all_weather']['miou']>=0
    logits=torch.randn(1,19,4,6,requires_grad=True)
    labels=torch.zeros(1,16,24,dtype=torch.long)
    assert abs(float(js_consistency(logits,logits,labels).detach()))<1e-6


def test_split_rejects_target_and_export_excludes_cache(tmp_path):
    rows=[dict(image=f'/city/a_{i:06d}_000001_leftImg8bit.png',mask='mask',domain='cityscapes',split='train') for i in range(8)]
    fit,held=split_groups(rows,4,4,42)
    from src.research.weather_pairs import scene_key
    assert not {scene_key(r) for r in fit}&{scene_key(r) for r in held}
    with pytest.raises(ValueError,match='Cityscapes train only'):
        split_groups([dict(r,domain='night') for r in rows],4,4,42)
    (tmp_path/'cache').mkdir();(tmp_path/'cache/private.json').write_text('{}')
    (tmp_path/'status.json').write_text('{}')
    export(tmp_path)
    import zipfile
    for name in ['paired_style_review.zip','paired_style_checkpoints.zip']:
        with zipfile.ZipFile(tmp_path/name) as z:
            assert 'status.json' in z.namelist() and not any(n.startswith('cache/') for n in z.namelist())


def test_notebook_embeds_complete_hashed_source_without_main_clone():
    import ast, base64, hashlib, io, zipfile
    from scripts.build_paired_style_notebook import build
    notebook=json.loads(build().read_text(encoding='utf-8'))
    code=''.join(notebook['cells'][1]['source'])
    module=ast.parse(code)
    constants={node.targets[0].id:node.value.value for node in module.body
               if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
               and isinstance(node.value,ast.Constant)}
    payload=base64.b64decode(constants['SOURCE_BASE64'])
    assert hashlib.sha256(payload).hexdigest()==constants['SOURCE_SHA256']
    assert constants['CODE_BRANCH']=='codex/paired-style-pilot' and 'git\',\'clone' not in code
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert 'scripts/run_paired_style_pilot.py' in z.namelist()
        assert not any(n.endswith(('.pt','.safetensors')) or n.startswith(('data/','outputs/')) for n in z.namelist())
    for cell in notebook['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
