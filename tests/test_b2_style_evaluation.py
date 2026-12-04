"""Real native metric/export integration, frozen checkpoint guards and notebook gating."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch
from PIL import Image

import scripts.evaluate_b2_style as evaluation
from src.utils.artifacts import sha256_file


@pytest.fixture
def suite(tmp_path):
    root = tmp_path / 'paired'; arm = 'paired_delta'; run = root / 'jobs' / arm / 'run'
    run.mkdir(parents=True)
    (root / 'suite_plan.json').write_text(json.dumps(dict(protocol='b2_style_groupdev_v1',
        arms=[arm], target_data_access='none')))
    cfg = dict(model={'name':'segformer_b2'}, style_method={'name':arm},
               train={'epochs':20}, data={'image_size':[8,16]})
    (run / 'config.json').write_text(json.dumps(cfg))
    history = [dict(epoch=i, train_loss=1/i, selection_score=.8 if i==18 else .5,
               dev={d:{'miou':.5} for d in ('clean','low_light','noise','haze')}) for i in range(1,21)]
    (run / 'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
    (run / 'resources.jsonl').write_text(''.join(json.dumps(dict(epoch=i,train_seconds=1,epoch_seconds=2))+'\n' for i in range(1,21)))
    for slot, epoch in [('best',18),('last',20)]:
        folder = run / slot; folder.mkdir()
        for name, data in [('config.json','{}'),('model.safetensors','fixture weights'),('training_state.pt','fixture state')]:
            (folder / name).write_text(data)
        commit = dict(schema=1, epoch=epoch, best_epoch=18,
            files={p.name:sha256_file(p) for p in folder.iterdir()})
        (folder / 'checkpoint.json').write_text(json.dumps(commit))
    return root, arm


def datasets(tmp_path):
    city = tmp_path / 'city'; acdc = tmp_path / 'ACDC'
    for i in range(500):
        stem=f'city_{i:06d}_000000'
        image=city/'leftImg8bit/val/city'/(stem+'_leftImg8bit.png')
        # Exercise mixed existing trainIds and raw-label conversion.
        raw=i%2==0
        mask=city/'gtFine/val/city'/(stem+('_gtFine_labelIds.png' if raw else '_gtFine_labelTrainIds.png'))
        image.parent.mkdir(parents=True,exist_ok=True);mask.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(16,8),(40,40,40)).save(image);Image.new('L',(16,8),7 if raw else 0).save(mask)
    for domain,count in evaluation.COUNTS['official-acdc'].items():
        for i in range(count):
            stem=f'{domain}_{i:06d}'
            image=acdc/'rgb_anon_trainvaltest/rgb_anon'/domain/'val'/(stem+'_rgb_anon.png')
            mask=acdc/'gt_trainval/gt'/domain/'val'/(stem+'_gt_labelTrainIds.png')
            image.parent.mkdir(parents=True,exist_ok=True);mask.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(16,8),(40,40,40)).save(image);Image.new('L',(16,8),0).save(mask)
    return city, acdc


def test_partial_run_rejected_before_any_target_access(suite,monkeypatch):
    root,arm=suite
    path=root/'jobs'/arm/'run/history.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:19]))
    monkeypatch.setattr(evaluation,'check_inputs',lambda *a,**k:pytest.fail('Target touched before freeze'))
    with pytest.raises(ValueError,match='20 production epochs'):
        evaluation.run(root,arm,'unused',device='cpu')


def test_tampered_best_rejected_and_existing_freeze_cannot_change(suite):
    root,arm=suite
    frozen=evaluation.freeze_best(root,arm)
    assert frozen['best_epoch']==18
    path=root/'jobs'/arm/'run/best/model.safetensors'
    path.write_text('changed')
    with pytest.raises(ValueError,match='checksum'):
        evaluation.freeze_best(root,arm)


def test_plain_baseline_v2_uses_same_freeze_without_accepting_v1(suite):
    root,arm=suite
    (root/'jobs'/arm).rename(root/'jobs/baseline')
    cfg_path=root/'jobs/baseline/run/config.json'
    cfg=json.loads(cfg_path.read_text());cfg.pop('style_method');cfg['arm']='baseline'
    cfg_path.write_text(json.dumps(cfg))
    plan=json.loads((root/'suite_plan.json').read_text())
    plan.update(protocol='cityscapes_groupdev_dg_v2',arms=['baseline'])
    (root/'suite_plan.json').write_text(json.dumps(plan))
    assert evaluation.freeze_best(root,'baseline')['best_epoch']==18
    plan['protocol']='cityscapes_only_dg_v1'
    (root/'suite_plan.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError,match='source-only'):evaluation.freeze_best(root,'baseline')


def test_native_evaluation_two_full_splits_exports_and_reuses_verified_cache(tmp_path,suite,monkeypatch):
    root,arm=suite;city,acdc=datasets(tmp_path)
    import src.evaluation.runner as runner
    import scripts.run_b2_style_suite as training
    calls=[]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(num_labels=19)
        def forward(self,pixel_values):
            calls.append(len(pixel_values));shape=pixel_values.shape
            logits=torch.zeros(shape[0],19,shape[2]//2,shape[3]//2)
            logits[:,0]=5
            return SimpleNamespace(logits=logits)
    monkeypatch.setattr(runner,'load_checkpoint',lambda *a,**k:Model())
    monkeypatch.setattr(training,'recover_run',lambda p:20)
    torch.set_num_threads(2)
    before=sha256_file(root/'jobs'/arm/'run/best/model.safetensors')
    result=evaluation.run(root,arm,city,acdc,device='cpu')
    assert result['status']=='evaluation_complete' and len(calls)==906
    assert sha256_file(root/'jobs'/arm/'run/best/model.safetensors')==before
    for scope,counts in evaluation.COUNTS.items():
        metrics=json.loads((root/'evaluation'/scope/'metrics.json').read_text())
        assert metrics['miou']==1 and metrics['n_images']==sum(counts.values())
    for file in ('summary.csv','per_class.csv','evaluation_scores.png','frozen_best.json'):
        assert (root/'evaluation'/file).stat().st_size>0
    with ZipFile(root.parent/(root.name+'_evaluation.zip')) as archive:
        assert archive.testzip() is None and 'evaluation_status.json' in archive.namelist()
        assert all('converted' not in name for name in archive.namelist())
    with ZipFile(root.parent/(root.name+'_report.zip')) as archive:
        assert 'evaluation/summary.csv' in archive.namelist()
        assert all(not name.endswith(('.safetensors','.pt')) for name in archive.namelist())
        assert all('converted' not in name for name in archive.namelist())
    evaluation.run(root,arm,city,acdc,device='cpu')
    assert len(calls)==906
    cache=root/'evaluation/official-acdc/confusions/0000.npy';cache.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Confusion cache changed'):
        evaluation.run(root,arm,city,acdc,device='cpu')
    assert json.loads((root/'evaluation/evaluation_status.json').read_text())['status']=='evaluation_failed'


@pytest.mark.parametrize('arm',['shade_b2','paired_delta','shuffled_delta','absolute_weather'])
def test_actual_generated_notebook_gates_final_eval_on_complete_training(arm):
    from scripts.build_b2_style_notebook import ROOT
    from scripts.notebook_paths import ACTIVE_NOTEBOOKS
    path=ROOT/'notebooks'/ACTIVE_NOTEBOOKS[arm]
    cells=json.loads(path.read_text(encoding='utf-8'))['cells']
    sources=[''.join(c['source']) for c in cells if c['cell_type']=='code']
    for source in sources:ast.parse(source)
    assert f'ARM={arm!r}' in sources[0] and 'ACDC_ROOT=None' in sources[0]
    final=next(s for s in sources if "status=json.loads((WORK/'suite_status.json')" in s)
    class Status:
        def __init__(self,state):self.state=state
        def read_text(self):return json.dumps({'status':self.state})
    class Work:
        def __init__(self,state):self.state=state
        def __truediv__(self,name):return Status(self.state)
    for state,expected in [('session_checkpoint_ready',0),('suite_complete',1)]:
        calls=[]
        exec(final,dict(WORK=Work(state),ARM=arm,CITYSCAPES_ROOT='city',ACDC_ROOT='acdc',
                        json=json,MODE='evaluate',current=lambda *args:calls.append(args)))
        assert len(calls)==expected
        if calls:assert '--acdc' in calls[0] and calls[0][1]=='scripts.evaluate_b2_style'


@pytest.mark.parametrize('outcomes',[(19,20),(19,19),(20,)])
def test_notebook_continues_committed_epoch_without_changing_recipe_or_looping(outcomes):
    from scripts.build_b2_style_notebook import ROOT
    nb=json.loads((ROOT/'notebooks/03_shuffled_delta_b2.ipynb').read_text(encoding='utf-8'))
    source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and 'deadline=STARTED+11*3600' in ''.join(c['source']))
    current={'epoch':0,'now':0};calls=[];queue=iter(outcomes)
    class Work:
        def __truediv__(self,name):return self
        def read_text(self):
            return json.dumps(dict(status='suite_complete' if current['epoch']==20 else 'session_checkpoint_ready',
                                   jobs=[dict(epochs=current['epoch'])]))
    def run(*args):
        calls.append(args);current['epoch']=next(queue);current['now']=9.5*3600
    exec(source,dict(json=json,time=SimpleNamespace(monotonic=lambda:current['now']),STARTED=0,
                     WORK=Work(),CITYSCAPES_ROOT='city',ARCHIVE='archive',ARM='shuffled_delta',MODE='train_eval',run=run))
    assert len(calls)==len(outcomes)
    assert calls[0][-1]==10
    if len(calls)>1:assert calls[1][-1]==1.5
    assert all('--arms' in args and 'shuffled_delta' in args and '--epochs' not in args for args in calls)
