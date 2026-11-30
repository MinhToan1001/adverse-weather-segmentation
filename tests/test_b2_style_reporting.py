import json
from zipfile import ZipFile

import pytest

from src.research.b2_style_training import ARMS


@pytest.mark.parametrize('arm',ARMS)
def test_style_report_after_committed_epoch_produces_plot_and_review_zip(tmp_path,monkeypatch,arm):
    import scripts.run_b2_style_suite as suite
    root=tmp_path/'result';run=root/'jobs'/arm/'run';run.mkdir(parents=True)
    (root/'suite_plan.json').write_text(json.dumps(dict(arms=[arm])))
    history=dict(epoch=1,train_loss=.5,selection_score=.55,
        dev={key:dict(miou=.5) for key in ('clean','low_light','noise','haze')})
    (run/'history.jsonl').write_text(json.dumps(history)+'\n')
    (run/'resources.jsonl').write_text(json.dumps(dict(epoch=1,train_seconds=20,epoch_seconds=40))+'\n')
    # Checkpoint transactions have separate tests; exercise real reporting here.
    monkeypatch.setattr(suite,'recover_run',lambda path:1)
    result=suite.report(root)
    assert result['jobs'][0]['epochs']==1
    assert result['status']=='session_checkpoint_ready'
    assert (root/'learning_curves.png').stat().st_size>1000
    with ZipFile(root.parent/(root.name+'_report.zip')) as archive:
        assert archive.testzip() is None
        assert {'learning_curves.png','suite_status.json','suite_summary.csv'}.issubset(archive.namelist())


def test_full_checkpoint_archive_is_exported_even_when_reporting_raises(tmp_path,monkeypatch):
    import scripts.run_b2_style_suite as suite
    import torch
    root=tmp_path/'result';root.mkdir();archive=tmp_path/'checkpoint.zip'
    (root/'committed-checkpoint-fixture.txt').write_text('preserve this generation')
    monkeypatch.setattr(suite,'prepare',lambda *a,**k:dict(arms=['shade_b2']))
    monkeypatch.setattr(suite,'recover_run',lambda path:20)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    def fail(*args):raise RuntimeError('report fixture failure')
    monkeypatch.setattr(suite,'report',fail)
    with pytest.raises(RuntimeError,match='report fixture failure'):
        suite.run(tmp_path,root,archive,['shade_b2'])
    with ZipFile(archive) as saved:
        assert saved.testzip() is None
        assert saved.read('committed-checkpoint-fixture.txt')==b'preserve this generation'
