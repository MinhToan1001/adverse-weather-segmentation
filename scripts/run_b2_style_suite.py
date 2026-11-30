"""Independent B2 style jobs using the exact shared v2 source-dev protocol."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from copy import deepcopy
import yaml

from scripts.run_dg_v2_suite import prepare as prepare_source, plot_history
from src.experiments.dg_v2 import compose,validate,source_fingerprints
from src.experiments.run_support import snapshot_source,fits_session,committed_state
from src.experiments.packaging import export_workspace
from src.research.b2_style_training import ARMS,DEFAULTS,validate_method
from src.training.checkpoints import recover_run
from src.utils.artifacts import write_json,records,sha256_file

PROTOCOL='b2_style_groupdev_v1'


def prepare(city,root,arms,seed=42):
    root=Path(root).resolve();city=Path(city).resolve()
    if not arms or len(set(arms))!=len(arms) or any(a not in ARMS for a in arms):
        raise ValueError('Choose distinct declared style arms')
    identity=dict(protocol=PROTOCOL,city_root=str(city),arms=list(arms),seed=seed,
        source_hashes=source_fingerprints(),target_data_access='none')
    marker=root/'suite_plan.json'
    if marker.exists():
        plan=json.loads(marker.read_text())
        if any(plan[k]!=v for k,v in identity.items()):raise ValueError('Preserve original code/seed/mount/arms on resume')
        for name,h in plan['frozen_files'].items():
            if sha256_file(root/name)!=h:raise ValueError('Frozen style input changed: '+name)
        return plan
    if root.exists() and any(root.iterdir()):raise ValueError('Use a fresh output or a complete resume ZIP')
    root.mkdir(parents=True,exist_ok=True)
    shared=prepare_source(city,root/'shared',seed=seed,group='baseline_weights')
    data=root/'shared/data';frozen={'shared/'+n:h for n,h in shared['frozen_files'].items()}
    for arm in arms:
        job=root/'jobs'/arm;job.mkdir(parents=True)
        cfg=compose('segformer_b2','baseline',data/'fit.csv',data/'dev.csv',data/'class_weights.json',job/'run',seed)
        cfg['style_method']=dict(deepcopy(DEFAULTS),name=arm)
        cfg['experiment']='b2-style-'+arm+'-seed'+str(seed)
        validate(cfg);validate_method(cfg)
        path=job/'train.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        frozen[path.relative_to(root).as_posix()]=sha256_file(path)
    plan=dict(identity,frozen_files=frozen,epochs=20,shared_v2_commit='679f03f',
        note='SHADE adapted to B2, fixed ImageNet bank, RMS-matched; not official paper reproduction')
    snapshot_source(root/'source.zip',identity['source_hashes']);write_json(marker,plan)
    return plan


def report(root):
    root=Path(root);plan=json.loads((root/'suite_plan.json').read_text());rows=[];histories={}
    for arm in plan['arms']:
        run=root/'jobs'/arm/'run';saved=recover_run(run)
        history=records(run/'history.jsonl')[:saved];histories[arm]=history
        best=max(history,key=lambda x:x['selection_score']) if history else None
        usage=records(run/'resources.jsonl')[:saved]
        rows.append(dict(arm=arm,epochs=saved,best_epoch=best['epoch'] if best else None,
            selection_score=best['selection_score'] if best else None,
            clean_miou=best['dev']['clean']['miou'] if best else None,
            train_hours=sum(x['train_seconds'] for x in usage)/3600,
            total_hours=sum(x['epoch_seconds'] for x in usage)/3600))
    status=dict(protocol=PROTOCOL,jobs=rows,target_data_access='none',
        status='suite_complete' if all(r['epochs']==20 for r in rows) else 'session_checkpoint_ready')
    write_json(root/'suite_status.json',status)
    with (root/'suite_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if any(histories.values()):plot_history(root,histories)
    # Lightweight share package never contains model weights or dataset pixels.
    import zipfile
    destination=root.parent/(root.name+'_report.zip');temporary=destination.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and 'converted' not in p.parts and 'initial' not in p.parts and p.suffix in ('.json','.jsonl','.csv','.yaml','.png'):
                if p.name!='preview.png':z.write(p,p.relative_to(root).as_posix())
    temporary.replace(destination)
    return status


def run(city,root,archive,arms,seed=42,session_hours=10,prepare_only=False):
    root=Path(root).resolve();archive=Path(archive).resolve()
    if archive.is_relative_to(root) or not 0<session_hours<=10:raise ValueError('Invalid archive/session window')
    started=time.monotonic();plan=prepare(city,root,arms,seed)
    try:
        if prepare_only:return report(root)
        import torch
        if not torch.cuda.is_available():raise ValueError('Enable CUDA GPU')
        for arm in arms:
            run_root=root/'jobs'/arm/'run';saved=recover_run(run_root)
            for epoch in range(saved+1,21):
                usage=records(run_root/'resources.jsonl')
                if not fits_session(time.monotonic(),started+session_hours*3600,[r['epoch_seconds'] for r in usage]):
                    print('SESSION_CHECKPOINT_READY: download ZIP and resume same arm',flush=True);return report(root)
                print(f'TRAIN arm={arm} epoch={epoch}/20 CUDA={torch.cuda.get_device_name(0)}',flush=True)
                subprocess.run([sys.executable,'-u','-m','src.training.b2_style','--config',str(root/'jobs'/arm/'train.yaml'),
                    '--stop-after-epoch',str(epoch)],check=True)
                committed_state(run_root,epoch);print(json.dumps(report(root)),flush=True)
                export_workspace(root,archive)
        return report(root)
    finally:
        try:
            report(root)
        finally:
            # Reporting must not prevent exporting a committed checkpoint.
            export_workspace(root,archive)
            print('CHECKPOINT ZIP:',archive,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('city','root','archive'):p.add_argument('--'+key,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['shade_b2'])
    p.add_argument('--session-hours',type=float,default=10)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();run(a.city,a.root,a.archive,a.arms,a.seed,a.session_hours,a.prepare_only)
