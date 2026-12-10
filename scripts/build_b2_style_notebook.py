"""Exactly four independent B2 notebooks: train, frozen evaluation, hidden test, CPU report."""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import zipfile
from scripts.notebook_paths import ACTIVE_NOTEBOOKS

ROOT=Path(__file__).resolve().parents[1]


def build(arm='shade_b2', final_evaluation=True, *, mode=None):
    if arm not in ACTIVE_NOTEBOOKS: raise ValueError('Unknown style arm')
    mode = mode or ('evaluate' if arm in ('shade_b2', 'paired_delta') else 'train_eval')
    if mode not in ('train_eval', 'evaluate', 'report'):
        raise ValueError('Unknown notebook mode')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in ('src','scripts','configs','tests'):
            for path in sorted((ROOT/folder).rglob('*')):
                if path.is_file() and path.suffix in ('.py','.yaml','.yml','.csv','.json'):
                    z.write(path,path.relative_to(ROOT).as_posix())
        for name in ('requirements.txt','pyproject.toml','THIRD_PARTY_NOTICES.md','third_party/transformers/LICENSE'):
            z.write(ROOT/name,name)
    payload=base64.b64encode(buffer.getvalue()).decode()
    settings=f"""from pathlib import Path
ARM={arm!r}
MODE={mode!r}  # train_eval | evaluate | report
CITYSCAPES_ROOT=None
ACDC_ROOT=None
RESUME_INPUT=None  # Full checkpoint ZIP/folder of THIS arm. Required for evaluate in a fresh session.
EXPORT_TEST=False  # Optional export for the official test server.
TEST_DATASETS=['acdc']  # Optionally ['acdc','city']; Cityscapes test needs all 1525 images.
BASELINE_INPUT=None  # Optional completed DG-v2 B2 baseline suite; evaluated without retraining.
REPORT_INPUTS={{}}  # e.g. {{'shade_b2':Path('/kaggle/input/.../report.zip')}}
EVALUATION_INPUTS={{}}  # Matching evaluation ZIPs for per-image confusions / paired bootstrap CI.
"""
    setup=(ROOT/'scripts/kaggle_bootstrap.py').read_text(encoding='utf-8')+f"""
import base64,hashlib,io,json,os,sys,subprocess,time
assert MODE in ('train_eval','evaluate','report')
PAYLOAD={payload!r}
REPO=Path('/kaggle/working/b2_style_code')
TOOLS=Path('/kaggle/working/b2_reporting_code')
WORK=Path('/kaggle/working')/f'b2_style_{{ARM}}_seed42'
ARCHIVE=WORK.with_suffix('.zip')
STARTED=time.monotonic()
if not TOOLS.exists():extract_safe(io.BytesIO(base64.b64decode(PAYLOAD)),TOOLS)
if MODE!='report' and RESUME_INPUT is not None:
    prior=Path(RESUME_INPUT)
    if not WORK.exists():
        if prior.is_file():extract_safe(prior,WORK)
        else:
            matches=[prior] if (prior/'suite_plan.json').is_file() else sorted(
                p.parent for p in prior.rglob('suite_plan.json'))
            if len(matches)!=1:raise ValueError(f'Choose one B2 Style result: {{matches}}')
            shutil.copytree(matches[0],WORK)
    plan=json.loads((WORK/'suite_plan.json').read_text())
    assert plan['protocol']=='b2_style_groupdev_v1' and plan['arms']==[ARM], 'Checkpoint must belong to this arm'
if MODE=='evaluate':
    assert (WORK/'suite_plan.json').is_file(),'Attach full checkpoint and set RESUME_INPUT; evaluate mode never trains'
if not REPO.exists():
    if MODE=='train_eval' and RESUME_INPUT is not None:
        plan=json.loads((WORK/'suite_plan.json').read_text())
        snapshot=WORK/'source.zip' if (WORK/'source.zip').is_file() else WORK/'source'
        copy_source(snapshot,REPO)
        assert all(hashlib.sha256((REPO/n).read_bytes()).hexdigest()==h for n,h in plan['source_hashes'].items())
        CITYSCAPES_ROOT=Path(plan['city_root'])
    else:extract_safe(io.BytesIO(base64.b64decode(PAYLOAD)),REPO)
if MODE!='report' and CITYSCAPES_ROOT is None:
    found=sorted({{p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
        if (p/'train').is_dir() and (p.parent/'gtFine/train').is_dir()}})
    assert len(found)==1,f'Set CITYSCAPES_ROOT: {{found}}'
    CITYSCAPES_ROOT=found[0]
os.chdir(REPO);sys.path.insert(0,str(REPO))
os.environ.update(USE_TF='0',USE_TORCH='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def run(*args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True,cwd=REPO)
def current(*args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True,cwd=TOOLS)
print('ARM:',ARM,'MODE:',MODE,'Cityscapes:',CITYSCAPES_ROOT,'Output:',WORK)
"""
    install="""if MODE!='report':
    current('-m','pip','install','transformers==4.57.6','numpy>=1.26,<3','Pillow==11.3.0',
            'PyYAML>=6,<7','matplotlib>=3.8,<4','safetensors>=0.4')
    import torch
    assert torch.cuda.is_available(),'Enable GPU'
    print('CUDA:',torch.cuda.get_device_name(0),'Torch:',torch.__version__)
else:print('CPU reporting only: no training, no inference, no checkpoint changes')
"""
    check="""if MODE!='report':
    args=['-m','scripts.evaluate_b2_style','--city',CITYSCAPES_ROOT,'--check-inputs']
    if ACDC_ROOT is not None:args+=['--acdc',ACDC_ROOT]
    current(*args)  # Paths/counts only before model freezing. Target pixels remain unopened.
"""
    prepare="""if MODE=='train_eval':
    run('-m','scripts.run_b2_style_suite','--city',CITYSCAPES_ROOT,'--root',WORK,
        '--archive',ARCHIVE,'--arms',ARM,'--prepare-only')
    print((WORK/'shared/data/split.json').read_text())
    print('SOURCE CHECK PASS: fit2380/dev595, ImageNet B2, CE,20 epochs')
"""
    profile="""if MODE=='train_eval':
    run('-m','scripts.profile_b2_style','--config',WORK/'jobs'/ARM/'train.yaml','--output',WORK/'cuda_preflight.json')
    print((WORK/'cuda_preflight.json').read_text())
"""
    execute="""if MODE=='train_eval':
    # Same 20-epoch recipe; a safe stop may continue from the committed epoch in this session.
    deadline=STARTED+11*3600
    for attempt in range(21):
        before=json.loads((WORK/'suite_status.json').read_text())
        if before['status']=='suite_complete':break
        remaining=(deadline-time.monotonic())/3600
        if remaining<=0:
            print('SESSION_CHECKPOINT_READY: preserve full ZIP and resume the same arm')
            break
        run('-m','scripts.run_b2_style_suite','--city',CITYSCAPES_ROOT,'--root',WORK,
            '--archive',ARCHIVE,'--arms',ARM,'--session-hours',min(10,remaining))
        after=json.loads((WORK/'suite_status.json').read_text())
        if after['status']=='suite_complete':break
        if after['jobs'][0]['epochs']<=before['jobs'][0]['epochs']:
            print('SESSION_CHECKPOINT_READY: insufficient safe time for another epoch; preserve full ZIP')
            break
"""
    final="""if MODE!='report':
    status=json.loads((WORK/'suite_status.json').read_text())
    if status['status']=='suite_complete':
        args=['-m','scripts.evaluate_b2_style','--root',WORK,'--arm',ARM,'--city',CITYSCAPES_ROOT]
        if ACDC_ROOT is not None:args+=['--acdc',ACDC_ROOT]
        current(*args)
    else:print('FINAL EVALUATION PENDING: preserve checkpoint and finish 20 epochs first')
"""
    baseline="""if MODE!='report' and BASELINE_INPUT is not None:
    BASE=Path('/kaggle/working/b2_baseline_v2_final_evaluation')
    if not BASE.exists():
        prior=Path(BASELINE_INPUT)
        if prior.is_file():extract_safe(prior,BASE)
        else:shutil.copytree(prior,BASE)
    args=['-m','scripts.evaluate_b2_style','--root',BASE,'--arm','baseline','--city',CITYSCAPES_ROOT]
    if ACDC_ROOT is not None:args+=['--acdc',ACDC_ROOT]
    current(*args)
    REPORT_INPUTS['baseline']=BASE
"""
    test="""if MODE!='report' and EXPORT_TEST and json.loads((WORK/'suite_status.json').read_text())['status']=='suite_complete':
    targets=[(ARM,WORK)]
    if BASELINE_INPUT is not None:targets.append(('baseline',BASE))
    for test_arm,test_root in targets:
        args=['-m','scripts.export_b2_test','--root',test_root,'--arm',test_arm,'--city',CITYSCAPES_ROOT,'--datasets',*TEST_DATASETS]
        if ACDC_ROOT is not None:args+=['--acdc',ACDC_ROOT]
        result=subprocess.run([sys.executable,'-u',*map(str,args)],cwd=TOOLS)
        if result.returncode:
            print('TEST EXPORT INCOMPLETE:',test_arm,'training/val checkpoints are preserved; read test_predictions/status.json and retry export only')
        else:print('TEST PREDICTIONS READY:',test_arm,'official test mIoU requires scoring by the dataset server')
"""
    report="""from IPython.display import display,HTML,Image,FileLink
REPORT=Path('/kaggle/working/b2_comparison_report')
inputs=dict(REPORT_INPUTS)
if (WORK/'suite_plan.json').exists():inputs[ARM]=WORK
assert inputs,'Report mode: set REPORT_INPUTS to saved full runs/report ZIPs'
args=['-m','scripts.report_b2_style','--out',REPORT]
for name,path in inputs.items():args+=['--run',f'{name}={path}']
for name,path in EVALUATION_INPUTS.items():args+=['--evaluation',f'{name}={path}']
current(*args)
def table(name,**filters):
    if not filters:display(HTML((REPORT/(name+'.html')).read_text(encoding='utf-8')));return
    import csv
    from html import escape
    with (REPORT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as handle:rows=list(csv.DictReader(handle))
    rows=[r for r in rows if all(r.get(k)==str(v) for k,v in filters.items())]
    if not rows:print('Pending measured rows for',name,filters);return
    keys=list(rows[0]);head='<tr>'+''.join('<th>'+escape(k)+'</th>' for k in keys)+'</tr>'
    body=''.join('<tr>'+''.join('<td>'+escape(str(r[k]))+'</td>' for k in keys)+'</tr>' for r in rows)
    display(HTML('<table>'+head+body+'</table>'))
def figure(name):
    path=REPORT/(name+'.png')
    if path.exists():display(Image(filename=str(path)))
    else:print('Pending measured data for',name)
"""
    parts=[('markdown',f"""# B2 {arm} Â· seed42 Â· train, independent evaluation and evidence

Four active notebooks, one arm per GPU session. Same source fit2380/dev595,
ImageNet initialization, 20 epochs and source-dev checkpoint rule. Only the style bank changes.
SHADE is adapted to B2; this does not reproduce the original paper's full recipe.

- MODE='train_eval': fresh training or exact-snapshot resume; export checkpoints and all learning curves.
- MODE='evaluate': attach THIS arm's full saved checkpoint; no training or optimizer updates.
- MODE='report': CPU-only synthesis of saved artifacts, organized like the supplied NLP notebook.

Attach Cityscapes + ACDC. Keep Private. Use Save Version â†’ Save & Run All with GPU for long jobs;
a green interactive Draft Session is a separate run and does not establish a saved background version.

Official val500/val406 are scored after freezing the source-selected checkpoint. ACDC test2000
(and optional Cityscapes test1525) has hidden labels: export native PNG predictions for the official
server. No local test mIoU is fabricated. Test predictions and final validation never select an epoch.
"""),('code',settings),('code',setup),('code',install),
        ('markdown','## A. Data and preprocessing â€” metadata checks only'),('code',check),('code',prepare),
        ('markdown','## B. Train â€” CUDA check, loss, dev curves and resumable best/last checkpoints'),('code',profile),('code',execute),
        ('markdown','## C. Independent final validation â€” freeze best, then Cityscapes500 / ACDC406'),('code',final),
        ('markdown','## C2. Optional plain B2 baseline â€” same evaluator, no retraining'),('code',baseline),
        ('markdown','## D. Official test predictions â€” hidden ground truth, server scoring pending'),('code',test),
        ('markdown','## E. Evidence for presentation â€” CPU only; existing measured artifacts'),('code',report),
        ('markdown','### E1. Dataset statistics and controlled strategy matrix'),('code',"table('dataset_statistics');table('class_balance');figure('class_balance');table('strategy_design')\n"),
        ('markdown','### E2. Training summary and learning curves â€” optimization evidence'),('code',"table('training_summary');figure('training_curves')\n"),
        ('markdown','### E3. Baseline + proposals on the same held-out images â€” missing results stay missing'),('code',"table('model_comparison');figure('heldout_comparison')\n"),
        ('markdown','### E4. Per-weather / per-class IoU, Precision, Recall, F1 and support pixels'),('code',"table('detailed_metrics');figure('accuracy_vs_miou');table('per_weather');figure('weather_comparison');figure('class_iou');table('per_class',arm=ARM,scope='official-acdc',domain='all')\n"),
        ('markdown','### E5. Confusion matrices â€” true class in rows, predictions in columns'),('code',"for name in inputs:figure(name+'_confusion')\n"),
        ('markdown','### E6. Strategy effects and paired recording confidence intervals'),('code',"table('strategy_effects');figure('strategy_effects');table('worst_images')\nprint('CI across evaluation recordings, conditional on one trained seed; not a multi-seed CI')\n"),
        ('markdown','### E7. Real qualitative examples, limitations and report ZIP'),
        ('code',"for path in sorted((REPORT/'examples').rglob('*.png')):\n    print(path.parent.name,path.stem);display(Image(filename=str(path)))\nprint((REPORT/'conclusions.txt').read_text(encoding='utf-8'))\ndisplay(FileLink(str(REPORT.with_suffix('.zip'))))\ndisplay(FileLink(str(REPORT/'report.html')))\nif ARCHIVE.exists():display(FileLink(str(ARCHIVE)))\nfor path in sorted(WORK.parent.glob(WORK.name+'*test_submission.zip')):display(FileLink(str(path)))\n")]
    cells=[]
    for i,(kind,text) in enumerate(parts):
        if kind=='code':ast.parse(text)
        cell=dict(cell_type=kind,id=f'b2-style-{i}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    out=ROOT/'notebooks'/ACTIVE_NOTEBOOKS[arm];out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python')),nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
    print(out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=list(ACTIVE_NOTEBOOKS))
    p.add_argument('--all',action='store_true')
    p.add_argument('--new-arms',action='store_true',help='Compatibility alias: now regenerates exactly all four active arms')
    args=p.parse_args()
    for arm in ([args.arm] if args.arm else ACTIVE_NOTEBOOKS):build(arm)
