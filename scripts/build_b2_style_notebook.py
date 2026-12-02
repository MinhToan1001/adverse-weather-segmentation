"""Self-contained private style notebooks, with optional frozen final evaluation."""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]

NEW_ARMS = {'paired_delta': 13, 'shuffled_delta': 14, 'absolute_weather': 15}


def build(arm='shade_b2', final_evaluation=False):
    if arm not in ('shade_b2', *NEW_ARMS):
        raise ValueError('Unknown style arm')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in ('src','scripts','configs','tests'):
            for p in sorted((ROOT/folder).rglob('*')):
                if p.is_file() and p.suffix in ('.py','.yaml','.yml','.csv','.json'):
                    z.write(p,p.relative_to(ROOT).as_posix())
        for name in ('requirements.txt','pyproject.toml','THIRD_PARTY_NOTICES.md','third_party/transformers/LICENSE'):
            z.write(ROOT/name,name)
    payload=base64.b64encode(buffer.getvalue()).decode()
    settings="""from pathlib import Path
ARM='shade_b2'  # First run. Separate notebook/session for paired_delta, shuffled_delta, absolute_weather.
CITYSCAPES_ROOT=None
RESUME_INPUT=None  # Path to this SAME arm's full checkpoint ZIP/folder, to continue.
"""
    settings=settings.replace("ARM='shade_b2'",f'ARM={arm!r}')
    if final_evaluation:
        settings += "ACDC_ROOT=None  # Auto-find RGB and GT val trees in the attached ACDC dataset.\n"
    setup=(ROOT/'scripts/kaggle_bootstrap.py').read_text(encoding='utf-8')+f'''
import base64,hashlib,io,json,os,sys,subprocess,time
PAYLOAD={payload!r}
REPO=Path('/kaggle/working/b2_style_code')
WORK=Path('/kaggle/working')/f'b2_style_{{ARM}}_seed42'
ARCHIVE=WORK.with_suffix('.zip')
STARTED=time.monotonic()
if not REPO.exists():
    if RESUME_INPUT is None:
        extract_safe(io.BytesIO(base64.b64decode(PAYLOAD)),REPO)
    else:
        prior=Path(RESUME_INPUT)
        assert not WORK.exists(),'Preserve existing results; use a new session'
        if prior.is_file():extract_safe(prior,WORK)
        else:shutil.copytree(prior,WORK)
        plan=json.loads((WORK/'suite_plan.json').read_text())
        assert plan['protocol']=='b2_style_groupdev_v1' and plan['arms']==[ARM]
        copy_source(WORK/'source.zip',REPO)
        assert all(hashlib.sha256((REPO/n).read_bytes()).hexdigest()==h for n,h in plan['source_hashes'].items())
        CITYSCAPES_ROOT=Path(plan['city_root'])
if CITYSCAPES_ROOT is None:
    found=sorted({{p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
        if (p/'train').is_dir() and (p.parent/'gtFine/train').is_dir()}})
    assert len(found)==1,f'Set CITYSCAPES_ROOT: {{found}}'
    CITYSCAPES_ROOT=found[0]
os.chdir(REPO);sys.path.insert(0,str(REPO))
os.environ.update(USE_TF='0',USE_TORCH='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def run(*args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True,cwd=REPO)
print('ARM:',ARM,'Cityscapes:',CITYSCAPES_ROOT,'Output:',WORK)
'''
    install="""run('-m','pip','install','transformers==4.57.6','numpy>=1.26,<3','Pillow==11.3.0',
    'PyYAML>=6,<7','matplotlib>=3.8,<4','safetensors>=0.4')
import torch
assert torch.cuda.is_available(),'Enable GPU'
print('CUDA:',torch.cuda.get_device_name(0),'Torch:',torch.__version__)
"""
    prepare="""run('-m','scripts.run_b2_style_suite','--city',CITYSCAPES_ROOT,'--root',WORK,
    '--archive',ARCHIVE,'--arms',ARM,'--prepare-only')
print((WORK/'shared/data/split.json').read_text())
print('INPUT CHECK PASS: fit2380/dev595, ImageNet B2, CE,20 epochs, fixed source-dev selection')
"""
    profile="""run('-m','scripts.profile_b2_style','--config',WORK/'jobs'/ARM/'train.yaml','--output',WORK/'cuda_preflight.json')
print((WORK/'cuda_preflight.json').read_text())
"""
    execute="""remaining=10-(time.monotonic()-STARTED)/3600
assert remaining>0,'Preserve checkpoint ZIP and resume in a fresh session'
run('-m','scripts.run_b2_style_suite','--city',CITYSCAPES_ROOT,'--root',WORK,
    '--archive',ARCHIVE,'--arms',ARM,'--session-hours',remaining)
"""
    summary="""from IPython.display import FileLink,Image,display
print((WORK/'suite_status.json').read_text())
display(FileLink(str(ARCHIVE)));display(FileLink(str(WORK.parent/(WORK.name+'_report.zip'))))
if (WORK/'learning_curves.png').exists():display(Image(filename=str(WORK/'learning_curves.png')))
"""
    if final_evaluation:
        execute="""# Keep the 20-epoch recipe; allow a second safe runner invocation in this session.
# Kaggle CPU/GPU sessions allow 12h; reserve 1h for final evaluation and export.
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
        check="""# Metadata only: fail early for missing inputs, without decoding target pixels.
args=['-m','scripts.evaluate_b2_style','--city',CITYSCAPES_ROOT,'--check-inputs']
if ACDC_ROOT is not None:args += ['--acdc',ACDC_ROOT]
run(*args)
"""
        final="""status=json.loads((WORK/'suite_status.json').read_text())
if status['status']=='suite_complete':
    args=['-m','scripts.evaluate_b2_style','--root',WORK,'--arm',ARM,'--city',CITYSCAPES_ROOT]
    if ACDC_ROOT is not None:args += ['--acdc',ACDC_ROOT]
    run(*args)
else:
    print('FINAL EVALUATION PENDING: preserve the full checkpoint ZIP and resume this same arm to 20 epochs.')
"""
        summary += """if (WORK/'evaluation/evaluation_status.json').exists():
    print((WORK/'evaluation/evaluation_status.json').read_text())
    print((WORK/'evaluation/summary.csv').read_text())
    display(FileLink(str(WORK.parent/(WORK.name+'_evaluation.zip'))))
    display(Image(filename=str(WORK/'evaluation/evaluation_scores.png')))
"""
    intro=('''# SHADE adapted to SegFormer-B2 · seed42

First paper-inspired control for the paired-style project. Shared DG-v2 fit2380/dev595,
ImageNet initialization, CE, batch2×accum4,20epochs and source-dev checkpoint selection.
Only attach **Cityscapes** and enable GPU/Internet. Keep Private. ACDC is not read.

This is an **adaptation**, not the original ResNet/synthetic-to-real paper reproduction:
stage1 LayerNorm injection, valid-pixel statistics, fixed ImageNet bank, matched RMS0.25,
Dirichlet mixtures, SC0.1 and RC0.005. Base RGB augmentation/pairing comes from v2.
Other arms use the same pipeline and replace only the bank. No arm learns from another.

Full resume checkpoints and a small report ZIP are exported after every committed epoch.
Near the10-hour window it stops safely; resume this same arm from its full ZIP.
Save Version → Save & Run All starts a background run; a closed browser will not stop it.
''')
    if final_evaluation:
        intro=intro.replace('# SHADE adapted to SegFormer-B2 · seed42',f'# B2 {arm} · train and final evaluation · seed42')
        intro=intro.replace('First paper-inspired control for the paired-style project.',
                            'Independent bank intervention for the paired-style project.')
        intro=intro.replace('Only attach **Cityscapes** and enable GPU/Internet. Keep Private. ACDC is not read.',
                            'Attach **Cityscapes + ACDC** and enable GPU/Internet. Keep Private. '
                            'ACDC pixels are read only after all 20 epochs and source-dev checkpoint selection.')
        intro=intro.replace('Near the10-hour window it stops safely; resume this same arm from its full ZIP.',
                            'A safe runner stop automatically continues from the committed epoch while time remains; '
                            'the training deadline is 11h from setup, leaving 1h for final evaluation/export in the 12h Kaggle session. '
                            'If insufficient time remains, preserve the full ZIP and resume the same arm.')
        intro += ('\nAfter training: freeze best weights, evaluate **Cityscapes official val500 + ACDC val406** '
                  '(fog100/night106/rain100/snow100), FP32/native masks/no TTA. '
                  'Export overall/per-weather/per-class metrics, plots and prediction panels automatically. '
                  'The source training recipe is unchanged; 1 hour of the session budget is reserved for final evaluation/export.\n')
    parts=[('markdown',intro),('code',settings),('code',setup),('code',install),
        ('markdown','## Prepare shared source split'),('code',prepare),
        ('markdown','## Check real-shape CUDA memory/gradient before training'),('code',profile),
        ('markdown','## Train and save best/last checkpoints'),('code',execute),
        ('markdown','## Download checkpoint and report'),('code',summary)]
    if final_evaluation:
        parts[4:4]=[('markdown','## Check attached evaluation inputs (paths and counts only)'),('code',check)]
        parts[-2:-2]=[('markdown','## Freeze best and evaluate official val splits automatically'),('code',final)]
    cells=[]
    for i,(kind,text) in enumerate(parts):
        if kind=='code':ast.parse(text)
        cell=dict(cell_type=kind,id=f'b2-style-{i}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    name=f'{NEW_ARMS[arm]:02d}_b2_{arm}_train_eval.ipynb' if final_evaluation else '12_b2_style_dg_v2.ipynb'
    out=ROOT/'notebooks'/name
    out.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python')),nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
    print(out)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-arms',action='store_true')
    args=parser.parse_args()
    if args.new_arms:
        for arm in NEW_ARMS:build(arm,final_evaluation=True)
    else:build()
