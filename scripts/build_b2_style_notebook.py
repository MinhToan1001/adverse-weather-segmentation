"""Self-contained private Kaggle notebook; only Cityscapes needs attaching."""
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def build():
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
    parts=[('markdown',intro),('code',settings),('code',setup),('code',install),
        ('markdown','## Prepare shared source split'),('code',prepare),
        ('markdown','## Check real-shape CUDA memory/gradient before training'),('code',profile),
        ('markdown','## Train and save best/last checkpoints'),('code',execute),
        ('markdown','## Download checkpoint and report'),('code',summary)]
    cells=[]
    for i,(kind,text) in enumerate(parts):
        if kind=='code':ast.parse(text)
        cell=dict(cell_type=kind,id=f'b2-style-{i}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    out=ROOT/'notebooks/12_b2_style_dg_v2.ipynb'
    out.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python')),nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
    print(out)
    return out

if __name__=='__main__':build()
