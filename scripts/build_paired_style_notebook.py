"""Self-contained source snapshot for Kaggle; no main-branch clone or API keys."""
import base64
import hashlib
from pathlib import Path
import tempfile

from scripts.build_k2_workflow import _write
from scripts.run_weather_drift import source_snapshot


def build():
    with tempfile.TemporaryDirectory() as directory:
        source_snapshot(Path(directory))
        payload=(Path(directory)/'source.zip').read_bytes()
    encoded=base64.b64encode(payload).decode('ascii')
    bootstrap=(Path(__file__).resolve().parent/'kaggle_bootstrap.py').read_text(encoding='utf-8')
    setup=bootstrap+f'''
import base64, hashlib, json, os, subprocess, sys
CODE_BRANCH = 'codex/paired-style-pilot'
SOURCE_SHA256 = '{hashlib.sha256(payload).hexdigest()}'
SOURCE_BASE64 = '{encoded}'
BASE=Path('/kaggle/working')
REPO=BASE/'paired_style_code'
WORK=BASE/'paired_style_seed42'
RESUME_INPUT=None  # Full paired_style_checkpoints.zip only; review ZIP cannot resume.
CITYSCAPES_ROOT=None
REFERENCE_INPUT=None  # completed plain-B0 k2_baseline_comparison_bundle.zip
PHASE='train'  # 'diagnose' extracts banks only; 'train' also runs all five controls.
FIT_SCENES,HOLDOUT_SCENES=64,32
EPOCHS=3
IMAGE_SIZE=[256,512]
ARMS=['clean','absolute_clean','absolute_weather','shuffled_delta','paired_delta']
os.environ.update(USE_TF='0',USE_TORCH='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
source=base64.b64decode(SOURCE_BASE64)
assert hashlib.sha256(source).hexdigest()==SOURCE_SHA256
source_zip=BASE/'paired_style_source.zip';source_zip.write_bytes(source)
if not REPO.exists():extract_safe(source_zip,REPO)
else:
    with zipfile.ZipFile(source_zip) as archive:
        for name in archive.namelist():
            assert (REPO/name).is_file() and hashlib.sha256((REPO/name).read_bytes()).digest()==hashlib.sha256(archive.read(name)).digest(), 'Code changed: use a new session or original snapshot'
if RESUME_INPUT is not None and not WORK.exists():extract_safe(RESUME_INPUT,WORK)
os.chdir(REPO);sys.path.insert(0,str(REPO))
if CITYSCAPES_ROOT is None:
    matches=sorted({{p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
        if p.is_dir() and all((p.parent/n).is_dir() for n in ['leftImg8bit/train','gtFine/train','leftImg8bit/val','gtFine/val'])}})
    assert len(matches)==1,f'Set CITYSCAPES_ROOT: {{matches}}'
    CITYSCAPES_ROOT=matches[0]
if REFERENCE_INPUT is None:
    matches=sorted(Path('/kaggle/input').rglob('k2_baseline_comparison_bundle.zip'))
    assert len(matches)==1,f'Attach completed B0 comparison ZIP or set REFERENCE_INPUT: {{matches}}'
    REFERENCE_INPUT=matches[0]
print('Branch:',CODE_BRANCH,'| exact source ZIP SHA256:',SOURCE_SHA256)
print('Input:',CITYSCAPES_ROOT,'| reference:',REFERENCE_INPUT)
print('PHASE:',PHASE,'| epochs:',EPOCHS,'| arms:',ARMS)
'''
    install='''def run(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True,cwd=REPO)
run('-m','pip','install','transformers==4.57.6','numpy>=1.26,<3','Pillow>=10,<12',
    'PyYAML>=6,<7','matplotlib>=3.8,<4','safetensors>=0.4')
import torch
assert torch.cuda.is_available(),'Enable GPU before running'
print('CUDA:',torch.cuda.is_available(),'| GPU:',torch.cuda.get_device_name(0),'| torch:',torch.__version__)
run('-m','scripts.verify_paired_style','--device','cuda','--output',BASE/'paired_style_software_qa.json')
'''
    train='''from scripts.run_dg import prepare_cityscapes
from IPython.display import display,Image,FileLink
DATA=BASE/'paired_style_cityscapes'
manifest=DATA/'cityscapes_train.csv'
if not manifest.is_file():
    assert not DATA.exists(),'Preserve partial preparation; use a fresh DATA folder'
    prepare_cityscapes(CITYSCAPES_ROOT,DATA)
try:
    run('-m','scripts.run_paired_style_pilot','--reference',REFERENCE_INPUT,'--manifest',manifest,
        '--out',WORK,'--phase',PHASE,'--device','cuda','--fit-scenes',FIT_SCENES,
        '--holdout-scenes',HOLDOUT_SCENES,'--epochs',EPOCHS,'--size',*IMAGE_SIZE,'--arms',*ARMS)
finally:
    for name in ['status.json','comparison.json']:
        if (WORK/name).is_file():print((WORK/name).read_text())
    for name in ['bank_diagnostics.png','training_curves.png']:
        if (WORK/name).is_file():display(Image(filename=str(WORK/name)))
    for name in ['paired_style_review.zip','paired_style_checkpoints.zip']:
        if (WORK/name).is_file():display(FileLink(str(WORK/name)))
'''
    return _write('11_paired_style_bank_pilot.ipynb',[
        ('markdown','''# Paired style bank — source-only mechanism and decoder training pilot

**Inputs:** Cityscapes and output Version2 of `nguyenminhtoan/k2-frozen-evaluation-cityscapes-acdc`
containing `k2_baseline_comparison_bundle.zip`. Enable GPU (T4) and Internet.
Code snapshot is embedded and hashed; no GitHub login, main clone, API token or extra code upload.

Five controls: clean duplicated view, absolute clean bank, absolute K1 bank,
wrong-recording relative bank, correct-pair relative bank. Same decoder initialization,
bank size32, relative RMS0.25, optimizer/update order, CE+JSD and three epochs.
64 fit /32 held scenes from recording-disjoint Cityscapes TRAIN groups; fit severity1/3,
held severity1/3/5. No ACDC data is read. Fog is excluded without metric depth.

**Scope:** encoder frozen; style is changed in decoder skip stage1 only. This is
neither full SHADE (no encoder-stage propagation/RC) nor a val500/ACDC benchmark.
The original B0 already saw these source scenes. No quality is claimed by software QA.
Fixed final epoch; held curves are descriptive. Keep notebook private when saving outputs.

Every completed epoch saves model, optimizer, hashes, loss, mIoU by condition/severity,
seconds/VRAM, curves and two ZIPs. `paired_style_review.zip` is small and has no weights;
`paired_style_checkpoints.zip` includes model/optimizer/reference/source, excludes RGB/mask/cache.
For resume attach the latter plus the same original inputs, set RESUME_INPUT; interrupted
epochs repeat. Cache is rebuilt if missing. Original source/torch/plan must match.

Use **Save Version → Save & Run All**, check `pilot_complete` and all five rows at3/3.
Three-hour pilot limit checks between epochs; it cannot guarantee a hard limit during
cache extraction or the first epoch. Full WORK in Kaggle output also retains the cache.
'''),('code',setup),('code',install),('code',train)])


if __name__=='__main__':print(build())
