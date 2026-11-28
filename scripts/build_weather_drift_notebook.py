"""Build an isolated Kaggle pilot, with diagnosis as the default action."""
from pathlib import Path

from scripts.build_k2_workflow import _write


def build():
    setup = (Path(__file__).resolve().parents[1]/'scripts/kaggle_bootstrap.py').read_text(encoding='utf-8') + '''
from pathlib import Path
import os, sys, subprocess, json, shutil
GIT_REF = 'codex/weather-drift-pilot'
PHASE = 'diagnose'  # Inspect diagnosis first. Then use 'controls' with the SAME settings/workspace.
REFERENCE_INPUT = None  # Completed k2_baseline_comparison_bundle.zip (plain B0), not B2/K2/ACDC-adapted.
RESUME_INPUT = None  # Full previous WORK folder from Kaggle output; the review ZIP cannot resume.
CITYSCAPES_ROOT = None
SEED = 42
FIT_SCENES, HOLDOUT_SCENES = 64, 32
IMAGE_SIZE = [256, 512]
RANK = 8
EPOCHS = 3  # Pilot fixed horizon; this is NOT a full training recipe.
ARMS = ['clean','aug','film','free','random','shuffled','paired','paired_global_gate','paired_gated']
BASE = Path('/kaggle/working')
REPO = BASE / 'weather_drift_code'
WORK = BASE / f'weather_drift_pilot_seed{SEED}'
os.environ.update(USE_TF='0', USE_TORCH='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8')
if RESUME_INPUT is not None:
    previous = Path(RESUME_INPUT)
    assert previous.is_dir() and (previous/'pilot_plan.json').is_file(), 'Select the full previous pilot WORK folder'
    if not WORK.exists(): shutil.copytree(previous,WORK)
    if not REPO.exists(): copy_source(WORK/'source.zip',REPO)
elif not REPO.exists():
    subprocess.run(['git','clone','--depth','1','--single-branch','--branch',GIT_REF,
                    'https://github.com/MinhToan1001/adverse-weather-segmentation.git',str(REPO)],check=True)
else:
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    assert branch == GIT_REF, f'Existing code is on {branch}; use the original pilot source snapshot'
os.chdir(REPO)
sys.path.insert(0,str(REPO))
if CITYSCAPES_ROOT is None:
    found = sorted({p.parent for p in Path('/kaggle/input').rglob('leftImg8bit')
        if p.is_dir() and all((p.parent/n).is_dir() for n in
           ['leftImg8bit/train','gtFine/train','leftImg8bit/val','gtFine/val'])})
    assert len(found)==1, f'Set CITYSCAPES_ROOT: {found}'
    CITYSCAPES_ROOT = found[0]
if REFERENCE_INPUT is None:
    found = sorted(Path('/kaggle/input').rglob('k2_baseline_comparison_bundle.zip'))
    assert len(found)==1, f'Attach completed B0 baseline comparison ZIP or set REFERENCE_INPUT: {found}'
    REFERENCE_INPUT = found[0]
code_origin = (subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
               if (REPO/'.git').is_dir() else 'restored immutable source.zip; runner checks all source hashes')
print('Code:',code_origin)
print('Phase:',PHASE,'| reference:',REFERENCE_INPUT,'| Cityscapes:',CITYSCAPES_ROOT)
print('No ACDC access. No B2/DeepLab training. Decoder-side frozen-encoder pilot only.')
'''
    install = '''def run(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True,cwd=REPO)
run('-m','pip','install','transformers==4.57.6','numpy>=1.26,<3','Pillow>=10,<12',
    'PyYAML>=6,<7','matplotlib>=3.8,<4','safetensors>=0.4')
import torch
assert torch.cuda.is_available(), 'Enable a GPU accelerator'
print(torch.__version__, torch.cuda.get_device_name(0))
run('-m','scripts.verify_weather_drift','--device','cuda','--output',BASE/'weather_drift_software_qa.json')
'''
    pilot = '''from scripts.run_dg import prepare_cityscapes
from IPython.display import display, FileLink, Image as NotebookImage
DATA = BASE / 'weather_drift_source_data'
manifest = DATA / 'cityscapes_train.csv'
if not manifest.is_file():
    assert not DATA.exists(), 'Preserve partial data; choose a fresh DATA folder'
    prepare_cityscapes(CITYSCAPES_ROOT, DATA)
try:
    run('-m','scripts.run_weather_drift','--reference',REFERENCE_INPUT,'--manifest',manifest,
        '--out',WORK,'--phase',PHASE,'--device','cuda','--seed',SEED,
        '--fit-scenes',FIT_SCENES,'--holdout-scenes',HOLDOUT_SCENES,
        '--size',*IMAGE_SIZE,'--rank',RANK,'--epochs',EPOCHS,'--arms',*ARMS)
finally:
    for name in ['status.json','comparison.json']:
        if (WORK/name).is_file(): print((WORK/name).read_text())
    for name in ['basis_transfer.png','control_comparison.png']:
        if (WORK/name).is_file(): display(NotebookImage(filename=str(WORK/name)))
    if (WORK/'weather_drift_review.zip').is_file():
        display(FileLink(str(WORK/'weather_drift_review.zip')))
'''
    return _write('09_weather_drift_pilot.ipynb', [
        ('markdown', '''# Weather-drift pilot: source-only mechanism study

Attach **Cityscapes** and the **completed plain-B0 baseline comparison bundle**.
ACDC is not used. Enable GPU + Internet. Default `PHASE='diagnose'` estimates
feature-drift bases; it does not train any adapter. Read `basis_transfer.png`
and `diagnosis.json` before spending time on the controls.

Within the SAME session/workspace, change only PHASE to `controls` and run the
last cell again. The plan, source, reference checkpoint, rank, scenes, seeds and
horizon must match. Each committed epoch can resume by rerunning the last cell.
Save Version -> Save & Run All persists the chosen phase; inspect status.json.

Scope: fixed encoder, decoder-side adapters at stages 1/2, reduced 256x512
resolution, group-disjoint subsets of Cityscapes TRAIN. The held groups were
already seen by the original source B0; they are only held from basis/adapter
fitting. These scores are NOT Cityscapes val500/ACDC benchmark results.

Nine controls isolate K1, FiLM, fixed/learnable basis, correct pairing and a
spatial gate. Random/shuffled/paired share rank and trainable parameter count.
Free adds trainable basis parameters; gated adds gate parameters. The global
and spatial gates have identical parameter counts. All arms report
the actual counts. Decoder weights learn in all arms; BN buffers and dropout
stay frozen. No EMA/K3/K4 or official MIC/REIN reproduction is claimed.

K1 uses night/rain/snow appearance approximations, severity presets 1/3/5. Fog is
excluded without metric depth. Cross-generator and real-weather validation are
later gates, not established by this notebook. A small review ZIP excludes
features, masks, weights and optimizer state. Keep the WORK folder/Kaggle output
for resume; the review ZIP alone cannot resume.
'''), ('code', setup), ('code', install), ('code', pilot)])


if __name__ == '__main__':
    print(build())
