"""Export frozen predictions for official hidden-label tests; never invent test scores."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch

from scripts.evaluate_b2_style import freeze_best, find_tree
from src.data.preprocessing import ImagePreprocessor
from src.evaluation.semantic import native_logits
from src.models.registry import load_checkpoint
from src.utils.artifacts import sha256_file, write_json

COUNTS = {'acdc': dict(fog=500, night=500, rain=500, snow=500),
          'city': dict(cityscapes=1525)}
NATIVE_SIZE = {'acdc': (1920, 1080), 'city': (2048, 1024)}
CITY_LABEL_IDS = np.array([7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33], dtype=np.uint8)


def test_images(dataset, city, acdc=None, input_root='/kaggle/input'):
    if dataset == 'city':
        base = Path(city) / 'leftImg8bit/test'
        rows = [(p, 'cityscapes') for p in sorted(base.rglob('*_leftImg8bit.png'))]
    elif dataset == 'acdc':
        base = find_tree(acdc, input_root, 'rgb_anon',
                         [f'rgb_anon/{d}/test' for d in COUNTS['acdc']])
        rows = [(p, d) for d in COUNTS['acdc']
                for p in sorted((base/'rgb_anon'/d/'test').rglob('*_rgb_anon.png'))]
    else:
        raise ValueError('Unknown test dataset')
    if Counter(d for _,d in rows) != COUNTS[dataset]:
        raise ValueError(f'Incomplete official {dataset} test images: {Counter(d for _,d in rows)}')
    if len({p.name for p,_ in rows}) != len(rows):
        raise ValueError('Ambiguous test filenames')
    return rows


def export(root, arm, city, acdc=None, datasets=('acdc',), device='cuda', input_root='/kaggle/input'):
    root = Path(root).resolve()
    frozen = freeze_best(root, arm)  # Freeze before discovering or opening any test image.
    out = root/'test_predictions'; out.mkdir(exist_ok=True)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets)-set(COUNTS):
        raise ValueError('Choose distinct declared test datasets')
    identity = dict(arm=arm, frozen=frozen,
                    protocol='official_hidden_test_predictions_v1', tta=False, dtype='float32')
    marker = out/'identity.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Preserve the original test checkpoint/datasets/inference identity')
    write_json(marker, identity)
    previous=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
    state = dict(status='exporting', scores=None, datasets=previous.get('datasets',{}),
                 note='Ground truth is withheld. Submit predictions to the official server for test mIoU.')
    write_json(out/'status.json', state)
    model = None
    try:
        for dataset in datasets:
            rows = test_images(dataset, city, acdc, input_root)
            folder = out/dataset; folder.mkdir(exist_ok=True)
            manifest = dict(images=[dict(image=str(p),domain=d) for p,d in rows], frozen=frozen)
            manifest_file = folder/'manifest.json'
            if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
                raise ValueError('Official test image identities changed')
            write_json(manifest_file, manifest)
            cache_file = folder/'prediction_hashes.json'
            hashes = json.loads(cache_file.read_text()) if cache_file.exists() else {}
            if set(hashes) - {prediction_name(dataset,p,d) for p,d in rows}:
                raise ValueError('Unexpected prediction cache members')
            if model is None:
                model = load_checkpoint(root/'jobs'/arm/'run/best').to(device).float().eval()
                if model.config.num_labels != 19: raise ValueError('Require 19 classes')
            prep = ImagePreprocessor(frozen['image_size'])
            with torch.inference_mode():
                for i,(path,domain) in enumerate(rows):
                    name = prediction_name(dataset,path,domain)
                    dest = folder/name
                    if name in hashes:
                        if not dest.is_file() or sha256_file(dest) != hashes[name]:
                            raise ValueError('Prediction cache changed: '+name)
                        continue
                    with Image.open(path) as source:
                        image = source.convert('RGB')
                    if image.size != NATIVE_SIZE[dataset]:
                        raise ValueError('Official test image dimensions differ: '+str(path))
                    pixels = prep.to_tensor(prep.fit_image(image)).unsqueeze(0).to(device)
                    result = model(pixel_values=pixels)
                    logits = native_logits(result,0,pixels.shape[-2:],prep.fit_box(image.size),
                                           image.size[::-1],'segformer')
                    if not torch.isfinite(logits).all(): raise ValueError('Non-finite test logits')
                    labels = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
                    if dataset == 'city': labels = CITY_LABEL_IDS[labels]
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    temp = dest.with_suffix('.tmp')
                    Image.fromarray(labels).save(temp,format='PNG');temp.replace(dest)
                    hashes[name] = sha256_file(dest)
                    if (i+1)%50 == 0:
                        write_json(cache_file,hashes)
                        print(f'TEST PREDICTIONS {arm} {dataset}: {i+1}/{len(rows)}',flush=True)
            write_json(cache_file,hashes)
            archive = root.parent/f'{root.name}_{dataset}_test_submission.zip'
            temporary = archive.with_suffix('.partial.zip')
            with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
                for name in sorted(hashes): z.write(folder/name,name)
            temporary.replace(archive)
            if dataset == 'acdc' and archive.stat().st_size > 100_000_000:
                raise ValueError('ACDC semantic submission exceeds the published 100 MB limit')
            state['datasets'][dataset] = dict(status='predictions_complete_scores_pending_server',
                n_images=len(rows),archive=str(archive),archive_sha256=sha256_file(archive),
                label_encoding='trainIds' if dataset=='acdc' else 'labelIds',miou=None)
            write_json(out/'status.json',state)
        state['status']='predictions_complete_scores_pending_server'
    except Exception as error:
        state.update(status='export_incomplete',error=str(error))
        raise
    finally:
        write_json(out/'status.json',state)
        if model is not None: del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return state


def prediction_name(dataset,path,domain):
    suffix = '_rgb_anon.png' if dataset=='acdc' else '_leftImg8bit.png'
    stem = path.name.removesuffix(suffix)
    return f'labelTrainIds/{domain}/{stem}_prediction.png' if dataset=='acdc' else f'{stem}_prediction.png'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--arm',required=True)
    p.add_argument('--city',required=True);p.add_argument('--acdc')
    p.add_argument('--datasets',nargs='+',choices=list(COUNTS),default=['acdc'])
    p.add_argument('--device',default='cuda',choices=['cuda','cpu']);p.add_argument('--input-root',default='/kaggle/input')
    a=p.parse_args()
    print(json.dumps(export(a.root,a.arm,a.city,a.acdc,a.datasets,a.device,a.input_root)),flush=True)
