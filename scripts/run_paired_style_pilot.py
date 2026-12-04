"""Source-only bank diagnosis and matched decoder training, NOT full SHADE.

Reuses the audited B0 loader, aligned K1 scenes, feature cache and immutable
epoch checkpoints. No ACDC input, encoder training or paper-reproduction claim.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts.run_weather_drift import (load_reference, source_snapshot, dataset_identity,
    cache_scenes, read_features, commit_epoch, restore_epoch)
from src.research.weather_pairs import PairedWeatherScenes, read_source, scene_key, local_seed
from src.research.paired_style import (ARMS, BANKS, StyleDecoderPilot, moments,
    candidate_codes, farthest_indices, transport, js_consistency)
from src.evaluation.metrics import confusion_matrix, scores
from src.utils.artifacts import sha256_file, write_json


PROTOCOL = 'paired_style_decoder_pilot_v1'
SCOPE = ('Source-only mechanism pilot; frozen source-trained B0 encoder; style changes '
         'decoder skip stage1 only. No encoder-stage propagation or SHADE RC. '
         'Held recording groups were seen by the original B0 but not by bank/head fitting. '
         'Not Cityscapes val500/ACDC, not official SHADE reproduction.')


def split_groups(rows, fit_count, held_count, seed):
    if min(fit_count, held_count) < 2:
        raise ValueError('Each subset needs at least two scenes/recording groups')
    # read_source checks the complete manifest before accessing any image.
    if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in rows):
        raise ValueError('Cityscapes train only')
    if len({Path(r['image']).name for r in rows}) != len(rows):
        raise ValueError('Duplicate scene')
    groups = sorted({scene_key(r) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(groups)
    for n in range(2, len(groups)-1):
        held_groups = set(groups[:n])
        held = [r for r in rows if scene_key(r) in held_groups]
        fit = [r for r in rows if scene_key(r) not in held_groups]
        if len(fit) >= fit_count and len(held) >= held_count:
            break
    else:
        raise ValueError('Need enough scenes in >=4 disjoint recording groups')
    selected = []
    for subset, count in ((fit, fit_count), (held, held_count)):
        subset = sorted(subset, key=lambda r: r['image'])
        rng.shuffle(subset)
        chosen = subset[:count]
        if len({scene_key(r) for r in chosen}) == 1:
            chosen[-1] = next(r for r in subset if scene_key(r) != scene_key(chosen[0]))
        selected.append(chosen)
    return selected


def read_statistics(entries, stage):
    result = []
    for entry in entries:
        tensors = load_file(entry['path'])
        labels = tensors['labels']
        valid = labels[labels != 255]
        histogram = torch.bincount(valid, minlength=19).float()/len(valid)
        result.append(dict(image=entry['image'], group=entry['group'], weather=entry['weather'],
            clean_stats=moments(tensors[f'clean.{stage}'], labels),
            weather_stats=torch.stack([moments(tensors[f'weather{j}.{stage}'], labels)
                                       for j in range(len(entry['weather']))]), histogram=histogram))
    return result


def probe(fit_codes, held_codes, fit_records, held_records, fit_metadata, held_metadata):
    """Ridge probes fit ONLY on fit recordings; repeated views never cross split."""
    def targets(records, metadata):
        lookup = {r['image']: r for r in records}
        histogram = torch.stack([lookup[m['image']]['histogram'] for m in metadata])
        classes = ('night', 'rain', 'snow')
        condition = torch.tensor([classes.index(m['condition']) for m in metadata])
        severity = torch.tensor([m['severity']/5 for m in metadata])[:, None]
        return torch.cat((histogram, F.one_hot(condition, 3), severity), 1).double(), condition
    y, _ = targets(fit_records, fit_metadata)
    target, conditions = targets(held_records, held_metadata)
    x, z = fit_codes.double(), held_codes.double()
    mean, std = x.mean(0), x.std(0, correction=0).clamp_min(1e-6)
    x, z = (x-mean)/std, (z-mean)/std
    x = torch.cat((x, torch.ones(len(x), 1)), 1)
    z = torch.cat((z, torch.ones(len(z), 1)), 1)
    penalty = torch.eye(x.shape[1], dtype=torch.float64)
    penalty[-1, -1] = 0
    predicted = z @ torch.linalg.solve(x.T@x + penalty, x.T@y)
    error = (predicted[:, :19]-target[:, :19]).square().mean()
    constant = (target[:, :19]-y[:, :19].mean(0)).square().mean()
    subsets = {}
    seen = {m['severity'] for m in fit_metadata}
    for name, indices in [('all', list(range(len(held_metadata)))),
                          ('unseen_severity', [i for i,m in enumerate(held_metadata) if m['severity'] not in seen])]:
        if not indices:
            continue
        subsets[name] = dict(n_views=len(indices),
            weather_accuracy=float((predicted[indices, 19:22].argmax(1)==conditions[indices]).float().mean()),
            severity_rmse=float((predicted[indices, 22]-target[indices, 22]).square().mean().sqrt()))
    return dict(content_histogram_rmse=float(error.sqrt()),
                content_histogram_r2=float(1-error/constant) if constant > 0 else None,
                held_recordings=len({r['group'] for r in held_records}), subsets=subsets,
                interpretation='Descriptive probes, not proof of content disentanglement or real-weather transfer')


def build_banks(fit, held, stage, bank_size, seed, out):
    fit_records, held_records = read_statistics(fit, stage), read_statistics(held, stage)
    banks, selected, diagnostics = {}, {}, {}
    for arm in BANKS:
        candidates, metadata = candidate_codes(fit_records, arm)
        test_codes, test_metadata = candidate_codes(held_records, arm)
        indices = farthest_indices(candidates, bank_size, seed)
        banks[arm] = candidates[indices].contiguous()
        selected[arm] = [metadata[i] for i in indices.tolist()]
        diagnostics[arm] = dict(candidate_count=len(candidates), bank_size=len(indices),
            probes=probe(candidates, test_codes, fit_records, held_records, metadata, test_metadata))
    path = out/'banks.safetensors'
    if path.exists():
        old = load_file(str(path))
        if set(old) != set(banks) or any(not torch.equal(old[k], v) for k,v in banks.items()):
            raise ValueError('Rebuilt bank differs; preserve run and use its original environment/cache')
    else:
        save_file(banks, str(path))
    write_json(out/'bank_members.json', selected)
    write_json(out/'diagnosis.json', dict(protocol=PROTOCOL, scope=SCOPE, arms=diagnostics,
        fit_groups=sorted({r['group'] for r in fit_records}), held_groups=sorted({r['group'] for r in held_records}),
        bank_fit_uses_holdout=False, note='All bank codes and FPS normalization use fit scenes only'))
    return banks


def ce(logits, labels):
    return F.cross_entropy(F.interpolate(logits.float(), labels.shape[-2:],
                           mode='bilinear', align_corners=False), labels, ignore_index=255)


@torch.no_grad()
def evaluate(model, entries, device, confusions_path=None):
    model.eval()
    matrices, individual = {}, {}
    for entry in entries:
        tensors = load_file(entry['path'])
        labels = tensors['labels'].to(device)
        for view, condition in [('clean', 'clean')] + [
                (f'weather{j}', f'{m["condition"]}/severity{m["severity"]}') for j,m in enumerate(entry['weather'])]:
            prediction = F.interpolate(model(read_features(tensors, view, device)), labels.shape,
                                       mode='bilinear', align_corners=False).argmax(1)[0]
            cm = confusion_matrix(prediction, labels).cpu()
            matrices[condition] = matrices.get(condition, torch.zeros_like(cm)) + cm
            individual[f'{entry["image"]}/{condition}'] = cm.numpy()
    matrices['all_weather'] = sum((v for k,v in matrices.items() if k != 'clean'),
                                  torch.zeros(19, 19, dtype=torch.int64))
    if confusions_path:
        import numpy as np
        np.savez_compressed(confusions_path, **individual)
    return {key: scores(value) for key,value in matrices.items()}


def decoder_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_epoch(model, entries, bank, arm, optimizer, device, epoch, settings):
    model.eval()  # Decoder weights learn; BN buffers and dropout fixed for ALL arms.
    tasks = [(i,j) for i,e in enumerate(entries) for j in range(len(e['weather']))]
    generator = torch.Generator().manual_seed(local_seed(settings['seed'], epoch, 'style-training'))
    order = torch.randperm(len(tasks), generator=generator).tolist()
    bank_indices = torch.randint(settings['bank_size'], (len(tasks),), generator=generator).tolist()
    totals = dict(ce_clean=0., ce_style=0., consistency=0., objective=0., relative_rms=0.)
    for index in order:
        i, _ = tasks[index]
        tensors = load_file(entries[i]['path'])
        labels = tensors['labels'][None].to(device)
        features = read_features(tensors, 'clean', device)
        changed = list(features)
        stage = settings['stage']
        if arm != 'clean':
            changed[stage] = transport(features[stage][0], bank[bank_indices[index]], labels[0],
                relative=arm.endswith('delta'), strength=settings['strength'])[None]
        valid = F.interpolate((labels != 255)[:, None].float(), features[stage].shape[-2:], mode='nearest').bool()
        difference = (changed[stage]-features[stage]).expand_as(features[stage])
        location = valid.expand_as(difference)
        rms = (difference[location].square().mean()/features[stage][location].square().mean().clamp_min(1e-12)).sqrt()
        optimizer.zero_grad(set_to_none=True)
        first, second = model(features), model(tuple(changed))
        clean_loss, styled_loss = ce(first, labels), ce(second, labels)
        consistency = js_consistency(first, second, labels)
        objective = .5*(clean_loss+styled_loss) + settings['consistency_weight']*consistency
        if not torch.isfinite(objective):
            raise ValueError('Nonfinite pilot loss')
        objective.backward()
        optimizer.step()
        for key,value in dict(ce_clean=clean_loss, ce_style=styled_loss, consistency=consistency,
                              objective=objective, relative_rms=rms).items():
            totals[key] += float(value.detach())
    return dict({k: v/len(tasks) for k,v in totals.items()}, optimizer_updates=len(tasks))


def export(out):
    # Local/private Kaggle outputs only. Never include Cityscapes RGB/mask/cache in ZIPs.
    for filename, full in [('paired_style_review.zip', False), ('paired_style_checkpoints.zip', True)]:
        temporary = out/(filename+'.tmp')
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob('*')):
                if not path.is_file() or path.relative_to(out).parts[0] == 'cache':
                    continue
                relative = path.relative_to(out)
                report = path.suffix in ('.json', '.csv', '.png', '.npz')
                checkpoint = full and (path.suffix in ('.safetensors', '.pt') or path.name == 'source.zip')
                if report or checkpoint:
                    archive.write(path, relative.as_posix())
        temporary.replace(out/filename)


def reports(out, settings, plan_hash):
    histories, comparisons = {}, []
    for arm in settings['arms']:
        directory = out/'controls'/arm
        marker = directory/'last.json'
        if not marker.exists():
            continue
        seal = json.loads(marker.read_text())
        if seal['plan_sha256'] != plan_hash:
            raise ValueError('Unmatched pilot plan')
        history = [json.loads((directory/f'epoch{i:03d}/record.json').read_text()) for i in range(1, seal['epoch']+1)]
        histories[arm] = history
        final = history[-1]
        comparisons.append(dict(arm=arm, completed_epochs=seal['epoch'],
            complete=seal['epoch']==settings['epochs'], clean_miou_pct=100*final['scores']['clean']['miou'],
            weather_miou_pct=100*final['scores']['all_weather']['miou'],
            trainable_parameters=json.loads((directory/'initial.json').read_text())['trainable_parameters']))
    if comparisons:
        with (out/'comparison.csv').open('w', newline='', encoding='utf-8') as handle:
            writer=csv.DictWriter(handle, fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
        initial = [json.loads((out/'controls'/r['arm']/'initial.json').read_text()) for r in comparisons]
        if len({(r['decoder_sha256'], r['trainable_parameters']) for r in initial}) != 1:
            raise ValueError('Unmatched initialization or trainable budget')
    write_json(out/'comparison.json', dict(protocol=PROTOCOL, scope=SCOPE, seed=settings['seed'],
        rows=comparisons, complete=len(comparisons)==len(settings['arms']) and all(r['complete'] for r in comparisons),
        selection='Fixed final epoch; held-group curves descriptive, no checkpoint selection',
        note='A decoder bank pilot, NOT the paper-baseline/proposed benchmark table'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15,4))
    for arm, history in histories.items():
        epochs=[r['epoch'] for r in history]
        axes[0].plot(epochs,[r['train']['objective'] for r in history],label=arm)
        for ax,key in zip(axes[1:], ('clean','all_weather')):
            ax.plot(epochs,[100*r['scores'][key]['miou'] for r in history],label=arm)
    for ax,title in zip(axes, ('Training objective','Held source clean mIoU (%)','Held source K1 mIoU (%)')):
        ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2)
    if histories: axes[0].legend(fontsize=7)
    fig.suptitle('Frozen encoder / decoder-skip bank pilot — not ACDC or full SHADE',fontsize=10)
    fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=150);plt.close(fig)
    diagnostic = json.loads((out/'diagnosis.json').read_text())['arms']
    fig, axes = plt.subplots(1, 2, figsize=(11,4))
    for ax, key, title in [(axes[0], 'content_histogram_rmse', 'Semantic histogram probe RMSE'),
                            (axes[1], 'weather_accuracy', 'K1 weather probe accuracy')]:
        values=[r['probes'][key] if key != 'weather_accuracy' else r['probes']['subsets']['all'][key]
                for r in diagnostic.values()]
        ax.bar(list(diagnostic),values);ax.set_title(title);ax.tick_params(axis='x',labelrotation=25,labelsize=8)
    fig.suptitle('Descriptive source probes; neither panel alone proves disentanglement',fontsize=10)
    fig.tight_layout();fig.savefig(out/'bank_diagnostics.png',dpi=150);plt.close(fig)


def train_controls(reference, fit, held, banks, out, settings, plan_hash, device, deadline):
    model_digest = None
    for arm in settings['arms']:
        directory = out/'controls'/arm
        directory.mkdir(parents=True, exist_ok=True)
        model = StyleDecoderPilot(reference.decode_head).to(device).eval()
        initial = dict(decoder_sha256=decoder_digest(model),
            trainable_parameters=sum(p.numel() for p in model.parameters()), plan_sha256=plan_hash)
        if model_digest is not None and initial['decoder_sha256'] != model_digest:
            raise ValueError('Unmatched decoder initialization')
        model_digest=initial['decoder_sha256']
        write_json(directory/'initial.json', initial)
        optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
        completed=restore_epoch(model,optimizer,directory,plan_hash,device)
        durations=[]
        for epoch in range(completed+1,settings['epochs']+1):
            if time.monotonic()+max(durations,default=0) >= deadline:
                return False
            started=time.monotonic()
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            train=train_epoch(model,fit,banks.get(arm),arm,optimizer,device,epoch,settings)
            values=evaluate(model,held,device,directory/'per_image_confusions.npz')
            record=dict(epoch=epoch,train=train,scores=values,seconds=time.monotonic()-started,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
            commit_epoch(model,optimizer,directory,epoch,record,plan_hash)
            durations.append(record['seconds'])
            reports(out,settings,plan_hash)
            export(out)
            print(f'[pilot] {arm} epoch {epoch}/{settings["epochs"]} clean={values["clean"]["miou"]:.4f} weather={values["all_weather"]["miou"]:.4f}',flush=True)
    return True


def run(args):
    if (min(args.fit_scenes,args.holdout_scenes,args.epochs,args.bank_size)<2 or args.stage not in range(4)
            or min(args.size)<32 or not 0<args.strength<=1 or args.lr<=0 or args.weight_decay<0
            or args.consistency_weight<0 or not 0<args.session_hours<=10):
        raise ValueError('Invalid pilot settings')
    if not args.arms or len(set(args.arms))!=len(args.arms) or any(a not in ARMS for a in args.arms):
        raise ValueError('Choose distinct pilot arms')
    torch.set_num_threads(2)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise ValueError('Enable CUDA')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    rows=read_source(args.manifest)
    reference,identity=load_reference(args.reference,out/'reference')
    if sorted(Path(r['image']).name for r in rows)!=identity['source_train_images']:
        raise ValueError('Source manifest differs from completed source B0')
    fit_rows,held_rows=split_groups(rows,args.fit_scenes,args.holdout_scenes,args.seed)
    keys=('seed','fit_scenes','holdout_scenes','size','stage','bank_size','strength','epochs','lr',
          'weight_decay','consistency_weight','arms')
    settings={key:getattr(args,key) for key in keys}
    plan=dict(protocol=PROTOCOL,scope=SCOPE,settings=settings,reference=identity,
        fit=dataset_identity(fit_rows),holdout=dataset_identity(held_rows),source_hashes=source_snapshot(out),
        fit_severities=[1,3],holdout_severities=[1,3,5],conditions=['night','rain','snow'],
        target_data_access='none',torch=str(torch.__version__),precision='float32')
    path=out/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError('Pilot plan changed; use original source/environment or a new output directory')
    write_json(path,plan);plan_hash=sha256_file(path)
    reference=reference.to(device)
    status='failed_preserve_outputs'
    try:
        fit=cache_scenes(reference,PairedWeatherScenes(fit_rows,args.size,severities=(1,3),seed=args.seed),
                         out/'cache/fit',device,plan_hash)
        held=cache_scenes(reference,PairedWeatherScenes(held_rows,args.size,severities=(1,3,5),seed=args.seed),
                          out/'cache/holdout',device,plan_hash)
        banks=build_banks(fit,held,args.stage,args.bank_size,args.seed,out)
        reports(out,settings,plan_hash)
        status='diagnosis_complete'
        if args.phase=='train':
            complete=train_controls(reference,fit,held,banks,out,settings,plan_hash,device,
                                    started+args.session_hours*3600)
            status='pilot_complete' if complete else 'session_checkpoint_ready'
    finally:
        write_json(out/'status.json',dict(protocol=PROTOCOL,scope=SCOPE,status=status,
            device=str(device),elapsed_seconds=time.monotonic()-started,plan_sha256=plan_hash))
        export(out)
    return out


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','manifest','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--phase',choices=('diagnose','train'),default='diagnose')
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fit-scenes',type=int,default=64)
    p.add_argument('--holdout-scenes',type=int,default=32)
    p.add_argument('--size',type=int,nargs=2,default=[256,512])
    p.add_argument('--stage',type=int,default=0)
    p.add_argument('--bank-size',type=int,default=32)
    p.add_argument('--strength',type=float,default=.25)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--consistency-weight',type=float,default=.1)
    p.add_argument('--arms',nargs='+',default=list(ARMS))
    p.add_argument('--session-hours',type=float,default=3.)
    return p


if __name__=='__main__':
    print('Pilot outputs:',run(parser().parse_args()))
