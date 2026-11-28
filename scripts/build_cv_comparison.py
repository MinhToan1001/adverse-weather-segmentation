"""Rebuild presentation tables from measured CV artifacts, without training.

This adapts the REPORTING design of the supplied NLP notebook, not its models,
data, scores, or training protocol. Missing paper results remain explicitly missing.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from src.data.labels import CLASS_NAMES
from src.utils.artifacts import sha256_file, write_json


LABELS = dict(baseline='B0', aug='B0 + K1', film='B0 + K1 + FiLM',
              k2='B0 + K1 + FiLM + condition loss')
CONTRASTS = [('aug', 'baseline', 'K1'), ('film', 'aug', 'FiLM given K1'),
             ('k2', 'film', 'Auxiliary condition loss')]
WEATHER = ('fog', 'night', 'rain', 'snow')


def miou(confusions):
    cm = np.asarray(confusions, dtype=np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    valid = union > 0
    if not valid.any():
        raise ValueError('Cannot score empty confusion')
    return float((np.diag(cm)[valid]/union[valid]).mean())


def class_metrics(cm):
    cm = cm.astype(np.float64)
    tp, actual, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    divide = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b>0)
    return dict(iou=divide(tp, actual+predicted-tp), precision=divide(tp, predicted),
                recall=divide(tp, actual), f1=divide(2*tp, actual+predicted), support=actual)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_evaluation(root, split):
    """Recompute metrics from hashed per-image confusion matrices, not typed scores."""
    root = Path(root)
    summary = read_json(root/'evaluation_summary.json')
    seal = summary['seal']
    if seal.get('target_training') is not False or seal.get('target_weight_updates') is not False:
        raise ValueError('This report is DG only; do not silently mix UDA or test-time adaptation')
    folder = root/split
    state = read_json(folder/'run-state.json')
    if state['status'] != 'complete' or state['checkpoint_sha256'] != seal['weights_sha256']:
        raise ValueError('Need complete evaluation of the sealed checkpoint')
    if state['dtype'] != 'float32' or state['tta'] or state['image_size'] != seal['image_size']:
        raise ValueError('Unmatched inference policy')
    manifest = folder/'manifest.csv'
    if sha256_file(manifest) != state['manifest_sha256']:
        raise ValueError('Evaluation manifest hash mismatch')
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    expected = 406 if split == 'acdc_val' else 500
    if len(rows) != expected or state['n_images'] != expected:
        raise ValueError('Need the complete val split, not a subset')
    matrices, identities, groups, domains = [], [], [], []
    for i, row in enumerate(rows):
        relative = f'confusions/{i:04d}.npy'
        path = folder/relative
        if sha256_file(path) != state['cache_sha256'][relative]:
            raise ValueError('Confusion hash mismatch: '+str(path))
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape != (19, 19) or matrix.dtype.kind not in 'iu' or (matrix < 0).any():
            raise ValueError('Invalid 19-class confusion matrix')
        image = Path(row['image'].replace('\\', '/'))
        domain = row['domain']
        if row['split'] != 'val' or domain not in (WEATHER if split == 'acdc_val' else ('cityscapes',)):
            raise ValueError('Wrong evaluation domain/split')
        identities.append((domain, image.name))
        domains.append(domain)
        # ACDC's parent folder identifies a recording sequence. Source grouping
        # is a filename proxy; the report bootstraps only ACDC recording groups.
        groups.append((domain, image.parent.name))
        matrices.append(matrix)
    matrices = np.stack(matrices)
    metrics = summary['metrics'][split]
    if abs(miou(matrices.sum(0))-metrics['miou']) > 1e-10:
        raise ValueError('Cached confusion does not reproduce the saved mIoU')
    for domain in set(domains):
        subset = matrices[np.asarray(domains)==domain]
        if abs(miou(subset.sum(0))-metrics['by_domain'][domain]['miou']) > 1e-10:
            raise ValueError('Per-domain score mismatch')
    return dict(summary=summary, seal=seal, state=state, matrices=matrices,
                identities=identities, groups=groups, domains=domains)


def paired_recording_bootstrap(control, method, repetitions=1000, seed=42):
    """Paired, weather-stratified recording bootstrap of SUMMED confusions.

    This estimates evaluation-set uncertainty conditional on ONE trained seed,
    not variation between training seeds. Never resample individual pixels.
    """
    if (control['identities'] != method['identities'] or control['groups'] != method['groups']
            or control['domains'] != method['domains']):
        raise ValueError('Paired comparison requires identical ordered images/groups')
    if repetitions < 100:
        raise ValueError('Use at least 100 bootstrap repetitions')
    strata = {}
    for i, (domain, group) in enumerate(control['groups']):
        strata.setdefault(domain, {}).setdefault(group, []).append(i)
    grouped = []
    for domain in sorted(strata):
        indices = strata[domain]
        c = np.stack([control['matrices'][indices[g]].sum(0) for g in sorted(indices)])
        m = np.stack([method['matrices'][indices[g]].sum(0) for g in sorted(indices)])
        grouped.append((c, m))
    generator = np.random.default_rng(seed)
    deltas = []
    for _ in range(repetitions):
        cc = np.zeros((19, 19), dtype=np.int64)
        mm = np.zeros_like(cc)
        for c, m in grouped:
            chosen = generator.integers(0, len(c), size=len(c))
            cc += c[chosen].sum(0)
            mm += m[chosen].sum(0)
        deltas.append(100*(miou(mm)-miou(cc)))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return dict(delta_pp=100*(miou(method['matrices'].sum(0))-miou(control['matrices'].sum(0))),
                ci_low_pp=float(low), ci_high_pp=float(high), includes_zero=bool(low<=0<=high),
                bootstrap_repetitions=repetitions,
                recording_groups={d: len(g) for d, g in strata.items()},
                uncertainty='paired recording bootstrap, stratified by weather; ONE training seed; exploratory validation')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Do not create an empty measured table')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def build(b0_root, controls_root, out, results_root=Path('results'), repetitions=1000):
    b0_root, controls_root, out = map(Path, (b0_root, controls_root, out))
    out.mkdir(parents=True, exist_ok=True)
    audit = read_json(controls_root/'source_comparison_audit.json')
    if not audit['core_source_and_initialization_verified']:
        raise ValueError('Need the completed matched source/initialization audit')
    paths = dict(baseline=b0_root/'baseline', aug=controls_root/'aug',
                 film=controls_root/'film', k2=b0_root/'k1_k2')
    runs = {arm: {s: read_evaluation(p, s) for s in ('cityscapes_val', 'acdc_val')}
            for arm, p in paths.items()}
    first = runs['baseline']['acdc_val']
    compare_keys = ('seed', 'recipe', 'image_size', 'inference', 'checkpoint_selection')
    for arm, data in runs.items():
        seal = data['acdc_val']['seal']
        if (seal['arm'] != arm or audit['runs'][arm]['checkpoint_sha256'] != seal['weights_sha256']
                or any(seal[k] != first['seal'][k] for k in compare_keys)):
            raise ValueError('Cannot attribute differences from unmatched runs')
        for split in data:
            if data[split]['identities'] != runs['baseline'][split]['identities']:
                raise ValueError('Different evaluation cohorts')
    common, weather, classes = [], [], []
    for arm, data in runs.items():
        target = data['acdc_val']['summary']['metrics']['acdc_val']
        source = data['cityscapes_val']['summary']['metrics']['cityscapes_val']
        resource = audit['runs'][arm]
        common.append(dict(model=LABELS[arm], arm=arm, protocol='DG', result_type='measured',
            backbone='MiT-B0', seed=first['seal']['seed'], epochs=resource['completed_epochs'],
            cityscapes_val_miou_pct=100*source['miou'], acdc_val_miou_pct=100*target['miou'],
            parameters=target['parameters'], train_val_hours=resource['train_validation_hours'],
            inference_latency_ms=None, checkpoint_sha256=data['acdc_val']['seal']['weights_sha256']))
        for condition in WEATHER:
            value = target['by_domain'][condition]
            weather.append(dict(model=LABELS[arm], condition=condition, n_images=value['n_images'],
                                miou_pct=100*value['miou']))
        for split, entry in data.items():
            cm = entry['matrices'].sum(0)
            detailed = class_metrics(cm)
            for i, name in enumerate(CLASS_NAMES):
                row = dict(model=LABELS[arm], split=split, class_name=name,
                           support_pixels=int(detailed['support'][i]))
                for metric in ('iou', 'precision', 'recall', 'f1'):
                    value = detailed[metric][i]
                    row[metric+'_pct'] = float(100*value) if np.isfinite(value) else None
                classes.append(row)
    effects = []
    for method, control, technique in CONTRASTS:
        interval = paired_recording_bootstrap(runs[control]['acdc_val'], runs[method]['acdc_val'], repetitions)
        effects.append(dict(technique=technique, control=LABELS[control], method=LABELS[method],
            cityscapes_delta_pp=common[list(paths).index(method)]['cityscapes_val_miou_pct']-
                                 common[list(paths).index(control)]['cityscapes_val_miou_pct'],
            acdc_delta_pp=interval['delta_pp'], ci_low_pp=interval['ci_low_pp'], ci_high_pp=interval['ci_high_pp'],
            ci_includes_zero=interval['includes_zero'],
            interpretation='exploratory; recording uncertainty only, not training-seed stability'))
    source_only = []
    for model, folder in [('B2', 'dg_segformer_b2_seed42'), ('DeepLabV3+ R50', 'dg_deeplabv3plus_resnet50_seed42')]:
        record = read_json(Path(results_root)/folder/'verification.json')
        if not record['same_initial_weights'] or not record['source_only']:
            raise ValueError('Invalid source suite verification')
        for arm, value in record['summaries'].items():
            source_only.append(dict(model=model, arm=arm, completed_epochs=value['epochs'],
                status='complete' if value['epochs']==20 else 'partial_do_not_rank',
                cityscapes_val_miou_pct=100*value['cityscapes_val_miou'] if value['epochs']==20 else None,
                acdc_val_miou_pct=None, train_val_hours=value.get('train_val_hours'),
                scope='source validation selection; ACDC evaluation not present in this artifact'))
    pending = [dict(item='Published DG method baseline', status='not_run', reason='No measured paper-method result yet; method selection/implementation required'),
               dict(item='New paper-based proposed method', status='not_run', reason='No full training or measured evaluation yet'),
               dict(item='B2 source suite ACDC', status='not_evaluated_in_saved_record', reason='Training exists; needs audited target evaluation'),
               dict(item='Standard inference latency', status='not_measured', reason='Training/evaluation wall time is not model inference latency')]
    for name, rows in [('measured_b0_comparison.csv',common), ('technique_effects.csv',effects),
                       ('per_weather.csv',weather), ('per_class.csv',classes),
                       ('source_suites_separate.csv',source_only), ('missing_experiments.csv',pending)]:
        write_csv(out/name, rows)
    aggregate = {arm: data['acdc_val']['matrices'].sum(0) for arm,data in runs.items()}
    np.savez_compressed(out/'acdc_confusions.npz', **aggregate)
    write_json(out/'report_manifest.json',dict(scope='Measured CV results; reporting structure inspired by the supplied NLP notebook',
        training_started=False, main_comparison='four matched B0 legacy20/seed42 DG runs',
        source_suites='B2/DeepLab shown separately; no invented ACDC scores or cross-recipe causal claims',
        target_scope='ACDC val406, public and historically inspected; not hidden test',
        bootstrap='paired recording groups stratified by weather; conditional on one training seed',
        bootstrap_repetitions=repetitions, recording_groups=interval['recording_groups'],
        paper_scores_in_measured_table=False,
        report_sources={str(p/'evaluation_summary.json'):sha256_file(p/'evaluation_summary.json') for p in paths.values()},
        source_audit_sha256=sha256_file(controls_root/'source_comparison_audit.json')))
    plot(out, common, weather, effects, aggregate)
    # Same first saved panel for each measured model; no selection by model advantage.
    for arm, p in paths.items():
        panels=sorted((p/'acdc_val/panels').glob('*.png'))
        if panels:
            shutil.copy2(panels[0],out/f'example_{arm}.png')
    files=[p for p in out.iterdir() if p.suffix in ('.csv','.json','.png','.npz')]
    with zipfile.ZipFile(out/'cv_comparison_report.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):archive.write(p,p.name)
    print('Measured report:',out/'cv_comparison_report.zip')
    return common, effects


def plot(out, common, weather, effects, aggregate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[r['model'] for r in common]
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(len(common))
    for offset,key,title in [(-.18,'cityscapes_val_miou_pct','Cityscapes val500'),(.18,'acdc_val_miou_pct','ACDC val406')]:
        bars=ax.bar(x+offset,[r[key] for r in common],width=.36,label=title)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    ax.set(xticks=x,xticklabels=labels,ylabel='mIoU (%)',ylim=(0,80),title='Measured matched B0 controls | seed42 | DG')
    plt.setp(ax.get_xticklabels(),rotation=15,ha='right',fontsize=9)
    ax.legend();fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5))
    for r in common:
        values=[next(w['miou_pct'] for w in weather if w['model']==r['model'] and w['condition']==c) for c in WEATHER]
        ax.plot(WEATHER,values,marker='o',label=r['model'])
    ax.set(ylabel='mIoU (%)',title='Real ACDC validation by condition | same measured checkpoints')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'weather_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for i,r in enumerate(effects):
        # Percentile intervals are plotted as their actual endpoints; the point
        # estimate need not sit inside its percentile bootstrap interval.
        ax.hlines(i,r['ci_low_pp'],r['ci_high_pp'],color='#2768a2',linewidth=2)
        ax.plot(r['acdc_delta_pp'],i,'o',color='#143b5a')
    ax.axvline(0,color='gray',linestyle='--')
    ax.set(yticks=range(len(effects)),yticklabels=[r['technique'] for r in effects],
           xlabel='ACDC mIoU difference (percentage points)',
           title='Paired recording bootstrap 95% CI | one seed, exploratory')
    fig.tight_layout();fig.savefig(out/'technique_effects.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,12))
    for ax,(arm,cm) in zip(axes.flat,aggregate.items()):
        normalized=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)>0)
        im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=range(19),yticks=range(19),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,
               title=LABELS[arm],xlabel='Predicted',ylabel='Ground truth')
        ax.tick_params(axis='x',labelrotation=90,labelsize=7);ax.tick_params(axis='y',labelsize=7)
    fig.subplots_adjust(left=.12,bottom=.13,right=.88,wspace=.4,hspace=.65)
    colorbar_ax=fig.add_axes([.92,.28,.018,.44])
    fig.colorbar(im,cax=colorbar_ax,label='Fraction within ground-truth class')
    fig.savefig(out/'confusion_matrices.png',dpi=140);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--b0-root',default='outputs/k2-comparison-version2')
    p.add_argument('--controls-root',default='outputs/k2-controls-seed42')
    p.add_argument('--results-root',default='results')
    p.add_argument('--out',default='outputs/cv-comparison-report')
    p.add_argument('--bootstrap-repetitions',type=int,default=1000)
    a=p.parse_args()
    build(a.b0_root,a.controls_root,a.out,a.results_root,a.bootstrap_repetitions)
