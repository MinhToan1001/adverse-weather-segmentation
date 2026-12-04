"""CPU-only CV evidence tables, following the supplied NLP notebook's reporting layout."""
import argparse
import csv
from html import escape
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from scripts.build_cv_comparison import class_metrics, miou, paired_recording_bootstrap
from scripts.notebook_paths import ACTIVE_NOTEBOOKS
from src.data.labels import CLASS_NAMES
from src.utils.artifacts import sha256_file, write_json

ARMS = ('baseline', *ACTIVE_NOTEBOOKS)
CONTRASTS = [('shade_b2','baseline','SHADE adaptation versus plain B2'),
             ('absolute_weather','shade_b2','Add synthetic absolute weather styles'),
             ('paired_delta','absolute_weather','Paired delta versus absolute weather'),
             ('paired_delta','shuffled_delta','Correct pairing versus shuffled pairing'),
             ('paired_delta','shade_b2','Full bank proposal versus SHADE adaptation')]


class Artifact:
    """Read only named report members; never execute a source snapshot."""
    def __init__(self,path,anchor='suite_status.json'):
        self.path=Path(path)
        self.zip=zipfile.ZipFile(self.path) if self.path.is_file() else None
        names=self.zip.namelist() if self.zip else [
            p.relative_to(self.path).as_posix() for p in self.path.rglob('*') if p.is_file()]
        candidates=[n for n in names if n==anchor or n.endswith('/'+anchor)]
        if len(candidates)!=1: raise ValueError(f'Need one {anchor} in {path}')
        self.prefix=candidates[0][:-len(anchor)]
        self.names=set(names)

    def has(self,name): return self.prefix+name in self.names

    def read(self,name):
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or ':' in name: raise ValueError('Unsafe report member')
        key=self.prefix+name
        return self.zip.read(key) if self.zip else (self.path/Path(*PurePosixPath(key).parts)).read_bytes()

    def data(self,name): return json.loads(self.read(name))


def recipe(cfg):
    return {k:cfg[k] for k in ('protocol','training_policy','seed','model','train','loss','selection','v2')} | {
        'data':{k:v for k,v in cfg['data'].items() if k not in ('train_manifest','val_manifest')}}


def read_run(arm,path,evaluation=None):
    a=Artifact(path);state=a.data('suite_status.json');plan=a.data('suite_plan.json')
    expected='cityscapes_groupdev_dg_v2' if arm=='baseline' else 'b2_style_groupdev_v1'
    if plan['protocol']!=expected or plan['target_data_access']!='none':
        raise ValueError('Do not mix a v1, target-trained or unrelated experiment')
    job=next((j for j in state['jobs'] if j['arm']==arm),None)
    if job is None: raise ValueError('Wrong report arm: '+arm)
    run=f'jobs/{arm}/run/'
    cfg=a.data(run+'config.json') if a.has(run+'config.json') else None
    history=[json.loads(x) for x in a.read(run+'history.jsonl').splitlines() if x.strip()] if a.has(run+'history.jsonl') else []
    if [r['epoch'] for r in history]!=list(range(1,len(history)+1)) or len(history)!=job['epochs']:
        raise ValueError('Committed history differs from suite status')
    if any(r.get('qa') for r in history): raise ValueError('QA is not a measured research result')
    if cfg is not None and (cfg['model']['name']!='segformer_b2' or cfg.get('_qa')
            or (arm!='baseline' and cfg.get('style_method',{}).get('name')!=arm)):
        raise ValueError('Wrong research model/arm')
    result=dict(arm=arm,artifact=a,job=job,cfg=cfg,history=history,metrics={},caches={})
    data='data/' if arm=='baseline' else 'shared/data/'
    result['split_hashes']={s:__import__('hashlib').sha256(a.read(data+s+'_portable.csv')).hexdigest()
                            for s in ('fit','dev') if a.has(data+s+'_portable.csv')}
    result['initial']=a.data(run+'initialization.json') if a.has(run+'initialization.json') else None
    result['data_prefix']=data
    if not a.has('evaluation/evaluation_status.json'): return result
    status=a.data('evaluation/evaluation_status.json')
    if status['status']!='evaluation_complete': return result
    if len(history)!=20 or cfg is None: raise ValueError('Evaluation needs 20 committed epochs/config')
    frozen=a.data('evaluation/frozen_best.json')
    if (frozen['arm']!=arm or frozen['weights_sha256']!=status['checkpoint_sha256']
            or frozen['best_epoch']!=max(history,key=lambda r:r['selection_score'])['epoch']
            or frozen['history_sha256']!=__import__('hashlib').sha256(a.read(run+'history.jsonl')).hexdigest()
            or frozen['training_config_sha256']!=__import__('hashlib').sha256(a.read(run+'config.json')).hexdigest()
            or frozen['config_sha256']!=__import__('hashlib').sha256(a.read(run+'best/config.json')).hexdigest()
            or a.data(run+'best/checkpoint.json')['files']['model.safetensors']!=frozen['weights_sha256']):
        raise ValueError('Evaluation is not tied to the source-selected checkpoint')
    cache=Artifact(evaluation,'evaluation_status.json') if evaluation else None
    if cache and cache.data('evaluation_status.json')!=status: raise ValueError('Wrong evaluation cache ZIP')
    for scope,count in [('official-city',500),('official-acdc',406)]:
        folder='evaluation/'+scope+'/'
        run_state=a.data(folder+'run-state.json');raw=a.read(folder+'metrics.json')
        if (run_state['status']!='complete' or run_state['checkpoint_sha256']!=frozen['weights_sha256']
                or run_state['dtype']!='float32' or run_state['tta']
                or run_state['image_size']!=frozen['image_size']
                or __import__('hashlib').sha256(raw).hexdigest()!=run_state['metrics_sha256']
                or __import__('hashlib').sha256(a.read(folder+'manifest.csv')).hexdigest()!=run_state['manifest_sha256']):
            raise ValueError('Changed evaluation identity/metrics/manifest')
        metrics=json.loads(raw)
        expected={'cityscapes':500} if scope=='official-city' else dict(fog=100,night=106,rain=100,snow=100)
        rows=list(csv.DictReader(io.StringIO(a.read(folder+'manifest.csv').decode('utf-8-sig'))))
        from collections import Counter
        if (metrics['n_images']!=count or len(run_state['cache_sha256'])!=count
                or Counter(r['domain'] for r in rows)!=expected or any(r['split']!='val' for r in rows)
                or {d:v['n_images'] for d,v in metrics['by_domain'].items()}!=expected):
            raise ValueError('Incomplete or wrong held-out evaluation')
        result['metrics'][scope]=metrics
        source,prefix=(cache,scope+'/') if cache else (a,folder)
        if not all(source.has(prefix+n) for n in run_state['cache_sha256']):
            if cache is not None:raise ValueError('Explicit evaluation cache is incomplete')
            continue
        matrices=[];identities=[];groups=[];domains=[]
        if len(rows)!=count: raise ValueError('Incomplete image manifest')
        for i,row in enumerate(rows):
            name=f'confusions/{i:04d}.npy';raw=source.read(prefix+name)
            if __import__('hashlib').sha256(raw).hexdigest()!=run_state['cache_sha256'][name]:
                raise ValueError('Changed confusion cache')
            cm=np.load(io.BytesIO(raw),allow_pickle=False)
            if cm.shape!=(19,19) or cm.dtype.kind not in 'iu' or (cm<0).any(): raise ValueError('Invalid confusion')
            image=PurePosixPath(row['image'].replace('\\','/'))
            matrices.append(cm);domains.append(row['domain'])
            identities.append((row['domain'],image.name));groups.append((row['domain'],image.parent.name))
        matrices=np.stack(matrices)
        if abs(miou(matrices.sum(0))-metrics['miou'])>1e-10: raise ValueError('mIoU cache mismatch')
        result['caches'][scope]=dict(matrices=matrices,identities=identities,groups=groups,domains=domains)
    result['frozen']=frozen
    return result


def matched(control,method,bank_only=False):
    if control['cfg'] is None or method['cfg'] is None: raise ValueError('Missing training config')
    if (recipe(control['cfg'])!=recipe(method['cfg']) or control['split_hashes']!=method['split_hashes']
            or len(control['split_hashes'])!=2 or not control['initial']
            or control['initial']!=method['initial']):
        raise ValueError('Unmatched training recipe, source split or initialization')
    if bank_only:
        clean=lambda c:{k:v for k,v in c['style_method'].items() if k!='name'}
        if clean(control['cfg'])!=clean(method['cfg']): raise ValueError('Unmatched style strength/loss/bank budget')
    for scope in ('official-city','official-acdc'):
        if scope not in control['metrics'] or scope not in method['metrics']: raise ValueError('Missing final evaluation')
        a=control['artifact'];b=method['artifact'];name='evaluation/'+scope+'/manifest.csv'
        # Paths may have different mounts; compare semantic image identities.
        def ids(x):
            return [(r['domain'],PurePosixPath(r['image'].replace('\\','/')).name,r['split'])
                    for r in csv.DictReader(io.StringIO(x.read(name).decode('utf-8-sig')))]
        if ids(a)!=ids(b): raise ValueError('Different held-out image cohort')
        for k in ('image_size','dtype','tta'):
            if control['frozen'][k]!=method['frozen'][k]: raise ValueError('Different inference policy')
    return True


def save_table(out,name,rows):
    path=out/(name+'.csv')
    if not rows: rows=[dict(status='pending',reason='No measured result available')]
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=list(rows[0])
    html='<table><thead><tr>'+''.join('<th>'+escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'
    html+=''.join('<tr>'+''.join('<td>'+escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in rows)
    html+='</tbody></table>'
    (out/(name+'.html')).write_text(html,encoding='utf-8')
    return html


def build(inputs,out,evaluations=None,repetitions=1000):
    import os
    import time
    out=Path(out).resolve()
    if not inputs or set(inputs)-set(ARMS):raise ValueError('Choose at least one declared report arm')
    evaluations=evaluations or {}
    runs={a:read_run(a,p,evaluations.get(a)) for a,p in inputs.items()}
    for path in [*inputs.values(),*evaluations.values()]:
        source=Path(path).resolve()
        if source.is_relative_to(out) or (source.is_dir() and out.is_relative_to(source)):
            raise ValueError('Report output must be separate from input artifacts')
    if out.exists() and any(out.iterdir()):
        if not (out/'report_manifest.json').is_file():
            raise ValueError('Preserve non-report output directory')
        previous=out.parent/(out.name+'_previous_'+str(time.time_ns()))
        if not previous.is_relative_to(out.parent) or previous.exists():raise ValueError('Invalid report archive path')
        out.rename(previous)
        archive=out.parent/(out.name+'.zip')
        if archive.is_file():archive.rename(previous.parent/(previous.name+'.zip'))
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str((out.parent/'matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tables={};common=[];training=[];weather=[];classes=[];curves=[];dataset=[];detailed=[];balance=[];worst=[]
    design=[dict(arm=a,backbone='SegFormer-B2',bank=b,loss='CE + SC + RC',bank_images=128,bank_size=64)
        for a,b in zip(ACTIVE_NOTEBOOKS,('clean absolute','same-scene weather delta','wrong-scene weather delta','K1 absolute weather'))]
    tables['strategy_design']=save_table(out,'strategy_design',design)
    for arm in ARMS:
        r=runs.get(arm)
        common.append(dict(arm=arm,status='missing' if not r else ('evaluated_val' if r['metrics'] else 'training_only'),
            cityscapes_val_miou_pct=100*r['metrics']['official-city']['miou'] if r and r['metrics'] else None,
            acdc_val_miou_pct=100*r['metrics']['official-acdc']['miou'] if r and r['metrics'] else None,
            official_test_miou_pct=None))
        if not r: continue
        a=r['artifact'];job=r['job']
        training.append(dict(arm=arm,epochs=job['epochs'],best_epoch=job.get('best_epoch'),
            clean_dev_miou_pct=100*job['clean_miou'] if job.get('clean_miou') is not None else None,
            selection_score_pct=100*job['selection_score'] if job.get('selection_score') is not None else None,
            train_hours=job.get('train_hours'),epoch_hours_including_dev=job.get('total_hours')))
        for row in r['history']:
            curves.append(dict(arm=arm,epoch=row['epoch'],train_loss=row['train_loss'],
                selection_score=row['selection_score'],clean_dev_miou=row['dev']['clean']['miou']))
        for split in ('fit','dev'):
            name=r['data_prefix']+split+'_portable.csv'
            if a.has(name):
                n=len(list(csv.DictReader(io.StringIO(a.read(name).decode('utf-8-sig')))))
                dataset.append(dict(arm=arm,dataset='Cityscapes',split=split,n_images=n,
                                    use='training' if split=='fit' else 'checkpoint selection'))
        if a.has(r['data_prefix']+'class_weights.json'):
            stats=a.data(r['data_prefix']+'class_weights.json')
            for i,name in enumerate(CLASS_NAMES):
                balance.append(dict(arm=arm,dataset='Cityscapes',split='fit',class_name=name,
                    support_pixels=stats['pixel_counts'][i],images_with_class=stats['image_counts'][i]))
        for scope,metrics in r['metrics'].items():
            dataset.append(dict(arm=arm,dataset='Cityscapes' if scope=='official-city' else 'ACDC',
                                split='official val',n_images=metrics['n_images'],use='final evaluation after freeze'))
            for domain,values in [('all',metrics),*metrics['by_domain'].items()]:
                weather.append(dict(arm=arm,scope=scope,domain=domain,n_images=values['n_images'],
                                    miou_pct=100*values['miou']))
            if scope not in r['caches']: continue
            cache=r['caches'][scope]
            for domain in ('all',*metrics['by_domain']):
                subset=cache['matrices'] if domain=='all' else cache['matrices'][np.asarray(cache['domains'])==domain]
                cm=subset.sum(0);values=class_metrics(cm);total=cm.sum()
                tn=total-cm.sum(0)-cm.sum(1)+np.diag(cm)
                specificity=np.divide(tn,total-cm.sum(1),out=np.full(19,np.nan),where=(total-cm.sum(1))>0)
                detailed.append(dict(arm=arm,scope=scope,domain=domain,n_images=len(subset),
                    pixel_accuracy_pct=100*float(np.diag(cm).sum()/total),
                    miou_pct=100*miou(cm),macro_precision_pct=100*float(np.nanmean(values['precision'])),
                    macro_recall_pct=100*float(np.nanmean(values['recall'])),macro_f1_pct=100*float(np.nanmean(values['f1'])),
                    macro_specificity_pct=100*float(np.nanmean(specificity))))
                for i,name in enumerate(CLASS_NAMES):
                    classes.append(dict(arm=arm,scope=scope,domain=domain,class_name=name,
                        iou_pct=100*values['iou'][i],precision_pct=100*values['precision'][i],
                        recall_pct=100*values['recall'][i],f1_pct=100*values['f1'][i],
                        specificity_pct=100*specificity[i],support_pixels=int(values['support'][i])))
                if domain!='all' or scope!='official-acdc': continue
                normalized=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)>0)
                fig,ax=plt.subplots(figsize=(10,9));im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
                ax.set_xticks(range(19),CLASS_NAMES,rotation=90);ax.set_yticks(range(19),CLASS_NAMES)
                ax.set(xlabel='Prediction',ylabel='Ground truth',title=arm+' · ACDC val · normalized by true class')
                fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/(arm+'_confusion.png'),dpi=130);plt.close(fig)
            if scope=='official-acdc':
                order=sorted(range(len(cache['matrices'])),key=lambda i:miou(cache['matrices'][i]))
                for i in order[:10]:
                    worst.append(dict(arm=arm,scope=scope,domain=cache['domains'][i],
                        image=cache['identities'][i][1],image_miou_pct=100*miou(cache['matrices'][i]),
                        note='Error review only; per-image mIoU is not the pooled benchmark metric'))
        # Preserve real qualitative examples, rather than selecting fabricated examples.
        for name in a.names:
            relative=name[len(a.prefix):]
            if relative.startswith('evaluation/') and '/panels/' in relative and relative.endswith('.png'):
                dest=out/'examples'/arm/Path(relative).name;dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(a.read(relative))
    effects=[];audit=[]
    for method,control,label in CONTRASTS:
        if method not in runs or control not in runs:
            audit.append(dict(method=method,control=control,status='missing_run'));continue
        try: matched(runs[control],runs[method],bank_only=control!='baseline')
        except ValueError as error:
            audit.append(dict(method=method,control=control,status='not_comparable',reason=str(error)));continue
        audit.append(dict(method=method,control=control,status='matched'))
        for scope in ('official-city','official-acdc'):
            m=runs[method];c=runs[control]
            effect=dict(contrast=label,method=method,control=control,scope=scope,
                delta_miou_pp=100*(m['metrics'][scope]['miou']-c['metrics'][scope]['miou']),
                ci_low_pp=None,ci_high_pp=None,ci_scope='not computed: require per-image ACDC caches')
            if scope=='official-acdc' and scope in m['caches'] and scope in c['caches']:
                ci=paired_recording_bootstrap(c['caches'][scope],m['caches'][scope],repetitions)
                effect.update(ci_low_pp=ci['ci_low_pp'],ci_high_pp=ci['ci_high_pp'],
                    ci_scope='weather-stratified recording bootstrap; one training seed; exploratory val')
            effects.append(effect)
    for name,rows in [('dataset_statistics',dataset),('training_summary',training),('training_history',curves),
                      ('model_comparison',common),('per_weather',weather),('per_class',classes),('strategy_effects',effects),
                      ('detailed_metrics',detailed),('class_balance',balance),('worst_images',worst)]:
        tables[name]=save_table(out,name,rows)
    if balance:
        source=[r for r in balance if r['arm']==balance[0]['arm']]
        fig,ax=plt.subplots(figsize=(11,4));total=sum(r['support_pixels'] for r in source)
        ax.bar([r['class_name'] for r in source],[100*r['support_pixels']/total for r in source])
        ax.set(ylabel='Source fit annotated pixels (%)',title='Source class balance; no target statistics used for training')
        ax.tick_params(axis='x',rotation=70);fig.tight_layout();fig.savefig(out/'class_balance.png',dpi=150);plt.close(fig)
    if weather:
        fig,ax=plt.subplots(figsize=(10,4))
        for arm in runs:
            rows=[r for r in weather if r['arm']==arm and r['scope']=='official-acdc' and r['domain']!='all']
            if rows:ax.plot([r['domain'] for r in rows],[r['miou_pct'] for r in rows],marker='o',label=arm)
        ax.set(ylabel='mIoU (%)',ylim=(0,100),title='ACDC val by real adverse condition');ax.legend()
        fig.tight_layout();fig.savefig(out/'weather_comparison.png',dpi=150);plt.close(fig)
    target=[r for r in detailed if r['scope']=='official-acdc' and r['domain']=='all']
    if target:
        fig,ax=plt.subplots(figsize=(7,5))
        for row in target:
            ax.scatter(row['pixel_accuracy_pct'],row['miou_pct'],s=65)
            ax.annotate(row['arm'],(row['pixel_accuracy_pct'],row['miou_pct']),xytext=(5,5),textcoords='offset points')
        ax.set(xlabel='Pixel accuracy (%)',ylabel='mIoU (%)',title='ACDC val: class imbalance makes accuracy insufficient')
        ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'accuracy_vs_miou.png',dpi=150);plt.close(fig)
    target_classes=[r for r in classes if r['scope']=='official-acdc' and r['domain']=='all']
    if target_classes:
        names=[a for a in ARMS if any(r['arm']==a for r in target_classes)]
        values=np.array([[next(r['iou_pct'] for r in target_classes if r['arm']==a and r['class_name']==c)
                          for a in names] for c in CLASS_NAMES])
        fig,ax=plt.subplots(figsize=(max(5,len(names)*2),9))
        im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set_xticks(range(len(names)),names,rotation=30,ha='right');ax.set_yticks(range(19),CLASS_NAMES)
        for i in range(19):
            for j in range(len(names)):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]>60 else 'black')
        ax.set_title('ACDC val: class IoU (%)');fig.colorbar(im,ax=ax)
        fig.tight_layout();fig.savefig(out/'class_iou.png',dpi=150);plt.close(fig)
    target_effects=[r for r in effects if r['scope']=='official-acdc']
    if target_effects:
        fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(target_effects))
        delta=[r['delta_miou_pp'] for r in target_effects]
        ax.bar(x,delta,color=['#2878b5' if v>=0 else '#d88935' for v in delta])
        for i,row in enumerate(target_effects):
            if row['ci_low_pp'] is not None:
                ax.vlines(i,row['ci_low_pp'],row['ci_high_pp'],color='black')
                ax.hlines([row['ci_low_pp'],row['ci_high_pp']],i-.08,i+.08,color='black')
        ax.axhline(0,color='gray',linewidth=1)
        ax.set_xticks(x,[r['method']+' - '+r['control'] for r in target_effects],rotation=25,ha='right')
        ax.set(ylabel='Delta mIoU (percentage points)',title='Matched strategy effects · ACDC val · one seed')
        fig.tight_layout();fig.savefig(out/'strategy_effects.png',dpi=150);plt.close(fig)
    if curves:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for arm in runs:
            rr=[x for x in curves if x['arm']==arm]
            if not rr: continue
            axes[0].plot([x['epoch'] for x in rr],[x['train_loss'] for x in rr],label=arm)
            axes[1].plot([x['epoch'] for x in rr],[100*x['selection_score'] for x in rr],label=arm)
        axes[0].set(xlabel='Committed epoch',ylabel='Training loss')
        axes[1].set(xlabel='Committed epoch',ylabel='Source-dev selection score (%)')
        for ax in axes:ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=150);plt.close(fig)
    measured=[r for r in common if r['acdc_val_miou_pct'] is not None]
    if measured:
        fig,ax=plt.subplots(figsize=(10,4))
        x=np.arange(len(measured));ax.bar(x-.18,[r['cityscapes_val_miou_pct'] for r in measured],.36,label='Cityscapes val')
        ax.bar(x+.18,[r['acdc_val_miou_pct'] for r in measured],.36,label='ACDC val')
        ax.set_xticks(x,[r['arm'] for r in measured]);ax.set(ylabel='mIoU (%)',ylim=(0,100));ax.legend()
        fig.tight_layout();fig.savefig(out/'heldout_comparison.png',dpi=150);plt.close(fig)
    note=('Measured results only. Missing runs remain missing. Train/dev curves document optimization; '
          'Cityscapes val500 and ACDC val406 are final validation evaluations, not official test scores. '
          'Official ACDC test2000 / Cityscapes test1525 labels are withheld: prediction export needs server scoring. '
          'No conclusion of improvement is justified without matched controls. Bootstrap intervals concern '
          'evaluation recording groups for one trained seed, not variation across training seeds.')
    write_json(out/'report_manifest.json',dict(runs=list(runs),expected=list(ARMS),comparisons=audit,
        reference='Reporting organization of user-supplied SA_Giua_ki.ipynb; no NLP data/models/scores reused',
        official_test_scores_status='pending_official_server',limitations=note))
    findings=[]
    for row in common:
        if row['acdc_val_miou_pct'] is not None:
            findings.append(f"{row['arm']}: Cityscapes val {row['cityscapes_val_miou_pct']:.2f}%; ACDC val {row['acdc_val_miou_pct']:.2f}%.")
    for row in effects:
        findings.append(f"{row['method']} versus {row['control']} / {row['scope']}: {row['delta_miou_pp']:+.3f} percentage points.")
    missing=[r['arm'] for r in common if r['status']!='evaluated_val']
    findings.append('Missing final validation results: '+', '.join(missing))
    (out/'conclusions.txt').write_text('\n'.join(findings)+'\n\n'+note,encoding='utf-8')
    parts=['<meta charset="utf-8"><title>B2 CV experiment report</title><style>body{font:15px system-ui;margin:32px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:6px}img{max-width:100%}</style>',
           '<h1>B2 CV: data, training, held-out results and strategy effects</h1><p>'+escape(note)+'</p>']
    for key in ('dataset_statistics','class_balance','strategy_design','training_summary','model_comparison',
                'detailed_metrics','per_weather','per_class','strategy_effects','worst_images'):
        parts+=['<h2>'+escape(key.replace('_',' '))+'</h2>',tables[key]]
    for path in sorted(out.glob('*.png')):parts+=['<h2>'+escape(path.stem)+'</h2>','<img src="'+path.name+'">']
    for path in sorted((out/'examples').rglob('*.png')) if (out/'examples').exists() else []:
        parts+=['<h3>'+escape(path.parent.name+' / '+path.stem)+'</h3>','<img src="'+path.relative_to(out).as_posix()+'">']
    (out/'report.html').write_text('\n'.join(parts),encoding='utf-8')
    archive=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(out).as_posix())
    return dict(output=str(out),archive=str(archive),measured_arms=[r['arm'] for r in measured],comparisons=audit)


def assignments(values):
    result={}
    for value in values:
        arm,path=value.split('=',1)
        if arm not in ARMS or arm in result: raise ValueError('Unknown or repeated arm')
        result[arm]=path
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='append',default=[],help='ARM=folder_or_report_zip')
    p.add_argument('--evaluation',action='append',default=[],help='ARM=evaluation_zip with per-image confusions')
    p.add_argument('--out',required=True);p.add_argument('--bootstrap',type=int,default=1000)
    a=p.parse_args()
    print(json.dumps(build(assignments(a.run),a.out,assignments(a.evaluation),a.bootstrap)),flush=True)
