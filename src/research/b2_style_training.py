"""B2 source-only adaptation of SHM/SC/RC and matched bank interventions.

Not the authors' ResNet/synthetic-to-real recipe. Fixed ImageNet feature banks,
valid-pixel moments, stage1 LayerNorm, RMS matching and v2 RGB pairing are explicit
adaptations. No target images, target statistics or source-trained teacher.
"""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.data.validation import read_manifest
from src.models.registry import build_model
from src.research.paired_style import moments, candidate_codes, farthest_indices
from src.research.segformer_style import forward_with_style
from src.research.shade_losses import style_consistency, retrospection_consistency
from src.research.weather_pairs import PairedWeatherScenes, local_seed
from src.utils.artifacts import sha256_file, write_json

ARMS=('shade_b2','absolute_weather','shuffled_delta','paired_delta')
DEFAULTS=dict(stage=0,bank_images=128,bank_size=64,strength=.25,
    concentration=1/64,sc_weight=.1,rc_weight=.005,bank_seed=42,
    conditions=['night','rain','snow'],severities=[3],
    bank_encoder='frozen_imagenet',bank_refresh='fixed_initial',loss='ce')


def validate_method(cfg,qa=False):
    spec=cfg.get('style_method',{})
    if spec.get('name') not in ARMS or {k:v for k,v in spec.items() if k!='name'}!=DEFAULTS:
        raise ValueError('Use the frozen B2 style method specification')
    if cfg['model']['name']!='segformer_b2' or cfg['arm']!='baseline' or cfg['loss']!={'name':'ce'}:
        raise ValueError('Style matrix extends the shared B2 baseline with CE only')


def mix_codes(bank,arm,batch_size,seed):
    """Dirichlet mixtures: arithmetic mean/std for absolute style; linear deltas."""
    weights=torch.tensor(np.random.default_rng(seed).dirichlet(
        np.full(len(bank),DEFAULTS['concentration']),batch_size),dtype=torch.float32)
    if arm.endswith('delta'):return weights@bank.float()
    mean,log_std=bank.float().chunk(2,1)
    return torch.cat((weights@mean,(weights@log_std.exp()).clamp_min(1e-6).log()),1)


@torch.no_grad()
def make_banks(encoder,cfg,device,directory):
    """One fixed, fit-only bank set shared by every arm. Store no RGB/masks."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'banks.safetensors';meta=directory/'bank_manifest.json'
    identity=dict(fit_sha256=sha256_file(cfg['data']['train_manifest']),
        settings=DEFAULTS,model=cfg['model'],target_data_access='none')
    if path.exists():
        saved=json.loads(meta.read_text())
        if saved['identity']!=identity or saved['sha256']!=sha256_file(path):
            raise ValueError('Bank source/config/checksum changed')
        return load_file(str(path))
    rows=read_manifest(cfg['data']['train_manifest'])
    if any(r['domain']!='cityscapes' or r['split']!='train' for r in rows):
        raise ValueError('Bank accepts source fit only')
    ordered=sorted(rows,key=lambda r:local_seed(42,Path(r['image']).name,'bank'))
    rows=ordered[:DEFAULTS['bank_images']]
    scenes=PairedWeatherScenes(rows,image_size=cfg['data']['image_size'],
        conditions=tuple(DEFAULTS['conditions']),severities=tuple(DEFAULTS['severities']),seed=42)
    records=[];encoder.eval()
    for index in range(len(scenes)):
        scene=scenes[index];label=scene['labels']
        def stats(image):
            context=torch.autocast('cuda',dtype=torch.float16) if device.type=='cuda' else nullcontext()
            with context():features=encoder(image[None].to(device),output_hidden_states=True,return_dict=True).hidden_states
            return moments(features[0][0],label.to(device)).cpu()
        records.append(dict(image=scene['image'],group=scene['group'],clean_stats=stats(scene['clean']),
            weather_stats=torch.stack([stats(v) for v in scene['weather']]),
            weather=[dict(condition=c,severity=s) for c,s in scenes.views]))
        if (index+1)%16==0:print(f'BANK {index+1}/{len(scenes)} fit images',flush=True)
    banks={};members={}
    for arm,source in [('shade_b2','absolute_clean'),('absolute_weather','absolute_weather'),
                       ('shuffled_delta','shuffled_delta'),('paired_delta','paired_delta')]:
        codes,metadata=candidate_codes(records,source)
        # Clean has one candidate per scene; repeated weather views are identical.
        if arm=='shade_b2':
            codes=codes[::len(scenes.views)];metadata=metadata[::len(scenes.views)]
        indices=farthest_indices(codes,DEFAULTS['bank_size'],42)
        banks[arm]=codes[indices].contiguous();members[arm]=[metadata[i] for i in indices.tolist()]
    save_file(banks,str(path))
    write_json(meta,dict(identity=identity,sha256=sha256_file(path),members=members,
        note='Fixed ImageNet features; fit only; identical bank source for all independently initialized arms'))
    return banks


class B2StyleMethod:
    def validate(self,cfg,qa=False):validate_method(cfg,qa)

    def setup(self,model,cfg,device,qa=False):
        self.cfg=cfg;self.name=cfg['style_method']['name']
        # Preserve training RNG: reference and bank extraction must not change the
        # shared initial head, data order, dropout stream or restored RNG on resume.
        devices=[device.index or 0] if device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg['seed'])
            reference=build_model(cfg)
            self.reference=deepcopy(reference.segformer).to(device).eval().requires_grad_(False)
            del reference
            self.banks=make_banks(self.reference,cfg,device,Path(cfg['output_dir']).parents[2]/'banks')
        self.bank=self.banks[self.name]

    def backward(self,model,batch,criterion,scaler,divisor,device,*,paired,amp_enabled,epoch,batch_index):
        x=batch['pixel_values'].to(device);labels=batch['labels'].to(device)
        context=lambda:torch.autocast('cuda',dtype=torch.float16) if amp_enabled else nullcontext()
        with context():
            clean=model(pixel_values=x,output_hidden_states=True,return_dict=True)
            clean_ce=criterion(clean.logits,labels)
            sc=rc=clean_ce*0;style_ce=clean_ce*0
            if paired:
                codes=mix_codes(self.bank,self.name,len(x),local_seed(self.cfg['seed'],epoch,batch_index,'mixture'))
                # Same RGB paired view and pairing decisions as v2 baseline.
                styled=forward_with_style(model,batch['styled_pixel_values'].to(device),labels,codes,
                    stage=0,relative=self.name.endswith('delta'),strength=DEFAULTS['strength'])
                style_ce=criterion(styled.logits,labels)
                with torch.no_grad():
                    ref=self.reference(x,output_hidden_states=True,return_dict=True).hidden_states[-1]
                sc=style_consistency(clean.logits,styled.logits,labels)
                rc=retrospection_consistency(clean.hidden_states[-1],styled.hidden_states[-1],ref,labels)
                objective=.5*(clean_ce+style_ce)+DEFAULTS['sc_weight']*sc+DEFAULTS['rc_weight']*rc
            else:objective=clean_ce
        if not torch.isfinite(objective):raise RuntimeError('Nonfinite B2 style objective')
        scaler.scale(objective/divisor).backward()
        return dict(objective=float(objective.detach()),clean_ce=float(clean_ce.detach()),
            styled_ce=float(style_ce.detach()),sc=float(sc.detach()),rc=float(rc.detach()))
