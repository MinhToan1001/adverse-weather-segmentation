"""Real-shape CUDA preflight: no optimizer updates, not an accuracy result."""
import argparse
import random
import time
import numpy as np
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from src.models.registry import build_model
from src.training.dg_v2 import V2Dataset
from src.training.losses import make_criterion
from src.experiments.dg_v2 import validate
from src.research.b2_style_training import B2StyleMethod
from src.utils.artifacts import write_json

def profile(cfg,output):
    validate(cfg)
    if not torch.cuda.is_available():raise ValueError('CUDA required')
    device=torch.device('cuda');random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    model=build_model(cfg).to(device);method=B2StyleMethod();method.validate(cfg);method.setup(model,cfg,device)
    batch=next(iter(DataLoader(V2Dataset(cfg,training=True),batch_size=2,num_workers=0)))
    criterion,_=make_criterion(cfg['loss'],[cfg['data']['train_manifest']]);criterion=criterion.to(device)
    scaler=torch.amp.GradScaler('cuda');model.train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.monotonic()
    info=method.backward(model,batch,criterion,scaler,1,device,paired=True,amp_enabled=True,epoch=0,batch_index=0)
    torch.cuda.synchronize()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients),'Nonfinite gradient'
    result=dict(status='passed',scope='Real fit batch CUDA forward/backward; zero optimizer updates; not quality',
        gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),batch_size=2,image_size=[512,1024],
        amp=True,paired_batch_seconds=time.monotonic()-start,peak_gb=torch.cuda.max_memory_allocated()/1e9,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),losses=info)
    write_json(output,result);print(result,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();profile(yaml.safe_load(Path(a.config).read_text()),a.output)
