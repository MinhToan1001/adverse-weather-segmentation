"""Tiny random-model software QA; deliberately not evidence of quality."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import torch
from safetensors.torch import save_file

from src.models.legacy.segformer_b0 import SegFormerB0
from src.models.segformer_b2 import SegFormerB2
from src.research.paired_style import ARMS, StyleDecoderPilot
from scripts.run_paired_style_pilot import build_banks, train_controls
from src.utils.artifacts import write_json, sha256_file


def verify(device='cpu', model_name='segformer_b0'):
    device=torch.device(device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(42)
    if model_name not in ('segformer_b0', 'segformer_b2'):
        raise ValueError('Choose B0 or B2')
    model=(SegFormerB0() if model_name=='segformer_b0' else SegFormerB2()).to(device).eval().requires_grad_(False)
    report=dict(scope='Random model and artificial tensors: software QA only, not Cityscapes or model quality',
                model=model_name,feature_channels=list(model.config.hidden_sizes),
                device=str(device),torch=str(torch.__version__),precision='float32',target_access=False)
    with tempfile.TemporaryDirectory() as directory:
        out=Path(directory)
        entries=[]
        for i in range(4):
            labels=torch.randint(0,19,(64,96))
            tensors={'labels':labels}
            with torch.no_grad():
                image=torch.randn(1,3,64,96,device=device)
                clean=model.segformer(image,output_hidden_states=True,return_dict=True).hidden_states
                for s,f in enumerate(clean):tensors[f'clean.{s}']=f[0].float().cpu().contiguous()
                weather=[]
                for j,condition in enumerate(['night','rain','snow']):
                    changed=model.segformer(image*(.6+.1*j)+.1*j,output_hidden_states=True,return_dict=True).hidden_states
                    for s,f in enumerate(changed):tensors[f'weather{j}.{s}']=f[0].float().cpu().contiguous()
                    weather.append(dict(condition=condition,severity=1+2*j))
            path=out/f'{i}.safetensors';save_file(tensors,str(path))
            entries.append(dict(path=str(path),image=f'qa{i}.png',group=f'qa{i}',weather=weather))
        banks=build_banks(entries[:2],entries[2:],0,4,42,out)
        settings=dict(arms=list(ARMS),seed=42,epochs=2,stage=0,bank_size=4,strength=.25,
                      consistency_weight=.1,lr=1e-4,weight_decay=.01)
        with torch.no_grad():
            features=tuple(tensors[f'clean.{s}'][None].to(device) for s in range(4))
            expected=model.decode_head(features)
            actual=StyleDecoderPilot(model.decode_head).to(device).eval()(features)
        assert torch.equal(expected,actual)
        assert train_controls(model,entries[:2],entries[2:],banks,out,settings,'software-qa',device,time.monotonic()+300)
        comparison=json.loads((out/'comparison.json').read_text())
        assert comparison['complete']
        for arm in ARMS:
            folder=out/'controls'/arm
            seal=json.loads((folder/'last.json').read_text())
            assert all(sha256_file(folder/f'epoch{seal["epoch"]:03d}'/name)==checksum
                       for name,checksum in seal['files'].items())
        report.update(status='passed',decoder_initial_identity_exact=True,
                      checkpoint_files_verified=True,arms=[r['arm'] for r in comparison['rows']])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu');p.add_argument('--output',required=True)
    p.add_argument('--model',choices=('segformer_b0','segformer_b2'),default='segformer_b0')
    args=p.parse_args();report=verify(args.device,args.model);write_json(args.output,report)
    print(json.dumps(report,indent=2))
