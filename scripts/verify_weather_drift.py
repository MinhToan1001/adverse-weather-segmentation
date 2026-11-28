"""Tiny CPU/CUDA software QA, explicitly NOT quality or convergence evidence."""
import argparse
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.models.legacy.segformer_b0 import SegFormerB0
from src.research.weather_drift import ARMS, DecoderDriftPilot, random_basis
from src.utils.artifacts import write_json


def verify(device):
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Enable a CUDA GPU')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base = SegFormerB0().eval().requires_grad_(False).to(device)
    pixels = torch.randn(1, 3, 64, 96, device=device)
    # no_grad rather than inference_mode: adapters save these for backward.
    with torch.no_grad():
        features = base.segformer(pixels, output_hidden_states=True, return_dict=True).hidden_states
        expected = base.decode_head(features)
    bases = {f'{kind}.{stage}': random_basis(channels, 4, 42+stage)
             for kind in ('paired', 'random', 'shuffled')
             for stage, channels in enumerate(base.config.hidden_sizes) if stage < 2}
    report = dict(scope='Tiny random-init software QA; not training quality or convergence',
                  device=str(device), torch=torch.__version__, precision='float32', arms={})
    labels = torch.randint(0, 19, (1, 64, 96), device=device)
    for arm in ARMS:
        model = DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, arm).eval().to(device)
        with torch.no_grad():
            identity = torch.equal(model(features), expected)
        if not identity:
            raise AssertionError('Identity mismatch: '+arm)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits = torch.nn.functional.interpolate(model(features), (64, 96), mode='bilinear', align_corners=False)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise AssertionError('Nonfinite gradient: '+arm)
            if arm not in ('clean', 'aug'):
                if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.adapters.parameters()):
                    raise AssertionError('No adapter gradient: '+arm)
            optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.safetensors'
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(path))
            restored = DecoderDriftPilot(base.decode_head, base.config.hidden_sizes, bases, arm).eval().to(device)
            restored.load_state_dict(load_file(str(path), device=str(device)), strict=True)
            with torch.no_grad():
                exact = torch.equal(model(features), restored(features))
            if not exact:
                raise AssertionError('Checkpoint roundtrip mismatch: '+arm)
        report['arms'][arm] = dict(identity_exact=identity, checkpoint_exact=exact,
                                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    report['status'] = 'passed'
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = verify(args.device)
    write_json(args.output, result)
    print('Weather-drift software QA:', result['status'], '|', result['device'], '|', len(result['arms']), 'arms')
