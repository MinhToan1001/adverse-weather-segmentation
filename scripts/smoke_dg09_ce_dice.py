"""Check the real B2 CE + Dice GPU path before the 20-epoch run."""

import argparse
from itertools import islice
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.experiments.dg_v2 import DG09_ARM, matched_initial_sha256, validate
from src.models.registry import build_model
from src.training.dg import backward_batch
from src.training.dg_v2 import V2Dataset
from src.training.losses import make_criterion
from src.training.optim import make_optimizer
from src.utils.artifacts import sha256_file, write_json


def verify_void(criterion, device):
    labels = torch.tensor([[[255, 12], [17, 18]]], dtype=torch.long, device=device)
    logits = torch.zeros((1, 19, 2, 2), device=device, requires_grad=True)
    changed = logits.detach().clone()
    changed[0, 12, 0, 0] = 100
    loss = criterion(logits, labels)
    torch.testing.assert_close(loss, criterion(changed, labels))
    gradient, = torch.autograd.grad(loss, logits)
    if gradient[0, :, 0, 0].count_nonzero().item():
        raise ValueError('The loss produced gradients for ignore label 255')


def smoke(config, output):
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn GPU trong Accelerator của Kaggle')
    if config['arm'] != DG09_ARM:
        raise ValueError('Use the DG-09 config')
    validate(config)
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    settings = config['train']
    device = torch.device('cuda')
    fit = V2Dataset(config, training=True)
    loader = DataLoader(fit, batch_size=settings['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0, drop_last=True)
    model = build_model(config).to(device).train()
    with TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        initial = sha256_file(Path(folder) / 'model.safetensors')
    if initial != matched_initial_sha256(DG09_ARM):
        raise ValueError(f'Initialization differs from the audited seed 42 baseline: {initial}')

    criterion, _ = make_criterion(config['loss'], [config['data']['train_manifest']])
    criterion.to(device)
    verify_void(criterion, device)
    optimizer = make_optimizer(model, settings)
    accumulation = settings['gradient_accumulation_steps']
    # Use a reduced AMP scale in this diagnostic to separate arithmetic failures from transient loss-scale overflow.
    scaler = torch.amp.GradScaler('cuda', enabled=settings['amp'], init_scale=1024)
    torch.cuda.reset_peak_memory_stats(device)
    batches = []
    for index, batch in enumerate(islice(loader, accumulation + 1), start=1):
        paired = index % 2 == 1
        stats = backward_batch(model, batch, criterion, scaler, accumulation if index <= accumulation else 1,
                               device, paired=paired, amp_enabled=settings['amp'])
        batches.append({'batch': index, 'paired': paired, 'loss': stats['objective']})
        if index >= accumulation:
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            if norm.item() <= 0:
                raise ValueError('DG-09 produced zero model gradients')
            batches[-1]['gradient_norm'] = norm.item()
            if index == accumulation:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
    if len(batches) != accumulation + 1:
        raise ValueError('The fixture has too few real Cityscapes batches')

    report = {'status': 'gpu_smoke_pass', 'ticket': 'DG-09', 'loss': config['loss'], 'seed': seed,
              'device': torch.cuda.get_device_name(device), 'torch_version': str(torch.__version__),
              'initial_weights_sha256': initial, 'ignore_255_checked': True, 'smoke_amp_init_scale': 1024,
              'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
              'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20, 'batches': batches}
    write_json(output, report)
    print(f'GPU SMOKE PASS: {len(batches)} batches, peak {report["peak_allocated_mib"]:.0f} MiB allocated')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    smoke(yaml.safe_load(args.config.read_text(encoding='utf-8')), args.output)
