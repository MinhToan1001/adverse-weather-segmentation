"""Optional decoder LR control; multiplier 1 preserves the original optimizer."""
import math

import torch


def make_optimizer(model, settings, extra_modules=()):
    lr = float(settings["lr"])
    decay = float(settings.get("weight_decay", .01))
    multiplier = float(settings.get("head_lr_multiplier", 1.))
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("head_lr_multiplier must be finite and positive")

    extra_params = [
        p for mod in extra_modules if mod is not None for p in mod.parameters() if p.requires_grad
    ]
    if multiplier == 1.:
        params = [p for p in model.parameters() if p.requires_grad] + extra_params
        return torch.optim.AdamW(params, lr=lr, weight_decay=decay)

    backbone, head = [], []
    has_frozen_backbone = False
    for name, parameter in model.named_parameters():
        is_head = model.is_head_parameter(name) if hasattr(model, 'is_head_parameter') else name.startswith('decode_head.')
        if not parameter.requires_grad:
            if not is_head:
                has_frozen_backbone = True
            continue
        (head if is_head else backbone).append(parameter)

    head.extend(extra_params)
    if not head or (not backbone and not has_frozen_backbone):
        raise ValueError("Decoder LR control requires backbone and decode_head parameters")

    groups = []
    if backbone:
        groups.append(dict(params=backbone, lr=lr, name="backbone"))
    groups.append(dict(params=head, lr=lr * multiplier, name="decode_head"))
    return torch.optim.AdamW(groups, lr=lr, weight_decay=decay)
