"""Source-pair style banks for a mechanism pilot, not an official SHADE port.

The pilot changes decoder skip statistics with the encoder fixed. It neither
implements SHADE's encoder-stage propagation nor its retrospection objective.
"""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F


BANKS = ('absolute_clean', 'absolute_weather', 'shuffled_delta', 'paired_delta')
ARMS = ('clean', *BANKS)


def moments(feature, labels):
    """Channel statistics on valid feature locations, excluding semantic void."""
    if feature.ndim != 3 or labels.ndim != 2:
        raise ValueError('Need CxHxW features and HxW trainIds')
    valid = F.interpolate((labels != 255)[None, None].float(), feature.shape[-2:],
                          mode='nearest')[0, 0].bool()
    if not valid.any() or not torch.isfinite(feature).all():
        raise ValueError('Need finite features and valid semantic pixels')
    values = feature.float()[:, valid]
    mu = values.mean(1)
    sigma = (values - mu[:, None]).square().mean(1).clamp_min(1e-8).sqrt()
    return torch.cat((mu, sigma.log()))


def relative_code(clean, weather):
    if clean.shape != weather.shape or clean.shape[-1] % 2:
        raise ValueError('Aligned mean/log-std statistics required')
    mu, log_sigma = clean.chunk(2, -1)
    other_mu, other_log_sigma = weather.chunk(2, -1)
    return torch.cat(((other_mu - mu) / log_sigma.exp(), other_log_sigma - log_sigma), -1)


def transport(feature, code, labels, relative, strength=None):
    """Affine style transport, optionally matching valid-pixel relative RMS.

    All bank controls receive the SAME relative feature-change RMS, to separate
    pairing from augmentation magnitude. Degenerate zero changes stay identity.
    The norm multiplier is detached, so it is not a learned escape from loss.
    """
    mu, log_sigma = moments(feature, labels).detach().chunk(2)
    a, b = code.to(feature.device).float().chunk(2)
    sigma = log_sigma.exp()
    if relative:
        target_mu, target_sigma = mu + sigma*a, sigma*(b.clamp(-5, 5).exp())
    else:
        target_mu, target_sigma = a, b.clamp(-12, 12).exp()
    changed = ((feature.float() - mu[:, None, None]) / sigma[:, None, None]
               * target_sigma[:, None, None] + target_mu[:, None, None])
    if strength is not None:
        if not 0 < strength <= 1:
            raise ValueError('Relative RMS strength must be in (0,1]')
        valid = F.interpolate((labels != 255)[None, None].float(), feature.shape[-2:],
                              mode='nearest')[0, 0].bool()
        difference = changed - feature
        rms = difference[:, valid].square().mean().sqrt()
        reference = feature.float()[:, valid].square().mean().sqrt().clamp_min(1e-6)
        factor = torch.where(rms > 1e-8, strength*reference/rms.clamp_min(1e-8),
                             torch.zeros_like(rms)).detach()
        changed = feature + factor*difference
    if not torch.isfinite(changed).all():
        raise ValueError('Nonfinite style transport')
    return changed.to(feature.dtype)


def candidate_codes(records, arm):
    """Wrong pairs come from another recording, matched by condition/severity."""
    if arm not in BANKS or len({r['group'] for r in records}) < 2:
        raise ValueError('Choose a style bank and at least two recording groups')
    codes, metadata = [], []
    for i, record in enumerate(records):
        partner = next(r for r in records[i+1:] + records[:i+1] if r['group'] != record['group'])
        for j, view in enumerate(record['weather']):
            clean, weather = record['clean_stats'], record['weather_stats'][j]
            if arm == 'absolute_clean':
                code = clean
            elif arm == 'absolute_weather':
                code = weather
            else:
                code = relative_code(clean if arm == 'paired_delta' else partner['clean_stats'], weather)
            codes.append(code)
            metadata.append(dict(image=record['image'], group=record['group'],
                partner_image=record['image'] if arm != 'shuffled_delta' else partner['image'],
                condition=view['condition'], severity=view['severity']))
    return torch.stack(codes).detach().cpu().float(), metadata


def farthest_indices(codes, count, seed):
    """Deterministic FPS in fit-standardized coordinates, with distinct indices."""
    if codes.ndim != 2 or not torch.isfinite(codes).all() or not 1 <= count <= len(codes):
        raise ValueError('Invalid bank size or codes')
    standardized = (codes - codes.mean(0)) / codes.std(0, correction=0).clamp_min(1e-6)
    chosen = []
    distance = torch.full((len(codes),), float('inf'))
    index = int(torch.randint(len(codes), (1,), generator=torch.Generator().manual_seed(seed)))
    used = torch.zeros(len(codes), dtype=torch.bool)
    for _ in range(count):
        chosen.append(index)
        used[index] = True
        distance = torch.minimum(distance, (standardized - standardized[index]).square().sum(1))
        distance[used] = -1
        index = int(distance.argmax())
    return torch.tensor(chosen)


class StyleDecoderPilot(nn.Module):
    """Only decoder weights learn. No label/style bank is needed at inference."""
    def __init__(self, decoder):
        super().__init__()
        self.decoder = deepcopy(decoder).requires_grad_(True)

    def forward(self, features):
        return self.decoder(features)


def js_consistency(first, second, labels):
    size = labels.shape[-2:]
    a = F.log_softmax(F.interpolate(first.float(), size, mode='bilinear', align_corners=False), 1)
    b = F.log_softmax(F.interpolate(second.float(), size, mode='bilinear', align_corners=False), 1)
    mixture = torch.logaddexp(a, b) - torch.log(torch.tensor(2., device=a.device))
    values = .5*((a.exp()*(a-mixture)).sum(1) + (b.exp()*(b-mixture)).sum(1))
    valid = labels != 255
    return values[valid].mean() if valid.any() else values.sum()*0
