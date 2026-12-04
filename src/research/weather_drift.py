"""Paired feature-drift bases and decoder-side correction for a source-only pilot.

The pilot freezes the encoder. Adapters change decoder skip features only; they
do NOT propagate into the next encoder stage. This deliberate first experiment
keeps the coordinates used to estimate the bases fixed throughout training.
"""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F


class DriftScatter:
    """Streaming, uncentered second moment: a zero correction must stay zero.

    No full pixel matrix is retained. Statistics use CPU float64, including the
    energy denominator. This is SVD through the C x C Gram matrix, not weight SVD.
    """

    def __init__(self, channels, center=False):
        self.gram = torch.zeros(channels, channels, dtype=torch.float64)
        self.sum = torch.zeros(channels, dtype=torch.float64)
        self.center = center
        self.count = 0

    def update(self, vectors):
        vectors = vectors.detach().to(device='cpu', dtype=torch.float64)
        if vectors.ndim != 2 or vectors.shape[1] != self.gram.shape[0]:
            raise ValueError('Expected N x channels vectors')
        if not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite drift vectors')
        self.gram += vectors.T @ vectors
        self.sum += vectors.sum(0)
        self.count += len(vectors)

    def fit(self, rank):
        if not self.count or not 1 <= rank <= len(self.gram):
            raise ValueError('Need observations and rank in 1..channels')
        moment = self.gram - torch.outer(self.sum, self.sum)/self.count if self.center else self.gram
        eigenvalues, eigenvectors = torch.linalg.eigh(moment)
        order = torch.arange(len(eigenvalues) - 1, -1, -1)
        values = eigenvalues[order].clamp_min(0)
        basis = eigenvectors[:, order[:rank]].float().contiguous()
        total = values.sum()
        return basis, dict(count=self.count, centered=self.center, total_energy=float(total),
                          eigenvalues=values.tolist(),
                          captured_energy=float(values[:rank].sum()/total) if total > 0 else None)


def sample_vectors(clean, degraded, labels, max_pixels, seed):
    """Same spatial indices, excluding semantic void. All RNG is local."""
    if clean.shape != degraded.shape or clean.ndim != 3:
        raise ValueError('Paired features must have equal C x H x W shapes')
    if max_pixels < 1:
        raise ValueError('max_pixels must be positive')
    valid = F.interpolate((labels != 255)[None, None].float(), size=clean.shape[-2:],
                          mode='nearest').reshape(-1).bool().cpu()
    indices = torch.where(valid)[0]
    generator = torch.Generator().manual_seed(seed)
    indices = indices[torch.randperm(len(indices), generator=generator)[:max_pixels]]
    first = clean.float().reshape(clean.shape[0], -1).T.cpu()[indices]
    second = degraded.float().reshape(degraded.shape[0], -1).T.cpu()[indices]
    return first, second


def random_basis(channels, rank, seed):
    if not 1 <= rank <= channels:
        raise ValueError('rank must be in 1..channels')
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(channels, rank, generator=generator), mode='reduced').Q


def captured_energy(gram, basis):
    total = gram.trace()
    if total <= 0:
        return None
    basis = basis.double().cpu()
    return float(torch.trace(basis.T @ gram.double().cpu() @ basis)/total)


class DriftAdapter(nn.Module):
    """Fixed paired/random/shuffled basis, or a learnable free basis control."""

    def __init__(self, basis, *, gated=False, learn_basis=False, global_gate=False):
        super().__init__()
        if basis.ndim != 2 or not torch.isfinite(basis).all():
            raise ValueError('Require finite C x rank basis')
        channels, rank = basis.shape
        self.basis = nn.Parameter(basis.clone(), requires_grad=learn_basis)
        self.coefficients = nn.Sequential(nn.Conv2d(channels, rank, 1), nn.GELU(),
                                          nn.Conv2d(rank, rank, 1))
        self.gate = nn.Conv2d(channels, 1, 1) if gated else None
        self.global_gate = global_gate
        # Exact identity, but gradients can immediately reach the final layer.
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, features):
        correction = torch.einsum('cr,brhw->bchw', self.basis.to(features.dtype),
                                  self.coefficients(features))
        if self.gate is not None:
            context = features.mean((2, 3), keepdim=True) if self.global_gate else features
            correction = correction * torch.sigmoid(self.gate(context))
        return features + correction


class DecoderDriftPilot(nn.Module):
    """A deployable decoder-side pilot; input here is a tuple of encoder features."""

    def __init__(self, decoder, channels, bases, arm, stages=(0, 1), seed=42):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown pilot arm')
        # Reference model is frozen for caching. The copied decoder MUST be
        # trainable in clean/aug as well as adapter arms; do not inherit its flags.
        self.decoder = deepcopy(decoder).requires_grad_(True)
        self.arm = arm
        self.stages = tuple(stages)
        if not self.stages or len(set(self.stages)) != len(self.stages) or any(s not in range(4) for s in self.stages):
            raise ValueError('Choose distinct stage indices 0..3')
        from src.models.proposed.weatherseg_b0 import StatisticsFiLM
        self.adapters = nn.ModuleDict()
        # Equal coefficient initialization across paired/random/shuffled/free.
        # Construction cannot change the training/data RNG of other arms.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for stage in self.stages:
                torch.manual_seed(seed + 1009*stage)
                if arm in ('clean', 'aug'):
                    adapter = nn.Identity()
                elif arm == 'film':
                    adapter = StatisticsFiLM(channels[stage])
                else:
                    kind = 'random' if arm == 'free' else ('paired' if arm in GATED_ARMS else arm)
                    adapter = DriftAdapter(bases[f'{kind}.{stage}'], gated=arm in GATED_ARMS,
                                           learn_basis=arm == 'free', global_gate=arm == 'paired_global_gate')
                self.adapters[str(stage)] = adapter

    def forward(self, features, return_features=False):
        changed = tuple(self.adapters[str(i)](f) if str(i) in self.adapters else f
                        for i, f in enumerate(features))
        logits = self.decoder(changed)
        return (logits, changed) if return_features else logits

    def clean_identity_loss(self, original, changed):
        # Relative feature scale, with the target detached. Applied to ALL
        # adapter arms under the same coefficient, not just the proposed arm.
        losses = [(changed[s] - original[s]).square().mean() /
                  original[s].detach().square().mean().clamp_min(1e-6) for s in self.stages]
        return torch.stack(losses).mean()


GATED_ARMS = ('paired_global_gate', 'paired_gated')
ARMS = ('clean', 'aug', 'film', 'free', 'random', 'shuffled', 'paired', *GATED_ARMS)
