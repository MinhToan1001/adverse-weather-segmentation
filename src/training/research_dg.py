"""Matched clean/styled supervision with optional train-only feature objectives."""
from contextlib import nullcontext
import math
import random
import re

import torch

from src.data.augmentations.source_style import SourceStyle
from src.experiments.dg_research import FOLLOW_UPS, STRATEGIES
from src.training.dg import paired_batch
from src.training.research_dg_losses import covariance_alignment, semantic_contrast


def validate_feature_settings(settings):
    expected = {'strategy', 'source_style', 'pair_probability', 'covariance_weight',
                'contrast_weight', 'auxiliary_ramp_epochs'}
    strategy = settings.get('strategy') if isinstance(settings, dict) else None
    if strategy not in STRATEGIES or set(settings) != expected | ({strategy} if strategy in FOLLOW_UPS else set()):
        raise ValueError('Invalid feature-study strategy or settings')
    for key in ('pair_probability', 'covariance_weight', 'contrast_weight'):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f'{key} must be finite and in (0, 1]')
    epochs = settings['auxiliary_ramp_epochs']
    if type(epochs) is not int or not 1 <= epochs <= 20:
        raise ValueError('Invalid number of auxiliary loss ramp epochs')
    SourceStyle(settings['source_style'])
    if strategy == 's4':
        options = settings['s4']
        if (set(options) != {'probability', 'alpha', 'cutoff'}
                or not 0 < options['probability'] <= 1
                or len(options['alpha']) != 2 or not 0 < options['alpha'][0] <= options['alpha'][1] <= 1
                or not 0 < options['cutoff'] <= .5):
            raise ValueError('Invalid Fourier mixing settings')
    if strategy == 's5':
        options = settings['s5']
        if (set(options) != {'backbone', 'revision', 'sha256', 'image_size', 'weight'}
                or options['backbone'] != 'dinov2_vitb14'
                or not re.fullmatch('[0-9a-f]{40}', options['revision'])
                or not re.fullmatch('[0-9a-f]{64}', options['sha256'])
                or options['image_size'] != [224, 448]
                or not 0 < options['weight'] <= 1):
            raise ValueError('S5 requires the declared DINOv2-B revision, SHA-256 and settings')


def backward_feature_batch(model, batch, criterion, scaler, divisor, device, settings,
                           seed, epoch, step, amp_enabled=False, amp_dtype=torch.float16,
                           *, teacher=None, rgb_stats=None):
    """Keep one backbone graph live at a time. The clean branch is a fixed reference."""
    paired = paired_batch(settings, seed, epoch, step)
    strategy = settings['strategy']
    covariance_on = paired and strategy in {'s1', 's3'}
    contrast_on = paired and strategy in {'s2', 's3'}
    distill_on = paired and strategy == 's5'
    ramp = min(1., (epoch + 1) / settings['auxiliary_ramp_epochs'])
    labels = batch['labels'].to(device)
    clean_inputs = batch['pixel_values'].to(device)

    def amp_context():
        return torch.autocast('cuda', dtype=amp_dtype) if amp_enabled else nullcontext()

    with amp_context():
        clean = model(pixel_values=clean_inputs, return_features=covariance_on or contrast_on)
        clean_loss = criterion(clean.logits, labels)
    if not torch.isfinite(clean_loss):
        raise RuntimeError('Non-finite clean CE + Dice')
    reference_encoder = clean.hidden_states[0].detach() if covariance_on else None
    reference_decoder = clean.hidden_states[1].detach() if contrast_on else None
    clean_value = float(clean_loss.detach())
    scaler.scale(clean_loss * (.5 if paired else 1.) / divisor).backward()
    del clean, clean_loss

    report = dict(objective=clean_value, clean_segmentation=clean_value, styled_segmentation=None,
                  covariance=None, contrast=None, paired=paired)
    if not paired:
        return report

    styled_inputs = None
    if strategy == 's4':
        options = settings['s4']
        rng = random.Random(f'dg-fourier:{seed}:{epoch}:{step}')
        if clean_inputs.shape[0] >= 2 and rng.random() < options['probability']:
            from src.data.augmentations.fourier import mix_source_amplitude
            styled_inputs = mix_source_amplitude(clean_inputs, labels, alpha=rng.uniform(*options['alpha']),
                                                 cutoff=options['cutoff'], mean=rgb_stats[0], std=rgb_stats[1])
            report['fourier'] = True
    if styled_inputs is None:
        styled_inputs = batch['styled_pixel_values'].to(device)
    if distill_on:
        if teacher is None:
            raise ValueError('S5 paired batches require the frozen teacher')
        with amp_context():
            teacher_features = teacher(clean_inputs)

    with amp_context():
        styled = model(pixel_values=styled_inputs, return_features=covariance_on or contrast_on or distill_on)
        styled_loss = criterion(styled.logits, labels)
    objective = .5 * styled_loss.float()
    if covariance_on:
        covariance = covariance_alignment(reference_encoder, styled.hidden_states[0], labels)
        objective = objective + ramp * settings['covariance_weight'] * covariance
        report['covariance'] = float(covariance.detach())
    if contrast_on:
        generator = torch.Generator(device=device).manual_seed(seed + 100_000 * (epoch + 1) + step)
        contrast = semantic_contrast(reference_decoder, styled.hidden_states[1], labels, generator=generator)
        objective = objective + ramp * settings['contrast_weight'] * contrast
        report['contrast'] = float(contrast.detach())
    if distill_on:
        from src.training.research_teacher import spatial_distillation
        distillation = spatial_distillation(styled.hidden_states[1], teacher_features, labels)
        objective = objective + ramp * settings['s5']['weight'] * distillation
        report['distillation'] = float(distillation.detach())
    if not torch.isfinite(objective):
        raise RuntimeError('Non-finite styled segmentation or feature loss')
    scaler.scale(objective / divisor).backward()
    report.update(objective=.5 * clean_value + float(objective.detach()),
                  styled_segmentation=float(styled_loss.detach()))
    return report


def feature_epoch_report(rows, strategy, source_presentations, styled_presentations):
    def mean(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    paired = sum(row['paired'] for row in rows)
    result = dict(arm=strategy, paired_batches=paired, total_batches=len(rows),
                source_presentations=source_presentations, styled_presentations=styled_presentations,
                forward_calls=len(rows) + paired, clean_segmentation=mean('clean_segmentation'),
                styled_segmentation=mean('styled_segmentation'), covariance=mean('covariance'),
                contrast=mean('contrast'))
    if strategy == 's4':
        result['fourier_batches'] = sum(row.get('fourier', False) for row in rows)
    if strategy == 's5':
        result['distillation'] = mean('distillation')
        result['teacher_forwards'] = paired
    return result
