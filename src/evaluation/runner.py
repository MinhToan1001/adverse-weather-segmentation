"""Native 19-class evaluation of all model families (whole-image & sliding-window + optional MS-TTA).

Supports:
- segformer (SegFormer-B0/B2, WeatherSeg-B0)
- deeplabv3plus (DeepLabV3+ ResNet-50)
- segnext (SegNeXt-B)
- foundation (DINOv2-B/CLIP-B FoundationSegmenter)
- dinov2_s_rein (Matched-parameter DINOv2-S/14 + Freq-Rein for SemSHADE v3.1)
"""
from collections import Counter
from itertools import islice
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import ManifestSegmentationDataset, evaluation_collate
from src.data.labels import PALETTE
from src.data.preparation import resolve_data_path
from src.data.preprocessing import ImagePreprocessor
from src.evaluation.calibration import CalibrationBins
from src.evaluation.metrics import confusion_matrix, scores
from src.evaluation.semantic import native_logits
from src.evaluation.sliding_window import sliding_window_logits
from src.models.registry import load_checkpoint, parameter_report
from src.utils.artifacts import sha256_file, write_json


SUPPORTED_FAMILIES = ('segformer', 'deeplabv3plus', 'segnext', 'foundation', 'dinov2_s_rein')


def evaluate_model(model, loader, device, n=19, compute_loss=False, amp=False, prediction_callback=None):
    """Fast batched native evaluation loop for training validation & tests."""
    model.eval()
    domain_confusions = {}
    loss_totals = {}
    use_amp = bool(amp) and str(device).startswith('cuda')
    with torch.inference_mode():
        for batch in loader:
            pixels = batch['pixel_values'].to(device, non_blocking=True)
            if use_amp:
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(pixel_values=pixels).logits
            else:
                logits = model(pixel_values=pixels).logits
            labels = batch['labels']
            domains = batch['domain']
            for idx, (target, domain) in enumerate(zip(labels, domains)):
                sample_logits = logits[idx : idx + 1].float()
                if 'fit_box' in batch:
                    sample_logits = F.interpolate(
                        sample_logits, size=pixels.shape[-2:], mode='bilinear', align_corners=False
                    )
                    top, left, height, width = batch['fit_box'][idx]
                    sample_logits = sample_logits[:, :, top : top + height, left : left + width]
                sample_logits = F.interpolate(
                    sample_logits, size=target.shape[-2:], mode='bilinear', align_corners=False
                )
                if compute_loss:
                    valid_pixels = int((target != 255).sum())
                    total, count = loss_totals.get(domain, (0.0, 0))
                    if valid_pixels:
                        loss = F.cross_entropy(
                            sample_logits, target.unsqueeze(0).to(device), ignore_index=255, reduction='sum'
                        )
                        if not torch.isfinite(loss):
                            raise RuntimeError('Non-finite validation loss')
                        total += float(loss)
                    loss_totals[domain] = (total, count + valid_pixels)
                pred = sample_logits.argmax(1)[0].cpu()
                conf = confusion_matrix(pred, target, n)
                if prediction_callback is not None:
                    prediction_callback(domain, pred, target, conf)
                domain_confusions.setdefault(domain, torch.zeros((n, n), dtype=torch.int64))
                domain_confusions[domain] += conf

    result = {'by_domain': {}}
    all_conf = []
    for domain, conf in sorted(domain_confusions.items()):
        d_res = scores(conf)
        if compute_loss:
            total, count = loss_totals[domain]
            d_res.update(cross_entropy=total / count if count else None, loss_valid_pixels=count)
        result['by_domain'][domain] = d_res
        all_conf.append(conf)
    overall = scores(torch.stack(all_conf).sum(0)) if all_conf else scores(torch.zeros((n, n)))
    result.update(overall)
    if compute_loss:
        count = sum(v[1] for v in loss_totals.values())
        total = sum(v[0] for v in loss_totals.values())
        result.update(cross_entropy=total / count if count else None, loss_valid_pixels=count)
    return result


@torch.inference_mode()
def benchmark_pure_latency(model, input_hw=(512, 1024), device='cuda', warmup=5, runs=20, amp=False):
    """Measure isolated forward-only latency (median/p95 ms) and peak VRAM."""
    model.eval()
    is_cuda = str(device).startswith('cuda')
    dummy = torch.randn(1, 3, int(input_hw[0]), int(input_hw[1]), device=device)
    use_amp = bool(amp) and is_cuda

    for _ in range(warmup):
        if use_amp:
            with torch.autocast('cuda', dtype=torch.float16):
                _ = model(pixel_values=dummy)
        else:
            _ = model(pixel_values=dummy)
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    times_ms = []
    for _ in range(runs):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if use_amp:
            with torch.autocast('cuda', dtype=torch.float16):
                _ = model(pixel_values=dummy)
        else:
            _ = model(pixel_values=dummy)
        if is_cuda:
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(times_ms))
    return {
        'input_hw': list(input_hw),
        'amp': use_amp,
        'median_ms': round(median_ms, 2),
        'p95_ms': round(float(np.percentile(times_ms, 95)), 2),
        'fps': round(1000.0 / max(median_ms, 1e-6), 2),
        'peak_vram_mb': round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if is_cuda else None,
    }


def native_probabilities(model, batch, family, device):
    target = batch['labels'][0]
    result = model(pixel_values=batch['pixel_values'].to(device))
    logits = native_logits(result, 0, batch['pixel_values'].shape[-2:], batch['fit_box'][0], target.shape, family)
    if logits.shape != (1, 19, *target.shape) or not torch.isfinite(logits).all():
        raise ValueError('Invalid native model output')
    return logits.softmax(1)


def predict_native(model, batch, family, device, *, secondary=None):
    probability = native_probabilities(model, batch, family, device)
    if secondary is not None:
        probability.add_(native_probabilities(secondary, batch, family, device)).mul_(0.5)
    return probability.max(1)


def evaluate(
    checkpoint,
    family,
    manifest,
    out,
    canvas=(512, 1024),
    device=None,
    expected_counts=None,
    expected_split=None,
    *,
    warmup_samples=0,
    secondary_checkpoint=None,
    sliding_window=False,
    window_hw=None,
    stride_hw=None,
    short_edge=768,
    amp=False,
    tta_scales=None,
    tta_flip=False,
):
    out = Path(out)
    if out.exists():
        raise ValueError('Preserve existing evaluation')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ds = ManifestSegmentationDataset(manifest, canvas, native_labels=True, allow_target_train=True)
    if expected_counts and Counter(r['domain'] for r in ds.items) != expected_counts:
        raise ValueError('Incomplete evaluation split')
    if expected_split and any(r['split'] != expected_split for r in ds.items):
        raise ValueError('Wrong evaluation split')

    checkpoint_names = {
        'segformer': None,
        'deeplabv3plus': 'deeplabv3plus_resnet50',
        'segnext': 'segnext_b',
        'dinov2_s_rein': 'dinov2_s_rein',
    }
    if family == 'foundation':
        from src.foundation.model import FoundationSegmenter
        model = FoundationSegmenter.from_pretrained(checkpoint)
    elif family in checkpoint_names:
        model = load_checkpoint(checkpoint, checkpoint_names[family])
    else:
        raise ValueError('Unsupported model family')
    model = model.to(device).eval()
    if model.config.num_labels != 19:
        raise ValueError('Need19classes')

    secondary = None
    if secondary_checkpoint is not None:
        if family != 'segformer':
            raise ValueError('This ensemble requires two SegFormer-B2 checkpoints')
        secondary = load_checkpoint(secondary_checkpoint, 'segformer_b2').to(device).eval()

    out.mkdir(parents=True)
    (out / 'confusions').mkdir()
    (out / 'panels').mkdir()
    sha = sha256_file
    shutil.copy2(manifest, out / 'manifest.csv')
    weights = Path(checkpoint) / (
        'model.safetensors' if (Path(checkpoint) / 'model.safetensors').exists() else 'pytorch_model.bin'
    )
    param_info = parameter_report(model)
    win = tuple(window_hw) if window_hw is not None else tuple(canvas)
    stride = tuple(stride_hw) if stride_hw is not None else (int(win[0] * 0.75), int(win[1] * 0.5))

    state = dict(
        status='started',
        family=family,
        checkpoint_sha256=sha(weights),
        config_sha256=sha(Path(checkpoint) / 'config.json'),
        manifest_sha256=sha(manifest),
        image_size=list(canvas),
        inference_mode='sliding_window' if sliding_window else 'whole_image',
        window_hw=list(win) if sliding_window else None,
        stride_hw=list(stride) if sliding_window else None,
        short_edge=short_edge if sliding_window else None,
        tta=bool(tta_flip or (tta_scales and len(tta_scales) > 1)),
        tta_scales=list(tta_scales) if tta_scales else None,
        tta_flip=bool(tta_flip),
        dtype='float16_amp' if (amp and str(device).startswith('cuda')) else 'float32',
        device=str(device),
        parameters=param_info['total'],
        trainable_parameters=param_info['trainable'],
        model_implementation=f'{type(model).__module__}.{type(model).__name__}',
        torch=torch.__version__,
        scope='shared geometry; not upstream paper inference reproduction',
    )
    if secondary is not None:
        extra = Path(secondary_checkpoint)
        state.update(
            secondary_checkpoint_sha256=sha(extra / 'model.safetensors'),
            secondary_config_sha256=sha(extra / 'config.json'),
            ensemble='equal_native_probability_mean',
            parameters=state['parameters'] + parameter_report(secondary)['total'],
        )

    is_cuda = str(device).startswith('cuda')
    if is_cuda:
        state['gpu_name'] = torch.cuda.get_device_name(device)
    if sliding_window or family == 'dinov2_s_rein':
        state['pure_latency'] = benchmark_pure_latency(
            model, input_hw=win, device=device, warmup=5 if is_cuda else 1, runs=20 if is_cuda else 2, amp=amp
        )

    loader = DataLoader(ds, batch_size=1, collate_fn=evaluation_collate, num_workers=0)
    if warmup_samples and not sliding_window:
        if not 0 < warmup_samples <= len(ds):
            raise ValueError('Warmup count must fit the evaluation manifest')
        if is_cuda:
            torch.cuda.synchronize(device)
        started_warmup = time.perf_counter()
        with torch.inference_mode():
            for batch in islice(loader, warmup_samples):
                predict_native(model, batch, family, device, secondary=secondary)
        if is_cuda:
            torch.cuda.synchronize(device)
        state.update(warmup_samples=warmup_samples, warmup_seconds=time.perf_counter() - started_warmup)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    write_json(out / 'run-state.json', state)

    preprocessor = ImagePreprocessor(win) if sliding_window else None
    stats = {}
    confusions = {}
    seen = set()
    started = time.perf_counter()
    count = 0

    with torch.inference_mode():
        if sliding_window:
            for row in ds.items:
                domain = row['domain']
                with Image.open(resolve_data_path(row['mask'])) as opened_mask:
                    target = torch.from_numpy(np.asarray(opened_mask, dtype=np.int64).copy())
                with Image.open(resolve_data_path(row['image'])) as opened_img:
                    rgb_img = opened_img.convert('RGB')
                logits = sliding_window_logits(
                    model,
                    rgb_img,
                    device=device,
                    window_hw=win,
                    stride_hw=stride,
                    short_edge=short_edge,
                    amp=amp,
                    preprocessor=preprocessor,
                    tta_scales=tta_scales,
                    tta_flip=tta_flip,
                )
                prob = logits.softmax(1)
                if secondary is not None:
                    sec_logits = sliding_window_logits(
                        secondary,
                        rgb_img,
                        device=device,
                        window_hw=win,
                        stride_hw=stride,
                        short_edge=short_edge,
                        amp=amp,
                        preprocessor=preprocessor,
                        tta_scales=tta_scales,
                        tta_flip=tta_flip,
                    )
                    prob.add_(sec_logits.softmax(1)).mul_(0.5)
                confidence, prediction = prob.max(1)
                confidence = confidence[0].cpu().numpy()
                prediction = prediction[0].cpu()
                conf = confusion_matrix(prediction, target, 19)
                np.save(out / 'confusions' / f'{count:04d}.npy', conf.numpy(), allow_pickle=False)
                confusions.setdefault(domain, torch.zeros((19, 19), dtype=torch.int64))
                confusions[domain] += conf
                stats.setdefault(domain, CalibrationBins())
                stats[domain].update(confidence, prediction.numpy(), target.numpy())
                if domain not in seen:
                    seen.add(domain)
                    _save_eval_panel(out / 'panels' / (domain + '.png'), rgb_img, target, prediction, confidence)
                count += 1
                if count % 50 == 0:
                    print(f'Evaluation {out.name}: {count}/{len(ds)}', flush=True)
        else:
            for batch in loader:
                target = batch['labels'][0]
                domain = batch['domain'][0]
                confidence, prediction = predict_native(model, batch, family, device, secondary=secondary)
                confidence = confidence[0].cpu().numpy()
                prediction = prediction[0].cpu()
                conf = confusion_matrix(prediction, target, 19)
                np.save(out / 'confusions' / f'{count:04d}.npy', conf.numpy(), allow_pickle=False)
                confusions.setdefault(domain, torch.zeros((19, 19), dtype=torch.int64))
                confusions[domain] += conf
                stats.setdefault(domain, CalibrationBins())
                stats[domain].update(confidence, prediction.numpy(), target.numpy())
                if domain not in seen:
                    seen.add(domain)
                    rgb = Image.open(resolve_data_path(ds.items[count]['image'])).convert('RGB')
                    _save_eval_panel(out / 'panels' / (domain + '.png'), rgb, target, prediction, confidence)
                count += 1
                if count % 50 == 0:
                    print(f'Evaluation {out.name}: {count}/{len(ds)}', flush=True)

    total = sum(confusions.values())
    report = scores(total)
    report.update(
        n_images=count,
        by_domain={
            d: dict(scores(c), n_images=sum(r['domain'] == d for r in ds.items), calibration=stats[d].report())
            for d, c in confusions.items()
        },
        evaluation_seconds=time.perf_counter() - started,
        checkpoint_sha256=state['checkpoint_sha256'],
        parameters=state['parameters'],
        trainable_parameters=state['trainable_parameters'],
        inference_mode=state['inference_mode'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if is_cuda else None,
        timing_scope='Includes data I/O, native metrics, calibration, cache and panels; not pure inference FPS',
    )
    if 'pure_latency' in state:
        report['pure_latency'] = state['pure_latency']
    pooled = CalibrationBins()
    for bins in stats.values():
        for key in ('count', 'confidence', 'correct', 'accepted', 'accepted_correct'):
            setattr(pooled, key, getattr(pooled, key) + getattr(bins, key))
    report['calibration'] = pooled.report()
    write_json(out / 'metrics.json', report)
    cache_hashes = {str(p.relative_to(out)): sha(p) for p in sorted((out / 'confusions').glob('*.npy'))}
    write_json(
        out / 'run-state.json',
        dict(state, status='complete', n_images=count, cache_sha256=cache_hashes, metrics_sha256=sha(out / 'metrics.json')),
    )
    del model, secondary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _save_eval_panel(dest, rgb, target, prediction, confidence):
    truth = np.full((*target.shape, 3), 35, dtype=np.uint8)
    valid = target.numpy() != 255
    truth[valid] = PALETTE[target.numpy()[valid]]
    error = (prediction.numpy() != target.numpy()) & valid
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    panels = [rgb, truth, PALETTE[prediction.numpy()], confidence, error]
    for ax, p, title in zip(axes, panels, ['RGB', 'GT', 'Prediction', 'Confidence', 'Error; void excluded']):
        if title == 'Confidence':
            shown = ax.imshow(p, cmap='magma', vmin=0, vmax=1)
            fig.colorbar(shown, ax=ax, fraction=0.04, pad=0.02)
        elif title.startswith('Error'):
            colors = plt.get_cmap('gray').with_extremes(bad='#808080')
            ax.imshow(np.where(valid, p.astype(float), np.nan), cmap=colors, vmin=0, vmax=1)
        else:
            ax.imshow(p)
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)
