"""Text-driven feature styles, PØDA-inspired (Fahes et al., ICCV 2023, arXiv:2212.03241).

For a source image, take the frozen CLIP tokens after an early layer and look
for a new per-channel mean/std (AdaIN on patch tokens) such that, when the
modified tokens run through the remaining CLIP layers, the CLIP image embedding
moves towards the embedding of a prompt such as "driving at night".

Inputs are Cityscapes fit images and text only: no ACDC image, label or
statistic is read. The resulting (mean, std) bank is later used as a
training-time feature augmentation (see FoundationSegmenter.forward).

Differences from the paper, declared rather than hidden: ViT patch tokens
instead of ResNet layer-1 maps; Adam on (mean, std) of a whole batch at once;
reduced-resolution images for the optimization.
"""
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

DEFAULT_PROMPTS = ('driving at night', 'driving in fog', 'driving in rain', 'driving in snow')


def prompt_embeddings(config, prompts):
    """Normalized CLIP text embeddings from the same pinned checkpoint as the vision tower."""
    from transformers import CLIPModel, CLIPTokenizer
    from src.foundation.model import download_backbone
    folder, _, digest = download_backbone(config['backbone'])
    if config.get('backbone_sha256') not in (None, digest):
        raise ValueError('Text tower must come from the pinned CLIP checkpoint')
    model = CLIPModel.from_pretrained(folder).eval()
    tokens = CLIPTokenizer.from_pretrained(folder)(list(prompts), padding=True, return_tensors='pt')
    with torch.no_grad():
        return F.normalize(model.get_text_features(**tokens), dim=-1)


def run_from(backbone, tokens, start):
    for index in range(start, len(backbone.layers)):
        tokens = backbone.layer(index, tokens)
    return tokens


def optimize_batch(backbone, images, text, layer, steps=100, lr=0.05):
    """Return per-image (mean, std) of shape B×C that pull CLIP(image) towards `text` (C_text,)."""
    from src.foundation.model import adain_tokens
    with torch.no_grad():
        tokens, _ = backbone.embed(images)
        for index in range(layer):
            tokens = backbone.layer(index, tokens)
        patches = tokens[:, 1:].float()
        mean0, std0 = patches.mean(1), patches.std(1) + 1e-5
    mean = mean0.clone().requires_grad_(True)
    log_std = std0.log().clone().requires_grad_(True)  # Log-parameterized: std stays positive.
    optimizer = torch.optim.Adam([mean, log_std], lr=lr)
    target = F.normalize(text.float(), dim=-1)
    history = []
    for _ in range(steps):
        styled = adain_tokens(tokens, mean, log_std.exp())
        embedding = F.normalize(backbone.image_embedding(run_from(backbone, styled, layer)).float(), dim=-1)
        loss = (1 - embedding @ target).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return mean.detach(), log_std.detach().exp(), history


def build_style_bank(model, prompts, text_embeddings, fit_manifest, preprocessing, out, images_per_prompt=64,
                     batch_size=8, steps=100, lr=0.05, image_size=(256, 512), seed=42, device='cpu'):
    """Optimize styles for a seeded subset of fit images; write the bank + a provenance record."""
    from safetensors.torch import save_file
    from src.data.dataset import ManifestSegmentationDataset
    from src.utils.artifacts import sha256_file, write_json
    out = Path(out)
    if out.exists():
        raise ValueError('Preserve the existing style bank')
    dataset = ManifestSegmentationDataset(fit_manifest, image_size, training=False, preprocessing=preprocessing)
    if any(r['domain'] != 'cityscapes' or r['split'] != 'train' for r in dataset.items):
        raise ValueError('Style optimization may only read Cityscapes fit images')
    if len(prompts) != len(text_embeddings):
        raise ValueError('One embedding per prompt')
    if len(dataset) < images_per_prompt*len(prompts):
        raise ValueError('Not enough fit images for the requested bank')
    backbone = model.backbone.to(device).eval()
    layer = model.config_dict['text_styles']['layer']
    order = list(range(len(dataset))); random.Random(f'text-styles:{seed}').shuffle(order)
    means, stds, records = [], [], []
    for p, (prompt, text) in enumerate(zip(prompts, text_embeddings)):
        chosen = order[p*images_per_prompt:(p + 1)*images_per_prompt]
        for start in range(0, len(chosen), batch_size):
            images = torch.stack([dataset[i]['pixel_values'] for i in chosen[start:start + batch_size]]).to(device)
            mean, std, history = optimize_batch(backbone, images, text.to(device), layer, steps, lr)
            means.append(mean.cpu()); stds.append(std.cpu())
            records.append(dict(prompt=prompt, images=[dataset.items[i]['image'] for i in chosen[start:start + batch_size]],
                first_loss=history[0], last_loss=history[-1]))
            print(f'style bank: {prompt!r} batch {start//batch_size + 1}: CLIP distance {history[0]:.4f} -> {history[-1]:.4f}', flush=True)
    out.mkdir(parents=True)
    bank = dict(mean=torch.cat(means).contiguous(), std=torch.cat(stds).contiguous())
    save_file(bank, str(out/'styles.safetensors'))
    write_json(out/'styles.json', dict(prompts=list(prompts), count=int(bank['mean'].shape[0]), layer=layer,
        images_per_prompt=images_per_prompt, steps=steps, lr=lr, image_size=list(image_size), seed=seed,
        fit_manifest_sha256=sha256_file(fit_manifest), styles_sha256=sha256_file(out/'styles.safetensors'),
        target_data_access='none (text prompts only)', batches=records))
    return bank


def load_style_bank(folder):
    from safetensors.torch import load_file
    from src.utils.artifacts import sha256_file
    folder = Path(folder)
    meta = json.loads((folder/'styles.json').read_text(encoding='utf-8'))
    if sha256_file(folder/'styles.safetensors') != meta['styles_sha256']:
        raise ValueError('Style bank changed after creation')
    bank = load_file(str(folder/'styles.safetensors'))
    return bank['mean'], bank['std'], meta
