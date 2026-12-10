"""Fast, resumable, transactional SemSHADE v3.1 trainer for Kaggle T4 & local GPUs.

Supports all 3 matched-parameter (~26.5M-27.4M) architecture families symmetrically:
- SegFormer-B2 (27.36M / 27.36M train, Hierarchical ViT, ImageNet-1k)
- DINOv2-S/14 + Freq-Rein (26.52M / 4.46M train, Frozen VFM + PEFT, LVD-142M)
- DeepLabV3+ ResNet-50 (26.70M / 26.70M train, Pure CNN, ImageNet-1k — original SHADE backbone)

Key v3.1 refinements (calibrated from v3.0 Kaggle diagnostics):
1. Mask-free physically-grounded adverse-weather augmentation (no GT boundary shortcut).
2. Post-LayerNorm tap SHM on DINOv2 (preserves 100% of frozen LVD-142M backbone geometry).
3. Gentle style blending (`blend_range=[0.15, 0.40]`, `shm_prob=0.5`) & confidence-gated EMA-SC
   (`sc_weight=0.20`, `T=1.0`, `clean_loss_weight=0.65`) so source accuracy stays anchored.
4. Microbatch schedule (`all_paired` | `alternating_2` | `mixed_4`) so every arm finishes ALL 40
   epochs + full evaluation comfortably inside ONE 12-hour Kaggle T4 session.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Dinov2Config, Dinov2Model
import yaml

from src.data.dataset import ManifestSegmentationDataset, evaluation_collate
from src.data.rare_class_sampling import RareClassSampler, build_rcs_index
from src.evaluation.runner import evaluate_model
from src.models.registry import build_model, load_checkpoint, parameter_report
from src.research.semshade import (
    OnlineStyleBank,
    forward_deeplab_with_shm,
    forward_dinov2_with_shm,
    forward_segformer_with_shm,
    haar_frequency_perturb,
)
from src.research.shade_losses import (
    VFMRelationalRetrospection,
    cosine_retrospection_consistency,
    ema_style_consistency,
    style_consistency,
)
from src.training.checkpoints import recover_run, save_transactional
from src.training.losses import make_criterion
from src.training.optim import make_optimizer
from src.utils.artifacts import load_training_state, write_json


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@torch.no_grad()
def _update_ema(ema_model, student_model, step, max_decay=0.995):
    alpha = min(float(max_decay), 1.0 - 1.0 / float(step + 10))
    for ema_p, stu_p in zip(ema_model.parameters(), student_model.parameters()):
        if stu_p.requires_grad:
            ema_p.data.mul_(alpha).add_(stu_p.data, alpha=1.0 - alpha)
        else:
            ema_p.data.copy_(stu_p.data)
    for ema_b, stu_b in zip(ema_model.buffers(), student_model.buffers()):
        ema_b.data.copy_(stu_b.data)


@torch.no_grad()
def _extract_dinov2_spatial(vfm_model, pixel_values):
    """Extract frozen DINOv2-Small spatial feature map (B x 384 x Hg x Wg)."""
    ps = int(vfm_model.config.patch_size)
    h, w = pixel_values.shape[-2:]
    pad_h = (ps - h % ps) % ps
    pad_w = (ps - w % ps) % ps
    x = F.pad(pixel_values, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else pixel_values
    gh, gw = x.shape[-2] // ps, x.shape[-1] // ps
    num_prefix = 1 + int(getattr(vfm_model.config, "num_register_tokens", 0))
    out = vfm_model(pixel_values=x)
    tokens = out.last_hidden_state[:, num_prefix:, :]
    return tokens.transpose(1, 2).reshape(x.shape[0], -1, gh, gw).contiguous()


@torch.no_grad()
def _extract_resnet_high(resnet_encoder, pixel_values):
    """Extract stride-16 ResNet-50 layer4 feature map for ImageNet RC."""
    x = resnet_encoder.maxpool(resnet_encoder.relu(resnet_encoder.bn1(resnet_encoder.conv1(pixel_values))))
    x = resnet_encoder.layer1(x)
    x = resnet_encoder.layer2(x)
    x = resnet_encoder.layer3(x)
    return resnet_encoder.layer4(x)


def _pad_labels_to_patch(labels, patch_size):
    ps = int(patch_size)
    h, w = labels.shape[-2:]
    pad_h = (ps - h % ps) % ps
    pad_w = (ps - w % ps) % ps
    if pad_h or pad_w:
        return F.pad(labels, (0, pad_w, 0, pad_h), mode="constant", value=255)
    return labels


def _build_reference_encoder(cfg, device, qa=False):
    rc_kind = cfg["method"].get("rc_kind", "none")
    model_name = cfg["model"]["name"]
    if rc_kind in ("none", "self_vfm_cosine"):
        return None, None
    if rc_kind == "imagenet_cosine":
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg["seed"])
            ref_full = build_model(cfg)
            if model_name == "segformer_b2":
                ref = deepcopy(ref_full.segformer).to(device).eval().requires_grad_(False)
            elif model_name == "deeplabv3plus_resnet50":
                ref = deepcopy(ref_full.encoder).to(device).eval().requires_grad_(False)
            else:
                raise ValueError(f"imagenet_cosine unsupported for model {model_name}")
            del ref_full
        return ref, None
    if rc_kind == "dinov2_relational":
        if qa:
            vfm = Dinov2Model(
                Dinov2Config(
                    hidden_size=48,
                    num_hidden_layers=2,
                    num_attention_heads=3,
                    mlp_ratio=2,
                    patch_size=14,
                    image_size=56,
                )
            )
            teacher_dim = 48
        else:
            vfm = Dinov2Model.from_pretrained(cfg["method"].get("rc_backbone", "facebook/dinov2-small"))
            teacher_dim = int(vfm.config.hidden_size)
        vfm = vfm.to(device).eval().requires_grad_(False)
        student_dim = 512 if model_name == "segformer_b2" else (2048 if model_name == "deeplabv3plus_resnet50" else 384)
        vfm_rc = VFMRelationalRetrospection(student_dim=student_dim, teacher_dim=teacher_dim).to(device)
        return vfm, vfm_rc
    raise ValueError(f"Unknown rc_kind: {rc_kind}")


def _microbatch_mode(schedule, batch_idx, batches, paired_view, qa):
    """Select per-microbatch compute mode ('clean', 'styled', or 'paired')."""
    if not paired_view:
        return "clean"
    if qa and batch_idx == batches - 1:
        # Ensure short CPU QA tests always exercise full paired SHM + SC + RC path.
        return "paired"
    if schedule == "all_paired":
        return "paired"
    if schedule == "alternating_2":
        return "paired" if (batch_idx % 2 == 1) else "clean"
    if schedule == "mixed_4":
        slot = batch_idx % 4
        if slot == 3:
            return "paired"
        if slot == 2:
            return "styled"
        return "clean"
    raise ValueError(f"Unknown microbatch_schedule: {schedule}")


def _forward_styled(model, model_name, x_styled, labels, style_bank, *, shm_mode, shm_stages, use_haar, blend_range, apply_prob, need_hidden, seed):
    if shm_mode in ("global_shm", "cc_shm"):
        if model_name == "segformer_b2":
            return forward_segformer_with_shm(
                model, x_styled, labels, style_bank,
                mode=shm_mode, stages=shm_stages, use_haar=use_haar,
                blend_range=blend_range, apply_prob=apply_prob, seed=seed,
            )
        if model_name == "dinov2_s_rein":
            return forward_dinov2_with_shm(
                model, x_styled, labels, style_bank,
                mode=shm_mode, stages=shm_stages, use_haar=use_haar,
                blend_range=blend_range, apply_prob=apply_prob, seed=seed,
            )
        if model_name == "deeplabv3plus_resnet50":
            return forward_deeplab_with_shm(
                model, x_styled, labels, style_bank,
                mode=shm_mode, stages=shm_stages, use_haar=use_haar,
                blend_range=blend_range, apply_prob=apply_prob, seed=seed,
            )
        raise ValueError(f"Feature SHM unsupported for model {model_name}")
    return model(pixel_values=x_styled, output_hidden_states=need_hidden, return_dict=True)


def train_v3_run(cfg, stop_after=None, qa=False, session_deadline=None, on_epoch_done=None):
    """Run or resume a single SemSHADE v3/v3.1 experiment arm cleanly."""
    if bool(cfg.get("_qa", False)) != bool(qa):
        raise ValueError("CPU QA must be explicitly marked via _qa=True")

    root = Path(cfg["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError("Preserve original resume config/horizon")

    start = recover_run(root)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not qa:
        raise ValueError("Enable CUDA GPU for production training; CPU is reserved for QA")

    method = cfg["method"]
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    model_name = cfg["model"]["name"]
    epochs = int(train_cfg["epochs"])

    # 1. Source datasets (zero target access).
    use_optical = bool(method.get("optical_weather", False))
    paired_view = bool(
        method.get(
            "paired_view",
            use_optical or method.get("shm_mode", "none") != "none" or float(method.get("sc_weight", 0.0)) > 0,
        )
    )
    paired_style = cfg.get("source_style_baseline") if (paired_view and not use_optical) else None
    train_ds = ManifestSegmentationDataset(
        data_cfg["train_manifest"],
        data_cfg["image_size"],
        training=True,
        augment=data_cfg["augment"],
        preprocessing=data_cfg.get("preprocessing"),
        seed=seed,
        paired_style=paired_style,
        optical_weather={} if (paired_view and use_optical) else None,
    )
    val_ds = ManifestSegmentationDataset(
        data_cfg["val_manifest"],
        data_cfg["image_size"],
        training=False,
        native_labels=True,
        preprocessing=data_cfg.get("preprocessing"),
    )

    sampler = None
    if bool(method.get("use_rcs", False)):
        rcs_cache = root / "rcs_index.json"
        rcs_index = build_rcs_index(
            data_cfg["train_manifest"],
            train_ds.items,
            cache_path=rcs_cache,
            min_pixels=16 if qa else 500,
        )
        sampler = RareClassSampler(
            rcs_index,
            temperature=float(method.get("rcs_temperature", 0.25)),
            rcs_prob=float(method.get("rcs_prob", 0.35)),
            seed=seed,
        )

    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        worker_init_fn=_seed_worker,
        drop_last=bool(train_cfg.get("drop_last", True)),
        pin_memory=(device.type == "cuda"),
    )
    if sampler is not None:
        train_loader = DataLoader(train_ds, sampler=sampler, shuffle=False, **loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs)

    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("val_batch_size", 4)),
        shuffle=False,
        num_workers=int(train_cfg["num_workers"]),
        collate_fn=evaluation_collate,
        pin_memory=(device.type == "cuda"),
    )

    batches = min(len(train_loader), int(train_cfg["max_steps"]) if train_cfg.get("max_steps") else len(train_loader))
    if batches < 1:
        raise ValueError("Empty training loader")

    # 2. Build student model, optional EMA teacher, and optional frozen reference / VFM-RC projector.
    model = (load_checkpoint(root / "last", model_name) if start else build_model(cfg)).to(device)
    if start:
        model.load_state_dict({k: v.clone() for k, v in model.state_dict().items()}, assign=True)

    use_ema = bool(method.get("use_ema", False))
    ema_model = deepcopy(model).to(device).eval().requires_grad_(False) if use_ema else None

    ref_encoder, vfm_rc_module = _build_reference_encoder(cfg, device, qa=qa)
    if method.get("rc_kind") == "self_vfm_cosine" and not getattr(model, "freeze_backbone", True):
        ref_encoder = deepcopy(model.backbone).to(device).eval().requires_grad_(False)
    extra_modules = (vfm_rc_module,) if vfm_rc_module is not None else ()

    criterion, provenance = make_criterion(cfg["loss"], [data_cfg["train_manifest"]])
    criterion = criterion.to(device)
    optimizer = make_optimizer(model, train_cfg, extra_modules=extra_modules)

    accumulation = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    horizon = math.ceil(batches / accumulation) * epochs
    warmup = min(int(train_cfg.get("warmup_steps", 0)), max(0, horizon - 1))
    poly_power = float(train_cfg.get("poly_power", 0.9))

    def schedule(step_idx):
        if warmup and step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        return max(0.0, 1.0 - float(step_idx - warmup) / float(max(1, horizon - warmup))) ** poly_power

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    shm_mode = method.get("shm_mode", "none")
    shm_stages = tuple(method.get("shm_stages", (0,)))
    shm_blend_range = tuple(float(v) for v in method.get("shm_blend_range", (0.15, 0.40)))
    shm_prob = float(method.get("shm_prob", 0.5))
    shm_extrapolate = float(method.get("shm_extrapolate", 0.10))
    style_bank = (
        OnlineStyleBank(stages=shm_stages, extrapolate=shm_extrapolate)
        if shm_mode in ("global_shm", "cc_shm")
        else None
    )

    global_step = 0
    best_miou = -math.inf
    best_epoch = None

    if start:
        state = load_training_state(root / "last/training_state.pt")
        if state["config"] != cfg:
            raise ValueError("Checkpoint config changed across resume")
        if use_ema and "student_state_dict" in state:
            ema_model.load_state_dict({k: v.clone() for k, v in model.state_dict().items()}, strict=True)
            model.load_state_dict(state["student_state_dict"], strict=True)
        if vfm_rc_module is not None and "vfm_rc_state_dict" in state:
            vfm_rc_module.load_state_dict(state["vfm_rc_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        global_step = int(state["global_step"])
        best_miou = float(state["best_miou"])
        best_epoch = state["best_epoch"]
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        generator.set_state(rng["loader"])
        if device.type == "cuda" and rng.get("cuda"):
            torch.cuda.set_rng_state_all(rng["cuda"])
    else:
        param_info = parameter_report(model)
        rc_kind_cfg = method.get("rc_kind", "none")
        write_json(
            root / "model_report.json",
            dict(
                arm=cfg.get("arm"),
                model=model_name,
                parameters=param_info,
                extra_train_only_params=sum(p.numel() for p in vfm_rc_module.parameters()) if vfm_rc_module else 0,
                external_teacher=method.get("rc_backbone") if rc_kind_cfg == "dinov2_relational" else "none",
                seed=seed,
                target_data_access="none",
                qa=qa,
            ),
        )

    write_json(config_path, cfg)
    write_json(root / "loss_provenance.json", provenance)

    eval_every = max(1, int(train_cfg.get("eval_every", 5)))
    sc_base = float(method.get("sc_weight", 0.0))
    sc_mode = method.get("sc_mode", ("ema_kl" if use_ema else "jsd") if sc_base > 0 else "none")
    sc_warmup = max(1, int(method.get("sc_warmup_epochs", 5)))
    sc_temp = float(method.get("sc_temperature", 1.0))
    sc_cb = bool(method.get("sc_class_balanced", False))
    sc_conf = float(method.get("sc_conf_threshold", 0.0))
    clean_loss_w = float(method.get("clean_loss_weight", 0.65))
    rc_weight = float(method.get("rc_weight", 0.0))
    rc_kind = method.get("rc_kind", "none")
    use_haar = bool(method.get("use_haar", False))
    ema_decay = float(method.get("ema_decay", 0.995))
    mb_schedule = method.get("microbatch_schedule", "all_paired")

    end_epoch = min(stop_after or epochs, epochs)
    recent_epoch_secs = []
    for epoch in range(start, end_epoch):
        if session_deadline is not None and recent_epoch_secs:
            est = max(recent_epoch_secs[-3:])
            if time.monotonic() + est * 1.35 + 600 > session_deadline:
                print("SESSION_DEADLINE_REACHED: stopping cleanly after committed epoch", flush=True)
                break
        started = time.monotonic()
        before_step = global_step
        train_ds.set_epoch(epoch)
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        if vfm_rc_module is not None:
            vfm_rc_module.train()

        # Linearly warm up style consistency so early noisy logits never collapse.
        sc_w = sc_base * min(1.0, float(epoch + 1) / float(sc_warmup)) if sc_base > 0 else 0.0

        losses, clean_ces, style_ces, scs, rcs = [], [], [], [], []
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp_enabled else nullcontext
        fp32_ctx = (lambda: torch.amp.autocast("cuda", enabled=False)) if amp_enabled else nullcontext

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= batches:
                break
            divisor = min(accumulation, batches - (batch_idx // accumulation) * accumulation)
            x_clean = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            has_styled = "styled_pixel_values" in batch
            mb_mode = _microbatch_mode(mb_schedule, batch_idx, batches, paired_view and has_styled, qa)

            x_styled = batch["styled_pixel_values"].to(device, non_blocking=True) if (has_styled and mb_mode != "clean") else x_clean
            if use_haar and shm_mode == "none" and has_styled and mb_mode != "clean":
                x_styled = haar_frequency_perturb(x_styled)

            need_hidden = (mb_mode == "paired") and rc_kind in ("imagenet_cosine", "dinov2_relational", "self_vfm_cosine")
            step_seed = seed + epoch * 100003 + batch_idx
            clean_out = None
            styled_out = None
            teacher_logits = None
            ref_feat = None

            with amp_ctx():
                if mb_mode in ("clean", "paired"):
                    clean_out = model(pixel_values=x_clean, output_hidden_states=need_hidden, return_dict=True)

                if mb_mode in ("styled", "paired"):
                    styled_out = _forward_styled(
                        model,
                        model_name,
                        x_styled,
                        labels,
                        style_bank,
                        shm_mode=shm_mode,
                        shm_stages=shm_stages,
                        use_haar=use_haar,
                        blend_range=shm_blend_range,
                        apply_prob=1.0 if qa else shm_prob,
                        need_hidden=need_hidden,
                        seed=step_seed,
                    )

                if mb_mode == "paired" and sc_w > 0 and sc_mode == "ema_kl" and ema_model is not None:
                    with torch.no_grad():
                        teacher_logits = ema_model(pixel_values=x_clean).logits

                if mb_mode == "paired" and rc_weight > 0 and styled_out is not None:
                    if rc_kind == "imagenet_cosine" and ref_encoder is not None:
                        with torch.no_grad():
                            if model_name == "segformer_b2":
                                ref_feat = ref_encoder(x_clean, output_hidden_states=True, return_dict=True).hidden_states[-1]
                            elif model_name == "deeplabv3plus_resnet50":
                                ref_feat = _extract_resnet_high(ref_encoder, x_clean)
                    elif rc_kind == "self_vfm_cosine":
                        anchor = ref_encoder if ref_encoder is not None else model.backbone
                        with torch.no_grad():
                            ref_feat = _extract_dinov2_spatial(anchor, x_clean)
                    elif rc_kind == "dinov2_relational" and ref_encoder is not None and vfm_rc_module is not None:
                        with torch.no_grad():
                            ref_feat = _extract_dinov2_spatial(ref_encoder, x_clean)

            # Compute all loss terms strictly in FP32 to avoid any FP16 reduction/softmax overflow.
            with fp32_ctx():
                zero = torch.tensor(0.0, device=device, dtype=torch.float32)
                clean_ce = criterion(clean_out.logits, labels) if clean_out is not None else zero
                styled_ce = criterion(styled_out.logits, labels) if styled_out is not None else zero

                sc_val = zero
                if mb_mode == "paired" and sc_w > 0 and styled_out is not None and sc_mode != "none":
                    if sc_mode == "ema_kl" and teacher_logits is not None:
                        sc_val = ema_style_consistency(
                            teacher_logits,
                            styled_out.logits,
                            labels,
                            temperature=sc_temp,
                            class_balanced=sc_cb,
                            conf_threshold=sc_conf,
                        )
                    elif clean_out is not None:
                        sc_val = style_consistency(clean_out.logits, styled_out.logits, labels)

                rc_val = zero
                if mb_mode == "paired" and rc_weight > 0 and clean_out is not None and styled_out is not None and ref_feat is not None:
                    if rc_kind == "imagenet_cosine":
                        rc_val = cosine_retrospection_consistency(
                            clean_out.hidden_states[-1], styled_out.hidden_states[-1], ref_feat, labels
                        )
                    elif rc_kind == "self_vfm_cosine":
                        rc_labels = _pad_labels_to_patch(labels, model.patch_size)
                        rc_val = cosine_retrospection_consistency(
                            clean_out.hidden_states[-1], styled_out.hidden_states[-1], ref_feat, rc_labels
                        )
                    elif rc_kind == "dinov2_relational" and vfm_rc_module is not None:
                        rc_val = vfm_rc_module(
                            clean_out.hidden_states[-1], styled_out.hidden_states[-1], ref_feat, labels
                        )

                if mb_mode == "clean":
                    seg_loss = clean_ce
                elif mb_mode == "styled":
                    seg_loss = styled_ce
                else:
                    seg_loss = clean_loss_w * clean_ce + (1.0 - clean_loss_w) * styled_ce
                objective = seg_loss + sc_w * sc_val + rc_weight * rc_val

            if not torch.isfinite(objective):
                raise RuntimeError(
                    f"Non-finite v3 objective at epoch {epoch+1} batch {batch_idx+1} "
                    f"(clean_ce={float(clean_ce.detach())}, styled_ce={float(styled_ce.detach())}, "
                    f"sc={float(sc_val.detach())}, rc={float(rc_val.detach())})"
                )

            scaler.scale(objective / divisor).backward()

            losses.append(float(objective.detach()))
            if clean_out is not None:
                clean_ces.append(float(clean_ce.detach()))
            if styled_out is not None:
                style_ces.append(float(styled_ce.detach()))
            if mb_mode == "paired":
                scs.append(float(sc_val.detach()))
                rcs.append(float(rc_val.detach()))

            if (batch_idx + 1) % accumulation == 0 or (batch_idx + 1) == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]], max_norm=5.0
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                    global_step += 1
                    if use_ema and ema_model is not None:
                        _update_ema(ema_model, model, global_step, max_decay=ema_decay)

        train_seconds = time.monotonic() - started

        # Fast scheduled validation on source Cityscapes val500 only (every N epochs + last 3 epochs).
        should_eval = ((epoch + 1) % eval_every == 0) or (epoch + 1 > epochs - 3) or (epoch + 1 == epochs) or qa
        eval_model = ema_model if (use_ema and ema_model is not None) else model
        val_metrics = (
            evaluate_model(eval_model, val_loader, device, 19, compute_loss=True, amp=amp_enabled)
            if should_eval
            else None
        )
        val_miou = float(val_metrics["miou"]) if val_metrics is not None else None
        improved = val_miou is not None and math.isfinite(val_miou) and val_miou > best_miou
        is_best = improved or (best_epoch is None)
        if improved:
            best_miou = val_miou
            best_epoch = epoch + 1
        elif best_epoch is None:
            best_epoch = epoch + 1

        record = dict(
            epoch=epoch + 1,
            train_loss=float(np.mean(losses)),
            clean_ce=float(np.mean(clean_ces)) if clean_ces else 0.0,
            styled_ce=float(np.mean(style_ces)) if style_ces else 0.0,
            sc=float(np.mean(scs)) if scs else 0.0,
            rc=float(np.mean(rcs)) if rcs else 0.0,
            sc_weight_active=sc_w,
            source_val_miou=val_miou,
            source_val_ce=val_metrics["cross_entropy"] if val_metrics is not None else None,
            global_step=global_step,
            lr=optimizer.param_groups[0]["lr"],
            qa=qa,
        )
        usage = dict(
            epoch=epoch + 1,
            optimizer_updates=global_step - before_step,
            train_seconds=train_seconds,
            epoch_seconds=time.monotonic() - started,
            device=str(device),
            train_images=len(train_ds),
            val_ran=should_eval,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        )
        for fname, row in (("history.jsonl", record), ("resources.jsonl", usage)):
            with (root / fname).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")

        # Save transactional checkpoint (deployable weights = EMA if enabled, else student).
        state = dict(
            config=cfg,
            epoch=epoch + 1,
            global_step=global_step,
            best_miou=best_miou,
            best_epoch=best_epoch,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            rng=dict(
                python=random.getstate(),
                numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                loader=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            ),
        )
        if use_ema and ema_model is not None:
            state["student_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if vfm_rc_module is not None:
            state["vfm_rc_state_dict"] = {k: v.detach().cpu() for k, v in vfm_rc_module.state_dict().items()}

        deploy_model = ema_model if (use_ema and ema_model is not None) else model
        save_transactional(deploy_model, root / "last", state)
        if is_best:
            best_meta = dict(
                config=cfg,
                epoch=epoch + 1,
                global_step=global_step,
                best_miou=best_miou,
                best_epoch=best_epoch,
            )
            save_transactional(deploy_model, root / "best", best_meta)
        recent_epoch_secs.append(usage["epoch_seconds"])

        print(
            json.dumps(
                dict(
                    epoch=f"{epoch+1}/{epochs}",
                    loss=round(record["train_loss"], 4),
                    clean_ce=round(record["clean_ce"], 4),
                    styled_ce=round(record["styled_ce"], 4),
                    sc=round(record["sc"], 4),
                    rc=round(record["rc"], 4),
                    src_val_miou=round(100.0 * val_miou, 2) if val_miou is not None else None,
                    train_s=round(train_seconds, 1),
                    epoch_s=round(usage["epoch_seconds"], 1),
                )
            ),
            flush=True,
        )
        if on_epoch_done is not None:
            on_epoch_done(epoch + 1)

    return best_miou


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--qa", action="store_true")
    args = parser.parse_args()
    cfg_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_v3_run(cfg_data, stop_after=args.stop_after_epoch, qa=args.qa)
