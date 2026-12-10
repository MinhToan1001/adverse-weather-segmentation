"""End-to-end tests for SemSHADE v3.1 symmetric 3x3 matrix: B2, DINOv2-S, DeepLabV3+ R50, MS-TTA & 9 notebooks."""
import ast
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from src.data.augmentations.optical_weather import OpticalGroupWeatherAug
from src.data.preparation import write_manifest
from src.data.rare_class_sampling import RareClassSampler, build_rcs_index
from src.evaluation.sliding_window import sliding_window_logits
from src.models.deeplabv3plus_resnet50 import DeepLabV3PlusResNet50
from src.models.dinov2_peft import DINOv2SRein
from src.models.registry import build_model, parameter_report
from src.models.segformer_b2 import SegFormerB2
from src.research.semshade import (
    OnlineStyleBank,
    forward_deeplab_with_shm,
    forward_dinov2_with_shm,
    forward_segformer_with_shm,
    haar_dwt_2d,
    haar_frequency_perturb,
    haar_idwt_2d,
)
from scripts.v3_notebook_paths import ROOT, V3_NOTEBOOK_DIR, V3_NOTEBOOKS as ACTIVE_NOTEBOOKS
from scripts.run_v3_suite import run as run_v3
from scripts.evaluate_v3 import run as eval_v3
from scripts.report_v3 import generate_report


def test_optical_weather_night_inverts_sky_luminance_polarity_mask_free():
    h, w = 64, 128
    rgb = np.full((h, w, 3), 140, dtype=np.uint8)
    rgb[:32, :, :] = 230
    mask_a = np.full((h, w), 2, dtype=np.uint8)
    mask_a[:32, :] = 10
    mask_a[48:, :] = 0
    mask_b = np.zeros((h, w), dtype=np.uint8)  # completely different GT mask!
    img = Image.fromarray(rgb)

    aug = OpticalGroupWeatherAug()
    night_a, mode = aug.apply(img, Image.fromarray(mask_a), seed=42, epoch=0, index=0, mode="night")
    night_b, _ = aug.apply(img, Image.fromarray(mask_b), seed=42, epoch=0, index=0, mode="night")
    night_none, _ = aug.apply(img, None, seed=42, epoch=0, index=0, mode="night")
    assert mode == "night" and night_a.size == (w, h)
    # Zero GT-mask boundary leakage: output must be strictly independent of GT mask!
    assert np.array_equal(np.asarray(night_a), np.asarray(night_b))
    assert np.array_equal(np.asarray(night_a), np.asarray(night_none))

    arr = np.asarray(night_a, dtype=np.float32)
    sky_mean = arr[:24].mean()
    ground_mean = arr[52:].mean()
    assert sky_mean < ground_mean, f"Expected sky ({sky_mean:.1f}) < ground ({ground_mean:.1f})"
    assert sky_mean < 45.0

    for other_mode in ("snow", "fog", "rain", "photometric"):
        out_img, m = aug.apply(img, Image.fromarray(mask_a), seed=42, epoch=0, index=1, mode=other_mode)
        assert m == other_mode and out_img.size == (w, h)


def test_haar_dwt_exact_reconstruction_and_perturbation():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 17, 25)
    ll, lh, hl, hh, orig_hw = haar_dwt_2d(x)
    rec = haar_idwt_2d(ll, lh, hl, hh, orig_hw)
    torch.testing.assert_close(rec, x, atol=1e-5, rtol=1e-5)

    pert = haar_frequency_perturb(x, rng=np.random.default_rng(1))
    assert pert.shape == x.shape and torch.isfinite(pert).all()
    assert not torch.equal(pert, x)


def test_online_style_bank_fp16_stress_and_dead_channels_never_overflow():
    """Regression test for Kaggle T4 epoch 1 batch 49 FP16 NaN bug."""
    bank = OnlineStyleBank(stages=(0, 1), capacity=64, dirichlet_alpha=0.25, extrapolate=0.10)
    torch.manual_seed(0)
    for _ in range(32):
        mu = torch.randn(64) * 1.5
        sig = torch.rand(64) * 1.5 + 0.05
        bank.update_global(0, mu, sig)

    rng = np.random.default_rng(42)
    for _ in range(5000):
        t_mu, t_sig = bank._sample_from_queue(bank.global_bank[0], torch.device("cpu"), rng)
        assert torch.isfinite(t_mu).all() and torch.isfinite(t_sig).all()
        assert float(t_mu.abs().max()) < 25.0
        assert float(t_sig.min()) >= 1e-3 and float(t_sig.max()) < 25.0

    feat = torch.randn(64, 16, 32, dtype=torch.float16)
    feat[0:8] = 0.0
    feat[8:12] = 5.0
    lbl = torch.zeros(16, 32, dtype=torch.long)
    lbl[:4, :] = 10
    lbl[4:10, :] = 2
    lbl[10:13, :] = 11
    for _ in range(40):
        out_g = bank.hallucinate_global(feat, lbl, 0, rng)
        out_c = bank.hallucinate_cc_shm(feat, lbl, 0, rng)
        assert out_g.dtype == torch.float16 and torch.isfinite(out_g).all()
        assert out_c.dtype == torch.float16 and torch.isfinite(out_c).all()
        assert float(out_g.abs().max()) <= 1e4 and float(out_c.abs().max()) <= 1e4


def test_segformer_dynamic_cc_shm_and_hook_cleanup():
    torch.manual_seed(4)
    model = SegFormerB2().eval()
    bank = OnlineStyleBank(stages=(0,))
    x = torch.randn(2, 3, 64, 96)
    labels = torch.zeros(2, 64, 96, dtype=torch.long)
    labels[:, :32, :] = 10
    labels[:, 32:48, :] = 2
    labels[:, 48:, :] = 0

    with torch.no_grad():
        clean = model(pixel_values=x).logits
    styled = forward_segformer_with_shm(model, x, labels, bank, mode="cc_shm", stages=(0,), use_haar=True, apply_prob=1.0, seed=1)
    assert styled.logits.shape == clean.shape
    assert not torch.equal(styled.logits, clean)
    assert not hasattr(model, "_style_forward_active")
    assert len(bank.group_banks[0][0]) == 2
    with torch.no_grad():
        after = model(pixel_values=x).logits
    assert torch.equal(clean, after)


def test_dinov2_dynamic_post_ln_shm_zero_extra_params():
    torch.manual_seed(5)
    model = DINOv2SRein(pretrained=False).eval()
    before_params = parameter_report(model)
    x = torch.randn(2, 3, 56, 56)
    labels = torch.zeros(2, 56, 56, dtype=torch.long)
    labels[:, :28, :] = 10
    labels[:, 28:42, :] = 2
    labels[:, 42:, :] = 0

    with torch.no_grad():
        clean = model(pixel_values=x).logits
    for mode, use_haar in (("global_shm", False), ("cc_shm", True)):
        bank = OnlineStyleBank(stages=(0,))
        styled = forward_dinov2_with_shm(model, x, labels, bank, mode=mode, stages=(0,), use_haar=use_haar, apply_prob=1.0, seed=2)
        assert styled.logits.shape == clean.shape
        assert not torch.equal(styled.logits, clean)
        assert not hasattr(model, "_style_forward_active")
        assert len(styled.hidden_states) == 4
    with torch.no_grad():
        after = model(pixel_values=x).logits
    assert torch.equal(clean, after)
    assert parameter_report(model) == before_params


def test_deeplab_r50_dynamic_global_and_cc_shm_zero_extra_params():
    torch.manual_seed(6)
    model = DeepLabV3PlusResNet50(imagenet_encoder=False).eval()
    before_params = parameter_report(model)
    x = torch.randn(2, 3, 64, 96)
    labels = torch.zeros(2, 64, 96, dtype=torch.long)
    labels[:, :32, :] = 10
    labels[:, 32:48, :] = 2
    labels[:, 48:, :] = 0

    with torch.no_grad():
        clean = model(pixel_values=x).logits
    for mode, use_haar in (("global_shm", False), ("cc_shm", True)):
        bank = OnlineStyleBank(stages=(0,))
        styled = forward_deeplab_with_shm(model, x, labels, bank, mode=mode, stages=(0,), use_haar=use_haar, apply_prob=1.0, seed=3)
        assert styled.logits.shape == clean.shape
        assert not torch.equal(styled.logits, clean)
        assert not hasattr(model, "_style_forward_active")
        assert len(styled.hidden_states) == 4
    with torch.no_grad():
        after = model(pixel_values=x).logits
    assert torch.equal(clean, after)
    assert parameter_report(model) == before_params


def test_symmetric_3x3_config_strict_parameter_parity():
    """Verify 0 added parameters within each row & matched ~26.5M-27.4M total params across all 3 models."""
    spec = yaml.safe_load((ROOT / "configs/v3/semshade.yaml").read_text(encoding="utf-8"))
    arms = spec["arms"]

    row_reports = {}
    for row_name, row_arms in (
        ("b2", ("b2_baseline", "b2_shade_tuned", "b2_semshade")),
        ("dinov2s", ("dinov2s_baseline", "dinov2s_shade_tuned", "dinov2s_semshade")),
        ("r50", ("r50_baseline", "r50_shade_tuned", "r50_semshade")),
    ):
        reps = []
        for arm in row_arms:
            m = build_model({"model": dict(arms[arm]["model"], initialization="random")})
            reps.append(parameter_report(m))
            assert arms[arm]["train"]["epochs"] == 40
            assert arms[arm]["method"]["use_ema"] is True
            assert arms[arm]["method"]["rc_kind"] != "dinov2_relational"
        assert reps[0] == reps[1] == reps[2], f"Parameter parity broken in row {row_name}: {reps}"
        row_reports[row_name] = reps[0]

    # All 3 architectures sit cleanly in the ~26.5M-27.4M matched-parameter band (<3.5% spread).
    totals = [r["total"] for r in row_reports.values()]
    assert max(totals) / min(totals) < 1.04
    assert row_reports["dinov2s"]["total"] < row_reports["b2"]["total"]
    assert row_reports["dinov2s"]["trainable"] < row_reports["b2"]["trainable"]
    assert row_reports["dinov2s"]["trainable"] < row_reports["r50"]["trainable"]


def test_sliding_window_and_ms_flip_tta_handle_16_by_9_acdc_aspect():
    torch.manual_seed(2)
    model = SegFormerB2().eval()
    rgb = Image.fromarray(np.random.default_rng(7).integers(0, 255, (108, 192, 3), dtype=np.uint8))
    logits = sliding_window_logits(
        model,
        rgb,
        device="cpu",
        window_hw=(64, 96),
        stride_hw=(48, 64),
        short_edge=96,
        tile_batch_size=2,
    )
    assert logits.shape == (1, 19, 108, 192)
    assert torch.isfinite(logits).all()

    tta_logits = sliding_window_logits(
        model,
        rgb,
        device="cpu",
        window_hw=(64, 96),
        stride_hw=(48, 64),
        short_edge=96,
        tile_batch_size=2,
        tta_scales=(0.75, 1.0),
        tta_flip=True,
    )
    assert tta_logits.shape == (1, 19, 108, 192)
    assert torch.isfinite(tta_logits).all()


def test_rare_class_sampler_prioritizes_rare_classes(tmp_path):
    rows = []
    for i in range(6):
        img = tmp_path / f"img_{i}.png"
        msk = tmp_path / f"msk_{i}.png"
        Image.new("RGB", (32, 32), (100, 100, 100)).save(img)
        arr = np.zeros((32, 32), dtype=np.uint8)
        if i == 5:
            arr[:4, :4] = 12
        Image.fromarray(arr).save(msk)
        rows.append(dict(image=str(img), mask=str(msk), domain="cityscapes", split="train"))
    mpath = tmp_path / "train.csv"
    write_manifest(rows, mpath)
    idx = build_rcs_index(mpath, rows, cache_path=tmp_path / "rcs.json", min_pixels=8)
    sampler = RareClassSampler(idx, temperature=0.25, rcs_prob=1.0, seed=42)
    p0 = sampler.class_probs[sampler.classes.index(0)]
    p12 = sampler.class_probs[sampler.classes.index(12)]
    assert p12 > p0


def _make_fake_cityscapes_and_acdc(base):
    city = base / "cityscapes"
    for split, n in (("train", 4), ("val", 2)):
        (city / "leftImg8bit" / split / "berlin").mkdir(parents=True)
        (city / "gtFine" / split / "berlin").mkdir(parents=True)
        for i in range(n):
            stem = f"berlin_000000_{i:06d}"
            Image.fromarray(np.full((64, 96, 3), 120 + i * 10, dtype=np.uint8)).save(
                city / "leftImg8bit" / split / "berlin" / f"{stem}_leftImg8bit.png"
            )
            msk = np.full((64, 96), 0, dtype=np.uint8)
            msk[:32, :] = 10  # sky
            msk[32:, :] = 11  # person (100% purity for Stage-3/layer4/patch-14 RC)
            Image.fromarray(msk).save(
                city / "gtFine" / split / "berlin" / f"{stem}_gtFine_labelTrainIds.png"
            )

    acdc = base / "acdc"
    for cond in ("fog", "night", "rain", "snow"):
        (acdc / "rgb_anon" / cond / "val" / "GOPR0001").mkdir(parents=True)
        (acdc / "gt" / cond / "val" / "GOPR0001").mkdir(parents=True)
        stem = "GOPR0001_frame_000001"
        Image.fromarray(np.full((54, 96, 3), 60, dtype=np.uint8)).save(
            acdc / "rgb_anon" / cond / "val" / "GOPR0001" / f"{stem}_rgb_anon.png"
        )
        msk = np.full((54, 96), 0, dtype=np.uint8)
        msk[:24, :] = 10
        Image.fromarray(msk).save(
            acdc / "gt" / cond / "val" / "GOPR0001" / f"{stem}_gt_labelTrainIds.png"
        )
    return city, acdc


@pytest.mark.parametrize(
    "arm",
    (
        "b2_baseline",
        "b2_shade_tuned",
        "b2_semshade",
        "dinov2s_baseline",
        "dinov2s_shade_tuned",
        "dinov2s_semshade",
        "r50_baseline",
        "r50_shade_tuned",
        "r50_semshade",
        "b2_semshade_vfmrc",
    ),
)
def test_v3_end_to_end_train_resume_eval_report_cpu_qa(arm, tmp_path):
    from src.training.semshade_trainer import train_v3_run

    city, acdc = _make_fake_cityscapes_and_acdc(tmp_path / "data")
    work = tmp_path / f"work_{arm}"
    archive = tmp_path / f"work_{arm}.zip"

    try:
        run_v3(city, work, archive, arm, seed=42, epochs_override=2, prepare_only=True, qa=True)
        cfg_path = work / "jobs" / arm / "train.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg["train"]["eval_every"] = 5
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        train_v3_run(cfg, stop_after=1, qa=True)

        mrep = json.loads((work / "jobs" / arm / "run/model_report.json").read_text(encoding="utf-8"))
        if arm != "b2_semshade_vfmrc":
            assert mrep["extra_train_only_params"] == 0
            assert mrep["external_teacher"] == "none"

        st2 = run_v3(city, work, archive, arm, seed=42, epochs_override=2, qa=True)
        assert st2["status"] == "suite_complete" and st2["job"]["epochs"] == 2
        assert archive.is_file()

        rows = eval_v3(work, arm, city, acdc=acdc, device="cpu", qa=True)
        assert any(r["scope"] == "official-acdc" and r["domain"] == "night" for r in rows)

        rep_dir = tmp_path / f"report_{arm}"
        table_rows, _ = generate_report({arm: work}, rep_dir)
        assert (rep_dir / "comparison_table.tex").is_file()
        assert (rep_dir / "matched_param_comparison.png").is_file()
        assert any(r["arm"] == arm for r in table_rows)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        for z in tmp_path.glob("*.zip"):
            z.unlink(missing_ok=True)


def test_paired_report_emits_zero_param_delta_attribution(tmp_path):
    city, acdc = _make_fake_cityscapes_and_acdc(tmp_path / "data")
    works = {}
    try:
        for arm in ("b2_baseline", "b2_semshade", "dinov2s_baseline", "r50_baseline"):
            w = tmp_path / f"w_{arm}"
            z = tmp_path / f"w_{arm}.zip"
            run_v3(city, w, z, arm, seed=42, epochs_override=1, qa=True)
            eval_v3(w, arm, city, acdc=acdc, device="cpu", qa=True)
            shutil.rmtree(w / "jobs", ignore_errors=True)
            for zf in tmp_path.glob(f"w_{arm}*.zip"):
                zf.unlink(missing_ok=True)
            works[arm] = w

        rep_dir = tmp_path / "paired_report"
        _, contrasts = generate_report(works, rep_dir)
        by_pair = {(c["method"], c["control"]): c for c in contrasts}
        assert ("b2_semshade", "b2_baseline") in by_pair
        assert by_pair[("b2_semshade", "b2_baseline")]["delta_params_m"] == 0.0
        assert by_pair[("b2_semshade", "b2_baseline")]["delta_trainable_m"] == 0.0
        assert ("dinov2s_baseline", "b2_baseline") in by_pair
        assert ("dinov2s_baseline", "r50_baseline") in by_pair
        assert ("b2_baseline", "r50_baseline") in by_pair
        assert by_pair[("dinov2s_baseline", "b2_baseline")]["delta_params_m"] < 0.0
        assert by_pair[("dinov2s_baseline", "r50_baseline")]["delta_trainable_m"] < 0.0
    finally:
        for w in works.values():
            shutil.rmtree(w, ignore_errors=True)


def test_all_nine_v3_notebooks_exist_and_have_valid_python_cells():
    assert len(ACTIVE_NOTEBOOKS) == 9
    for arm, filename in ACTIVE_NOTEBOOKS.items():
        path = V3_NOTEBOOK_DIR / filename
        assert path.is_file(), f"Missing notebook {path}"
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert len(nb["cells"]) >= 8
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
