"""SemSHADE v3 Kaggle/CLI suite runner (matched-parameter ~26-27M research matrix).

Trains strictly on full Cityscapes train (2,975 images) with ZERO target access,
fast scheduled validation on Cityscapes val500, transactional per-epoch checkpointing,
and safe Kaggle session-budget resume.
"""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.data.preparation import convert_label_ids, write_manifest
from src.experiments.packaging import export_workspace
from src.experiments.run_support import fingerprints, snapshot_source
from src.training.checkpoints import recover_run
from src.training.semshade_trainer import train_v3_run
from src.utils.artifacts import records, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs/v3/semshade.yaml"
PROTOCOL = "semshade_v3_source_only"


def load_spec():
    return yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))


def available_arms():
    return tuple(load_spec()["arms"].keys())


def _build_cityscapes_manifests(city_root, out_dir):
    city = Path(city_root).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = out_dir / "converted"
    manifests = {}
    for split, expected_min in (("train", 1), ("val", 1)):
        images = sorted((city / "leftImg8bit" / split).rglob("*_leftImg8bit.png"))
        if len(images) < expected_min:
            raise ValueError(f"Missing Cityscapes {split} images under {city}")
        rows = []
        for img_path in images:
            rel_city = img_path.parent.name
            stem = img_path.name.replace("_leftImg8bit.png", "_gtFine_")
            train_mask = city / "gtFine" / split / rel_city / (stem + "labelTrainIds.png")
            if not train_mask.is_file():
                raw_mask = city / "gtFine" / split / rel_city / (stem + "labelIds.png")
                if not raw_mask.is_file():
                    raise ValueError(f"Missing Cityscapes mask for {img_path}")
                dest = converted / "gtFine" / split / rel_city / (stem + "labelTrainIds.png")
                if not dest.is_file():
                    convert_label_ids(raw_mask, dest)
                train_mask = dest
            rows.append(dict(image=str(img_path), mask=str(train_mask), domain="cityscapes", split=split))
        mpath = out_dir / f"cityscapes-{split}.csv"
        write_manifest(rows, mpath)
        manifests[split] = mpath
    return manifests


def compose_v3_config(arm, train_manifest, val_manifest, output_dir, seed=42, *, epochs_override=None, qa=False):
    spec = load_spec()
    if arm not in spec["arms"]:
        raise ValueError(f"Unknown v3 arm {arm}; choose from {list(spec['arms'])}")
    arm_spec = deepcopy(spec["arms"][arm])
    cfg = {
        "protocol": PROTOCOL,
        "arm": arm,
        "role": arm_spec["role"],
        "seed": int(seed),
        "output_dir": str(Path(output_dir).resolve()),
        "model": arm_spec["model"],
        "data": {
            "train_manifest": str(Path(train_manifest).resolve()),
            "val_manifest": str(Path(val_manifest).resolve()),
            "image_size": list(arm_spec["data"]["image_size"]),
            "preprocessing": deepcopy(spec["shared_preprocessing"]),
            "augment": arm_spec["data"]["augment"],
        },
        "train": arm_spec["train"],
        "loss": arm_spec["loss"],
        "method": arm_spec["method"],
        "eval": arm_spec["eval"],
        "source_style_baseline": deepcopy(spec["source_style_baseline"]),
        "target_data_access": "none",
    }
    if epochs_override is not None:
        cfg["train"]["epochs"] = int(epochs_override)
    if qa:
        cfg["_qa"] = True
        cfg["model"]["initialization"] = "random"
        qa_hw = [64, 96] if cfg["model"]["name"] in ("segformer_b2", "deeplabv3plus_resnet50") else [56, 56]
        cfg["data"]["image_size"] = qa_hw
        cfg["eval"]["window_hw"] = qa_hw
        cfg["eval"]["stride_hw"] = qa_hw
        cfg["eval"]["short_edge"] = min(qa_hw)
        cfg["data"]["augment"]["native_scale_crop"] = False
        cfg["train"]["batch_size"] = 2
        cfg["train"]["gradient_accumulation_steps"] = 1
        cfg["train"]["num_workers"] = 0
        cfg["train"]["amp"] = False
        cfg["train"]["eval_every"] = 1
        cfg["train"]["max_steps"] = 2
        cfg["train"]["epochs"] = int(epochs_override or 2)
    return cfg


def prepare(city, root, arm, seed=42, *, epochs_override=None, qa=False):
    from src.experiments.run_support import fingerprints

    root = Path(root).resolve()
    city = Path(city).resolve()
    spec = load_spec()
    if arm not in spec["arms"]:
        raise ValueError(f"Unknown v3 arm: {arm}")

    marker = root / "suite_plan.json"
    if marker.exists():
        plan = json.loads(marker.read_text(encoding="utf-8"))
        if plan.get("protocol") != PROTOCOL or plan.get("arm") != arm or plan.get("seed") != int(seed):
            raise ValueError("Resume checkpoint belongs to a different protocol/arm/seed")
        return plan

    root.mkdir(parents=True, exist_ok=True)
    manifests = _build_cityscapes_manifests(city, root / "shared/data")
    job = root / "jobs" / arm
    job.mkdir(parents=True, exist_ok=True)
    cfg = compose_v3_config(
        arm,
        manifests["train"],
        manifests["val"],
        job / "run",
        seed=seed,
        epochs_override=epochs_override,
        qa=qa,
    )
    cfg_path = job / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    hashes = fingerprints()
    plan = dict(
        protocol=PROTOCOL,
        arm=arm,
        role=cfg["role"],
        model=cfg["model"]["name"],
        seed=int(seed),
        epochs=int(cfg["train"]["epochs"]),
        city_root=str(city),
        config_sha256=sha256_file(cfg_path),
        source_hashes=hashes,
        target_data_access="none",
        qa=bool(qa),
    )
    snapshot_source(root / "source.zip", hashes)
    write_json(marker, plan)
    return plan


def plot_curves(root, history, arm):
    if not history:
        return
    epochs = [r["epoch"] for r in history]
    losses = [r["train_loss"] for r in history]
    clean_ces = [r.get("clean_ce", 0.0) for r in history]
    styled_ces = [r.get("styled_ce", 0.0) for r in history]
    scs = [r.get("sc", 0.0) for r in history]
    rcs = [r.get("rc", 0.0) for r in history]
    val_pts = [(r["epoch"], 100.0 * r["source_val_miou"]) for r in history if r.get("source_val_miou") is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    axes[0].plot(epochs, losses, label="Total objective", lw=2.2, color="#1d4ed8")
    if any(v > 0 for v in clean_ces):
        axes[0].plot(epochs, clean_ces, label="Clean CE+Dice", lw=1.4, ls="-.", color="#059669")
    if any(v > 0 for v in styled_ces):
        axes[0].plot(epochs, styled_ces, label="Styled CE+Dice", lw=1.4, ls="-.", color="#d97706")
    if any(v > 0 for v in scs):
        axes[0].plot(epochs, scs, label="SC (EMA/JSD)", lw=1.5, ls="--", color="#7c3aed")
    if any(v > 0 for v in rcs):
        axes[0].plot(epochs, rcs, label="RC (Anchor)", lw=1.5, ls=":", color="#dc2626")
    axes[0].set_title(f"{arm} · Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    if val_pts:
        ve, vm = zip(*val_pts)
        axes[1].plot(ve, vm, marker="o", lw=2, color="#1f77b4", label="Cityscapes val500 mIoU")
        axes[1].set_title(f"{arm} · Source Validation mIoU")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("mIoU (%)")
        axes[1].grid(alpha=0.3)
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(Path(root) / "learning_curves.png", dpi=150)
    plt.close(fig)


def report_status(root):
    root = Path(root)
    plan = json.loads((root / "suite_plan.json").read_text(encoding="utf-8"))
    arm = plan["arm"]
    run_dir = root / "jobs" / arm / "run"
    saved = recover_run(run_dir)
    history = records(run_dir / "history.jsonl")[:saved]
    usage = records(run_dir / "resources.jsonl")[:saved]
    eval_rows = [r for r in history if r.get("source_val_miou") is not None]
    best = max(eval_rows, key=lambda r: r["source_val_miou"]) if eval_rows else None
    row = dict(
        arm=arm,
        model=plan["model"],
        epochs=saved,
        target_epochs=plan["epochs"],
        best_epoch=best["epoch"] if best else None,
        best_source_val_miou=best["source_val_miou"] if best else None,
        train_hours=round(sum(u["train_seconds"] for u in usage) / 3600.0, 3),
        total_hours=round(sum(u["epoch_seconds"] for u in usage) / 3600.0, 3),
    )
    status = dict(
        protocol=PROTOCOL,
        status="suite_complete" if saved >= plan["epochs"] else "session_checkpoint_ready",
        target_data_access="none",
        job=row,
    )
    write_json(root / "suite_status.json", status)
    with (root / "suite_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    if history:
        plot_curves(root, history, arm)

    # Export lightweight report ZIP (zero model weights or images).
    report_zip = root.parent / f"{root.name}_report.zip"
    tmp_zip = report_zip.with_suffix(".tmp")
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and "converted" not in p.parts and p.suffix in (".json", ".jsonl", ".csv", ".yaml", ".png", ".tex", ".md"):
                z.write(p, p.relative_to(root).as_posix())
    tmp_zip.replace(report_zip)
    return status


def run(city, root, archive, arm, seed=42, session_hours=10.0, prepare_only=False, epochs_override=None, qa=False):
    root = Path(root).resolve()
    archive = Path(archive).resolve()
    if archive.is_relative_to(root):
        raise ValueError("Archive path must sit outside working root")
    started = time.monotonic()
    plan = prepare(city, root, arm, seed=seed, epochs_override=epochs_override, qa=qa)
    try:
        if prepare_only:
            return report_status(root)
        cfg = yaml.safe_load((root / "jobs" / arm / "train.yaml").read_text(encoding="utf-8"))
        deadline = started + float(session_hours) * 3600.0

        def _after_epoch(ep):
            report_status(root)
            # Refresh full archive every 5 epochs during long runs (finally block saves end state).
            if not qa and ep % 5 == 0 and ep < cfg["train"]["epochs"]:
                export_workspace(root, archive)

        train_v3_run(cfg, qa=qa, session_deadline=deadline, on_epoch_done=_after_epoch)
        return report_status(root)
    finally:
        try:
            report_status(root)
        finally:
            export_workspace(root, archive)
            print("CHECKPOINT ZIP:", archive, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--arm", choices=available_arms(), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-hours", type=float, default=10.0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--qa", action="store_true")
    args = parser.parse_args()
    run(
        args.city,
        args.root,
        args.archive,
        args.arm,
        seed=args.seed,
        session_hours=args.session_hours,
        prepare_only=args.prepare_only,
        epochs_override=args.epochs,
        qa=args.qa,
    )
