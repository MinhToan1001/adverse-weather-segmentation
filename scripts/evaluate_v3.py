"""Frozen Sliding-Window Evaluator for SemSHADE v3.1 (Cityscapes + ACDC + optional MS-TTA / BDD100K / test2000).

Guarantees strict zero-leakage protocol & complete outputs:
1. Locks source-selected best (or last EMA) checkpoint via SHA-256 BEFORE opening any target pixels.
2. Uses exact single-scale FP32 aspect-preserving sliding-window inference for official benchmarks
   (Cityscapes val500, ACDC val406 Fog/Night/Rain/Snow, optional BDD100K val1000).
3. Optional zero-training Multi-Scale + Flip TTA (`--ms-tta`) saved cleanly as `official-acdc-mstta`.
4. Always prints a clean human-readable score table & saves `*_evaluation.zip` BEFORE optional
   ACDC test2000 export so evaluation outputs are never lost.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from src.data.labels import CLASS_NAMES
from src.data.preparation import convert_label_ids, create_manifest, write_manifest
from src.data.preprocessing import ImagePreprocessor
from src.evaluation.runner import evaluate
from src.evaluation.sliding_window import sliding_window_logits
from src.experiments.packaging import export_workspace
from src.models.registry import load_checkpoint
from src.utils.artifacts import records, sha256_file, write_json


COUNTS = {
    "official-city": {"cityscapes": 500},
    "official-acdc": {"fog": 100, "night": 106, "rain": 100, "snow": 100},
}


def find_tree(hint, input_root, name, required):
    base = Path(hint) if hint is not None else Path(input_root)
    if not base.exists():
        return None
    candidates = {p.parent for p in base.rglob(name) if p.is_dir()}
    candidates.add(base)
    found = sorted(p.resolve() for p in candidates if all((p / r).is_dir() for r in required))
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError(f"Multiple {name} trees under {base}: {found}. Pass explicit path.")
    return None


def discover_inputs(city, acdc=None, bdd=None, input_root="/kaggle/input"):
    city_path = Path(city).resolve()
    acdc_rgb = find_tree(acdc, input_root, "rgb_anon", [f"rgb_anon/{d}/val" for d in COUNTS["official-acdc"]])
    acdc_gt = find_tree(acdc, input_root, "gt", [f"gt/{d}/val" for d in COUNTS["official-acdc"]])
    if acdc_rgb is None or acdc_gt is None:
        raise ValueError("ACDC val rgb_anon/gt tree not found; attach ACDC dataset or pass --acdc")

    bdd_info = None
    if bdd is not None or Path(input_root).exists():
        search_root = Path(bdd) if bdd is not None else Path(input_root)
        img_dirs = [p for p in search_root.rglob("images/10k/val") if p.is_dir()]
        lbl_dirs = [p for p in search_root.rglob("labels/sem_seg/masks/val") if p.is_dir()]
        if len(img_dirs) == 1 and len(lbl_dirs) == 1:
            bdd_info = dict(images=str(img_dirs[0].resolve()), masks=str(lbl_dirs[0].resolve()))

    return dict(city=str(city_path), acdc_rgb=str(acdc_rgb), acdc_gt=str(acdc_gt), bdd=bdd_info)


def freeze_checkpoint(root, arm, which="best"):
    root = Path(root).resolve()
    plan = json.loads((root / "suite_plan.json").read_text(encoding="utf-8"))
    if plan.get("arm") != arm or plan.get("target_data_access") != "none":
        raise ValueError("Need matching source-only v3 suite")
    run_dir = root / "jobs" / arm / "run"
    history = records(run_dir / "history.jsonl")
    if not history:
        raise ValueError("Empty training history")
    ckpt_dir = run_dir / which
    if not (ckpt_dir / "model.safetensors").is_file():
        ckpt_dir = run_dir / "last"
        which = "last"
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model_name = cfg["model"]["name"]
    family = (
        "dinov2_s_rein"
        if model_name == "dinov2_s_rein"
        else ("deeplabv3plus" if model_name == "deeplabv3plus_resnet50" else "segformer")
    )

    frozen = dict(
        arm=arm,
        model=model_name,
        family=family,
        checkpoint_kind=which,
        epochs_completed=len(history),
        target_epochs=int(cfg["train"]["epochs"]),
        weights_sha256=sha256_file(ckpt_dir / "model.safetensors"),
        config_sha256=sha256_file(ckpt_dir / "config.json"),
        eval_settings=cfg["eval"],
        image_size=cfg["data"]["image_size"],
        selection="source-only (zero target leakage)",
    )
    write_json(root / "evaluation/frozen_checkpoint.json", frozen)
    return frozen, ckpt_dir


def build_eval_manifests(out_dir, inputs, *, qa=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    city = Path(inputs["city"])
    converted = out_dir.parent / "evaluation_converted"

    city_rows = []
    for img in sorted((city / "leftImg8bit/val").rglob("*_leftImg8bit.png")):
        stem = img.name.replace("_leftImg8bit.png", "_gtFine_")
        mask = city / "gtFine/val" / img.parent.name / (stem + "labelTrainIds.png")
        if not mask.is_file():
            dest = converted / "gtFine/val" / img.parent.name / (stem + "labelTrainIds.png")
            if not dest.is_file():
                convert_label_ids(city / "gtFine/val" / img.parent.name / (stem + "labelIds.png"), dest)
            mask = dest
        city_rows.append(dict(image=str(img), mask=str(mask), domain="cityscapes", split="val"))

    if qa:
        acdc_rows = []
        rgb_root, gt_root = Path(inputs["acdc_rgb"]), Path(inputs["acdc_gt"])
        for cond in ("fog", "night", "rain", "snow"):
            for img in sorted((rgb_root / "rgb_anon" / cond / "val").rglob("*_rgb_anon.png")):
                rel = img.relative_to(rgb_root / "rgb_anon")
                mask = (gt_root / "gt" / rel).with_name(img.name.replace("_rgb_anon.png", "_gt_labelTrainIds.png"))
                acdc_rows.append(dict(image=str(img), mask=str(mask), domain=cond, split="val"))
    else:
        acdc_rows = create_manifest(inputs["acdc_rgb"], "acdc", "val", mask_root=inputs["acdc_gt"])

    result = {}
    for scope, rows in (("official-city", city_rows), ("official-acdc", acdc_rows)):
        mpath = out_dir / "manifests" / f"{scope}.csv"
        write_manifest(rows, mpath)
        result[scope] = mpath

    if inputs.get("bdd"):
        bdd_imgs = sorted(Path(inputs["bdd"]["images"]).glob("*.jpg"))
        bdd_rows = []
        mask_root = Path(inputs["bdd"]["masks"])
        for img in bdd_imgs:
            mask = mask_root / f"{img.stem}.png"
            if mask.is_file():
                bdd_rows.append(dict(image=str(img), mask=str(mask), domain="bdd100k", split="val"))
        if bdd_rows:
            mpath = out_dir / "manifests/official-bdd100k.csv"
            write_manifest(bdd_rows, mpath)
            result["official-bdd100k"] = mpath
    return result


def summarize_eval(eval_dir, frozen):
    eval_dir = Path(eval_dir)
    rows = []
    per_class = []
    for scope in ("official-city", "official-acdc", "official-acdc-mstta", "official-bdd100k"):
        mpath = eval_dir / scope / "metrics.json"
        if not mpath.is_file():
            continue
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        for domain, values in [("all", metrics), *metrics["by_domain"].items()]:
            cal = values.get("calibration") or {}
            rows.append(
                dict(
                    arm=frozen["arm"],
                    model=frozen["model"],
                    epochs_completed=frozen.get("epochs_completed"),
                    scope=scope,
                    domain=domain,
                    n_images=values["n_images"],
                    miou_pct=round(100.0 * values["miou"], 3),
                    ece=round(cal["ece"], 5) if cal.get("ece") is not None else None,
                    parameters=metrics.get("parameters"),
                    trainable_parameters=metrics.get("trainable_parameters"),
                    fps=(metrics.get("pure_latency") or {}).get("fps"),
                    median_ms=(metrics.get("pure_latency") or {}).get("median_ms"),
                )
            )
            for cid, iou_val in enumerate(values["per_class_iou"]):
                per_class.append(
                    dict(
                        arm=frozen["arm"],
                        scope=scope,
                        domain=domain,
                        class_id=cid,
                        class_name=CLASS_NAMES[cid],
                        iou_pct=round(100.0 * iou_val, 3) if iou_val is not None else None,
                    )
                )
    if rows:
        with (eval_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if per_class:
        with (eval_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_class[0].keys()))
            writer.writeheader()
            writer.writerows(per_class)

    if rows:
        plotted = [
            r
            for r in rows
            if not (r["scope"] == "official-city" and r["domain"] == "cityscapes")
            and not (r["scope"] == "official-acdc-mstta" and r["domain"] != "all")
        ]
        labels = [f"{r['scope'].replace('official-', '')}:{r['domain']}" for r in plotted]
        vals = [r["miou_pct"] for r in plotted]
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        colors = ["#059669" if "mstta" in r["scope"] else "#2563eb" for r in plotted]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_ylim(0, 100)
        ax.bar_label(bars, fmt="%.2f")
        ax.set_ylabel("mIoU (%)")
        ax.set_title(
            f"{frozen['arm']} ({frozen['model']}, ep {frozen.get('epochs_completed')}/{frozen.get('target_epochs')}) · Sliding-Window Eval"
        )
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(eval_dir / "evaluation_scores.png", dpi=150)
        plt.close(fig)
    return rows


def _print_readable_table(rows, frozen):
    print("\n" + "=" * 86, flush=True)
    print(
        f"KET QUA DANH GIA CHINH THUC | ARM={frozen['arm']} | MODEL={frozen['model']} | "
        f"EPOCHS={frozen.get('epochs_completed')}/{frozen.get('target_epochs')} | CKPT={frozen['checkpoint_kind']}",
        flush=True,
    )
    print("=" * 86, flush=True)
    print(f"{'Scope':<22} {'Domain':<12} {'N':>5} {'mIoU (%)':>10} {'ECE':>9} {'FPS':>8}", flush=True)
    print("-" * 86, flush=True)
    for r in rows:
        ece_s = f"{r['ece']:.4f}" if r.get("ece") is not None else "--"
        fps_s = f"{r['fps']:.2f}" if r.get("fps") is not None else "--"
        print(
            f"{r['scope']:<22} {r['domain']:<12} {r['n_images']:>5} {r['miou_pct']:>10.2f} {ece_s:>9} {fps_s:>8}",
            flush=True,
        )
    print("=" * 86 + "\n", flush=True)


def export_acdc_test2000(ckpt_dir, frozen, acdc_rgb_root, out_zip, device="cuda"):
    """Export 2,000 native 1920x1080 labelTrainIds PNGs for official ETH Zurich ACDC test server."""
    acdc_rgb = Path(acdc_rgb_root)
    test_rows = []
    for cond in ("fog", "night", "rain", "snow"):
        cond_dir = acdc_rgb / "rgb_anon" / cond / "test"
        if not cond_dir.is_dir():
            print(f"Skipping ACDC test export: {cond_dir} not found", flush=True)
            return None
        for p in sorted(cond_dir.rglob("*_rgb_anon.png")):
            test_rows.append((cond, p))
    if len(test_rows) != 2000:
        print(f"Skipping ACDC test export: expected 2000 images, found {len(test_rows)}", flush=True)
        return None

    load_name = frozen["model"] if frozen["model"] in ("deeplabv3plus_resnet50", "dinov2_s_rein") else None
    model = load_checkpoint(ckpt_dir, load_name).to(device).eval()
    es = frozen["eval_settings"]
    win = tuple(es.get("window_hw", frozen["image_size"]))
    stride = tuple(es.get("stride_hw", (int(win[0] * 0.75), int(win[1] * 0.5))))
    short_edge = es.get("short_edge", 768)
    prep = ImagePreprocessor(win)

    out_dir = Path(out_zip).parent / f"{frozen['arm']}_acdc_test_pngs"
    label_root = out_dir / "labelTrainIds"

    with torch.inference_mode():
        for idx, (cond, img_path) in enumerate(test_rows):
            stem = img_path.name.removesuffix("_rgb_anon.png")
            dest = label_root / cond / f"{stem}_prediction.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file():
                continue
            with Image.open(img_path) as opened:
                rgb = opened.convert("RGB")
            logits = sliding_window_logits(
                model,
                rgb,
                device=device,
                window_hw=win,
                stride_hw=stride,
                short_edge=short_edge,
                amp=str(device).startswith("cuda"),
                preprocessor=prep,
            )
            pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            Image.fromarray(pred, mode="L").save(dest)
            if (idx + 1) % 200 == 0:
                print(f"ACDC test export: {idx+1}/2000", flush=True)

    out_zip = Path(out_zip)
    tmp = out_zip.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(label_root.rglob("*.png")):
            z.write(p, p.relative_to(out_dir).as_posix())
    tmp.replace(out_zip)
    if out_zip.stat().st_size > 100_000_000:
        raise ValueError("ACDC submission ZIP exceeds 100 MB server limit")
    print("ACDC TEST2000 SUBMISSION ZIP:", out_zip, flush=True)
    return out_zip


def run(
    root,
    arm,
    city,
    acdc=None,
    bdd=None,
    device="cuda",
    input_root="/kaggle/input",
    export_test=False,
    ms_tta=False,
    qa=False,
):
    root = Path(root).resolve()
    frozen, ckpt_dir = freeze_checkpoint(root, arm)
    inputs = discover_inputs(city, acdc=acdc, bdd=bdd, input_root=input_root)
    out = root / "evaluation"
    eval_manifests = build_eval_manifests(out, inputs, qa=qa)
    es = frozen["eval_settings"]

    # 1. Official single-scale FP32 Sliding-Window evaluation (apple-to-apple benchmark).
    for scope, mpath in eval_manifests.items():
        dest = out / scope
        if (dest / "run-state.json").is_file():
            state = json.loads((dest / "run-state.json").read_text(encoding="utf-8"))
            if state.get("status") == "complete" and state.get("checkpoint_sha256") == frozen["weights_sha256"]:
                continue
        if dest.exists():
            shutil.rmtree(dest)
        print(f"EVALUATING arm={arm} scope={scope} mode={'sliding_window' if es.get('sliding_window') else 'whole'}", flush=True)
        evaluate(
            ckpt_dir,
            frozen["family"],
            mpath,
            dest,
            canvas=tuple(frozen["image_size"]),
            device=device,
            expected_counts=None if qa else COUNTS.get(scope),
            expected_split="val",
            sliding_window=bool(es.get("sliding_window", True)) and not qa,
            window_hw=tuple(es.get("window_hw", frozen["image_size"])),
            stride_hw=tuple(es.get("stride_hw", (384, 512))),
            short_edge=es.get("short_edge", 768),
            amp=False,
        )

    # Immediately persist primary official evaluation ZIP BEFORE optional MS-TTA / test2000.
    rows = summarize_eval(out, frozen)
    archive = root.parent / f"{root.name}_evaluation.zip"
    export_workspace(out, archive)
    print("EVALUATION ZIP SAVED:", archive, flush=True)

    # 2. Optional zero-training Multi-Scale + Flip TTA on ACDC val406 (Tier-3 inference ablation).
    if ms_tta and not qa and "official-acdc" in eval_manifests:
        dest_tta = out / "official-acdc-mstta"
        already_done = False
        if (dest_tta / "run-state.json").is_file():
            state = json.loads((dest_tta / "run-state.json").read_text(encoding="utf-8"))
            already_done = state.get("status") == "complete" and state.get("checkpoint_sha256") == frozen["weights_sha256"]
        if not already_done:
            if dest_tta.exists():
                shutil.rmtree(dest_tta)
            print(f"EVALUATING arm={arm} scope=official-acdc-mstta (scales=0.75/1.0/1.25 + flip, 0h training)", flush=True)
            evaluate(
                ckpt_dir,
                frozen["family"],
                eval_manifests["official-acdc"],
                dest_tta,
                canvas=tuple(frozen["image_size"]),
                device=device,
                expected_counts=COUNTS["official-acdc"],
                expected_split="val",
                sliding_window=True,
                window_hw=tuple(es.get("window_hw", frozen["image_size"])),
                stride_hw=tuple(es.get("stride_hw", (384, 512))),
                short_edge=es.get("short_edge", 768),
                amp=str(device).startswith("cuda"),
                tta_scales=(0.75, 1.0, 1.25),
                tta_flip=True,
            )
        rows = summarize_eval(out, frozen)
        export_workspace(out, archive)
        print("EVALUATION ZIP REFRESHED (WITH MS-TTA):", archive, flush=True)

    _print_readable_table(rows, frozen)

    # 3. Optional ACDC test2000 submission export (never blocks val outputs on failure).
    if export_test and not qa:
        test_zip = root.parent / f"{root.name}_acdc_test2000_submission.zip"
        try:
            export_acdc_test2000(ckpt_dir, frozen, inputs["acdc_rgb"], test_zip, device=device)
        except Exception as exc:
            print(f"WARNING: ACDC test2000 export skipped due to error: {exc}", flush=True)

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--city", required=True)
    parser.add_argument("--acdc")
    parser.add_argument("--bdd")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--ms-tta", action="store_true")
    parser.add_argument("--qa", action="store_true")
    args = parser.parse_args()
    run(
        args.root,
        args.arm,
        args.city,
        acdc=args.acdc,
        bdd=args.bdd,
        device=args.device,
        input_root=args.input_root,
        export_test=args.export_test,
        ms_tta=args.ms_tta,
        qa=args.qa,
    )
