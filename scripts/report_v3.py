"""Publication-grade CPU reporter for SemSHADE v3 matched-parameter comparisons.

Generates:
- Matched-parameter comparison CSV + LaTeX table (DeepLab 26.7M, B2 27.4M, DINOv2-S 26.5M)
- Night Sky recovery & per-weather breakdown table/chart
- Weather-stratified recording-cluster paired bootstrap 95% CI between any two arms
- Efficiency vs Robustness summary (Params, Trainable Params, FPS, ECE, mIoU)
"""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.acdc import recording_group
from src.data.labels import CLASS_NAMES
from src.evaluation.metrics import scores


# Historical verified local baselines (Cityscapes -> ACDC val406, same 19-class contract).
HISTORICAL_ROWS = [
    dict(arm="deeplab_v1_baseline", model="DeepLabV3+ R50", params_m=26.70, trainable_m=26.70, city_val=71.82, acdc_all=34.26, fog=54.95, night=15.80, rain=40.50, snow=40.13, night_sky=None, ece=None, fps=None, note="Measured v1 (20e)"),
    dict(arm="deeplab_v1_consistency", model="DeepLabV3+ R50", params_m=26.70, trainable_m=26.70, city_val=71.58, acdc_all=42.20, fog=57.01, night=23.47, rain=43.08, snow=45.61, night_sky=None, ece=None, fps=None, note="Measured v1 (20e)"),
    dict(arm="b2_v2_baseline", model="SegFormer-B2", params_m=27.36, trainable_m=27.36, city_val=72.90, acdc_all=50.86, fog=67.18, night=27.10, rain=55.62, snow=51.64, night_sky=0.73, ece=None, fps=None, note="Measured v2 (20e, fit2380)"),
    dict(arm="b2_v2_paired_delta", model="SegFormer-B2", params_m=27.36, trainable_m=27.36, city_val=72.86, acdc_all=51.13, fog=66.16, night=27.33, rain=56.65, snow=51.76, night_sky=1.72, ece=None, fps=None, note="Measured v2 (20e, damped SHADE)"),
]


def _load_eval_root(path):
    p = Path(path)
    if p.is_file() and zipfile.is_zipfile(p):
        target = p.parent / ("_unpacked_" + p.stem)
        if not target.exists():
            with zipfile.ZipFile(p) as z:
                z.extractall(target)
        p = target
    if (p / "evaluation").is_dir():
        p = p / "evaluation"
    return p


def _read_arm(arm, path):
    eval_dir = _load_eval_root(path)
    acdc_path = eval_dir / "official-acdc/metrics.json"
    city_path = eval_dir / "official-city/metrics.json"
    bdd_path = eval_dir / "official-bdd100k/metrics.json"
    mstta_path = eval_dir / "official-acdc-mstta/metrics.json"
    if not acdc_path.is_file():
        raise FileNotFoundError(f"Missing ACDC metrics for {arm} at {acdc_path}")

    acdc = json.loads(acdc_path.read_text(encoding="utf-8"))
    city = json.loads(city_path.read_text(encoding="utf-8")) if city_path.is_file() else {}
    bdd = json.loads(bdd_path.read_text(encoding="utf-8")) if bdd_path.is_file() else {}
    mstta = json.loads(mstta_path.read_text(encoding="utf-8")) if mstta_path.is_file() else {}
    by_w = acdc["by_domain"]
    night_sky = by_w["night"]["per_class_iou"][10]
    row = dict(
        arm=arm,
        model=acdc.get("model_implementation", "").split(".")[-1] or arm,
        params_m=round((acdc.get("parameters") or 0) / 1e6, 2),
        trainable_m=round((acdc.get("trainable_parameters") or acdc.get("parameters") or 0) / 1e6, 2),
        city_val=round(100.0 * city["miou"], 2) if "miou" in city else None,
        acdc_all=round(100.0 * acdc["miou"], 2),
        acdc_mstta=round(100.0 * mstta["miou"], 2) if "miou" in mstta else None,
        fog=round(100.0 * by_w["fog"]["miou"], 2),
        night=round(100.0 * by_w["night"]["miou"], 2),
        rain=round(100.0 * by_w["rain"]["miou"], 2),
        snow=round(100.0 * by_w["snow"]["miou"], 2),
        night_sky=round(100.0 * night_sky, 2) if night_sky is not None else None,
        bdd100k=round(100.0 * bdd["miou"], 2) if "miou" in bdd else None,
        ece=round((acdc.get("calibration") or {}).get("ece", 0.0), 4),
        fps=(acdc.get("pure_latency") or {}).get("fps"),
        note=f"Measured v3 ({acdc.get('inference_mode', 'sw')})",
    )
    return row, eval_dir / "official-acdc"


def paired_recording_bootstrap(dir_a, dir_b, samples=2000, seed=42):
    """Weather-stratified recording-cluster paired bootstrap 95% CI (A - B in pp)."""
    manifest_a = list(csv.DictReader((Path(dir_a) / "manifest.csv").open(encoding="utf-8")))
    manifest_b = list(csv.DictReader((Path(dir_b) / "manifest.csv").open(encoding="utf-8")))
    if [r["image"] for r in manifest_a] != [r["image"] for r in manifest_b]:
        raise ValueError("Paired bootstrap requires identical ACDC image ordering")

    groups_by_weather = {}
    for idx, r in enumerate(manifest_a):
        w = r["domain"]
        g = recording_group(r["image"])
        groups_by_weather.setdefault(w, {}).setdefault(g, []).append(idx)

    confs_a = [np.load(Path(dir_a) / "confusions" / f"{i:04d}.npy") for i in range(len(manifest_a))]
    confs_b = [np.load(Path(dir_b) / "confusions" / f"{i:04d}.npy") for i in range(len(manifest_b))]

    # Pre-sum per recording cluster for instant resampling.
    cluster_a, cluster_b = {}, {}
    for w, gmap in groups_by_weather.items():
        cluster_a[w] = [sum(confs_a[i] for i in idxs) for idxs in gmap.values()]
        cluster_b[w] = [sum(confs_b[i] for i in idxs) for idxs in gmap.values()]

    obs_a = scores(torch.from_numpy(sum(confs_a)))["miou"] * 100.0
    obs_b = scores(torch.from_numpy(sum(confs_b)))["miou"] * 100.0

    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    for s in range(samples):
        tot_a = np.zeros((19, 19), dtype=np.int64)
        tot_b = np.zeros((19, 19), dtype=np.int64)
        for w in cluster_a:
            k = len(cluster_a[w])
            pick = rng.integers(0, k, size=k)
            for idx in pick:
                tot_a += cluster_a[w][int(idx)]
                tot_b += cluster_b[w][int(idx)]
        ma = scores(torch.from_numpy(tot_a))["miou"] * 100.0
        mb = scores(torch.from_numpy(tot_b))["miou"] * 100.0
        deltas[s] = ma - mb

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(delta_pp=round(obs_a - obs_b, 3), ci_low_pp=round(float(lo), 3), ci_high_pp=round(float(hi), 3))


def write_latex_table(rows, dest):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Matched-Parameter Cityscapes $\rightarrow$ ACDC Domain Generalization ($\approx$26.5--27.4M params, source-only).}",
        r"\label{tab:main_results}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Method & Params (M) & Train. (M) & CS Val & ACDC All & Fog & Night & Rain & Snow & Night Sky \\",
        r"\midrule",
    ]
    for r in rows:
        fmt = lambda v: "--" if v is None else f"{v:.2f}"
        lines.append(
            f"{r['arm'].replace('_', ' ')} & {fmt(r.get('params_m'))} & {fmt(r.get('trainable_m'))} & "
            f"{fmt(r.get('city_val'))} & \\textbf{{{fmt(r.get('acdc_all'))}}} & "
            f"{fmt(r.get('fog'))} & {fmt(r.get('night'))} & {fmt(r.get('rain'))} & "
            f"{fmt(r.get('snow'))} & {fmt(r.get('night_sky'))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    Path(dest).write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_report(run_map, out_dir, include_historical=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(HISTORICAL_ROWS) if include_historical else []
    eval_dirs = {}
    row_by_arm = {}
    for arm, path in run_map.items():
        row, acdc_dir = _read_arm(arm, path)
        rows.append(row)
        eval_dirs[arm] = acdc_dir
        row_by_arm[arm] = row

    fieldnames = ["arm", "model", "params_m", "trainable_m", "city_val", "acdc_all", "acdc_mstta", "fog", "night", "rain", "snow", "night_sky", "bdd100k", "ece", "fps", "note"]
    with (out / "comparison_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})

    write_latex_table(rows, out / "comparison_table.tex")

    # Paired bootstrap contrasts across the symmetric 3x3 matrix with explicit param-delta attribution.
    contrasts = []
    pairs = [
        # Row 1: SegFormer-B2 (exact same 27.36M params -> proves pure learning gain, 0 added params)
        ("b2_shade_tuned", "b2_baseline", "pure_strategy_gain_b2 (+0 params)"),
        ("b2_semshade", "b2_baseline", "pure_strategy_gain_b2 (+0 params)"),
        ("b2_semshade", "b2_shade_tuned", "semshade_vs_shade_b2 (+0 params)"),
        ("b2_semshade_vfmrc", "b2_semshade", "optional_vfm_rc_distill_b2 (+0 test params)"),
        # Row 2: DINOv2-S/14 + Freq-Rein (exact same 26.52M total / 4.46M train -> model-agnostic proof)
        ("dinov2s_shade_tuned", "dinov2s_baseline", "pure_strategy_gain_vfm (+0 params)"),
        ("dinov2s_semshade", "dinov2s_baseline", "pure_strategy_gain_vfm (+0 params)"),
        ("dinov2s_semshade", "dinov2s_shade_tuned", "semshade_vs_shade_vfm (+0 params)"),
        # Row 3: DeepLabV3+ ResNet-50 (exact same 26.70M params -> CNN / SHADE ECCV 2022 backbone)
        ("r50_shade_tuned", "r50_baseline", "pure_strategy_gain_r50 (+0 params)"),
        ("r50_semshade", "r50_baseline", "pure_strategy_gain_r50 (+0 params)"),
        ("r50_semshade", "r50_shade_tuned", "semshade_vs_shade_r50 (+0 params)"),
        # Cross-architecture matched-parameter contrasts (~26.5M-27.4M)
        ("b2_baseline", "r50_baseline", "backbone_vit_vs_cnn_baseline"),
        ("dinov2s_baseline", "b2_baseline", "backbone_vfm_vs_b2_baseline (fewer params)"),
        ("dinov2s_baseline", "r50_baseline", "backbone_vfm_vs_r50_baseline (fewer params)"),
        ("dinov2s_shade_tuned", "b2_shade_tuned", "backbone_vfm_vs_b2_shade (fewer params)"),
        ("dinov2s_semshade", "b2_semshade", "backbone_vfm_vs_b2_semshade (fewer params)"),
        ("dinov2s_semshade", "r50_semshade", "backbone_vfm_vs_r50_semshade (fewer params)"),
    ]
    for a, b, attribution in pairs:
        if a in eval_dirs and b in eval_dirs:
            ci = paired_recording_bootstrap(eval_dirs[a], eval_dirs[b])
            ra, rb = row_by_arm[a], row_by_arm[b]
            contrasts.append(
                dict(
                    method=a,
                    control=b,
                    attribution=attribution,
                    delta_params_m=round((ra["params_m"] or 0.0) - (rb["params_m"] or 0.0), 2),
                    delta_trainable_m=round((ra["trainable_m"] or 0.0) - (rb["trainable_m"] or 0.0), 2),
                    **ci,
                )
            )
    if contrasts:
        with (out / "paired_bootstrap_ci.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(contrasts[0].keys()))
            writer.writeheader()
            writer.writerows(contrasts)

    # Summary bar plot: ACDC All vs Night vs Night Sky
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(rows))
    width = 0.26
    ax.bar(x - width, [r["acdc_all"] or 0 for r in rows], width, label="ACDC All", color="#2563eb")
    ax.bar(x, [r["night"] or 0 for r in rows], width, label="ACDC Night", color="#7c3aed")
    ax.bar(x + width, [r["night_sky"] or 0 for r in rows], width, label="Night Sky IoU", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels([r["arm"] for r in rows], rotation=22, ha="right")
    ax.set_ylabel("mIoU / IoU (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Matched-Parameter (~26.5-27.4M) Cityscapes -> ACDC Progression")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "matched_param_comparison.png", dpi=150)
    plt.close(fig)

    print(f"Wrote v3 comparison report to {out}")
    return rows, contrasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="arm=path_to_run_or_eval_zip")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    mapping = dict(item.split("=", 1) for item in args.run)
    generate_report(mapping, args.out)
