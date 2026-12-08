#!/usr/bin/env python3
"""Plot A vs B (mini-trained) vs B-large from the official devkit outputs.

Every number is read from results/ (devkit metrics_summary.json and the
failure-analysis JSONs); nothing is typed in by hand.

    python scripts/cp2_plot_comparison.py            # -> outputs/phase_05/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

# Validated categorical slots 1-3 (dataviz reference palette, light mode, all-pairs PASS).
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHODS = [  # (label, colour, val-23 track dir, mini_val track dir, val-23 failure json)
    ("A: BEVFusion + Kalman/Hungarian (no training)", "#2a78d6",
     "results/phase_05/A_val23_track", "results/phase_03/kf_default", "results/phase_05/failures_A_val23.json"),
    ("B: TrackFormer trained on 8 scenes", "#eb6834",
     "results/phase_05/B_mini_val23_track", "results/phase_04/main_temporal_track", "results/phase_05/failures_B_mini_val23.json"),
    ("B-large: TrackFormer trained on 69 scenes", "#1baf7a",
     "results/phase_05/B_large_val23_track", "results/phase_05/B_large_mini_val_track", "results/phase_05/failures_B_large_val23.json"),
]
VRU = ("pedestrian", "bicycle", "motorcycle")
FOOTER = ("Training:  A = none (fixed rules)  ·  B = 8 mini_train scenes (323 keyframes)  ·  "
          "B-large = 69 scenes: 61 trainval01 train-split + 8 mini_train (2,746 keyframes).  BEVFusion is used as-is (not retrained) by all three.\n"
          "Test:  val-23 = 23 trainval01 val-split scenes (914 keyframes), and mini_val (2 scenes, 81 keyframes). No test scene was used for training or "
          "threshold tuning.  Official nuScenes devkit (tracking_nips_2019).")


def summary(track_dir: str) -> dict:
    return json.loads((REPO / track_dir / "metrics_summary.json").read_text())


def amota_rows(s: dict) -> dict[str, float]:
    lm = s["label_metrics"]["amota"]
    return {
        "Overall\n(7 classes)": s["amota"],
        "VRU\n(mean of 3)": sum(lm[c] for c in VRU) / 3,
        "Pedestrian": lm["pedestrian"],
        "Bicycle": lm["bicycle"],
        "Motorcycle": lm["motorcycle"],
        "Car": lm["car"],
    }


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, groups: list[str], values: list[list[float]], fmt: str, label_size: float = 8.5) -> None:
    n = len(values)
    width = 0.8 / n
    for i, ((label, colour, *_), vals) in enumerate(zip(METHODS, values)):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        # surface-coloured edge = the 2px gap between adjacent bars
        bars = ax.bar(xs, vals, width, color=colour, edgecolor=SURFACE, linewidth=2, label=label, zorder=2)
        for b, v in zip(bars, vals):  # value labels: relief for the low-contrast aqua slot
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=label_size, color=INK)
    ax.set_xticks(range(len(groups)), groups, color=INK, fontsize=10)


def plot_amota(out: Path) -> None:
    val23 = [amota_rows(summary(m[2])) for m in METHODS]
    mini = [amota_rows(summary(m[3])) for m in METHODS]
    groups = list(val23[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [3, 1.25]}, facecolor=SURFACE)
    grouped_bars(ax1, groups, [[r[g] for g in groups] for r in val23], "{:.3f}")
    ax1.set_title("AMOTA per class on val-23 (23 scenes, 914 keyframes)", loc="left", color=INK, fontsize=12, pad=10)
    sets = ["mini_val\n(2 scenes)", "val-23\n(23 scenes)"]
    key = "VRU\n(mean of 3)"
    grouped_bars(ax2, sets, [[mi[key], va[key]] for mi, va in zip(mini, val23)], "{:.3f}")
    ax2.set_title("VRU AMOTA on both test sets", loc="left", color=INK, fontsize=12, pad=10)
    for ax in (ax1, ax2):
        style(ax)
        ax.set_ylim(0, 0.95)
        ax.set_ylabel("AMOTA (higher is better)", color=INK_2)
    a, old, new = (r[key] for r in val23)
    fig.suptitle(f"More training data lifts B: VRU AMOTA {old:.3f} → {new:.3f}.  B-large ≈ A ({new:.3f} vs {a:.3f}): "
                 "ahead on bicycle/motorcycle/car, behind on pedestrian.", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    fig.text(0.01, 0.015, FOOTER, color=INK_2, fontsize=8.3, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_pedestrian_errors(out: Path) -> None:
    kinds = [("idsw", "ID switch"), ("frag", "Fragmentation"), ("miss_occluded", "Miss (occluded)"),
             ("miss_visible", "Miss (visible)"), ("fp", "False positive")]
    counts = [json.loads((REPO / m[4]).read_text())["counts"]["pedestrian"] for m in METHODS]
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=SURFACE)
    devkit_ids = [int(summary(m[2])["label_metrics"]["ids"]["pedestrian"]) for m in METHODS]
    grouped_bars(ax, [name for _, name in kinds], [[c[key] for key, _ in kinds] for c in counts], "{:,.0f}")
    style(ax)
    ax.set_ylabel("count (lower is better)", color=INK_2)
    ax.set_ylim(0, max(c["fp"] for c in counts) * 1.15)
    ax.set_title(f"Pedestrian errors on val-23 ({counts[0]['gt']:,} GT instances within 40 m, score ≥ 0.3)",
                 loc="left", color=INK, fontsize=11, pad=10)
    fig.suptitle("B-large fragments less and misses fewer occluded pedestrians than A, but has more ID switches and false positives.",
                 x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    fig.text(0.01, 0.015, "Counted by scripts/cp2_failure_analysis.py with the same rules for all three. The official devkit counts "
             "ID switches differently (A {}, B {}, B-large {}).".format(*devkit_ids), color=INK_2, fontsize=8.3, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.86))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs/phase_05")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_amota(args.out_dir / "amota_comparison.png")
    plot_pedestrian_errors(args.out_dir / "pedestrian_errors.png")
    print(args.out_dir / "amota_comparison.png")
    print(args.out_dir / "pedestrian_errors.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
