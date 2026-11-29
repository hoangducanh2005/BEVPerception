#!/usr/bin/env python3
"""Checkpoint-4 Phase 11 figures from the real association logs of cp4_ambiguity_analysis.py.

1. Error rate of pedestrian associations vs column margin, temporal gap and local density (train-61 and val-23).
2. Cost matrices of real *incorrect* associations in a dense component (chosen pairs marked), so the
   assignment alternative that GT supports can be inspected.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def rate(rows, key, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if r["label"] != "unlabelled" and lo <= float(r[key]) and (float(r[key]) < hi or hi == np.inf)]
        bad = sum(r["label"] == "incorrect" for r in sel)
        out.append((100 * bad / len(sel) if sel else 0.0, len(sel)))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--matrices", type=Path, required=True)
    p.add_argument("--matrix-csv", type=Path, required=True)
    p.add_argument("--focus-scenes", nargs="+", default=["scene-0016", "scene-0017", "scene-0018"])
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    panels = [("col_margin", [0, 0.05, 0.1, 0.2, 0.3, 1.0, np.inf], ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-1", "single\ntrack"], "column margin (gate-normalised)"),
              ("gap", [0, 1, 2, 4, np.inf], ["0", "1", "2-3", ">=4"], "frames unobserved before the association"),
              ("dets_within_2m", [0, 1, 2, 3, 5, np.inf], ["0", "1", "2", "3-4", ">=5"], "other pedestrian detections within 2 m")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colours = ["#2a78d6", "#eb6834"]
    for ax, (key, edges, ticks, title) in zip(axes, panels):
        width = 0.38
        for i, (path, lab) in enumerate(zip(a.csv, a.labels)):
            rr = rate(load_rows(path), key, edges)
            xs = np.arange(len(rr)) + (i - 0.5) * width
            bars = ax.bar(xs, [x[0] for x in rr], width, color=colours[i], edgecolor="white", label=lab)
            for b, (_, n) in zip(bars, rr):
                ax.annotate(f"n={n}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6)
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("incorrect associations (%)")
        ax.yaxis.grid(True, color="#e4e3df")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Pedestrian association errors vs ambiguity signals (E2 pedestrian branch; GT used offline only)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.out_dir / "ambiguity_error_rates.png", dpi=120)
    plt.close(fig)

    rows = load_rows(a.matrix_csv)
    bad = {(r["scene"], round(float(r["t"]), 3), int(r["track_id"])) for r in rows if r["label"] == "incorrect"}
    good = {(r["scene"], round(float(r["t"]), 3), int(r["track_id"])) for r in rows if r["label"] == "correct"}
    scene_name = {r["scene"]: r["scene_name"] for r in rows}
    mats = json.loads(a.matrices.read_text())
    picked, used = [], set()
    for m in mats:
        sig = (m["scene"], round(float(m["t"]), 3), tuple(m["track_ids"]))
        if sig in used:
            continue
        if scene_name.get(m["scene"]) not in a.focus_scenes or len(m["track_ids"]) < 3:
            continue
        keys = [(m["scene"], round(float(m["t"]), 3), int(t)) for t, _ in m["chosen"]]
        if any(k in bad for k in keys):
            picked.append((m, keys))
            used.add(sig)
        if len(picked) == 4:
            break
    if picked:
        fig, axes = plt.subplots(1, len(picked), figsize=(4.6 * len(picked), 4.2))
        axes = np.atleast_1d(axes)
        for ax, (m, keys) in zip(axes, picked):
            c = np.array(m["cost"], dtype=float)
            im = ax.imshow(c, cmap="Blues_r", vmin=0, vmax=1)
            for i in range(c.shape[0]):
                for j in range(c.shape[1]):
                    if np.isfinite(c[i, j]):
                        ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7, color="#0b0b0b")
            for (tid, det), k in zip(m["chosen"], keys):
                i, j = m["track_ids"].index(tid), m["dets"].index(det)
                colour = "#e34948" if k in bad else ("#1baf7a" if k in good else "#52514e")
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=colour, lw=2.5))
            ax.set_xticks(range(len(m["dets"])), [f"det {d}" for d in m["dets"]], fontsize=7, rotation=45)
            ax.set_yticks(range(len(m["track_ids"])), [f"track {t}" for t in m["track_ids"]], fontsize=7)
            ax.set_title(f"{scene_name[m['scene']]}  t={m['t'] - min(float(r['t']) for r in rows if r['scene'] == m['scene']):.1f}s", fontsize=9)
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, label="gate-normalised motion cost (blank = outside gate)")
        fig.suptitle("Real dense-pedestrian cost matrices: chosen pairs boxed (red = wrong identity by GT, green = correct)", x=0.01, ha="left", fontsize=10)
        fig.savefig(a.out_dir / "cost_matrices_incorrect_cases.png", dpi=120, bbox_inches="tight")
    print(a.out_dir, len(picked))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
