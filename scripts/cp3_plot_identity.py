#!/usr/bin/env python3
"""Checkpoint-3 Phase 8 figure: identity discrimination of H1 / H2 embeddings vs geometry (pedestrians)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLS = {"geometry (CV prediction)": "#0b0b0b", "H1 centre": "#2a78d6", "H1 3x3 ROI": "#1baf7a", "H2 B-large query": "#eb6834"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h1", type=Path, required=True)
    p.add_argument("--h2", type=Path, required=True)
    p.add_argument("--label", default="val-23")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    h1, h2 = json.loads(a.h1.read_text())["kinds"], json.loads(a.h2.read_text())["kinds"]
    src = {"H1 centre": h1["center_ctr"], "H1 3x3 ROI": h1["roi3_ctr"], "H2 B-large query": h2["h2_raw"]}
    ks = [1, 2, 3, 4]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    geo = [h2["h2_raw"][f"pedestrian/k{k}"]["reid_top1_geometry"] for k in ks]
    ax1.plot(ks, [100 * g for g in geo], "-o", color=COLS["geometry (CV prediction)"], lw=2, label="geometry (CV prediction)")
    for name, d in src.items():
        ax1.plot(ks, [100 * d[f"pedestrian/k{k}"]["reid_top1_embedding"] for k in ks], "-o", color=COLS[name], lw=2, label=name)
        ax2.plot(ks, [d[f"pedestrian/k{k}"]["auc_hard"] for k in ks], "-o", color=COLS[name], lw=2, label=name)
    ax1.set_title(f"Pick the right pedestrian among nearby candidates, {a.label}\n(top-1 %, candidates within 2 m of the CV prediction)", loc="left", fontsize=10)
    ax1.set_ylabel("top-1 accuracy (%)")
    ax2.axhline(0.5, color="#52514e", ls=":", lw=1)
    ax2.text(1, 0.51, "chance", fontsize=8, color="#52514e")
    ax2.set_title(f"Same person vs a different person within 2 m, {a.label}\n(ROC-AUC of cosine similarity)", loc="left", fontsize=10)
    ax2.set_ylabel("ROC-AUC")
    for ax in (ax1, ax2):
        ax.set_xticks(ks, [f"{k} keyframe{'s' if k > 1 else ''} apart" for k in ks])
        ax.grid(alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
