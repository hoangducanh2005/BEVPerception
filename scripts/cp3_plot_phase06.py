#!/usr/bin/env python3
"""Checkpoint-3 Phase 6 figure: real-data size of the legacy KF time-step error, and its identity effect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, A0C, A1C = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--impact", type=Path, required=True, help="bug_impact_<split>.json")
    p.add_argument("--label", default="val-23")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    d = json.loads(args.impact.read_text())
    raw = np.asarray(d["dt_bug_discrepancy_on_A1"]["_raw"]["pedestrian"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.hist(raw, bins=np.linspace(0, 5, 51), color=A1C, edgecolor="white")
    ax1.axvline(1.5, color=INK, ls="--", lw=1)
    ax1.text(1.55, ax1.get_ylim()[1] * 0.9, "pedestrian gate 1.5 m", color=INK, fontsize=9)
    frac = float((raw > 1.5).mean())
    ax1.set_title(f"Legacy KF over-extrapolation, pedestrians, {args.label}\n"
                  f"{len(raw):,} predictions after >=1 miss; median {np.median(raw):.2f} m; {100 * frac:.1f}% beyond the gate",
                  loc="left", fontsize=10, color=INK)
    ax1.set_xlabel("position error of the legacy prediction vs the correct one (m)", color=INK2)
    ax1.set_ylabel("predictions", color=INK2)
    gaps = ["1", "2", "3"]
    for k, (name, colour) in enumerate((("A0", A0C), ("A1", A1C))):
        rec = d["identity_events"][name]["recoveries_by_gap"].get("pedestrian", {})
        vals = [rec.get(g, 0) for g in gaps]
        xs = np.arange(len(gaps)) + (k - 0.5) * 0.38
        bars = ax2.bar(xs, vals, 0.38, color=colour, edgecolor="white", label=f"{name} ({'legacy' if name == 'A0' else 'fixed'})")
        for b, v in zip(bars, vals):
            ax2.annotate(str(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax2.set_xticks(range(len(gaps)), [f"{g} missed frame{'s' if g != '1' else ''}" for g in gaps])
    ax2.set_title(f"Pedestrian tracks recovered with the same id after a gap, {args.label}", loc="left", fontsize=10, color=INK)
    ax2.set_ylabel("recoveries", color=INK2)
    ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.yaxis.grid(True, color="#e4e3df")
        ax.set_axisbelow(True)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
