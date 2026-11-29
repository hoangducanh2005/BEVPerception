#!/usr/bin/env python3
"""Checkpoint-3 Phase 9 figure: global-id preservation per event kind, with 95 % scene-bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
KINDS = [("single_cam", "single camera\n(control)"), ("overlap", "camera overlap"), ("handoff", "camera handoff"),
         ("handoff_gap", "handoff after\nan occlusion gap"), ("occlusion", "occlusion,\nsame camera")]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    st = json.loads(a.stats.read_text())["rates"]
    methods = list(json.loads(a.bench.read_text())["summary"])
    fig, ax = plt.subplots(figsize=(13, 4.8))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for k, (kind, _) in enumerate(KINDS):
            r = st[f"{kind}/all/{m}"]
            xs.append(k + (i - (len(methods) - 1) / 2) * width)
            ys.append(100 * r["rate"])
            lo.append(100 * (r["rate"] - r["ci95"][0]))
            hi.append(100 * (r["ci95"][1] - r["rate"]))
        ax.bar(xs, ys, width, color=COLOURS[i], edgecolor="white", label=m)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#52514e", elinewidth=1, capsize=2)
    n = [st[f"{kind}/all/{methods[1]}"]["n_events"] for kind, _ in KINDS]
    ax.set_xticks(range(len(KINDS)), [f"{lab}\n(n={c})" for (_, lab), c in zip(KINDS, n)], fontsize=9)
    ax.set_ylim(70, 100)
    ax.set_ylabel("global track id preserved (%)")
    ax.set_title("val-23 VRU events: is the same global id kept across the event? (95 % scene-bootstrap intervals)", loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=len(methods), fontsize=9, loc="lower left")
    ax.yaxis.grid(True, color="#e4e3df")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
