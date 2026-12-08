#!/usr/bin/env python3
"""Checkpoint-3 Phase 6: top-down plot of one re-identification case, legacy (A0) vs fixed (A1) KF.

Shows, in the global frame, the GT trajectory of the pedestrian matched to ``--track-id`` (the
id A0 assigns after the gap) at ``--frame``, and every A0 / A1 output within ``--radius`` m of it
over a frame window: observed boxes as filled markers, coasted predictions as hollow markers,
labelled with the track id. The pedestrian gate (1.5 m) is drawn at the recovery frame.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def to_global(box_xy: np.ndarray, l2g: np.ndarray) -> np.ndarray:
    return (np.c_[box_xy, np.zeros(len(box_xy)), np.ones(len(box_xy))] @ l2g.T)[:, :2]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--a0", type=Path, required=True)
    p.add_argument("--a1", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--frame", type=int, required=True, help="frame index (within the scene) of the A0 re-id failure")
    p.add_argument("--track-id", type=int, required=True, help="A0 id after the gap")
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--radius", type=float, default=4.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] == args.scene]
    runs = {"A0 (legacy KF time step)": pickle.load(args.a0.open("rb"))["tracks"], "A1 (fixed)": pickle.load(args.a1.open("rb"))["tracks"]}
    rec = recs[args.frame]
    a0 = runs["A0 (legacy KF time step)"][rec["token"]]
    j = int(np.nonzero(a0["ids"] == args.track_id)[0][0])
    anchor = to_global(a0["boxes"][j : j + 1, :2], rec["lidar2global"])[0]
    gt = rec["gt"]
    gxy = to_global(gt["boxes"][:, :2], rec["lidar2global"])
    peds = [i for i in range(len(gt["names"])) if gt["names"][i] == "pedestrian"]
    inst = gt["instance_tokens"][min(peds, key=lambda i: np.hypot(*(gxy[i] - anchor)))]
    frames = range(max(0, args.frame - args.window), min(len(recs), args.frame + 2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True)
    for ax, (label, tracks) in zip(axes, runs.items()):
        path = []
        for fi in frames:
            r = recs[fi]
            g = r["gt"]
            k = [i for i in range(len(g["names"])) if g["instance_tokens"][i] == inst]
            if k:
                path.append(to_global(g["boxes"][k[0] : k[0] + 1, :2], r["lidar2global"])[0])
            f = tracks[r["token"]]
            if not len(f["ids"]):
                continue
            xy = to_global(f["boxes"][:, :2], r["lidar2global"])
            near = [i for i in range(len(f["ids"])) if f["names"][i] == "pedestrian" and np.hypot(*(xy[i] - anchor)) <= args.radius]
            for i in near:
                coasted = f["status"][i] == "coasted"
                colour = plt.cm.tab10(int(f["ids"][i]) % 10)
                ax.scatter(*xy[i], s=60, facecolors="none" if coasted else colour, edgecolors=colour, linewidths=1.6, zorder=3)
                ax.annotate(f"{int(f['ids'][i])}@{fi}", xy[i], fontsize=7, xytext=(3, 3), textcoords="offset points")
        path = np.asarray(path)
        if len(path):
            ax.plot(path[:, 0], path[:, 1], "k-", lw=1, zorder=1, label="GT trajectory")
            ax.scatter(path[:, 0], path[:, 1], s=10, c="k", zorder=2)
        ax.add_patch(plt.Circle(anchor, 1.5, fill=False, ls="--", color="grey", label="1.5 m pedestrian gate"))
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("global x (m)")
    axes[0].set_ylabel("global y (m)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"{args.scene}, frames {frames.start}-{frames.stop - 1}: filled = observed, hollow = coasted prediction, label = id@frame")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
