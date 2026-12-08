#!/usr/bin/env python3
"""Checkpoint-4 Phase 11: before/after comparison of pedestrian assignments (E0 vs a crowd-aware variant).

Both trackers are replayed side by side on the same frames. Up to the first association call where
their accepted pairs differ, their states are identical (same ids), so that call is a clean
before/after comparison. For every scene, the first differing call is recorded with the
gate-normalised motion costs, both choices and the GT verdict of each chosen pair (GT used offline only).
Writes a JSON summary and a figure of up to four cases.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from cp4_track_class_specific import make_tracker, parse_config  # noqa: E402


class CallLog:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, tr, track_idx, det_idx, cost, norm, pairs, stage, big) -> None:
        self.calls.append({"tids": [tr.tracks[t].track_id for t in track_idx], "dets": list(map(int, det_idx)), "norm": norm.copy(),
                           "pairs": sorted((tr.tracks[t].track_id, int(d)) for t, d in pairs), "stage": stage})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--variant-route", type=Path, required=True, help="route JSON of the crowd-aware variant (pedestrian config 'P')")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-png", type=Path, required=True)
    a = p.parse_args()
    base_cli = json.loads((REPO / "artifacts/checkpoint_4/phase_10/route_E2.json").read_text())["configs"]["C4"]
    var_cli = json.loads(a.variant_route.read_text())["configs"]["P"]
    recs = [r for r in pickle.load(a.records.open("rb"))["records"] if r["scene_name"] in set(a.scenes)]
    dets = pickle.load(a.detections.open("rb"))
    cases, frames_differ = [], 0
    for scene in a.scenes:
        trs, logs = [], []
        for cli in (base_cli, var_cli):
            cfg, _ = parse_config(cli)
            cfg.classes = ("pedestrian",)
            tr = make_tracker(cfg)
            log = CallLog()
            tr.assoc_logger = log
            trs.append(tr)
            logs.append(log)
        found = False
        for r in (x for x in recs if x["scene_name"] == scene):
            d = dets[r["token"]]
            names = [DETECTION_CLASSES[int(x)] for x in d["labels"]]
            n0 = [len(lg.calls) for lg in logs]
            for tr in trs:
                tr.step(d["boxes"], d["scores"], names, r["lidar2global"], r["timestamp"], r["scene_token"])
            if found:
                continue
            new = [lg.calls[n:] for lg, n in zip(logs, n0)]
            for c0, c1 in zip(*new):
                if c0["pairs"] != c1["pairs"]:
                    frames_differ += 1
                    g = r["gt"]
                    gi = [i for i, n in enumerate(g["names"]) if n == "pedestrian"]
                    gxy = (np.c_[g["boxes"][gi, :3], np.ones(len(gi))] @ r["lidar2global"].T)[:, :2] if gi else np.zeros((0, 2))
                    det_xy = trs[0]._frame["xy"]

                    def inst(dd):
                        if not gi:
                            return None
                        dist = np.hypot(*(gxy - det_xy[dd]).T)
                        k = int(np.argmin(dist))
                        return g["instance_tokens"][gi[k]] if dist[k] <= 1.0 else None

                    cases.append({"scene": scene, "t": float(r["timestamp"]), "stage": c0["stage"], "tids": c0["tids"], "dets": c0["dets"],
                                  "norm": np.where(np.isfinite(c0["norm"]), c0["norm"], np.nan).round(3).tolist(),
                                  "pairs_E0": c0["pairs"], "pairs_variant": c1["pairs"],
                                  "det_instance": {str(dd): inst(dd) for dd in c0["dets"]}})
                    found = True
                    break
    out = {"base": base_cli, "variant": var_cli, "scenes_with_a_differing_decision": len(cases), "cases": cases}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=1))
    show = cases[:4]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(4.8 * len(show), 4.4))
        for ax, c in zip(np.atleast_1d(axes), show):
            m = np.array(c["norm"], dtype=float)
            ax.imshow(m, cmap="Blues_r", vmin=0, vmax=1)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    if np.isfinite(m[i, j]):
                        ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
            for pairs, colour, off in ((c["pairs_E0"], "#2a78d6", 0.0), (c["pairs_variant"], "#eb6834", 0.12)):
                for tid, dd in pairs:
                    i, j = c["tids"].index(tid), c["dets"].index(dd)
                    ax.add_patch(plt.Rectangle((j - 0.5 + off, i - 0.5 + off), 1 - 2 * off, 1 - 2 * off, fill=False, ec=colour, lw=2.2))
            ax.set_xticks(range(len(c["dets"])), [f"det {dd}" for dd in c["dets"]], fontsize=7, rotation=45)
            ax.set_yticks(range(len(c["tids"])), [f"track {t}" for t in c["tids"]], fontsize=7)
            ax.set_title(f"{c['scene']} ({c['stage']})", fontsize=9)
        fig.suptitle("First differing assignment per scene: blue = E0 (C4), orange = crowd-aware variant (motion cost shown)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        a.out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out_png, dpi=120)
    print(json.dumps({"scenes": len(a.scenes), "scenes_with_a_differing_decision": len(cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
