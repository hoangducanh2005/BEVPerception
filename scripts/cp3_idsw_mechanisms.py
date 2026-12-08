#!/usr/bin/env python3
"""Checkpoint-3 Phase 7.4 / 9.3: classify every VRU identity change by failure mechanism.

Tracker outputs (score >= --score-thr) are matched one-to-one to GT VRU boxes (same
class, centre distance <= --match-dist), as in cp2_failure_analysis.py. For each GT
instance, consecutive matched observations a -> b with different track ids form an
identity-change event. Each event gets the first applicable mechanism:

  gap_detector_miss    b - a >= 2 and no same-class detection (score >= --det-score) within
                       --match-dist of the instance in any intermediate keyframe
  gap_tracker_loss     b - a >= 2 although the detector saw the instance in between
  neighbour_swap       the old id is matched to a *different* GT instance at b
  dense_proximity      another same-class GT instance within --near m at a or b
  outside_gate         the old track's constant-velocity prediction is > --gate m from the
                       new match (detection jump / velocity error)
  other

This is a custom diagnostic (not devkit IDS). GT identity labels events only.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

VRU = ("pedestrian", "bicycle", "motorcycle")
DET_CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
GATES = {"pedestrian": 1.5, "bicycle": 3.0, "motorcycle": 4.0}


def match(gt_xy, gt_names, out_xy, out_names, out_ok, dist) -> dict[int, int]:
    cand = [j for j in range(len(out_names)) if out_ok[j] and out_names[j] in VRU]
    if not len(gt_xy) or not cand:
        return {}
    cost = np.full((len(gt_xy), len(cand)), 1e6)
    for a in range(len(gt_xy)):
        for b, j in enumerate(cand):
            if out_names[j] == gt_names[a]:
                d = float(np.hypot(*(gt_xy[a] - out_xy[j])))
                if d <= dist:
                    cost[a, b] = d
    rows, cols = linear_sum_assignment(cost)
    return {int(r): cand[c] for r, c in zip(rows, cols) if cost[r, c] < 1e6}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--det-score", type=float, default=0.1)
    p.add_argument("--match-dist", type=float, default=2.0)
    p.add_argument("--near", type=float, default=1.0)
    p.add_argument("--gate", type=float, default=None, help="default: the class gate of baseline A")
    p.add_argument("--focus-scenes", nargs="*", default=[])
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    dets = pickle.load(args.detections.open("rb"))
    tracks = pickle.load(args.tracks.open("rb"))["tracks"]

    per_scene_frames = defaultdict(list)
    for r in recs:
        per_scene_frames[r["scene_name"]].append(r)
    events = []
    totals = Counter()
    for scene, frames in per_scene_frames.items():
        obs = defaultdict(list)  # instance -> [(fi, track_id, xy, v, name)]
        gt_at, det_at, out_at = [], [], []
        for fi, r in enumerate(frames):
            l2g = r["lidar2global"]
            g = r["gt"]
            rows = [i for i, n in enumerate(g["names"]) if n in VRU and g["num_pts"][i] > 0 and np.hypot(*g["boxes"][i, :2]) <= 40.0]
            gxy = (np.c_[g["boxes"][rows, :3], np.ones(len(rows))] @ l2g.T)[:, :2] if rows else np.zeros((0, 2))
            gnames = [g["names"][i] for i in rows]
            ginst = [g["instance_tokens"][i] for i in rows]
            f = tracks[r["token"]]
            oxy = (np.c_[f["boxes"][:, :3], np.ones(len(f["boxes"]))] @ l2g.T)[:, :2] if len(f["boxes"]) else np.zeros((0, 2))
            ov = (np.c_[f["boxes"][:, 7:9], np.zeros(len(f["boxes"]))] @ l2g[:3, :3].T)[:, :2] if len(f["boxes"]) else np.zeros((0, 2))
            ok = [s >= args.score_thr for s in f["scores"]]
            m = match(gxy, gnames, oxy, f["names"], ok, args.match_dist)
            for a, j in m.items():
                obs[ginst[a]].append((fi, int(f["ids"][j]), oxy[j], ov[j], gnames[a]))
            d = dets[r["token"]]
            dn = [DET_CLASSES[int(x)] for x in d["labels"]]
            dxy = (np.c_[d["boxes"][:, :3], np.ones(len(d["boxes"]))] @ l2g.T)[:, :2]
            det_at.append([(dn[k], dxy[k]) for k in range(len(dn)) if d["scores"][k] >= args.det_score and dn[k] in VRU])
            gt_at.append(dict(zip(ginst, zip(gnames, gxy))))
            out_at.append({int(f["ids"][j]): ginst[a] for a, j in m.items()})  # track id -> GT instance at this frame
        ts = [r["timestamp"] for r in frames]
        for inst, seq in obs.items():
            totals[seq[0][4]] += len(seq)
            for (fa, ida, xa, va, name), (fb, idb, xb, _, _) in zip(seq, seq[1:]):
                if ida == idb:
                    continue
                if fb - fa >= 2:
                    seen = any(any(n == name and np.hypot(*(xy - gt_at[k][inst][1])) <= args.match_dist for n, xy in det_at[k])
                               for k in range(fa + 1, fb) if inst in gt_at[k])
                    mech = "gap_tracker_loss" if seen else "gap_detector_miss"
                elif out_at[fb].get(ida) not in (None, inst):
                    mech = "neighbour_swap"
                elif any(o != inst and gt_at[k][o][0] == name and np.hypot(*(gt_at[k][o][1] - gt_at[k][inst][1])) <= args.near
                         for k in (fa, fb) for o in gt_at[k] if inst in gt_at[k]):
                    mech = "dense_proximity"
                else:
                    gate = args.gate or GATES.get(name, 3.0)
                    pred = xa + va * (ts[fb] - ts[fa])
                    mech = "outside_gate" if np.hypot(*(pred - xb)) > gate else "other"
                events.append({"scene": scene, "instance": inst, "class": name, "frames": [fa, fb], "ids": [ida, idb], "mechanism": mech})
    summary = {}
    for cls in (*VRU, "all"):
        sel = [e for e in events if cls == "all" or e["class"] == cls]
        summary[cls] = {"events": len(sel), "matched_observations": int(totals[cls]) if cls != "all" else int(sum(totals.values())),
                        **dict(Counter(e["mechanism"] for e in sel))}
    focus = {s: dict(Counter(e["mechanism"] for e in events if e["scene"] == s)) for s in args.focus_scenes}
    out = {"args": {k: str(v) for k, v in vars(args).items()}, "summary": summary, "focus_scenes": focus,
           "per_scene_events": dict(Counter(e["scene"] for e in events)), "events": events}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps({"summary": summary, "focus_scenes": focus}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
