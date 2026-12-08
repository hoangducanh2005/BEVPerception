#!/usr/bin/env python3
"""Checkpoint-4 Phase 10.4: identity metrics at one fixed operating point (run in env ``uniad2.0``: motmetrics).

Supplementary, NOT official nuScenes metrics. For each VRU class, tracker outputs with
score >= --score-thr are matched to GT with py-motmetrics (CLEAR-MOT + ID metrics,
Ristani et al.) using the 2-D centre distance in metres (pairs beyond --max-dist are
infeasible), per scene, then aggregated. GT = boxes of the class with >= 1 LiDAR point
within --max-range m of the ego LiDAR (the nuScenes class range for VRUs is 40 m).
Differences from the devkit: one operating point instead of the recall sweep; no
bike-rack filtering. Recall / precision are reported with every identity number so
switch counts can be read against coverage.

``--self-test`` checks the conversion on hand-computed toy sequences and exits.
HOTA / AssA / DetA are not computed: TrackEval is not installed and nothing may be
downloaded (reported as N/A).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import motmetrics as mm
import numpy as np

VRU = ("pedestrian", "bicycle", "motorcycle")
COUNTS = ["idtp", "idfp", "idfn", "num_objects", "num_predictions", "num_matches", "num_switches", "num_fragmentations",
          "num_false_positives", "num_misses", "num_unique_objects", "mostly_tracked"]


def aggregate(per_scene) -> dict:
    """Sum per-scene counts (identities never cross scenes, so the per-scene ID matchings are independent)."""

    t = {k: float(sum(r[k] for r in per_scene)) for k in COUNTS}
    dummy = float(sum(r.get("dummy_frames", 0) for r in per_scene))
    for k in ("idfp", "num_predictions", "num_false_positives"):
        t[k] -= dummy
    dist = sum(r["motp"] * r["num_matches"] for r in per_scene if r["num_matches"])
    t["idf1"] = 2 * t["idtp"] / (2 * t["idtp"] + t["idfp"] + t["idfn"]) if t["idtp"] + t["idfp"] + t["idfn"] else None
    t["idp"] = t["idtp"] / (t["idtp"] + t["idfp"]) if t["idtp"] + t["idfp"] else None
    t["idr"] = t["idtp"] / (t["idtp"] + t["idfn"]) if t["idtp"] + t["idfn"] else None
    t["recall"] = t["num_matches"] / t["num_objects"] if t["num_objects"] else None
    t["precision"] = t["num_matches"] / t["num_predictions"] if t["num_predictions"] else None
    t["mota"] = 1 - (t["num_misses"] + t["num_false_positives"] + t["num_switches"]) / t["num_objects"] if t["num_objects"] else None
    t["motp_m"] = dist / t["num_matches"] if t["num_matches"] else None
    return t


def dist_matrix(gt_xy: np.ndarray, hyp_xy: np.ndarray, max_dist: float) -> np.ndarray:
    if len(gt_xy) == 0 or len(hyp_xy) == 0:
        return np.empty((len(gt_xy), len(hyp_xy)))
    d = np.linalg.norm(gt_xy[:, None, :] - hyp_xy[None, :, :], axis=-1)
    d[d > max_dist] = np.nan  # motmetrics: NaN = not allowed to match
    return d


DUMMY_HID = -1


def accumulate(frames) -> tuple[mm.MOTAccumulator, int]:
    """frames: list of (gt_ids, gt_xy, hyp_ids, hyp_xy, max_dist) -> (accumulator, dummy frames).

    motmetrics 1.1.3 with pandas 1.2 raises in the ID global assignment when a frame has GT but no
    hypothesis. Such frames get one dummy hypothesis that can never match (all distances NaN); its
    exact contribution (one false positive / prediction / IDFP per dummy frame, nothing else) is
    removed in ``aggregate``. Checked by the self-test against hand-computed values.
    """

    acc = mm.MOTAccumulator(auto_id=True)
    dummy = 0
    for gt_ids, gt_xy, hyp_ids, hyp_xy, max_dist in frames:
        gt_xy, hyp_xy, hyp_ids = np.asarray(gt_xy).reshape(-1, 2), np.asarray(hyp_xy).reshape(-1, 2), list(hyp_ids)
        d = dist_matrix(gt_xy, hyp_xy, max_dist)
        if len(gt_ids) and not hyp_ids:
            hyp_ids, d, dummy = [DUMMY_HID], np.full((len(gt_ids), 1), np.nan), dummy + 1
        acc.update(list(gt_ids), hyp_ids, d)
    return acc, dummy


def compute(frames, metrics, name):
    acc, dummy = accumulate(frames)
    row = mm.metrics.create().compute(acc, metrics=metrics, name=name)
    return {k: float(row[k].iloc[0]) for k in metrics}, dummy


def self_test() -> dict:
    a, b = np.array([0.0, 0.0]), np.array([5.0, 0.0])
    m = COUNTS + ["motp"]
    # 1. Two objects, two hypotheses swapping halfway: IDTP 4 of 8 -> IDF1 0.5; 2 switches; MOTA 0.75.
    swap = [(["a", "b"], [a, b], [1, 2], [a, b], 2.0)] * 2 + [(["a", "b"], [a, b], [2, 1], [a, b], 2.0)] * 2
    r, dm = compute(swap, m, "swap")
    t1 = aggregate([{**r, "dummy_frames": dm}])
    # 2. Distance gate: 1.9 m matches, 2.1 m does not.
    r, dm = compute([(["a"], [a], [1], [a + [1.9, 0]], 2.0), (["a"], [a], [1], [a + [2.1, 0]], 2.0)], m, "gate")
    t2 = aggregate([{**r, "dummy_frames": dm}])
    # 3. GT present with no hypothesis, then a match (the motmetrics edge case): IDTP 1, IDFN 1, IDFP 0 -> IDF1 2/3.
    r, dm = compute([([1], [a], [], [], 2.0), ([1], [a], [5], [a], 2.0)], m, "gt_only")
    t3 = aggregate([{**r, "dummy_frames": dm}])
    # 4. Perfect tracking.
    r, dm = compute([(["a"], [a], [7], [a], 2.0)] * 5, m, "perfect")
    t4 = aggregate([{**r, "dummy_frames": dm}])
    return {
        "swap_idf1_0.5_switches_2_mota_0.75": bool(np.isclose(t1["idf1"], 0.5) and t1["num_switches"] == 2 and np.isclose(t1["mota"], 0.75)),
        "gate_1.9m_match_2.1m_miss": (t2["num_matches"], t2["num_misses"], t2["num_false_positives"]) == (1, 1, 1),
        "gt_only_frame_idf1_2/3_fp_0_pred_1": bool(np.isclose(t3["idf1"], 2 / 3) and t3["num_false_positives"] == 0 and t3["num_predictions"] == 1
                                                  and t3["num_misses"] == 1 and t3["idfp"] == 0),
        "perfect_idf1_1": bool(np.isclose(t4["idf1"], 1.0) and t4["num_switches"] == 0),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--records", type=Path)
    p.add_argument("--scenes", nargs="+")
    p.add_argument("--tracks", type=Path, nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--max-dist", type=float, default=2.0)
    p.add_argument("--max-range", type=float, default=40.0)
    p.add_argument("--out-json", type=Path)
    args = p.parse_args()
    if args.self_test:
        checks = self_test()
        print(json.dumps(checks, indent=1))
        return 0 if all(checks.values()) else 1
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    mh = mm.metrics.create()
    out = {"protocol": {"score_thr": args.score_thr, "max_center_dist_m": args.max_dist, "gt": f">=1 LiDAR point, <= {args.max_range} m",
                        "library": f"py-motmetrics {mm.__version__}", "official": False, "hota_assa_deta": "N/A (TrackEval not installed; no downloads allowed)"},
           "self_test": self_test(), "methods": {}}
    for label, path in zip(args.labels, args.tracks):
        tracks = pickle.load(path.open("rb"))["tracks"]
        res = {}
        for cls in VRU:
            accs, names = [], []
            for scene in sorted({r["scene_name"] for r in recs}):
                frames = []
                gt_int: dict[str, int] = {}  # motmetrics 1.1.3 mis-indexes string object ids: use ints in a disjoint range
                for r in (x for x in recs if x["scene_name"] == scene):
                    g = r["gt"]
                    gi = [i for i, n in enumerate(g["names"]) if n == cls and g["num_pts"][i] >= 1 and np.hypot(*g["boxes"][i, :2]) <= args.max_range]
                    f = tracks[r["token"]]
                    hi = [j for j, n in enumerate(f["names"]) if n == cls and f["scores"][j] >= args.score_thr and np.hypot(*f["boxes"][j, :2]) <= args.max_range]
                    frames.append(([gt_int.setdefault(g["instance_tokens"][i], 10**9 + len(gt_int)) for i in gi], g["boxes"][gi, :2] if gi else np.zeros((0, 2)),
                                   [int(f["ids"][j]) for j in hi], f["boxes"][hi, :2] if hi else np.zeros((0, 2)), args.max_dist))
                accs.append(accumulate(frames))
                names.append(scene)
            # motmetrics 1.1.3 + this pandas cannot merge accumulators (generate_overall); aggregate counts instead
            rows = []
            for (acc, dummy), sc in zip(accs, names):
                if not acc._indices:  # no GT and no prediction of this class in the whole scene: contributes nothing
                    continue
                one = mh.compute(acc, metrics=COUNTS + ["motp"], name=sc)
                rows.append({**{k: (float(one[k].iloc[0]) if one[k].iloc[0] == one[k].iloc[0] else 0.0) for k in COUNTS + ["motp"]},
                             "dummy_frames": dummy, "scene": sc})
            res[cls] = aggregate(rows)
            res[cls]["per_scene_idf1"] = {r["scene"]: aggregate([r])["idf1"] for r in rows}
        out["methods"][label] = res
        print(label, {c: {k: round(res[c][k], 4) for k in ("idf1", "recall", "precision", "num_switches", "num_fragmentations")} for c in VRU})
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
