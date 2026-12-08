#!/usr/bin/env python3
"""Checkpoint-5 Phase 13: why do same-camera occlusion events lack a track at an end?

Input: the Checkpoint-4 event benchmark (cp3_handoff_benchmark.py output) and, for the same method,
its tracks.pkl, plus the raw BEVFusion detections (detections.pkl) and GT (records.pkl).
For every occlusion event whose outcome is no_track_before / no_track_after / no_track_both,
each missing END (the visible keyframe where no tracker output of score >= 0.3 was matched to the
GT within 2 m) is classified from the DETECTOR first, then the tracker:

  detector level (decided from detections.pkl only, never from tracker output)
    D1 no_detection          no BEVFusion box of any class within 2 m (any score)
    D1b wrong_class          boxes within 2 m exist, but none of the GT class
    D2a filtered_low_score   best same-class box within 2 m has score < det_score_min (0.1): never enters the tracker
  tracker level (a same-class detection with score >= 0.1 exists within 2 m)
    T2b low_score_output     a tracker output of the class is within 2 m but its score < 0.3: the track
                             was updated by a 0.1-0.3 detection or is coasting with a decayed score
    T2c below_birth          detection in [0.1, high_score) with no track output nearby: too weak to
                             start a track, and no existing track took it
    T3 taken_by_neighbour    an output of score >= 0.3 is within 2 m, but the benchmark matched it to
                             another GT (two people, one confident box) -> crowd / association
    T4 lifecycle             a detection >= high_score exists but no output nearby (should not happen
                             for E2 except through deferral / reporting rules) -> inspect
    T5 unexplained           anything else

The benchmark's own matching is recomputed (same class, 2 m, score >= 0.3, one-to-one Hungarian) so
"taken by neighbour" is exact. GT is used for labelling only.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

DET_CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
VRU = ("pedestrian", "bicycle", "motorcycle")


def bench_matching(gt_boxes, gt_names, frame, score_thr, dist_thr):
    keep = [i for i in range(len(frame["names"])) if frame["names"][i] in VRU and frame["scores"][i] >= score_thr]
    if not len(gt_boxes) or not keep:
        return {}
    cost = np.full((len(gt_boxes), len(keep)), 1e6)
    for a in range(len(gt_boxes)):
        for b, j in enumerate(keep):
            if frame["names"][j] == gt_names[a]:
                d = np.hypot(*(gt_boxes[a, :2] - frame["boxes"][j, :2]))
                if d <= dist_thr:
                    cost[a, b] = d
    r, c = linear_sum_assignment(cost)
    return {int(x): keep[y] for x, y in zip(r, c) if cost[x, y] < 1e6}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--method", required=True, help="method label inside the benchmark JSON")
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--high-score", type=float, default=0.2)
    p.add_argument("--det-score-min", type=float, default=0.1)
    p.add_argument("--out-json", type=Path, required=True)
    a = p.parse_args()
    bench = json.loads(a.bench.read_text())
    args = bench["args"]
    scenes = [s.strip("'\" ") for s in args["scenes"].strip("[]").split(",")]
    score_thr, dist_thr = float(args["score_thr"]), float(args["match_dist"])
    recs = [r for r in pickle.load(a.records.open("rb"))["records"] if r["scene_name"] in set(scenes)]
    tracks = pickle.load(a.tracks.open("rb"))["tracks"]
    dets = pickle.load(a.detections.open("rb"))
    events = [e for e in bench["events"] if e["kind"] == "occlusion" and e["outcome"][a.method].startswith("no_track")]
    ends = []
    for e in events:
        o = e["outcome"][a.method]
        which = {"no_track_before": [0], "no_track_after": [1], "no_track_both": [0, 1]}[o]
        for w in which:
            fi = e["frames"][w]
            r = recs[fi]
            assert r["scene_name"] == e["scene"], "frame index mismatch with the benchmark"
            g = r["gt"]
            gi = [i for i in range(len(g["names"])) if g["instance_tokens"][i] == e["instance"]][0]
            gxy, cls = g["boxes"][gi, :2], e["class"]
            d = dets[r["token"]]
            dn = [DET_CLASSES[int(x)] for x in d["labels"]]
            dd = np.hypot(*(d["boxes"][:, :2] - gxy).T)
            near_any = [j for j in range(len(dn)) if dd[j] <= dist_thr]
            near_cls = [j for j in near_any if dn[j] == cls]
            best = max((float(d["scores"][j]) for j in near_cls), default=None)
            f = tracks[r["token"]]
            od = np.hypot(*(f["boxes"][:, :2] - gxy).T) if len(f["boxes"]) else np.zeros(0)
            out_near = [j for j in range(len(f["names"])) if f["names"][j] == cls and od[j] <= dist_thr]
            vru_rows = [i for i, n in enumerate(g["names"]) if n in VRU and np.hypot(*g["boxes"][i, :2]) <= 50.0]
            m = bench_matching(g["boxes"][vru_rows], [g["names"][i] for i in vru_rows], f, score_thr, dist_thr)
            matched_out = set(m.values())
            if not near_any:
                cat = "D1_no_detection"
            elif not near_cls:
                cat = "D1b_wrong_class"
            elif best < a.det_score_min:
                cat = "D2a_filtered_low_score"
            else:
                strong = [j for j in out_near if f["scores"][j] >= score_thr]
                weak = [j for j in out_near if f["scores"][j] < score_thr]
                if strong and all(j in matched_out for j in strong):
                    cat = "T3_taken_by_neighbour"
                elif weak:
                    cat = "T2b_low_score_output"
                elif best < a.high_score and not out_near:
                    cat = "T2c_below_birth"
                elif not out_near:
                    cat = "T4_lifecycle"
                else:
                    cat = "T5_unexplained"
            weak_status = Counter(f["status"][j] for j in out_near if f["scores"][j] < score_thr)
            ends.append({"scene": e["scene"], "frame_in_scene": fi - next(i for i, x in enumerate(recs) if x["scene_name"] == e["scene"]),
                         "event_frames": e["frames"], "end": "before" if w == 0 else "after", "outcome": o, "class": cls,
                         "gt_instance": e["instance"], "gt_num_pts": int(g["num_pts"][gi]), "gt_visibility": int(g["visibility"][gi]),
                         "gt_range_m": float(np.hypot(*g["boxes"][gi, :2])), "category": cat,
                         "best_same_class_det_score": best, "n_dets_within_2m_any_class": len(near_any),
                         "near_output_ids": [int(f["ids"][j]) for j in out_near], "near_output_scores": [round(float(f["scores"][j]), 3) for j in out_near],
                         "near_output_status": [f["status"][j] for j in out_near], "weak_output_status": dict(weak_status)})
    cats = Counter(x["category"] for x in ends)
    det_level = sum(v for k, v in cats.items() if k.startswith("D"))
    summary = {
        "method": a.method, "events": len(events), "outcomes": dict(Counter(e["outcome"][a.method] for e in events)), "missing_ends": len(ends),
        "categories": {k: {"n": v, "share": v / len(ends)} for k, v in sorted(cats.items())},
        "detector_level": {"n": det_level, "share": det_level / len(ends)}, "tracker_level": {"n": len(ends) - det_level, "share": 1 - det_level / len(ends)},
        "by_class": {c: dict(Counter(x["category"] for x in ends if x["class"] == c)) for c in VRU},
        "low_score_output_status": dict(sum((Counter(x["weak_output_status"]) for x in ends if x["category"] == "T2b_low_score_output"), Counter())),
        "gt_context_by_category": {k: {"median_num_pts": float(np.median([x["gt_num_pts"] for x in ends if x["category"] == k])),
                                       "median_range_m": float(np.median([x["gt_range_m"] for x in ends if x["category"] == k])),
                                       "visibility_levels": dict(Counter(x["gt_visibility"] for x in ends if x["category"] == k))} for k in cats},
        "det_score_histogram_tracker_level": dict(Counter(f"{int(10 * x['best_same_class_det_score']) / 10:.1f}" for x in ends if x["best_same_class_det_score"] is not None and not x["category"].startswith("D"))),
    }
    examples = defaultdict(list)
    for x in ends:
        if len(examples[x["category"]]) < 4:
            examples[x["category"]].append({k: x[k] for k in ("scene", "frame_in_scene", "end", "class", "gt_instance", "gt_num_pts", "gt_visibility",
                                                              "best_same_class_det_score", "near_output_ids", "near_output_scores", "near_output_status")})
    out = {"protocol": __doc__, "summary": summary, "examples": examples, "ends": ends}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
