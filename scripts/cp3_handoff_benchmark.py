#!/usr/bin/env python3
"""Checkpoint-3 Phase 9: camera-handoff / occlusion event benchmark for global 3D track IDs.

The trackers here keep one identity per object in a unified 3D frame; there are no
per-camera track IDs. This benchmark therefore measures whether the *global* track
ID assigned to a GT VRU instance is preserved across changes in which camera sees it.

Camera visibility evidence (per keyframe, per camera, per GT VRU box within 50 m):
  * the box centre projects in front of the camera (depth > 0.5 m) inside the image, and
  * at least ``--min-cam-points`` LiDAR returns *inside the box* project into that image
    (line-of-sight evidence; a box projecting into an image alone does not prove visibility).
A frame is "visible" for an instance when some camera has evidence and the nuScenes
visibility level is >= ``--min-vis-level`` (2 = 40-60 %). The primary camera is the one
receiving most in-box LiDAR returns.

Events between visible keyframes t and t+k of one instance (k = 1, or 2..5 with every
intermediate keyframe annotated but not visible), with C_t = cameras with evidence:
  single_cam      k = 1, C_t == C_t+k, one camera (control)
  overlap         k = 1, >= 2 cameras at either end, or a camera added / dropped, not a handoff
  handoff         k = 1, the object left at least one camera AND entered another
                  (C_t \\ C_t+k and C_t+k \\ C_t both non-empty)
  handoff_gap     k >= 2, C_t and C_t+k disjoint (re-appears in a different camera)
  occlusion       k >= 2, C_t and C_t+k share a camera (re-appears in the same view)
Outcome per event, from tracker outputs matched one-to-one to GT (same class, centre
distance <= ``--match-dist``, score >= ``--score-thr``): id_preserved | id_switch |
no_track_before | no_track_after | no_track_both. GT identity labels events only.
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
CAMS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
EVENTS = ("single_cam", "overlap", "handoff", "handoff_gap", "occlusion")
OUTCOMES = ("id_preserved", "id_switch", "no_track_before", "no_track_after", "no_track_both")


def points_in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    x, y, z, dx, dy, dz, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    p = points[:, :3] - [x, y, z]
    lx, ly = c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]
    return (np.abs(lx) <= dx / 2) & (np.abs(ly) <= dy / 2) & (p[:, 2] >= 0) & (p[:, 2] <= dz)


def camera_evidence(record: dict, box: np.ndarray, pts: np.ndarray, min_points: int) -> dict[str, int]:
    """camera -> number of in-box LiDAR returns projecting into it (only cameras where the centre is in view)."""

    out = {}
    centre = np.r_[box[:2], box[2] + box[5] / 2]
    for cam in CAMS:
        info = record["images"][cam]
        l2c, k = np.asarray(info["lidar2cam"]), np.asarray(info["cam2img"])[:3, :3]
        w, h = info["width"], info["height"]
        c = l2c[:3, :3] @ centre + l2c[:3, 3]
        if c[2] <= 0.5:
            continue
        uv = k @ c
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        if not (0 <= u < w and 0 <= v < h):
            continue
        n = 0
        if len(pts):
            q = pts @ l2c[:3, :3].T + l2c[:3, 3]
            front = q[:, 2] > 0.5
            if front.any():
                uvq = q[front] @ k.T
                uu, vv = uvq[:, 0] / uvq[:, 2], uvq[:, 1] / uvq[:, 2]
                n = int(((uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)).sum())
        if n >= min_points:
            out[cam] = n
    return out


def match_tracks(gt_boxes, gt_names, frame, args) -> dict[int, int]:
    """GT row -> tracker id (same class, centre distance, score threshold, one-to-one)."""

    keep = [i for i in range(len(frame["names"])) if frame["names"][i] in VRU and frame["scores"][i] >= args.score_thr]
    if not len(gt_boxes) or not keep:
        return {}
    cost = np.full((len(gt_boxes), len(keep)), 1e6)
    for a in range(len(gt_boxes)):
        for b, j in enumerate(keep):
            if frame["names"][j] == gt_names[a]:
                d = np.hypot(*(gt_boxes[a, :2] - frame["boxes"][j, :2]))
                if d <= args.match_dist:
                    cost[a, b] = d
    rows, cols = linear_sum_assignment(cost)
    return {int(r): int(frame["ids"][keep[c]]) for r, c in zip(rows, cols) if cost[r, c] < 1e6}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--tracks", type=Path, nargs="+", required=True, help="tracks.pkl of each method (label=path)")
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--min-cam-points", type=int, default=1)
    p.add_argument("--min-vis-level", type=int, default=2)
    p.add_argument("--max-gap", type=int, default=5)
    p.add_argument("--match-dist", type=float, default=2.0)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    methods = {lab: pickle.load(path.open("rb"))["tracks"] for lab, path in zip(args.labels, args.tracks)}

    # 1. per-instance visibility timeline + tracker id per method
    timeline = defaultdict(list)  # (scene, inst) -> [(frame_idx, name, visible, primary, cams, {method: id})]
    for fi, r in enumerate(recs):
        gt = r["gt"]
        rows = [i for i, n in enumerate(gt["names"]) if n in VRU and np.hypot(*gt["boxes"][i, :2]) <= 50.0]
        if not rows:
            continue
        pts = np.fromfile(r["lidar_path"], dtype=np.float32).reshape(-1, 5)[:, :3]
        boxes, names = gt["boxes"][rows], [gt["names"][i] for i in rows]
        ids = {lab: match_tracks(boxes, names, tr[r["token"]], args) for lab, tr in methods.items()}
        for a, i in enumerate(rows):
            inside = pts[points_in_box(pts, boxes[a])] if gt["num_pts"][i] > 0 else np.zeros((0, 3))
            cams = camera_evidence(r, boxes[a], inside, args.min_cam_points) if len(inside) else {}
            visible = bool(cams) and int(gt["visibility"][i]) >= args.min_vis_level
            primary = max(cams, key=cams.get) if cams else None
            timeline[(r["scene_name"], gt["instance_tokens"][i])].append(
                (fi, names[a], visible, primary, sorted(cams), {lab: ids[lab].get(a) for lab in methods}))

    # 2. events
    events = []
    for (scene, inst), seq in timeline.items():
        seq.sort(key=lambda x: x[0])
        vis_idx = [k for k, e in enumerate(seq) if e[2]]
        for a, b in zip(vis_idx, vis_idx[1:]):
            ea, eb = seq[a], seq[b]
            gap = eb[0] - ea[0]
            if gap < 1 or gap > args.max_gap or (gap > 1 and b - a != gap):
                continue  # instance left the annotation timeline in between: not an event
            before, after = set(ea[4]), set(eb[4])
            if gap == 1:
                if before - after and after - before:
                    kind = "handoff"  # left at least one camera and entered another
                elif len(before) >= 2 or len(after) >= 2 or before != after:
                    kind = "overlap"
                else:
                    kind = "single_cam"
            else:
                kind = "handoff_gap" if not (before & after) else "occlusion"
            row = {"scene": scene, "instance": inst, "class": ea[1], "kind": kind, "frames": [ea[0], eb[0]],
                   "cams_before": ea[4], "cams_after": eb[4], "primary": [ea[3], eb[3]], "outcome": {}}
            for lab in methods:
                ia, ib = ea[5][lab], eb[5][lab]
                row["outcome"][lab] = ("no_track_both" if ia is None and ib is None else "no_track_before" if ia is None
                                       else "no_track_after" if ib is None else "id_preserved" if ia == ib else "id_switch")
            events.append(row)

    # 3. summary with denominators
    summary = {}
    for lab in methods:
        table = {}
        for kind in EVENTS:
            for cls in (*VRU, "all"):
                sel = [e for e in events if e["kind"] == kind and (cls == "all" or e["class"] == cls)]
                cnt = Counter(e["outcome"][lab] for e in sel)
                both = cnt["id_preserved"] + cnt["id_switch"]
                table[f"{kind}/{cls}"] = {"events": len(sel), **{o: cnt[o] for o in OUTCOMES},
                                          "tracked_both_ends": both,
                                          "id_preservation_rate": cnt["id_preserved"] / both if both else None}
        summary[lab] = table
    result = {"args": {k: str(v) for k, v in vars(args).items()}, "frames": len(recs), "instances": len(timeline),
              "event_counts": dict(Counter(e["kind"] for e in events)), "summary": summary, "events": events}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=1))
    print("events:", result["event_counts"])
    for lab, table in summary.items():
        print(lab, {k: (v["tracked_both_ends"], None if v["id_preservation_rate"] is None else round(v["id_preservation_rate"], 3))
                    for k, v in table.items() if k.endswith("/all")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
