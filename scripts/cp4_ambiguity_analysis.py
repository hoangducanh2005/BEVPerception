#!/usr/bin/env python3
"""Checkpoint-4 Phase 11.1 / 11.4 / 11.5: association-ambiguity diagnostics for the pedestrian tracker.

Replays a pedestrian tracker (default: E2's pedestrian branch = C4 restricted to pedestrians) with an
association logger. The logger never changes a decision. For every accepted association it records:

  row margin      second-best feasible cost of the track row minus the chosen cost (gate-normalised;
                  inf when the track had a single feasible detection)
  column margin   the same along the detection column (competing tracks)
  ratio           chosen cost / second-best row cost
  global Δ        increase of the optimal assignment cost of the pair's connected feasibility component
                  when this pair is forbidden (inf if forbidding it lowers the number of matches);
                  a low Δ means a different one-to-one assignment is almost as good
  competitors     feasible tracks for the detection / feasible detections for the track
  density         other pedestrian detections within 1 / 2 / 3 m; nearest-neighbour distance
  gap             frames the track was unobserved before this association

GT is used OFFLINE only, to label each association: correct if the detection's nearest GT pedestrian
(<= 1 m) is the GT instance the track had at its previous observation, incorrect if both are labelled
and differ, unlabelled otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from bevdrive.tracking.mot_baseline import KFTracker  # noqa: E402
from cp4_track_class_specific import make_tracker, parse_config  # noqa: E402


def components(feasible: np.ndarray) -> list[tuple[list[int], list[int]]]:
    """Connected components of the bipartite feasibility graph."""

    n, m = feasible.shape
    seen_r, seen_c, out = set(), set(), []
    for r0 in range(n):
        if r0 in seen_r or not feasible[r0].any():
            continue
        rows, cols, stack = {r0}, set(), [("r", r0)]
        while stack:
            kind, i = stack.pop()
            nbrs = np.nonzero(feasible[i])[0] if kind == "r" else np.nonzero(feasible[:, i])[0]
            for j in nbrs:
                if kind == "r" and j not in cols:
                    cols.add(j)
                    stack.append(("c", j))
                elif kind == "c" and j not in rows:
                    rows.add(j)
                    stack.append(("r", j))
        seen_r |= rows
        seen_c |= cols
        out.append((sorted(rows), sorted(cols)))
    return out


def assignment_cost(c: np.ndarray, big: float) -> tuple[float, int]:
    r, k = linear_sum_assignment(c)
    vals = c[r, k]
    return float(vals[vals < big].sum()), int((vals < big).sum())


class Logger:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.matrices: list[dict] = []  # gate-normalised motion costs of multi-track components (one per component and pass)
        self._seen: set = set()

    def __call__(self, tr: KFTracker, track_idx, det_idx, cost, norm, pairs, stage, big) -> None:
        if not pairs:
            return
        feasible = cost < big
        comp_of = {}
        for ci, (rs, cs) in enumerate(components(feasible)):
            for r in rs:
                comp_of[r] = (rs, cs)
        r_index = {t: a for a, t in enumerate(track_idx)}
        c_index = {d: b for b, d in enumerate(det_idx)}
        xy = tr._frame["xy"]
        for t, d in pairs:
            a, b = r_index[t], c_index[d]
            row = norm[a][np.isfinite(norm[a])]
            col = norm[:, b][np.isfinite(norm[:, b])]
            sel = norm[a, b]
            row_others = np.sort(np.delete(norm[a], b)[np.isfinite(np.delete(norm[a], b))])
            col_others = np.sort(np.delete(norm[:, b], a)[np.isfinite(np.delete(norm[:, b], a))])
            rs, cs = comp_of[a]
            sub = cost[np.ix_(rs, cs)]
            base_cost, base_n = assignment_cost(sub, big)
            forb = sub.copy()
            forb[rs.index(a), cs.index(b)] = big
            alt_cost, alt_n = assignment_cost(forb, big)
            delta = (alt_cost - base_cost) if alt_n == base_n else np.inf
            dists = np.hypot(*(xy[det_idx] - xy[d]).T)
            dists = dists[dists > 1e-6]
            track = tr.tracks[t]
            self.rows.append({
                "scene": tr._frame["scene"], "t": tr._frame["t"], "track_id": track.track_id, "det": int(d), "stage": stage,
                "score": float(tr._frame["scores"][d]), "cost": float(sel),
                "row_margin": float(row_others[0] - sel) if len(row_others) else np.inf,
                "col_margin": float(col_others[0] - sel) if len(col_others) else np.inf,
                "ratio": float(sel / row_others[0]) if len(row_others) and row_others[0] > 0 else 0.0,
                "global_delta": float(delta), "row_feasible": int(len(row)), "col_feasible": int(len(col)),
                "component_tracks": len(rs), "component_dets": len(cs),
                "nn_dist": float(dists.min()) if len(dists) else np.inf,
                "dets_within_1m": int((dists <= 1).sum()), "dets_within_2m": int((dists <= 2).sum()), "dets_within_3m": int((dists <= 3).sum()),
                "gap": int(track.misses - 1), "det_xy": [float(v) for v in xy[d]],
            })
            key = (tr._frame["scene"], tr._frame["t"], tuple(rs), tuple(cs), stage)
            if len(rs) >= 2 and len(self.matrices) < 4000 and key not in self._seen:
                self._seen.add(key)
                subn = norm[np.ix_(rs, cs)]
                self.matrices.append({"scene": tr._frame["scene"], "t": tr._frame["t"], "track_ids": [tr.tracks[track_idx[r]].track_id for r in rs],
                                      "dets": [int(det_idx[c]) for c in cs], "cost": np.where(np.isfinite(subn), subn, np.nan).round(4).tolist(),
                                      "chosen": [[tr.tracks[tt].track_id, int(dd)] for tt, dd in pairs if r_index[tt] in rs]})


def auc(score_bad: np.ndarray, score_good: np.ndarray) -> float | None:
    """P(signal of an incorrect association < signal of a correct one): low margins should flag errors."""

    if not len(score_bad) or not len(score_good):
        return None
    from scipy.stats import rankdata

    x = np.r_[score_bad, score_good]
    x = np.where(np.isfinite(x), x, 1e9)
    r = rankdata(-x)  # high rank = low signal value
    return float((r[: len(score_bad)].sum() - len(score_bad) * (len(score_bad) + 1) / 2) / (len(score_bad) * len(score_good)))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--config", default=None, help="pedestrian tracker CLI args (default: E2 pedestrian = C4)")
    p.add_argument("--label", default="E2_pedestrian")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--out-matrices", type=Path, default=None)
    a = p.parse_args()
    cli = a.config or json.loads((REPO / "artifacts/checkpoint_4/phase_10/route_E2.json").read_text())["configs"]["C4"]
    cfg, _ = parse_config(cli)
    cfg.classes = ("pedestrian",)
    tr = make_tracker(cfg)
    log = Logger()
    tr.assoc_logger = log
    recs = [r for r in pickle.load(a.records.open("rb"))["records"] if r["scene_name"] in set(a.scenes)]
    dets = pickle.load(a.detections.open("rb"))
    track_inst: dict[int, str | None] = {}
    labels = []
    for r in recs:
        d = dets[r["token"]]
        names = [DETECTION_CLASSES[int(x)] for x in d["labels"]]
        n0 = len(log.rows)
        outs = tr.step(d["boxes"], d["scores"], names, r["lidar2global"], r["timestamp"], r["scene_token"])
        g = r["gt"]
        gi = [i for i, n in enumerate(g["names"]) if n == "pedestrian"]
        gxy = (np.c_[g["boxes"][gi, :3], np.ones(len(gi))] @ r["lidar2global"].T)[:, :2] if gi else np.zeros((0, 2))

        def inst_at(xy):
            if not len(gi):
                return None
            dd = np.hypot(*(gxy - xy).T)
            k = int(np.argmin(dd))
            return g["instance_tokens"][gi[k]] if dd[k] <= 1.0 else None

        for row in log.rows[n0:]:
            row["scene_name"] = r["scene_name"]
            di = inst_at(np.asarray(row["det_xy"]))
            ti = track_inst.get(row["track_id"])
            row["label"] = "unlabelled" if di is None or ti is None else ("correct" if di == ti else "incorrect")
            labels.append(row["label"])
        for o in outs:  # update each observed track's GT identity (offline labelling only)
            if o.status in ("matched", "new", "reactivated"):
                xy = (r["lidar2global"] @ np.r_[o.box_lidar[:3], 1.0])[:2]
                track_inst[o.track_id] = inst_at(xy)
    rows = log.rows
    lab = [x for x in rows if x["label"] != "unlabelled"]
    bad = [x for x in lab if x["label"] == "incorrect"]
    good = [x for x in lab if x["label"] == "correct"]
    summary = {"label": a.label, "config": cli, "frames": len(recs), "associations": len(rows), "labelled": len(lab),
               "incorrect": len(bad), "incorrect_rate": len(bad) / max(len(lab), 1)}
    signals = ["global_delta", "row_margin", "col_margin", "nn_dist"]
    summary["auc_low_value_flags_error"] = {s: auc(np.array([x[s] for x in bad]), np.array([x[s] for x in good])) for s in signals}
    summary["auc_high_value_flags_error"] = {s: auc(-np.array([x[s] for x in bad], dtype=float), -np.array([x[s] for x in good], dtype=float))
                                             for s in ("ratio", "col_feasible", "row_feasible", "dets_within_2m", "gap")}
    detector = {}
    for s, taus in (("global_delta", (0.05, 0.1, 0.2, 0.3, 0.5)), ("row_margin", (0.05, 0.1, 0.2, 0.3)), ("col_margin", (0.05, 0.1, 0.2, 0.3))):
        for tau in taus:
            flag = [x for x in lab if x[s] < tau]
            tp = sum(x["label"] == "incorrect" for x in flag)
            detector[f"{s}<{tau}"] = {"flagged_fraction": len(flag) / max(len(lab), 1), "precision": tp / max(len(flag), 1),
                                      "recall": tp / max(len(bad), 1),
                                      "error_rate_flagged": tp / max(len(flag), 1),
                                      "error_rate_unflagged": (len(bad) - tp) / max(len(lab) - len(flag), 1)}
    summary["ambiguity_detector"] = detector

    def bins(key, edges):
        out = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [x for x in lab if lo <= x[key] < hi]
            out[f"[{lo},{hi})"] = {"n": len(sel), "error_rate": sum(x["label"] == "incorrect" for x in sel) / max(len(sel), 1)}
        return out

    summary["by_nn_dist_m"] = bins("nn_dist", [0, 1, 2, 3, np.inf])
    summary["by_dets_within_2m"] = bins("dets_within_2m", [0, 1, 2, 3, 5, np.inf])
    summary["by_gap_frames"] = bins("gap", [0, 1, 2, 4, np.inf])
    summary["by_stage"] = {st: {"n": sum(x["stage"] == st for x in lab), "error_rate": sum(x["stage"] == st and x["label"] == "incorrect" for x in lab)
                                / max(sum(x["stage"] == st for x in lab), 1)} for st in ("main", "reactivation")}
    # 11.5 cascades: after an incorrect association, further incorrect associations of the same track within 5 frames
    by_track = defaultdict(list)
    for x in rows:
        by_track[(x["scene_name"], x["track_id"])].append(x)
    casc = []
    for seq in by_track.values():
        for i, x in enumerate(seq):
            if x["label"] == "incorrect":
                casc.append(sum(y["label"] == "incorrect" for y in seq[i + 1:] if y["t"] - x["t"] <= 2.6))
    summary["cascade_after_incorrect"] = {"incorrect_events": len(casc), "followed_by_another_incorrect_within_5_frames": int(sum(c > 0 for c in casc)),
                                          "mean_further_incorrect": float(np.mean(casc)) if casc else None}
    repeated = defaultdict(int)
    for x in bad:
        if x["stage"] == "reactivation":
            repeated[(x["scene_name"], x["track_id"])] += 1
    summary["wrong_reactivations"] = {"total": int(sum(repeated.values())), "tracks": len(repeated), "tracks_with_more_than_one": int(sum(v > 1 for v in repeated.values()))}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(summary, indent=1, default=float))
    keys = [k for k in rows[0] if k != "det_xy"]
    with a.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if a.out_matrices:
        a.out_matrices.write_text(json.dumps([m | {"scene_name": next((x["scene_name"] for x in rows if x["scene"] == m["scene"]), None)} for m in log.matrices]))
    print(json.dumps({k: summary[k] for k in ("associations", "labelled", "incorrect", "incorrect_rate", "auc_low_value_flags_error", "auc_high_value_flags_error")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
