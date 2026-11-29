#!/usr/bin/env python3
"""Checkpoint-3 Phase 6: measure the real-data impact of the two Baseline-A defects.

1. KF time propagation (fix_predict_dt). The constant-velocity model keeps the
   velocity fixed while a track is unobserved. The legacy code therefore moved a
   track that had been missed for m frames by v * sum_{j=1..m+1}(t_j - t_obs)
   instead of v * (t_{m+1} - t_obs). The discrepancy at frame m+1 is
   |v| * sum_{j=1..m}(t_j - t_obs). It is evaluated on the *fixed* run (A1),
   at every coasted output (m >= 1 earlier misses) and every recovery
   (match after >= 1 coasted frame), and compared with the class gate.
2. Coasted geometry (fix_coast_geometry). A1 and A2 associate identically (the
   flag only changes output formatting), so their coasted boxes are compared
   one-to-one: xy, z and yaw differences.

Also counts identity events that the fix can change: recoveries after a gap,
and same-frame "coasted + new" pairs of one class within the gate (a coasted
track that was not re-associated while a new id was born next to it).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bevdrive.tracking.mot_baseline import DEFAULT_GATES_M  # noqa: E402

VRU = ("pedestrian", "bicycle", "motorcycle")


def load_tracks(run_dir: Path) -> dict:
    return pickle.load((run_dir / "tracks.pkl").open("rb"))["tracks"]


def ordered_frames(records_path: Path, tokens: set[str]) -> list[dict]:
    recs = pickle.load(records_path.open("rb"))["records"]
    return [r for r in recs if r["token"] in tokens]


def identity_events(tracks: dict, frames: list[dict]) -> dict:
    """Recoveries after a coasted gap, and coasted+new pairs within the class gate."""

    rec = defaultdict(lambda: defaultdict(int))
    dup = defaultdict(int)
    last_status: dict[int, str] = {}
    gap_len: dict[int, int] = {}
    scene = None
    for r in frames:
        if r["scene_name"] != scene:
            scene, last_status, gap_len = r["scene_name"], {}, {}
        f = tracks[r["token"]]
        seen = set()
        for i, tid in enumerate(f["ids"]):
            tid, st, name = int(tid), f["status"][i], f["names"][i]
            seen.add(tid)
            if st == "coasted":
                gap_len[tid] = gap_len.get(tid, 0) + 1
            elif st == "matched" and last_status.get(tid) == "coasted":
                rec[name][min(gap_len.get(tid, 0), 4)] += 1
                gap_len[tid] = 0
            else:
                gap_len[tid] = 0
            last_status[tid] = st
        for tid in list(last_status):
            if tid not in seen:
                last_status.pop(tid)
                gap_len.pop(tid, None)
        boxes = f["boxes"]
        coasted = [i for i, s in enumerate(f["status"]) if s == "coasted"]
        new = [i for i, s in enumerate(f["status"]) if s == "new"]
        for c in coasted:
            for n in new:
                if f["names"][c] == f["names"][n] and np.hypot(*(boxes[c, :2] - boxes[n, :2])) <= DEFAULT_GATES_M.get(f["names"][c], 3.0):
                    dup[f["names"][c]] += 1
    return {"recoveries_by_gap": {k: dict(v) for k, v in rec.items()}, "coasted_new_pairs_within_gate": dict(dup)}


def dt_discrepancy(tracks: dict, frames: list[dict]) -> dict:
    """Legacy-vs-fixed position discrepancy at every prediction of a previously missed track."""

    out = defaultdict(list)
    obs_t: dict[int, float] = {}
    miss_times: dict[int, list[float]] = {}
    coast_speed: dict[int, float] = {}  # KF speed while unobserved (constant under the CV model)
    scene = None
    for r in frames:
        if r["scene_name"] != scene:
            scene, obs_t, miss_times, coast_speed = r["scene_name"], {}, {}, {}
        f, t = tracks[r["token"]], r["timestamp"]
        for i, tid in enumerate(f["ids"]):
            tid, st, name = int(tid), f["status"][i], f["names"][i]
            speed = float(np.hypot(*f["boxes"][i, 7:9]))
            if st in ("matched", "new"):
                if st == "matched" and miss_times.get(tid):  # recovery after >= 1 miss
                    out[name].append((coast_speed[tid] * sum(tm - obs_t[tid] for tm in miss_times[tid]), "recovery"))
                obs_t[tid], miss_times[tid] = t, []
            elif st == "coasted" and tid in obs_t:
                coast_speed[tid] = speed
                if miss_times[tid]:
                    out[name].append((speed * sum(tm - obs_t[tid] for tm in miss_times[tid]), "coasted"))
                miss_times[tid].append(t)
    summary = {"_raw": {name: [round(x, 4) for x, _ in rows] for name, rows in out.items()}}
    for name, rows in out.items():
        d = np.array([x for x, _ in rows])
        gate = DEFAULT_GATES_M.get(name, 3.0)
        summary[name] = {
            "events": len(d),
            "recovery_events": sum(1 for _, k in rows if k == "recovery"),
            "median_m": float(np.median(d)) if len(d) else None,
            "p90_m": float(np.percentile(d, 90)) if len(d) else None,
            "max_m": float(d.max()) if len(d) else None,
            "gate_m": gate,
            "frac_exceeding_half_gate": float((d > gate / 2).mean()) if len(d) else None,
            "frac_exceeding_gate": float((d > gate).mean()) if len(d) else None,
        }
    return summary


def geometry_diff(tracks_a: dict, tracks_b: dict) -> dict:
    """Coasted-box differences between A1 (legacy geometry) and A2 (fixed geometry)."""

    rows = defaultdict(list)
    for token, fa in tracks_a.items():
        fb = tracks_b[token]
        assert list(fa["ids"]) == list(fb["ids"]), "A1 and A2 must associate identically"
        for i, st in enumerate(fa["status"]):
            if st != "coasted":
                continue
            a, b = fa["boxes"][i], fb["boxes"][i]
            dyaw = (a[6] - b[6] + np.pi) % (2 * np.pi) - np.pi
            rows[fa["names"][i]].append((np.hypot(*(a[:2] - b[:2])), abs(a[2] - b[2]), abs(dyaw)))
    out = {}
    for name, r in rows.items():
        r = np.array(r)
        out[name] = {
            "coasted_boxes": len(r),
            "xy_median_m": float(np.median(r[:, 0])), "xy_max_m": float(r[:, 0].max()),
            "z_median_m": float(np.median(r[:, 1])), "z_p90_m": float(np.percentile(r[:, 1], 90)), "z_max_m": float(r[:, 1].max()),
            "yaw_median_deg": float(np.degrees(np.median(r[:, 2]))), "yaw_p90_deg": float(np.degrees(np.percentile(r[:, 2], 90))),
            "yaw_max_deg": float(np.degrees(r[:, 2].max())),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a0", type=Path, required=True, help="run dir of A0 (legacy)")
    p.add_argument("--a1", type=Path, required=True, help="run dir of A1 (dt fix)")
    p.add_argument("--a2", type=Path, required=True, help="run dir of A2 (dt + geometry fix)")
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    t0, t1, t2 = (load_tracks(d) for d in (args.a0, args.a1, args.a2))
    frames = ordered_frames(args.records, set(t1))
    result = {
        "frames": len(frames),
        "dt_bug_discrepancy_on_A1": dt_discrepancy(t1, frames),
        "identity_events": {"A0": identity_events(t0, frames), "A1": identity_events(t1, frames)},
        "coasted_geometry_A1_vs_A2": geometry_diff(t1, t2),
        "outputs_per_status": {
            name: {st: int(sum(s == st for f in tr.values() for s in f["status"])) for st in ("matched", "new", "coasted")}
            for name, tr in (("A0", t0), ("A1", t1), ("A2", t2))
        },
        "distinct_ids": {name: len({int(i) for f in tr.values() for i in f["ids"]}) for name, tr in (("A0", t0), ("A1", t1), ("A2", t2))},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
