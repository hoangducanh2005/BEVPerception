#!/usr/bin/env python3
"""Checkpoint-3 Phase 7/8: audit lost-track reactivations against GT identity.

For every tracker output with status ``reactivated``, the GT instance at that frame
(same class, nearest centre within --match-dist) is compared with the GT instance the
same track id had at its last observed (matched / new / reactivated) frame before the
gap. Outcomes: correct (same instance), false (different instance), unlabelled (no GT
within reach at either end, e.g. a false-positive track). GT is used only for this audit.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

OBSERVED = ("matched", "new", "reactivated")


def nearest_instance(record: dict, name: str, xy_lidar: np.ndarray, max_dist: float) -> str | None:
    g = record["gt"]
    idx = [i for i in range(len(g["names"])) if g["names"][i] == name]
    if not idx:
        return None
    d = [float(np.hypot(*(g["boxes"][i, :2] - xy_lidar))) for i in idx]
    k = int(np.argmin(d))
    return g["instance_tokens"][idx[k]] if d[k] <= max_dist else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--match-dist", type=float, default=2.0)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    tracks = pickle.load(args.tracks.open("rb"))["tracks"]
    last_obs: dict[int, tuple[str | None, int]] = {}
    outcome = Counter()
    by_class = Counter()
    gaps = Counter()
    scene = None
    for fi, r in enumerate(recs):
        if r["scene_name"] != scene:
            scene, last_obs = r["scene_name"], {}
        f = tracks[r["token"]]
        for i, tid in enumerate(f["ids"]):
            tid, st, name = int(tid), f["status"][i], f["names"][i]
            if st not in OBSERVED:
                continue
            inst = nearest_instance(r, name, f["boxes"][i, :2], args.match_dist)
            if st == "reactivated" and tid in last_obs:
                prev, prev_fi = last_obs[tid]
                res = "unlabelled" if inst is None or prev is None else ("correct" if inst == prev else "false")
                outcome[res] += 1
                by_class[(name, res)] += 1
                gaps[fi - prev_fi] += 1
            last_obs[tid] = (inst, fi)
    out = {"reactivations": sum(outcome.values()), "outcome": dict(outcome),
           "by_class": {f"{n}/{o}": c for (n, o), c in sorted(by_class.items())}, "gap_frames": dict(sorted(gaps.items()))}
    labelled = outcome["correct"] + outcome["false"]
    out["precision_labelled"] = outcome["correct"] / labelled if labelled else None
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
