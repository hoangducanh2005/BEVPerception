#!/usr/bin/env python3
"""Checkpoint-3 Phase 9: per-scene official devkit tracking metrics, and paired scene-level comparisons.

For every method (label=submission_track.json) and every val-23 scene, runs
cp2_eval_nuscenes.py restricted to that scene and to the given classes (default
pedestrian, the only VRU class present in most scenes). Then, for each pair
(reference, method): per-scene differences of AMOTA and IDS, the number of scenes
improved / worse / tied, a two-sided sign test, and a 95 % bootstrap interval of the
mean per-scene AMOTA difference. Scenes where a class has no GT give NaN and are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
SLIM = REPO / "artifacts/checkpoint_2/nuscenes_slim"


def evaluate(job):
    label, sub, scene, out, classes, version, data_root = job
    if (out / "compact_metrics.json").exists() or (out / "failed.txt").exists():
        return
    cmd = ["conda", "run", "-n", "uniad2.0", "python", "scripts/cp2_eval_nuscenes.py", "--task", "track", "--result-json", str(sub),
           "--output-dir", str(out), "--version", version, "--data-root", str(data_root), "--eval-set", "val",
           "--scenes", scene, "--classes", *classes]
    res = subprocess.run(cmd, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:  # e.g. no GT of the class left in the scene after the devkit filters
        out.mkdir(parents=True, exist_ok=True)
        (out / "failed.txt").write_text(res.stderr[-2000:])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", required=True, help="label=path/to/submission_track.json")
    p.add_argument("--reference", required=True, help="label of the reference method")
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--classes", nargs="+", default=["pedestrian"])
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--version", default="v1.0-val23-trainval", help="slim devkit version that contains the scenes")
    p.add_argument("--data-root", type=Path, default=SLIM)
    args = p.parse_args()
    methods = dict(m.split("=", 1) for m in args.methods)
    tag = "_".join(args.classes)
    jobs = [(lab, Path(sub), sc, args.out_root / tag / lab / sc, args.classes, args.version, args.data_root) for lab, sub in methods.items() for sc in args.scenes]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, jobs))
    table = {}
    for lab in methods:
        table[lab] = {}
        for sc in args.scenes:
            f = args.out_root / tag / lab / sc / "compact_metrics.json"
            if not f.exists():
                table[lab][sc] = {"amota": None, "ids": None, "gt": None, "note": "devkit failed (no evaluable GT)"}
                continue
            m = json.loads(f.read_text())
            pc = m["per_class_vru"]
            cls = args.classes[0]
            table[lab][sc] = {"amota": pc[cls]["amota"] if cls in pc else None, "ids": pc[cls]["ids"] if cls in pc else None,
                              "gt": pc[cls]["gt"] if cls in pc else None}
    rng = np.random.default_rng(0)
    comps = {}
    for lab in methods:
        if lab == args.reference:
            continue
        diffs, dids = [], []
        for sc in args.scenes:
            a, b = table[args.reference][sc], table[lab][sc]
            if a["amota"] is None or b["amota"] is None or np.isnan(a["amota"]) or np.isnan(b["amota"]):
                continue
            diffs.append(b["amota"] - a["amota"])
            dids.append(b["ids"] - a["ids"])
        diffs, dids = np.asarray(diffs), np.asarray(dids)
        up, down = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
        boots = [rng.choice(diffs, len(diffs)).mean() for _ in range(5000)] if len(diffs) else [np.nan]
        comps[lab] = {"scenes": int(len(diffs)), "mean_amota_diff": float(diffs.mean()) if len(diffs) else None,
                      "ci95_mean_diff": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                      "scenes_better": up, "scenes_worse": down, "scenes_tied": int(len(diffs) - up - down),
                      "sign_test_p": binomtest(up, up + down, 0.5).pvalue if up + down else None,
                      "total_ids_diff": int(dids.sum()) if len(dids) else None}
    out = {"classes": args.classes, "reference": args.reference, "per_scene": table, "paired_vs_reference": comps}
    (args.out_root / f"per_scene_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(comps, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
