#!/usr/bin/env python3
"""Checkpoint-3 Phase 9: uncertainty for the handoff / occlusion benchmark.

Reads the JSON written by cp3_handoff_benchmark.py. For each event kind and method:
the id-preservation rate among events tracked at both ends, with a 95 % scene-cluster
bootstrap interval (scenes resampled with replacement; events in one scene are not
independent). Paired comparisons use only events tracked at both ends by *both*
methods: counts of events where exactly one method preserves the id (discordant
pairs) with an exact two-sided binomial (McNemar) p-value.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

KINDS = ("single_cam", "overlap", "handoff", "handoff_gap", "occlusion")


def rate_ci(events, method, rng, n_boot=2000):
    by_scene = defaultdict(lambda: [0, 0])
    for e in events:
        o = e["outcome"][method]
        if o in ("id_preserved", "id_switch"):
            by_scene[e["scene"]][0] += o == "id_preserved"
            by_scene[e["scene"]][1] += 1
    if not by_scene:
        return None
    arr = np.array(list(by_scene.values()), dtype=float)
    rate = arr[:, 0].sum() / arr[:, 1].sum()
    boots = []
    for _ in range(n_boot):
        s = arr[rng.integers(0, len(arr), len(arr))]
        boots.append(s[:, 0].sum() / s[:, 1].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rate": float(rate), "ci95": [float(lo), float(hi)], "n_events": int(arr[:, 1].sum()), "n_scenes": len(arr)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--classes", nargs="+", default=["all", "pedestrian"])
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, default=None)
    args = p.parse_args()
    d = json.loads(args.bench.read_text())
    methods = list(d["summary"])
    rng = np.random.default_rng(0)
    out = {"rates": {}, "paired": {}}
    lines = ["| Event | Class | Events (tracked both ends, any method) | " + " | ".join(methods) + " |",
             "|---|---|---:|" + "---:|" * len(methods)]
    for kind in KINDS:
        for cls in args.classes:
            ev = [e for e in d["events"] if e["kind"] == kind and (cls == "all" or e["class"] == cls)]
            cells, n_any = [], sum(1 for e in ev if any(e["outcome"][m] in ("id_preserved", "id_switch") for m in methods))
            for m in methods:
                r = rate_ci(ev, m, rng)
                out["rates"][f"{kind}/{cls}/{m}"] = r
                cells.append("—" if r is None else f"{100 * r['rate']:.1f} % [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}] (n={r['n_events']})")
            lines.append(f"| {kind} | {cls} | {len(ev)} ({n_any}) | " + " | ".join(cells) + " |")
            for a, b in combinations(methods, 2):
                both = [e for e in ev if all(e["outcome"][m] in ("id_preserved", "id_switch") for m in (a, b))]
                a_only = sum(e["outcome"][a] == "id_preserved" and e["outcome"][b] == "id_switch" for e in both)
                b_only = sum(e["outcome"][b] == "id_preserved" and e["outcome"][a] == "id_switch" for e in both)
                pval = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else None
                out["paired"][f"{kind}/{cls}/{a}_vs_{b}"] = {"n_both": len(both), f"{a}_only_preserved": a_only, f"{b}_only_preserved": b_only, "mcnemar_p": pval}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1))
    md = "\n".join(lines) + "\n"
    if args.out_md:
        args.out_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
