#!/usr/bin/env python3
"""Checkpoint-4 Phase 10.5: event coverage for the handoff / occlusion benchmark.

Reads the JSON of cp3_handoff_benchmark.py (event definitions unchanged from Checkpoint 3)
and reports, per event kind, class and method:

* conditional ID preservation  P(same id | matched at both ends)   (the Checkpoint-3 metric)
* end-to-end event success     P(matched at both ends AND same id) over ALL eligible events
* the counts behind both: eligible, tracked at both ends, missing a track (before / after / both),
  preserved, switched

with 95 % scene-cluster bootstrap intervals for both rates.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

KINDS = ("single_cam", "overlap", "handoff", "handoff_gap", "occlusion")


def boot(per_scene: dict, rng, n=2000):
    arr = np.array(list(per_scene.values()), dtype=float)  # [scenes, (num, den)]
    if not len(arr) or arr[:, 1].sum() == 0:
        return None, [None, None]
    rate = arr[:, 0].sum() / arr[:, 1].sum()
    bs = []
    for _ in range(n):
        s = arr[rng.integers(0, len(arr), len(arr))]
        if s[:, 1].sum():
            bs.append(s[:, 0].sum() / s[:, 1].sum())
    return float(rate), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.bench.read_text())
    methods = list(d["summary"])
    rng = np.random.default_rng(0)
    out = {}
    lines = ["| Event | Class | Method | Eligible | Both ends | No track (before / after / both) | Preserved | Switched | Conditional P(same id \\| both) | End-to-end success |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind in KINDS:
        for cls in ("all", "pedestrian", "bicycle", "motorcycle"):
            ev = [e for e in d["events"] if e["kind"] == kind and (cls == "all" or e["class"] == cls)]
            if not ev:
                continue
            for m in methods:
                c = Counter(e["outcome"][m] for e in ev)
                cond, e2e = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
                for e in ev:
                    o = e["outcome"][m]
                    e2e[e["scene"]][1] += 1
                    e2e[e["scene"]][0] += o == "id_preserved"
                    if o in ("id_preserved", "id_switch"):
                        cond[e["scene"]][1] += 1
                        cond[e["scene"]][0] += o == "id_preserved"
                rc, cc = boot(cond, rng)
                re, ce = boot(e2e, rng)
                row = {"eligible": len(ev), "both_ends": c["id_preserved"] + c["id_switch"], "no_track_before": c["no_track_before"],
                       "no_track_after": c["no_track_after"], "no_track_both": c["no_track_both"], "preserved": c["id_preserved"],
                       "switched": c["id_switch"], "conditional": rc, "conditional_ci95": cc, "end_to_end": re, "end_to_end_ci95": ce}
                out[f"{kind}/{cls}/{m}"] = row
                if cls in ("all", "pedestrian"):
                    f = lambda r, ci: "—" if r is None else f"{100 * r:.1f} % [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"  # noqa: E731
                    lines.append(f"| {kind} | {cls} | {m} | {row['eligible']} | {row['both_ends']} | {row['no_track_before']} / {row['no_track_after']} / {row['no_track_both']} | "
                                 f"{row['preserved']} | {row['switched']} | {f(rc, cc)} | {f(re, ce)} |")
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps({"source": str(a.bench), "event_counts": d["event_counts"], "rates": out}, indent=1))
    a.out_md.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
