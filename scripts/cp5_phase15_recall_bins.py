#!/usr/bin/env python3
"""Checkpoint 5 Phase 15: decompose AMOTA into recall coverage x tracking quality (diagnostic only).

    python scripts/cp5_phase15_recall_bins.py --eval-dirs label=results/.../<run>_track[_vru] ... --out-json out.json

The devkit samples 40 recall levels; AMOTA = sum of MOTAR over the reached levels / 40 (unreached levels
count as 0). So, per class,  AMOTA = (levels reached / 40) x (mean MOTAR over reached levels).
A change of AMOTA can therefore come from reaching one more recall level (more low-score boxes extend the
maximum recall) or from better MOTAR at the levels already reached. Reads metrics_details.json only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VRU = ("pedestrian", "bicycle", "motorcycle")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dirs", nargs="+", required=True, help="label=eval_dir")
    p.add_argument("--out-json", type=Path, required=True)
    a = p.parse_args()
    out = {}
    for item in a.eval_dirs:
        label, d = item.split("=", 1)
        details = json.loads((Path(d) / "metrics_details.json").read_text())
        out[label] = {}
        for c in VRU:
            if c not in details:
                continue
            motar = np.asarray(details[c]["motar"], dtype=float)
            rec = np.asarray(details[c]["recall"], dtype=float)
            reached = ~np.isnan(motar)
            n = len(motar)
            out[label][c] = {"levels": n, "levels_reached": int(reached.sum()), "max_recall": float(np.nanmax(rec)) if reached.any() else None,
                             "mean_motar_reached": float(np.nanmean(motar)) if reached.any() else None,
                             "amota_recomputed": float(np.nansum(motar) / n)}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=1))
    for label, cls in out.items():
        for c, v in cls.items():
            print(f"{label:28s} {c:10s} AMOTA {v['amota_recomputed']:.4f} = {v['levels_reached']}/{v['levels']} levels x MOTAR {v['mean_motar_reached'] or 0:.4f}  (max recall {v['max_recall'] or 0:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
