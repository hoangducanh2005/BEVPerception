#!/usr/bin/env python3
"""Checkpoint 5: are extracted trainval blobs contiguous, disjoint and complete? (read-only)

    python -I scripts/cp5_check_blob_contiguity.py --blob 01="/media/anhhd/New Volume/nuscenes" \
        --blob 02=/home/anhhd/dataset/nuscenes_2 --out-json results/checkpoint_5/val_blob0102/contiguity.json

Every file under samples/ and sweeps/ of each blob folder (all sensors) is mapped to its scene through
sample_data.json. Reports per blob: scene.json index range, files expected for those scenes vs present,
files unknown to the metadata; files present in two blobs; prev pointers that cross a scene boundary
(a scene would then depend on another blob); and the scenes on both sides of each boundary.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", type=Path, default=Path("/media/anhhd/New Volume/nuscenes/v1.0-trainval"))
    p.add_argument("--blob", action="append", required=True, help="NAME=folder with samples/ and sweeps/")
    p.add_argument("--out-json", type=Path, required=True)
    a = p.parse_args()
    roots = dict(x.split("=", 1) for x in a.blob)
    scenes = json.loads((a.meta / "scene.json").read_text())
    sidx = {s["token"]: i for i, s in enumerate(scenes)}
    logs = {x["token"]: x for x in json.loads((a.meta / "log.json").read_text())}
    samples = {s["token"]: s for s in json.loads((a.meta / "sample.json").read_text())}
    sd = json.loads((a.meta / "sample_data.json").read_text())
    by_tok = {x["token"]: x for x in sd}
    file_scene = {x["filename"]: sidx[samples[x["sample_token"]]["scene_token"]] for x in sd}
    cross = sum(1 for x in sd if x["prev"] and samples[by_tok[x["prev"]]["sample_token"]]["scene_token"] != samples[x["sample_token"]]["scene_token"])
    del sd, by_tok
    files, out = {}, {"meta": str(a.meta), "cross_scene_prev_pointers": cross, "blobs": {}}
    for b, r in roots.items():
        got = set()
        for top in ("samples", "sweeps"):
            for dp, _, fns in os.walk(Path(r) / top):
                rel = os.path.relpath(dp, r)
                got.update(f"{rel}/{f}" for f in fns)
        files[b] = got
        idx = Counter(file_scene.get(f, -1) for f in got)
        unknown = idx.pop(-1, 0)
        lo, hi = min(idx), max(idx)
        need = [f for f, i in file_scene.items() if lo <= i <= hi]
        out["blobs"][b] = {"root": r, "files": len(got), "unknown_files": unknown, "scene_index_range": [lo, hi], "n_scenes_with_files": len(idx),
                           "all_sensor_files_expected": len(need), "all_sensor_files_missing": sum(f not in got for f in need)}
    names = sorted(files)
    out["overlap_files"] = {f"{x}&{y}": len(files[x] & files[y]) for i, x in enumerate(names) for y in names[i + 1:]}

    def desc(i: int) -> dict:
        s, lg = scenes[i], logs[scenes[i]["log_token"]]
        return {"index": i, "name": s["name"], "log": lg["logfile"], "location": lg["location"],
                "t_first_us": samples[s["first_sample_token"]]["timestamp"], "t_last_us": samples[s["last_sample_token"]]["timestamp"]}

    ranges = sorted(v["scene_index_range"] for v in out["blobs"].values())
    out["boundaries"] = []
    for (_, hi), (lo2, _) in zip(ranges, ranges[1:]):
        gap = (samples[scenes[lo2]["first_sample_token"]]["timestamp"] - samples[scenes[hi]["last_sample_token"]]["timestamp"]) / 1e6
        out["boundaries"].append({"contiguous_indices": lo2 == hi + 1, "last_of_first": desc(hi), "first_of_next": desc(lo2), "time_gap_s": gap})
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
