#!/usr/bin/env python3
"""Checkpoint-5 Phase 12: audit of the local nuScenes trainval copy against the official splits.

Read-only. For every trainval scene: official split, position in scene.json, log, number of
keyframes, and the fraction of its required files present on disk:
  keyframe files of the 6 cameras + LIDAR_TOP, and the 9 previous LIDAR_TOP sweeps of every keyframe
  (what scripts/cp2_detect.py --complete-only needs; camera / radar sweeps are not needed).
Also measures, on the scenes already on disk, the bytes per scene of exactly those required
files, to estimate what each missing scene costs on disk.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

CAMS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/media/anhhd/New Volume/nuscenes"))
    p.add_argument("--files-root", type=Path, default=None, help="check sensor files under this root instead of --data-root (metadata still from --data-root)")
    p.add_argument("--out-json", type=Path, required=True)
    a = p.parse_args()
    files_root = a.files_root or a.data_root
    from nuscenes.utils.splits import create_splits_scenes

    meta = a.data_root / "v1.0-trainval"
    splits = create_splits_scenes()
    split_of = {s: "val" for s in splits["val"]} | {s: "train" for s in splits["train"]}
    scenes = json.loads((meta / "scene.json").read_text())
    logs = {x["token"]: x for x in json.loads((meta / "log.json").read_text())}
    sensors = {x["token"]: x["channel"] for x in json.loads((meta / "sensor.json").read_text())}
    calib = {x["token"]: sensors[x["sensor_token"]] for x in json.loads((meta / "calibrated_sensor.json").read_text())}
    samples = json.loads((meta / "sample.json").read_text())
    sample_scene = {s["token"]: s["scene_token"] for s in samples}
    sd = json.loads((meta / "sample_data.json").read_text())
    by_token = {x["token"]: x for x in sd}
    need = defaultdict(list)  # scene token -> required relative file names
    for x in sd:
        ch = calib[x["calibrated_sensor_token"]]
        if x["is_key_frame"] and (ch in CAMS or ch == "LIDAR_TOP"):
            st = sample_scene[x["sample_token"]]
            need[st].append(x["filename"])
            if ch == "LIDAR_TOP":  # 9 previous sweeps (may be keyframes of earlier samples)
                prev, k = x["prev"], 0
                while prev and k < 9:
                    y = by_token[prev]
                    need[st].append(y["filename"])
                    prev, k = y["prev"], k + 1
    del sd, by_token
    rows, bytes_per_scene = [], []
    for i, s in enumerate(scenes):
        files = sorted(set(need[s["token"]]))
        have = [f for f in files if (files_root / f).exists()]
        row = {"index": i, "name": s["name"], "split": split_of.get(s["name"], "?"), "log": logs[s["log_token"]]["logfile"],
               "location": logs[s["log_token"]]["location"], "keyframes": s["nbr_samples"], "required_files": len(files),
               "present_files": len(have), "complete": len(have) == len(files)}
        if row["complete"]:
            bytes_per_scene.append(sum(os.path.getsize(files_root / f) for f in files))
        rows.append(row)
    present_idx = [r["index"] for r in rows if r["present_files"] > 0]
    out = {
        "data_root": str(a.data_root), "files_root": str(files_root),
        "official": {"train": len(splits["train"]), "val": len(splits["val"]), "mini_train": splits["mini_train"], "mini_val": splits["mini_val"]},
        "scenes_with_any_file_on_disk": len(present_idx),
        "index_range_with_files": [min(present_idx), max(present_idx)] if present_idx else None,
        "required_bytes_per_complete_scene": {"n": len(bytes_per_scene), "mean_gb": sum(bytes_per_scene) / max(len(bytes_per_scene), 1) / 1e9,
                                               "min_gb": min(bytes_per_scene) / 1e9, "max_gb": max(bytes_per_scene) / 1e9},
        "scenes": rows,
    }
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=1))
    comp = [r for r in rows if r["complete"]]
    part = [r for r in rows if 0 < r["present_files"] < r["required_files"]]
    print(json.dumps({k: out[k] for k in ("scenes_with_any_file_on_disk", "index_range_with_files", "required_bytes_per_complete_scene")}, indent=1))
    print("complete:", len(comp), "train", sum(r["split"] == "train" for r in comp), "val", sum(r["split"] == "val" for r in comp), "| partial:", len(part),
          [(r["name"], r["split"], round(r["present_files"] / r["required_files"], 2)) for r in part][:20])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
