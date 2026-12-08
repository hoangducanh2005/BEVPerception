#!/usr/bin/env python3
"""Checkpoint 5: frozen-tracker validation on every official val scene of trainval blobs 01 + 02.

    python scripts/cp5_run_val_blob0102.py [--from-step N] [--only-step N] [--dry-run]

Everything new goes to one experiment folder:
  artifacts/checkpoint_5/val_blob0102/   symlink data root, detections, merged records, slim devkit metadata,
                                         split definitions, tracker runs
  results/checkpoint_5/val_blob0102/     metrics, diagnostics, summary
Blob 01 is read from the data disk (mounted read-only); blob 02 from ~/dataset/nuscenes_2 through a symlink
data root. Nothing is written into either dataset folder, nothing is deleted.

Splits (official val scenes; none is used to choose any setting):
  b01val23    the 23 val scenes of blob 01 (= val-23), detections re-computed -> reproducibility vs Checkpoints 2-4
  b02val8     the 8 val scenes of blob 02 (scene-0103..0110; scene-0103 is also mini_val, the other 7 are new)
  b0102val31  both blobs (31 scenes)

Steps:
  1 preflight   data disk mounted, blob-02 folder present, blobs contiguous, scene lists, free space
  2 data root   data_root_b02/: samples, sweeps -> nuscenes_2; v1.0-trainval, maps -> data disk
  3 detect      scripts/cp2_detect.py --complete-only, NO --cache-bev (detections only), one run per blob
  4 merge       merged records.pkl / detections.pkl; reproducibility of the new detections vs the cached ones
  5 splits      slim devkit metadata + split.json per split
  6 freeze      SHA-256 of the frozen tracker configurations, recorded before any tracker runs
  7 track+eval  C0, C4, E2 once per split + official devkit (all 7 classes)
  8 diagnostics identity metrics @0.3, handoff / occlusion events, event coverage, E2 occlusion failure analysis
  9 summary     results/checkpoint_5/val_blob0102/summary.{json,md}
 10 per scene   pedestrian AMOTA / IDS per scene on all 31 scenes, paired vs C0 (sign test, bootstrap CI)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PY = "/home/anhhd/miniconda3/envs/ai_core/bin/python"
PY_EVAL = "/home/anhhd/miniconda3/envs/uniad2.0/bin/python"
DATA_DISK = Path("/media/anhhd/New Volume/nuscenes")
BLOB02 = Path.home() / "dataset/nuscenes_2"
EXP = "val_blob0102"
WORK = REPO / "artifacts/checkpoint_5" / EXP
RES = REPO / "results/checkpoint_5" / EXP
DATA_ROOT_B02 = WORK / "data_root_b02"
SLIM = WORK / "nuscenes_slim"
CACHED = {"tv": REPO / "artifacts/checkpoint_2/phase_01/trainval_partial", "mini": REPO / "artifacts/checkpoint_2/phase_01/mini_all"}
CONFIGS = {  # frozen configurations (Checkpoint 3 / 4 references), never changed here
    "variants_reference": REPO / "artifacts/checkpoint_4/phase_10/variants_reference.json",
    "variants_E2": REPO / "artifacts/checkpoint_4/phase_10/variants_E2.json",
    "route_E2": REPO / "artifacts/checkpoint_4/phase_10/route_E2.json",
    "gate_calibration": REPO / "results/checkpoint_3/phase_07/gate_cov_scale_train61_p999.json",
}
REFERENCE_VAL23 = {  # Checkpoint 3 / 4 val-23 metrics on the cached Checkpoint-2 detections
    "C0": REPO / "results/checkpoint_3/phase_06/A2_val23_track/compact_metrics.json",
    "C4": REPO / "results/checkpoint_3/phase_07/C4_best_val23_track/compact_metrics.json",
    "E2_classspecific": REPO / "results/checkpoint_4/phase_10/E2_classspecific_val23_track/compact_metrics.json",
}
VRU = ("pedestrian", "bicycle", "motorcycle")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runner:
    def __init__(self, dry: bool, log: Path) -> None:
        self.dry, self.log = dry, log

    def run(self, cmd: list[str]) -> None:
        text = " ".join(shlex.quote(str(c)) for c in cmd)
        print(f"  $ {text}", flush=True)
        if self.dry:
            return
        with self.log.open("a") as f:
            f.write(f"\n[{time.strftime('%H:%M:%S')}] $ {text}\n")
        res = subprocess.run([str(c) for c in cmd], cwd=REPO)
        if res.returncode != 0:
            raise SystemExit(f"step failed ({res.returncode}): {text}")


def blob_val_scenes() -> dict[str, list[str]]:
    plan = json.loads((REPO / "results/checkpoint_5/phase_12/blob_plan.json").read_text())["blobs"]
    return {"b01": sorted(plan[0]["val_names"]), "b02": sorted(plan[1]["val_names"])}


def det_diff(new: dict, old: dict, min_score: float = 0.1, match_m: float = 1.0) -> dict:
    """Order-independent comparison of two detections.pkl dicts on their common frames.

    The proposal order changes when scores differ in the last digits, so boxes are compared after a
    one-to-one matching (same class, centre distance < match_m) of the boxes the tracker uses (score >= min_score).
    """
    from scipy.optimize import linear_sum_assignment

    common = sorted(set(new) & set(old))
    identical = n_new = n_old = matched = 0
    dpos, dscore = [], []
    for t in common:
        a, b = new[t], old[t]
        identical += a["boxes"].shape == b["boxes"].shape and np.array_equal(a["boxes"], b["boxes"]) and np.array_equal(a["scores"], b["scores"])
        ka, kb = a["scores"] >= min_score, b["scores"] >= min_score
        pa, pb = a["boxes"][ka, :3], b["boxes"][kb, :3]
        n_new, n_old = n_new + len(pa), n_old + len(pb)
        if not (len(pa) and len(pb)):
            continue
        d = np.linalg.norm(pa[:, None] - pb[None], axis=-1) + 1e6 * (a["labels"][ka][:, None] != b["labels"][kb][None])
        r, c = linear_sum_assignment(d)
        ok = d[r, c] < match_m
        matched += int(ok.sum())
        dpos += d[r, c][ok].tolist()
        dscore += np.abs(a["scores"][ka][r] - b["scores"][kb][c])[ok].tolist()
    dpos, dscore = np.asarray(dpos), np.asarray(dscore)
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else None  # noqa: E731
    return {"frames_compared": len(common), "frames_bitwise_identical": int(identical), "min_score": min_score,
            "boxes_new": n_new, "boxes_old": n_old, "matched_same_class_within_m": matched, "match_m": match_m,
            "matched_share_of_old": matched / max(n_old, 1),
            "centre_diff_m": {"median": q(dpos, 50), "p99": q(dpos, 99), "max": q(dpos, 100)},
            "score_diff": {"median": q(dscore, 50), "p99": q(dscore, 99), "max": q(dscore, 100)}}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-step", type=int, default=1)
    p.add_argument("--only-step", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    run = Runner(a.dry_run, WORK / "pipeline.log")
    val = blob_val_scenes()
    splits = {"b01val23": val["b01"], "b02val8": val["b02"], "b0102val31": sorted(val["b01"] + val["b02"])}
    det_dirs = {"b01": WORK / "detect_b01", "b02": WORK / "detect_b02"}
    roots = {"b01": DATA_DISK, "b02": DATA_ROOT_B02}
    merged = WORK / "merged"
    summary_file = RES / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {"experiment": EXP, "steps": {}}
    summary["splits"] = {k: {"n_scenes": len(v), "scenes": v} for k, v in splits.items()}

    def step(n: int, title: str) -> bool:
        if (a.only_step is not None and n != a.only_step) or n < a.from_step:
            return False
        print(f"[{n}] {title}  ({time.strftime('%H:%M:%S')})", flush=True)
        return True

    def save() -> None:
        if not a.dry_run:
            summary_file.write_text(json.dumps(summary, indent=1))

    # 1 preflight
    if step(1, "preflight"):
        if not (DATA_DISK / "v1.0-trainval/scene.json").exists():
            raise SystemExit("data disk not mounted: udisksctl mount -b /dev/nvme0n1p4 -o ro")
        if not (BLOB02 / ".v1.0-trainval02_blobs.txt").exists():
            raise SystemExit(f"blob 02 not found at {BLOB02}")
        cached_val23 = json.loads((CACHED["tv"] / "scenes.json").read_text())["val"]
        if sorted(cached_val23) != val["b01"]:
            raise SystemExit("blob-01 val scenes differ from the cached val-23 list")
        audit = json.loads((REPO / "results/checkpoint_5/phase_12/data_audit_blob02.json").read_text())
        if audit["index_range_with_files"] != [85, 169]:
            raise SystemExit("blob-02 audit does not cover scene.json indices 85-169")
        free_gb = shutil.disk_usage(REPO).free / 1e9
        summary["steps"]["preflight"] = {"free_gb_home": round(free_gb, 1), "val_b01": len(val["b01"]), "val_b02": len(val["b02"]),
                                         "contiguity": "results/checkpoint_5/val_blob0102/contiguity.json"}
        print(f"  blob 01 val {len(val['b01'])}, blob 02 val {len(val['b02'])}; free {free_gb:.0f} GB")
        if free_gb < 5:
            raise SystemExit("less than 5 GB free")
        save()

    # 2 symlink data root for blob 02 (no file is written into ~/dataset/nuscenes_2)
    if step(2, "symlink data root for blob 02"):
        links = {"samples": BLOB02 / "samples", "sweeps": BLOB02 / "sweeps", "v1.0-trainval": DATA_DISK / "v1.0-trainval", "maps": DATA_DISK / "maps"}
        if not a.dry_run:
            DATA_ROOT_B02.mkdir(parents=True, exist_ok=True)
        for name, target in links.items():
            link = DATA_ROOT_B02 / name
            print(f"  {link} -> {target}")
            if not a.dry_run and not link.is_symlink():
                link.symlink_to(target)

    # 3 detections only, one run per blob
    if step(3, "BEVFusion inference, detections only"):
        for b in ("b01", "b02"):
            if (det_dirs[b] / "detections.pkl").exists():
                print(f"  {b}: done already")
                continue
            run.run([PY, "scripts/cp2_detect.py", "--data-root", roots[b], "--version", "v1.0-trainval", "--scenes", *val[b],
                     "--complete-only", "--output-dir", det_dirs[b]])

    # 4 merge + reproducibility vs the cached detections
    if step(4, "merge detections; reproducibility check") and not a.dry_run:
        merged.mkdir(parents=True, exist_ok=True)
        recs, dets, done = [], {}, {}
        for b in ("b01", "b02"):
            r = pickle.load((det_dirs[b] / "records.pkl").open("rb"))
            recs += r["records"]
            done[b] = sorted(r["scenes"])
            dets.update(pickle.load((det_dirs[b] / "detections.pkl").open("rb")))
        dropped = {b: sorted(set(val[b]) - set(done[b])) for b in done}
        if any(dropped.values()):
            raise SystemExit(f"incomplete scenes dropped by --complete-only: {dropped}")
        with (merged / "records.pkl").open("wb") as f:
            pickle.dump({"version": "v1.0-trainval", "data_root": f"{DATA_DISK} (blob 01) | {DATA_ROOT_B02} (blob 02)",
                         "scenes": done["b01"] + done["b02"], "records": recs}, f)
        with (merged / "detections.pkl").open("wb") as f:
            pickle.dump(dets, f)
        new01 = pickle.load((det_dirs["b01"] / "detections.pkl").open("rb"))
        new02 = pickle.load((det_dirs["b02"] / "detections.pkl").open("rb"))
        repro = {"b01_vs_checkpoint2_val23": det_diff(new01, pickle.load((CACHED["tv"] / "detections.pkl").open("rb"))),
                 "b02_scene0103_vs_checkpoint2_mini": det_diff(new02, pickle.load((CACHED["mini"] / "detections.pkl").open("rb")))}
        summary["steps"]["merge"] = {"keyframes": len(recs), "keyframes_b01": sum(r["scene_name"] in set(val["b01"]) for r in recs),
                                     "keyframes_b02": sum(r["scene_name"] in set(val["b02"]) for r in recs), "dropped": dropped}
        summary["detection_reproducibility"] = repro
        (RES / "detection_reproducibility.json").write_text(json.dumps(repro, indent=1))
        print(json.dumps(repro, indent=1))
        save()

    # 5 slim devkit metadata + split definitions
    if step(5, "slim devkit metadata + split.json"):
        if not a.dry_run:
            SLIM.mkdir(parents=True, exist_ok=True)
            if not (SLIM / "maps").is_symlink():
                (SLIM / "maps").symlink_to(DATA_DISK / "maps")
        for name, scenes in splits.items():
            version = f"v1.0-{name}-trainval"
            if not (SLIM / version / "scene.json").exists():
                run.run([PY, "scripts/cp2_make_slim_nuscenes.py", "--scenes", *scenes, "--out-root", SLIM, "--out-version", version])
            spec = {"records": str(merged / "records.pkl"), "detections": str(merged / "detections.pkl"), "scenes": scenes,
                    "eval": ["--version", version, "--data-root", str(SLIM), "--eval-set", "val"]}
            if not a.dry_run:
                (WORK / name).mkdir(parents=True, exist_ok=True)
                (WORK / name / "split.json").write_text(json.dumps(spec, indent=1))

    # 6 frozen configurations
    if step(6, "record frozen configuration hashes"):
        frozen = {k: {"path": str(v.relative_to(REPO)), "sha256": sha(v)} for k, v in CONFIGS.items()}
        summary["steps"]["frozen_configs"] = frozen
        if not a.dry_run:
            (RES / "frozen_configs.json").write_text(json.dumps(frozen, indent=1))
        save()

    # 7 frozen trackers + official devkit, once per split
    if step(7, "frozen trackers C0, C4, E2 + official devkit"):
        for name in splits:
            for variants in (CONFIGS["variants_reference"], CONFIGS["variants_E2"]):
                run.run([PY, "scripts/cp3_run_variants.py", "--variants", variants, "--split", name,
                         "--out-root", WORK / "runs", "--res-root", RES / "tracking"])

    # 8 diagnostics per split
    if step(8, "identity metrics, events, occlusion failures"):
        for name, scenes in splits.items():
            out = RES / name
            if not a.dry_run:
                out.mkdir(parents=True, exist_ok=True)
            tracks = {m: WORK / "runs" / f"{m}_{name}/tracks.pkl" for m in ("C0", "C4", "E2_classspecific")}
            recs = merged / "records.pkl"
            if not (out / "identity_metrics.json").exists():
                run.run([PY_EVAL, "scripts/cp4_identity_metrics.py", "--records", recs, "--scenes", *scenes, "--tracks", *tracks.values(),
                         "--labels", *tracks, "--score-thr", "0.3", "--out-json", out / "identity_metrics.json"])
            if not (out / "handoff.json").exists():
                run.run([PY, "scripts/cp3_handoff_benchmark.py", "--records", recs, "--scenes", *scenes, "--tracks", *tracks.values(),
                         "--labels", *tracks, "--out-json", out / "handoff.json"])
            run.run([PY, "scripts/cp4_event_coverage.py", "--bench", out / "handoff.json", "--out-json", out / "event_coverage.json",
                     "--out-md", out / "event_coverage.md"])
            run.run([PY, "scripts/cp5_occlusion_failure_analysis.py", "--bench", out / "handoff.json", "--method", "E2_classspecific",
                     "--tracks", tracks["E2_classspecific"], "--records", recs, "--detections", merged / "detections.pkl",
                     "--out-json", out / "occlusion_failures_E2.json"])

    # 9 summary
    if step(9, "summary") and not a.dry_run:
        rows = []
        for m, path in REFERENCE_VAL23.items():
            c = json.loads(path.read_text())
            rows.append({"split": "val23 (Checkpoint 3/4, cached detections)", "variant": m, "AMOTA": c["amota"], "VRU_AMOTA": c["VRU_mean_amota"],
                         **{f"{k}_AMOTA": c["per_class_vru"].get(k, {}).get("amota", float("nan")) for k in VRU},
                         "VRU_IDS": sum(c["per_class_vru"].get(k, {}).get("ids", 0) for k in VRU), "recall": c["recall"]})
        for name in splits:
            for r in json.loads((RES / "tracking" / f"summary_{name}.json").read_text()):
                rows.append({"split": name, "variant": r["variant"], "AMOTA": r["AMOTA"], "VRU_AMOTA": r["VRU_AMOTA"],
                             **{f"{k}_AMOTA": r[f"{k}_AMOTA"] for k in VRU}, "VRU_IDS": r["VRU_IDS"], "recall": r["recall"]})
        summary["tracking"] = rows
        summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save()
        f = lambda x: "n/a" if x != x else f"{x:.4f}"  # noqa: E731
        lines = ["| Split | Method | AMOTA (7 classes) | VRU AMOTA | Pedestrian | Bicycle | Motorcycle | VRU IDS | Recall |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['split']} | {r['variant']} | {f(r['AMOTA'])} | {f(r['VRU_AMOTA'])} | {f(r['pedestrian_AMOTA'])} | {f(r['bicycle_AMOTA'])} | "
                  f"{f(r['motorcycle_AMOTA'])} | {int(r['VRU_IDS'])} | {r['recall']:.3f} |" for r in rows]
        (RES / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"[done] results in {RES}")

    # 10 per-scene paired comparison (all 31 scenes, pedestrian)
    if step(10, "per-scene paired comparison vs C0"):
        name = "b0102val31"
        subs = [f"{m}={WORK / 'runs' / f'{m}_{name}' / 'submission_track.json'}" for m in ("C0", "C4", "E2_classspecific")]
        run.run([PY, "scripts/cp3_per_scene_eval.py", "--methods", *subs, "--reference", "C0", "--scenes", *splits[name],
                 "--classes", "pedestrian", "--out-root", RES / "per_scene", "--version", f"v1.0-{name}-trainval", "--data-root", SLIM])
    return 0


if __name__ == "__main__":
    sys.exit(main())
