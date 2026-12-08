#!/usr/bin/env python3
"""Checkpoint 5: one-command pipeline for a held-out val-new batch (Phase 12 plan, §6).

    python scripts/cp5_run_valnew_batch.py --archive ~/dataset/nuscenes_blobs/v1.0-trainval09_blobs.tgz --batch batch_1
    python scripts/cp5_run_valnew_batch.py ... --dry-run          # print every command, run nothing
    python scripts/cp5_run_valnew_batch.py ... --from-step 4      # resume

Steps (each checked before the next):
  1 preflight      archive present, frozen scene list hash, data-disk metadata mounted, free space on the target disk
  2 inspect        archive member prefix (first members only) -> adapt the extract list
  3 extract        ONLY the batch's val files (artifacts/checkpoint_5/extract_lists/<blob>_val_files.txt)
                   into <data-root> (symlinked metadata + maps from the data disk); verify every required file
  4 detect         scripts/cp2_detect.py --complete-only, NO --cache-bev (detections only)
  5 slim           devkit metadata subset for the batch scenes (RAM-bounded evaluation)
  6 freeze         record SHA-256 of the frozen tracker configurations BEFORE any tracker runs
  7 track+eval     C0, C4, E2: one run each + official devkit (all classes)
  8 diagnostics    identity metrics @0.3 (env uniad2.0), handoff / occlusion events, E2 occlusion failure analysis
  9 summary        results/checkpoint_5/valnew_<batch>/summary.json; the clean-up commands are PRINTED, never run

Never deletes anything. The val-new scenes must not be used for tuning (Phase 12 §7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = "/home/anhhd/miniconda3/envs/ai_core/bin/python"
PY_EVAL = "/home/anhhd/miniconda3/envs/uniad2.0/bin/python"
DATA_DISK = Path("/media/anhhd/New Volume/nuscenes")
FROZEN = REPO / "results/checkpoint_5/phase_12/val_new_frozen.json"
SLIM = REPO / "artifacts/checkpoint_2/nuscenes_slim"
CONFIGS = {  # frozen configurations evaluated on val-new (Checkpoint 3 / 4 references)
    "variants_reference": REPO / "artifacts/checkpoint_4/phase_10/variants_reference.json",
    "variants_E2": REPO / "artifacts/checkpoint_4/phase_10/variants_E2.json",
    "route_E2": REPO / "artifacts/checkpoint_4/phase_10/route_E2.json",
    "gate_calibration": REPO / "results/checkpoint_3/phase_07/gate_cov_scale_train61_p999.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runner:
    def __init__(self, dry: bool, log: Path) -> None:
        self.dry, self.log = dry, log

    def run(self, cmd: list[str] | str, shell: bool = False, check: bool = True, capture: bool = False):
        text = cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd)
        print(f"  $ {text}", flush=True)
        if self.dry:
            return None
        with self.log.open("a") as f:
            f.write(f"\n$ {text}\n")
        res = subprocess.run(cmd, shell=shell, cwd=REPO, text=True, capture_output=capture)
        if check and res.returncode != 0:
            raise SystemExit(f"step failed ({res.returncode}): {text}\n{(res.stderr or '')[-2000:]}")
        return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--batch", default="batch_1", help="batch key in val_new_frozen.json")
    p.add_argument("--blob", default=None, help="archive name; default: the batch's single blob")
    p.add_argument("--data-root", type=Path, default=Path.home() / "dataset/nuscenes-valnew")
    p.add_argument("--from-step", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    frozen = json.loads(FROZEN.read_text())
    batch = frozen["batches"][a.batch]
    scenes = sorted(batch["scenes"])
    blob = a.blob or (batch["blobs"][0] if len(batch["blobs"]) == 1 else None)
    if blob is None:
        raise SystemExit(f"{a.batch} spans {batch['blobs']}: run once per archive with --blob")
    blob_scenes = sorted(s for s in scenes if s in set(json.loads((REPO / "results/checkpoint_5/phase_12/blob_plan.json").read_text())
                                                        ["blobs"][int(blob[13:15]) - 1]["val_names"]))
    split = f"valnew_{a.batch}" if len(batch["blobs"]) == 1 else f"valnew_{a.batch}_{blob[13:15]}"
    work = REPO / "artifacts/checkpoint_5" / split
    res_dir = REPO / "results/checkpoint_5" / split
    work.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    run = Runner(a.dry_run, work / "pipeline.log")
    extract_list = REPO / "artifacts/checkpoint_5/extract_lists" / f"{blob.replace('.tgz', '')}_val_files.txt"
    version = f"v1.0-valnew-{split.replace('valnew_', '').replace('_', '')}-trainval"
    summary = {"batch": a.batch, "blob": blob, "split": split, "scenes_planned": blob_scenes, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
    print(f"[plan] {split}: {len(blob_scenes)} val scenes from {blob}; data root {a.data_root}; devkit version {version}")

    def step(n: int, title: str) -> bool:
        if n < a.from_step:
            print(f"[{n}] {title}: skipped (--from-step {a.from_step})")
            return False
        print(f"[{n}] {title}", flush=True)
        return True

    # 1 preflight
    if step(1, "preflight"):
        names_hash = hashlib.sha256("\n".join(scenes).encode()).hexdigest()
        if names_hash != batch["sha256_of_sorted_names"]:
            raise SystemExit("frozen scene list hash mismatch: val_new_frozen.json was modified")
        if not (DATA_DISK / "v1.0-trainval/scene.json").exists():
            raise SystemExit("data disk metadata not mounted: udisksctl mount -b /dev/nvme0n1p4 -o ro")
        if not extract_list.exists():
            raise SystemExit(f"missing extract list {extract_list}")
        target = a.data_root if a.data_root.exists() else a.data_root.parent
        target.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(target).free / 1e9
        need_gb = 0.32 * len(blob_scenes) + 2
        summary["steps"]["preflight"] = {"frozen_hash_ok": True, "free_gb": round(free_gb, 1), "needed_gb": round(need_gb, 1)}
        print(f"  free {free_gb:.0f} GB on {target}, need about {need_gb:.0f} GB")
        if free_gb < need_gb:
            raise SystemExit("not enough free space")
        if not a.archive.exists():
            if not a.dry_run:
                raise SystemExit(f"archive not found: {a.archive}")
            print(f"  (dry-run) archive not found yet: {a.archive}")

    # 2 inspect member prefix
    prefix = ""
    if step(2, "inspect archive member names"):
        if a.archive.exists() and not a.dry_run:
            res = run.run(f"tar -tzf {shlex.quote(str(a.archive))} | head -5", shell=True, capture=True, check=False)
            first = [x for x in res.stdout.splitlines() if x.strip()]
            print("  first members:", first)
            prefix = "./" if first and first[0].startswith("./") else ""
            if first and not any(x.lstrip("./").startswith(("samples/", "sweeps/")) for x in first):
                raise SystemExit("unexpected archive layout (no samples/ or sweeps/ at the top): stop and inspect manually")
        summary["steps"]["inspect"] = {"member_prefix": prefix}

    # 3 extract only the batch's val files
    if step(3, "extract the val files only"):
        a.data_root.mkdir(parents=True, exist_ok=True)
        for name in ("v1.0-trainval", "maps"):
            link = a.data_root / name
            if not link.exists():
                print(f"  link {link} -> {DATA_DISK / name}")
                if not a.dry_run:
                    link.symlink_to(DATA_DISK / name)
        lst = extract_list
        if prefix:
            lst = work / "extract_list_prefixed.txt"
            if not a.dry_run:
                lst.write_text("".join(prefix + x + "\n" for x in extract_list.read_text().splitlines()))
        run.run(["tar", "-xzf", str(a.archive), "-C", str(a.data_root), "-T", str(lst)])
        required = extract_list.read_text().splitlines()
        missing = [] if a.dry_run else [f for f in required if not (a.data_root / f).exists()]
        summary["steps"]["extract"] = {"required_files": len(required), "missing_files": len(missing), "missing_examples": missing[:10]}
        print(f"  required {len(required)} files, missing {len(missing)}")
        if missing and not a.dry_run:
            print("  WARNING: some files are missing; --complete-only will drop the affected scenes (see summary)")

    # 4 detections only (no BEV cache)
    if step(4, "BEVFusion inference, detections only"):
        run.run([PY, "scripts/cp2_detect.py", "--data-root", str(a.data_root), "--version", "v1.0-trainval", "--scenes", *blob_scenes,
                 "--complete-only", "--output-dir", str(work)])

    # 5 slim metadata + split definition
    done_scenes = blob_scenes
    if step(5, "slim devkit metadata + split definition"):
        if not a.dry_run:
            import pickle

            recs = pickle.load((work / "records.pkl").open("rb"))["records"]
            done_scenes = sorted({r["scene_name"] for r in recs})
        dropped = sorted(set(blob_scenes) - set(done_scenes))
        summary["steps"]["detect"] = {"scenes_evaluated": len(done_scenes), "scenes_dropped_incomplete": dropped}
        run.run([PY, "scripts/cp2_make_slim_nuscenes.py", "--scenes", *done_scenes, "--out-root", str(SLIM), "--out-version", version])
        spec = {"records": str(work / "records.pkl"), "detections": str(work / "detections.pkl"), "scenes": done_scenes,
                "eval": ["--version", version, "--data-root", str(SLIM), "--eval-set", "val"]}
        print(f"  split.json -> {work / 'split.json'}")
        if not a.dry_run:
            (work / "split.json").write_text(json.dumps(spec, indent=1))

    # 6 freeze configurations
    if step(6, "record frozen configuration hashes"):
        frozen_cfg = {k: {"path": str(v.relative_to(REPO)), "sha256": sha(v)} for k, v in CONFIGS.items()}
        summary["steps"]["frozen_configs"] = frozen_cfg
        if not a.dry_run:
            (res_dir / "frozen_configs.json").write_text(json.dumps(frozen_cfg, indent=1))

    # 7 trackers + official evaluation (once each)
    if step(7, "frozen trackers C0, C4, E2 + official devkit"):
        for variants in ("artifacts/checkpoint_4/phase_10/variants_reference.json", "artifacts/checkpoint_4/phase_10/variants_E2.json"):
            run.run([PY, "scripts/cp3_run_variants.py", "--variants", variants, "--split", split,
                     "--out-root", str(work), "--res-root", str(res_dir)])

    # 8 diagnostics
    if step(8, "identity metrics, event coverage, occlusion failure analysis"):
        tracks = {"C0": work / f"C0_{split}/tracks.pkl", "C4": work / f"C4_{split}/tracks.pkl", "E2_classspecific": work / f"E2_classspecific_{split}/tracks.pkl"}
        recs = str(work / "records.pkl")
        run.run([PY_EVAL, "scripts/cp4_identity_metrics.py", "--records", recs, "--scenes", *done_scenes, "--tracks", *map(str, tracks.values()),
                 "--labels", *tracks, "--score-thr", "0.3", "--out-json", str(res_dir / "identity_metrics.json")])
        run.run([PY, "scripts/cp3_handoff_benchmark.py", "--records", recs, "--scenes", *done_scenes, "--tracks", *map(str, tracks.values()),
                 "--labels", *tracks, "--out-json", str(res_dir / "handoff.json")])
        run.run([PY, "scripts/cp4_event_coverage.py", "--bench", str(res_dir / "handoff.json"), "--out-json", str(res_dir / "event_coverage.json"),
                 "--out-md", str(res_dir / "event_coverage.md")])
        run.run([PY, "scripts/cp5_occlusion_failure_analysis.py", "--bench", str(res_dir / "handoff.json"), "--method", "E2_classspecific",
                 "--tracks", str(tracks["E2_classspecific"]), "--records", recs, "--detections", str(work / "detections.pkl"),
                 "--out-json", str(res_dir / "occlusion_failures_E2.json")])

    # 9 summary; clean-up is only printed
    if step(9, "summary"):
        summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if not a.dry_run:
            table_file = res_dir / f"summary_{split}.json"  # written by cp3_run_variants.py
            table = json.loads(table_file.read_text()) if table_file.exists() else None
            summary["tracking"] = table
            (res_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print("\n[clean-up NOT performed] after review, the user may free space with:")
        print(f"  rm {shlex.quote(str(a.archive))}")
        print(f"  rm -r {shlex.quote(str(a.data_root / 'samples'))} {shlex.quote(str(a.data_root / 'sweeps'))}")
        print(f"[done] results in {res_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
