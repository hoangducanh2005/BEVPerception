#!/usr/bin/env python3
"""Checkpoint 3: run tracker variants on a named split and evaluate them with the nuScenes devkit.

    python scripts/cp3_run_variants.py --variants variants.json --split train61 \
        --out-root artifacts/checkpoint_3/phase_07 --res-root results/checkpoint_3/phase_07 [--vru-only]

``variants.json`` maps a variant name to ``{"runner": "<script.py>", "args": "<extra CLI args>"}``;
``{split}`` in the args is replaced by the split name (e.g. per-split embedding files).
The runner must accept ``--records --detections --scenes --output-dir`` and write
``submission_track.json`` and ``runtime.json``. Finished variants are skipped
(resume-safe). A summary table is written to ``<res-root>/summary_<split>.{json,md}``.

Splits (all inputs are the cached checkpoint-2 BEVFusion detections):
  train61   61 trainval train-split scenes   (development / selection set)
  val23     23 trainval val-split scenes     (held-out test set)
  mini_val  scene-0103, scene-0916           (secondary test set)
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
VRU = ("pedestrian", "bicycle", "motorcycle")
TV = REPO / "artifacts/checkpoint_2/phase_01/trainval_partial"
MINI = REPO / "artifacts/checkpoint_2/phase_01/mini_all"
SLIM = REPO / "artifacts/checkpoint_2/nuscenes_slim"


def split_spec(name: str) -> dict:
    scenes = json.loads((TV / "scenes.json").read_text())
    if name == "train61":
        return {"records": TV / "records.pkl", "detections": TV / "detections.pkl", "scenes": scenes["train"],
                "eval": ["--version", "v1.0-train61-trainval", "--data-root", str(SLIM), "--eval-set", "train"]}
    if name == "val23":
        return {"records": TV / "records.pkl", "detections": TV / "detections.pkl", "scenes": scenes["val"],
                "eval": ["--version", "v1.0-val23-trainval", "--data-root", str(SLIM), "--eval-set", "val"]}
    if name == "mini_val":
        return {"records": MINI / "records.pkl", "detections": MINI / "detections.pkl", "scenes": ["scene-0103", "scene-0916"],
                "eval": ["--eval-set", "mini_val"]}
    # held-out val splits: artifacts/checkpoint_5/<name>/split.json (cp5_run_valnew_batch.py)
    # or artifacts/checkpoint_5/<experiment>/<name>/split.json (cp5_run_val_blob0102.py)
    for extra in [REPO / "artifacts/checkpoint_5" / name / "split.json", *sorted(REPO.glob(f"artifacts/checkpoint_5/*/{name}/split.json"))]:
        if not extra.exists():
            continue
        spec = json.loads(extra.read_text())
        return {"records": Path(spec["records"]), "detections": Path(spec["detections"]), "scenes": spec["scenes"], "eval": spec["eval"]}
    raise SystemExit(f"unknown split {name}")


def run_variant(name: str, spec: dict, split: dict, split_name: str, out_root: Path, res_root: Path, vru_only: bool, classes=None) -> dict:
    run_dir = out_root / f"{name}_{split_name}"
    suffix = ("_" + "_".join(classes)) if classes else ("_vru" if vru_only else "")
    eval_dir = res_root / f"{name}_{split_name}_track{suffix}"
    if not (run_dir / "submission_track.json").exists():
        cmd = [PY, str(REPO / "scripts" / spec["runner"]), "--records", str(split["records"]), "--detections", str(split["detections"]),
               "--scenes", *split["scenes"], "--output-dir", str(run_dir), *shlex.split(spec.get("args", "").replace("{split}", split_name))]
        subprocess.run(cmd, check=True, cwd=REPO, stdout=subprocess.DEVNULL)
    if not (eval_dir / "compact_metrics.json").exists():
        cmd = ["conda", "run", "-n", "uniad2.0", "python", "scripts/cp2_eval_nuscenes.py", "--task", "track",
               "--result-json", str(run_dir / "submission_track.json"), "--output-dir", str(eval_dir), *split["eval"]]
        if classes:
            cmd += ["--classes", *classes]
        elif vru_only:
            cmd += ["--classes", *VRU]
        subprocess.run(cmd, check=True, cwd=REPO, stdout=subprocess.DEVNULL)
    m = json.loads((eval_dir / "compact_metrics.json").read_text())
    rt = json.loads((run_dir / "runtime.json").read_text())
    pc = {c: m["per_class_vru"].get(c, {"amota": float("nan"), "ids": 0, "frag": 0}) for c in VRU}
    return {
        "variant": name, "args": spec.get("args", ""), "runner": spec["runner"],
        "AMOTA": m["amota"], "VRU_AMOTA": m["VRU_mean_amota"], "FRAG_total": m["frag"], "FP": m.get("fp"), "AMOTP": m["amotp"], "recall": m["recall"],
        "IDS": m["ids"], "FRAG": m["frag"],
        **{f"{c}_AMOTA": pc[c]["amota"] for c in VRU}, **{f"{c}_IDS": pc[c]["ids"] for c in VRU},
        "VRU_IDS": sum(pc[c]["ids"] for c in VRU), "VRU_FRAG": sum(pc[c]["frag"] for c in VRU),
        "tracker_ms_mean": rt.get("tracker_ms_mean"), "stats": rt.get("stats"),
        "classes_evaluated": m.get("classes", "all"), "eval_dir": str(eval_dir.relative_to(REPO)),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", type=Path, required=True)
    p.add_argument("--split", required=True, help="train61 | val23 | mini_val | a val-new batch with artifacts/checkpoint_5/<split>/split.json")
    p.add_argument("--only", nargs="*", default=None, help="run only these variant names")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--res-root", type=Path, required=True)
    p.add_argument("--vru-only", action="store_true", help="evaluate only the 3 VRU classes (faster; for selection grids)")
    p.add_argument("--eval-classes", nargs="*", default=None, help="evaluate only these classes (overrides --vru-only)")
    args = p.parse_args()
    variants = json.loads(args.variants.read_text())
    split = split_spec(args.split)
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.res_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, spec in variants.items():
        if args.only and name not in args.only:
            continue
        rows.append(run_variant(name, spec, split, args.split, args.out_root.resolve(), args.res_root.resolve(), args.vru_only, args.eval_classes))
        r = rows[-1]
        print(f"{name:28s} VRU {r['VRU_AMOTA']:.4f}  ped {r['pedestrian_AMOTA']:.4f} bic {r['bicycle_AMOTA']:.4f} "
              f"mot {r['motorcycle_AMOTA']:.4f}  VRU-IDS {int(r['VRU_IDS'])}  VRU-FRAG {int(r['VRU_FRAG'])}", flush=True)
    tag = f"{args.split}{('_' + '_'.join(args.eval_classes)) if args.eval_classes else ('_vru' if args.vru_only else '')}"
    summary = args.res_root / f"summary_{tag}.json"
    old = {r["variant"]: r for r in json.loads(summary.read_text())} if summary.exists() else {}
    old.update({r["variant"]: r for r in rows})
    summary.write_text(json.dumps(list(old.values()), indent=2))
    lines = [f"Split: {args.split}; classes evaluated: {'VRU only' if args.vru_only else 'all 7'} (official nuScenes devkit)", "",
             "| Variant | VRU AMOTA | Ped AMOTA (IDS) | Bicycle AMOTA (IDS) | Moto AMOTA (IDS) | VRU IDS | VRU FRAG | Recall | Tracker ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in old.values():
        lines.append(f"| {r['variant']} | {r['VRU_AMOTA']:.4f} | {r['pedestrian_AMOTA']:.4f} ({int(r['pedestrian_IDS'])}) | "
                     f"{r['bicycle_AMOTA']:.4f} ({int(r['bicycle_IDS'])}) | {r['motorcycle_AMOTA']:.4f} ({int(r['motorcycle_IDS'])}) | "
                     f"{int(r['VRU_IDS'])} | {int(r['VRU_FRAG'])} | {r['recall']:.3f} | {r['tracker_ms_mean']:.1f} |")
    summary.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
