#!/usr/bin/env python3
"""Checkpoint 5 Phase 15: track-score reporting (X1) and association-only low-score detections (X2) on C0.

    python scripts/cp5_phase15_score_policy.py [--from-step N] [--only-step N] [--dry-run]

Selection set: train138 = train-61 (blob 01, cached Checkpoint-2 detections) + the 77 train-split scenes of
blob 02 (detections computed here). Evaluation: once, on the Phase-14 val splits b01val23 / b02val8 / b0102val31.
Nothing is chosen on val. Folders: artifacts/checkpoint_5/phase_15/, results/checkpoint_5/phase_15/.

  X1  reported score of a track with >= k hits = max(s_det, alpha * EMA of its previous detection scores);
      coasted outputs decay from it (src/bevdrive/tracking/mot_baseline.py, score_lift_*)
  X2  det_score_min lowered below C0's 0.1: the extra detections join only the second (low-score)
      association pass, so they can update an existing track but never start one

Steps:
  1 detect      BEVFusion detections only (no BEV cache) for the 77 blob-02 train scenes (symlink data root of Phase 14)
  2 train138    merged records / detections, slim devkit metadata, split.json
  3 prereg      grid, selection rule and evaluation protocol written BEFORE any grid run (with SHA-256)
  4 grid        C0 x {X1: off + alpha {0.5, 0.75, 1.0} x k {2, 3}} x {X2: det_score_min 0.1 (off), 0.075, 0.05}, VRU-only devkit
  5 select      overall best train138 VRU AMOTA + best X1-only, best X2-only, best X1+X2 (ablations)
  6 val         C0 + selected configs once on b01val23, b02val8, b0102val31 (all 7 classes, official devkit)
  7 diagnostics identity @0.3, occlusion / handoff events, occlusion failure analysis
  8 per scene   pedestrian per-scene paired comparison vs C0 on the 31 val scenes
  9 summary     results/checkpoint_5/phase_15/summary.{json,md}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = "/home/anhhd/miniconda3/envs/ai_core/bin/python"
PY_EVAL = "/home/anhhd/miniconda3/envs/uniad2.0/bin/python"
DATA_DISK = Path("/media/anhhd/New Volume/nuscenes")
DATA_ROOT_B02 = REPO / "artifacts/checkpoint_5/val_blob0102/data_root_b02"
WORK = REPO / "artifacts/checkpoint_5/phase_15"
RES = REPO / "results/checkpoint_5/phase_15"
TV = REPO / "artifacts/checkpoint_2/phase_01/trainval_partial"
P14_WORK, P14_RES = REPO / "artifacts/checkpoint_5/val_blob0102", REPO / "results/checkpoint_5/val_blob0102"
VAL_SPLITS = ("b01val23", "b02val8", "b0102val31")
C0_ARGS = "--high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry"  # frozen C0 (variants_reference.json)
ALPHAS, MIN_HITS, DET_MIN = (0.5, 0.75, 1.0), (2, 3), (0.1, 0.075, 0.05)
EMA_DECAY = 0.5  # fixed a priori, not tuned
VRU = ("pedestrian", "bicycle", "motorcycle")
SELECTION_RULE = (
    "Primary criterion: VRU AMOTA (mean of pedestrian, bicycle, motorcycle; official devkit, VRU-only evaluation) on train138. "
    "'selected' = argmax over all 21 grid configs (C0 included). Ablations evaluated as well: best X1-only (det_score_min 0.1), "
    "best X2-only (no lift), best X1+X2. Ties within 0.0005 go to the config closest to C0 (fewer changed options, higher "
    "det_score_min, lower alpha, higher k). No choice of any kind is made on val. On val, every config is run once; "
    "'improvement shown' requires selected > C0 on b0102val31 VRU AMOTA AND a per-scene pedestrian 95 % bootstrap CI vs C0 "
    "that excludes 0; otherwise the result is reported as 'not shown'. The 7 never-evaluated scenes (b02val8 minus scene-0103) "
    "are reported separately."
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train77() -> list[str]:
    audit = json.loads((REPO / "results/checkpoint_5/phase_12/data_audit_blob02.json").read_text())
    mini = set(audit["official"]["mini_train"]) | set(audit["official"]["mini_val"])
    return sorted(r["name"] for r in audit["scenes"] if r["split"] == "train" and r["complete"] and r["name"] not in mini)


def grid() -> dict[str, dict]:
    out = {}
    for dmin in DET_MIN:
        x2 = "" if dmin == 0.1 else f" --det-score-min {dmin}"
        tag2 = "" if dmin == 0.1 else f"_x2d{dmin}"
        out[f"C0{tag2}"] = {"runner": "cp2_track_baseline.py", "args": C0_ARGS + x2, "alpha": None, "k": None, "det_min": dmin}
        for a in ALPHAS:
            for k in MIN_HITS:
                out[f"C0_x1a{a}k{k}{tag2}"] = {"runner": "cp2_track_baseline.py", "alpha": a, "k": k, "det_min": dmin,
                                               "args": f"{C0_ARGS}{x2} --score-lift-alpha {a} --score-lift-min-hits {k} --score-ema-decay {EMA_DECAY}"}
    return out


def closeness(cfg: dict) -> tuple:
    """Sort key: configurations closer to C0 first (used only to break ties)."""

    changed = (cfg["alpha"] is not None) + (cfg["det_min"] != 0.1)
    return (changed, -cfg["det_min"], cfg["alpha"] or 0.0, -(cfg["k"] or 99))


class Runner:
    def __init__(self, dry: bool, log: Path) -> None:
        self.dry, self.log = dry, log

    def run(self, cmd: list) -> None:
        text = " ".join(shlex.quote(str(c)) for c in cmd)
        print(f"  $ {text[:400]}", flush=True)
        if self.dry:
            return
        with self.log.open("a") as f:
            f.write(f"\n[{time.strftime('%H:%M:%S')}] $ {text}\n")
        if subprocess.run([str(c) for c in cmd], cwd=REPO).returncode != 0:
            raise SystemExit(f"step failed: {text[:400]}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-step", type=int, default=1)
    p.add_argument("--only-step", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    run = Runner(a.dry_run, WORK / "pipeline.log")
    scenes77 = train77()
    t138 = WORK / "train138"
    slim = WORK / "nuscenes_slim"
    configs = grid()
    val_scenes = {s: json.loads((P14_WORK / s / "split.json").read_text())["scenes"] for s in VAL_SPLITS}

    def step(n: int, title: str) -> bool:
        if (a.only_step is not None and n != a.only_step) or n < a.from_step:
            return False
        print(f"[{n}] {title}  ({time.strftime('%H:%M:%S')})", flush=True)
        return True

    # 1 detections for the 77 blob-02 train scenes
    if step(1, f"BEVFusion detections, {len(scenes77)} blob-02 train scenes"):
        if not (DATA_DISK / "v1.0-trainval/scene.json").exists():
            raise SystemExit("data disk not mounted: udisksctl mount -b /dev/nvme0n1p4 -o ro")
        if not (WORK / "detect_b02train/detections.pkl").exists():
            run.run([PY, "scripts/cp2_detect.py", "--data-root", DATA_ROOT_B02, "--version", "v1.0-trainval", "--scenes", *scenes77,
                     "--complete-only", "--output-dir", WORK / "detect_b02train"])

    # 2 train138 = train-61 (cached) + 77 blob-02 train scenes
    if step(2, "train138: merge, slim metadata, split.json") and not a.dry_run:
        tv_rec = pickle.load((TV / "records.pkl").open("rb"))
        train61 = json.loads((TV / "scenes.json").read_text())["train"]
        new = pickle.load((WORK / "detect_b02train/records.pkl").open("rb"))
        dropped = sorted(set(scenes77) - set(new["scenes"]))
        if dropped:
            raise SystemExit(f"incomplete blob-02 train scenes: {dropped}")
        recs = [r for r in tv_rec["records"] if r["scene_name"] in set(train61)] + new["records"]
        tv_det = pickle.load((TV / "detections.pkl").open("rb"))
        dets = {r["token"]: tv_det[r["token"]] for r in recs if r["scene_name"] in set(train61)}
        dets.update(pickle.load((WORK / "detect_b02train/detections.pkl").open("rb")))
        scenes = sorted(train61) + sorted(new["scenes"])
        t138.mkdir(parents=True, exist_ok=True)
        with (t138 / "records.pkl").open("wb") as f:
            pickle.dump({"version": "v1.0-trainval", "data_root": "train-61: data disk (cached); blob-02 train: Phase-14 symlink root",
                         "scenes": scenes, "records": recs}, f)
        with (t138 / "detections.pkl").open("wb") as f:
            pickle.dump(dets, f)
        slim.mkdir(parents=True, exist_ok=True)
        if not (slim / "maps").is_symlink():
            (slim / "maps").symlink_to(DATA_DISK / "maps")
        if not (slim / "v1.0-train138-trainval/scene.json").exists():
            run.run([PY, "scripts/cp2_make_slim_nuscenes.py", "--scenes", *scenes, "--out-root", slim, "--out-version", "v1.0-train138-trainval"])
        (t138 / "split.json").write_text(json.dumps({"records": str(t138 / "records.pkl"), "detections": str(t138 / "detections.pkl"), "scenes": scenes,
                                                     "eval": ["--version", "v1.0-train138-trainval", "--data-root", str(slim), "--eval-set", "train"]}, indent=1))
        info = {"scenes": len(scenes), "train61": len(train61), "blob02_train": len(new["scenes"]), "keyframes": len(recs),
                "keyframes_blob02_train": len(new["records"]), "overlap_with_val": sorted(set(scenes) & set(val_scenes["b0102val31"]))}
        (RES / "train138.json").write_text(json.dumps(info, indent=1))
        print(" ", info)

    # 3 pre-registration (refuses to change an existing one)
    if step(3, "pre-registration") and not a.dry_run:
        prereg = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"), "baseline": {"C0": C0_ARGS}, "ema_decay_fixed": EMA_DECAY,
            "grid": {k: v["args"] for k, v in configs.items()}, "selection_set": "train138 (results/checkpoint_5/phase_15/train138.json)",
            "selection_rule": SELECTION_RULE, "val_splits": {s: {"n": len(v), "sha256_sorted_names": hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest()}
                                                            for s, v in val_scenes.items()},
            "code_sha256": {f: sha(REPO / f) for f in ("src/bevdrive/tracking/mot_baseline.py", "scripts/cp2_track_baseline.py", "scripts/cp5_phase15_score_policy.py")},
        }
        f = RES / "preregistration.json"
        if f.exists():
            old = json.loads(f.read_text())
            if old["grid"] != prereg["grid"] or old["selection_rule"] != prereg["selection_rule"]:
                raise SystemExit("pre-registration differs from the existing one: refusing to overwrite")
        else:
            f.write_text(json.dumps(prereg, indent=1))
        print(f"  {f}")

    # 4 grid on train138 (VRU-only devkit evaluation)
    if step(4, f"grid on train138 ({len(configs)} configs)"):
        vfile = WORK / "grid_variants.json"
        if not a.dry_run:
            vfile.write_text(json.dumps({k: {"runner": v["runner"], "args": v["args"]} for k, v in configs.items()}, indent=1))
        run.run([PY, "scripts/cp3_run_variants.py", "--variants", vfile, "--split", "train138", "--vru-only",
                 "--out-root", WORK / "grid", "--res-root", RES / "grid"])

    # 5 selection on train138 only
    if step(5, "selection (train138 only)") and not a.dry_run:
        rows = {r["variant"]: r for r in json.loads((RES / "grid/summary_train138_vru.json").read_text())}
        def best(names: list[str]) -> str:  # noqa: E306
            top = max(rows[n]["VRU_AMOTA"] for n in names)
            return min((n for n in names if rows[n]["VRU_AMOTA"] >= top - 0.0005), key=lambda n: closeness(configs[n]))
        x1 = [n for n, c in configs.items() if c["alpha"] is not None and c["det_min"] == 0.1]
        x2 = [n for n, c in configs.items() if c["alpha"] is None and c["det_min"] != 0.1]
        x12 = [n for n, c in configs.items() if c["alpha"] is not None and c["det_min"] != 0.1]
        picks = {"selected": best(list(configs)), "best_X1_only": best(x1), "best_X2_only": best(x2), "best_X1_X2": best(x12)}
        ranked = sorted(rows.values(), key=lambda r: -r["VRU_AMOTA"])
        sel = {"picks": picks, "train138": {n: {k: rows[n][k] for k in ("VRU_AMOTA", "pedestrian_AMOTA", "bicycle_AMOTA", "motorcycle_AMOTA", "VRU_IDS")}
                                            for n in ["C0", *dict.fromkeys(picks.values())]},
               "ranking_train138": [(r["variant"], round(r["VRU_AMOTA"], 4)) for r in ranked]}
        (RES / "selected.json").write_text(json.dumps(sel, indent=1))
        print(json.dumps(sel["picks"], indent=1))
        print(" ", sel["ranking_train138"][:8])

    picks = json.loads((RES / "selected.json").read_text())["picks"] if (RES / "selected.json").exists() else {}
    eval_names = ["C0", *dict.fromkeys(v for v in picks.values() if v != "C0")]

    # 6 val, once per config and split
    if step(6, f"val evaluation: {eval_names}"):
        vfile = WORK / "val_variants.json"
        if not a.dry_run:
            vfile.write_text(json.dumps({n: {"runner": configs[n]["runner"], "args": configs[n]["args"]} for n in eval_names}, indent=1))
        for s in VAL_SPLITS:
            run.run([PY, "scripts/cp3_run_variants.py", "--variants", vfile, "--split", s, "--out-root", WORK / "val_runs", "--res-root", RES / "val"])

    # 7 diagnostics per val split
    if step(7, "identity, events, occlusion failures"):
        for s in VAL_SPLITS:
            out = RES / s
            if not a.dry_run:
                out.mkdir(parents=True, exist_ok=True)
            tracks = {n: WORK / "val_runs" / f"{n}_{s}/tracks.pkl" for n in eval_names}
            recs, dets = P14_WORK / "merged/records.pkl", P14_WORK / "merged/detections.pkl"
            if not (out / "identity_metrics.json").exists():
                run.run([PY_EVAL, "scripts/cp4_identity_metrics.py", "--records", recs, "--scenes", *val_scenes[s], "--tracks", *tracks.values(),
                         "--labels", *tracks, "--score-thr", "0.3", "--out-json", out / "identity_metrics.json"])
            if not (out / "handoff.json").exists():
                run.run([PY, "scripts/cp3_handoff_benchmark.py", "--records", recs, "--scenes", *val_scenes[s], "--tracks", *tracks.values(),
                         "--labels", *tracks, "--out-json", out / "handoff.json"])
            run.run([PY, "scripts/cp4_event_coverage.py", "--bench", out / "handoff.json", "--out-json", out / "event_coverage.json",
                     "--out-md", out / "event_coverage.md"])
            for n in eval_names:
                run.run([PY, "scripts/cp5_occlusion_failure_analysis.py", "--bench", out / "handoff.json", "--method", n, "--tracks", tracks[n],
                         "--records", recs, "--detections", dets, "--det-score-min", configs[n]["det_min"], "--out-json", out / f"occlusion_failures_{n}.json"])

    # 8 per-scene paired comparison (31 val scenes, pedestrian)
    if step(8, "per-scene paired comparison vs C0"):
        s = "b0102val31"
        subs = [f"{n}={WORK / 'val_runs' / f'{n}_{s}' / 'submission_track.json'}" for n in eval_names]
        run.run([PY, "scripts/cp3_per_scene_eval.py", "--methods", *subs, "--reference", "C0", "--scenes", *val_scenes[s], "--classes", "pedestrian",
                 "--out-root", RES / "per_scene", "--version", f"v1.0-{s}-trainval", "--data-root", P14_WORK / "nuscenes_slim"])

    # 9 summary
    if step(9, "summary") and not a.dry_run:
        def vru_fp(eval_dir: Path) -> int:
            c = json.loads((eval_dir / "compact_metrics.json").read_text())["per_class_vru"]
            return int(sum(c.get(k, {}).get("fp", 0) for k in VRU))
        rows = []
        for s in VAL_SPLITS:
            for r in json.loads((RES / "val" / f"summary_{s}.json").read_text()):
                rows.append({"split": s, "variant": r["variant"], **{k: r[k] for k in ("VRU_AMOTA", "pedestrian_AMOTA", "bicycle_AMOTA", "motorcycle_AMOTA", "VRU_IDS", "recall")},
                             "VRU_FP": vru_fp(REPO / r["eval_dir"])})
            for r in json.loads((P14_RES / "tracking" / f"summary_{s}.json").read_text()):
                if r["variant"] == "E2_classspecific":
                    rows.append({"split": s, "variant": "E2 (Phase 14)", **{k: r[k] for k in ("VRU_AMOTA", "pedestrian_AMOTA", "bicycle_AMOTA", "motorcycle_AMOTA", "VRU_IDS", "recall")},
                                 "VRU_FP": vru_fp(REPO / r["eval_dir"])})
        summary = {"picks": picks, "val": rows, "train138": json.loads((RES / "selected.json").read_text())["train138"]}
        ps = RES / "per_scene/per_scene_pedestrian.json"
        if ps.exists():
            summary["per_scene_pedestrian_vs_C0"] = json.loads(ps.read_text())["paired_vs_reference"]
        (RES / "summary.json").write_text(json.dumps(summary, indent=1))
        lines = ["| Split | Config | VRU AMOTA | Pedestrian | Bicycle | Motorcycle | VRU IDS | VRU FP | Recall |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['split']} | {r['variant']} | {r['VRU_AMOTA']:.4f} | {r['pedestrian_AMOTA']:.4f} | {r['bicycle_AMOTA']:.4f} | {r['motorcycle_AMOTA']:.4f} | "
                  f"{int(r['VRU_IDS'])} | {r['VRU_FP']} | {r['recall']:.3f} |" for r in rows]
        (RES / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
