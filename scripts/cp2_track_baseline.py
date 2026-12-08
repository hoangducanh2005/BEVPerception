#!/usr/bin/env python3
"""Checkpoint-2 Phase 3: Baseline A = BEVFusion + Kalman filter + Hungarian.

Consumes Phase-1 outputs (records.pkl + detections.pkl), runs the online
tracker scene by scene in temporal order and writes
  <out>/tracks.pkl              per-frame tracks (LiDAR boxes, ids, scores, history)
  <out>/submission_track.json   official nuScenes tracking submission (global frame)
  <out>/runtime.json            tracker latency
Evaluate with scripts/cp2_eval_nuscenes.py --task track (uniad2.0 env).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES, TRACKING_CLASSES  # noqa: E402
from bevdrive.evaluation.nuscenes_submission import tracking_entries, write_submission  # noqa: E402
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True, help="scene names to track (e.g. the mini_val scenes)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--det-score-min", type=float, default=0.1)
    p.add_argument("--high-score", type=float, default=0.3)
    p.add_argument("--max-age", type=int, default=3)
    p.add_argument("--min-hits", type=int, default=1)
    p.add_argument("--no-detector-velocity", action="store_true")
    p.add_argument("--report-coasted", action="store_true")
    p.add_argument("--gate-scale", type=float, default=1.0)
    p.add_argument("--fix-predict-dt", action="store_true", help="checkpoint-3 fix: KF propagation from the last prediction time")
    p.add_argument("--fix-coast-geometry", action="store_true", help="checkpoint-3 fix: coasted boxes via a full global->LiDAR transform")
    p.add_argument("--association", choices=("euclidean", "mahalanobis", "mahalanobis_vel"), default="euclidean")
    p.add_argument("--gate-prob", type=float, default=0.99, help="chi-square gate probability (mahalanobis modes)")
    p.add_argument("--vel-min-score", type=float, default=None, help="mahalanobis_vel: min score for the velocity term (default high-score)")
    p.add_argument("--lost-track-stage", action="store_true", help="active/lost split + relaxed-gate reactivation pass")
    p.add_argument("--reactivation-gate-prob", type=float, default=0.999)
    p.add_argument("--max-coast-report", type=int, default=None, help="emit coasted predictions only for the first N misses")
    p.add_argument("--gate-cov-scale-json", type=Path, default=None, help='{"pedestrian": [kappa_2d, kappa_4d], ...} gating calibration')
    p.add_argument("--score-lift-alpha", type=float, default=None, help="X1: report max(s_det, alpha*EMA of past det scores); default off")
    p.add_argument("--score-lift-min-hits", type=int, default=2, help="X1: hits (incl. the current one) before the lift applies")
    p.add_argument("--score-ema-decay", type=float, default=0.5, help="X1: EMA <- decay*EMA + (1-decay)*s_det")
    return p


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def config_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        det_score_min=args.det_score_min,
        high_score=args.high_score,
        max_age=args.max_age,
        min_hits=args.min_hits,
        use_detector_velocity=not args.no_detector_velocity,
        report_coasted=args.report_coasted,
        fix_predict_dt=args.fix_predict_dt,
        fix_coast_geometry=args.fix_coast_geometry,
        association=args.association,
        gate_prob=args.gate_prob,
        vel_min_score=args.vel_min_score,
        lost_track_stage=args.lost_track_stage,
        reactivation_gate_prob=args.reactivation_gate_prob,
        max_coast_report=args.max_coast_report,
        gate_cov_scale=({k: tuple(v) for k, v in json.loads(args.gate_cov_scale_json.read_text()).items()}
                        if args.gate_cov_scale_json else None),
        score_lift_alpha=args.score_lift_alpha,
        score_lift_min_hits=args.score_lift_min_hits,
        score_ema_decay=args.score_ema_decay,
    )


def run(args: argparse.Namespace, tracker: KFTracker, method: str, embeddings: dict | None = None) -> dict:
    """Track ``args.scenes`` in temporal order; write tracks.pkl, submission_track.json, runtime.json.

    ``embeddings`` (optional) maps sample_token -> {"det_index": [N], "emb": [N, D]}; rows are scattered
    into a [num_detections, D] array (NaN = no vector) and passed to ``tracker.step``.
    """

    cfg = tracker.cfg
    data = pickle.load(args.records.open("rb"))
    detections = pickle.load(args.detections.open("rb"))
    records = [r for r in data["records"] if r["scene_name"] in set(args.scenes)]
    tracks: dict[str, dict] = {}
    submission: dict[str, list] = {}
    latencies = []
    for record in records:
        det = detections[record["token"]]
        names = [DETECTION_CLASSES[int(label)] for label in det["labels"]]
        emb = None
        if embeddings is not None:
            entry = embeddings.get(record["token"])
            if entry is not None and len(entry["det_index"]):
                emb = np.full((len(det["scores"]), entry["emb"].shape[1]), np.nan, dtype=np.float32)
                emb[np.asarray(entry["det_index"])] = entry["emb"]
        start = time.perf_counter()
        outs = tracker.step(det["boxes"], det["scores"], names, record["lidar2global"], record["timestamp"], record["scene_token"], embeddings=emb)
        latencies.append((time.perf_counter() - start) * 1e3)
        boxes = np.asarray([o.box_lidar for o in outs]).reshape(-1, 9)
        frame = {
            "boxes": boxes,
            "scores": np.asarray([o.score for o in outs]),
            "names": [o.name for o in outs],
            "ids": np.asarray([o.track_id for o in outs], dtype=np.int64),
            "status": [o.status for o in outs],
            "history_global": [o.history_global for o in outs],
        }
        tracks[record["token"]] = frame
        submission[record["token"]] = tracking_entries(
            record["token"], boxes, frame["scores"], frame["names"], frame["ids"], record["lidar2global"], keep_classes=TRACKING_CLASSES
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "tracks.pkl").open("wb") as handle:
        pickle.dump({"method": method, "config": asdict(cfg), "tracks": tracks}, handle)
    write_submission(args.output_dir / "submission_track.json", submission)
    runtime = {
        "frames": len(records),
        "tracker_ms_mean": float(np.mean(latencies)),
        "tracker_ms_median": float(np.median(latencies)),
        "tracker_ms_max": float(np.max(latencies)),
        "stats": tracker.stats,
        "config": asdict(cfg),
    }
    (args.output_dir / "runtime.json").write_text(json.dumps(runtime, indent=2))
    print(json.dumps({k: v for k, v in runtime.items() if k != "config"}, indent=2))
    return runtime


def main() -> int:
    args = parse_args()
    cfg = KFTrackerConfig(**config_kwargs(args))
    cfg.gates_m = {k: v * args.gate_scale for k, v in cfg.gates_m.items()}
    run(args, KFTracker(cfg), "A: BEVFusion + KF/Hungarian")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
