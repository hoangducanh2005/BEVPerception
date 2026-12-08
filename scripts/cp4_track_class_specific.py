#!/usr/bin/env python3
"""Checkpoint-4 Phase 10: run the class-specific tracker.

``--route-json`` describes the routing, with each configuration given as the exact CLI
arguments of cp2_track_baseline.py / cp3_track_hybrid.py (so C0 / C4 / H2 are reused verbatim):

    {"route": {"pedestrian": "C4"}, "default": "C0",
     "configs": {"C0": "--high-score 0.2 ...", "C4": "... --lost-track-stage"}}

Classes not listed in ``route`` use ``default``. Writes the same outputs as cp2_track_baseline.py.
"""

from __future__ import annotations

import json
import pickle
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bevdrive.datasets.nuscenes_infos import TRACKING_CLASSES  # noqa: E402
from bevdrive.tracking.class_specific import ClassSpecificConfig, ClassSpecificTracker  # noqa: E402
from bevdrive.tracking.crowd import CrowdAwareTracker, CrowdConfig  # noqa: E402
from bevdrive.tracking.hybrid import HybridConfig, HybridTracker  # noqa: E402
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig  # noqa: E402
from cp2_track_baseline import build_parser, config_kwargs, run  # noqa: E402

HYBRID_KEYS = ("identity_weight", "ema_momentum", "update_min_score", "ambiguity_radius", "reactivation_min_cos")
CROWD_KEYS = ("dir_weight", "traj_weight", "v_min", "traj_len", "traj_gate", "motion_scope", "ambiguity_margin", "defer_margin")


def parse_config(cli: str) -> tuple[KFTrackerConfig, Path | None]:
    p = build_parser()
    p.add_argument("--emb-file", type=Path, default=None)
    p.add_argument("--identity-weight", type=float, default=0.0)
    p.add_argument("--ema-momentum", type=float, default=0.9)
    p.add_argument("--update-min-score", type=float, default=None)
    p.add_argument("--ambiguity-radius", type=float, default=1.0)
    p.add_argument("--reactivation-min-cos", type=float, default=None)
    p.add_argument("--dir-weight", type=float, default=0.0)
    p.add_argument("--traj-weight", type=float, default=0.0)
    p.add_argument("--v-min", type=float, default=0.5)
    p.add_argument("--traj-len", type=int, default=4)
    p.add_argument("--traj-gate", type=float, default=1.5)
    p.add_argument("--motion-scope", default="all", choices=("all", "ambiguous", "group"))
    p.add_argument("--ambiguity-margin", type=float, default=0.1)
    p.add_argument("--defer-margin", type=float, default=None)
    a = p.parse_args(["--records", "x", "--detections", "x", "--scenes", "x", "--output-dir", "x", *shlex.split(cli)])
    kw = config_kwargs(a)
    crowd = a.dir_weight > 0 or a.traj_weight > 0 or a.defer_margin is not None
    if a.emb_file and crowd:
        raise SystemExit("identity embeddings and crowd-aware terms are not combined in one sub-tracker")
    if a.emb_file:
        cfg = HybridConfig(**kw, **{k: getattr(a, k) for k in HYBRID_KEYS})
    elif crowd:
        cfg = CrowdConfig(**kw, **{k: getattr(a, k) for k in CROWD_KEYS})
    else:
        cfg = KFTrackerConfig(**kw)
    cfg.gates_m = {k: v * a.gate_scale for k, v in cfg.gates_m.items()}
    return cfg, a.emb_file


def make_tracker(cfg):
    if isinstance(cfg, HybridConfig):
        return HybridTracker(cfg)
    if isinstance(cfg, CrowdConfig):
        return CrowdAwareTracker(cfg)
    return KFTracker(cfg)


def main() -> int:
    p = build_parser()
    p.description = __doc__
    p.add_argument("--route-json", type=Path, required=True)
    p.add_argument("--split-name", default="", help="replaces {split} in an --emb-file path inside the route JSON")
    args = p.parse_args()
    spec = json.loads(args.route_json.read_text())
    parsed = {name: parse_config(cli) for name, cli in spec["configs"].items()}
    route = {c: spec["route"].get(c, spec["default"]) for c in TRACKING_CLASSES}
    cfg = ClassSpecificConfig(route=route, configs={k: v[0] for k, v in parsed.items()})
    emb_files = {v[1] for v in parsed.values() if v[1] is not None}
    if len(emb_files) > 1:
        raise SystemExit("at most one embedding file is supported")
    emb = pickle.load(Path(str(next(iter(emb_files))).replace("{split}", args.split_name)).open("rb")) if emb_files else None
    run(args, ClassSpecificTracker(cfg, make_tracker), f"Class-specific MOT {route}", embeddings=emb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
