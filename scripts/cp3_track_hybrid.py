#!/usr/bin/env python3
"""Checkpoint-3 Phase 8: run the identity-aware HybridTracker (BEVFusion boxes + KF + identity memory).

Accepts every option of ``cp2_track_baseline.py`` plus the identity options below.
``--emb-file`` is a per-detection embedding pickle: H1 from ``cp3_extract_h1_embeddings.py``,
H2 from ``cp2_track_query.py --detection-only`` (``proposal_embeddings.pkl``).
With ``--identity-weight 0`` and no ``--reactivation-min-cos`` the output equals cp2_track_baseline.py.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bevdrive.tracking.hybrid import HybridConfig, HybridTracker  # noqa: E402
from cp2_track_baseline import build_parser, config_kwargs, run  # noqa: E402


def main() -> int:
    p = build_parser()
    p.description = __doc__
    p.add_argument("--emb-file", type=Path, default=None)
    p.add_argument("--identity-weight", type=float, default=0.0)
    p.add_argument("--ema-momentum", type=float, default=0.9)
    p.add_argument("--update-min-score", type=float, default=None)
    p.add_argument("--ambiguity-radius", type=float, default=1.0)
    p.add_argument("--reactivation-min-cos", type=float, default=None)
    p.add_argument("--identity-classes", nargs="+", default=["pedestrian", "bicycle", "motorcycle"])
    args = p.parse_args()
    cfg = HybridConfig(
        **config_kwargs(args),
        identity_weight=args.identity_weight,
        ema_momentum=args.ema_momentum,
        update_min_score=args.update_min_score,
        ambiguity_radius=args.ambiguity_radius,
        reactivation_min_cos=args.reactivation_min_cos,
        identity_classes=tuple(args.identity_classes),
    )
    cfg.gates_m = {k: v * args.gate_scale for k, v in cfg.gates_m.items()}
    emb = pickle.load(args.emb_file.open("rb")) if args.emb_file else None
    run(args, HybridTracker(cfg), "Hybrid: BEVFusion + KF + identity memory", embeddings=emb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
