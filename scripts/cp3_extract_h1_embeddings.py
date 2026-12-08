#!/usr/bin/env python3
"""Checkpoint-3 Phase 8 / H1: per-detection embeddings from the frozen BEVFusion fused BEV.

Writes one pickle per embedding kind, ``{sample_token: {"det_index": [N], "emb": [N, 512] fp16}}``,
for every BEVFusion detection of a tracking class with score >= --min-score. The
format is the one written for H2 by ``cp2_track_query.py`` (``proposal_embeddings.pkl``),
so the hybrid tracker consumes both identically. Kinds and normalisations are those of
``cp3_identity_pairs.py`` (``center``/``roi3``/``box`` x ``raw``/``ctr``).
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES, TRACKING_CLASSES  # noqa: E402
from cp3_identity_pairs import h1_embeddings  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--kinds", nargs="+", default=["center_ctr", "roi3_ctr"])
    p.add_argument("--min-score", type=float, default=0.1)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    dets = pickle.load(args.detections.open("rb"))
    out = {k: {} for k in args.kinds}
    for r in recs:
        det = dets[r["token"]]
        names = [DETECTION_CLASSES[int(x)] for x in det["labels"]]
        idx = np.array([j for j in range(len(names)) if names[j] in TRACKING_CLASSES and det["scores"][j] >= args.min_score], dtype=np.int32)
        if len(idx):
            feat = torch.from_numpy(np.load(args.cache / f"{r['token']}.npy").astype(np.float32))[None]
            emb = h1_embeddings(feat, np.asarray(det["boxes"])[idx])
        for k in args.kinds:
            vec = emb[k].astype(np.float16) if len(idx) else np.zeros((0, 512), np.float16)
            out[k][r["token"]] = {"det_index": idx, "emb": vec}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        with (args.out_dir / f"h1_{k}.pkl").open("wb") as handle:
            pickle.dump(v, handle)
        print(args.out_dir / f"h1_{k}.pkl", len(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
