#!/usr/bin/env python3
"""Checkpoint-3 Phase 8: do BEV-derived object embeddings distinguish identities?

For each keyframe, VRU objects are embedded from a feature source, and pairs of
the same GT instance (positives) and of different same-class instances
(negatives) are formed across gaps k = 1..4 keyframes within a scene. GT
identity is used only to label pairs; it is never an input to an embedding.

Object sources
  gt   GT boxes (oracle geometry) with >= 1 LiDAR point within 50 m
  det  BEVFusion detections (score >= --det-score) matched one-to-one to GT VRU
       (same class, centre distance <= --match-dist); unmatched detections are dropped

Embedding sources (H1, frozen BEVFusion fused BEV [512, 180(x), 180(y)], 0.6 m)
  center    bilinear sample at the box centre
  roi3      mean of a 3x3 bilinear sample lattice, 0.6 m apart, axis-aligned (1.8 m window)
  box       mean of a 3x3 lattice spanning the oriented box footprint (min 0.6 m per side)
Each comes in two normalisations: ``raw`` (L2) and ``ctr`` (subtract the per-frame mean
BEV feature vector, then L2), the latter removing frame-level offsets.
H2 (``--emb-file``): a pickle {sample_token: {"det_index": [N], "emb": [N, D]}} of learned
embeddings for detections, used with ``--source det``.

Outputs: ROC-AUC of cosine similarity for positives vs all negatives and vs hard
negatives (other instances within --hard-radius metres of the positive at t+k),
distribution statistics, and a gated re-identification test: for every positive,
the candidates are all same-class objects at t+k within --gate metres of the anchor's
constant-velocity prediction; top-1 accuracy of the embedding vs a geometry-only
nearest-neighbour baseline (both computed on exactly the same candidate sets).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from bevdrive.temporal.bev_alignment import BEVFUSION_GRID, sample_at  # noqa: E402

VRU = ("pedestrian", "bicycle", "motorcycle")
H1_KINDS = ("center", "roi3", "box")


def lattice(n: int = 3) -> np.ndarray:
    s = np.linspace(-1.0, 1.0, n)
    return np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)


def h1_embeddings(feat: torch.Tensor, boxes: np.ndarray) -> dict[str, np.ndarray]:
    """feat [1, C, 180, 180] float32; boxes [N, 9] LiDAR -> {kind_norm: [N, C]}."""

    n = len(boxes)
    xy = torch.as_tensor(boxes[:, :2], dtype=torch.float32)
    lat = torch.as_tensor(lattice(), dtype=torch.float32)  # [9, 2] in [-1, 1]
    out = {"center": sample_at(feat, BEVFUSION_GRID, xy)[0].T}
    roi_pts = xy[:, None, :] + lat[None] * 0.6
    out["roi3"] = sample_at(feat, BEVFUSION_GRID, roi_pts)[0].mean(-1).T
    half = np.maximum(boxes[:, 3:5], 0.6) / 2.0  # (l/2, w/2)
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    local = lattice()[None] * half[:, None, :]  # [N, 9, 2]
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # [N, 2, 2]
    box_pts = torch.as_tensor(np.einsum("nij,nkj->nki", rot, local) + boxes[:, None, :2], dtype=torch.float32)
    out["box"] = sample_at(feat, BEVFUSION_GRID, box_pts)[0].mean(-1).T
    mean = feat[0].mean(dim=(1, 2))
    res = {}
    for k, v in out.items():
        v = v.reshape(n, -1)
        res[f"{k}_raw"] = torch.nn.functional.normalize(v, dim=1).numpy()
        res[f"{k}_ctr"] = torch.nn.functional.normalize(v - mean[None], dim=1).numpy()
    return res


def objects_for_frame(record: dict, det: dict, args) -> list[dict]:
    gt = record["gt"]
    keep = [i for i, n in enumerate(gt["names"]) if n in VRU and gt["num_pts"][i] >= 1 and np.hypot(*gt["boxes"][i, :2]) <= 50.0]
    if args.source == "gt":
        return [{"box": gt["boxes"][i], "name": gt["names"][i], "inst": gt["instance_tokens"][i], "vis": int(gt["visibility"][i]),
                 "gt_vel": gt["boxes"][i, 7:9], "det_index": None} for i in keep]
    names = [DETECTION_CLASSES[int(x)] for x in det["labels"]]
    cand = [j for j in range(len(names)) if names[j] in VRU and det["scores"][j] >= args.det_score]
    if not keep or not cand:
        return []
    cost = np.full((len(keep), len(cand)), 1e6)
    for a, i in enumerate(keep):
        for b, j in enumerate(cand):
            d = np.hypot(*(gt["boxes"][i, :2] - det["boxes"][j, :2]))
            if names[j] == gt["names"][i] and d <= args.match_dist:
                cost[a, b] = d
    rows, cols = linear_sum_assignment(cost)
    return [{"box": det["boxes"][cand[c]], "name": gt["names"][keep[r]], "inst": gt["instance_tokens"][keep[r]], "vis": int(gt["visibility"][keep[r]]),
             "gt_vel": gt["boxes"][keep[r], 7:9], "det_index": cand[c]} for r, c in zip(rows, cols) if cost[r, c] < 1e6]


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata

    ranks = rankdata(np.r_[pos, neg])
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def overlap(pos: np.ndarray, neg: np.ndarray, bins: int = 50) -> float | None:
    if len(pos) == 0 or len(neg) == 0:
        return None
    edges = np.linspace(-1, 1, bins + 1)
    hp, _ = np.histogram(pos, edges)
    hn, _ = np.histogram(neg, edges)
    return float(np.minimum(hp / hp.sum(), hn / hn.sum()).sum())


def stats(x: np.ndarray) -> dict:
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "std": float(x.std()) if len(x) else None}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None, help="BEV cache dir (H1)")
    p.add_argument("--emb-file", type=Path, default=None, help="H2 learned embeddings per detection")
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--source", choices=("gt", "det"), default="det")
    p.add_argument("--det-score", type=float, default=0.2)
    p.add_argument("--match-dist", type=float, default=1.0)
    p.add_argument("--max-gap", type=int, default=4)
    p.add_argument("--hard-radius", type=float, default=2.0)
    p.add_argument("--gate", type=float, default=2.0)
    p.add_argument("--max-neg", type=int, default=200000)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    if (args.cache is None) == (args.emb_file is None):
        raise SystemExit("give exactly one of --cache (H1) or --emb-file (H2)")
    if args.emb_file is not None and args.source != "det":
        raise SystemExit("H2 embeddings exist only for detections (--source det)")
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    dets = pickle.load(args.detections.open("rb"))
    h2 = pickle.load(args.emb_file.open("rb")) if args.emb_file else None

    frames = defaultdict(list)  # scene -> list of (t, objects, embeddings)
    for r in recs:
        objs = objects_for_frame(r, dets[r["token"]], args)
        if not objs:
            frames[r["scene_name"]].append((r["timestamp"], [], {}))
            continue
        boxes = np.stack([o["box"] for o in objs])
        if h2 is None:
            feat = torch.from_numpy(np.load(args.cache / f"{r['token']}.npy").astype(np.float32))[None]
            emb = h1_embeddings(feat, boxes)
        else:
            entry = h2[r["token"]]
            index = {int(d): k for k, d in enumerate(entry["det_index"])}
            have = [o["det_index"] in index for o in objs]
            objs = [o for o, h in zip(objs, have) if h]
            vecs = np.stack([entry["emb"][index[o["det_index"]]] for o in objs]) if objs else np.zeros((0, 1))
            emb = {"h2_raw": vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)}
        rot, trans = r["lidar2global"][:3, :3], r["lidar2global"][:3, 3]
        for o in objs:
            o["xy_g"] = (rot @ o["box"][:3] + trans)[:2]
            # geometry baseline uses the box's own velocity: the detector's for --source det, GT for --source gt
            o["v_g"] = (rot @ np.r_[o["box"][7:9], 0.0])[:2]
        frames[r["scene_name"]].append((r["timestamp"], objs, emb))

    kinds = list(next(e for fs in frames.values() for _, o, e in fs if o).keys())
    rng = np.random.default_rng(0)
    result = {"args": {k: str(v) for k, v in vars(args).items()}, "frames": len(recs), "kinds": {}}
    for kind in kinds:
        per = defaultdict(lambda: {"pos": [], "neg": [], "hard": [], "reid_emb": 0, "reid_geo": 0, "reid_n": 0, "reid_cands": [],
                                   "reappear_pos": [], "geo_wrong_emb_right": 0, "geo_right_emb_wrong": 0})
        for scene, fs in frames.items():
            for a, (ta, oa, ea) in enumerate(fs):
                for k in range(1, args.max_gap + 1):
                    if a + k >= len(fs):
                        break
                    tb, ob, eb = fs[a + k]
                    if not oa or not ob:
                        continue
                    sim = ea[kind] @ eb[kind].T  # [Na, Nb]
                    for i, x in enumerate(oa):
                        same_cls = [j for j, y in enumerate(ob) if y["name"] == x["name"]]
                        pos = [j for j in same_cls if ob[j]["inst"] == x["inst"]]
                        key = (x["name"], k)
                        for j in same_cls:
                            if ob[j]["inst"] == x["inst"]:
                                per[key]["pos"].append(sim[i, j])
                            else:
                                per[key]["neg"].append(sim[i, j])
                        if not pos:
                            continue
                        jp = pos[0]
                        for j in same_cls:
                            if j != jp and np.hypot(*(ob[j]["xy_g"] - ob[jp]["xy_g"])) <= args.hard_radius:
                                per[key]["hard"].append(sim[i, j])
                        pred = x["xy_g"] + x["v_g"] * (tb - ta)
                        cands = [j for j in same_cls if np.hypot(*(ob[j]["xy_g"] - pred)) <= args.gate]
                        if jp in cands and len(cands) >= 2:
                            per[key]["reid_n"] += 1
                            per[key]["reid_cands"].append(len(cands))
                            emb_ok = cands[int(np.argmax(sim[i, cands]))] == jp
                            dist = [np.hypot(*(ob[j]["xy_g"] - pred)) for j in cands]
                            geo_ok = cands[int(np.argmin(dist))] == jp
                            per[key]["reid_emb"] += int(emb_ok)
                            per[key]["reid_geo"] += int(geo_ok)
                            per[key]["geo_wrong_emb_right"] += int(emb_ok and not geo_ok)
                            per[key]["geo_right_emb_wrong"] += int(geo_ok and not emb_ok)
                        if k >= 2:  # reappearance: absent / no-point in every intermediate keyframe
                            mids = [fs[a + m][1] for m in range(1, k)]
                            if all(not any(y["inst"] == x["inst"] for y in mo) for mo in mids):
                                per[key]["reappear_pos"].append(sim[i, jp])
        out = {}
        for (name, k), d in sorted(per.items()):
            pos, neg, hard = (np.asarray(d[x], dtype=np.float64) for x in ("pos", "neg", "hard"))
            if len(neg) > args.max_neg:
                neg = rng.choice(neg, args.max_neg, replace=False)
            rp = np.asarray(d["reappear_pos"])
            out[f"{name}/k{k}"] = {
                "pos": stats(pos), "neg": stats(neg), "hard_neg": stats(hard),
                "auc_all": roc_auc(pos, neg), "auc_hard": roc_auc(pos, hard), "overlap_all": overlap(pos, neg),
                "reid_gated_n": d["reid_n"], "reid_mean_candidates": float(np.mean(d["reid_cands"])) if d["reid_cands"] else None,
                "reid_top1_embedding": d["reid_emb"] / d["reid_n"] if d["reid_n"] else None,
                "reid_top1_geometry": d["reid_geo"] / d["reid_n"] if d["reid_n"] else None,
                "reid_geo_wrong_emb_right": d["geo_wrong_emb_right"], "reid_geo_right_emb_wrong": d["geo_right_emb_wrong"],
                "reappear": {"n": int(len(rp)), "auc_vs_all_neg": roc_auc(rp, neg)},
            }
        result["kinds"][kind] = out
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2))
    for kind, out in result["kinds"].items():
        r = out.get("pedestrian/k1", {})
        print(f"{kind:12s} ped k1 AUC all {r.get('auc_all')}  hard {r.get('auc_hard')}  reid emb {r.get('reid_top1_embedding')} "
              f"geo {r.get('reid_top1_geometry')} (n={r.get('reid_gated_n')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
