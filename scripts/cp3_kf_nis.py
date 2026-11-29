#!/usr/bin/env python3
"""Checkpoint-3 Phase 7: Kalman consistency check (normalised innovation squared, NIS).

Replays a KFTracker configuration and, for every association that is *correct*
by GT identity (the track's and the detection's nearest GT instance coincide),
records the 2-D position NIS  y^T S^-1 y  with S = H P H^T + R. For a consistent
filter the NIS follows chi-square(2): mean 2, 95 % quantile 5.99. A mean well
below 2 means S over-estimates the real innovation spread, so a chi-square gate
at probability p is effectively much wider than p. GT is used only to label
correct pairs; the tracker never sees it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bevdrive.datasets.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from bevdrive.tracking.kalman import mahalanobis_sq  # noqa: E402
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig  # noqa: E402

VRU = ("pedestrian", "bicycle", "motorcycle")


class NISTracker(KFTracker):
    """KFTracker that records the position NIS of each association before the update."""

    def __init__(self, cfg: KFTrackerConfig) -> None:
        super().__init__(cfg)
        self.records: list[tuple] = []  # (class, nis_2d, nis_4d, misses_before, det index, track id)

    def _on_associated(self, track, d, kind):  # called after the update; use the stored prior
        prior = track.memory.pop("prior", None)
        if prior is not None and track.name in VRU:
            y = self._frame["xy"][d] - prior[0]
            nis = float(mahalanobis_sq(y[None], prior[1])[0])
            y4 = np.r_[y, self._frame["v"][d] - prior[3]]
            nis4 = float(mahalanobis_sq(y4[None], prior[4])[0])
            self.records.append((track.name, nis, nis4, prior[2], d, track.track_id))

    def _associate(self, track_idx, det_idx, det_xy, det_names, **kw):
        for t in track_idx:  # remember the prediction before any update this frame
            tr = self.tracks[t]
            tr.memory["prior"] = (tr.kf.state[:2].copy(), tr.kf.position_innovation_cov(self.cfg.position_std), tr.misses,
                                  tr.kf.state[2:].copy(), tr.kf.full_innovation_cov(self.cfg.position_std, self.cfg.velocity_std))
        return super()._associate(track_idx, det_idx, det_xy, det_names, **kw)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    cfg = KFTrackerConfig(high_score=0.2, report_coasted=True, fix_predict_dt=True, fix_coast_geometry=True)
    tr = NISTracker(cfg)
    recs = [r for r in pickle.load(args.records.open("rb"))["records"] if r["scene_name"] in set(args.scenes)]
    dets = pickle.load(args.detections.open("rb"))
    correct = defaultdict(list)
    for r in recs:
        d = dets[r["token"]]
        names = [DETECTION_CLASSES[int(x)] for x in d["labels"]]
        prev_ids = {t.track_id: t.memory.get("gt") for t in tr.tracks}
        tr.records.clear()
        tr.step(d["boxes"], d["scores"], names, r["lidar2global"], r["timestamp"], r["scene_token"])
        g = r["gt"]
        gxy = (np.c_[g["boxes"][:, :3], np.ones(len(g["boxes"]))] @ r["lidar2global"].T)[:, :2]
        for name, nis, nis4, misses, dk, tid in tr.records:
            det_xy = tr._frame["xy"][dk]
            same = [i for i in range(len(g["names"])) if g["names"][i] == name]
            if not same:
                continue
            nearest = min(same, key=lambda i: np.hypot(*(gxy[i] - det_xy)))
            if np.hypot(*(gxy[nearest] - det_xy)) > 1.0:
                continue
            inst = g["instance_tokens"][nearest]
            if prev_ids.get(tid) == inst:  # same GT instance as at the previous observation: a correct association
                correct[(name, "fresh" if misses <= 1 else "after_miss")].append((nis, nis4))
            for t in tr.tracks:
                if t.track_id == tid:
                    t.memory["gt"] = inst
        for t in tr.tracks:  # label newborn tracks with their GT instance
            if "gt" not in t.memory and t.misses == 0:
                xy = t.kf.state[:2]
                same = [i for i in range(len(g["names"])) if g["names"][i] == t.name]
                if same:
                    nearest = min(same, key=lambda i: np.hypot(*(gxy[i] - xy)))
                    if np.hypot(*(gxy[nearest] - xy)) <= 1.0:
                        t.memory["gt"] = g["instance_tokens"][nearest]
    from scipy.stats import chi2

    out = {"per_group": {}, "gate_scale": {}}
    for (name, kind), v in sorted(correct.items()):
        v = np.asarray(v)
        row = {"n": len(v)}
        for k, dof in ((0, 2), (1, 4)):
            x = v[:, k]
            row[f"{dof}d"] = {"mean_nis": float(x.mean()), "expected_mean": dof, "median_nis": float(np.median(x)),
                              "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)), "p999": float(np.percentile(x, 99.9)),
                              "frac_above_chi2_99": float((x > chi2.ppf(0.99, dof)).mean())}
        out["per_group"][f"{name}/{kind}"] = row
    # quantile calibration of the gating covariance, per class (fresh + after-miss pooled):
    # kappa_p = Q_emp(p) / chi2_dof(p), so a calibrated gate D^2 / kappa <= chi2_dof(p) keeps a fraction p of correct pairs
    for name in VRU:
        pooled = np.concatenate([np.asarray(v) for (n, _), v in correct.items() if n == name])
        out["gate_scale"][name] = {f"{dof}d": {str(p): float(np.percentile(pooled[:, k], 100 * p) / chi2.ppf(p, dof)) for p in (0.99, 0.999)}
                                   for k, dof in ((0, 2), (1, 4))}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
