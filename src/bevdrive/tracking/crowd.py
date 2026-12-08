"""Checkpoint-4 Phase 11: crowd-aware association for pedestrians (no learned components).

Adds normalised temporal-motion terms to the gated, normalised motion cost of ``KFTracker``,
always inside ONE global Hungarian problem (one-to-one, class-aware, gate first):

    C_ij = m_ij + w_dir * D_dir(i, j) + w_traj * D_traj(i, j)        (feasible pairs only; m_ij in [0, 1])

* D_dir  = (1 - cos(v_track, v_det)) / 2 in [0, 1]; 0 (neutral) when either speed < v_min,
  so stationary pedestrians and unreliable slow detector velocities carry no direction penalty.
* D_traj = min(1, |p_hist(t) - p_det| / traj_gate), with p_hist a least-squares constant-velocity
  fit to the track's last ``traj_len`` *observed* positions (independent of the KF state, which a
  single wrong update can corrupt); 0 when fewer than 3 observations exist.
* motion_scope:
    "all"        terms on every feasible pair
    "ambiguous"  terms only on rows involved in an ambiguous choice: a detection column whose
                 best two feasible tracks are within ``ambiguity_margin`` (normalised cost), or a
                 track row whose best two detections are within the margin
    "group"      terms on every row of a connected feasibility component that contains an
                 ambiguous row (group-aware)
* defer_margin: after the global solve, a chosen pair whose detection column margin is below the
  threshold is NOT committed: the track coasts this frame and the detection may not start a new
  track (prevents an immediate duplicate identity). Measured for both fewer swaps and more
  fragmentation.

With all weights 0 and no deferral the tracker equals ``KFTracker`` exactly. GT is never used.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .mot_baseline import KFTracker, KFTrackerConfig, _Track


@dataclass
class CrowdConfig(KFTrackerConfig):
    dir_weight: float = 0.0
    traj_weight: float = 0.0
    v_min: float = 0.5
    traj_len: int = 4
    traj_gate: float = 1.5
    motion_scope: str = "all"
    ambiguity_margin: float = 0.1
    defer_margin: float | None = None


def ambiguous_rows(norm: np.ndarray, margin: float) -> np.ndarray:
    """Rows (tracks) involved in an ambiguous choice, from the gate-normalised motion costs."""

    fin = np.isfinite(norm)
    flag = np.zeros(norm.shape[0], dtype=bool)
    for b in range(norm.shape[1]):
        rows = np.nonzero(fin[:, b])[0]
        if len(rows) >= 2:
            c = np.sort(norm[rows, b])
            if c[1] - c[0] < margin:
                flag[rows] = True
    for a in range(norm.shape[0]):
        c = np.sort(norm[a, fin[a]])
        if len(c) >= 2 and c[1] - c[0] < margin:
            flag[a] = True
    return flag


def component_rows(feasible: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """All rows connected (through shared feasible detections) to any seed row."""

    out = seed.copy()
    changed = True
    while changed:
        cols = feasible[out].any(axis=0)
        new = out | feasible[:, cols].any(axis=1)
        changed = bool((new != out).any())
        out = new
    return out


class CrowdAwareTracker(KFTracker):
    def __init__(self, config: CrowdConfig | None = None) -> None:
        super().__init__(config or CrowdConfig())
        cfg: CrowdConfig = self.cfg
        if cfg.motion_scope not in ("all", "ambiguous", "group"):
            raise ValueError(f"unknown motion_scope {cfg.motion_scope!r}")
        self._uses_identity = cfg.dir_weight > 0 or cfg.traj_weight > 0  # every row on the normalised motion scale
        self.stats.update({"rows_with_motion_terms": 0, "ambiguous_rows": 0, "deferred": 0})

    # -------------------------------------------------------------- observation history
    def _remember(self, track: _Track) -> None:
        obs = track.memory.setdefault("obs", deque(maxlen=self.cfg.traj_len))
        obs.append((float(self._frame["t"]), float(track.obs_bottom_global[0]), float(track.obs_bottom_global[1])))

    def _on_birth(self, track: _Track, d: int) -> None:
        self._remember(track)

    def _on_associated(self, track: _Track, d: int, kind: str) -> None:
        self._remember(track)

    # -------------------------------------------------------------- motion terms
    def _terms(self, track: _Track, dets: np.ndarray) -> np.ndarray:
        cfg: CrowdConfig = self.cfg
        out = np.zeros(len(dets))
        if cfg.dir_weight > 0:
            vt = track.kf.state[2:]
            vd = self._frame["v"][dets]
            st, sd = np.linalg.norm(vt), np.linalg.norm(vd, axis=1)
            ok = (st >= cfg.v_min) & (sd >= cfg.v_min)
            cos = np.zeros(len(dets))
            cos[ok] = (vd[ok] @ vt) / (sd[ok] * st)
            out += cfg.dir_weight * np.where(ok, (1.0 - cos) / 2.0, 0.0)
        if cfg.traj_weight > 0:
            obs = track.memory.get("obs")
            if obs is not None and len(obs) >= 3:
                h = np.asarray(obs)
                t = h[:, 0] - h[-1, 0]
                design = np.c_[np.ones_like(t), t]
                coef, *_ = np.linalg.lstsq(design, h[:, 1:], rcond=None)
                pred = coef[0] + coef[1] * (float(self._frame["t"]) - h[-1, 0])
                dist = np.hypot(*(self._frame["xy"][dets] - pred).T)
                out += cfg.traj_weight * np.minimum(1.0, dist / cfg.traj_gate)
        return out

    def _adjust_costs(self, cost, norm, track_idx, det_idx, stage, big):
        cfg: CrowdConfig = self.cfg
        if not self._uses_identity:
            return cost
        feasible = cost < big
        if cfg.motion_scope == "all":
            rows = feasible.any(axis=1)
        else:
            amb = ambiguous_rows(norm, cfg.ambiguity_margin)
            self.stats["ambiguous_rows"] += int(amb.sum())
            rows = amb if cfg.motion_scope == "ambiguous" else component_rows(feasible, amb)
        cost = cost.copy()
        det_arr = np.asarray(det_idx)
        for a in np.nonzero(rows)[0]:
            cols = np.nonzero(feasible[a])[0]
            if len(cols):
                cost[a, cols] += self._terms(self.tracks[track_idx[a]], det_arr[cols])
                self.stats["rows_with_motion_terms"] += 1
        return cost

    def _filter_pairs(self, pairs, cost, norm, track_idx, det_idx, stage, big):
        cfg: CrowdConfig = self.cfg
        if cfg.defer_margin is None or not pairs:
            return pairs
        r_index = {t: a for a, t in enumerate(track_idx)}
        c_index = {d: b for b, d in enumerate(det_idx)}
        kept = []
        for t, d in pairs:
            a, b = r_index[t], c_index[d]
            col = norm[:, b]
            others = np.delete(col, a)
            others = others[np.isfinite(others)]
            if len(others) and others.min() - norm[a, b] < cfg.defer_margin:
                self._suppress_birth.add(d)  # neither commit the ambiguous pair nor start a new identity on it
                self.stats["deferred"] += 1
                continue
            kept.append((t, d))
        return kept
