"""Checkpoint-3 Phase 8: identity-aware hybrid tracker.

BEVFusion stays the only source of boxes, classes, scores and velocities. The
classical Kalman tracker (``KFTracker``) decides geometry; this subclass adds a
per-track identity memory and an identity term in the association cost:

    C_ij = motion_ij / gate_threshold + w * (1 - cos(e_i, e_j)) / 2      (gated pairs only)

* The motion gate is applied first; identity can never admit a pair outside it.
* ``w = 0`` (default) reproduces the underlying KFTracker exactly.
* Missing embeddings (track without memory, or detection without a vector) fall back
  to the motion-only cost for that pair's track row.
* Memory update policy: an exponential moving average, updated only from confident,
  unambiguous associations: a high-score detection (or a reactivation) with no other
  same-class detection within ``ambiguity_radius`` metres.
* Lost-track reactivation (with ``lost_track_stage``) may additionally require
  ``cos >= reactivation_min_cos``.

Track states for reporting: tentative (hits < min_hits), confirmed (observed this
frame), lost (missed, still in memory), deleted (missed > max_age; memory dropped).
Embeddings are only ever computed from sensor-derived features; GT identities are
never an input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mot_baseline import KFTracker, KFTrackerConfig, _Track

VRU_CLASSES = ("pedestrian", "bicycle", "motorcycle")


@dataclass
class HybridConfig(KFTrackerConfig):
    identity_weight: float = 0.0
    identity_classes: tuple[str, ...] = VRU_CLASSES
    ema_momentum: float = 0.9  # e <- m * e + (1 - m) * e_det, then re-normalised; 0 = keep the latest
    update_min_score: float | None = None  # None -> high_score
    ambiguity_radius: float = 1.0
    reactivation_min_cos: float | None = None


class HybridTracker(KFTracker):
    def __init__(self, config: HybridConfig | None = None) -> None:
        super().__init__(config or HybridConfig())
        self._uses_identity = self.cfg.identity_weight > 0 or self.cfg.reactivation_min_cos is not None
        self.stats.update({"emb_updates": 0, "emb_skipped_low": 0, "emb_skipped_ambiguous": 0, "emb_missing": 0,
                           "identity_rows": 0, "identity_fallback_rows": 0})

    # -------------------------------------------------------------- helpers
    def _det_embedding(self, d: int) -> np.ndarray | None:
        emb = self._frame.get("emb")
        if emb is None:
            return None
        v = emb[d]
        if not np.all(np.isfinite(v)):
            return None
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else None

    def track_state(self, track: _Track) -> str:
        if track.hits < self.cfg.min_hits:
            return "tentative"
        return "confirmed" if track.misses == 0 else "lost"

    # -------------------------------------------------------------- hooks
    def _identity_row(self, track: _Track, dets: np.ndarray, stage: str) -> np.ndarray | None:
        cfg: HybridConfig = self.cfg
        use_cost = cfg.identity_weight > 0
        use_veto = stage == "reactivation" and cfg.reactivation_min_cos is not None
        if not (use_cost or use_veto) or track.name not in cfg.identity_classes:
            return None
        memory = track.memory.get("emb")
        emb = self._frame.get("emb")
        if memory is None or emb is None:
            self.stats["identity_fallback_rows"] += 1
            return None
        vecs = emb[dets]
        valid = np.all(np.isfinite(vecs), axis=1)
        norms = np.linalg.norm(np.where(valid[:, None], vecs, 0.0), axis=1)
        valid &= norms > 0
        cos = np.zeros(len(dets))
        cos[valid] = (vecs[valid] / norms[valid, None]) @ memory
        row = cfg.identity_weight * (1.0 - cos) / 2.0
        row[~valid] = cfg.identity_weight * 0.5  # neutral for a detection without a vector
        if use_veto:
            row[~valid | (cos < cfg.reactivation_min_cos)] = np.inf
        self.stats["identity_rows"] += 1
        return row

    def _on_birth(self, track: _Track, d: int) -> None:
        v = self._det_embedding(d)
        if v is None:
            self.stats["emb_missing"] += 1
            return
        track.memory["emb"] = v
        track.memory["emb_updates"] = 1

    def _on_associated(self, track: _Track, d: int, kind: str) -> None:
        cfg: HybridConfig = self.cfg
        v = self._det_embedding(d)
        if v is None:
            self.stats["emb_missing"] += 1
            return
        min_score = cfg.high_score if cfg.update_min_score is None else cfg.update_min_score
        if kind == "low" or self._frame["scores"][d] < min_score:
            self.stats["emb_skipped_low"] += 1
            return
        xy, names = self._frame["xy"], self._frame["names"]
        others = [j for j in range(len(names)) if j != d and names[j] == names[d]]
        if others and np.min(np.hypot(*(xy[others] - xy[d]).T)) < cfg.ambiguity_radius:
            self.stats["emb_skipped_ambiguous"] += 1
            return
        old = track.memory.get("emb")
        new = v if old is None else cfg.ema_momentum * old + (1.0 - cfg.ema_momentum) * v
        track.memory["emb"] = new / max(float(np.linalg.norm(new)), 1e-12)
        track.memory["emb_updates"] = track.memory.get("emb_updates", 0) + 1
        self.stats["emb_updates"] += 1
