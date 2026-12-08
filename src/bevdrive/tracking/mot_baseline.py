"""Baseline A: tracking-by-detection with a Kalman filter + Hungarian association.

BEVFusion boxes -> global frame (ego-motion compensated by construction) ->
per-class constant-velocity Kalman prediction -> class-aware, distance-gated
Hungarian matching (two passes: confident then low-score detections) ->
track lifecycle (birth, update, coasting through occlusion, death).

Identity is decided **only** by geometry here; there is no learned component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman import ConstantVelocityKalman, mahalanobis_sq

DEFAULT_GATES_M = {"pedestrian": 1.5, "bicycle": 3.0, "motorcycle": 4.0, "car": 4.0, "truck": 4.0, "bus": 5.5, "trailer": 3.0}
DEFAULT_ACCEL_STD = {"pedestrian": 2.0, "bicycle": 3.0, "motorcycle": 4.0, "car": 4.0, "truck": 3.0, "bus": 3.0, "trailer": 3.0}


@dataclass
class KFTrackerConfig:
    classes: tuple[str, ...] = ("bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck")
    det_score_min: float = 0.1  # detections below are ignored entirely
    high_score: float = 0.3  # first association pass / allowed to start tracks
    gates_m: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GATES_M))
    accel_std: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ACCEL_STD))
    max_age: int = 3  # frames a track may coast unobserved (occlusion handling)
    min_hits: int = 1  # hits before a track is reported
    use_detector_velocity: bool = True
    position_std: float = 0.5
    velocity_std: float = 1.0
    report_coasted: bool = False
    coast_score_decay: float = 0.5
    # Checkpoint-3 correctness fixes. All default to False, which reproduces the
    # checkpoint-2 tracker (A / A-tuned) exactly.
    # fix_predict_dt: propagate the KF from the time of its last *prediction*. The
    #   original code used the last *observation* time, so during consecutive misses
    #   it re-integrated overlapping intervals (0.5 + 1.0 + 1.5 s for a 1.5 s gap).
    #   With this flag a timestamp earlier than the previous one raises ValueError.
    fix_predict_dt: bool = False
    # fix_coast_geometry: emit coasted boxes from a global-frame state (KF xy, last
    #   observed global z and heading) transformed into the *current* LiDAR frame.
    #   The original code kept z and yaw from the LiDAR frame of the last observation.
    fix_coast_geometry: bool = False
    # Checkpoint-3 Phase 7 options (defaults reproduce the checkpoint-2 association).
    # association: "euclidean"       cost = |p_pred - p_det| / gate_class   (checkpoint 2)
    #              "mahalanobis"     cost = D^2 = y^T S^-1 y, y = position innovation, S = H P H^T + R,
    #                                gate D^2 <= chi2_2(gate_prob)
    #              "mahalanobis_vel" joint position + detector-velocity innovation (4-D), gate chi2_4(gate_prob);
    #                                detections below vel_min_score fall back to the 2-D position test
    association: str = "euclidean"
    gate_prob: float = 0.99
    vel_min_score: float | None = None  # None -> high_score
    # lost_track_stage: tracks missed in the previous frame ("lost") are kept out of the two
    #   main passes (active tracks only) and get a separate reactivation pass against the
    #   remaining confident detections with a relaxed position Mahalanobis gate.
    lost_track_stage: bool = False
    reactivation_gate_prob: float = 0.999
    max_coast_report: int | None = None  # emit coasted predictions only for the first N misses (None = all)
    # gate_cov_scale: per-class (kappa_2d, kappa_4d) calibration of the *gating* innovation covariance,
    #   D^2_cal = D^2 / kappa (filtering is unchanged). Fitted on development data so that a chi-square gate
    #   keeps the intended fraction of correct associations (scripts/cp3_kf_nis.py). None = uncalibrated.
    gate_cov_scale: dict[str, tuple[float, float]] | None = None
    # Checkpoint-5 Phase 15 (X1): reported track score. None (default) reports the detection score, which
    #   reproduces checkpoints 2-4 exactly. With alpha set, a track with >= score_lift_min_hits hits (counting
    #   the current one) reports max(s_det, alpha * EMA of its *previous* detection scores); coasted outputs
    #   decay from that reported score. Only the reported score changes: filtering, association and the
    #   lifecycle are untouched.
    score_lift_alpha: float | None = None
    score_lift_min_hits: int = 2
    score_ema_decay: float = 0.5  # EMA <- decay * EMA + (1 - decay) * s_det


def chi2_gate(prob: float, dof: int) -> float:
    from scipy.stats import chi2

    return float(chi2.ppf(prob, dof))


@dataclass
class _Track:
    track_id: int
    name: str
    kf: ConstantVelocityKalman
    box_lidar: np.ndarray
    score: float
    last_ts: float  # time of the last matched observation (lifecycle bookkeeping)
    hits: int = 1
    misses: int = 0
    history_global: list[tuple[float, float]] = field(default_factory=list)
    last_predict_ts: float | None = None  # time the KF state refers to (used with fix_predict_dt)
    obs_bottom_global: np.ndarray | None = None  # bottom-centre of the last observed box, global frame
    obs_heading_global: np.ndarray | None = None  # unit heading of the last observed box, global frame
    memory: dict = field(default_factory=dict)  # per-track state of subclasses (e.g. identity embedding)
    score_ema: float | None = None  # EMA of the associated detection scores (X1)
    report_score: float | None = None  # score reported for the last observation (None -> score)


@dataclass
class TrackOutput:
    track_id: int
    name: str
    score: float
    box_lidar: np.ndarray  # 9-dof, velocity = filtered velocity in LiDAR frame
    velocity_global: np.ndarray
    history_global: np.ndarray
    status: str  # "matched" | "new" | "coasted" | "reactivated" (lost_track_stage only)


class KFTracker:
    def __init__(self, config: KFTrackerConfig | None = None) -> None:
        self.cfg = config or KFTrackerConfig()
        if self.cfg.association not in ("euclidean", "mahalanobis", "mahalanobis_vel"):
            raise ValueError(f"unknown association {self.cfg.association!r}")
        self.tracks: list[_Track] = []
        self.next_id = 1
        self.scene: str | None = None
        self._gate2 = chi2_gate(self.cfg.gate_prob, 2)
        self._gate4 = chi2_gate(self.cfg.gate_prob, 4)
        self._gate_react = chi2_gate(self.cfg.reactivation_gate_prob, 2)
        self.stats = {"births": 0, "reactivations": 0}
        self._frame: dict = {}
        self._uses_identity = False  # set by identity-aware subclasses
        self.assoc_logger = None  # optional callable(tracker, track_idx, det_idx, cost, norm, pairs, stage, big); diagnostics only
        self._suppress_birth: set[int] = set()  # detections that must not start a track this frame (Phase-11 deferral)

    def reset(self, scene: str | None = None) -> None:
        self.tracks = []
        self.scene = scene

    def step(
        self,
        boxes_lidar: np.ndarray,
        scores: np.ndarray,
        names: Sequence[str],
        lidar2global: np.ndarray,
        timestamp: float,
        scene: str,
        embeddings: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        """One frame. ``embeddings`` [N, D] (rows aligned with ``boxes_lidar``, NaN = missing) is
        ignored here and consumed only by identity-aware subclasses (tracking/hybrid.py)."""

        cfg = self.cfg
        if scene != self.scene:
            self.reset(scene)
        rot = lidar2global[:3, :3]
        keep = [i for i, (n, s) in enumerate(zip(names, scores)) if n in cfg.classes and s >= cfg.det_score_min]
        det_boxes = np.asarray(boxes_lidar, dtype=np.float64)[keep].reshape(-1, 9)
        det_scores = np.asarray(scores, dtype=np.float64)[keep]
        det_names = [names[i] for i in keep]
        det_xy = (det_boxes[:, :3] @ rot.T + lidar2global[:3, 3])[:, :2] if len(keep) else np.zeros((0, 2))
        det_v = (np.c_[det_boxes[:, 7:9], np.zeros(len(keep))] @ rot.T)[:, :2] if len(keep) else np.zeros((0, 2))
        self._frame = {
            "emb": None if embeddings is None else np.asarray(embeddings, dtype=np.float32)[keep],
            "xy": det_xy, "v": det_v, "names": det_names, "scores": det_scores, "t": timestamp, "scene": scene,
        }
        self._suppress_birth = set()

        for track in self.tracks:
            accel = cfg.accel_std.get(track.name, 3.0)
            if cfg.fix_predict_dt:
                ref_ts = track.last_ts if track.last_predict_ts is None else track.last_predict_ts
                dt = timestamp - ref_ts
                if dt < 0:
                    raise ValueError(f"non-monotonic timestamp in scene {scene}: {timestamp} < {ref_ts} (track {track.track_id})")
                if dt > 0:
                    track.kf.predict(dt, process_accel_std=accel)
                track.last_predict_ts = timestamp
            else:  # checkpoint-2 behaviour (see KFTrackerConfig.fix_predict_dt)
                track.kf.predict(max(timestamp - track.last_ts, 1e-3), process_accel_std=accel)
            track.misses += 1
        matched_det: dict[int, int] = {}
        reactivated: set[int] = set()
        high = [i for i in range(len(det_scores)) if det_scores[i] >= cfg.high_score]
        low = [i for i in range(len(det_scores)) if det_scores[i] < cfg.high_score]
        if cfg.lost_track_stage:
            # misses was incremented above: 1 = observed in the previous frame (active), >= 2 = lost
            unmatched_tracks = [t for t in range(len(self.tracks)) if self.tracks[t].misses <= 1]
            lost_tracks = [t for t in range(len(self.tracks)) if self.tracks[t].misses > 1]
        else:
            unmatched_tracks, lost_tracks = list(range(len(self.tracks))), []
        vel_min = cfg.high_score if cfg.vel_min_score is None else cfg.vel_min_score
        for pool in (high, low):
            pairs = self._associate(unmatched_tracks, pool, det_xy, det_names, det_v=det_v, det_scores=det_scores, vel_min=vel_min)
            for t, d in pairs:
                matched_det[d] = t
            used = {t for t, _ in pairs}
            unmatched_tracks = [t for t in unmatched_tracks if t not in used]
        if lost_tracks:
            remaining_high = [d for d in high if d not in matched_det and d not in self._suppress_birth]
            pairs = self._associate(lost_tracks, remaining_high, det_xy, det_names, mode="mahalanobis", gate=self._gate_react, stage="reactivation")
            for t, d in pairs:
                matched_det[d] = t
                reactivated.add(t)
            self.stats["reactivations"] += len(pairs)

        outputs: list[TrackOutput] = []
        for d, t in matched_det.items():
            track = self.tracks[t]
            if cfg.use_detector_velocity:
                track.kf.update_position_velocity(det_xy[d], det_v[d], position_std=cfg.position_std, velocity_std=cfg.velocity_std)
            else:
                track.kf.update(det_xy[d], measurement_std=cfg.position_std)
            s_det = float(det_scores[d])
            track.report_score = self._reported_score(track, s_det, track.hits + 1)
            track.score_ema = s_det if track.score_ema is None else cfg.score_ema_decay * track.score_ema + (1 - cfg.score_ema_decay) * s_det
            track.box_lidar, track.score, track.name = det_boxes[d].copy(), s_det, det_names[d]
            track.last_ts, track.hits, track.misses = timestamp, track.hits + 1, 0
            track.last_predict_ts = timestamp
            self._observe_geometry(track, lidar2global)
            track.history_global.append(tuple(track.kf.state[:2]))
            self._on_associated(track, d, "reactivated" if t in reactivated else ("high" if det_scores[d] >= cfg.high_score else "low"))
            if track.hits >= cfg.min_hits:
                outputs.append(self._output(track, rot, "reactivated" if t in reactivated else "matched"))
        for d in range(len(det_scores)):
            if d in matched_det or det_scores[d] < cfg.high_score or d in self._suppress_birth:
                continue
            kf = ConstantVelocityKalman(det_xy[d], position_var=cfg.position_std**2)
            if cfg.use_detector_velocity:
                kf.state[2:] = det_v[d]
                kf.covariance[2:, 2:] = np.eye(2) * cfg.velocity_std**2 * 4
            track = _Track(
                self._new_id(), det_names[d], kf, det_boxes[d].copy(), float(det_scores[d]), timestamp,
                history_global=[tuple(det_xy[d])], last_predict_ts=timestamp,
                score_ema=float(det_scores[d]), report_score=float(det_scores[d]),
            )
            self._observe_geometry(track, lidar2global)
            self.stats["births"] += 1
            self._on_birth(track, d)
            self.tracks.append(track)
            if cfg.min_hits <= 1:
                outputs.append(self._output(track, rot, "new"))
        alive = []
        for track in self.tracks:
            if track.misses > cfg.max_age:
                continue
            alive.append(track)
            within_report = cfg.max_coast_report is None or track.misses <= cfg.max_coast_report
            if track.misses > 0 and cfg.report_coasted and within_report and track.hits >= cfg.min_hits:
                out = self._output(track, rot, "coasted", lidar2global=lidar2global)
                out.score = self._base_score(track) * cfg.coast_score_decay ** track.misses
                outputs.append(out)
        self.tracks = alive
        return outputs

    def _associate(
        self,
        track_idx: list[int],
        det_idx: list[int],
        det_xy: np.ndarray,
        det_names: list[str],
        *,
        det_v: np.ndarray | None = None,
        det_scores: np.ndarray | None = None,
        vel_min: float = 0.0,
        mode: str | None = None,
        gate: float | None = None,
        stage: str = "main",
    ) -> list[tuple[int, int]]:
        """One-to-one, class-aware Hungarian matching; pairs outside the motion gate are never matched.

        Without an identity term the cost is the checkpoint-2 one (euclidean: distance / gate;
        mahalanobis: D^2). With an identity term from ``_identity_row`` (subclasses), the cost of a
        gated pair is ``motion / gate_threshold + identity`` (both in [0, 1] before weighting);
        an infinite identity term vetoes the pair. Identity can never admit a pair outside the gate.
        """

        if not track_idx or not det_idx:
            return []
        cfg = self.cfg
        mode = mode or cfg.association
        big = 1e6
        cost = np.full((len(track_idx), len(det_idx)), big)
        norm = np.full((len(track_idx), len(det_idx)), np.inf)  # gate-normalised motion cost of feasible pairs (diagnostics / hooks)
        det_idx_arr = np.asarray(det_idx)
        for a, t in enumerate(track_idx):
            track = self.tracks[t]
            same = np.array([det_names[d] == track.name for d in det_idx])
            if not same.any():
                continue
            cols = np.nonzero(same)[0]
            dets = det_idx_arr[cols]
            if mode == "euclidean":
                g = cfg.gates_m.get(track.name, 3.0)
                dist = np.hypot(*(det_xy[dets] - track.kf.state[:2]).T)
                ok = dist <= g
                base, motion = dist / g, dist / g
            else:
                pos_y = det_xy[dets] - track.kf.state[:2]
                k2, k4 = (cfg.gate_cov_scale or {}).get(track.name, (1.0, 1.0))
                d2 = mahalanobis_sq(pos_y, track.kf.position_innovation_cov(cfg.position_std)) / k2
                thr = np.full(len(dets), self._gate2 if gate is None else gate)
                if mode == "mahalanobis_vel" and det_v is not None and det_scores is not None:
                    use_v = det_scores[dets] >= vel_min
                    if use_v.any():
                        full_y = np.c_[pos_y[use_v], det_v[dets[use_v]] - track.kf.state[2:]]
                        s4 = track.kf.full_innovation_cov(cfg.position_std, cfg.velocity_std)
                        d2[use_v] = mahalanobis_sq(full_y, s4) / k4
                        thr[use_v] = self._gate4 if gate is None else gate
                ok = d2 <= thr
                base, motion = d2, d2 / thr
            identity = self._identity_row(track, dets, stage)
            if identity is None:
                # identity-aware subclasses normalise every row so rows with and without identity share one scale
                cost[a, cols[ok]] = motion[ok] if self._uses_identity else base[ok]
            else:
                ok &= np.isfinite(identity)
                cost[a, cols[ok]] = motion[ok] + identity[ok]
            norm[a, cols[ok]] = motion[ok]
        cost = self._adjust_costs(cost, norm, track_idx, det_idx, stage, big)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(track_idx[r], det_idx[c]) for r, c in zip(rows, cols) if cost[r, c] < big]
        pairs = self._filter_pairs(pairs, cost, norm, track_idx, det_idx, stage, big)
        if self.assoc_logger is not None:
            self.assoc_logger(self, track_idx, det_idx, cost, norm, pairs, stage, big)
        return pairs

    # ------------------------------------------------------------------ reported score (X1)
    def _reported_score(self, track: _Track, s_det: float, hits: int) -> float:
        """Score to report for a track updated with a detection of score ``s_det`` (``hits`` includes it)."""

        cfg = self.cfg
        if cfg.score_lift_alpha is None or track.score_ema is None or hits < cfg.score_lift_min_hits:
            return s_det
        return max(s_det, cfg.score_lift_alpha * track.score_ema)

    @staticmethod
    def _base_score(track: _Track) -> float:
        return track.score if track.report_score is None else track.report_score

    # ------------------------------------------------------------------ association hooks (no-ops here)
    def _adjust_costs(self, cost, norm, track_idx, det_idx, stage, big):
        """Return the cost matrix to solve (Phase-11 crowd-aware subclasses add normalised terms)."""

        return cost

    def _filter_pairs(self, pairs, cost, norm, track_idx, det_idx, stage, big):
        """Return the accepted pairs (Phase-11 subclasses may defer ambiguous ones)."""

        return pairs

    def _new_id(self) -> int:
        """Allocate a track id (overridden by ClassSpecificTracker to share one global namespace)."""

        tid = self.next_id
        self.next_id += 1
        return tid

    # ------------------------------------------------------------------ identity hooks
    # No-ops here, so KFTracker is unchanged; tracking/hybrid.py overrides them.
    def _identity_row(self, track: _Track, dets: np.ndarray, stage: str) -> np.ndarray | None:
        """Weighted identity cost of ``track`` vs detection indices ``dets`` (None = motion only)."""

        return None

    def _on_associated(self, track: _Track, d: int, kind: str) -> None:
        """Called after a track is updated with detection ``d``; kind is high | low | reactivated."""

    def _on_birth(self, track: _Track, d: int) -> None:
        """Called after a new track is created from detection ``d``."""

    @staticmethod
    def _observe_geometry(track: _Track, lidar2global: np.ndarray) -> None:
        """Store the observed box's bottom-centre and heading in the global frame."""

        rot, trans = lidar2global[:3, :3], lidar2global[:3, 3]
        box = track.box_lidar
        track.obs_bottom_global = rot @ box[:3] + trans
        track.obs_heading_global = rot @ np.array([np.cos(box[6]), np.sin(box[6]), 0.0])

    def _output(self, track: _Track, rot: np.ndarray, status: str, lidar2global: np.ndarray | None = None) -> TrackOutput:
        box = track.box_lidar.copy()  # never mutate the stored measurement
        v_global = track.kf.state[2:].copy()
        box[7:9] = (rot.T @ np.r_[v_global, 0.0])[:2]
        if status == "coasted" and lidar2global is not None:
            if self.cfg.fix_coast_geometry and track.obs_bottom_global is not None:
                # global state (KF xy, last observed global z / heading) -> current LiDAR frame
                cur_rot, cur_trans = lidar2global[:3, :3], lidar2global[:3, 3]
                centre_global = np.r_[track.kf.state[:2], track.obs_bottom_global[2]]
                box[:3] = cur_rot.T @ (centre_global - cur_trans)
                heading = cur_rot.T @ track.obs_heading_global
                box[6] = float(np.arctan2(heading[1], heading[0]))
            else:  # checkpoint-2 behaviour: xy from global z = 0, z and yaw from an older LiDAR frame
                p = np.linalg.inv(lidar2global) @ np.r_[track.kf.state[:2], 0.0, 1.0]
                box[:2] = p[:2]
        return TrackOutput(track.track_id, track.name, self._base_score(track), box, v_global, np.asarray(track.history_global[-12:]), status)
