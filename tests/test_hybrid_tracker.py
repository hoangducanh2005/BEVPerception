"""Checkpoint-3 Phase 8: HybridTracker (KF + identity memory) unit tests."""

import numpy as np
import pytest

from bevdrive.tracking.hybrid import HybridConfig, HybridTracker
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig

from test_mot_baseline_correctness import EMPTY, ped, pose

BASE = dict(fix_predict_dt=True, fix_coast_geometry=True)


def emb(*vecs) -> np.ndarray:
    return np.asarray(vecs, dtype=np.float32)


def run_ids(tr, frames):
    out = []
    for t, (boxes, scores, e) in enumerate(frames):
        o = tr.step(boxes, scores, ["pedestrian"] * len(scores), pose(), 0.5 * t, "s", embeddings=e)
        out.append([(x.track_id, round(float(x.box_lidar[0]), 3)) for x in o])
    return out


@pytest.mark.parametrize("association", ["euclidean", "mahalanobis"])
def test_zero_identity_weight_equals_kf_tracker(association: str) -> None:
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(15):
        n = int(rng.integers(1, 8))
        b = np.zeros((n, 9))
        b[:, :2] = rng.uniform(-6, 6, (n, 2))
        b[:, 2], b[:, 3:6] = -1.8, [0.7, 0.7, 1.7]
        frames.append((b, rng.uniform(0.1, 1.0, n), rng.normal(size=(n, 8))))
    kf = KFTracker(KFTrackerConfig(association=association, report_coasted=True, **BASE))
    hy = HybridTracker(HybridConfig(association=association, report_coasted=True, identity_weight=0.0, **BASE))
    assert run_ids(kf, frames) == run_ids(hy, frames)


def crossing_frames():
    """Two pedestrians that cross; at t = 0.5 s the detections lag so position-only matching swaps them."""

    a, b = ped(-0.3, vx=1.2), ped(0.3, vx=-1.2)
    f0 = (np.vstack([a, b]), np.array([0.9, 0.9]), emb([1, 0, 0], [0, 1, 0]))
    dets = np.vstack([ped(-0.1, vx=0.0), ped(0.1, vx=0.0)])  # detector velocity uninformative here
    f1 = (dets, np.array([0.9, 0.9]), emb([1, 0, 0], [0, 1, 0]))  # appearance: first det is the right-mover
    return [f0, f1]


def test_identity_term_prevents_swap_that_motion_alone_makes() -> None:
    kw = dict(high_score=0.3, **BASE)
    motion = run_ids(KFTracker(KFTrackerConfig(**kw)), crossing_frames())
    hybrid = run_ids(HybridTracker(HybridConfig(identity_weight=2.0, **kw)), crossing_frames())
    right_mover = motion[0][0][0]
    assert dict((x, i) for i, x in motion[1])[-0.1] != right_mover  # motion-only swaps
    assert dict((x, i) for i, x in hybrid[1])[-0.1] == right_mover  # identity keeps it


def test_identity_cannot_admit_pairs_outside_motion_gate() -> None:
    tr = HybridTracker(HybridConfig(identity_weight=10.0, **BASE))
    first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s", embeddings=emb([1, 0]))
    again = tr.step(ped(3.0), [0.9], ["pedestrian"], pose(), 0.5, "s", embeddings=emb([1, 0]))  # identical vector, 3 m jump
    assert first[0].track_id != again[0].track_id


def test_missing_embeddings_fall_back_to_motion() -> None:
    kw = dict(high_score=0.3, **BASE)
    frames = [(f[0], f[1], None) for f in crossing_frames()]
    assert run_ids(KFTracker(KFTrackerConfig(**kw)), frames) == run_ids(HybridTracker(HybridConfig(identity_weight=2.0, **kw)), frames)
    nan_frames = [(f[0], f[1], np.full((len(f[1]), 3), np.nan)) for f in crossing_frames()]
    assert run_ids(KFTracker(KFTrackerConfig(**kw)), nan_frames) == run_ids(HybridTracker(HybridConfig(identity_weight=2.0, **kw)), nan_frames)


def test_memory_update_policy() -> None:
    tr = HybridTracker(HybridConfig(identity_weight=1.0, ema_momentum=0.5, high_score=0.3, ambiguity_radius=1.0, **BASE))
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s", embeddings=emb([1, 0]))
    np.testing.assert_allclose(tr.tracks[0].memory["emb"], [1, 0])
    tr.step(ped(0.0), [0.2], ["pedestrian"], pose(), 0.5, "s", embeddings=emb([0, 1]))  # low-score match: no update
    np.testing.assert_allclose(tr.tracks[0].memory["emb"], [1, 0])
    two = np.vstack([ped(0.0), ped(0.6)])  # another same-class detection 0.6 m away: ambiguous, no update
    tr.step(two, [0.9, 0.9], ["pedestrian"] * 2, pose(), 1.0, "s", embeddings=emb([0, 1], [1, 0]))
    np.testing.assert_allclose(tr.tracks[0].memory["emb"], [1, 0])
    tr2 = HybridTracker(HybridConfig(identity_weight=1.0, ema_momentum=0.5, high_score=0.3, **BASE))
    tr2.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s", embeddings=emb([1, 0]))
    tr2.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s", embeddings=emb([0, 1]))  # confident: EMA + renormalise
    np.testing.assert_allclose(tr2.tracks[0].memory["emb"], np.array([0.5, 0.5]) / np.sqrt(0.5))
    assert tr2.stats["emb_updates"] == 1 and tr.stats["emb_skipped_low"] == 1 and tr.stats["emb_skipped_ambiguous"] >= 1


def test_reactivation_requires_identity_agreement() -> None:
    def reactivated(vec) -> bool:
        tr = HybridTracker(HybridConfig(association="mahalanobis", lost_track_stage=True, max_age=5, reactivation_min_cos=0.5, **BASE))
        first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s", embeddings=emb([1, 0]))
        tr.step(EMPTY, [], [], pose(), 0.5, "s")
        out = tr.step(ped(0.2), [0.9], ["pedestrian"], pose(), 1.0, "s", embeddings=emb(vec))
        return out[0].track_id == first[0].track_id

    assert reactivated([1, 0.1])
    assert not reactivated([0, 1])  # cosine 0 < 0.5: vetoed, a new track is born instead


def test_track_states() -> None:
    tr = HybridTracker(HybridConfig(identity_weight=1.0, min_hits=2, max_age=2, **BASE))
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s", embeddings=emb([1, 0]))
    assert tr.track_state(tr.tracks[0]) == "tentative"
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s", embeddings=emb([1, 0]))
    assert tr.track_state(tr.tracks[0]) == "confirmed"
    tr.step(EMPTY, [], [], pose(), 1.0, "s")
    assert tr.track_state(tr.tracks[0]) == "lost"
    tr.step(EMPTY, [], [], pose(), 1.5, "s")
    tr.step(EMPTY, [], [], pose(), 2.0, "s")
    assert tr.tracks == []  # expired after max_age misses: memory dropped
