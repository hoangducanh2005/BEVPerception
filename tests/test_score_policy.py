"""Checkpoint-5 Phase 15: reported track score (X1) and association-only low-score detections (X2)."""

import numpy as np
import pytest

from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig

LIDAR_HEIGHT = 1.8
EMPTY = np.zeros((0, 9))
C0 = dict(high_score=0.2, report_coasted=True, fix_predict_dt=True, fix_coast_geometry=True)


def pose() -> np.ndarray:
    m = np.eye(4)
    m[2, 3] = LIDAR_HEIGHT
    return m


def ped(x: float) -> np.ndarray:
    return np.array([[x, 0.0, -LIDAR_HEIGHT, 0.7, 0.7, 1.7, 0.0, 1.0, 0.0]])


def run(scores, **kw):
    """One pedestrian walking at 1 m/s, keyframes every 0.5 s; None = no detection that frame."""

    tr = KFTracker(KFTrackerConfig(**{**C0, **kw}))
    outs = []
    for i, s in enumerate(scores):
        t = 0.5 * i
        if s is None:
            outs.append(tr.step(EMPTY, [], [], pose(), t, "s"))
        else:
            outs.append(tr.step(ped(0.5 * i), [s], ["pedestrian"], pose(), t, "s"))
    return outs


SEQ = [0.8, 0.8, 0.15, None, 0.6]


def test_defaults_report_detection_score_exactly() -> None:
    outs = run(SEQ)
    assert [o[0].score for o in outs] == pytest.approx([0.8, 0.8, 0.15, 0.15 * 0.5, 0.6])
    assert [o[0].track_id for o in outs] == [1] * 5


def test_lift_uses_previous_ema() -> None:
    outs = run(SEQ, score_lift_alpha=0.75, score_lift_min_hits=2, score_ema_decay=0.5)
    # frame 2: EMA of previous scores = 0.8 -> max(0.15, 0.75 * 0.8) = 0.6
    assert outs[2][0].score == pytest.approx(0.6)
    # frame 3 coasted: decays from the reported 0.6, not from the raw 0.15
    assert outs[3][0].status == "coasted" and outs[3][0].score == pytest.approx(0.3)
    # a confident detection is never lowered
    assert outs[1][0].score == pytest.approx(0.8)
    # frame 4: EMA after frame 2 = 0.5*0.8 + 0.5*0.15 = 0.475 -> max(0.6, 0.75*0.475) = 0.6
    assert outs[4][0].score == pytest.approx(0.6)


def test_lift_waits_for_min_hits() -> None:
    outs = run([0.8, 0.15], score_lift_alpha=1.0, score_lift_min_hits=3)
    assert outs[1][0].score == pytest.approx(0.15)  # only 2 hits
    outs = run([0.8, 0.8, 0.15], score_lift_alpha=1.0, score_lift_min_hits=3)
    assert outs[2][0].score == pytest.approx(0.8)


def test_lift_does_not_change_ids_or_boxes() -> None:
    seq = [0.8, 0.3, 0.12, None, None, 0.5, 0.25]
    a, b = run(seq), run(seq, score_lift_alpha=1.0)
    assert [[o.track_id for o in f] for f in a] == [[o.track_id for o in f] for f in b]
    assert all(np.allclose(x.box_lidar, y.box_lidar) for fa, fb in zip(a, b) for x, y in zip(fa, fb))


def test_low_score_detection_updates_but_never_starts_a_track() -> None:
    # X2: det_score_min 0.05 lets a 0.07 detection keep the track observed (status matched, misses reset)
    outs = run([0.8, 0.07, 0.07], det_score_min=0.05)
    assert [o[0].status for o in outs] == ["new", "matched", "matched"]
    # with C0's det_score_min 0.1 the same frames are only coasted
    outs = run([0.8, 0.07, 0.07])
    assert [o[0].status for o in outs] == ["new", "coasted", "coasted"]
    # a lone low-score detection never starts a track
    tr = KFTracker(KFTrackerConfig(**C0, det_score_min=0.05))
    assert tr.step(ped(0.0), [0.07], ["pedestrian"], pose(), 0.0, "s") == []
    assert tr.tracks == []
