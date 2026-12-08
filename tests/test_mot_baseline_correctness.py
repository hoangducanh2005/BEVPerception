"""Checkpoint-3 Phase 6: correctness tests for Baseline A (KFTracker).

Each fix is behind a config flag. The legacy behaviour (flags off) is also
asserted, so the tests document the original bug and guarantee that A / A-tuned
from checkpoint 2 stay reproducible.
"""

import numpy as np
import pytest

from bevdrive.tracking.kalman import ConstantVelocityKalman
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig

LIDAR_HEIGHT = 1.8
EMPTY = np.zeros((0, 9))


def pose(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """lidar2global for a LiDAR at (x, y, LIDAR_HEIGHT) rotated by yaw about z."""

    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = [x, y, LIDAR_HEIGHT]
    return m


def ped(x: float, y: float = 0.0, vx: float = 0.0, vy: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    return np.array([[x, y, -LIDAR_HEIGHT, 0.7, 0.7, 1.7, yaw, vx, vy]])


def tracker(**kw) -> KFTracker:
    return KFTracker(KFTrackerConfig(**kw))


def coast(tr: KFTracker, times, poses=None):
    outs = []
    for i, t in enumerate(times):
        outs.append(tr.step(EMPTY, [], [], pose() if poses is None else poses[i], t, "s"))
    return outs


# ---------------------------------------------------------------- 6.1 KF time propagation
@pytest.mark.parametrize("v", [0.0, 0.8, 1.4, -2.0])
def test_fixed_prediction_integrates_elapsed_time_once(v: float) -> None:
    tr = tracker(fix_predict_dt=True, max_age=5)
    tr.step(ped(0.0, vx=v), [0.9], ["pedestrian"], pose(), 0.0, "s")
    coast(tr, [0.5, 1.0, 1.5])
    assert tr.tracks[0].kf.state[0] == pytest.approx(1.5 * v)
    assert tr.tracks[0].kf.state[2] == pytest.approx(v)


@pytest.mark.parametrize("v", [0.8, 1.4])
def test_legacy_prediction_reintegrates_overlapping_gaps(v: float) -> None:
    """Documents the checkpoint-2 bug: 0.5 + 1.0 + 1.5 = 3.0 s integrated for a 1.5 s gap."""

    tr = tracker(max_age=5)
    tr.step(ped(0.0, vx=v), [0.9], ["pedestrian"], pose(), 0.0, "s")
    coast(tr, [0.5, 1.0, 1.5])
    assert tr.tracks[0].kf.state[0] == pytest.approx(3.0 * v)


def test_fixed_prediction_with_irregular_timestamps() -> None:
    tr = tracker(fix_predict_dt=True, max_age=5)
    tr.step(ped(0.0, vx=1.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    coast(tr, [0.3, 1.1, 1.15])
    assert tr.tracks[0].kf.state[0] == pytest.approx(1.15)


def test_fixed_prediction_covariance_matches_single_filter() -> None:
    tr = tracker(fix_predict_dt=True, max_age=5)
    tr.step(ped(0.0, vx=1.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    reference = ConstantVelocityKalman(np.zeros(2))
    reference.state = tr.tracks[0].kf.state.copy()
    reference.covariance = tr.tracks[0].kf.covariance.copy()
    coast(tr, [0.5, 1.0, 1.5])
    accel = tr.cfg.accel_std["pedestrian"]
    for _ in range(3):
        reference.predict(0.5, process_accel_std=accel)
    np.testing.assert_allclose(tr.tracks[0].kf.state, reference.state)
    np.testing.assert_allclose(tr.tracks[0].kf.covariance, reference.covariance)


def test_recovery_after_misses_keeps_identity_only_with_fix() -> None:
    def run(fix: bool) -> tuple[int, int]:
        tr = tracker(fix_predict_dt=fix, max_age=5)
        first = tr.step(ped(0.0, vx=1.4), [0.9], ["pedestrian"], pose(), 0.0, "s")
        coast(tr, [0.5, 1.0])
        again = tr.step(ped(2.1, vx=1.4), [0.9], ["pedestrian"], pose(), 1.5, "s")
        return first[0].track_id, again[0].track_id

    first, again = run(True)
    assert first == again  # predicted 2.1 m, matched within the 1.5 m gate
    first, again = run(False)
    assert first != again  # legacy predicts 4.2 m (3.0 s integrated), outside the gate -> new id


def test_matched_track_predicted_once_per_frame() -> None:
    tr = tracker(fix_predict_dt=True)
    tr.step(ped(0.0, vx=1.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    tr.step(ped(0.5, vx=1.0), [0.9], ["pedestrian"], pose(), 0.5, "s")
    assert tr.tracks[0].last_predict_ts == 0.5
    coast(tr, [1.0])
    assert tr.tracks[0].kf.state[0] == pytest.approx(1.0, abs=1e-6)


def test_non_monotonic_timestamp_raises_with_fix() -> None:
    tr = tracker(fix_predict_dt=True)
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 1.0, "s")
    with pytest.raises(ValueError, match="non-monotonic"):
        tr.step(EMPTY, [], [], pose(), 0.5, "s")


def test_duplicate_timestamp_does_not_move_state() -> None:
    tr = tracker(fix_predict_dt=True)
    tr.step(ped(0.0, vx=1.0), [0.9], ["pedestrian"], pose(), 1.0, "s")
    coast(tr, [1.0])
    assert tr.tracks[0].kf.state[0] == pytest.approx(0.0)


# ---------------------------------------------------------------- 6.2 coasted box geometry
def coasted(outs):
    (out,) = [o for o in outs if o.status == "coasted"]
    return out


def geom_tracker(**kw) -> KFTracker:
    return tracker(fix_predict_dt=True, fix_coast_geometry=True, report_coasted=True, max_age=5, **kw)


def test_coasted_box_under_ego_translation() -> None:
    tr = geom_tracker()
    tr.step(ped(10.0), [0.9], ["pedestrian"], pose(0.0), 0.0, "s")
    out = coasted(tr.step(EMPTY, [], [], pose(4.0), 0.5, "s"))
    np.testing.assert_allclose(out.box_lidar[:3], [6.0, 0.0, -LIDAR_HEIGHT], atol=1e-9)
    assert out.box_lidar[6] == pytest.approx(0.0)


def test_coasted_box_under_ego_rotation() -> None:
    tr = geom_tracker()
    tr.step(ped(10.0, yaw=0.3), [0.9], ["pedestrian"], pose(), 0.0, "s")
    out = coasted(tr.step(EMPTY, [], [], pose(yaw=np.pi / 2), 0.5, "s"))
    np.testing.assert_allclose(out.box_lidar[:3], [0.0, -10.0, -LIDAR_HEIGHT], atol=1e-9)
    assert out.box_lidar[6] == pytest.approx(0.3 - np.pi / 2)
    np.testing.assert_allclose(out.box_lidar[3:6], [0.7, 0.7, 1.7])


def test_legacy_coasted_yaw_is_stale_under_ego_rotation() -> None:
    tr = tracker(fix_predict_dt=True, report_coasted=True, max_age=5)
    tr.step(ped(10.0, yaw=0.3), [0.9], ["pedestrian"], pose(), 0.0, "s")
    out = coasted(tr.step(EMPTY, [], [], pose(yaw=np.pi / 2), 0.5, "s"))
    np.testing.assert_allclose(out.box_lidar[:2], [0.0, -10.0], atol=1e-9)
    assert out.box_lidar[6] == pytest.approx(0.3)  # not rotated into the new LiDAR frame


def test_stationary_pedestrian_while_ego_moves_over_several_misses() -> None:
    tr = geom_tracker()
    tr.step(ped(20.0, 3.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    poses = [pose(2.0 * k, 0.5 * k, 0.1 * k) for k in (1, 2, 3)]
    outs = coast(tr, [0.5, 1.0, 1.5], poses)
    for p, frame in zip(poses, outs):
        box = coasted(frame).box_lidar
        back = p[:3, :3] @ box[:3] + p[:3, 3]
        np.testing.assert_allclose(back, [20.0, 3.0, 0.0], atol=1e-9)


def test_moving_pedestrian_while_ego_rotates() -> None:
    tr = geom_tracker()
    tr.step(ped(10.0, vx=1.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    out = coasted(tr.step(EMPTY, [], [], pose(yaw=np.pi / 2), 0.5, "s"))
    np.testing.assert_allclose(out.box_lidar[:2], [0.0, -10.5], atol=1e-9)
    np.testing.assert_allclose(out.box_lidar[7:9], [0.0, -1.0], atol=1e-9)
    np.testing.assert_allclose(out.velocity_global, [1.0, 0.0], atol=1e-9)


def test_matched_after_coasting_uses_detection_and_does_not_mutate_storage() -> None:
    tr = geom_tracker()
    tr.step(ped(10.0, vx=1.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    stored = tr.tracks[0].box_lidar.copy()
    coasted(tr.step(EMPTY, [], [], pose(1.0, 0.0, 0.2), 0.5, "s"))
    np.testing.assert_array_equal(tr.tracks[0].box_lidar, stored)  # output formatting did not mutate
    det = ped(9.3, -1.9, vx=1.0, yaw=0.1)  # roughly where the pedestrian is in the new frame
    outs = tr.step(det, [0.9], ["pedestrian"], pose(2.0, 0.0, 0.2), 1.0, "s")
    assert [o.status for o in outs] == ["matched"]
    np.testing.assert_array_equal(outs[0].box_lidar[:7], det[0, :7])


# ---------------------------------------------------------------- 6.3 lifecycle / association invariants
def test_two_pass_matching_is_one_to_one() -> None:
    tr = tracker(fix_predict_dt=True, high_score=0.3)
    tr.step(np.vstack([ped(0.0), ped(5.0)]), [0.9, 0.9], ["pedestrian"] * 2, pose(), 0.0, "s")
    dets = np.vstack([ped(0.1), ped(0.05), ped(5.1)])
    outs = tr.step(dets, [0.8, 0.2, 0.15], ["pedestrian"] * 3, pose(), 0.5, "s")
    ids = [o.track_id for o in outs]
    assert len(ids) == len(set(ids)) == 2  # the low-score duplicate at 0.05 is neither matched nor born


@pytest.mark.parametrize("fix", [False, True])
def test_random_scene_has_unique_ids_and_single_use_detections(fix: bool) -> None:
    rng = np.random.default_rng(0)
    tr = tracker(fix_predict_dt=fix, fix_coast_geometry=fix, report_coasted=True, high_score=0.2)
    for k in range(30):
        n = int(rng.integers(0, 12))
        boxes = np.zeros((n, 9))
        boxes[:, :2] = rng.uniform(-8, 8, (n, 2))
        boxes[:, 2], boxes[:, 3:6] = -LIDAR_HEIGHT, [0.7, 0.7, 1.7]
        boxes[:, 7:9] = rng.normal(0, 1, (n, 2))
        scores = rng.uniform(0.05, 1.0, n)
        names = list(rng.choice(["pedestrian", "bicycle"], n))
        outs = tr.step(boxes, scores, names, pose(0.3 * k, 0.0, 0.02 * k), 0.5 * k, "s")
        ids = [o.track_id for o in outs]
        assert len(ids) == len(set(ids))
        matched = [o for o in outs if o.status in ("matched", "new")]
        assert len(matched) <= n


def test_scene_change_resets_tracks() -> None:
    tr = tracker(fix_predict_dt=True)
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "a")
    outs = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "b")  # same time, new scene: no error
    assert [o.status for o in outs] == ["new"] and len(tr.tracks) == 1
