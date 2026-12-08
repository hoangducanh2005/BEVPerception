"""Checkpoint-3 Phase 7: Mahalanobis gating, velocity consistency and lost-track stage."""

import numpy as np
import pytest

from bevdrive.tracking.kalman import ConstantVelocityKalman, mahalanobis_sq
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig, chi2_gate

from test_mot_baseline_correctness import EMPTY, ped, pose


def tracker(**kw) -> KFTracker:
    base = dict(fix_predict_dt=True, fix_coast_geometry=True)
    base.update(kw)
    return KFTracker(KFTrackerConfig(**base))


def test_mahalanobis_matches_closed_form() -> None:
    s = np.array([[2.0, 0.3], [0.3, 0.5]])
    y = np.array([[1.0, -0.4], [0.0, 0.0], [-2.0, 1.0]])
    expected = np.einsum("ni,ij,nj->n", y, np.linalg.inv(s), y)
    np.testing.assert_allclose(mahalanobis_sq(y, s), expected)


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.diag([1.0, -1.0]), np.diag([1.0, 1e-14]), np.full((2, 2), np.nan)])
def test_mahalanobis_rejects_degenerate_covariance(bad: np.ndarray) -> None:
    assert np.all(np.isinf(mahalanobis_sq(np.ones((3, 2)), bad)))


def test_chi2_gates() -> None:
    assert chi2_gate(0.99, 2) == pytest.approx(9.2103, abs=1e-3)
    assert chi2_gate(0.99, 4) == pytest.approx(13.2767, abs=1e-3)


def test_uncertainty_grows_gate_for_coasted_track() -> None:
    kf = ConstantVelocityKalman(np.zeros(2), position_var=0.25)
    tight = kf.position_innovation_cov(0.5)
    for _ in range(3):
        kf.predict(0.5, process_accel_std=2.0)
    loose = kf.position_innovation_cov(0.5)
    y = np.array([[1.8, 0.0]])
    assert mahalanobis_sq(y, loose)[0] < mahalanobis_sq(y, tight)[0]


def test_mahalanobis_recovers_track_beyond_fixed_gate_after_misses() -> None:
    """A track coasting 3 frames is re-associated 1.9 m away; the fixed 1.5 m pedestrian gate cannot."""

    def run(association: str) -> bool:
        tr = tracker(association=association, max_age=5)
        first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
        for t in (0.5, 1.0, 1.5):
            tr.step(EMPTY, [], [], pose(), t, "s")
        again = tr.step(ped(1.9), [0.9], ["pedestrian"], pose(), 2.0, "s")
        return first[0].track_id == again[0].track_id

    assert run("mahalanobis")
    assert not run("euclidean")


def test_velocity_consistency_prevents_crossing_swap() -> None:
    """Two pedestrians walking towards each other; position-only matching swaps them at the crossing."""

    def run(association: str) -> bool:
        tr = tracker(association=association, high_score=0.3)
        a, b = ped(-0.3, vx=1.2), ped(0.3, vx=-1.2)
        o = tr.step(np.vstack([a, b]), [0.9, 0.9], ["pedestrian"] * 2, pose(), 0.0, "s")
        id_right_mover = o[0].track_id
        # 0.5 s later the KF predicts them at +0.3 / -0.3 (crossed). The detections lag behind
        # (right-mover at -0.1, left-mover at +0.1), so each is closer to the *wrong* prediction
        # by position, while their measured velocities are unambiguous.
        dets = np.vstack([ped(-0.1, vx=1.2), ped(0.1, vx=-1.2)])
        o = tr.step(dets, [0.9, 0.9], ["pedestrian"] * 2, pose(), 0.5, "s")
        right = next(x for x in o if x.box_lidar[0] == pytest.approx(-0.1))
        return right.track_id == id_right_mover

    assert not run("mahalanobis")  # position-only swaps the two identities
    assert run("mahalanobis_vel")


def test_lost_track_stage_reactivates_and_marks_status() -> None:
    tr = tracker(association="mahalanobis", lost_track_stage=True, max_age=5)
    first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    tr.step(EMPTY, [], [], pose(), 0.5, "s")
    out = tr.step(ped(0.2), [0.9], ["pedestrian"], pose(), 1.0, "s")
    assert out[0].track_id == first[0].track_id and out[0].status == "reactivated"
    assert tr.stats["reactivations"] == 1


def test_active_track_has_priority_over_lost_track() -> None:
    tr = tracker(association="mahalanobis", lost_track_stage=True, max_age=5, report_coasted=True)
    o = tr.step(np.vstack([ped(0.0), ped(1.0)]), [0.9, 0.9], ["pedestrian"] * 2, pose(), 0.0, "s")
    id_a, id_b = o[0].track_id, o[1].track_id
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s")  # B missed -> lost
    out = tr.step(ped(0.4), [0.9], ["pedestrian"], pose(), 1.0, "s")
    matched = [x for x in out if x.status in ("matched", "reactivated")]
    assert len(matched) == 1 and matched[0].track_id == id_a  # active A keeps the detection
    assert id_b in [x.track_id for x in out if x.status == "coasted"]


def test_max_coast_report_limits_emission_not_persistence() -> None:
    tr = tracker(report_coasted=True, max_age=5, max_coast_report=2)
    first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    emitted = [len(tr.step(EMPTY, [], [], pose(), t, "s")) for t in (0.5, 1.0, 1.5, 2.0)]
    assert emitted == [1, 1, 0, 0]
    again = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 2.5, "s")
    assert again[0].track_id == first[0].track_id  # still alive internally after 4 misses


@pytest.mark.parametrize("association", ["euclidean", "mahalanobis", "mahalanobis_vel"])
def test_empty_inputs_are_safe(association: str) -> None:
    tr = tracker(association=association, lost_track_stage=True, report_coasted=True)
    assert tr.step(EMPTY, [], [], pose(), 0.0, "s") == []
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s")
    assert len(tr.step(EMPTY, [], [], pose(), 1.0, "s")) == 1


def test_unknown_association_rejected() -> None:
    with pytest.raises(ValueError):
        KFTracker(KFTrackerConfig(association="iou"))


def test_gate_cov_scale_tightens_gate_and_unit_scale_is_identity() -> None:
    """kappa < 1 shrinks the effective gating covariance; kappa = 1 reproduces the uncalibrated tracker."""

    def recovered(scale) -> bool:
        tr = tracker(association="mahalanobis", gate_prob=0.99, gate_cov_scale=scale)
        first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
        again = tr.step(ped(1.0), [0.9], ["pedestrian"], pose(), 0.5, "s")
        return first[0].track_id == again[0].track_id

    assert recovered(None)
    assert recovered({"pedestrian": (1.0, 1.0)})
    assert not recovered({"pedestrian": (0.05, 0.05)})  # 1.0 m jump is outside the calibrated gate
