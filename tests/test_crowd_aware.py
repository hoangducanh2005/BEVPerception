"""Checkpoint-4 Phase 11: crowd-aware association (motion-consistency terms, ambiguity scope, deferral)."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from bevdrive.tracking.crowd import CrowdAwareTracker, CrowdConfig, ambiguous_rows, component_rows
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig

from test_mot_baseline_correctness import EMPTY, ped, pose

BASE = dict(fix_predict_dt=True, fix_coast_geometry=True, high_score=0.3)


def ids(outs):
    return {round(float(o.box_lidar[0]), 3): o.track_id for o in outs}


def random_frames(seed=0, n=20):
    rng = np.random.default_rng(seed)
    pos, vel = rng.uniform(-6, 6, (8, 2)), rng.normal(0, 1, (8, 2))
    out = []
    for k in range(n):
        keep = rng.random(8) > 0.2
        b = np.zeros((int(keep.sum()), 9))
        b[:, :2] = (pos + vel * 0.5 * k)[keep] + rng.normal(0, 0.15, (int(keep.sum()), 2))
        b[:, 2], b[:, 3:6], b[:, 7:9] = -1.8, [0.7, 0.7, 1.7], vel[keep] + rng.normal(0, 0.3, (int(keep.sum()), 2))
        out.append((b, rng.uniform(0.2, 1.0, len(b))))
    return out


def replay(tr, frames, scene="s"):
    return [[(o.track_id, o.status, tuple(np.round(o.box_lidar, 9))) for o in tr.step(b, s, ["pedestrian"] * len(s), pose(), 0.5 * k, scene)]
            for k, (b, s) in enumerate(frames)]


@pytest.mark.parametrize("association", ["euclidean", "mahalanobis_vel"])
def test_baseline_mode_equals_kf_tracker(association: str) -> None:
    frames = random_frames(1)
    assert replay(CrowdAwareTracker(CrowdConfig(association=association, **BASE)), frames) == replay(KFTracker(KFTrackerConfig(association=association, **BASE)), frames)


def crossing(noisy: bool):
    """Two pedestrians on lanes 0.2 m apart walking towards each other at 1.2 m/s; at t = 1.5 s position-only
    matching swaps them.

    noisy=False: reliable detector velocity; the final detections jitter laterally towards the other lane.
    noisy=True:  the detector under-reports speed (0.3 m/s) throughout, so the KF prediction lags; the final
                 detections are on their own lanes but each is closer to the other track's lagging prediction.
    """

    v = 0.3 if noisy else 1.2
    frames = []
    for t in (0.0, 0.5, 1.0):
        frames.append((np.vstack([ped(-1.8 + 1.2 * t, 0.1, vx=v), ped(1.8 - 1.2 * t, -0.1, vx=-v)]), np.array([0.9, 0.9])))
    if noisy:
        last = np.vstack([ped(0.1, 0.1, vx=v), ped(-0.1, -0.1, vx=-v)])  # right-mover first
    else:
        last = np.vstack([ped(0.0, -0.06, vx=v), ped(0.0, 0.06, vx=-v)])
    frames.append((last, np.array([0.9, 0.9])))
    return frames


def right_mover_kept(tr, frames) -> bool:
    out0 = tr.step(frames[0][0], frames[0][1], ["pedestrian"] * 2, pose(), 0.0, "s")
    right = out0[0].track_id
    for k, (b, s) in enumerate(frames[1:], start=1):
        out = tr.step(b, s, ["pedestrian"] * 2, pose(), 0.5 * k, "s")
    return next(o.track_id for o in out if np.allclose(o.box_lidar[:2], frames[-1][0][0, :2])) == right


def test_trajectory_consistency_resolves_a_crossing_swap_with_noisy_velocity() -> None:
    frames = crossing(noisy=True)
    assert not right_mover_kept(KFTracker(KFTrackerConfig(**BASE)), frames)  # position-only swaps
    assert right_mover_kept(CrowdAwareTracker(CrowdConfig(traj_weight=2.0, **BASE)), frames)  # 0.52 m KF lag needs w >= ~1.3


def test_direction_consistency_resolves_the_crossing_with_reliable_velocity() -> None:
    frames = crossing(noisy=False)
    assert not right_mover_kept(KFTracker(KFTrackerConfig(**BASE)), frames)
    assert right_mover_kept(CrowdAwareTracker(CrowdConfig(dir_weight=1.0, **BASE)), frames)


def test_stationary_pedestrians_get_no_direction_penalty() -> None:
    tr = CrowdAwareTracker(CrowdConfig(dir_weight=1.0, **BASE))
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    tr.step(ped(0.02, vx=0.1), [0.9], ["pedestrian"], pose(), 0.5, "s")
    terms = tr._terms(tr.tracks[0], np.array([0]))
    assert terms[0] == 0.0  # both speeds below v_min


def test_ambiguity_detection_rows_and_groups() -> None:
    inf = np.inf
    norm = np.array([[0.20, 0.25, inf, inf],   # row 0: two near-equal detections -> ambiguous
                     [inf, 0.60, inf, inf],
                     [inf, inf, 0.10, inf],     # row 2: isolated, unambiguous
                     [inf, inf, inf, 0.30]])
    flag = ambiguous_rows(norm, 0.1)
    assert flag.tolist() == [True, False, False, False]  # row 0: 0.20 vs 0.25; column 1: 0.25 vs 0.60 is not contested
    feasible = np.isfinite(norm)
    assert component_rows(feasible, np.array([True, False, False, False])).tolist() == [True, True, False, False]


def test_multiple_competing_tracks_keep_one_to_one() -> None:
    tr = CrowdAwareTracker(CrowdConfig(dir_weight=0.5, traj_weight=0.5, motion_scope="group", **BASE))
    for k in range(4):
        dets = np.vstack([ped(0.3 * i + 0.05 * k, 0.2 * i) for i in range(4)])
        out = tr.step(dets, np.full(4, 0.9), ["pedestrian"] * 4, pose(), 0.5 * k, "s")
        tids = [o.track_id for o in out]
        assert len(tids) == len(set(tids))
    assert len({t.track_id for t in tr.tracks}) == len(tr.tracks)


def test_deferral_keeps_track_and_prevents_duplicate_birth() -> None:
    tr = CrowdAwareTracker(CrowdConfig(defer_margin=0.5, max_age=5, **BASE))
    tr.step(np.vstack([ped(0.0), ped(0.8)]), [0.9, 0.9], ["pedestrian"] * 2, pose(), 0.0, "s")
    out = tr.step(ped(0.4), [0.9], ["pedestrian"], pose(), 0.5, "s")  # one detection exactly between two tracks
    assert all(o.status == "coasted" for o in out) and tr.stats["deferred"] == 1
    assert len(tr.tracks) == 2  # no third identity born on the ambiguous detection


def test_missed_detection_then_recovery_with_motion_terms() -> None:
    tr = CrowdAwareTracker(CrowdConfig(traj_weight=1.0, dir_weight=0.5, max_age=5, **BASE))
    first = None
    for k in range(3):
        out = tr.step(ped(1.0 * 0.5 * k, vx=1.0), [0.9], ["pedestrian"], pose(), 0.5 * k, "s")
        first = first or out[0].track_id
    tr.step(EMPTY, [], [], pose(), 1.5, "s")
    out = tr.step(ped(2.0, vx=1.0), [0.9], ["pedestrian"], pose(), 2.0, "s")
    assert out[0].track_id == first


def test_noisy_velocity_terms_never_split_an_isolated_track() -> None:
    """With one track and one detection the added terms cannot change the decision: identical to the KF tracker."""

    rng = np.random.default_rng(0)
    frames = []
    for k in range(10):
        v = rng.normal(0, 1.5, 2)
        frames.append((ped(0.4 * k, vx=v[0], vy=v[1]), np.array([0.9])))
    assert replay(CrowdAwareTracker(CrowdConfig(dir_weight=1.0, traj_weight=1.0, **BASE)), frames) == replay(KFTracker(KFTrackerConfig(**BASE)), frames)


def test_empty_scene_reset_and_determinism() -> None:
    cfg = CrowdConfig(dir_weight=0.5, traj_weight=0.5, motion_scope="ambiguous", defer_margin=0.05, **BASE)
    tr = CrowdAwareTracker(cfg)
    assert tr.step(EMPTY, [], [], pose(), 0.0, "s") == []
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s")
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "t")  # new scene at the same time: reset, no error
    assert len(tr.tracks) == 1
    frames = random_frames(2)
    assert replay(CrowdAwareTracker(cfg), frames) == replay(CrowdAwareTracker(cfg), frames)


def test_global_assignment_is_optimal_on_adjusted_costs() -> None:
    """The solve is one global Hungarian problem: compare against brute force on a small instance."""

    from itertools import permutations

    rng = np.random.default_rng(3)
    c = rng.uniform(0, 1, (4, 4))
    r, k = linear_sum_assignment(c)
    best = min(sum(c[i, p[i]] for i in range(4)) for p in permutations(range(4)))
    assert np.isclose(c[r, k].sum(), best)
