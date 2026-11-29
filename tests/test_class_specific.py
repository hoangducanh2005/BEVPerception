"""Checkpoint-4 Phase 10: class-specific tracker (routing, global ids, equivalence with C0 / C4)."""

from collections import defaultdict

import numpy as np
import pytest

from bevdrive.tracking.class_specific import ClassSpecificConfig, ClassSpecificTracker
from bevdrive.tracking.mot_baseline import KFTracker, KFTrackerConfig

from test_mot_baseline_correctness import EMPTY, ped, pose

C0 = KFTrackerConfig(high_score=0.2, report_coasted=True, fix_predict_dt=True, fix_coast_geometry=True)
C4 = KFTrackerConfig(high_score=0.2, report_coasted=True, fix_predict_dt=True, fix_coast_geometry=True, association="mahalanobis_vel",
                     gate_prob=0.99, gate_cov_scale={"pedestrian": (0.085, 0.092)}, max_age=8, max_coast_report=3, lost_track_stage=True)
CLASSES = ("bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck")


def split_tracker() -> ClassSpecificTracker:
    return ClassSpecificTracker(ClassSpecificConfig(route={c: ("C4" if c == "pedestrian" else "C0") for c in CLASSES}, configs={"C0": C0, "C4": C4}))


def random_scene(seed: int, frames: int = 25):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-10, 10, (12, 2))
    vel = rng.normal(0, 1, (12, 2))
    cls = rng.choice(["pedestrian", "bicycle", "car", "motorcycle"], 12)
    out = []
    for k in range(frames):
        keep = rng.random(12) > 0.2
        b = np.zeros((int(keep.sum()), 9))
        b[:, :2] = (pos + vel * 0.5 * k)[keep] + rng.normal(0, 0.1, (int(keep.sum()), 2))
        b[:, 2], b[:, 3:6], b[:, 7:9] = -1.8, [0.7, 0.7, 1.7], vel[keep]
        out.append((b, rng.uniform(0.15, 1.0, len(b)), list(cls[keep]), pose(0.2 * k, 0, 0.01 * k), 0.5 * k))
    return out


def replay(tracker, frames, scene="s"):
    return [tracker.step(b, s, n, p, t, scene) for b, s, n, p, t in frames]


def by_class(outputs, cls):
    return [[(round(float(o.box_lidar[0]), 6), round(float(o.box_lidar[1]), 6), o.status, o.track_id) for o in f if o.name == cls] for f in outputs]


def same_up_to_relabel(a, b) -> bool:
    """Same boxes and statuses per frame, and a consistent bijection between the two id sets."""

    fwd, bwd = {}, {}
    for fa, fb in zip(a, b):
        if [x[:3] for x in fa] != [x[:3] for x in fb]:
            return False
        for x, y in zip(fa, fb):
            if fwd.setdefault(x[3], y[3]) != y[3] or bwd.setdefault(y[3], x[3]) != x[3]:
                return False
    return True


def test_routing_sends_each_class_to_its_configuration() -> None:
    tr = split_tracker()
    tr.step(np.vstack([ped(0.0), ped(5.0)]), [0.9, 0.9], ["pedestrian", "bicycle"], pose(), 0.0, "s")
    routed = {sub.cfg.association: [t.name for t in sub.tracks] for _, sub in tr.subs}
    assert routed == {"mahalanobis_vel": ["pedestrian"], "euclidean": ["bicycle"]}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_per_class_outputs_equal_the_reference_configurations(seed: int) -> None:
    frames = random_scene(seed)
    split = replay(split_tracker(), frames)
    ref_c4, ref_c0 = replay(KFTracker(C4), frames), replay(KFTracker(C0), frames)
    assert same_up_to_relabel(by_class(split, "pedestrian"), by_class(ref_c4, "pedestrian"))
    for cls in ("bicycle", "car", "motorcycle"):
        assert same_up_to_relabel(by_class(split, cls), by_class(ref_c0, cls))


def test_single_route_reproduces_kf_tracker_exactly() -> None:
    frames = random_scene(3)
    single = ClassSpecificTracker(ClassSpecificConfig(route={c: "C0" for c in CLASSES}, configs={"C0": C0}))
    a = [[(o.track_id, o.status, tuple(np.round(o.box_lidar, 9))) for o in f] for f in replay(single, frames)]
    b = [[(o.track_id, o.status, tuple(np.round(o.box_lidar, 9))) for o in f] for f in replay(KFTracker(C0), frames)]
    assert a == b


def test_global_ids_unique_across_classes_frames_and_scenes() -> None:
    tr = split_tracker()
    seen_by_scene = defaultdict(set)
    for scene in ("a", "b"):
        for f in replay(tr, random_scene(4, 15), scene):
            ids = [o.track_id for o in f]
            assert len(ids) == len(set(ids))  # no duplicates within a frame
            seen_by_scene[scene] |= set(ids)
    assert not seen_by_scene["a"] & seen_by_scene["b"]  # ids never reused after a scene reset


def test_scene_reset_clears_every_sub_tracker() -> None:
    tr = split_tracker()
    tr.step(np.vstack([ped(0.0), ped(5.0)]), [0.9, 0.9], ["pedestrian", "car"], pose(), 0.0, "a")
    tr.step(EMPTY, [], [], pose(), 0.0, "b")
    assert all(not sub.tracks for _, sub in tr.subs)


def test_empty_detections() -> None:
    tr = split_tracker()
    assert tr.step(EMPTY, [], [], pose(), 0.0, "s") == []
    tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.5, "s")
    assert [o.status for o in tr.step(EMPTY, [], [], pose(), 1.0, "s")] == ["coasted"]


def test_class_transition_starts_a_new_track_without_merging() -> None:
    tr = split_tracker()
    first = tr.step(ped(0.0), [0.9], ["pedestrian"], pose(), 0.0, "s")
    out = tr.step(ped(0.1), [0.9], ["bicycle"], pose(), 0.5, "s")
    new = [o for o in out if o.name == "bicycle"]
    old = [o for o in out if o.name == "pedestrian"]
    assert new[0].status == "new" and new[0].track_id != first[0].track_id
    assert old and old[0].status == "coasted" and old[0].track_id == first[0].track_id


def test_deterministic_replay() -> None:
    frames = random_scene(5)
    a = [[(o.track_id, tuple(np.round(o.box_lidar, 9))) for o in f] for f in replay(split_tracker(), frames)]
    b = [[(o.track_id, tuple(np.round(o.box_lidar, 9))) for o in f] for f in replay(split_tracker(), frames)]
    assert a == b


def test_unknown_route_rejected() -> None:
    with pytest.raises(ValueError):
        ClassSpecificTracker(ClassSpecificConfig(route={"pedestrian": "X"}, configs={"C0": C0}))
