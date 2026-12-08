"""Checkpoint-4 Phase 10: class-specific 3D MOT with one global track-id namespace.

Detections are routed by class to independent ``KFTracker`` (or ``HybridTracker``)
instances, each with its own configuration, e.g. C4 for pedestrians and C0 for
every other class. Because every tracker in this repository is class-aware
(cross-class pairs are infeasible, and the Hungarian problem decomposes into
per-class blocks), routing is equivalent to giving each class its own
association / lifecycle configuration.

Policies:
* One global id namespace shared by all sub-trackers, never reset (ids stay unique
  across classes and scenes; tracks are cleared at scene change by each sub-tracker).
* Class transitions: a detection is only ever associated with tracks of its own
  class. If the detector changes an object's class, the old track coasts / expires
  and a new track (new id) is born in the other class; tracks are never merged
  across classes. This is the same policy as C0 / C4.
* Output order: sub-trackers in routing order, outputs of each in its own order.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from .mot_baseline import KFTracker, KFTrackerConfig, TrackOutput


@dataclass
class ClassSpecificConfig:
    route: dict[str, str]  # class -> config name
    configs: dict[str, KFTrackerConfig] = field(default_factory=dict)


class ClassSpecificTracker:
    def __init__(self, config: ClassSpecificConfig, tracker_factory=KFTracker) -> None:
        self.cfg = config
        groups: dict[str, list[str]] = {}
        for cls, name in config.route.items():
            if name not in config.configs:
                raise ValueError(f"route {cls} -> unknown config {name!r}")
            groups.setdefault(name, []).append(cls)
        counter = itertools.count(1)
        self.subs: list[tuple[tuple[str, ...], KFTracker]] = []
        for name, classes in groups.items():
            sub = tracker_factory(replace(config.configs[name], classes=tuple(classes)))
            sub._new_id = lambda c=counter: next(c)  # shared global namespace
            self.subs.append((tuple(classes), sub))

    @property
    def stats(self) -> dict:
        merged: dict = {}
        for _, sub in self.subs:
            for k, v in sub.stats.items():
                merged[k] = merged.get(k, 0) + v
        return merged

    def step(self, boxes_lidar: np.ndarray, scores: np.ndarray, names: Sequence[str], lidar2global: np.ndarray,
             timestamp: float, scene: str, embeddings: np.ndarray | None = None) -> list[TrackOutput]:
        boxes = np.asarray(boxes_lidar, dtype=np.float64).reshape(-1, 9)
        scores = np.asarray(scores, dtype=np.float64)
        outputs: list[TrackOutput] = []
        for classes, sub in self.subs:
            idx = [i for i, n in enumerate(names) if n in classes]
            emb = None if embeddings is None else np.asarray(embeddings)[idx]
            outputs += sub.step(boxes[idx], scores[idx], [names[i] for i in idx], lidar2global, timestamp, scene, embeddings=emb)
        return outputs
