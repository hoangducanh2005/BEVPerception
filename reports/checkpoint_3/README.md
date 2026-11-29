# Checkpoint 3 — Robust identity-aware 3D VRU tracking

The goal is a reliable camera–LiDAR 3D tracking pipeline for pedestrians,
bicycles and motorcycles that keeps identities through time, occlusion and
camera-view transitions. BEVFusion stays frozen and is the only source of
boxes, classes, scores and velocities.

## Progress

| Phase | Report | Status | Main finding |
|---|---|---|---|
| 6 — Baseline correctness | [phase_06_baseline_correctness.md](phase_06_baseline_correctness.md) | **PASS** | Two real bugs fixed: KF over-propagation after misses, and stale coasted z/yaw. val-23 IDS 143 → 104, VRU AMOTA 0.668 → 0.674 |
| 7 — Classical association | [phase_07_classical_association.md](phase_07_classical_association.md) | **PASS** | KF covariance is about 10× too large (NIS); calibrated velocity-aware gating + lost-track stage (C4) improves val-23 pedestrian AMOTA 0.791 → 0.809 and IDS 104 → 90, but mean VRU AMOTA 0.674 → 0.665 (bicycle / motorcycle drop) |
| 8 — Hybrid identity tracking | [phase_08_hybrid_tracking.md](phase_08_hybrid_tracking.md) | **PASS** | Frozen BEV features carry no identity information (hard-negative AUC 0.67); B-large embeddings do (0.83). Hybrid H2: val-23 IDS 90 → 76, FRAG 74 → 65, AMOTA unchanged; H3 identity-vetoed recovery is harmful |
| 9 — Robust evaluation | [phase_09_robust_evaluation.md](phase_09_robust_evaluation.md) | **PASS** | Camera handoff ID preservation is 96–97 % for all (= control); occlusion recovery 82.9 → 92.6 % from the KF fix (p = 1.5e-5); per-scene AMOTA gains not significant; B-large significantly worse |
| Final report | [final_technical_report.md](final_technical_report.md) | done | |

## Current best validated method

* **Mean VRU (pre-declared criterion): C0 = A2 = corrected Kalman/Hungarian** (checkpoint-2 A-tuned +
  `--fix-predict-dt --fix-coast-geometry`). val-23 AMOTA 0.622, VRU AMOTA 0.674, IDS 104 (official devkit).
* **Pedestrians: C4** (calibrated Mahalanobis + velocity, active / lost split with reactivation, memory 8, emit ≤ 3;
  `artifacts/checkpoint_3/phase_07/variants_final.json`). val-23 pedestrian AMOTA 0.809 (C0: 0.791), IDS 90.
* **Fewest identity errors: H2** (C4 + B-large query embeddings, w = 1). val-23 IDS 76, FRAG 65, VRU AMOTA 0.664;
  costs about 50 ms GPU per frame extra.

## Protocol

| Item | Rule |
|---|---|
| Development / selection set | train-61: 61 trainval train-split scenes, 2,423 keyframes. Inside BEVFusion's training data and B-large's. |
| Test sets | val-23: 23 val-split scenes, 914 keyframes. mini_val: 2 scenes, 81 keyframes. Never used for selection. val-23 was already used for analysis in checkpoint 2. |
| Inputs | One cached BEVFusion run, identical for every tracker variant (hashes in each report). |
| Metrics | Official nuScenes devkit (`tracking_nips_2019`). Custom diagnostics are reported separately and never mixed with devkit IDS. |
| Code | Every change is behind a config flag. Defaults reproduce checkpoint-2 outputs byte-for-byte (checked after each refactor). |

## Where things are

| What | Path |
|---|---|
| Metrics (devkit outputs, summaries) | `results/checkpoint_3/phase_0N/` |
| Tracker outputs, run scripts, logs | `artifacts/checkpoint_3/` (git-ignored) |
| Figures | `outputs/checkpoint_3/phase_0N/` (git-ignored) |
