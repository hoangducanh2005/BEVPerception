# Phase 6 — Kalman baseline correctness and tracking audit

Status: **PASS**. Two real defects in Baseline A were confirmed by code
inspection, reproduced in unit tests and fixed behind configuration flags. With
both fixes on (A2), official val-23 IDS drops from 143 to 104 and VRU AMOTA rises
from 0.668 to 0.674. No lifecycle or association defect was found beyond these two.

## A. Objective

Before changing any association logic, verify that the classical tracker
(Baseline A, `src/bevdrive/tracking/mot_baseline.py`) propagates state correctly.
Three suspected issues were audited:

1. **Kalman time propagation.** `predict(timestamp - track.last_ts)` was called
   every frame, but `last_ts` is only updated on a matched observation.
2. **Coasted 3D boxes.** Unmatched tracks reported with `report_coasted` may carry
   z and yaw from an older LiDAR frame.
3. **Lifecycle and association invariants.** Double prediction, double emission,
   duplicate ids, one-to-one two-pass matching, scene resets, timestamp order.

Hypothesis: (1) and (2) are real bugs. Fixing (1) changes association after
missed frames, so it should reduce identity errors; fixing (2) only changes
reported geometry, so it should have a negligible effect on center-distance
tracking metrics.

## B. Implementation

### B.1 Verification of the suspected bugs (before any change)

`ConstantVelocityKalman.predict(dt)` (`src/bevdrive/tracking/kalman.py`)
**advances the state in place** (`x ← F(dt) x`, `P ← F P Fᵀ + Q(dt)`). Together
with `last_ts` updated only on a match, a track last observed at t₀ and missed at
t₁ < t₂ < t₃ was propagated by

    (t₁ − t₀) + (t₂ − t₀) + (t₃ − t₀)        instead of        t₃ − t₀

For 0.5 s keyframes that is 0.5 + 1.0 + 1.5 = 3.0 s for a 1.5 s gap, and 5.0 s
instead of 2.0 s when it is re-associated at the fourth frame. Both mean and
covariance are over-propagated, so the predicted position is pushed away from
the object exactly when re-association matters. **Confirmed.**

`_output(..., "coasted")` copied the stored LiDAR box, replaced x, y by
`inv(lidar2global) @ [x_kf, y_kf, 0, 1]` (global z assumed 0), and kept **z and
yaw from the LiDAR frame of the last observation**. After ego motion, yaw is off
by the ego rotation since that observation, and z by the change in LiDAR height
and pitch. **Confirmed.**

Records are time-ordered within every scene: 0 non-positive Δt over 3,337
trainval and 404 mini keyframes; Δt = 0.40–0.65 s. The legacy code would have
silently clamped a negative Δt to 1 ms.

### B.2 Changes (all behind flags; defaults reproduce checkpoint 2 byte-for-byte)

| File | Change |
|---|---|
| `src/bevdrive/tracking/mot_baseline.py` | `KFTrackerConfig.fix_predict_dt`: each track keeps `last_predict_ts` (time its KF state refers to) separately from `last_ts` (last observation, used for lifecycle); prediction uses `timestamp − last_predict_ts`, so every elapsed interval is integrated exactly once. Δt < 0 raises `ValueError`; Δt = 0 is a no-op. |
| same | `KFTrackerConfig.fix_coast_geometry`: on every match / birth the observed box's bottom-centre and heading are stored in the **global** frame (`_observe_geometry`). A coasted box is `(x_kf, y_kf, z_obs_global)` and heading transformed into the **current** LiDAR frame with the full rotation + translation (`p_lidar = Rᵀ(p_g − t)`, `yaw = atan2(Rᵀ h_g)`). Dimensions are kept; velocity is `Rᵀ v_kf` as before. The stored measurement is never mutated by output formatting. |
| `scripts/cp2_track_baseline.py` | `--fix-predict-dt`, `--fix-coast-geometry`; runtime.json now also records median latency and tracker counters. |
| `tests/test_mot_baseline_correctness.py` | 22 new unit tests (below). |
| `scripts/cp3_kf_bug_impact.py`, `scripts/cp3_plot_phase06.py`, `scripts/cp3_plot_kf_case.py` | Real-data impact measurement and figures. |

The Phase-7/8 association options and identity hooks added later to the same
file are also off by default. After every refactor, A0 and A2 were re-run and
compared byte-for-byte with the outputs in this report.

### B.3 Lifecycle and association audit (6.3), no defect found

| Item | Finding |
|---|---|
| Prediction count | Every live track is predicted exactly once per frame, before association; new tracks are created after prediction. Test `test_matched_track_predicted_once_per_frame`. |
| Emission | A track is emitted at most once per frame: matched (misses = 0), new, or coasted (misses > 0, only with `report_coasted`). Tests on random scenes assert unique ids per frame for legacy and fixed modes. |
| Two-pass Hungarian | Pass 1 = detections ≥ `high_score`, pass 2 = remaining tracks × detections in [`det_score_min`, `high_score`). Pools are disjoint, matched tracks leave the candidate list, `linear_sum_assignment` is one-to-one, and infeasible pairs (1e6) are dropped. Test `test_two_pass_matching_is_one_to_one`. |
| Class awareness | Cross-class pairs are infeasible, so a matched track never changes class. |
| `max_age` / `misses` | A track survives `max_age` missed frames. It may still be re-associated on the frame where `misses = max_age + 1`, and is deleted at the end of that frame if unmatched. This is consistent with "coast for max_age frames"; not a bug. |
| `min_hits` | 1 in A / A-tuned, so tracks are confirmed at birth (no tentative state). |
| Scene reset | Tracks are cleared when `scene_token` changes; ids stay globally unique. Test `test_scene_change_resets_tracks`. |
| Detector velocity | Rotated LiDAR → global (rotation only), used as a KF measurement (σ = 1 m/s) and as the birth velocity. Correct. |

So **A3 = A2**: there was no further independently verified lifecycle fix to
add, and A3 is not reported as a separate variant.

### B.4 Unit tests (`tests/test_mot_baseline_correctness.py`, 22 tests)

* **6.1 KF time propagation:**
  * elapsed time integrated once for v ∈ {0, 0.8, 1.4, −2.0} m/s;
  * the legacy code reproduces 3.0 s for a 1.5 s gap (documents the bug);
  * irregular timestamps 0 / 0.3 / 1.1 / 1.15 s;
  * the covariance equals a reference filter predicted 3 × 0.5 s;
  * missed frames followed by recovery keep the id only with the fix (legacy predicts 4.2 m, outside the 1.5 m gate);
  * a non-monotonic timestamp raises; a duplicate timestamp does not move the state.
* **6.2 coasted geometry:**
  * ego translation;
  * ego yaw rotation (position, yaw = 0.3 − π/2, dimensions);
  * the legacy yaw is stale under rotation (documents the bug);
  * a stationary pedestrian while the ego moves and turns over 3 missed frames (round trip back to global within 1e-9 m);
  * a moving pedestrian while the ego rotates (position and velocity);
  * a match after coasting returns the detection box and the stored box is not mutated.
* **6.3:** one-to-one two-pass matching; unique ids and single-use detections on a 30-frame random scene (legacy and fixed); scene reset.

`PYTHONPATH=src python -m pytest -q tests` passed in full at the end of this
phase (47 tests at that point; 25 from checkpoint 2).

## C. Experiments

| Item | Value |
|---|---|
| Detector | Frozen BEVFusion, `bevfusion_demo_mmdet3d.pth` (sha256 prefix `bce1028e7baccad9`). The same cached detections for every variant: trainval `detections.pkl` (sha256 `64305f472dbdf883`), mini `detections.pkl` (`0ea50db23b666d27`). Records: trainval `81e152385dc1852d`, mini `57ad9654a7d6e0f7`. |
| Splits | **val-23**: 23 trainval val-split scenes, 914 keyframes (held-out test). **mini_val**: scene-0103, scene-0916, 81 keyframes. **train-61**: the 61 trainval train-split scenes on disk, 2,423 keyframes; development set, and inside BEVFusion's training data. |
| Variants | **A0** = checkpoint-2 A-tuned, untouched (`--high-score 0.2 --report-coasted`, max_age 3, min_hits 1, per-class Euclidean gates, detector velocity). **A1** = A0 + `--fix-predict-dt`. **A2** = A1 + `--fix-coast-geometry`. Supplementary: Adef0 / Adef1 = checkpoint-2 A default (`high_score` 0.3, no coasted output) without / with both fixes. No threshold was changed. |
| Reproducibility check | A0 `submission_track.json` is **byte-identical** to checkpoint-2 `A_tuned_val23` and `A_tuned_on_train` (mini_val). |
| Evaluation | Official nuScenes devkit `tracking_nips_2019` (env `uniad2.0`). Slim metadata for val-23 (`v1.0-val23-trainval`) and for train-61 (`v1.0-train61-trainval`, built in this phase with `scripts/cp2_make_slim_nuscenes.py`; same verbatim-row method). |
| Diagnostics | `scripts/cp3_kf_bug_impact.py`, plus the checkpoint-2 custom failure analysis `scripts/cp2_failure_analysis.py` (score ≥ 0.3, 2 m, VRU GT with ≥ 1 point within 40 m; **not devkit IDS**). |

Commands: `artifacts/checkpoint_3/phase_06/run_phase06.sh` runs all variants
and evaluations. Then:

```bash
python scripts/cp3_kf_bug_impact.py --a0 artifacts/checkpoint_3/phase_06/A0_val23 --a1 ..._A1_val23 --a2 ..._A2_val23 \
    --records artifacts/checkpoint_2/phase_01/trainval_partial/records.pkl --out-json results/checkpoint_3/phase_06/bug_impact_val23.json
python scripts/cp2_failure_analysis.py --tracks artifacts/checkpoint_3/phase_06/A2_val23/tracks.pkl --records <trainval records> \
    --scenes <val-23> --out-json results/checkpoint_3/phase_06/failures_A2_val23.json
PYTHONPATH=src python -m pytest -q tests
```

## D. Quantitative results

### D.1 Official devkit tracking metrics

IDS and FRAG are devkit counts at each class's best-MOTA threshold. "VRU" is
the mean of the pedestrian, bicycle and motorcycle AMOTA.

| Split | Variant | AMOTA (7 cls) | **VRU AMOTA** | Ped AMOTA (IDS / FRAG) | Bicycle AMOTA | Moto AMOTA | AMOTP ↓ | Recall | IDS ↓ | FRAG ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **val-23** | A0 | 0.6191 | 0.6677 | **0.7929** (80 / 44) | 0.5671 | 0.6432 | 0.5838 | 0.8171 | 143 | 88 |
| | A1 | 0.6216 | 0.6738 | 0.7906 (57 / 37) | 0.5671 | **0.6637** | **0.5768** | **0.8199** | 105 | 70 |
| | **A2** | **0.6218** | **0.6742** | 0.7905 (**56 / 36**) | **0.5683** | **0.6637** | **0.5768** | **0.8199** | **104** | **69** |
| **mini_val** | A0 | 0.7819 | 0.7264 | 0.8623 (6 / 0) | 0.5499 | 0.7669 | 0.5251 | **0.8053** | 28 | 30 |
| | A1 | **0.7822** | **0.7271** | **0.8645** (3 / 0) | 0.5499 | 0.7669 | **0.5213** | 0.8026 | **25** | 30 |
| | A2 | **0.7822** | **0.7271** | **0.8645** (3 / 0) | 0.5499 | 0.7669 | **0.5213** | 0.8026 | **25** | 30 |
| **train-61** (dev) | A0 | 0.8697 | 0.8424 | 0.8530 (124 / 87) | 0.7953 | 0.8789 | 0.3868 | 0.9044 | 297 | **231** |
| | A1 | **0.8704** | **0.8439** | **0.8546** (89 / 72) | 0.7953 | **0.8818** | 0.3855 | **0.9105** | **279** | 252 |
| | A2 | **0.8704** | 0.8438 | 0.8545 (89 / 72) | 0.7953 | **0.8818** | **0.3854** | **0.9105** | **279** | 252 |

Per-class metrics: `results/checkpoint_3/phase_06/<variant>_<split>_track/`.

### D.2 Real-data size of the time-propagation error (`bug_impact_<split>.json`)

Measured on the fixed run A1. At every prediction of a track that has already
been missed for m ≥ 1 frames, the legacy position error is
|v|·Σⱼ₌₁..ₘ(tⱼ − t_obs) (the constant-velocity model keeps v fixed while unobserved).

| Split | Class | Predictions after ≥ 1 miss (of which re-associations) | Median error | p90 | Max | Beyond the class gate |
|---|---|---:|---:|---:|---:|---:|
| val-23 | pedestrian (gate 1.5 m) | 1,521 (393) | 0.56 m | 1.89 m | 4.79 m | **21.5 %** |
| val-23 | bicycle (3 m) | 98 (28) | 0.06 m | 3.14 m | 20.6 m | 11.2 % |
| val-23 | motorcycle (4 m) | 54 (8) | 0.04 m | 3.09 m | 23.1 m | 9.3 % |
| train-61 | pedestrian | 3,266 (898) | 0.47 m | 1.78 m | 4.97 m | 16.7 % |
| mini_val | pedestrian | 285 (55) | 0.40 m | 1.89 m | 2.86 m | 16.1 % |

![KF time-step error, val-23](../../outputs/checkpoint_3/phase_06/kf_dt_bug_impact_val23.png)

`outputs/checkpoint_3/phase_06/kf_dt_bug_impact_val23.png`. The error histogram
has two modes: about 0.6 m after one miss and about 1.8 m after two misses. The
second is beyond the pedestrian gate.

Identity consequences:

* **val-23**, distinct track ids: 1,572 → 1,495 (−4.9 %).
* **val-23**, pedestrian tracks recovered with the same id after a 2-frame gap: 67 → 108; after a 3-frame gap: 11 → 41.
* **train-61**, distinct track ids: 3,283 → 3,161.
* **train-61**, pedestrian recoveries after a 2-frame gap: 133 → 197; after a 3-frame gap: 50 → 114.

### D.3 Coasted-box geometry, A1 vs A2

A1 and A2 associate identically; the flag changes output formatting only.

| Split | Class | Coasted boxes | xy difference median / max | z difference median / p90 / max | yaw difference median / p90 / max |
|---|---|---:|---:|---:|---:|
| val-23 | pedestrian | 2,022 | 0.011 / 0.244 m | 0.18 / 0.62 / 3.86 m | 0.5° / 6.3° / 34.9° |
| val-23 | bicycle | 129 | 0.009 / 0.039 m | 0.20 / 0.56 / 1.60 m | 0.6° / 3.7° / 34.1° |
| val-23 | motorcycle | 74 | 0.008 / 0.065 m | 0.39 / 0.94 / 1.50 m | 0.4° / 3.5° / 5.9° |
| train-61 | pedestrian | 4,303 | 0.014 / 0.380 m | 0.15 / 0.63 / 3.60 m | 0.5° / 7.2° / 44.8° |

### D.4 Custom diagnostic (cp2_failure_analysis, score ≥ 0.3; **not devkit IDS**)

| val-23 pedestrians (5,145 GT) | A0 | A1 | A2 |
|---|---:|---:|---:|
| TP | 4,029 | 4,029 | 4,029 |
| Consecutive-frame ID switches | 183 | 183 | 183 |
| Re-ID failures after a gap | 124 | **100** | **100** |
| Fragmentations | 263 | 263 | 263 |
| False positives | 681 | 685 | 685 |

At score ≥ 0.3 most coasted outputs (score × 0.5^misses) are invisible to this
diagnostic. It therefore isolates the association effect: the fix removes 24 of
124 pedestrian re-ID failures (−19 %) and changes nothing else.

### D.5 Representative case

`outputs/checkpoint_3/phase_06/kf_case_scene-0016_f10.png` (scene-0016 is a
dense pedestrian group). The GT pedestrian (black path) carries A0 id 136 for
frames 5–9 and id 141 from frame 10, after A0's coasted neighbours (hollow
markers) were over-extrapolated. A1 keeps one id (133) for frames 5–11. Of
A0's 126 val-23 pedestrian re-ID failures, 20 events (scene, frame) disappear
in A1; scene-0101 (5), scene-0016 (4) and scene-0095 (3) have the most.

### D.6 Latency

The tracker runs on the CPU at 1.9–2.7 ms per frame mean on val-23 and train-61
for all three variants. The fixes add no measurable cost; the 8–68 ms maxima
are first-frame / import effects.

## E. Analysis

* **Real bugs?** Yes, both.
  * The time-propagation bug moved a re-associating pedestrian by more than
    its own gate in about a fifth of all post-miss predictions on val-23.
  * The coasted geometry bug produced stale yaw (up to 35–45°) and z (up to
    about 4 m).
* **What improved.**
  * Association after misses:
    * val-23 devkit IDS −27 % (143 → 104), FRAG −22 % (88 → 69);
    * custom re-ID-after-gap failures −19 %;
    * VRU AMOTA +0.0065, motorcycle +0.021;
    * AMOTP improves on all three splits;
    * recall improves on val-23 and train-61.
  * On train-61, devkit IDS falls by 18 but FRAG rises by 21. More tracks now
    survive a gap; a track that is later lost again counts as a new
    fragmentation rather than as a fresh id.
* **What got worse.** val-23 pedestrian AMOTA −0.0023 (0.7929 → 0.7905) and 4
  more false positives in the diagnostic.
  * A plausible but **unverified** explanation: more tracks now survive a gap,
    and some of the extra coasted / recovered outputs land where no GT
    pedestrian is annotated.
  * This difference is far below the 0.01–0.02 level considered noise in
    checkpoint 2 (single detector run, 23 scenes).
  * Pedestrian AMOTA rises on mini_val (+0.0022) and train-61 (+0.0016).
* **Geometry fix (A2 vs A1).** Effect within noise (VRU +0.0004, IDS −1) as
  expected: nuScenes tracking metrics are 2-D centre-distance based. The fix
  can only matter through the devkit's 3-D bike-rack filter for bicycles and
  motorcycles (bicycle +0.0012 on val-23). It is kept because the reported 3-D
  state is now correct, not because it improves AMOTA.
* **Supported claims.** The defects existed (code inspection plus unit tests).
  Fixing the time propagation measurably reduces identity errors on held-out
  data (devkit IDS and FRAG, custom re-ID failures, recoveries).
* **Not established.** A pedestrian-AMOTA change of this size; any statistical
  significance (single run, no per-scene bootstrap in this phase).

## F. Ablation

| Contribution | Evidence (val-23, devkit) |
|---|---|
| KF time fix (A0 → A1) | VRU AMOTA +0.0061, IDS 143 → 105, FRAG 88 → 70, AMOTP −0.007 |
| Coasted geometry fix (A1 → A2) | VRU AMOTA +0.0004, IDS 105 → 104, FRAG 70 → 69; identical association by construction |
| Lifecycle fixes (A3) | none found; A3 = A2 |

Supplementary: the checkpoint-2 *default* A (`high_score` 0.3, no coasted
output), without (Adef0) and with (Adef1) both fixes (devkit;
`results/checkpoint_3/phase_06/Adef*_track`):

| Split | Variant | AMOTA | VRU AMOTA | Ped AMOTA (IDS) | Bicycle | Moto | IDS | FRAG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val-23 | Adef0 | **0.5892** | **0.6260** | **0.7524** (67) | **0.5193** | 0.6063 | 123 | 103 |
| val-23 | Adef1 | 0.5879 | 0.6241 | 0.7475 (**52**) | 0.5184 | 0.6063 | **101** | **81** |
| mini_val | Adef0 | 0.7413 | 0.6760 | 0.8561 (4) | 0.4750 | 0.6969 | **26** | **26** |
| mini_val | Adef1 | **0.7450** | **0.6832** | **0.8777** (5) | 0.4750 | 0.6969 | 27 | 28 |
| train-61 | Adef0 | 0.8367 | 0.8052 | 0.8132 (117) | 0.7352 | 0.8670 | 324 | 304 |
| train-61 | Adef1 | **0.8434** | **0.8126** | **0.8350** (**82**) | 0.7352 | **0.8676** | **269** | **256** |

Without coasted output the fix again cuts identity errors (val-23 IDS −18 %,
FRAG −21 %; train-61 IDS −17 %). The AMOTA effect is mixed: +0.007 VRU on
mini_val and train-61, −0.002 on val-23. So the identity benefit is robust
across configurations, while the small AMOTA changes are within noise.

## G. Limitations

* One detector run, and no confidence intervals in this phase. val-23 has 23
  scenes and was already used for analysis in checkpoint 2. Its numbers are
  reported for completeness; nothing was selected on them.
* train-61 is inside BEVFusion's training split. Detections there are stronger
  (VRU AMOTA about 0.84 vs 0.67), so absolute numbers do not transfer.
* The custom diagnostic uses a fixed score threshold (0.3) and does not see
  low-score coasted outputs.
* The z-difference statistics mix ego-height / pitch change with
  annotation-height variation of the last observed box; they quantify the
  inconsistency of the legacy output, not an AMOTA effect.

## H. Recommendation

* **KEEP** both fixes (`fix_predict_dt`, `fix_coast_geometry`). A2 is the
  corrected baseline (C0) for Phase 7.
* The hypothesis is supported: the issues were real, and the time fix measurably
  reduces identity errors. The geometry fix is a correctness fix with no
  measurable AMOTA effect, as predicted.
* Next (Phase 7): uncertainty-aware gating, velocity consistency and lifecycle,
  selected on train-61, starting from A2.

## I. Status

**PASS**
