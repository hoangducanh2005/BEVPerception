# Phase 9 — Cross-camera tracking and robust evaluation

Status: **PASS**.

* **Camera transitions are not a failure mode** of the unified 3D trackers:
  global-ID preservation across a verified camera handoff is 96–97 %, the same
  as the single-camera control.
* **Occlusion is the failure mode.** The Phase-6 Kalman fix raises ID
  preservation across same-camera occlusions from 82.9 % to 92.6 % (paired
  McNemar p = 1.5·10⁻⁵).
* No method improves pooled VRU AMOTA over the corrected baseline C0 by a
  statistically supported margin.
* B-large is significantly worse than every Kalman-based method.

## A. Objective

Evaluate the original project goal, multi-view identity consistency, and the
reliability of the finalised methods under difficult conditions: camera
transitions, occlusion and dense pedestrians. Use official metrics, per-scene
uncertainty, and event-level diagnostics with explicit denominators.

## B. Implementation

| File | Content |
|---|---|
| `scripts/cp3_handoff_benchmark.py` | Event-level benchmark (below). |
| `scripts/cp3_handoff_stats.py` | Scene-cluster bootstrap 95 % intervals of preservation rates; paired McNemar tests on events tracked at both ends by both methods. |
| `scripts/cp3_per_scene_eval.py` | Official devkit per scene (pedestrian class); paired scene-level differences, bootstrap CI, sign test. Scenes without evaluable GT are recorded, not dropped silently. |
| `scripts/cp3_idsw_mechanisms.py` | Origin of each identity change (Phase 7). |
| `scripts/cp3_plot_handoff.py` | Figure. |
| `scripts/cp2_eval_nuscenes.py` | Summary over evaluated classes only (needed for single-class per-scene evaluation; multi-class output unchanged). |

**Handoff benchmark design.** A 3-D box projecting into an image does not
prove the object is visible, so camera evidence requires both:

* the box centre projects in front of the camera (depth > 0.5 m) inside the image; and
* ≥ 1 **LiDAR return inside the GT box** projects into that image.

Since LiDAR sits on the roof close to the cameras, this is a line-of-sight proxy.

A keyframe counts as *visible* for an instance when some camera has evidence
and the nuScenes visibility level is ≥ 2 (≥ 40 %). Events between visible
keyframes t and t+k of one GT instance, with C_t the cameras with evidence:

| Event | Definition |
|---|---|
| single camera (control) | k = 1, C_t = C_t+1, one camera |
| camera overlap | k = 1, ≥ 2 cameras at an end, or a camera added / dropped |
| **verified camera handoff** | k = 1, the object left ≥ 1 camera **and** entered another |
| handoff with an occlusion gap | k = 2..5, every intermediate keyframe annotated but not visible; C_t and C_t+k disjoint |
| occlusion without a camera change | as above, but C_t and C_t+k share a camera |

Outcome per event and method: tracker outputs with score ≥ 0.3 are matched
one-to-one to GT (same class, ≤ 2 m) at both ends.

* id_preserved / id_switch if matched at both ends;
* otherwise no-track (before / after / both).

Rates use only events tracked at both ends, so the denominators are always
stated. The trackers keep one *global* ID in a unified 3-D frame; no per-camera
IDs are invented. GT identity labels events only.

## C. Experiments

* **Test set.** val-23 (23 val-split scenes, 914 keyframes); mini_val (2 scenes,
  81 keyframes) for the official metrics.
* **Disclosure.** val-23 was used extensively for *analysis* in checkpoint 2
  and in Phases 6–8 (never for selection). The results below are not a
  pristine, unbiased estimate of generalisation.
* **Methods compared.** All use the same frozen BEVFusion detections except
  B-large, whose decoder re-scores them.

| Method | Definition |
|---|---|
| A-tuned (A0) | Checkpoint-2 Kalman / Hungarian |
| C0 | Phase-6 corrected Kalman / Hungarian |
| C4 | Phase-7 best train-selected classical |
| H2 | Phase-8 selected hybrid (C4 + B-large identity embeddings) |
| B-large | Checkpoint-2 TrackFormer trained on 69 scenes |

* **Handoff benchmark coverage.** 489 GT VRU instances with ≥ 1 visible
  keyframe. Events: 2,968 single-camera, 638 overlap, 229 verified handoff,
  81 handoff after a gap, 319 occlusion.
* **Commands.** `scripts/cp3_handoff_benchmark.py --tracks <5 tracks.pkl> --labels A_tuned C0_corrected C4_classical H2_hybrid B_large`;
  `scripts/cp3_handoff_stats.py`; `scripts/cp3_per_scene_eval.py --reference A0_Atuned --workers 4`.
* **Repeated runs.** Learned components were not retrained, so there are no
  multi-seed runs; the uncertainty below is over scenes and events.

## D. Quantitative results

### D.1 Independent evaluation (official nuScenes devkit, all classes)

| Split | Method | AMOTA | **VRU AMOTA** | Ped | Bicycle | Moto | AMOTP ↓ | Recall | IDS ↓ | FRAG ↓ | VRU IDS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **val-23** | A-tuned (A0) | 0.619 | 0.668 | 0.793 | 0.567 | 0.643 | 0.584 | 0.817 | 143 | 88 | 80 |
| | **C0 corrected KF** | **0.622** | **0.674** | 0.791 | **0.568** | **0.664** | 0.577 | **0.820** | 104 | 69 | 56 |
| | C4 best classical | 0.617 | 0.665 | **0.809** | 0.560 | 0.625 | 0.562 | **0.820** | 90 | 74 | 52 |
| | H2 hybrid | 0.617 | 0.664 | 0.807 | 0.560 | 0.625 | **0.561** | 0.817 | **76** | **65** | **38** |
| | B-large | 0.584 | 0.612 | 0.670 | 0.548 | 0.618 | 0.867 | 0.656 | 146 | 117 | 121 |
| **mini_val** | A-tuned (A0) | 0.782 | 0.726 | 0.862 | **0.550** | 0.767 | 0.525 | **0.805** | 28 | 30 | 8 |
| | C0 corrected KF | 0.782 | 0.727 | **0.864** | **0.550** | 0.767 | 0.521 | 0.803 | 25 | 30 | 5 |
| | C4 best classical | **0.785** | **0.731** | 0.850 | 0.546 | **0.796** | **0.503** | 0.804 | 32 | 33 | 3 |
| | H2 hybrid | 0.784 | 0.729 | 0.845 | 0.546 | **0.796** | **0.503** | 0.796 | 31 | 33 | **2** |
| | B-large | 0.697 | 0.559 | 0.722 | 0.408 | 0.548 | 0.719 | 0.733 | **14** | **11** | 9 |

HOTA / AssA / IDF1: N/A. The devkit version in use (`tracking_nips_2019`)
does not compute them, and no validated implementation was added.

### D.2 Per-scene pedestrian AMOTA (official devkit per scene, val-23, paired vs A-tuned)

| Method | Scenes | Mean ΔAMOTA [95 % bootstrap CI] | Better / worse / tied | Sign test p | Δ pedestrian IDS (sum over scenes) |
|---|---:|---:|---:|---:|---:|
| C0 corrected | 20 | +0.005 [−0.003, +0.014] | 6 / 7 / 7 | 1.00 | −22 |
| C4 best classical | 20 | +0.005 [−0.003, +0.014] | 8 / 7 / 5 | 1.00 | −33 |
| H2 hybrid | 20 | +0.006 [−0.003, +0.016] | 7 / 9 / 4 | 0.80 | −35 |
| B-large | 20 | **−0.080 [−0.114, −0.043]** | 4 / 16 / 0 | **0.012** | +11 |

scene-0013, 0014 and 0015 have no evaluable pedestrian GT after the devkit
filters (recorded in `per_scene/pedestrian/*/scene-001{3,4,5}/failed.txt`).
`results/checkpoint_3/phase_09/per_scene/per_scene_pedestrian.json` holds
every per-scene value.

### D.3 Cross-camera handoff and occlusion (val-23, all VRU; rate = id preserved / tracked at both ends)

| Event | A-tuned | C0 corrected | C4 classical | H2 hybrid | B-large |
|---|---:|---:|---:|---:|---:|
| single camera, control (n ≈ 2,188) | 96.2 % [94.1, 98.5] | 96.2 % [94.2, 98.3] | 96.0 % [93.8, 98.2] | 96.1 % [94.1, 98.2] | 94.5 % [93.5, 95.8] (n = 2,268) |
| camera overlap (n = 477) | 97.9 % [95.7, 99.7] | 97.9 % [95.4, 100] | 98.3 % [96.7, 99.7] | 98.3 % [96.7, 99.6] | 94.3 % [90.6, 97.3] (n = 494) |
| **verified camera handoff** (n = 199) | 96.5 % [92.7, 100] | 96.5 % [92.6, 100] | 96.0 % [93.1, 98.7] | 96.5 % [93.4, 99.0] | 97.4 % [95.2, 99.4] (n = 195) |
| handoff after an occlusion gap (n = 60) | 86.7 % [75.7, 92.3] | 93.3 % [85.4, 98.4] | 91.7 % [83.3, 97.0] | **95.0 %** [90.0, 100] | 85.5 % [75.0, 95.8] (n = 55) |
| occlusion, same camera (n = 175) | 82.9 % [76.1, 90.5] | **92.6 %** [86.2, 98.7] | 90.2 % [83.1, 97.4] | 90.2 % [85.1, 96.8] | 84.0 % [76.7, 91.0] (n = 206) |

Pedestrian-only rates are in `handoff_val23_stats.md` and differ by ≤ 2.2
points. Figure: `outputs/checkpoint_3/phase_09/handoff_occlusion_val23.png`.

Paired tests (events tracked at both ends by both methods; discordant events
listed as first method only vs second method only):

| Comparison | Event | n | Discordant | McNemar p |
|---|---|---:|---:|---:|
| A-tuned vs **C0** | occlusion | 175 | 0 vs **17** | **1.5·10⁻⁵** |
| A-tuned vs C0 | handoff after a gap | 60 | 1 vs 5 | 0.22 |
| C0 vs C4 | occlusion | 174 | 6 vs 1 | 0.13 |
| C4 vs H2 | handoff after a gap | 60 | 0 vs 2 | 0.50 |
| C4 vs H2 | occlusion | 174 | 2 vs 2 | 1.00 |
| C0 vs B-large | verified handoff | 177 | 2 vs 3 | 1.00 |
| C0 vs B-large | occlusion | 140 | **22** vs 8 | **0.016** |
| C0 vs B-large | overlap | 418 | **18** vs 2 | **4·10⁻⁴** |
| C0 vs B-large | single camera | 1,879 | **92** vs 57 | **0.005** |

Lost-track duration: events were capped at a 5-keyframe (2.5 s) gap. C4's
reactivations on val-23 spanned 2–9 keyframes (Phase 7, D.5).

### D.4 Dense pedestrians and occlusion: where identity errors come from (val-23 pedestrians; custom diagnostics, score ≥ 0.3)

| Method | Identity changes | Neighbour swap | Dense proximity (< 1 m) | Tracker loss while detected | Detector miss over the gap | Outside gate (jump) | Other | Misses occluded / visible | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-tuned | 307 | 67 | 84 | 94 | 30 | 9 | 23 | 946 / 170 | 681 |
| C0 | 283 | 65 | 86 | 85 | 15 | 9 | 23 | 946 / 170 | 685 |
| C4 | 277 | 66 | 83 | 78 | 16 | 9 | 25 | 948 / 170 | 683 |
| H2 | 277 | **63** | 84 | 79 | **13** | 9 | 29 | 950 / 170 | 682 |
| B-large | 384 | 102 | **76** | 98 | 57 | **6** | 45 | **793** / 287 | 1,408 |

Dense scenes 0016–0018 contain about 70 % of the identity changes of every
Kalman-based method (190–213 of 277–307; Phases 7–8).

* Visual: `outputs/checkpoint_3/phase_07/render_A2_scene-0017/` (a crowd at a
  crosswalk) and `outputs/checkpoint_3/phase_06/kf_case_scene-0016_f10.png`.
* Event logs: the `events` lists in `handoff_val23.json` and
  `idsw_mechanisms_*.json` (scene, instance, frames, cameras, ids, outcome).

Bicycles and motorcycles:

* Identity changes are rare for all Kalman methods (≤ 4 bicycle, ≤ 3 motorcycle on val-23).
* AMOTA differences come from detection operating points and gating, not
  identity: motorcycle has 110 GT and moves by up to 0.04 between methods.
* B-large has more bicycle TPs (321 vs 258) but 2.4× the FPs (94 vs 39).

### D.5 Latency and memory (RTX 4050 Laptop, fp32, batch 1)

| Stage | A-tuned / C0 | C4 | H2 | B-large |
|---|---:|---:|---:|---:|
| Disk I/O + pre-processing | 185 ms | 185 ms | 185 ms | 206 ms |
| BEVFusion | 425 ms | 425 ms | 425 ms | 424 ms |
| Temporal BEV | — | — | 12 ms | 12 ms |
| Identity features | — | — | 38 ms (B-large decoder, detection-only) | — |
| Tracker | 2 ms (CPU) | 4.7 ms (CPU) | 5.9 ms (CPU) | 31 ms (GPU) |
| **End-to-end** | **≈ 615 ms (1.6 FPS)** | ≈ 618 ms | ≈ 670 ms (1.5 FPS) | 673 ms (1.5 FPS) |
| Peak GPU memory | 2.55 GB | 2.55 GB | ≈ 3.2 GB (+0.65 GB) | 2.58 GB |

Sources:

* BEVFusion, pre-processing and the A / B rows: live end-to-end runs of
  checkpoint 2 (`artifacts/checkpoint_2/phase_05/online_{A,B}/runtime.json`).
* Tracker and identity costs: `runtime.json` of the Phase 7–8 runs.
* The C4 and H2 end-to-end figures are the sum of the measured stages, not a
  separate live run.

## E. Analysis: answers to the acceptance questions

1. **Best reliable VRU tracking.**
   * By the pre-declared official metric (mean VRU AMOTA, val-23), the
     corrected Kalman tracker C0 is best (0.674).
   * For pedestrians, C4 / H2 are best (0.809 / 0.807).
   * H2 has the fewest identity errors (devkit IDS 76).
   * None of these differences is significant per scene. All Kalman-based
     methods are significantly better than B-large.
2. **Does the hybrid beat the classical baseline?**
   * Not in AMOTA: H2 0.664 vs C0 0.674 VRU, and vs its own motion base C4
     0.665.
   * It does in identity errors: devkit IDS 76 vs 90 (C4) and 104 (C0).
3. **Fewer pedestrian ID switches?**
   * Devkit pedestrian IDS: 80 (A-tuned) → 56 (C0) → 49 (C4) → 35 (H2).
   * In the score ≥ 0.3 diagnostic, consecutive switches do not drop
     (183–185), while identity-change events fall 307 → 277.
   * The reduction is real in the official metric but concentrated in
     low-confidence track segments.
4. **Better occlusion recovery?**
   * Yes, through the Phase-6 Kalman fix: 82.9 % → 92.6 %, p = 1.5·10⁻⁵.
   * C4 and H2 do not add to it (90.2 %).
   * For handoff after an occlusion gap, H2 is highest (95.0 %), but n = 60
     and p = 0.5 vs C4, so this is **inconclusive**.
5. **Identity across camera transitions?**
   * Yes, for every method: 96–97 % on 199 verified handoffs, equal to the
     single-camera control (96 %).
   * The unified-3-D design already solves cross-camera continuity. Remaining
     losses are occlusion- and crowd-related.
6. **Does the improvement persist across scenes?**
   * Identity-error reductions are consistent (summed pedestrian IDS −22 / −33 / −35).
   * Per-scene AMOTA gains are not: mean +0.005 to +0.006, with CIs
     including 0 and a balanced better / worse split.
   * B-large's deficit is consistent (16 of 20 scenes worse).
7. **Runtime cost.**
   * Classical trackers add 2–6 ms on CPU to a 610 ms pipeline.
   * H2 adds about 50 ms GPU and 0.65 GB for its identity features.
8. **Is more TrackFormer training justified?**
   * Not on this evidence. B-large is significantly worse in AMOTA,
     per-scene, and in every event category except verified handoff (tie).
   * Its decoder degrades BEVFusion detections (Phase 5: VRU mAP 0.722 vs
     0.761).
   * Its query embeddings are the best identity feature measured here, which
     supports a dedicated, cheap identity head rather than a full TrackFormer.

Failure origins: dense-crowd association confusion is about 54 % of
pedestrian identity changes (neighbour swap + proximity); tracker loss while
detected is about 28 %.

* Detector misses over a gap are small for the Kalman methods (13–16 after
  the fix) but large for B-large (57).
* Class instability: not measured as a separate category. Matching is
  class-aware, so a class flip appears as a new identity; this is a known gap.

## F. Ablation

Component ablations are in Phases 6–8. The cumulative effect on val-23 (devkit):

| Step | VRU AMOTA | Ped AMOTA | IDS |
|---|---:|---:|---:|
| A-tuned | 0.668 | 0.793 | 143 |
| Kalman fixes → C0 | 0.674 | 0.791 | 104 |
| Calibrated velocity gating + lost-track stage → C4 | 0.665 | 0.809 | 90 |
| B-large identity embeddings → H2 | 0.664 | 0.807 | 76 |

## G. Limitations

* val-23 was already used for analysis (disclosed). It has 23 scenes: few
  motorcycles (110 GT) and 60 handoff-after-gap events. One detector run, no
  retraining seeds.
* Camera visibility relies on LiDAR line of sight and the aggregate nuScenes
  visibility level, not on image evidence or occlusion masks per camera.
* The custom diagnostics use score ≥ 0.3. The devkit IDS uses per-class
  best-MOTA thresholds; the two are reported separately and must not be mixed.
* There are no HOTA / IDF1 numbers.
* The end-to-end latencies of C4 / H2 are summed from stage measurements.

## H. Recommendation

* **Deploy default: C0** (corrected Kalman / Hungarian). It has the best mean
  VRU AMOTA, strong occlusion recovery, and 2 ms tracker cost.
* For pedestrian-centred use: C4, or H2 if 50 ms extra GPU is acceptable, for
  the fewest identity errors.
* **Next priority:** dense-crowd association and occlusion handling for
  pedestrians, with a lightweight learned identity head trained on a held-out
  split. Larger TrackFormer training or more camera-specific work is not
  supported by this evidence.

## I. Status

**PASS**
