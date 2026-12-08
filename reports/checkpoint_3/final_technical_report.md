# Checkpoint 3 — Robust identity-aware 3D VRU tracking: final technical report

*Date:* 2026-11-28. *Branch:* `checkpoint-2-vru-tracking`; all changes uncommitted.
*Hardware:* RTX 4050 Laptop (6 GB), 15 GB RAM. All numbers come from the official
nuScenes devkit or from the custom diagnostics named next to them. Nothing is
estimated.

## 1. Executive summary

* **Two real Kalman bugs fixed (Phase 6).**
  * Fixes: over-propagation of time after missed frames; stale coasted z / yaw.
  * Official val-23 result: IDS 143 → 104, VRU AMOTA 0.668 → 0.674.
  * ID preservation across same-camera occlusions: 82.9 % → 92.6 % (McNemar
    p = 1.5·10⁻⁵).
  * The corrected tracker **C0** is the best validated VRU tracker by mean
    VRU AMOTA.
* **The Kalman noise model is inconsistent (Phase 7).** The NIS of correct
  associations is 0.05 vs 2 expected. Calibrated, velocity-aware Mahalanobis
  gating plus an active / lost lifecycle (**C4**) gives the best pedestrian
  AMOTA (0.809 vs 0.791) and IDS 90. Mean VRU AMOTA is 0.665, because the
  bicycle and motorcycle drops are not offset.
* **Identity features (Phase 8).**
  * Frozen BEVFusion features do not identify objects: hard-negative AUC 0.67,
    falling to 0.54 at 2 s.
  * B-large's query embeddings do (AUC 0.83). Added to C4 as a gated
    association cost (**H2**), they cut val-23 IDS 90 → 76 and FRAG 74 → 65,
    with identical boxes and AMOTA within noise.
  * Identity-vetoed reactivation (H3) is harmful.
* **Camera handoff is not the failure mode (Phase 9).** Global-ID preservation
  across 199 verified camera handoffs is 96–97 % for every method, equal to
  the single-camera control. Occlusion and dense crowds are where identities
  are lost: about 54 % of pedestrian identity changes are neighbour swaps or
  < 1 m proximity confusions.
* **B-large is significantly worse.** It trails every Kalman-based method in
  AMOTA (−0.080 per-scene pedestrian AMOTA, 16 of 20 scenes worse) and in
  occlusion / overlap ID preservation.

## 2. Problems carried over from checkpoint 2

1. Baseline A's correctness had not been audited.
2. A was better than B-large on pedestrians, but its identity errors had not
   been analysed by mechanism.
3. B-large re-classified and re-scored BEVFusion detections, producing false
   positives and losing detection quality (VRU mAP 0.722 vs 0.761).
4. B-large's identity embeddings had never been tested in isolation.
5. Cross-camera handoff had never been evaluated.
6. The temporal BEV gave no measurable tracking gain.

## 3. Architecture

```text
6 cameras + LiDAR (keyframe + 9 sweeps)
        │
        ▼
Frozen BEVFusion (Swin-T/LSS camera BEV ⊕ sparse-voxel LiDAR BEV → SECOND/FPN, TransFusion head)
        ├── 3D boxes, class, score, velocity  ─────────────► the only detection source for every Kalman method
        └── fused BEV [512,180,180] ──► (H2 only) temporal BEV + B-large decoder, detection-only ─► 256-d embedding per proposal
                                                                                                        │
Kalman filter [x,y,vx,vy], global frame, time step fixed (C0+)                                           │
        │ predicted state + innovation covariance (gating calibrated per class, C4+)                      │
        ▼                                                                                                 ▼
Association: class-aware Hungarian, active tracks first (high → low score); cost = motion/gate (+ w·(1−cos)/2, H2)
Lost tracks: separate reactivation pass, calibrated relaxed gate (C4+)
Lifecycle: memory 8 frames, coasted output ≤ 3 frames, identity memory EMA on confident matches (H2)
        ▼
VRU 3D boxes + global track IDs + velocity (one ID per object across all cameras)
```

## 4. Phase-by-phase summary

| Phase | Report | Status | Result |
|---|---|---|---|
| 6 Baseline correctness | [phase_06_baseline_correctness.md](phase_06_baseline_correctness.md) | PASS | 2 real bugs fixed and unit-tested (22 tests); IDS −27 %, recoveries after 2–3 missed frames 78 → 149 |
| 7 Classical association | [phase_07_classical_association.md](phase_07_classical_association.md) | PASS | NIS calibration; velocity gating; active / lost lifecycle; pedestrian +0.019, mean VRU −0.009 |
| 8 Hybrid identity tracking | [phase_08_hybrid_tracking.md](phase_08_hybrid_tracking.md) | PASS | H1 no identity information; H2 −16 % IDS at equal AMOTA; H3 harmful |
| 9 Robust evaluation | [phase_09_robust_evaluation.md](phase_09_robust_evaluation.md) | PASS | Handoff 96–97 % for all; occlusion is the gap; per-scene AMOTA gains not significant |

## 5. Experimental comparison (val-23, 914 keyframes, official devkit; "handoff" = verified camera handoff, n = 199)

| Method | VRU AMOTA | Ped AMOTA | Bicycle AMOTA | Moto AMOTA | IDS | FRAG | Handoff success | Occlusion recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-tuned (checkpoint 2) | 0.668 | 0.793 | 0.567 | 0.643 | 143 | 88 | 96.5 % | 82.9 % |
| Corrected KF (C0) | **0.674** | 0.791 | **0.568** | **0.664** | 104 | 69 | 96.5 % | **92.6 %** |
| Best classical, pedestrians (C4) | 0.665 | **0.809** | 0.560 | 0.625 | 90 | 74 | 96.0 % | 90.2 % |
| Hybrid H1 (frozen BEV centre, w 0.1) | 0.665 | **0.810** | 0.560 | 0.625 | 86 | 69 | N/A | N/A |
| Hybrid H2 (B-large embeddings) | 0.664 | 0.807 | 0.560 | 0.625 | **76** | **65** | 96.5 % | 90.2 % |
| B-large (checkpoint 2) | 0.612 | 0.670 | 0.548 | 0.618 | 146 | 117 | **97.4 %** | 84.0 % |

mini_val (2 scenes) VRU AMOTA: A-tuned 0.726, C0 0.727, C4 0.731, H2 0.729,
B-large 0.559.

Handoff and occlusion rates are custom event diagnostics (Phase 9), with
95 % scene-bootstrap intervals of about ±3–8 points. H1 was not run in the
handoff benchmark.

## 6. Ablation results (val-23, devkit)

| Component | Effect |
|---|---|
| Kalman time-propagation fix | IDS 143 → 105, VRU +0.006; occlusion ID preservation +9.7 points (p = 1.5·10⁻⁵) |
| Coasted 3-D geometry fix | Correct z / yaw (errors up to 3.9 m / 35° before); no AMOTA effect, as expected for centre-distance metrics |
| Mahalanobis gating, uncalibrated | Worse than Euclidean on train-61 at all p (more swaps); not carried to test |
| Mahalanobis, calibrated (C1) | Pedestrian +0.012, VRU −0.019 (motorcycle −0.055 on 110 GT) |
| Velocity consistency (C2 vs C1) | VRU +0.004, pedestrian +0.002, IDS −2 |
| 5-frame lifecycle (C3) | IDS 93 → 65, FRAG 71 → 58, pedestrian −0.009 |
| Lost-track stage + memory 8 + emit ≤ 3 (C4 vs C2) | VRU +0.006, pedestrian +0.005; 79 % of reactivations correct |
| Frozen BEV embeddings (H1) | ≤ 0.001 AMOTA, −4 IDS; no identity information (pair test) |
| Learned query embeddings (H2) | AMOTA −0.0007; IDS −14, FRAG −9 |
| Identity-vetoed lost-track recovery (H3) | Pedestrian −0.021, IDS +29: harmful |

## 7. Failure analysis

* **Mechanisms** (val-23 pedestrians, C4; custom, score ≥ 0.3), 277 identity
  changes:
  * neighbour swaps 66 and < 1 m proximity confusions 83 (54 %);
  * tracker loss while the detector still saw the person 78 (28 %; 36 of them
    gaps ≥ 4 frames in C0);
  * detector misses 16;
  * prediction jumps outside the gate 9.
  * Three dense scenes (0016–0018) hold about 70 %.
* **Visuals.**
  * `outputs/checkpoint_3/phase_07/render_A2_scene-0017/`: a crowd at a
    crosswalk; swaps at frames 35–39.
  * `outputs/checkpoint_3/phase_06/kf_case_scene-0016_f10.png`: an ID change
    caused by legacy over-extrapolation.
  * `outputs/checkpoint_3/phase_06/kf_dt_bug_impact_val23.png`: the legacy
    error distribution.
* **Event logs.** `results/checkpoint_3/phase_09/handoff_val23.json` and
  `results/checkpoint_3/phase_0{7,8,9}/idsw_mechanisms_*.json` record
  scene / instance / frames / cameras / IDs per event.
* **Why identity features did not fix crowds.**
  * Neighbours within 2 m share BEV context, so H1 cannot separate them.
  * H2 separates them partly (AUC 0.83), but geometry already resolves 96 %
    of gated choices. Embeddings are complementary in only 26 of 2,377
    one-step cases.

## 8. Efficiency

* **Classical pipeline:** about 615 ms/frame (1.6 FPS) end to end.
  * BEVFusion 425 ms; pre-processing 185 ms; tracker 2–6 ms on CPU.
  * Peak GPU memory 2.55 GB.
* **H2** adds about 50 ms GPU (decoder 38 ms + temporal BEV 12 ms) and
  0.65 GB, giving ≈ 670 ms / 1.5 FPS.
* **B-large:** 673 ms/frame.
* Sources: checkpoint-2 live runs, plus stage timings measured in Phases 7–8.
  The C4 and H2 totals are sums of stage measurements, not separate live runs.

## 9. Generalisation and limitations

* **Selection data.** train-61 is inside BEVFusion's training split, and
  B-large was trained on it, so dev-set detections and H2 embeddings are
  optimistic. The likely result: gate calibration too tight for held-out
  bicycles and motorcycles.
* **Test data.** val-23 has 23 scenes, 110 motorcycle GT and 60
  handoff-after-gap events. It was already used for analysis (never for
  selection). Per-scene CIs show that the AMOTA differences among the Kalman
  variants are not significant.
* **No seeds.** Single detector run; no retraining seeds.
* **Metrics not available.** HOTA / IDF1; camera visibility per image (a LiDAR
  line-of-sight proxy is used); class-flip errors as a separate category.

## 10. Future work (prioritised by evidence)

1. **Dense-crowd pedestrian association** (largest error source):
   * per-class association (C4-style for pedestrians, Euclidean for
     bicycle / motorcycle), selected on a held-out development split;
   * calibration with a margin for held-out detection noise;
   * joint / group-aware assignment in crowds.
2. **A lightweight learned identity head** on frozen BEV features, trained
   with a metric-learning loss on a properly held-out split:
   * B-large's query embeddings show the information is learnable (AUC 0.83 vs 0.67);
   * a dedicated head should be cheaper than the 50 ms decoder;
   * size, split, objective and compute must be proposed to the user before
     training.
3. **More training data** (more trainval blobs, with approval) to support item
   2 and a clean development split.
4. **Not recommended now:**
   * full TrackFormer development (B-large is significantly worse);
   * camera-specific identity learning (handoff is already 96–97 %, equal to the control);
   * runtime optimisation of the tracker (2–6 ms; BEVFusion dominates).
