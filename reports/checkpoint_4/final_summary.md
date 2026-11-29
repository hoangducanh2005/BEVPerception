# Checkpoint 4 — Final technical summary: class-specific MOT and crowd-aware association

*Date:* 2026-11-28. Checkpoint 3 is the base; all changes are uncommitted.
*Hardware:* RTX 4050 Laptop, 15 GB RAM.

All metrics come from the official nuScenes devkit, except those labelled as
custom diagnostics or fixed-operating-point identity metrics (py-motmetrics,
score ≥ 0.3, not official).

## 1. Executive summary

* **Phase 10.** A class-specific tracker (C4 for pedestrians, C0 for every
  other class, E2) reaches val-23 **VRU AMOTA 0.6804**, the best measured
  (C0 0.6742, C4 0.6649). Every per-class value equals its source
  configuration exactly.
  * The gain is not robust: mini_val is 0.7223 (C0 0.7271), and the
    per-scene pedestrian gain over C0 is +0.0006 [−0.009, +0.011].
* **Phase 11.**
  * Association ambiguity predicts pedestrian errors only moderately (AUC
    0.67–0.73). 38–50 % of wrong associations are unambiguous in cost.
  * Recovery after gaps is the riskiest decision: the reactivation pass is
    wrong 16–25 % of the time vs 1.6–3.5 % in the main pass.
  * Temporal motion-consistency terms (global, ambiguity-scoped or
    group-scoped) change nothing measurable.
  * Deferring ambiguous matches halves crowd confusions (neighbour swaps
    66 → 29, < 1 m proximity 83 → 43) but costs coverage (pedestrian AMOTA
    −0.062, significant per scene).
* **Result.** The best validated pipeline is E2. No crowd-aware method is
  adopted; deferral is kept as experimental.

## 2. Implemented architecture

```text
Frozen BEVFusion (unchanged boxes / classes / scores / velocities)
        │ detections
        ▼
ClassSpecificTracker (src/bevdrive/tracking/class_specific.py) — one global id allocator, scene reset per sub-tracker
   ├── pedestrian ──► C4 branch: corrected KF (Phase-6 fixes) → calibrated 4-D Mahalanobis (+ detector velocity) gate
   │                  → active tracks first (high → low score) → lost-track reactivation pass → memory 8, emit ≤ 3
   │                  [optional, experimental: CrowdAwareTracker terms / scope / deferral (crowd.py)]
   └── bicycle, motorcycle, all other classes ──► C0 branch: corrected KF → Euclidean per-class gates → max_age 3
        ▼
Unified 3D tracks (global ids across cameras)   + diagnostics: association logger (no behaviour change)
```

Changes to `mot_baseline.py`, all verified byte-identical for C0 / C4 / E2 / H2:

* the `_new_id` allocator hook;
* split `_associate` with `_adjust_costs` / `_filter_pairs` hooks;
* an association logger;
* deferred-birth bookkeeping.

## 3. Phase 10 results ([report](phase_10_class_specific_mot.md))

| val-23 | VRU | Ped | Bicycle | Moto | IDS | FRAG |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 0.6742 | 0.7905 | 0.5683 | 0.6637 | 104 | 69 |
| C4 | 0.6649 | 0.8091 | 0.5603 | 0.6253 | 90 | 74 |
| **E2 class-specific** | **0.6804** | **0.8091** | **0.5683** | **0.6637** | 97 | 75 |

* C0 / C4 reproduce Checkpoint 3 byte-for-byte.
* E3 (per-class selection on train-61) = E2.
* Identity at score ≥ 0.3: pedestrian IDF1 E2 = C4 0.8115 > C0 0.8074;
  bicycle / motorcycle IDF1 E2 = C0.
* Event end-to-end success (tracked at both ends **and** same id, over all
  eligible events): camera handoff 84.3 %, occlusion 49.2 %, while conditional
  preservation is 97.0 % / 90.2 %. The dominant loss is a missing track at an
  event end, not a wrong ID.
* **Decision: KEEP E2** as the reference.

## 4. Phase 11 results ([report](phase_11_crowd_aware_association.md))

* **Ambiguity diagnostics** (E1; no behaviour change, verified).
  * Wrong pedestrian associations: train-61 289 / 13,123 (2.3 %); val-23
    229 / 5,671 (4.6 %).
  * Column-margin flag: 3–5 % of associations, holding 24–30 % of errors.
  * Error rate rises with temporal gap (≥ 4 frames: 35–46 %) and density
    (≥ 5 detections within 2 m: 6–15 %).
  * 28–39 % of wrong associations cascade into another within 5 frames.
* **Development grid** (train-61, pedestrian AMOTA; E0 0.8697):
  * M1 direction 0.8692–0.8695; M2 trajectory 0.8680–0.8697;
  * M3 / E3 / E4 0.8696; deferral 0.830–0.832.
  * **E5 = E0.**
* **Held-out** (val-23 pedestrian AMOTA; per-scene ΔAMOTA vs E0 with 95 % CI):
  * E0 0.8091;
  * M3 0.8092, +0.0003 [−0.0007, +0.0017];
  * E3 / E4 0.8095, +0.0004 [−0.0007, +0.0018];
  * deferral 0.7471, −0.0264 [−0.0438, −0.0105].
* **Decision:**
  * REVERT the motion / ambiguity / group terms;
  * KEEP AS EXPERIMENTAL deferral;
  * final method = E2.

## 5. Baseline comparison (val-23; official devkit unless noted)

| Method | VRU AMOTA | Ped AMOTA | Bicycle | Moto | Ped IDS | Total IDS | FRAG | Tracker latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0.6742 | 0.7905 | 0.5683 | 0.6637 | 56 | 104 | 69 | 2.5 ms |
| C4 | 0.6649 | 0.8091 | 0.5603 | 0.6253 | 49 | 90 | 74 | 4.7 ms |
| H2 | 0.6642 | 0.8070 | 0.5603 | 0.6253 | **35** | **76** | **65** | 5.9 ms + about 50 ms GPU for embeddings |
| **Class-specific MOT (E2)** | **0.6804** | 0.8091 | **0.5683** | **0.6637** | 49 | 97 | 75 | 3.0 ms |
| Crowd-aware MOT (E3, ambiguity-scoped; not selected) | 0.6805 † | **0.8095** | 0.5683 † | 0.6637 † | 45 | 93 † | 72 † | 3.0 ms |
| Crowd-aware, deferral (experimental) | 0.6597 † | 0.7471 | 0.5683 † | 0.6637 † | 43 | 91 † | 73 † | 2.9 ms |

† Pedestrian evaluated with the devkit. Bicycle / motorcycle / other classes
are C0-routed and identical to E2 by construction (verified exactly in Phase
10), so VRU AMOTA, total IDS and FRAG are E2's values with the pedestrian
entry replaced.

## 6. Identity failure analysis

Pedestrian identity changes on val-23 (custom, score ≥ 0.3), E2 / E0:

| Cause | Count of 277 |
|---|---:|
| Neighbour swaps | 66 |
| < 1 m proximity | 83 |
| Tracker loss while detected | 78 |
| Detector miss | 16 |
| Prediction outside the gate | 9 |
| Other | 25 |

* Three dense scenes (0016–0018) hold 195 of them. They remain after Phase 11
  except under deferral (neighbour swaps 29, proximity 43, dense-scene events
  110).
* The mechanism:
  * most wrong decisions happen when a track is recovered after a gap;
  * many are *confident*: another pedestrian occupies the predicted position
    while the original one is occluded;
  * a wrong match corrupts the track's state and triggers further errors.

## 7. Association-specific results

Detections are identical across all variants, so differences are association
effects only.

| Variant | Effect |
|---|---|
| Motion terms (M3 / E3) | GT-labelled wrong associations unchanged (229 → 232); IDF1 0.8115 → 0.8122 / 0.8120 at the same recall (0.749) |
| Deferral | Wrong associations 229 → 145 (−37 %); wrong reactivations 63 → 44; cascades 90 → 43; but 666 fewer committed associations, recall 0.749 → 0.687 at score ≥ 0.3, IDF1 0.778 |

## 8. Cross-camera and occlusion reliability (val-23, all VRU)

| Event | Method | Conditional P(same id \| both ends) | End-to-end success (all eligible) |
|---|---|---:|---:|
| Verified camera handoff (229) | C0 | 96.5 % | 83.8 % |
| | E2 | 97.0 % | 84.3 % |
| | Deferral | 99.4 % | 78.2 % |
| Occlusion, same camera (319) | C0 | 92.6 % | 50.8 % |
| | E2 | 90.2 % | 49.2 % |
| | B-large | 84.0 % | 54.2 % |

When an object is tracked at both ends, identity across camera changes is
reliable. End-to-end reliability is limited by coverage: tracks missing at
event ends account for 30 of 229 handoff events and 145 of 319 occlusion
events.

## 9. Efficiency

* Tracker latency (CPU, val-23 mean): C0 2.5 ms, E2 3.0 ms, C4 4.7 ms, E3
  3.0 ms, M3 8.4 ms.
* The ambiguity logger adds offline diagnostic cost only.
* The full pipeline is unchanged: about 615 ms/frame (1.6 FPS), 2.55 GB peak
  GPU. This is a direct live end-to-end measurement from Checkpoint 2 /
  Checkpoint 3 for the KF pipeline; the tracker differences above are
  separately measured stage times.

## 10. Limitations

* val-23 (23 scenes) has been analysed since Checkpoint 2. It is not a
  pristine test set. mini_val has 2 scenes.
* Rare classes: 110 motorcycle and 558 bicycle GT on val-23.
* train-61, the development set, is inside BEVFusion's training split; its
  pedestrian error rate is half of val-23's.
* Per-scene confidence intervals include zero for every Kalman-variant AMOTA
  difference except deferral's loss.
* HOTA / AssA / DetA: N/A (no TrackEval; no downloads).
* The fixed-operating-point metrics use one threshold and no bike-rack filter.
* GT association labels use nearest-GT ≤ 1 m (about 5–12 % unlabelled).

## 11. Recommendation for Checkpoint 5

**Further classical crowd-aware association**, specifically **delayed /
provisional identity commitment** for ambiguous matches and for lost-track
recovery.

Evidence:

* deferral is the only intervention that removed about half of the crowd
  confusions and wrong reactivations;
* its loss comes from withholding boxes, not from wrong identities;
* outputting the box under a provisional identity and committing it later
  (multi-hypothesis or short-window smoothing) directly targets that cost;
* it also addresses the coverage-limited end-to-end event success.

Secondary option:

* **Conditional use of H2 embeddings, only in the reactivation pass.** H2
  gave the lowest IDS in Checkpoint 3 (76). Recovery after gaps is where
  errors concentrate (16–25 % wrong).
* Checkpoint 3's H3 veto was harmful. Use embeddings as a soft cost there,
  not as a veto.

Not recommended yet:

* **RGB appearance re-ID:** the new pretrained model was excluded in this
  checkpoint, and the errors are dominated by occlusion and gap recovery,
  where appearance may also be unavailable.
* **A learned identity head:** first needs a clean held-out development split.
* **More independent evaluation data:** needed for any conclusive claim
  (downloads require approval).
