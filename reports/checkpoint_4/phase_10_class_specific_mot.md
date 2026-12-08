# Phase 10 — Class-specific 3D VRU tracking

Status: **PASS**.

The class-specific tracker (C4 for pedestrians, C0 for every other class) is
implemented, unit-tested and evaluated. On val-23 it reaches **VRU AMOTA
0.6804**, the highest measured so far (C0 0.6742, C4 0.6649), with every
per-class value equal to its source configuration.

The gain is not robust:

* on mini_val it is **lower** than both references (0.7223 vs C0 0.7271 / C4 0.7306);
* its per-scene pedestrian gain over C0 is +0.0006 [−0.009, +0.011].

**Decision: KEEP as the default reference for Phase 11, with the stated uncertainty.**

## A. Objective

* **Problem.** In Checkpoint 3 the best pedestrian tracker (C4) and the best
  bicycle / motorcycle tracker (C0) were different configurations, and both
  were applied to all classes.
* **Hypothesis H10.** Routing each VRU class to its better configuration
  improves mean VRU AMOTA without training.
* **Baselines.** C0 (corrected Kalman / Euclidean, best mean VRU AMOTA) and
  C4 (calibrated velocity-aware Mahalanobis, active / lost lifecycle, best
  pedestrian AMOTA).

## B. Implementation

| File | Change |
|---|---|
| `src/bevdrive/tracking/class_specific.py` (new) | `ClassSpecificConfig(route, configs)`, `ClassSpecificTracker`: detections routed by class to independent sub-trackers (`KFTracker` / `HybridTracker`); one shared global id allocator; merged stats. |
| `src/bevdrive/tracking/mot_baseline.py` | Ids are allocated through `_new_id()`; the default keeps the old counter, and ClassSpecificTracker overrides it with a shared one. C0 / C4 outputs remain byte-identical (re-checked). |
| `scripts/cp4_track_class_specific.py` (new) | Runner. `--route-json` gives each configuration as the **exact CLI string of the Checkpoint-3 runners**, so C0 / C4 / H2 parameters are reused verbatim, not re-typed. |
| `scripts/cp4_identity_metrics.py` (new) | Fixed-operating-point identity metrics (py-motmetrics), with self-test. |
| `scripts/cp4_event_coverage.py` (new) | Conditional and end-to-end event success from the Checkpoint-3 handoff benchmark. |
| `tests/test_class_specific.py` (new, 11 tests) | See C. |

**Why routing is exact.** Every tracker here is class-aware: cross-class pairs
are infeasible, and births, coasting and deletion are per track. The
association problem therefore splits into independent per-class blocks, and a
sub-tracker per class gives each class its own association and lifecycle.

Policies:

* **Ids:** one global namespace across classes, never reset, so ids stay
  unique across scenes. Sub-trackers clear their tracks at scene change.
* **Class transitions:** a detection only updates tracks of its own class. If
  the detector changes an object's class, the old track coasts and expires and
  a new id is born in the new class. Nothing is merged across classes, the same
  as C0 / C4.

**Routing used (E2).**

* pedestrian → C4: `--high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry --association mahalanobis_vel --gate-prob 0.99 --gate-cov-scale-json results/checkpoint_3/phase_07/gate_cov_scale_train61_p999.json --max-age 8 --max-coast-report 3 --lost-track-stage`
* every other tracking class → C0: `--high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry` (Euclidean per-class gates, max_age 3, detector velocity).
* Both keep the Phase-6 fixes. Config file: `artifacts/checkpoint_4/phase_10/route_E2.json`.

**E3 (per-class configuration selected on development data).** The rule,
fixed before testing: for each VRU class, take the better of {C0, C4} by
train-61 per-class AMOTA.

| Class | C4 | C0 | Selected |
|---|---:|---:|---|
| pedestrian | 0.8697 | 0.8545 | C4 |
| bicycle | 0.7910 | 0.7953 | C0 |
| motorcycle | 0.8789 | 0.8818 | C0 |

**E3 is therefore identical to E2.** A wider per-class search over all 16
Phase-7 variants was not run: train-61 differences for bicycle and motorcycle
are ≤ 0.003, and the search would mainly fit noise.

## C. Experiments

| Item | Value |
|---|---|
| Detector | Frozen BEVFusion; the same cached detections as Checkpoint 3 (trainval sha256 `64305f472dbdf883`, mini `0ea50db23b666d27`) |
| Development | train-61 (61 scenes, 2,423 keyframes); inside BEVFusion's training split |
| Final comparison | val-23 (23 scenes, 914 keyframes) and mini_val (2 scenes, 81 keyframes). Configurations were fixed before these runs. **val-23 has been analysed extensively since Checkpoint 2 and is not a pristine test set.** |
| Official metrics | nuScenes devkit `tracking_nips_2019`, all 7 classes |
| Fixed operating point | Score ≥ 0.3 (declared before running; the Checkpoint-3 diagnostic threshold); 2-D centre distance ≤ 2 m; GT with ≥ 1 LiDAR point within 40 m; py-motmetrics 1.1.3 |

Commands:

```bash
# 10.1 reproducibility (C0, C4 re-run; byte comparison)
python scripts/cp2_track_baseline.py --records <records> --detections <dets> --scenes <split> <C0 or C4 args> --output-dir artifacts/checkpoint_4/phase_10/repro/<m>_<split>
# 10.3 class-specific runs + devkit
python scripts/cp3_run_variants.py --variants artifacts/checkpoint_4/phase_10/variants_E2.json --split {val23,mini_val,train61} \
    --out-root artifacts/checkpoint_4/phase_10 --res-root results/checkpoint_4/phase_10
# 10.4 identity metrics (env uniad2.0)
python scripts/cp4_identity_metrics.py --self-test
python scripts/cp4_identity_metrics.py --records <trainval records> --scenes <val-23> --tracks <C0 C4 H2 E2 B-large tracks.pkl> \
    --labels C0 C4 H2 E2_classspecific B_large --score-thr 0.3 --out-json results/checkpoint_4/phase_10/identity_metrics.json
# 10.5 event coverage
python scripts/cp3_handoff_benchmark.py ... --labels C0 C4 H2 E2_classspecific B_large --out-json results/checkpoint_4/phase_10/handoff_val23.json
python scripts/cp4_event_coverage.py --bench results/checkpoint_4/phase_10/handoff_val23.json --out-json .../event_coverage.json --out-md .../event_coverage.md
```

Tests (`tests/test_class_specific.py`, 11) check:

* routing;
* per-class outputs equal the C4 / C0 references, up to id relabelling, on 3 random multi-class scenes;
* a single route reproduces `KFTracker` exactly;
* ids are globally unique across classes, frames and scenes;
* scene reset;
* empty detections;
* a class transition starts a new track without merging;
* deterministic replay;
* unknown routes are rejected.

Full suite: **84 passed**; ruff clean.

## D. Quantitative results

### D.1 Baseline reproducibility (10.1, `baseline_reproducibility.json`)

C0 and C4 were re-run on val-23, mini_val and train-61. All six
`submission_track.json` files are **byte-identical** to the Checkpoint-3
artifacts, so their devkit metrics are identical by construction. The Phase-6
fixes are part of both configurations; every Phase-10 experiment uses them.

### D.2 Official devkit (all classes; per class: AMOTA (IDS / FRAG))

| Split | Method | AMOTA | **VRU AMOTA** | Ped | Bicycle | Moto | AMOTP ↓ | Recall | IDS | FRAG | FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **val-23** | C0 | 0.6218 | 0.6742 | 0.7905 (56 / 36) | **0.5683** (0 / 0) | **0.6637** (0 / 0) | 0.5768 | **0.8199** | 104 | 69 | 1,807 |
| | C4 | 0.6170 | 0.6649 | **0.8091** (49 / 42) | 0.5603 (2 / 0) | 0.6253 (1 / 0) | 0.5618 | 0.8196 | 90 | 74 | 1,880 |
| | H2 | 0.6167 | 0.6642 | 0.8070 (**35 / 33**) | 0.5603 (2 / 0) | 0.6253 (1 / 0) | **0.5614** | 0.8175 | **76** | **65** | 1,817 |
| | **E2 class-specific** | **0.6244** | **0.6804** | **0.8091** (49 / 42) | **0.5683** (0 / 0) | **0.6637** (0 / 0) | 0.5677 | 0.8183 | 97 | 75 | **1,681** |
| **mini_val** | C0 | 0.7822 | 0.7271 | **0.8645** (3 / 0) | **0.5499** | 0.7669 (2 / 4) | 0.5213 | 0.8026 | 25 | 30 | **336** |
| | C4 | **0.7850** | **0.7306** | 0.8500 (2 / 0) | 0.5456 | **0.7962** (1 / 1) | 0.5033 | 0.8045 | 32 | 33 | 465 |
| | H2 | 0.7841 | 0.7289 | 0.8448 (1 / 0) | 0.5456 | **0.7962** (1 / 1) | **0.5025** | 0.7962 | 31 | 33 | 417 |
| | E2 class-specific | 0.7798 | 0.7223 | 0.8500 (2 / 0) | **0.5499** | 0.7669 (2 / 4) | 0.5230 | **0.8127** | **24** | 30 | 417 |
| **train-61** (dev) | C0 | 0.8704 | 0.8438 | 0.8545 (89 / 72) | 0.7953 | 0.8818 | 0.3854 | 0.9105 | 279 | 252 | 3,709 |
| | E2 class-specific | **0.8726** | **0.8489** | **0.8697** (86 / 53) | 0.7953 | 0.8818 | **0.3792** | **0.9137** | **276** | **233** | 3,995 |

Changes for E2:

* **val-23, vs C0:** VRU +0.0062 (+0.9 %), pedestrian +0.0186, bicycle and
  motorcycle 0, IDS 104 → 97, FP −126.
* **val-23, vs C4:** VRU +0.0155, bicycle +0.0080, motorcycle +0.0384.
* **mini_val, vs C0:** VRU −0.0048. On these 2 scenes C0 is better on
  pedestrians and C4 on motorcycles (224 GT), the opposite of val-23.

**Exact per-class equivalence** (`class_specific_comparison.json`,
`per_class_equivalence_check`):

* E2's pedestrian metrics equal C4's, and its bicycle / motorcycle metrics
  equal C0's, on both test splits.
* The only difference is bicycle AMOTP on val-23 in the 16th decimal
  (0.9152006021169914 vs …916), from summation order.
* The overall E2 values therefore equal the arithmetic projection 0.6804. That
  number is now *measured*, not assumed.

**Per-scene uncertainty (val-23, pedestrian, official devkit per scene).**

* E2's pedestrian tracks are identical to C4's, so E2 − C0 = C4 − C0: mean
  **+0.0006** [95 % CI −0.0093, +0.0105], 9 scenes better, 5 worse, n = 20.
* The pooled +0.0186 comes from a few large scenes. **The VRU AMOTA gain over
  C0 is not statistically established.**
* Bicycle and motorcycle per-scene AMOTA were not computed: most scenes have
  too few GT.

### D.3 Identity metrics at a fixed operating point (`identity_metrics.json`; supplementary, NOT official)

Score ≥ 0.3. Self-test: 4 / 4 hand-computed cases pass, including the
motmetrics GT-without-prediction edge case, which needed a documented
workaround.

| val-23 | Ped IDF1 | Ped recall / precision | Ped ID switches / frag. | Bicycle IDF1 (rec / prec) | Moto IDF1 (rec / prec) |
|---|---:|---:|---:|---:|---:|
| C0 | 0.8074 | 0.748 / 0.890 | 161 / 246 | **0.640** (0.494 / 0.909) | **0.726** (0.604 / 0.910) |
| C4 | **0.8115** | 0.749 / 0.892 | 161 / 249 | 0.619 (0.489 / 0.892) | 0.710 (0.584 / 0.868) |
| H2 | 0.8074 | 0.749 / 0.892 | **155** / 250 | 0.619 | 0.710 |
| **E2** | **0.8115** | 0.749 / 0.892 | 161 / 249 | **0.640** | **0.726** |
| B-large | 0.7677 | 0.750 / 0.829 | 178 / 126 | 0.681 (0.609 / 0.789) | 0.714 (0.743 / 0.688) |

* **HOTA / AssA / DetA: N/A.** TrackEval is not installed and no downloads are
  allowed. A self-written HOTA without a validated reference was not added.
* Coverage is nearly equal across the Kalman methods (pedestrian recall
  0.748–0.749, precision 0.890–0.892), so their switch counts are comparable at
  this operating point.

### D.4 Event coverage (`event_coverage.json` / `.md`; Checkpoint-3 event definitions unchanged)

| Event (all VRU) | Method | Eligible | Both ends tracked | No track (before / after / both) | Preserved | Switched | Conditional P(same id \| both) | **End-to-end success** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Camera handoff | C0 | 229 | 199 | 10 / 9 / 11 | 192 | 7 | 96.5 % [92.7, 100] | 83.8 % [78.5, 88.5] |
| | E2 | 229 | 199 | 10 / 9 / 11 | 193 | 6 | 97.0 % [94.4, 100] | 84.3 % [79.2, 88.5] |
| | B-large | 229 | 195 | 6 / 4 / 24 | 190 | 5 | 97.4 % [95.3, 99.4] | 83.0 % [74.4, 92.1] |
| Handoff after a gap | C0 | 81 | 60 | 10 / 5 / 6 | 56 | 4 | 93.3 % | 69.1 % [57.4, 76.8] |
| | E2 | 81 | 60 | 10 / 5 / 6 | 55 | 5 | 91.7 % | 67.9 % [55.7, 75.3] |
| | H2 | 81 | 60 | 10 / 5 / 6 | 57 | 3 | 95.0 % | 70.4 % [59.6, 78.2] |
| Occlusion, same camera | C0 | 319 | 175 | 42 / 33 / 69 | 162 | 13 | **92.6 %** [86.0, 98.6] | 50.8 % [40.4, 60.2] |
| | E2 | 319 | 174 | 43 / 33 / 69 | 157 | 17 | 90.2 % [83.2, 97.4] | 49.2 % [38.1, 59.2] |
| | B-large | 319 | 206 | 42 / 25 / 46 | 173 | 33 | 84.0 % [76.1, 90.7] | **54.2 %** [45.5, 60.7] |

The end-to-end view changes the picture:

* Only about 84 % of camera handoffs and about 50 % of occlusions end with the
  same object tracked under the same id at both ends.
* The dominant loss is **no track at an end**, at confident score (≥ 0.3), not
  wrong IDs. For occlusion this is 144 of 319 events.
* B-large's higher end-to-end occlusion success comes from coverage (206
  events tracked at both ends), despite a lower conditional rate.

### D.5 Runtime (`runtime.json`, tracker only, CPU)

| Method | val-23 ms/frame (mean) | train-61 ms/frame (mean) |
|---|---:|---:|
| C0 | 2.5 | 2.35 |
| C4 | 4.7 | — |
| E2 | 3.0 | 2.84 |

* E2 is faster than C4 because only pedestrians use the Mahalanobis /
  lost-stage path.
* No GPU or memory change: same BEVFusion run (about 615 ms/frame end to end,
  2.55 GB peak, Checkpoint-3 live measurement).

## E. Ablation

The variable is the configuration per class (val-23 VRU AMOTA):

| Variant | Pedestrian | Bicycle | Moto | VRU |
|---|---|---|---|---:|
| C0 everywhere (P10-E0) | C0 | C0 | C0 | 0.6742 |
| C4 everywhere (P10-E1) | C4 | C4 | C4 | 0.6649 |
| C4 pedestrian, C0 rest (P10-E2 = E3) | C4 | C0 | C0 | **0.6804** |

The other mixed routings are implied by class independence (their per-class
values are known exactly), and none beats E2 on val-23.

## F. Failure analysis

* **Fixed relative to C4:** the bicycle / motorcycle regressions of C4
  (bicycle −0.008, motorcycle −0.038, 3 vs 0 bicycle switches, motorcycle IDF1
  0.710 → 0.726).
* **Fixed relative to C0:** pedestrian AMOTA +0.019 and pedestrian IDF1
  +0.004, inherited from C4.
* **Remaining:** E2's pedestrian tracks equal C4's. All C4 pedestrian
  failures remain: 277 identity changes (66 neighbour swaps, 83 dense-proximity,
  78 tracker losses while detected; Checkpoint 3 Phase 7) and 161 consecutive
  switches at score ≥ 0.3. Same-camera occlusion recovery is 90.2 % vs C0's 92.6 %.
* **New errors:** none for bicycle / motorcycle (identical to C0). Pedestrian
  coverage at an event end is unchanged.
* **Logs:** `results/checkpoint_4/phase_10/handoff_val23.json` (per-event
  outcomes), `identity_metrics.json` (per-scene IDF1).

## G. Interpretation

* **Observed:**
  * class routing reproduces each configuration exactly per class;
  * val-23 VRU AMOTA 0.6804 (+0.006 over C0) and train-61 +0.005;
  * mini_val −0.005;
  * per-scene pedestrian difference vs C0: +0.0006, CI includes 0.
* **Plausible explanation:** C4's calibrated velocity gating suits dense
  pedestrian groups, which dominate the pooled val-23 pedestrian count. In
  scenes with sparse pedestrians the two are equivalent or C0 is better.
* **Unverified:** that E2 beats C0 on unseen data. mini_val disagrees, and the
  per-scene interval includes zero.

## H. Limitations

* Small test sets: mini_val is 2 scenes; val-23 has 110 motorcycle and 558
  bicycle GT. val-23 has been heavily analysed.
* train-61 is inside BEVFusion's training split (optimistic development
  numbers).
* Fixed-operating-point metrics differ from the devkit protocol (no bike-rack
  filter, one threshold). No HOTA.
* Single detector run; no seeds apply (no training).

## I. Decision

* **KEEP** the class-specific tracker (E2) as the **default reference for
  Phase 11.** It is exact, it inherits the best validated per-class
  configuration, and it is no worse than C0 on bicycle / motorcycle by
  construction.
* It is **not established** as better than C0 on unseen data; C0 and C4 stay
  as references.

Answers to the Phase-10 questions:

1. **Does E2 beat C0 in VRU AMOTA?** Yes on val-23 (+0.006) and train-61
   (+0.005); no on mini_val (−0.005). Per scene, not significant.
2. **Does it preserve C4's pedestrian performance?** Yes, exactly.
3. **Does it avoid degrading bicycle and motorcycle?** Yes, exactly C0.
4. **Are identity metrics consistent with AMOTA?** Yes: pedestrian IDF1 C4 = E2
   > C0, and bicycle / motorcycle IDF1 C0 = E2 > C4. At equal coverage,
   consecutive pedestrian switches are equal for C0 / C4 / E2 (161); H2 has 155.
5. **Most reliable configuration for the next phase:** E2. Phase 11 changes
   only the pedestrian branch, so bicycle / motorcycle stay at C0.

## J. Completion status

**PASS**
