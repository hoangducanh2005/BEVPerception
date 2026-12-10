# Phase 15 — Track-score reporting (X1) and low-score association (X2) on C0

Status: **done**. Selected on train-split scenes only and evaluated once on val, as pre-registered.

**Result in one line.** Neither X1 nor X2 improves the pre-registered metric (VRU AMOTA, per-scene CI)
over C0. X1 does give a consistent gain at the fixed 0.3 operating point (pedestrian IDF1, a secondary
metric), on both train and val.

## 1. What was tested

C0 = corrected Kalman + Hungarian (`--high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry`).
Both ideas come from Phase 13: 78 % of missing occlusion ends have the person's own detection, but with
a score below 0.3.

| Idea | Change | Code |
|---|---|---|
| **X1** reported track score | A track with ≥ k hits reports max(s_det, α · EMA of its previous detection scores); EMA decay 0.5, fixed. Coasted outputs decay from this score. Boxes, ids and association are unchanged | `mot_baseline.py` `score_lift_*`; `--score-lift-alpha/-min-hits/-ema-decay` |
| **X2** association-only low-score detections | `det_score_min` 0.1 → 0.075 or 0.05. The extra detections join only the second (low-score) association pass, so they update an existing track but never start one | `--det-score-min` |

Tests: `tests/test_score_policy.py`. With X1 off, the C0 val-23 submission is byte-identical
(sha256 `513ff390…`).

## 2. Protocol

* **Selection set: train138 = 138 train-split scenes, 5,473 keyframes.**
  * train-61 (cached detections) + the 77 train scenes of blob 02;
  * BEVFusion detections for the blob-02 scenes were computed here, detection only;
  * no overlap with val (`results/checkpoint_5/phase_15/train138.json`).
* **Pre-registration before any run.** `results/checkpoint_5/phase_15/preregistration.json`, committed
  in `b2dd74f`. It fixes:
  * the grid: 21 configurations = X2 ∈ {off, 0.075, 0.05} × X1 ∈ {off, α ∈ {0.5, 0.75, 1.0} × k ∈ {2, 3}};
  * the selection rule: maximum train138 VRU AMOTA, VRU-only devkit evaluation;
  * the val success criterion: selected > C0 on val-31 VRU AMOTA **and** a per-scene pedestrian
    95 % CI that excludes 0.

  The code hashes were verified unchanged before the grid ran.
* **Evaluation.** Each config is run once on the Phase-14 val splits: val-23, the 8 blob-02 val scenes,
  and all 31. Official devkit, 7 classes.
* **Command:** `python scripts/cp5_phase15_score_policy.py` (steps 1–9). Diagnostic:
  `scripts/cp5_phase15_recall_bins.py`.

## 3. Selection (train138)

| Config | VRU AMOTA | Pedestrian | Bicycle | Motorcycle | VRU IDS | VRU FRAG |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 0.8238 | 0.8506 | 0.7617 | 0.8591 | 165 | 106 |
| best X1 only (α 0.5, k 3) | 0.8234 | 0.8500 | 0.7613 | 0.8588 | 164 | 106 |
| X2 0.075 | 0.8222 | 0.8484 | 0.7613 | 0.8570 | 153 | 94 |
| **X2 0.05 = selected** | **0.8318** | 0.8641 | 0.7754 | 0.8559 | 140 | 93 |
| best X1 + X2 (α 0.5, k 3, 0.05) | 0.8316 | 0.8633 | 0.7762 | 0.8553 | 144 | 96 |

* Every X1 variant is −0.0004 to −0.0010 below C0.
* X1 + X2 at 0.075 is −0.0024 to −0.0037.
* The full grid is in `grid/summary_train138_vru.md` and `selected.json`.

**Why X2 at 0.05 is +0.008 but at 0.075 is −0.0016.**

* The devkit samples 40 recall levels, and an unreached level scores 0. So per class
  **AMOTA = (levels reached / 40) × mean MOTAR over those levels** (`recall_bins_train138.json`).
* At 0.05 the low-score outputs push the maximum recall across one more level:
  * pedestrian 0.919 → 0.938, 36 → 37 levels;
  * bicycle 0.841 → 0.862, 33 → 34 levels.
* Meanwhile MOTAR at the levels already reached *drops* (pedestrian 0.945 → 0.934, bicycle
  0.923 → 0.912).
* At 0.075 no level is crossed, so only the MOTAR loss remains.
* The selected gain is therefore a **recall-level crossing, not better tracking**.

## 4. Validation (once)

### 4.1 Official metrics

| Split | Config | VRU AMOTA | Pedestrian | Bicycle | Motorcycle | VRU IDS | VRU FP |
|---|---|---:|---:|---:|---:|---:|---:|
| val-23 | C0 | 0.6741 | 0.7905 | 0.5683 | 0.6637 | 56 | 956 |
| | X2 0.05 (selected) | 0.6834 | 0.8050 | 0.5640 | 0.6813 | 56 | 980 |
| | X1 α 0.5 k 3 | 0.6746 | 0.7904 | 0.5697 | 0.6637 | 57 | 953 |
| | X1 + X2 | 0.6830 | 0.8051 | 0.5625 | 0.6813 | 46 | 752 |
| blob-02 val (8) | C0 | 0.7457 | 0.8716 | 0.5470 | 0.8184 | 7 | 263 |
| | X2 0.05 | 0.7479 | 0.8699 | 0.5696 | 0.8043 | 8 | 272 |
| | X1 | 0.7453 | 0.8704 | 0.5470 | 0.8184 | 7 | 261 |
| | X1 + X2 | 0.7480 | 0.8696 | 0.5700 | 0.8043 | 8 | 272 |
| **all 31** | **C0** | 0.7016 | 0.8165 | 0.5701 | 0.7181 | 58 | 1,203 |
| | X2 0.05 | 0.7048 | 0.8153 | 0.5669 | 0.7323 | 66 | 1,310 |
| | X1 | 0.7041 | 0.8168 | 0.5709 | 0.7247 | 59 | 1,170 |
| | X1 + X2 | 0.7042 | 0.8150 | 0.5664 | 0.7311 | 65 | 1,288 |
| | E2 (Phase 14) | 0.7015 | 0.8162 | 0.5701 | 0.7181 | 57 | 1,043 |

IDS and FP are taken at each config's best-MOTA threshold, so they are not at a common operating point.

**Per-scene pedestrian AMOTA vs C0** (28 scenes; `per_scene/per_scene_pedestrian.json`):

| Config | Mean Δ | 95 % CI | Better / worse / tied | Sign test p |
|---|---:|---|---:|---:|
| X2 0.05 (selected) | +0.0017 | [−0.0022, +0.0054] | 8 / 10 / 10 | 0.82 |
| X1 α 0.5 k 3 | −0.0002 | [−0.0009, +0.0003] | 5 / 8 / 15 | 0.58 |
| X1 + X2 | +0.0020 | [−0.0016, +0.0057] | 9 / 11 / 8 | 0.82 |

**Pre-registered verdict: improvement not shown.** The selected config is +0.003 VRU AMOTA on val-31,
but the per-scene CI includes 0.

**Where the val-31 VRU gain comes from** (`recall_bins_val.json`):

* Motorcycle crosses one more recall level, 32 → 33 levels, giving +0.014. Val-31 has only 184
  motorcycle GT boxes.
* Pedestrian and bicycle stay at the same number of levels, with slightly lower MOTAR.
* On val-23 alone, pedestrian crosses a level (34 → 35). On blob-02 val, bicycle does.
* The direction of the gain depends on which class happens to cross a level in which split.

**Costs of X2 on val-31:**

* VRU FP +9 % (1,203 → 1,310);
* VRU IDS 58 → 66;
* pedestrian IDF1 at 0.3 −0.004.

### 4.2 Fixed 0.3 operating point and events (secondary metrics)

| Val-31 | Pedestrian IDF1 @0.3 | Switches | Recall @0.3 | Precision @0.3 | Occlusion: both ends / wrong id / end-to-end | Missing occlusion ends |
|---|---:|---:|---:|---:|---|---:|
| C0 | 0.8156 | 196 | 0.760 | 0.897 | 258 / 17 / 55.0 % | 265 |
| X2 0.05 | 0.8118 | 217 | 0.756 | 0.894 | 256 / 15 / 55.0 % | 267 |
| **X1 α 0.5 k 3** | **0.8225** | **180** | **0.773** | 0.894 | 264 / 16 / **56.6 %** | **258** |
| X1 + X2 | 0.8175 | 190 | 0.770 | 0.892 | 262 / 14 / 56.6 % | 260 |

**Per-scene pedestrian IDF1 at 0.3, X1 − C0** (`per_scene_idf1_pedestrian.json`):

| Set | Mean Δ | 95 % CI | Better / worse / tied |
|---|---:|---|---:|
| train138 (127 scenes) | +0.0049 | [+0.0032, +0.0069] | 75 / 11 / 41 (p < 10⁻⁶) |
| val-31 (29 scenes) | +0.0058 | [+0.0038, +0.0079] | 22 / 2 / 5 (p = 3.6·10⁻⁵) |

* The gain is also present in each val part: val-23 0.8074 → 0.8145, blob-02 0.8357 → 0.8421.
* It comes with handoff conditional success 96.3 → 96.8 %.
* X2 shows no IDF1 gain on either set: train −0.0003, val −0.0015.

**Occlusion failure categories** (Phase-13 taxonomy, val-31):

* X2 moves 23 ends out of "filtered before tracking" (D2a 63 → 40). They do not become covered: they
  reappear as low-score outputs or "below birth" (T2b 113 → 127, T2c 21 → 30).
* X1 removes 7 missing ends, mainly crowd cases (T3 53 → 48).

## 5. Interpretation

1. **The pre-registered selection picked an artefact.**
   * X2 at 0.05 won on train138 because extra low-score outputs crossed one recall level. Tracking
     quality per level got worse.
   * On val the gain did not generalise beyond chance; it moved to whichever class crossed a level.
   * Low-score detections alone do not cover occluded people at any useful threshold. They enter the
     tracker but are reported at their own low scores.
   * They also add false positives and identity switches.
2. **X1 is neutral for AMOTA but helps the fixed operating point.**
   * Lifting the score of an established track during a detection dip keeps it above 0.3. That is what
     a downstream consumer with a fixed threshold sees.
   * AMOTA sweeps all thresholds, so it barely changes: the same boxes were already counted at lower
     thresholds.
   * The IDF1 gain is small (+0.005 to +0.006) but consistent: train and val, both val parts, and most
     scenes.
   * Precision at 0.3 drops by only 0.3 points.
   * **But IDF1 was not the pre-registered criterion**, and the X1 config was chosen by AMOTA, so this
     is a secondary finding to confirm, not a claim.
3. **The coverage bottleneck from Phase 13 is not solved by score policy.**
   * Missing occlusion ends: 265 (C0) → 258 (X1).
   * Most of those people have detections below 0.1 or no own box. That points to the detector (X3),
     as Phase 13 predicted.

## 6. Limitations

* **AMOTA level discretisation.** One recall level is worth up to 1/40 of a class's AMOTA (≈ 0.02).
  With few objects (motorcycle, bicycle), level crossings dominate small differences. Future selection
  should report levels reached and MOTAR, or use a criterion less sensitive to the last level.
* **Detection scores on train scenes.** BEVFusion was trained on the train split, so its scores there
  can be optimistic. This matters for score-based policies such as X1 and X2.
* **Not tested.** X1 IDF1 significance per class for bicycle and motorcycle (few objects); other X1
  variants at 0.3.
* **Statistics.** The per-scene IDF1 test treats scenes as independent. 19 of the 31 val scenes come
  from one drive log.

## 7. Recommendation

* **Keep C0 as the reference.** Do not adopt X2.
* **X1 (α 0.5, k 3) is a candidate output policy** for consumers that use a fixed threshold.
  Confirm it with a pre-registered IDF1@0.3 criterion on new data before adopting.
* **Next research step: the detector (X3).**
  * Measure BEVFusion recall vs visibility and LiDAR points on train138.
  * Then test head-only fine-tuning or multi-frame BEV input within the 6 GB GPU budget.
  * This needs approval: it involves training.
