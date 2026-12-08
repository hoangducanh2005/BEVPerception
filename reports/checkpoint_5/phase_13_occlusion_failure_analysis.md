# Phase 13 — Why E2 loses VRUs across same-camera occlusions

Status: **done**. Analysis only: no algorithm, baseline (E2 / C0) or data was
changed.

## 1. Objective and method

**Objective.** Explain the 145 of 319 same-camera occlusion events on val-23
where E2 (Checkpoint-4 class-specific tracker) has **no track at one or both
ends**. Separate detector misses from tracker misses.

**Data** (all existing Checkpoint-4 artifacts, val-23, 914 keyframes):

| Input | Path |
|---|---|
| Event benchmark | `results/checkpoint_4/phase_10/handoff_val23.json`. Definitions: Checkpoint 3 Phase 9. An end is *visible* when ≥ 1 in-box LiDAR return projects into a camera and the nuScenes visibility level is ≥ 2. Ends are matched to tracker outputs with score ≥ 0.3 within 2 m (one-to-one Hungarian). |
| E2 outputs, all statuses and scores | `artifacts/checkpoint_4/phase_10/E2_classspecific_val23/tracks.pkl` |
| Raw BEVFusion detections | `artifacts/checkpoint_2/phase_01/trainval_partial/detections.pkl` (all 200 boxes per frame, any score) |
| GT | `records.pkl` |

**Method** (`scripts/cp5_occlusion_failure_analysis.py`). Each **missing end**
is classified in this order. "No track at both ends" counts as two ends;
145 events give 214 ends.

* **Detector level**, decided from `detections.pkl` only, never from tracker
  output:
  * **D1 no detection:** no BEVFusion box of any class within 2 m of the GT
    centre, at any score.
  * **D1b wrong class:** boxes within 2 m, none of the GT class.
  * **D2a filtered:** the best same-class box within 2 m has score < 0.1
    (`det_score_min`), so it never enters the tracker.
* **Tracker / crowd level**, when a same-class detection ≥ 0.1 exists within 2 m:
  * **T2b low-score output:** an E2 output of the class is within 2 m but its
    score is < 0.3. The track exists, but its reported score is below the
    operating point.
  * **T2c below birth:** a detection in [0.1, 0.2) with no output nearby. Too
    weak to start a track (C4 `high_score` = 0.2), and no existing track took
    it.
  * **T3 taken by neighbour:** a ≥ 0.3 output lies within 2 m, but the
    benchmark's own one-to-one matching (recomputed exactly) assigns it to
    another GT.
  * **T4 lifecycle:** a detection ≥ 0.2 but no output nearby.
  * **T5 other.**

GT is used only to label the analysis.

## 2. Results

### 2.1 Categories (214 missing ends; `results/checkpoint_5/phase_13/occlusion_failures_E2_val23.json`)

| Category | Ends | Share | Pedestrian / bicycle / motorcycle |
|---|---:|---:|---:|
| **D1** BEVFusion has no box | 6 | 2.8 % | 4 / 1 / 1 |
| **D1b** only wrong-class boxes | 2 | 0.9 % | 1 / 1 / 0 |
| **D2a** own box < 0.1, filtered before tracking | 51 | **23.8 %** | 26 / 21 / 4 |
| **T2c** own box 0.1–0.2, no track started | 16 | 7.5 % | 9 / 7 / 0 |
| **T2b** track present, output score < 0.3 | 99 | **46.3 %** | 87 / 9 / 3 |
| **T3** confident box belongs to a neighbour | 40 | **18.7 %** | 40 / 0 / 0 |
| T4 lifecycle / T5 other | 0 | 0 % | |
| **Detector level (D1 + D1b + D2a)** | **59** | **27.6 %** | |
| **Tracker / crowd level (T2b + T2c + T3)** | **155** | **72.4 %** | |

Figure: `outputs/checkpoint_5/phase_13/occlusion_failure_categories.png`.

**Best own BEVFusion score at the missing end** (same class, ≤ 2 m):

| Score | Ends |
|---|---:|
| none | 8 |
| < 0.05 | 35 |
| 0.05–0.1 | 16 |
| **0.1–0.2** | **45** |
| **0.2–0.3** | **70** |
| 0.3–0.5 | 17 |
| ≥ 0.5 | 23 |

The 40 ends with a box ≥ 0.3 are all T3: the box belongs to a neighbour.

**What the categories mean.**

* **T2b (99).**
  * The detector *does* see the person, with its best own box at 0.1–0.3
    (median output score 0.24).
  * E2 *does* keep a track there. Statuses of the low-score outputs: 76
    matched, 21 new, 19 reactivated, 33 coasted.
  * But E2 reports the detection's score as the track score, so the output
    is invisible at the 0.3 operating point.
* **T3 (40), all pedestrians.**
  * In 30 of 40 a same-class GT stands < 1 m away.
  * In 38 of 40 there are ≥ 2 boxes within 2 m.
  * The confident boxes belong to the neighbours; the occluded pedestrian has
    no confident box of its own. This is crowd occlusion: the detector
    resolves the visible neighbours, not the hidden person.
* **D2a (51).** Median best score 0.021; only 16 of 51 are ≥ 0.05. These are
  effectively detector misses at the tracker's input. Bicycles are over-represented.

Context of the missing ends: they sit at the edge of visibility.

* Median in-box LiDAR points: 1–3 for every category except D1 (3.5).
* Median range: 29–37 m.
* By construction every end has ≥ 1 point and visibility level ≥ 2.

### 2.2 For comparison: identity errors at occlusion (E2, val-23)

| Class | Events | Both ends tracked | Same id | **Wrong id** | **No track at an end** |
|---|---:|---:|---:|---:|---:|
| all VRU | 319 | 174 | 157 | **17** | **145** |
| pedestrian | 284 | 168 | 152 | 16 | 116 |
| bicycle | 25 | 3 | 3 | 0 | **22** |
| motorcycle | 10 | 3 | 2 | 1 | 7 |

**Missing coverage outnumbers wrong re-identification about 8.5 to 1.**
Bicycles are almost never tracked across an occlusion: 22 of 25 events have no
track at an end.

### 2.3 Examples (scene, frame index in the scene, end, class, GT instance, LiDAR points, best own score, nearby E2 outputs)

| Category | Example |
|---|---|
| D1 | scene-0014 f38 (after), bicycle, GT `ce6d7d00…`, 1 pt, no box; scene-0016 f32 (before), pedestrian, `71bac8cb…`, 1 pt, no box |
| D1b | scene-0093 f8 (before), pedestrian, `dd369aa5…`, 4 pts, only other-class boxes; scene-0098 f14, bicycle, `fb1021bf…` |
| D2a | scene-0003 f0 (before), pedestrian, `069a7d89…`, 1 pt, best 0.037, no output; scene-0003 f19 (after), pedestrian, `c4655acf…`, best 0.034, coasted track **41** at score 0.054 |
| T2c | scene-0003 f2 (before), pedestrian, `a721d524…`, 1 pt, best 0.193, no track; scene-0003 f22, pedestrian, `ed71fa49…`, best 0.149 |
| T2b | scene-0003 f6 (after), pedestrian, `a721d524…`, best 0.275, tracks **32** (0.275, matched) and **34** (0.213); scene-0003 f3, pedestrian, `069a7d89…`, new track **32** at 0.212 |
| T3 | scene-0003 f7 (before), pedestrian, `ed71fa49…`, 1 pt, outputs 32 (0.44, matched to a neighbour), 34 (0.12), 37 (0.24); scene-0016 f10 (after), pedestrian, `bb5df40e…`, outputs 115 (0.23) and 117 (0.71, matched to a neighbour) |

Up to four examples per category are in the JSON (`examples`), and every end
is listed (`ends`).

## 3. Limitations

* **Operating point.** The event benchmark uses the 0.3 operating point. The
  official AMOTA sweeps score thresholds, so part of T2b is credited at lower
  thresholds there. The 0.3 view is what a downstream consumer at a fixed
  threshold sees.
* **Category order.** "Detector level" means the detector's *own* box for
  that person is absent or below the tracker input; this is decided purely
  from detections. T2b / T2c are low-confidence detections that the tracker
  handles but reports weakly. Their root cause is shared between detector
  confidence and the score-reporting policy.
* **Data.** val-23 only: one detector run, 23 heavily analysed scenes, and
  only 25 bicycle and 10 motorcycle occlusion events.
* **Matching assumptions.** 2 m centre matching and nearest-box attribution
  can misattribute in very dense groups. T3 is computed with the benchmark's
  exact matching.

## 4. Conclusion and proposed next direction

* **Bottleneck.** Coverage at the moments of partial visibility. **78 % of
  missing ends (166 of 214) have a detection of the person, but with score
  < 0.3.**
  * 115 of them are in [0.1, 0.3), so the tracker has them; 51 are below 0.1.
  * 19 % are crowd occlusions (a neighbour owns the confident box).
  * Only 3.7 % are outright detector blindness or class confusion.
* **Re-identification is not the bottleneck** for occlusion: 17 wrong ids vs
  145 events without coverage.

Mapping onto the three candidate directions:

| Direction | Evidence for | Priority |
|---|---|---|
| **Improve BEVFusion** (recall / confidence of partially visible VRUs) | 78 % of missing ends have own score < 0.3; bicycles are almost never covered across occlusion | **1 (root cause)**, but needs training |
| **Multi-hypothesis tracking for crowds** | 19 % of missing ends are crowd occlusions; 54 % of pedestrian identity changes are crowd confusions (Checkpoint 4) | 2 |
| **Soft H2-assisted reactivation** | wrong re-ID at occlusion is only 17 events | 3 |

### Proposed experiments (designed only, not implemented)

All are selected on train-61 (or other train-split scenes) and evaluated
**once** on the frozen val-new batch (Phase 12). Every experiment reports:

* official AMOTA / IDS / FRAG;
* IDF1 at score ≥ 0.3;
* occlusion events: conditional and end-to-end;
* false positives.

1. **X1 — Track-confidence reporting** (no training; tracker output policy).
   * The output score of a *confirmed* track becomes
     max(detection score, α·EMA of the track's past detection scores), with
     α ≤ 1, for tracks with ≥ k hits.
   * Targets T2b (46 %).
   * Grid: α ∈ {0.5, 0.75, 1.0}, k ∈ {2, 3}.
   * Main risk: more false positives from confident-but-wrong tracks, so FP
     and precision at 0.3 are watched.
2. **X2 — Association-only use of 0.05–0.1 detections.**
   * Low-score detections may update an existing confirmed track (never start
     one).
   * Targets the 16 D2a ends at 0.05–0.1 and keeps tracks alive.
   * Grid: `det_score_min` ∈ {0.05, 0.075}.
3. **X3 — BEVFusion improvement study** (training; needs approval and a compute
   plan).
   * Measure detector recall vs visibility level and LiDAR points on train
     scenes.
   * Then test either a temporal multi-frame BEV input to the detection head,
     or fine-tuning on low-visibility VRUs.
   * Check feasibility on the 6 GB GPU first: frozen backbones, head-only
     fine-tuning.
   * Targets D2a, T2c and the root cause of T2b.
4. **X4 — MHT / delayed commitment in crowds.**
   * Keep competing hypotheses for a few frames where a confident box sits
     between two tracks.
   * Targets T3 and the Checkpoint-4 neighbour swaps.
5. **X5 — Soft H2 reactivation** (low priority for occlusion): H2 as a soft
   cost only in the reactivation pass.

**Recommended order.**

1. X1 and X2: zero training, cheap, directly test 54 % of the missing ends.
2. Download val-new batch 1 (Phase 12, pending approval) to evaluate them
   independently.
3. Then X3 (detector) if coverage remains the bottleneck, and X4 for crowds.
