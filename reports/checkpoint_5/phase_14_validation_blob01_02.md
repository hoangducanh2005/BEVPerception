# Phase 14 — Frozen trackers on every val scene of trainval blobs 01 + 02

Status: **done**. Evaluation only.

* No tracker setting, threshold or configuration was changed or chosen.
* No data was downloaded, deleted or written into the dataset folders.

## 1. Why and what

* **Context.** Disk space allows only the two trainval archives already on the
  machine:
  * 01 on the data disk;
  * 02 in `~/dataset/nuscenes_2`.
* **Objective.**
  * Verify that the two archives join up into one dataset.
  * Re-run the full detection → tracking → evaluation pipeline on **all 31
    official val scenes** they contain.
  * Compare the three frozen reference trackers. Every row is matched to a
    reference by **official AMOTA**: score threshold *s* is the minimum score
    a reported box must have to be kept, and the official metric sweeps *s*.
    * **C0**: Kalman tracker with the Checkpoint-3 fixes.
    * **C4**: calibrated Mahalanobis gate + lost-track stage.
    * **E2**: C4 for pedestrians, C0 for bicycles and motorcycles. So E2 is
      identical to C0 on bicycles / motorcycles and to C4 on pedestrians.

**Command (reproducible):**

```bash
python scripts/cp5_check_blob_contiguity.py --blob 01="/media/anhhd/New Volume/nuscenes" \
    --blob 02=/home/anhhd/dataset/nuscenes_2 --out-json results/checkpoint_5/val_blob0102/contiguity.json
python scripts/cp5_run_val_blob0102.py          # steps 1-10; --from-step N / --only-step N to resume
```

**Separate folders for this experiment:**

* `results/checkpoint_5/val_blob0102/`: metrics, diagnostics, `summary.md`.
* `artifacts/checkpoint_5/val_blob0102/`: detections, tracker outputs, slim
  devkit metadata, and the symlink data root for blob 02.

Total about 0.6 GB.

## 2. Are archives 01 and 02 contiguous? Yes

Source: `contiguity.json`. Every file under `samples/` and `sweeps/` (all
sensors) was mapped to its scene through `sample_data.json`.

| Check | 01 | 02 |
|---|---|---|
| scene.json indices | 0–84 | 85–169 |
| files / expected | 258,107 / 258,107 | 259,566 / 259,566 |
| files unknown to the metadata | 0 | 0 |
| files present in both archives | 0 | 0 |

* **No scene is split across the boundary.** Zero `prev` pointers cross a
  scene boundary, so no scene needs files from the other archive.
* **The boundary is continuous in driving time too.** Scene-0102 (last of 01)
  and scene-0103 (first of 02) belong to the same drive log, 3.6 s apart.

**Important caveat.**

* **All 8 val scenes of archive 02** (scene-0103 … 0110, 317 keyframes) come
  from **one drive log**, `n008-2018-08-01-15-16-36-0400` (Boston).
* **11 of the 23 val-23 scenes** come from the same log.
* So the 8 "new" scenes are new moments of an already-seen drive, not a new
  environment. Of the 31 scenes, 19 come from this one drive.

## 3. Reproducibility of the earlier results

| Check | Result |
|---|---|
| BEVFusion boxes, val-23, re-run vs Checkpoint-2 cache (boxes ≥ 0.1, same class, one-to-one) | 29,848 of 29,855 matched (99.98 %). Centre difference median 0.2 mm, p99 3 mm. Score difference median 7e-5, p99 0.002. Only 15 / 914 frames bit-identical (GPU non-determinism) |
| BEVFusion boxes, scene-0103 vs the nuScenes-mini cache | 2,175 / 2,176 matched; same size of differences |
| Tracking metrics, val-23 | C0 0.6741 vs 0.6742, C4 0.6648 vs 0.6649, E2 0.6803 vs 0.6804 VRU AMOTA. VRU IDS identical (56 / 52 / 49) |
| Identity metrics, val-23 | Pedestrian IDF1 identical (C0 0.8074, C4 / E2 0.8115) |
| Occlusion events, val-23 | Identical (E2: 319 events, 174 both ends, 17 wrong id, 145 without a track at an end) |

* Earlier Checkpoint 2–4 numbers are reproduced by the new pipeline to
  ≤ 0.0002 AMOTA.
* The Phase-13 failure categories move by 3 ends (D2a 51 → 54, T2b 99 → 96),
  because a few detection scores sit on the 0.1 threshold.

## 4. Results

### 4.1 Official tracking metrics

Official nuScenes devkit, all 7 classes evaluated; VRU columns shown.
Source: `results/checkpoint_5/val_blob0102/summary.md`.

| Split | Scenes / keyframes | Method | VRU AMOTA | Pedestrian | Bicycle | Motorcycle | VRU IDS |
|---|---|---|---:|---:|---:|---:|---:|
| val-23 (blob 01) | 23 / 914 | C0 | 0.6741 | 0.7905 | 0.5683 | 0.6637 | 56 |
| | | C4 | 0.6648 | 0.8089 | 0.5603 | 0.6253 | 52 |
| | | **E2** | **0.6803** | 0.8089 | 0.5683 | 0.6637 | 49 |
| blob-02 val | 8 / 317 | **C0** | **0.7457** | **0.8716** | 0.5470 | 0.8184 | **7** |
| | | C4 | 0.7450 | 0.8492 | 0.5674 | 0.8184 | 11 |
| | | E2 | 0.7382 | 0.8492 | 0.5470 | 0.8184 | 11 |
| **all 31** | 31 / 1,231 | **C0** | **0.7016** | 0.8165 | 0.5701 | 0.7181 | 58 |
| | | C4 | 0.6874 | 0.8162 | 0.5626 | 0.6835 | 60 |
| | | E2 | 0.7015 | 0.8162 | 0.5701 | 0.7181 | 57 |

* IDS of the pooled split is not the sum of the parts: the devkit reports IDS
  at the score threshold of best MOTA, chosen per split.
* The 7-class AMOTA is not comparable across these splits. It is driven by
  rare classes: trailer has 26 GT boxes in val-23 (AMOTA 0.0) and 225 in the
  blob-02 scenes (0.708).

### 4.2 Per-scene paired comparison (pedestrian, E2 − C0)

Source: `per_scene/per_scene_pedestrian.json`. 28 of the 31 scenes contain
evaluable pedestrians.

| Scenes | Mean ΔAMOTA | E2 better / worse / tied |
|---|---:|---:|
| all 28 | **−0.0025, 95 % CI [−0.011, +0.006]** | 12 / 8 / 8; sign test p = 0.50 |
| val-23, Singapore (9) | +0.0079 | 5 / 1 / 3 |
| val-23, Boston drive n008 (11) | −0.0053 | 4 / 4 / 3 |
| blob 02, same Boston drive (8) | −0.0105 | 3 / 3 / 2 |

* C4 gives exactly the same pedestrian numbers as E2.
* E2 has 11 fewer pedestrian IDS in total over the 28 scenes.
* The two largest blob-02 scenes favour C0:
  * scene-0103, 682 GT: 0.903 vs 0.870;
  * scene-0104, 541 GT: 0.886 vs 0.860.

### 4.3 Identity at the 0.3 operating point (IDF1, py-motmetrics; not an official nuScenes metric)

| Split | Pedestrian IDF1 C0 / E2 | Pedestrian switches C0 / E2 | Bicycle IDF1 C0 = E2 / C4 |
|---|---|---|---|
| val-23 | 0.8074 / 0.8115 | 161 / 161 | 0.640 / 0.619 |
| blob-02 val | 0.8357 / 0.8286 | 35 / 40 | 0.676 / 0.654 |
| all 31 | 0.8156 / 0.8165 | 196 / 201 | 0.648 / 0.626 |

* Per-scene pedestrian IDF1, E2 vs C0: 7 better, 7 worse, 15 tied (29
  scenes); mean −0.001.

### 4.4 Occlusion and camera-handoff events (all VRU, E2)

| Split | Occlusion events | Wrong id | No track at an end | Handoff (camera change) same-id rate |
|---|---:|---:|---:|---:|
| val-23 | 319 | 17 | 145 | 97.0 % |
| blob-02 val | 119 | 6 (C0: 4) | 36 | 96.9 % |
| all 31 | 438 | 23 (C0: 17) | 181 | 97.0 % |

**Why E2 has no track at one end** (`occlusion_failures_E2.json`, Phase-13
categories):

| Split | Missing ends | Detector level (D1 + D1b + D2a) | Low-score track (T2b) | Below birth (T2c) | Crowd: box belongs to a neighbour (T3) |
|---|---:|---:|---:|---:|---:|
| val-23 | 214 | 62 (29 %) | 96 (45 %) | 16 (7 %) | 40 (19 %) |
| blob-02 val | 52 | 16 (31 %); 7 with no box at all | 16 (31 %) | 6 (12 %) | 14 (27 %) |
| all 31 | 266 | 78 (29 %) | 112 (42 %) | 22 (8 %) | 54 (20 %) |

## 5. What this means

1. **The two archives form one clean dataset.** They are contiguous, disjoint
   and complete, and the pipeline reproduces Checkpoint 2–4 exactly. The
   31-scene set can replace val-23 as the reference validation set.
2. **E2's advantage over C0 does not replicate.**
   * On val-23, E2 led C0 by +0.006 VRU AMOTA, all from pedestrians
     (+0.018).
   * On the 8 new scenes, C0 is better (+0.008 VRU, +0.022 pedestrian, fewer
     IDS).
   * Pooled over 31 scenes, C0 and E2 tie (0.7016 vs 0.7015).
   * Per scene, the difference is centred on zero, with a CI of ±0.01.
   * Read: the C4 machinery (calibrated gate, lost-track stage) helps in the
     Singapore scenes and slightly hurts in the Boston drive. On average it
     neither helps nor hurts.
   * **The three frozen trackers are equivalent within scene-to-scene noise.**
     Any future change must beat them by more than about 0.01 pedestrian
     AMOTA to be detectable at this data size.
3. **The Phase-13 diagnosis replicates.**
   * Identity errors at occlusion remain rare: 23 wrong ids vs 181 events
     without coverage over 31 scenes.
   * About 70 % of missing ends are low-score or crowd cases at the tracker
     level; about 30 % are detector misses.
   * Camera handoff stays at about 97 %.
   * The bottleneck is **coverage of partially visible VRUs**, not
     re-identification.

## 6. Limitations

* Only 7 truly new scenes, all from a drive already represented in val-23.
  No new city area. The per-scene CI is ±0.01 AMOTA.
* Bicycle and motorcycle results rest on few objects:
  * blob 02 has 150 bicycle and 74 motorcycle GT boxes;
  * across all 31 scenes, 25 + 2 bicycle and motorcycle occlusion events.
* BEVFusion is run once; GPU non-determinism changes ≤ 0.0002 AMOTA (§3).
* IDF1 uses a fixed 0.3 score threshold and 2 m matching; it is not an
  official nuScenes metric.

## 7. Suggested next steps (not started)

* **Use the 31 scenes as the evaluation set.** Make the 7 new scenes the only
  untouched part: report them separately and never use them for choices.
* **Selection data.** Archive 02 also has 77 *train-split* scenes. With
  train-61, that gives 138 scenes on which to choose settings for the
  Phase-13 experiments, e.g. X1 (track-confidence reporting) and X2
  (association-only use of 0.05–0.1 detections). Running detection-only
  BEVFusion on them takes about 30 min. Needs approval.
* **Simplify the default.** Since E2, C4 and C0 tie, C0 is the simpler
  default. Keep E2 / C4 only if a larger independent set shows a gain.
