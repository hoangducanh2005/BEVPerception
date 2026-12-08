# Research brief: VRU tracking on nuScenes — results so far and decision context

Audience: an agent asked to propose the next research direction for this
repository. The brief is self-contained. Every number was produced in this
repository with the official nuScenes devkit. Detailed evidence is in
`reports/phase_00_audit.md` … `reports/phase_05_evaluation.md` and
`reports/final_technical_report.md`. As of 2026-11-28 the latest commit is
`650c572` on branch `checkpoint-2-vru-tracking`.

## 1. Goal and scope

* **Task.** 3D detection and multi-object tracking of vulnerable road users
  (VRU: pedestrian, bicycle, motorcycle) from 6 cameras + LiDAR on nuScenes.
* **Out of scope.** Motion prediction, occupancy and planning.
* **Original research question.** Can a learned, UniAD-style query-based
  tracker (TrackFormer) on top of a strong camera-LiDAR detector (BEVFusion)
  beat a classical Kalman/Hungarian tracker on the same detector?

## 2. Data, splits, hardware, constraints

| Item | Value |
|---|---|
| nuScenes-mini | `/home/anhhd/dataset/nuscenes-mini`: 10 scenes. **mini_train** = 8 scenes (scene-0061, 0553, 0655, 0757, 0796, 1077, 1094, 1100; 323 keyframes). **mini_val** = scene-0103, scene-0916 (81 keyframes). |
| nuScenes trainval (partial) | Only blob `v1.0-trainval01` is on disk: `/media/anhhd/New Volume/nuscenes`, mounted read-only. It holds 84 complete scenes, excluding the mini scenes: **61 official train-split** and **23 official val-split**. Full nuScenes has 700 train and 150 val scenes across 10 blobs; downloading more needs the user's approval. |
| Test sets | **mini_val** (2 scenes, 81 keyframes). **val-23** (scene-0003, 0012–0018, 0035, 0036, 0038, 0039, 0092–0102; 914 keyframes). Both are official val-split, so BEVFusion never trained on them. They do not overlap each other or any training set used here. val-23 is the more reliable of the two. |
| GT per test set (devkit counts, one per object per keyframe) | mini_val: pedestrian 1,088, bicycle 41, motorcycle 224, car 2,188. val-23: pedestrian 5,774, bicycle 558, motorcycle 110, car 7,077. |
| Hardware | RTX 4050 Laptop, **6 GB** VRAM; **15 GB RAM**. The devkit tracking eval OOMs on full trainval metadata, so val-23 is evaluated on a verbatim 23-scene metadata subset (`v1.0-val23-trainval`, `artifacts/checkpoint_2/nuscenes_slim`). |
| Disk | Fused-BEV caches: 104 GB for trainval (3,337 keyframes × 33 MB fp16 `[512,180,180]`) and 13 GB for mini, about 1.3 GB per scene. Disk is a binding constraint for adding scenes in the current cache-based design. |
| Protocol rules | Never tune or select on mini_val or val-23. Thresholds and epochs are fixed a priori or chosen on train scenes. No large downloads without approval. Report only devkit-measured numbers. |

## 3. Metrics

* **AMOTA** (devkit `tracking_nips_2019`): for each class, the mean of
  recall-normalised MOTA (MOTAR) over 40 recall thresholds in [0.1, 1].
  * At recall r: `MOTAR = max(0, 1 − (IDS + FP + FN − (1−r)·P) / (r·P))`,
    where P is the number of GT objects.
  * Penalises misses, false positives and ID switches. Recall levels a
    tracker never reaches score 0.
  * A match requires the same class and a ground-plane centre distance
    ≤ 2 m.
  * Range is 0–1, higher is better.
* **7 tracking classes:** car, truck, bus, trailer, pedestrian, motorcycle,
  bicycle.
  * "Overall AMOTA" is their mean.
  * Evaluation ranges: 50 m for vehicles, 40 m for VRUs. Only GT with at
    least one LiDAR or radar point counts. Bicycles and motorcycles in bike
    racks are filtered out.
* **VRU AMOTA** = mean of the pedestrian, bicycle and motorcycle AMOTA. This
  is our own aggregate.
* **AMOTP:** average position error in m, lower is better. **IDS:** ID
  switches. **FRAG:** track fragmentations.
* **Detection metrics** (devkit `detection_cvpr_2019`, 10 detection
  classes): mAP, NDS, mATE (m), mAVE (m/s). VRU mAP = mean AP of the 3 VRU
  classes.
* **Diagnostic failure counts** come from our own script
  (`scripts/cp2_failure_analysis.py`), not the devkit. Rules: score ≥ 0.3,
  2 m matching, VRU GT with ≥ 1 point within 40 m, same rules for every
  method. Its ID-switch definition differs from the devkit's.

## 4. Shared front end (identical for every method below)

**BEVFusion** (mmdet3d 1.4, env `ai_core`) is used **as-is, not retrained**.
The checkpoint is a demo conversion,
`/media/anhhd/New Volume/navsim_workspace/checkpoints/bevfusion_demo_mmdet3d.pth`,
trained by its authors on the nuScenes train split.

Config:
`projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py`.

* **Camera branch:** Swin-T → GeneralizedLSSFPN → DepthLSSTransform
  (lift-splat), giving an 80-channel camera BEV.
* **LiDAR branch:** a sparse voxel encoder (0.075 m voxels) on the
  keyframe + 9 sweeps, giving a 256-channel LiDAR BEV.
* **Fusion:** ConvFuser (concatenation + conv) → SECOND BEV backbone →
  SECONDFPN. The neck output `pts_neck` is the fused BEV used downstream:
  `[512, 180(x), 180(y)]`, 0.6 m cells, ±54 m.
* **Head:** TransFusion, giving 200 proposals per frame (box, class over 10
  detection classes, score, velocity).
* **Box conversion:** the checkpoint emits a legacy box convention (w/l
  swapped, old yaw, gravity-centre z), converted by `legacy_to_v1_boxes`.
* **Checkpoint-1 input bugs, fixed in checkpoint 2:**
  * no LiDAR sweeps;
  * stale camera images (every frame used frame 0's images);
  * per-camera ego pose ignored;
  * wrong BEV axis convention.

  Fixing them took VRU mAP on mini_val from 0.348 to 0.743.
* **Detection quality:** mini_val mAP 0.587 / NDS 0.589 / VRU mAP 0.743;
  val-23 mAP 0.653 / NDS 0.693 / VRU mAP 0.761. These are consistent with
  published BEVFusion results.

## 5. Methods compared

### A — BEVFusion + Kalman/Hungarian (classical, no learning)

* **Trainable parameters:** none.
* **State and frame:** constant-velocity Kalman filter `[x, y, vx, vy]`, run
  in the global frame, so ego motion is removed by construction.
* **Measurement:** the detected centre plus BEVFusion's predicted velocity.
  σ_pos = 0.5 m, σ_vel = 1 m/s. Process noise per class: pedestrian 2,
  bicycle 3, motorcycle 4 m/s².
* **Association:** Hungarian on centre distance, with cross-class pairs
  forbidden. Per-class gates: pedestrian 1.5, bicycle 3, motorcycle 4,
  car 4, truck 4, bus 5.5, trailer 3 m.
* **Two passes, ByteTrack-style:** pass 1 uses detections with score ≥ 0.3;
  pass 2 matches the remaining tracks to detections with score 0.1–0.3.
* **Lifecycle:** a new track from each unmatched detection with score ≥ 0.3.
  Unmatched tracks coast for up to 3 frames (1.5 s), then are deleted.
* **Output:** matched tracks only; tracking score = detection score.
* **Code:** `src/bevdrive/tracking/mot_baseline.py`,
  `scripts/cp2_track_baseline.py`.
* **A-tuned:** identical, except `high_score` = 0.2 and coasted tracks are
  also reported (score × 0.5^misses). Both values were chosen by a grid on
  **mini_train**.

### B — BEVFusion + temporal BEV + TrackFormer (learned), trained on mini_train

The tracking stack is a plain-PyTorch port of UniAD's (`src/bevdrive/trackformer/`).

1. **Temporal BEV** (`src/bevdrive/temporal/bev_alignment.py`).
   * Keeps the previous 2 fused BEV maps and warps each into the current
     frame with ego poses (`T_prev⁻¹ · T_cur`).
   * Aggregates them with a motion gate:
     `w_k = 0.5^k · valid · σ(10·(cos(F_t, F̂_{t−k}) − 0.6))`.
   * The result is a 512-channel context map.
2. **BEVAdapter** (new, trained from scratch).
   * Input: concatenation of the current BEV and the context map, 1,024
     channels.
   * Layers: GroupNorm → 1×1 conv → GN-ReLU → 3×3 conv → GN-ReLU → 1×1
     conv, giving 256 channels.
   * Then a metric resample to UniAD's 200×200 grid (0.512 m, ±51.2 m,
     `yx` layout) plus UniAD's learned positional encoding.
3. **Detection queries.** One query per BEVFusion proposal (≤ 200, score
   ≥ 0.02); UniAD's 900 learned queries are **not** used.
   * Query position = MLP(sine embedding of the proposal centre).
   * Query content = MLP of: the BEV feature sampled at the proposal centre,
     the class one-hot, the detector score, and the box code (log l/w/h,
     sin/cos yaw, vx, vy).
4. **Track queries.** Surviving queries from t−1 are carried over, with
   reference points moved by ego motion + velocity·Δt (`velo_update`).
5. **Decoder:** UniAD's 6-layer deformable DETR3D-style decoder
   (`CustomMSDeformableAttention`, 256-d), with iterative box refinement and
   per-layer class and box heads (10 classes).
6. **Temporal query modules:** UniAD's QIM (query interaction) and
   MemoryBank (memory length 4).
7. **Lifecycle (UniAD defaults):**
   * birth when score ≥ 0.4;
   * a track goes to sleep when its score is < 0.35;
   * deleted after 5 missed frames.
   * No Kalman filter or Hungarian matching at inference. Identity is
     carried by the query.
8. **Loss:** UniAD's ClipMatcher, i.e. per-frame Hungarian matching of new
   queries to GT plus fixed assignment for tracked IDs. Focal classification
   loss ×2, L1 box loss ×0.25, box-code weights 1.0 except velocity 0.2.
9. **Initialisation:** 270 tensors from UniAD stage 1
   (`uniad_base_track_map.pth`): decoder, QIM, MemoryBank and heads. New:
   the BEVAdapter and the proposal encoders.
10. **Port validation:** fed UniAD's own BEVFormer features, the port
    reproduces UniAD's tracker:
    * 99.4 % identical track IDs;
    * AMOTA 0.488 vs 0.486.
11. **Training recipe:**
    * 3-frame clips; AdamW with lr 2e-4 for new parameters and ×0.1 for
      UniAD-initialised ones; weight decay 0.01.
    * 200-step warm-up, then cosine decay; gradient clip 35; seed 0.
    * QIM false-positive ratio 0.3, random drop 0.1.
    * BEV features are pre-computed caches; BEVFusion receives no gradient.
12. **B's data:** **mini_train only (8 scenes, 323 keyframes), 12 epochs,
    32 min.** A threshold grid on mini_train picked the UniAD defaults
    (0.4 / 0.35), so "B tuned" = B.

### B-noTemp — ablation of B

Same as B, but the context input is zeroed and the adapter sees only the
current BEV. Separately trained on mini_train.

### B-large — B with more data (the only change)

* **Unchanged:** code, architecture, hyper-parameters, lifecycle thresholds
  and UniAD initialisation are identical to B.
* **Data:** **69 scenes = 61 trainval01 train-split + 8 mini_train (2,746
  keyframes, 2,608 clips per epoch).**
* **Training:**
  * 4 epochs fixed a priori; the final checkpoint is used.
  * 86 min at 0.49 s/step, 2.8 GB peak.
  * Train loss per epoch 4.27 / 3.17 / 2.85 / 2.67, **still decreasing**.
* **Track-query match ratio:** about 0.50 throughout, near its ceiling
  (≈0.67) because the first frame of each clip has no track queries.
* **Thresholds not re-tuned.** B-large saw every available train scene, so
  no unseen train scene is left for tuning without bias.
* **Checkpoint:** `artifacts/checkpoint_2/phase_04/train_large_temporal/final.pth`.

### Reference — UniAD-B stage 1 (external, camera-only)

The official UniAD checkpoint: BEVFormer camera-only BEV with its own
TrackFormer, 900 learned queries, trained on 700 scenes. Evaluated on
mini_val with the same devkit; run in `~/GIT/UniAD`.

## 6. Results

### 6.1 Tracking on val-23 (23 scenes, 914 keyframes) — primary evidence

| Method | AMOTA | AMOTP ↓ | Recall | IDS | FRAG | Ped AMOTA (IDS) | Bicycle AMOTA | Moto AMOTA | **VRU AMOTA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.589 | 0.684 | 0.774 | 123 | 103 | 0.752 (67) | 0.519 | 0.606 | 0.626 |
| A-tuned (on mini_train) | **0.619** | **0.584** | **0.817** | 143 | **88** | **0.793** (80) | **0.567** | **0.643** | **0.668** |
| B (8 scenes) | 0.536 | 0.849 | 0.619 | 131 | 129 | 0.604 (86) | 0.332 | 0.519 | 0.485 |
| B-large (69 scenes) | 0.584 | 0.867 | 0.656 | 146 | 117 | 0.670 (121) | 0.548 | 0.618 | 0.612 |

Non-VRU classes on val-23, AMOTA (IDS):

| Method | Car | Truck | Bus | Trailer (26 GT) |
|---|---:|---:|---:|---:|
| A | 0.787 (54) | 0.614 (1) | **0.846** (0) | 0.000 |
| B | 0.775 (39) | 0.452 (6) | 0.723 (0) | **0.347** |
| B-large | **0.807 (24)** | **0.628** (0) | 0.817 (1) | 0.000 |

### 6.2 Tracking on mini_val (2 scenes, 81 keyframes)

| Method | AMOTA | AMOTP ↓ | Recall | IDS | FRAG | Ped (IDS) | Bicycle | Moto (IDS) | **VRU AMOTA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.741 | 0.626 | 0.767 | 26 | 26 | 0.856 (4) | 0.475 | 0.697 (1) | 0.676 |
| A-tuned | **0.782** | **0.525** | **0.805** | 28 | 30 | **0.862** (6) | **0.550** | **0.767** (2) | **0.726** |
| B | 0.530 | 0.987 | 0.619 | 32 | 35 | 0.673 (11) | 0.000 | 0.289 (0) | 0.321 |
| B-noTemp | 0.557 | 0.959 | 0.630 | 31 | 27 | 0.709 (17) | 0.000 | 0.294 (0) | 0.334 |
| B-large | 0.697 | 0.719 | 0.733 | **14** | **11** | 0.722 (7) | 0.408 | 0.548 (2) | 0.559 |
| UniAD-B stage 1 (camera-only) | 0.486 | 1.088 | 0.653 | 38 | 22 | 0.532 (28) | 0.148 | 0.454 (5) | 0.378 |

mini_val has only 41 bicycle GT (about 3 instances), so per-class numbers
there are noisy.

### 6.3 Detection quality of each method's output boxes

For A this is BEVFusion's raw output. For B the boxes are the decoder's
top-300 query outputs, after its learned re-scoring and re-classification.

| Method | val-23 mAP / NDS | val-23 Ped / Bike / Moto AP | **val-23 VRU mAP** | mini_val VRU mAP |
|---|---:|---:|---:|---:|
| BEVFusion (A's boxes) | **0.653 / 0.693** | **0.905 / 0.682 / 0.696** | **0.761** | 0.743 |
| B decoder | 0.536 / 0.612 | 0.786 / 0.300 / 0.580 | 0.556 | 0.478 |
| B-large decoder | 0.602 / 0.644 | 0.840 / 0.646 / 0.680 | 0.722 | 0.711 |
| B-noTemp decoder | — | — | — | 0.444 |
| UniAD-B stage 1 | — | — | — | 0.424 |

### 6.4 Pedestrian failure breakdown on val-23 (diagnostic counts, 5,145 GT within 40 m)

| | A | B | B-large |
|---|---:|---:|---:|
| TP | 4,013 | 3,885 | **4,065** |
| ID switch (consecutive frames) | **135** | 331 | 221 |
| Re-ID failure after a gap | **115** | 177 | 153 |
| Fragmentation | 268 | 211 | **179** |
| Miss, occluded (visibility ≤ 40 % or < 5 points) | 960 | 935 | **793** |
| Miss, visible | **172** | 325 | 287 |
| False positive | **631** | 1,540 | 1,408 |

Bicycle (522 GT): A has TP/FP 255/35 and fragmentation 28; B-large has
TP/FP 321/94 and fragmentation 10.

### 6.5 Generalisation, ablations and runtime

* **Overfitting of mini-trained B.** On its own training scenes (mini_train)
  B scores AMOTA 0.851 and A scores 0.766. On mini_val the scores are B
  0.530 and A 0.741. B-large was not evaluated on its training scenes.
* **Temporal BEV (Phase 2).** The alignment is verified: static-object
  centre reprojection error is 2.9 cm mean, and static-object feature cosine
  goes from 0.41 to 0.87 after warping. Feeding the aggregated BEV to
  BEVFusion's own detection head gives mini_val VRU mAP 0.746 with gating
  vs 0.540 with naive mean, against 0.743 without temporal context. Gating
  prevents moving-object smearing but adds no measurable gain. In tracking,
  B vs B-noTemp is within noise (0.530 vs 0.557).
* **A ablations** (mini_val, diagnostic only; not used for selection):
  * without detector velocity: 0.726;
  * without coasting: 0.723;
  * reporting coasted tracks: 0.767;
  * single-pass association: 0.770, but IDS rise from 26 to 49.
* **Runtime** (live end-to-end, RTX 4050, fp32, batch 1):
  * A: about 615 ms/frame (1.63 FPS), of which BEVFusion 425 ms and KF
    4.6 ms on CPU.
  * B: 673 ms/frame (1.49 FPS), of which temporal BEV 12 ms and TrackFormer
    31 ms on GPU.
  * Peak GPU memory is about 2.6 GB for both.
  * UniAD-B stage 1 takes about 1.5 s/frame with 4.0 GB peak.

## 7. Findings supported by the evidence

1. **The detector dominates VRU tracking quality.** BEVFusion with correct
   inputs is strong (val-23 VRU mAP 0.761). A simple KF tracker on it
   reaches val-23 VRU AMOTA 0.626, or 0.668 with thresholds tuned on train.
   Both BEVFusion-based pipelines beat camera-only UniAD by a wide margin.
2. **Data scale is the main lever for the learned tracker.** Going from 8
   to 69 training scenes, with nothing else changed:
   * val-23 VRU AMOTA: 0.485 → 0.612;
   * bicycle AMOTA: 0.332 → 0.548;
   * decoder VRU mAP: 0.556 → 0.722.
   Training loss was still falling, and 61 of 700 train scenes were used.
3. **B-large and A are about level overall on val-23** (0.584 vs 0.589, both
   with a-priori thresholds).
   * B-large is better on bicycle, motorcycle, car (24 vs 54 IDS) and truck.
   * It is worse on pedestrians (0.670 vs 0.752). Pedestrians are about 90 %
     of VRU GT, so VRU AMOTA is 0.612 vs 0.626.
   * A-tuned is still best on both test sets.
4. **B's consistent advantage** across both test sets and both training
   sizes: fewer fragmentations and fewer occluded misses, thanks to
   persistent queries and 5-frame sleep.
5. **B's consistent weakness:** learned re-scoring and re-classification
   of proposals.
   * The decoder output is worse than its own BEVFusion input (VRU mAP 0.722
     vs 0.761).
   * About 2.2× A's pedestrian false positives, and more pedestrian ID
     switches in dense groups.
   * Duplicate or wrong-class emissions, e.g. a pedestrian also emitted as a
     motorcycle.
6. **The temporal BEV is correct but adds nothing measurable** to tracking
   in the regimes tested.

## 8. Caveats and threats to validity

* **Single seed** (0), with no confidence intervals or repeated runs.
  Differences of about 0.01–0.02 AMOTA (for example B-large vs A overall)
  should be treated as ties.
* **Test sets are partial.** val-23 is 23 of 150 val scenes, with only 110
  motorcycle GT. mini_val is 2 scenes.
* **Uneven tuning in the comparison.** A-tuned had thresholds chosen on
  mini_train. B-large's thresholds are UniAD defaults and have not been
  tuned on held-out train scenes.
* **Short training.** B-large trained for only 4 epochs, against 6–20+ for
  UniAD stages, and stopped while the loss was still decreasing.
* **Detector checkpoint.** BEVFusion is a demo conversion with a corrected
  legacy box convention, not an official mmdet3d-1.x checkpoint. It is the
  same for all methods.
* **UniAD QIM deviation.** QIM uses a 1 m distance survival criterion
  instead of UniAD's 3D IoU > 0.5.

## 9. Not yet tried

* B with thresholds tuned on train scenes held out from its training.
* A detection-score prior in B: initialise each query's class logit from
  `logit(BEVFusion score)` and learn a residual. This directly targets the
  re-scoring weakness.
* Longer training (more epochs), more train scenes (blobs 02+), or
  multi-seed runs.
* Hybrid designs, e.g. A's detection boxes and scores with B's query
  persistence or embeddings for association, occlusion recovery or re-ID.
* Appearance or re-ID cues for A (long occlusions > 1.5 s end tracks).
* Training without BEV caches (online BEVFusion forward, possibly fp16) to
  remove the 1.3 GB/scene disk cost.
* Flow- or object-guided temporal warping; history > 2; learned temporal
  fusion inside BEVFusion.
* Night/rain subsets, cross-camera handoff analysis, fp16/TensorRT latency.

## 10. Candidate next steps already proposed (for the agent to evaluate, not decisions)

| # | Step | Cost | Rationale |
|---|---|---|---|
| 1 | Retrain B with about 6 of 61 train scenes held out. Add the detection-score prior. Tune birth/filter thresholds on the held-out scenes, then evaluate once on val-23. | About 1.5 h train + 0.5 h tune/eval | Fixes the comparison fairness (B tuned vs A-tuned) and targets the pedestrian false positives |
| 2 | Train longer, e.g. 8 epochs | About 3 h | Loss still decreasing |
| 3 | More data: download blobs 02+ | About 1.3 GB disk per scene with caching; needs approval | Strongest lever observed so far; disk-limited |

## 11. Where things are

| What | Path |
|---|---|
| Comparison tables (machine-readable) | `results/phase_05/comparison_val23.{md,json}`, `results/phase_05/comparison_mini_val.{md,json}` |
| Devkit outputs per method | `results/phase_05/*_track/`, `results/phase_05/*_det/`, `results/phase_03/kf_default/`, `results/phase_04/main_temporal_track/` |
| Failure counts | `results/phase_05/failures_*.json` |
| Charts | `outputs/phase_05/amota_comparison.png`, `outputs/phase_05/pedestrian_errors.png` (`scripts/cp2_plot_comparison.py`) |
| Training logs and curves | `artifacts/checkpoint_2/phase_04/train_large_temporal/` (`train_log.jsonl`, `train_steps.jsonl`, `loss_curve.png`) |
| Code | `src/bevdrive/{perception,temporal,tracking,trackformer,evaluation}/`, `scripts/cp2_*.py` |
| Reports | `reports/phase_00_audit.md` … `phase_05_evaluation.md`, `reports/final_technical_report.md`, `docs/handoff/checkpoint_2.md` |
