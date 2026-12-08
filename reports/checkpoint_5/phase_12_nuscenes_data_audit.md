# Phase 12 — nuScenes data audit and validation-expansion plan

Status: **done (plan only)**. Nothing was downloaded, extracted or deleted.

## 1. Objective and method

**Objective.**

* Establish exactly which official nuScenes validation scenes are available.
* Find the archives that hold the missing ones and what they cost on disk.
* Design a detection-only BEVFusion pipeline for them.
* Freeze the new evaluation set before it is ever used.

**Method.** Read-only.

* `scripts/cp5_data_audit.py` reads the full `v1.0-trainval` metadata on the
  data disk and the official split lists (`nuscenes.utils.splits`).
* For every one of the 850 trainval scenes, it checks on disk exactly the
  files BEVFusion inference needs (what `cp2_detect.py --complete-only`
  requires):
  * the 6 camera and LIDAR_TOP keyframe files;
  * the 9 previous LIDAR_TOP sweeps of every keyframe.
* It measures the bytes of those files for every complete scene.
* Disk space was read with `df` / `du`.

## 2. Current inventory

| Data | Scenes | Keyframes | Notes |
|---|---:|---:|---|
| Full `v1.0-trainval` metadata | 850 (700 train / 150 val) | — | On the data disk; complete |
| trainval blob 01 (on disk) | 85, all complete | — | **scene.json indices 0–84 exactly**: 62 train + 23 val |
| ↳ train-61 (development) | 61 | 2,423 | blob-01 train scenes minus mini scene-0061 |
| ↳ val-23 (test, heavily analysed) | 23 | 914 | boston-seaport, singapore-onenorth only |
| nuScenes-mini | 10 | 404 | mini_train 8 (used to train B / B-large) + **mini_val 2** (scene-0103, scene-0916; official val scenes) |
| **Official val available** | **25 of 150** | | 23 + 2 |
| **Missing val** | **125** | | |

Disk (`df`, 2026-11-29):

| Disk | Free |
|---|---|
| `/` (home) | **170 GB** |
| Data disk "New Volume" | **18 GB**; too small for one archive |

The checkpoint-2 BEV caches (104 GB trainval + 13 GB mini) are not needed by
the Kalman trackers. They could be freed **only with the user's approval**;
the plan below does not need it.

## 3. Where the missing validation scenes are

* **Blob layout (inference).** The scenes on disk from blob 01 are *exactly*
  scene.json indices 0–84, all complete, and 850 = 10 × 85. So blob *k* holds
  scene.json indices [85(k−1), 85k−1].
* **What is verified:** blob 01.
* **What is inferred:** blobs 02–10. Verify with `tar -tzf <archive> | head`
  after each download.
* The counts by official split sum to 150 exactly
  (`results/checkpoint_5/phase_12/blob_plan.json`).

| Archive | Val scenes | Val keyframes | Val locations | Note |
|---|---:|---:|---|---|
| v1.0-trainval01_blobs | 23 | 914 | boston-seaport, singapore-onenorth | on disk (val-23) |
| v1.0-trainval02_blobs | 8 | 317 | boston-seaport | contains mini_val scene-0103 (already evaluated) |
| v1.0-trainval03_blobs | 12 | 475 | singapore-onenorth | |
| v1.0-trainval04_blobs | 7 | 276 | boston-seaport, singapore-onenorth | |
| v1.0-trainval05_blobs | 6 | 243 | boston-seaport | |
| v1.0-trainval06_blobs | **26** | 1,048 | boston-seaport | |
| v1.0-trainval07_blobs | **0** | 0 | — | **not needed for validation** |
| v1.0-trainval08_blobs | 18 | 727 | boston-seaport, **singapore-queenstown** | new location |
| v1.0-trainval09_blobs | **35** | **1,417** | boston-seaport, singapore-onenorth, **singapore-queenstown** | contains mini_val scene-0916 |
| v1.0-trainval10_blobs | 15 | 602 | **singapore-hollandvillage** | new location only here |

Every missing val scene is listed by name in `blob_plan.json`.
`val_new_frozen.json` has the per-batch lists.

## 4. Sizes

| Item | Value | Source |
|---|---:|---|
| Required files per scene (6 cam + LiDAR keyframes, 9 LiDAR sweeps each) | **0.30 GB** (0.287–0.316 over 85 scenes) | measured, `data_audit.json` |
| Download per archive | about **25 GB** | blob 01 archive as reported by the user; the official size per archive must be read on nuscenes.org when downloading |
| Full extraction per archive (all sensors) | about **42 GB** | measured blob-01 extraction |
| Extraction of the val scenes only (file lists prepared) | number of val scenes × 0.30 GB: blob 09 about 10.5 GB, blob 06 about 7.8 GB, blob 08 about 5.4 GB | from the measured per-scene size |

* Exact member lists: `artifacts/checkpoint_5/extract_lists/<archive>_val_files.txt`.
  For example, blob 09 needs 22,186 files.
* Summary: `results/checkpoint_5/phase_12/extract_list_summary.json`.
* Camera and radar sweeps are not needed.

## 5. Download plan in batches (prioritising 30–50 new val scenes)

| Batch | Archives | New val scenes | Download | Peak disk on `/` | Why |
|---|---|---:|---:|---:|---|
| **1** | 09 | **34** (1,417 keyframes; more frames than val-23) | 1 × ~25 GB | ~36 GB (archive + 10.5 GB) | largest val count per download; adds singapore-queenstown |
| 2 | 06 + 08 | 44 (cumulative new 78) | 2 × ~25 GB | ~36 GB if done one archive at a time | next-largest; 08 adds more Queenstown |
| 3 | 10, 03, 02, 04, 05 | 47 (cumulative 125 → all 150 val) | 5 × ~25 GB | ~36 GB at a time | 10 is the only source of singapore-hollandvillage |
| — | 07 | 0 | not needed | | |

* With the existing 25, Batch 1 gives 59 val scenes and Batch 1 + 2 gives
  103.
* `/` has 170 GB free. Processing one archive at a time, the peak need is
  about 36 GB: the archive plus the extracted val files.
* The archive and the extracted images can be deleted after inference,
  **only with approval**. The detections and records kept per batch are a
  few tens of MB.

## 6. Detection-only inference pipeline (designed, not run)

1. **Download** (user; nuscenes.org needs a login): `~/dataset/nuscenes_blobs/v1.0-trainval09_blobs.tgz`.
2. **Check the member prefix**: `tar -tzf <archive> | head -3`. If members
   start with `./`, prefix the list accordingly.
3. **Create a data root on `/`** that reuses the metadata on the data disk
   without copying it:

   ```bash
   mkdir -p ~/dataset/nuscenes-valnew && cd ~/dataset/nuscenes-valnew
   ln -s "/media/anhhd/New Volume/nuscenes/v1.0-trainval" v1.0-trainval
   ln -s "/media/anhhd/New Volume/nuscenes/maps" maps
   tar -xzf ~/dataset/nuscenes_blobs/v1.0-trainval09_blobs.tgz -T <repo>/artifacts/checkpoint_5/extract_lists/v1.0-trainval09_blobs_val_files.txt
   ```

4. **Inference, detections only.** No `--cache-bev`, so no BEV features are
   written. The same frozen BEVFusion checkpoint and the Checkpoint-2 input
   fixes (sweeps, per-frame images, box convention) are used.

   ```bash
   python scripts/cp2_detect.py --data-root ~/dataset/nuscenes-valnew --version v1.0-trainval \
       --scenes <34 batch-1 scene names> --complete-only --output-dir artifacts/checkpoint_5/valnew_batch1
   ```

   It writes `records.pkl` + `detections.pkl`, at about 0.6 s/frame, so
   about 15–20 min for 1,417 keyframes. `--complete-only` drops any scene
   that turns out incomplete, and that is reported.
5. **Slim metadata for the devkit** (RAM-bounded):
   `python scripts/cp2_make_slim_nuscenes.py --scenes <names> --out-root artifacts/checkpoint_2/nuscenes_slim --out-version v1.0-valnew1-trainval`.
6. **Frozen trackers**, each run exactly once:
   * C0, C4 and E2 via `cp3_run_variants.py` / `cp4_track_class_specific.py` with the committed configs;
   * official devkit evaluation;
   * per-scene CIs, identity metrics at score ≥ 0.3, event coverage.
   * H2 needs BEV features. It would require an online BEV pass, BEVFusion +
     B-large detection-only, without caching. It is optional and not in
     Batch 1.
7. **Clean-up after approval**: delete the archive and the extracted images.

## 7. Guarantee that the new validation set is not used for tuning

* **Frozen before download:**
  * `results/checkpoint_5/phase_12/val_new_frozen.json` lists the 125 new
    val scenes per batch, with SHA-256 of the sorted names. Batch 1:
    `4aaaf3cc31b1…`; all 125: in the file.
  * The tracker configurations to evaluate are frozen files:
    `artifacts/checkpoint_4/phase_10/route_E2.json`, the C0 / C4 CLI strings
    in `variants_reference.json`. Their hashes will be recorded in the
    evaluation report before running.
* **Rules:**
  * each frozen configuration is evaluated once per batch;
  * no thresholds, weights or configuration choices are changed after
    seeing val-new;
  * any new method (Checkpoint 5 onward) is selected on train-61 or other
    *train-split* scenes only, then evaluated once on val-new.
* val-new is reported separately from val-23 (already heavily analysed) and
  mini_val. BEVFusion was trained on the official train split, so val-new is
  independent of the detector.

## 8. Limitations

* The blob → scene mapping is verified only for blob 01; 02–10 are inferred
  from the contiguous layout.
* Download sizes are estimates (blob 01 about 25 GB).
* Extraction with a member list still reads the whole archive (minutes per
  archive).
* Scenes cut by an archive boundary would be dropped by `--complete-only`.
  Blob 01 had none.

## 9. Conclusion and next step

125 val scenes are missing. **Archive 09 alone adds 34 new val scenes (1,417
keyframes)**, covering a new city area. Archives 09 + 06 + 08 add 78. Archive
07 is never needed for validation.

Requested approval:

1. The user downloads `v1.0-trainval09_blobs.tgz` to `/home`.
2. Then extraction of the val file list, detection-only inference, and
   frozen evaluation as in §6.
3. Deletion of the archive afterwards.

## 10. Update 2026-11-30: archive 02 received and verified

* **What arrived.** The user downloaded and fully extracted
  `v1.0-trainval02_blobs` to `/home/anhhd/dataset/nuscenes_2`: 38 GB, all
  sensors, with the archive's own marker file `.v1.0-trainval02_blobs.txt`.
* **Audit** (`cp5_data_audit.py --files-root /home/anhhd/dataset/nuscenes_2`;
  output `results/checkpoint_5/phase_12/data_audit_blob02.json`):
  * files are present for **exactly scene.json indices 85–169**;
  * all 85 scenes are complete (77 train + 8 val);
  * no partial scenes;
  * required files average 0.30 GB per scene.
* **The contiguous-blob inference is now verified for archives 01 and 02.**
* **Val scenes, exactly as planned:**
  * scene-0103 … scene-0110, all boston-seaport, 317 keyframes;
  * scene-0103 is a mini_val scene that has already been evaluated, so
    archive 02 adds **7 new val scenes (277 keyframes)**: part of frozen
    batch 3.
* It also contains 77 train-split scenes. These could extend the development
  set; they are inside BEVFusion's training split, like train-61.
