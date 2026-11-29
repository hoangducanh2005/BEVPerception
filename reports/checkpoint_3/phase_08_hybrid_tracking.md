# Phase 8 — Hybrid identity-aware 3D MOT

Status: **PASS** (controlled study complete; the hypothesis is only weakly supported).

* Frozen BEVFusion features (H1) do **not** carry usable identity information.
* B-large's learned query embeddings (H2) do discriminate identities, though
  less well than geometry. Added to the association cost, they reduce official
  val-23 IDS by 16 % (90 → 76) and FRAG by 12 % (74 → 65), with unchanged
  detection boxes and an AMOTA change within noise (−0.0003).
* Identity-gated lost-track recovery (H3) is clearly harmful.

## A. Objective

Does adding identity information to the association of the Phase-7 tracker
reduce VRU identity errors, while BEVFusion remains the only source of boxes,
classes, scores and velocities? Hypothesis: a hybrid that keeps BEVFusion
detections and uses learned identity only for association and recovery beats
both A and B-large.

## B. Implementation

```text
6 cams + LiDAR → frozen BEVFusion ─┬─ boxes / class / score / velocity ─→ Kalman prediction ─┐
                                   └─ fused BEV [512,180,180] ─→ identity embedding (H1 / H2) ─┤
                    geometry-gated association: C = motion/gate + w·(1−cos)/2   ←──────────────┘
                                   → lifecycle + identity memory → 3D VRU boxes + track IDs
```

| File | Content |
|---|---|
| `src/bevdrive/tracking/hybrid.py` | `HybridTracker(KFTracker)`: identity cost hook, per-track identity memory (EMA, re-normalised), and the update policy (below). It also implements the reactivation veto `cos ≥ τ` and the track states tentative / confirmed / lost / deleted (`track_state`). |
| `src/bevdrive/tracking/mot_baseline.py` | No-op hooks (`_identity_row`, `_on_associated`, `_on_birth`); optional per-detection `embeddings` in `step()`. With an identity term, every row uses normalised motion cost (motion / gate threshold ∈ [0, 1]), so rows with and without identity share one scale. |
| `scripts/cp3_track_hybrid.py` | Runner (all baseline options plus `--emb-file --identity-weight --ema-momentum --update-min-score --ambiguity-radius --reactivation-min-cos`). |
| `scripts/cp3_extract_h1_embeddings.py` | H1 per-detection embeddings from the cached fused BEV. |
| `src/bevdrive/trackformer/model.py`, `scripts/cp2_track_query.py` | H2: a `proposal_index` field and `--detection-only` mode (below). |
| `scripts/cp3_identity_pairs.py`, `scripts/cp3_plot_identity.py` | Identity-discrimination experiment and figure. |
| `tests/test_hybrid_tracker.py` (8 tests), `tests/test_trackformer.py` (+1) | See below. |

Tests in `tests/test_hybrid_tracker.py` check that:

* w = 0 equals KFTracker for Euclidean and Mahalanobis association;
* an identity term prevents a crossing swap that motion alone makes (both directions asserted);
* identity cannot admit a pair outside the motion gate;
* missing or NaN embeddings fall back to motion only;
* the memory update policy holds (no update on low-score or ambiguous matches; EMA arithmetic);
* the reactivation veto works;
* track states, including expiry, are correct.

The extra test in `tests/test_trackformer.py` covers the proposal → query mapping.

**Rules held throughout.**

* BEVFusion boxes, classes, scores and velocities are never replaced; the
  hybrid outputs the same boxes as H0.
* The motion gate is applied first.
* Association is one-to-one and class-aware; identity is used for VRU classes only.
* GT identity is used only to label pairs and audits.

**Memory update policy.** The embedding memory is updated by EMA (m = 0.9) only
after a confident association:

* a high-pass match or a reactivation (low-score matches are skipped);
* no other same-class detection within 1 m (ambiguous matches are skipped).

Memory expires with the track (`max_age`).

**H1: frozen BEVFusion features.**

* Source: the fused BEV `[512, 180(x), 180(y)]`, 0.6 m, ±54 m, sampled with
  the checkpoint-2-validated `BEVFUSION_GRID` / `sample_at`. The axis
  convention, metric-to-grid mapping and `grid_sample` centre addressing were
  verified in checkpoint 2 (heatmap at GT 0.631 vs 0.007 with the wrong layout).
* Out-of-range samples are zero-padded.
* Three variants: the centre cell; a 3×3 lattice 0.6 m apart (a 1.8 m window);
  a 3×3 lattice over the oriented box footprint (minimum 0.6 m per side).
* Each variant is L2-normalised, either raw or after subtracting the per-frame
  mean feature.

**H2: B-large learned embeddings, with a principled proposal → query mapping.**

* B's detection queries are built from BEVFusion proposals in a deterministic
  order: score ≥ 0.02, |x|, |y| < 51.2 m, sorted by score, top 200.
* `detection_queries` now records each query's source row (`proposal_index`).
  `forward_inference` returns the decoder output embedding of every detection
  query of the current frame, before lifecycle and QIM touch them.
* `--detection-only` resets the query state every frame. Embeddings then
  depend only on the current BEV (+ temporal context) and proposals, not on
  B's own tracks or IDs.
* Validation:
  * the unit test checks filtering and ordering;
  * B-large's normal outputs stay **byte-identical**;
  * the decoded box of each query lies within 0.13 m (median; p99 0.75 m) of
    its source proposal on mini_val (6,511 queries).
* Detections beyond 51.2 m have no H2 vector and fall back to motion
  (val-23: 271 of 13,765 memory events had no vector).

## C. Experiments

| Item | Value |
|---|---|
| Inputs | Same BEVFusion detections as Phases 6–7; fused-BEV caches (`artifacts/checkpoint_2/bev_cache`); B-large `final.pth` (sha256 `24f419d1e4ea4cc9`) |
| H0 | C4, the Phase-7 train-selected tracker (calibrated Mahalanobis + velocity, active / lost split, memory 8, emit ≤ 3) |
| Identity experiment | `cp3_identity_pairs.py --source det`: BEVFusion detections (score ≥ 0.2) matched to GT VRU within 1 m; positives = same instance k = 1..4 keyframes apart; negatives = other same-class instances; hard negatives = within 2 m of the positive; gated re-ID = candidates within 2 m of the anchor's constant-velocity prediction (detector velocity) |
| Selection (train-61, VRU devkit) | w ∈ {0.1, 0.3, 1.0} per embedding; H3 = selected H2 + `reactivation_min_cos` ∈ {0.8 (memory 8 / 12), 0.9 (memory 12)}. Criterion: VRU AMOTA; ties broken by IDS, then smaller w |
| Leakage | B-large was trained on all 69 local train scenes, so **H2 selection on train-61 is representation-leaky**. val-23 / mini_val were never seen by B-large or BEVFusion training, and are used once. H1 has no learned parameters (BEVFusion itself was trained on train-split scenes). |
| Commands | `artifacts/checkpoint_3/phase_08/run_h1_pairs.sh`, `run_h2_extract.sh`, `run_h1_extract.sh`, `variants_stage{1,2}.json`, `run_final.sh`; diagnostics as in Phase 7 |

## D. Quantitative results

### D.1 Identity discrimination (pedestrians, val-23; train-61 in brackets)

| Embedding | AUC, all negatives (k = 1) | **AUC, hard negatives within 2 m** (k = 1 / 2 / 4) | Gated re-ID top-1 (k = 1 / 4) | Geometry top-1 (k = 1 / 4) | Geometry wrong & embedding right / reverse (k = 1) |
|---|---:|---:|---:|---:|---:|
| H1 centre (ctr) | 0.900 [0.903] | 0.666 / 0.629 / 0.570 [0.665] | 64.8 % / 55.2 % | 96.2 % / 83.1 % | 27 / 774 |
| H1 3×3 ROI (ctr) | 0.945 [0.947] | 0.669 / 0.605 / 0.535 [0.649] | 82.2 % / 69.9 % | same | 25 / 357 |
| H1 box ROI (ctr) | 0.923 | 0.644 / 0.595 / 0.537 | 70.8 % / 60.5 % | same | 25 / 629 |
| **H2 B-large query** | 0.943 [0.955] | **0.829 / 0.784 / 0.729** [0.833] | 77.2 % / 65.1 % | same | 26 / 479 |

Sample counts (val-23 pedestrians):

* k = 1: 4,006 positive, 65,226 negative, 5,286 hard-negative pairs; 2,377 gated re-ID cases (3.2 candidates on average).
* Reappearance after an unobserved gap, k = 2..4: 323 positives; AUC vs all negatives 0.82–0.88 for every embedding.
* Bicycle and motorcycle have ≤ 3 gated cases on val-23, too few to conclude anything.

Figure: `outputs/checkpoint_3/phase_08/identity_discrimination_val23.png`.

Two readings:

* "All negatives" AUC is high for every embedding only because most
  negatives are far away; BEV features encode location. The hard-negative AUC
  is the identity test. **H1 is barely above chance (0.67 → 0.54 at 2 s);
  H2 is substantially better (0.83).**
* In the gated top-1 test, H1-ROI scores above H2 because a 1.8 m window
  mostly re-encodes *position*, so it ranks the candidate nearest the
  prediction, repeating geometry. Geometry alone is better than every
  embedding at every gap. Complementary cases (geometry wrong, embedding
  right) are rare: 25–27 at k = 1, and 131–155 at k = 4.

### D.2 Selection (train-61, VRU devkit)

| Variant | VRU AMOTA | Ped AMOTA | VRU IDS | VRU FRAG |
|---|---:|---:|---:|---:|
| H0 = C4 | 0.8465 | 0.8697 | 88 | 54 |
| H1a centre, w 0.1 / 0.3 / 1.0 | 0.8463 / 0.8463 / 0.8460 | 0.869 | 93 / 93 / 100 | 53–54 |
| H1b 3×3 ROI, w 0.1 / 0.3 / 1.0 | 0.8464 / 0.8462 / 0.8462 | 0.869 | 91 / 96 / 104 | 52–54 |
| H2 B-large, w 0.1 / 0.3 / **1.0** | 0.8467 / 0.8471 / **0.8476** | 0.870–0.871 | **74** / 88 / 95 | **46** / 51 / 53 |
| H3 = H2 w1 + react cos ≥ 0.8, memory 8 / ≥ 0.8, memory 12 / ≥ 0.9, memory 12 | 0.8329 / 0.8380 / 0.8170 | 0.852 / 0.850 / 0.832 | 180 / 177 / 260 | 70 / 69 / 84 |

Selected: H1a w0.1 (tie with w0.3 broken by smaller w), H1b w0.1, **H2 w1.0**,
and H3 with cos 0.8, memory 12. H2 w0.1 is also reported as a pre-declared
sensitivity check, because it had the fewest IDS on train-61.

### D.3 Held-out results (official devkit, all classes; same detections for every row)

| Split | Method | AMOTA | VRU AMOTA | Ped AMOTA (IDS) | Bicycle | Moto | VRU IDS | VRU FRAG | Recall | IDS | FRAG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **val-23** | H0 = C4 | 0.6170 | 0.6649 | 0.8091 (49) | 0.5603 | 0.6253 | 52 | 42 | 0.8196 | 90 | 74 |
| | H1a centre, w0.1 | **0.6171** | **0.6653** | **0.8102** (45) | 0.5603 | 0.6253 | 48 | 37 | 0.8191 | 86 | 69 |
| | H1b 3×3 ROI, w0.1 | 0.6170 | 0.6651 | 0.8096 (50) | 0.5603 | 0.6253 | 53 | 40 | 0.8196 | 91 | 72 |
| | **H2 B-large, w1.0 (selected)** | 0.6167 | 0.6642 | 0.8070 (**35**) | 0.5603 | 0.6253 | **38** | **33** | 0.8175 | **76** | **65** |
| | H2 B-large, w0.1 | **0.6171** | 0.6652 | 0.8101 (45) | 0.5603 | 0.6253 | 48 | 40 | 0.8196 | 86 | 72 |
| | H3 | 0.6101 | 0.6513 | 0.7858 (64) | **0.5802** | 0.5878 | 70 | 36 | **0.8255** | 105 | 67 |
| **mini_val** | H0 = C4 | **0.7850** | **0.7306** | **0.8500** (2) | 0.5456 | **0.7962** | 3 | 1 | **0.8045** | 32 | 33 |
| | H1a / H1b, w0.1 | **0.7850** | **0.7306** | **0.8500** (2) | 0.5456 | **0.7962** | 3 | 1 | **0.8045** | 32 | 33 |
| | H2, w1.0 | 0.7841 | 0.7289 | 0.8448 (1) | 0.5456 | **0.7962** | **2** | 1 | 0.7962 | **31** | 33 |
| | H2, w0.1 | 0.7847 | 0.7301 | 0.8484 (2) | 0.5456 | **0.7962** | 3 | 1 | **0.8045** | 32 | 33 |
| | H3 | 0.7751 | 0.7165 | 0.8398 (6) | **0.5737** | 0.7361 | 12 | 3 | 0.7977 | 44 | 36 |

For reference on val-23: A-tuned (A0) VRU 0.6677 / IDS 143; corrected C0
VRU 0.6742 / IDS 104; B-large 0.612 / 146 (checkpoint 2).

### D.4 Association-specific evidence (val-23 pedestrians; custom diagnostics, score ≥ 0.3, **not devkit IDS**)

| | H0 = C4 | H1a | **H2** | H3 |
|---|---:|---:|---:|---:|
| Consecutive-frame ID switches | 183 | 183 | 185 | 182 |
| Re-ID failures after a gap | 94 | 98 | **92** | 132 |
| Identity-change events / neighbour swaps / dense-proximity | 277 / 66 / 83 | 281 / 66 / 83 | 277 / **63** / 84 | 314 / 64 / 83 |
| Events in dense scenes 0016–0018 | 195 | 197 | **190** | 214 |
| Reactivations: correct / false (labelled precision) | 450 / 120 (0.789) | 447 / 123 (0.784) | 441 / 129 (0.774) | 357 / 109 (0.766) |
| Pedestrian reactivations: correct / false | 203 / 80 | 200 / 83 | 194 / 89 | 111 / 48 |
| Camera handoff after a gap, id preserved (60 events, Phase 9) | 91.7 % | — | 95.0 % (+2 events, McNemar p = 0.5) | — |

Identity memory statistics, H2 on val-23:

* 9,943 EMA updates;
* 2,466 skipped as ambiguous and 1,085 as low-score;
* 197 association rows fell back to motion only (no vector).

### D.5 Latency (val-23)

| Method | Tracker CPU ms/frame | Identity feature cost |
|---|---:|---|
| H0 | 4.7 | none |
| H1 | 5.1 | BEV sampling, about 4 ms/frame on CPU (20 boxes, all variants) |
| H2 | 5.9 | B-large decoder 38 ms/frame + temporal BEV 12 ms on GPU, +0.65 GB GPU memory |
| H3 | 8.2 | as H2 |

## E. Analysis

* **H1 is not an identity feature.** The fused BEV encodes location and local
  context. Two pedestrians within 2 m have nearly the same feature, and the
  hard-negative AUC decays towards chance with time. As a cost term it changes
  AMOTA by ≤ 0.0005 on val-23 and mini_val. It adds IDS on train-61 at higher
  weights, while on val-23 it is −4 IDS at w = 0.1. The evidence does not
  support claiming H1 helps.
* **H2 carries real but weak identity information.** On held-out val-23
  (unseen by B-large), H2 w1.0 cuts devkit IDS 90 → 76 (VRU 52 → 38, −27 %)
  and FRAG 74 → 65 (VRU 42 → 33). Pedestrian AMOTA moves −0.002, mean VRU
  AMOTA −0.0007; detection boxes are identical.
* **The custom diagnostics barely move.** At score ≥ 0.3: switches +2, re-ID
  failures −2, neighbour swaps −3, dense-scene events −5. So the devkit IDS
  reduction comes mostly from lower-confidence parts of the tracks. The
  devkit counts IDS at each class's best-MOTA threshold, and it varies the
  operating point.
* **Net verdict on identity association:** a modest reduction in identity
  errors with no accuracy cost. It is not the step change needed to fix dense
  crowds; neighbour swaps and proximity confusions are unchanged in number.
* **H3 is harmful.** Requiring cos ≥ 0.8 for reactivation vetoes many correct
  recoveries, because the cosine of true pairs decays with the gap (H2
  positive mean 0.90 at k = 1, 0.84 at k = 4). Vetoed tracks are replaced by
  new IDs:
  * train-61 IDS double;
  * val-23 re-ID failures rise 94 → 132;
  * val-23 pedestrian AMOTA −0.023 vs H0.
  * Its higher bicycle score (0.580) is the only positive and rests on 558 GT.
* **Supported:** H2 embeddings discriminate identities (hard-negative AUC
  0.83) and reduce held-out devkit IDS/FRAG without hurting detection quality.
* **Not supported:** that the hybrid beats the best classical baseline in
  AMOTA (C0 VRU 0.674 vs H2 0.664), or that frozen BEV features help.

## F. Ablation (val-23, devkit, relative to H0 = C4)

| Component | VRU AMOTA | Ped AMOTA | IDS | FRAG |
|---|---:|---:|---:|---:|
| + frozen BEV centre (H1a) | +0.0004 | +0.0011 | −4 | −5 |
| + frozen BEV 3×3 ROI (H1b) | +0.0002 | +0.0005 | +1 | −2 |
| + B-large query embedding, w = 1 (H2) | −0.0007 | −0.0021 | **−14** | **−9** |
| + B-large query embedding, w = 0.1 | +0.0003 | +0.0010 | −4 | −2 |
| + identity-vetoed reactivation, memory 12 (H3 vs H2) | −0.0129 | −0.0212 | +29 | +2 |

## G. Limitations

* H2 selection used train-61, which B-large was trained on, so its weight may
  be tuned to an over-confident embedding. The held-out effect is the
  evidence; the chosen w is not necessarily optimal.
* The identity embeddings come from a model trained for detection / tracking
  queries, not with an identity (contrastive) loss.
* Single detector run and 23 test scenes. The handoff / occlusion event
  counts per kind are small (60 handoff-with-gap events).
* No HOTA / AssA / IDF1: the devkit version in use does not compute them, and
  no validated implementation was added.
* H2 costs an extra decoder pass (about 50 ms/frame with temporal BEV) for an
  identity-only benefit.

## H. Recommendation

* **REVERT H1** (no identity information).
* **KEEP H2 as an option**: it gives fewer identity errors at equal accuracy,
  at about 50 ms/frame extra GPU time.
* **REVERT H3** identity-vetoed reactivation.
* The hypothesis "the hybrid outperforms both approaches" is **not supported
  for AMOTA**. It is weakly supported for identity errors relative to its own
  motion base (H0).
* Next: a dedicated identity head trained with a metric-learning loss (8.6).
  It is justified only if a held-out development split is set up first, since
  B-large saw all local train scenes. Its proposed size, data split, objective
  and compute must go to the user for review before any training.

## I. Status

**PASS**
