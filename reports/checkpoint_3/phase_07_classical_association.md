# Phase 7 — Stronger classical 3D MOT (motion and lifecycle, no learned identity)

Status: **PASS** (controlled study complete). The train-selected tracker (C4)
improves **pedestrian** tracking on held-out val-23: AMOTA 0.7905 → 0.8091 and
devkit IDS 104 → 90. It does **not** improve mean VRU AMOTA (0.6742 → 0.6649),
because bicycle and motorcycle get worse. By the official mean-VRU criterion,
the Phase-6 corrected Euclidean tracker C0 (= A2) is still the best validated
VRU tracker.

## A. Objective

How much can VRU tracking improve through motion and lifecycle alone, starting
from the corrected baseline C0 = A2 (Phase 6)? Hypotheses:

1. Uncertainty-aware (Mahalanobis) gating beats a fixed per-class Euclidean gate.
2. Detector-velocity consistency reduces pedestrian swaps in crowds.
3. Longer persistence and an explicit lost-track recovery stage reduce
   fragmentation without too many false recoveries.

## B. Implementation

All options are flags on `KFTrackerConfig` (`src/bevdrive/tracking/mot_baseline.py`)
and CLI options of `scripts/cp2_track_baseline.py`. Defaults reproduce A0
byte-for-byte; C0 = A2 byte-for-byte after every refactor.

| Option | Algorithm |
|---|---|
| `association="mahalanobis"` | `D² = yᵀ S⁻¹ y`, with y = detected global xy − predicted xy, and S = H P Hᵀ + R (position covariance + σ²I, σ = 0.5 m). Gate: D² ≤ χ²₂(p). The Hungarian cost is D². |
| `association="mahalanobis_vel"` | Joint 4-D innovation `[Δp, v_det − v_pred]` with S = P + diag(σ_p², σ_p², σ_v², σ_v²), σ_v = 1 m/s. Gate: χ²₄(p). Only confident detections (score ≥ `high_score`) use the velocity term; low-score detections fall back to the 2-D test, so unreliable velocities are not used. |
| `gate_cov_scale` (new) | Per-class calibration κ of the *gating* covariance: `D²_cal = D² / κ`. Filtering is unchanged. Fitted on train-61 so that the empirical p-quantile of the NIS of correct associations equals χ²(p) (§D.1). |
| `max_age`, `max_coast_report` | Internal persistence (frames a lost track is kept) is separated from emission (how many missed frames are reported as coasted predictions). |
| `lost_track_stage` | Explicit active / lost states. The two main passes use only tracks observed in the previous frame. Lost tracks then get a separate **reactivation** pass against the remaining confident detections, with a relaxed position-Mahalanobis gate (`reactivation_gate_prob`, default 0.999, calibrated if κ is given). Reactivated outputs carry status `reactivated`. |

Numerical safety: `mahalanobis_sq` symmetrises S, returns ∞ (gated out) for a
non-finite, non-positive-definite or ill-conditioned (cond > 1e10) S, and uses
a Cholesky solve.

New diagnostics:

* `scripts/cp3_kf_nis.py`: Kalman consistency (NIS) of correct associations and κ fitting.
* `scripts/cp3_idsw_mechanisms.py`: classifies every VRU identity change.
* `scripts/cp3_reactivation_audit.py`: correct vs false reactivations against GT.
* `scripts/cp3_run_variants.py`: runs variants and evaluates them with the devkit.
* `cp2_eval_nuscenes.py --classes`: VRU-only devkit evaluation for grids. Verified identical per class to full evaluation on mini_val and train-61.

Tests: `tests/test_mot_association.py`, 17 tests. They cover:

* the Mahalanobis closed form;
* degenerate covariances;
* χ² gates;
* covariance growth widening the gate after misses;
* recovery beyond the fixed gate;
* the velocity term preventing a crossing swap that position-only matching makes (both directions asserted);
* reactivation status and counting;
* active-over-lost priority;
* emission vs persistence;
* empty inputs;
* calibration (κ = 1 is the identity, small κ tightens).

Full suite: 65 tests at the end of Phase 7 (later 73 with the Phase-8 tests).

## C. Experiments

| Item | Value |
|---|---|
| Inputs | Same cached BEVFusion detections as Phase 6 (sha256 `64305f472dbdf883` trainval, `0ea50db23b666d27` mini). |
| Selection set | **train-61** (2,423 keyframes), devkit restricted to the 3 VRU classes. Criterion fixed in advance: VRU AMOTA (mean of pedestrian, bicycle, motorcycle); devkit VRU IDS breaks ties. |
| Test sets | **val-23** (914 keyframes) and **mini_val** (81), all 7 classes, evaluated once with the selected configurations. |
| Base flags (C0 = A2) | `--high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry`, max_age 3 |
| Stage 1 (association) | C0; C1 = `mahalanobis`, p ∈ {0.95, 0.99, 0.999}; C2 = `mahalanobis_vel`, same p; plus the calibrated C1cal / C2cal with p ∈ {0.99, 0.999} |
| Stage 2 (lifecycle, on the stage-1 winner) | C3 = max_age 5; C3 + emit ≤ 3; C4 = max_age 5 + lost-track stage (react p 0.999 or 0.99); C4 with max_age 8 + emit ≤ 3 |
| Run scripts | `artifacts/checkpoint_3/phase_07/variants_*.json`, `run_stage1b.sh`, `run_final.sh` (git-ignored); summaries in `results/checkpoint_3/phase_07/summary_*.md` |

## D. Quantitative results

### D.1 Why uncalibrated Mahalanobis fails: Kalman consistency (train-61, `kf_nis_train61.json`)

NIS = yᵀS⁻¹y of associations that are correct by GT identity. For a consistent
filter, the 2-D NIS has mean 2 and the 4-D NIS mean 4.

| Class / state | n | Mean 2-D NIS (expected 2) | p99 | Mean 4-D NIS (expected 4) |
|---|---:|---:|---:|---:|
| pedestrian, fresh | 11,629 | **0.054** | 0.50 | 0.094 |
| pedestrian, after a miss | 655 | 0.070 | 0.59 | 0.208 |
| bicycle | 757 | 0.08–0.10 | 0.89 | 0.14–0.18 |
| motorcycle | 878 | 0.10–0.12 | 1.6–2.0 | 0.17–0.21 |

The innovation covariance overstates the real spread by 20–40× in mean. With
the default noise (σ_pos 0.5 m, σ_v 1 m/s), a χ²(0.99) gate for a pedestrian is
about 2.5 m wide instead of 1.5 m, which invites neighbour swaps.

Quantile calibration (p = 0.999) gives κ_2D / κ_4D:

* pedestrian 0.085 / 0.092;
* bicycle 0.117 / 0.128;
* motorcycle 0.242 / 0.280.

### D.2 Selection grid (train-61, devkit, VRU classes)

| Variant | VRU AMOTA | Ped AMOTA (IDS) | Bicycle | Moto | VRU IDS | VRU FRAG |
|---|---:|---:|---:|---:|---:|---:|
| C0 Euclidean | 0.8438 | 0.8545 (89) | 0.7953 | 0.8818 | 91 | 74 |
| C1 Mahalanobis p0.95 / 0.99 / 0.999 | 0.8385 / 0.8385 / 0.8397 | 0.844 / 0.843 / 0.844 | 0.794–0.798 | 0.877 | 110 / 130 / 124 | 96 / 110 / 107 |
| C2 Mahalanobis + velocity p0.95 / 0.99 / 0.999 | 0.8400 / 0.8402 / 0.8411 | 0.846 / 0.845 / 0.847 | 0.794–0.798 | 0.879–0.880 | 107 / 113 / 113 | 92 / 93 / 97 |
| C1cal p0.99 / p0.999 | 0.8335 / 0.8406 | 0.8450 / 0.8456 | 0.778 / 0.797 | 0.877 / 0.879 | 100 / 107 | 64 / 72 |
| **C2cal p0.99 (stage-1 winner)** | **0.8444** | **0.8667** (86) | 0.7868 | 0.8798 | 90 | 68 |
| C2cal p0.999 | 0.8416 | 0.8480 (84) | 0.7964 | 0.8802 | 86 | 69 |
| C3 = C2cal p0.99 + max_age 5 | 0.8430 | 0.8554 (47) | 0.7954 | 0.8781 | **51** | 54 |
| C3 + emit ≤ 3 | 0.8413 | 0.8612 (54) | 0.7848 | 0.8779 | 56 | **45** |
| C2cal + age 5 + lost stage | 0.8408 | 0.8662 (87) | 0.7774 | 0.8789 | 93 | 67 |
| same, reactivation p 0.99 | 0.8400 | 0.8662 (75) | 0.7774 | 0.8762 | 82 | 63 |
| **C4 = C2cal + age 8 + emit ≤ 3 + lost stage (selected)** | **0.8465** | **0.8697** (86) | 0.7910 | 0.8789 | 88 | 54 |

Two findings:

* Every uncalibrated Mahalanobis variant is worse than Euclidean.
* The velocity term (C2) is consistently a little better than position-only
  (C1) and has fewer IDS at equal p.

### D.3 Held-out evaluation (official devkit, all classes; IDS / FRAG are devkit counts)

The selected configurations are C1 = C1cal p0.999, C2 = C2cal p0.99, C3, C4.

| Split | Method | AMOTA | **VRU AMOTA** | Ped AMOTA (IDS) | Bicycle (IDS) | Moto (IDS) | VRU IDS | VRU FRAG | AMOTP | Recall | IDS | FRAG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **val-23** | C0 (= A2) | **0.6218** | **0.6742** | 0.7905 (56) | **0.5683** (0) | **0.6637** (0) | 56 | 36 | 0.5768 | 0.8199 | 104 | 69 |
| | C1 | 0.6129 | 0.6553 | 0.8023 (38) | 0.5551 (2) | 0.6084 (1) | 41 | **24** | 0.5770 | 0.8151 | 95 | 78 |
| | C2 | 0.6160 | 0.6593 | 0.8039 (50) | 0.5569 (2) | 0.6173 (1) | 53 | 31 | 0.5654 | **0.8231** | 93 | 71 |
| | C3 | 0.6201 | 0.6669 | 0.7951 (**38**) | 0.5624 (2) | 0.6433 (0) | **40** | 30 | **0.5464** | 0.7955 | **65** | **58** |
| | C4 (train-selected) | 0.6170 | 0.6649 | **0.8091** (49) | 0.5603 (2) | 0.6253 (1) | 52 | 42 | 0.5618 | 0.8196 | 90 | 74 |
| **mini_val** | C0 (= A2) | 0.7822 | 0.7271 | **0.8645** (3) | 0.5499 | 0.7669 | 5 | 4 | 0.5213 | 0.8026 | 25 | 30 |
| | C1 | 0.7870 | 0.7377 | 0.8484 (4) | **0.5965** | 0.7683 | 5 | 2 | 0.5093 | 0.8094 | 27 | 30 |
| | C2 | **0.7886** | **0.7415** | 0.8449 (2) | **0.5965** | 0.7830 | 2 | 1 | 0.5042 | **0.8117** | 27 | 25 |
| | C3 | 0.7769 | 0.7162 | 0.8349 (0) | 0.5428 | 0.7709 | **0** | 1 | **0.4739** | 0.7875 | 26 | **21** |
| | C4 | 0.7850 | 0.7306 | 0.8500 (2) | 0.5456 | **0.7962** | 3 | 1 | 0.5033 | 0.8045 | 32 | 33 |

val-23 GT counts: pedestrian 5,774; bicycle 558; motorcycle 110. mini_val
counts: bicycle 41, motorcycle 224.

### D.4 Custom diagnostics, val-23 pedestrians (score ≥ 0.3; **not devkit IDS**)

| | C0 | C1 | C2 | C3 | C4 |
|---|---:|---:|---:|---:|---:|
| TP | 4,029 | 4,033 | 4,035 | 4,035 | 4,027 |
| Consecutive-frame ID switches | **183** | 245 | 233 | 246 | **183** |
| Re-ID failures after a gap | 100 | 110 | 106 | 102 | **94** |
| False positives | 685 | 710 | 696 | 703 | **683** |
| Identity-change events (cp3_idsw_mechanisms) | 283 | 355 | 339 | 348 | **277** |
| … of which neighbour swap / dense proximity (< 1 m) | 65 / 86 | 69 / 121 | 80 / 110 | 80 / 118 | 66 / 83 |
| … tracker lost it while detected / detector miss | 85 / 15 | 94 / 16 | 86 / 20 | 83 / 19 | 78 / 16 |
| Events in dense scenes 0016–0018 | 198 | 231 | 225 | 229 | 195 |

### D.5 Lost-track reactivation audit (C4, `reactivation_audit_C4_best_*.json`)

| Split | Reactivations | Correct (same GT instance) | False | Unlabelled (no GT at an end) | Precision (labelled) | Pedestrian correct / false |
|---|---:|---:|---:|---:|---:|---:|
| val-23 | 786 | 450 | 120 | 216 | **0.79** | 203 / 80 (0.72) |
| train-61 | 1,721 | 1,146 | 271 | 304 | 0.81 | 556 / 127 (0.81) |

Reactivation gaps on val-23: 2 frames 336, 3 frames 163, 4–9 frames 287.

### D.6 Latency (tracker only, CPU, val-23 mean / median per frame)

| Method | Mean / median ms |
|---|---|
| C0 | about 2 / — |
| C1 | 3.4 / 2.4 |
| C2 | 5.3 / 3.3 |
| C3 | 5.6 / 3.5 |
| C4 | 4.7 / 3.1 |

All are negligible next to BEVFusion (about 425 ms).

## E. Analysis

* **Pedestrians improve on held-out data.**
  * The calibrated velocity-aware gate raises val-23 pedestrian AMOTA from
    0.7905 to 0.8039 (C2), and C4 reaches **0.8091 (+0.019)**.
  * Devkit IDS fall from 104 to 90–93; C3's longer persistence gives the
    lowest IDS (65) and FRAG (58).
  * Pedestrians are the largest and statistically most reliable class
    (5,774 GT).
* **Mean VRU AMOTA does not improve on val-23**, for two reasons:
  * Motorcycle drops (C0 0.664 → C1 0.608 / C2 0.617 / C4 0.625) on only 110
    GT instances. On mini_val, with 224 motorcycle GT, C2 and C4 *improve*
    motorcycle (0.767 → 0.783 / 0.796), so this class is too small to read
    reliably.
  * Bicycle drops by 0.007–0.013.
  * Likely cause (hypothesis): κ was fitted on train-61 detections, which
    come from BEVFusion's own training scenes and are more precise. The
    calibrated gate is then too tight for noisier held-out detections of
    the less frequent classes. The train-61 bicycle drop with the tighter
    C1cal p0.99 (0.778) fits this explanation.
* **Velocity consistency helps but does not dominate.** On train-61, C2 beats
  C1 at every p and has fewer IDS. On val-23, C2 > C1 in pedestrian and
  VRU AMOTA and in devkit IDS (93 vs 95). Position-only calibrated matching
  (C1) gives the lowest pedestrian IDS among C1–C2.
* **The lifecycle has to be paired with the active / lost split.** Mahalanobis
  without it (C1–C3) *increases* consecutive pedestrian swaps in the custom
  diagnostic: 183 → 233–246, concentrated in dense-proximity events. Giving
  active tracks priority and confining lost tracks to a calibrated
  reactivation pass (C4) brings swaps back to 183 and lowers re-ID failures
  (100 → 94) and dense-scene events (198 → 195).
* **Reactivation is mostly correct but not free.** 79 % of labelled val-23
  reactivations recover the right identity; pedestrians reach 72 %, so 80
  false identity recoveries occur. A longer memory alone (age 5 with the lost
  stage) is worse on train-61 than with limited emission (age 8, emit ≤ 3).
  Emitting coasted predictions for longer costs precision.
* **Remaining failure mechanism** (unchanged in kind from C0): about 60 % of
  pedestrian identity changes are dense-crowd confusions (neighbour swaps and
  < 1 m proximity), and about 30 % are tracker losses while the detector still
  sees the person.
  * Of C0's 85 "tracker loss" events, 36 have gaps ≥ 4 frames (beyond the
    3-frame memory).
  * In 40 % of the gap frames a ≥ 0.3 detection lies within 2 m of the GT,
    yet it is not associated (outside the gate, or taken by a neighbour).
  * Visual: `outputs/checkpoint_3/phase_07/render_A2_scene-0017/`, where a
    crowd crosses at a crosswalk; the swaps happen at frames 35–39.

Supported:

* the default Kalman noise model is inconsistent (NIS);
* calibrated, velocity-aware gating plus an active / lost split improves
  held-out pedestrian AMOTA and devkit IDS.

Not supported on held-out data: an improvement of mean VRU AMOTA.

## F. Ablation (val-23, devkit)

| Step | VRU AMOTA | Ped AMOTA | Devkit IDS |
|---|---:|---:|---:|
| C0 Euclidean | 0.6742 | 0.7905 | 104 |
| + Mahalanobis, calibrated (C1) | −0.019 | +0.012 | −9 |
| + velocity consistency (C2 vs C1) | +0.004 | +0.002 | −2 |
| + 5-frame persistence (C3 vs C2) | +0.008 | −0.009 | −28 |
| + lost-track stage, memory 8, emit ≤ 3 (C4 vs C2) | +0.006 | +0.005 | −3 |

## G. Limitations

* Selection on train-61 relies on BEVFusion's own training scenes, so detection
  noise there is optimistic. This affects the κ calibration most.
* val-23 has only 110 motorcycle and 558 bicycle GT. It is one detector run
  with no confidence intervals or per-scene bootstrap (planned for Phase 9).
* The custom diagnostics use score ≥ 0.3 and see only confident outputs.
* One selection criterion (mean VRU AMOTA) hides per-class trade-offs. A
  per-class association choice is an untested hypothesis.

## H. Recommendation

* **KEEP** all options as configurable, tested code.
* Validated default:
  * by the pre-declared mean-VRU criterion, **C0 (= A2)** stays the best
    validated VRU tracker on val-23;
  * **C4** is the best validated *pedestrian* tracker (AMOTA +0.019, IDS −14 %).
* Hypotheses:
  * H1 (Mahalanobis beats Euclidean) is supported only after covariance
    calibration, and only for pedestrians;
  * H2 (velocity reduces swaps) is weakly supported;
  * H3 (lifecycle) is supported for IDS and FRAG, but not for mean VRU AMOTA.
* Next:
  * Phase 8 should use C4 as H0 (the train-selected motion tracker), and also
    report C0.
  * Before Phase 8, test on train-61 a per-class configuration: calibrated
    velocity gating plus the lost stage for pedestrians, Euclidean for
    bicycle / motorcycle.
  * Test a κ fitted with a margin for held-out detection noise.

## I. Status

**PASS**
