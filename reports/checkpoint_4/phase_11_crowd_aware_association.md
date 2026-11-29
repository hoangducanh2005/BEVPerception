# Phase 11 — Crowd-aware 3D data association (pedestrians)

Status: **PASS**. The investigation is complete; the hypothesis is not supported.

* **Ambiguity signal.** A measurable association-ambiguity signal exists but is
  only moderately predictive (AUC 0.67–0.73). About 38–50 % of wrong
  associations are *not* ambiguous in cost at all.
* **Motion terms.** Temporal motion-consistency terms (direction, short-term
  trajectory), applied globally, to ambiguous rows or to whole groups, change
  pedestrian AMOTA by ≤ 0.0004 (per-scene CI includes 0) and do not reduce
  wrong associations.
* **Deferral.** Refusing ambiguous matches removes about half of the crowd
  confusions (neighbour swaps 66 → 29, < 1 m proximity 83 → 43, wrong
  associations −37 %). It costs coverage: pedestrian AMOTA 0.809 → 0.747,
  per-scene −0.026 [−0.044, −0.011].
* **E5 = E0.** No crowd-aware variant is kept as default.

## A. Objective

* **Problem.** Most pedestrian identity errors in Checkpoint 3 were crowd
  confusions (neighbour swaps, < 1 m proximity) or tracker losses while the
  person was still detected.
* **Hypothesis H11.** Association ambiguity, temporal motion consistency and
  group-aware assignment reduce pedestrian identity errors compared with
  standard Hungarian association.
* **Baseline E0.** The best Phase-10 tracker, E2 (class-specific). Its
  pedestrian branch is C4; only that branch is modified, so bicycle /
  motorcycle stay C0.
* **References.** C0 and C4 are kept.

## B. Implementation

| File | Change |
|---|---|
| `src/bevdrive/tracking/mot_baseline.py` | `_associate` is split into cost construction, an `_adjust_costs` hook, the global Hungarian solve, a `_filter_pairs` hook, and an optional `assoc_logger`. It also builds a gate-normalised motion-cost matrix `norm` for diagnostics. Deferred detections (`_suppress_birth`) are excluded from births and from the lost-track reactivation pass. All hooks are no-ops by default: C0, C4, E2 and H2 outputs were re-checked **byte-identical** after the refactor. |
| `src/bevdrive/tracking/crowd.py` (new) | `CrowdConfig`, `CrowdAwareTracker`: normalised temporal-motion terms, ambiguity / group scoping, deferral (formulas below). |
| `scripts/cp4_track_class_specific.py` | Crowd options (`--dir-weight --traj-weight --v-min --traj-len --traj-gate --motion-scope --ambiguity-margin --defer-margin`). |
| `scripts/cp4_ambiguity_analysis.py` (new) | Association logger and offline GT labelling: ambiguity signals, AUC, detector precision / recall, density / gap / stage bins, cascades, wrong reactivations. |
| `scripts/cp4_assignment_compare.py`, `scripts/cp4_plot_ambiguity.py` (new) | Before/after assignment comparison; figures from real logs. |
| `scripts/cp3_run_variants.py` | `--eval-classes` (pedestrian-only devkit evaluation for grids). |
| `tests/test_crowd_aware.py` (new, 12 tests) | See C. |

**Cost of a feasible (gated) pair.** With m_ij the gate-normalised motion cost
(Mahalanobis D²/χ²-gate, in [0, 1]):

    C_ij = m_ij + w_dir · D_dir + w_traj · D_traj
    D_dir  = (1 − cos(v_track, v_det)) / 2          ∈ [0, 1]; 0 if |v_track| or |v_det| < 0.5 m/s (stationary / noisy-slow)
    D_traj = min(1, ‖p_hist(t) − p_det‖ / 1.5 m)    ∈ [0, 1]; p_hist = least-squares CV fit to the last 4 *observed*
                                                    positions (not the KF state); 0 with < 3 observations

* The motion gate is applied first.
* There is one global Hungarian problem per pass (one-to-one, class-aware,
  deterministic). No independent per-group solves; no greedy commits.

**Scope.**

* `all`: every feasible pair.
* `ambiguous`: only rows involved in an ambiguous choice, i.e. a detection
  whose two best feasible tracks, or a track whose two best detections, are
  within a 0.1 margin.
* `group`: every row of a connected feasibility component that contains an
  ambiguous row.

**Deferral (`defer_margin`).** After the global solve, a chosen pair whose
detection-column margin is below the threshold is not committed. The track
coasts, and the detection may neither start a new track nor be reactivated
this frame.

## C. Experiments

| Item | Value |
|---|---|
| Detector | Frozen BEVFusion; the same cached detections as Phase 10 |
| Development | train-61 (61 scenes, 2,423 keyframes), pedestrian devkit evaluation. Criterion: pedestrian AMOTA; ties broken by fewer pedestrian IDS, then the smaller parameter |
| Final comparison | val-23 (23 scenes, 914 keyframes; heavily analysed, non-pristine) and mini_val (2 scenes, 81 keyframes), with configurations fixed in advance. Pedestrian via the official devkit. Bicycle / motorcycle are identical to E2 by construction (exact per-class equivalence, Phase 10), so VRU AMOTA = (ped + E2 bicycle + E2 motorcycle) / 3 |
| Grid | M1 `--dir-weight` ∈ {0.1, 0.3, 1.0}; M2 `--traj-weight` ∈ {0.1, 0.3, 1.0}; deferral `--defer-margin` ∈ {0.05, 0.1}; then M3 = best M1 + best M2 (0.1 + 0.1); E3 = M3 on ambiguous rows (margin 0.1); E4 = M3 on groups |
| Fairness | Identical detections, scenes, class definitions, score thresholds, scene resets and reporting policy; only the pedestrian association differs. GT is never used at inference. |
| Identity metrics | py-motmetrics at score ≥ 0.3 (Phase-10 protocol, self-tested) |

Commands:

```bash
python scripts/cp4_ambiguity_analysis.py --records <trainval records> --detections <dets> --scenes <train-61 | val-23> \
    --out-json results/checkpoint_4/phase_11/ambiguity_diagnostics_<split>.json --out-csv results/checkpoint_4/phase_11/ambiguity_analysis_<split>.csv \
    --out-matrices artifacts/checkpoint_4/phase_11_matrices_<split>.json            # E1 (diagnostics only)
python scripts/cp3_run_variants.py --variants artifacts/checkpoint_4/phase_11/variants_stage{1,2}.json --split train61 \
    --out-root artifacts/checkpoint_4/phase_11 --res-root results/checkpoint_4/phase_11 --eval-classes pedestrian
python scripts/cp3_run_variants.py --variants artifacts/checkpoint_4/phase_11/variants_final.json --split {val23,mini_val} ... --eval-classes pedestrian
python scripts/cp4_assignment_compare.py ... --variant-route artifacts/checkpoint_4/phase_11/routes/M3_combined.json
python scripts/cp3_per_scene_eval.py --methods C4=... M3=... E3=... Defer=... --reference C4 --out-root results/checkpoint_4/phase_11/per_scene
python scripts/cp4_identity_metrics.py ... --labels E0 M3 E3_ambiguous Defer0.1   # env uniad2.0
```

Tests (`tests/test_crowd_aware.py`, 12) cover:

* baseline mode equals `KFTracker` (Euclidean and Mahalanobis-velocity);
* a crossing that position-only matching swaps, resolved by the trajectory
  term with noisy detector velocities and by the direction term with reliable
  ones (both directions asserted);
* stationary pedestrians get no direction penalty;
* ambiguous vs non-ambiguous rows and group expansion;
* multiple competing tracks stay one-to-one;
* deferral keeps the track and prevents a duplicate birth;
* a missed detection followed by recovery;
* noisy velocities never split an isolated track;
* empty input, scene reset and determinism;
* optimality of the global solve (brute force).

Full suite: **96 passed**; ruff clean.

## D. Quantitative results

### D.1 Is ambiguity correlated with real failures? (11.1, E1 = diagnostics only)

The logger leaves outputs identical
(`E1_diagnostics_no_behaviour_change.json`: 914 frames, 8,352 outputs,
identical). Associations were labelled offline with GT
(`ambiguity_diagnostics_{train61,val23}.json`, `ambiguity_analysis_*.csv`).

| | train-61 | val-23 |
|---|---:|---:|
| Pedestrian associations (labelled) | 13,123 (12,419) | 5,671 (4,975) |
| Incorrect (identity change at that association) | 289 (2.3 %) | 229 (4.6 %) |
| AUC: global Δ (assignment sensitivity) / column margin / row margin | 0.674 / 0.666 / 0.629 | 0.718 / 0.728 / 0.682 |
| AUC: frames unobserved before the match | 0.662 | 0.619 |
| AUC: detections within 2 m / nearest-neighbour distance | 0.558 / 0.535 | 0.621 / 0.623 |
| Detector "column margin < 0.1": flagged / precision / recall | 3.0 % / 18.4 % / 23.9 % | 5.0 % / 27.7 % / 30.1 % |
| Error rate flagged vs unflagged | 18.4 % vs 1.8 % | 27.7 % vs 3.4 % |
| Detector "global Δ < 0.3": flagged / precision / recall | 1.7 % / 8.2 % / 5.9 % | 2.1 % / 12.7 % / 5.7 % |
| Errors in completely unambiguous columns (one feasible track) | 146 of 289 (50 %) | about 86 of 229 (38 %) |

Error rate by condition (train-61 / val-23):

* **Temporal gap before the match:**
  * 0 frames 1.6 % / 3.5 %; 1 frame 9.4 % / 12.9 %; 2–3 frames 15.9 % / 25.6 %; ≥ 4 frames **34.7 % / 45.9 %**.
  * Main pass 1.6 % / 3.5 % vs **reactivation pass 16.3 % / 24.7 %**.
* **Pedestrian detections within 2 m:**
  * none 2.0 % / 3.5 %; 3–4 4.4 % / 7.5 %; ≥ 5 6.3 % / **14.5 %**.
* **Nearest-neighbour distance < 1 m:** 3.1 % / 6.4 %, vs 1.9 % / 3.1 % for ≥ 3 m.

Figures: `outputs/checkpoint_4/phase_11/ambiguity_visualizations/ambiguity_error_rates.png`
and `cost_matrices_incorrect_cases.png`. The latter shows real scene-0016
components with the chosen pairs boxed, red where GT shows a wrong identity.
Several wrong choices there have a very low cost: another person sits exactly
where the track was predicted.

### D.2 Development grid (train-61, pedestrian devkit; `motion_ablation.json`, `group_association_ablation.json`)

| Variant | Ped AMOTA | Ped IDS | Ped FRAG | Recall |
|---|---:|---:|---:|---:|
| **M0 = E0 (E2 pedestrian = C4)** | **0.8697** | **86** | 53 | |
| M1 direction w 0.1 / 0.3 / 1.0 | 0.8695 / 0.8695 / 0.8692 | 88 / 88 / 87 | 53 | |
| M2 trajectory w 0.1 / 0.3 / 1.0 | 0.8697 / 0.8685 / 0.8680 | 89 / 94 / 100 | 52 / 48 / 52 | |
| M3 = direction 0.1 + trajectory 0.1 | 0.8696 | 90 | 52 | 0.920 |
| E3 = M3 on ambiguous rows (1,096 rows) | 0.8696 | 90 | 52 | 0.920 |
| E4 = M3 on groups (1,282 rows) | 0.8696 | 90 | 52 | 0.920 |
| Deferral, margin 0.05 / 0.1 | 0.8299 / 0.8317 | 83 / 90 | 68 / 84 | 0.873 (0.1) |

**Selection: E5 = E0.** No variant exceeds E0's pedestrian AMOTA on
development data (M2 w0.1 ties at 0.8697, with 89 vs 86 IDS).

### D.3 Held-out comparison (val-23 / mini_val; pedestrian official devkit; `comparison.json`)

| Split | Method | Ped AMOTA | Ped IDS | Ped FRAG | Ped recall | Ped FP | VRU AMOTA (derived) | Tracker ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val-23 | C0 (reference) | 0.7905 | 56 | 36 | — | — | 0.6742 | 2.5 |
| | **E0 = E2** | 0.8091 | 49 | 42 | **0.847** | 771 | 0.6804 | 2.9 |
| | E2: motion M3 | 0.8092 | 46 | 40 | 0.844 | 744 | 0.6804 | 8.4 |
| | E3: ambiguity-aware | **0.8095** | 45 | **39** | 0.843 | 741 | **0.6805** | 3.0 |
| | E4: group-aware | **0.8095** | 45 | **39** | 0.843 | 741 | **0.6805** | 3.2 |
| | Deferral 0.1 | 0.7471 | **43** | 40 | 0.790 | **731** | 0.6597 | 2.9 |
| mini_val | E0 = E2 | **0.8500** | 2 | 0 | 0.876 | 184 | **0.7223** | 10.2 |
| | M3 / E3 / E4 | 0.8497 | 3 | 0 | 0.878 | 193 | 0.7222 | 11–17 |
| | Deferral 0.1 | 0.8318 | 2 | 1 | 0.808 | 120 | 0.7162 | 11.2 |

**Per scene** (val-23, pedestrian devkit per scene, paired vs E0 = C4, 20
scenes with evaluable GT; `per_scene/per_scene_pedestrian.json`,
`per_scene_metrics.csv`):

| Variant | Mean ΔAMOTA [95 % CI] | Better / worse / tied |
|---|---:|---:|
| M3 | +0.0003 [−0.0007, +0.0017] | 3 / 3 / 14 |
| E3 | +0.0004 [−0.0007, +0.0018] | 4 / 2 / 14 |
| Deferral | **−0.0264 [−0.0438, −0.0105]** | 5 / 11 / 4 |

### D.4 Association-specific evidence (val-23 unless stated)

| | E0 | M3 | E3 | Deferral 0.1 |
|---|---:|---:|---:|---:|
| Wrong associations, train-61 (GT-labelled) | 289 | 287 | — | **230** (−20 %) |
| Wrong associations, val-23 | 229 | 232 | — | **145** (−37 %) |
| Associations committed, val-23 | 5,671 | 5,671 | — | 5,005 |
| Wrong reactivations, val-23 | 63 | 67 | — | **44** |
| Wrong association followed by another within 5 frames | 90 | 91 | — | **43** |
| Ped IDF1 @0.3 (recall / precision) | 0.8115 (0.749 / 0.892) | **0.8122** (0.749 / 0.892) | 0.8120 | 0.7780 (**0.687** / 0.900) |
| Ped consecutive switches @0.3 | 161 | 157 | 158 | **116** |
| Identity changes: neighbour swaps / < 1 m proximity | 277 events: 66 / 83 | — | 275: 65 / 83 | **174: 29 / 43** |
| Tracker loss while detected / detector miss | 78 / 16 | — | 79 / 14 | 82 / 6 |
| Identity changes in scenes 0016–0018 | 195 | — | 191 | **110** |

First differing decision, M3 vs E0
(`assignment_compare_M3_val23.json`,
`outputs/checkpoint_4/phase_11/assignment_comparisons/first_differing_assignments_M3_val23.png`):
only 8 of 23 scenes ever receive a different decision. 6 of these 8 are in the
lost-track reactivation pass: a different lost track takes the same detection.

### D.5 Event coverage (`event_coverage.json`)

| Event (all VRU, val-23) | Method | Both ends tracked / eligible | Conditional | End-to-end |
|---|---|---:|---:|---:|
| Camera handoff | E0 | 199 / 229 | 97.0 % | 84.3 % |
| | E3 | 199 / 229 | 97.0 % | 84.3 % |
| | Deferral | 180 / 229 | **99.4 %** | 78.2 % |
| Handoff after a gap | E0 / E3 / deferral | 60 / 60 / 52 of 81 | 91.7 / 93.3 / 94.2 % | 67.9 / 69.1 / 60.5 % |
| Occlusion, same camera | E0 / E3 / deferral | 174 / 174 / 151 of 319 | 90.2 / 90.8 / 90.7 % | 49.2 / 49.5 / 42.9 % |

### D.6 Runtime

* Tracker CPU time on val-23: E0 2.9 ms, E3 3.0 ms, E4 3.2 ms, M3 8.4 ms,
  deferral 2.9 ms per frame.
* The ambiguity analysis adds per-pair component LSA solves (diagnostics
  only).
* No GPU or memory change.

## E. Ablation (val-23, pedestrian, relative to E0)

| Component | ΔAMOTA | ΔIDS | ΔFRAG | Δ wrong associations |
|---|---:|---:|---:|---:|
| + velocity-direction consistency (dev: −0.0002 at best) | — (not run on test) | | | |
| + short-term trajectory consistency (dev: ±0.0000 at best) | — (not run on test) | | | |
| + combined motion terms, all rows (M3) | +0.0001 | −3 | −2 | +3 |
| + restricted to ambiguous rows (E3) | +0.0004 | −4 | −3 | — |
| + group scope (E4) | +0.0004 | −4 | −3 | — |
| + deferral of ambiguous matches | **−0.0620** | −6 | −2 | **−84** |

## F. Failure analysis

* **Fixed (deferral only).** About half of neighbour swaps and proximity
  confusions; wrong reactivations −30 %; error cascades −52 %. Dense-scene
  identity changes 195 → 110.
* **New errors (deferral).**
  * 666 fewer committed associations: pedestrian recall 0.847 → 0.790 in the
    devkit and 0.749 → 0.687 at score 0.3.
  * More events without a track at an end: occlusion 145 → 168 of 319.
  * Hence lower AMOTA, IDF1 and end-to-end event success.
* **Remaining (all variants).**
  * Errors are dominated by **recovery after gaps**: the reactivation pass is
    wrong 16–25 % of the time vs 1.6–3.5 % in the main pass, and ≥ 4-frame gaps
    are wrong 35–46 %.
  * About 38–50 % of wrong associations are not ambiguous in cost: a different
    person occupies the predicted position, typically while the original
    person is occluded or missed. No motion-only cost can detect these.
  * Tracker loss while detected (78–82 events) is unchanged by every variant.
* **Lost-track interaction (11.5).**
  * Lost tracks do not compete with active tracks in the main pass (C4's
    active / lost split).
  * Wrong reactivations: 105 (train-61, 15 tracks more than once) and 63
    (val-23, 10 tracks more than once).
  * 28–39 % of wrong associations are followed by another wrong one of the
    same track within 5 frames, so a single wrong match does propagate (via
    the corrupted state).
  * Deferral halves these cascades.
* **Visualisations.**
  * `outputs/checkpoint_4/phase_11/dense_pedestrian_cases/E2_scene-0016/`: a
    six-camera + BEV montage of a dense scene with predicted IDs and GT.
  * `ambiguity_visualizations/`: error rates and real cost matrices.
  * `assignment_comparisons/`: before/after assignments.
  * The Checkpoint-3 BEV before/after ID-swap plot
    (`outputs/checkpoint_3/phase_06/kf_case_scene-0016_f10.png`) shows the
    same scene's swap mechanism.
  * No new BEV swap plot was produced for Phase 11 because no kept variant
    changes the swaps.

## G. Interpretation

* **Observed.**
  * Ambiguity predicts errors moderately (column margin flags 3–5 % of
    associations containing 24–30 % of the errors; error rate 6–8× baseline).
    Temporal gap is the strongest predictor.
  * Motion-consistency terms leave both AMOTA and labelled wrong associations
    unchanged.
  * Deferral trades about 37 % fewer wrong associations for about 12 % fewer
    committed associations and a significant AMOTA loss.
* **Plausible explanations.**
  * C4's 4-D calibrated Mahalanobis gate already uses detector velocity, so a
    direction term is largely redundant.
  * The trajectory fit uses the same observations as the KF, so it adds
    little except after a KF corruption, which is rare.
  * Deferral loses coverage because a deferred detection is neither output
    nor allowed to start a track.
* **Unverified hypothesis (next step).** Output the deferred detection's box
  under a provisional or tentative identity, and resolve the identity later
  (multi-hypothesis / delayed commitment). This might keep deferral's identity
  benefit without its coverage cost. Not implemented here.
* **Statistical uncertainty.** M3 / E3 / E4 changes are within per-scene CIs
  that include 0. The deferral loss is significant at 95 %.

## H. Limitations

* Development data (train-61) is inside BEVFusion's training split, and its
  error rate (2.3 %) is half of val-23's (4.6 %). Weights tuned there may
  under-weight crowd effects.
* val-23 has been heavily analysed (non-pristine). The dense scenes 0016–0018
  were used for diagnostics, never for tuning.
* GT labelling of associations uses nearest-GT within 1 m. It cannot label
  about 5–12 % of associations, and it attributes an identity change to the
  association where it first appears.
* Only the pedestrian class was modified and evaluated. VRU AMOTA is derived
  from the exact per-class equivalence with E2.
* There are no HOTA / AssA metrics (N/A, Phase 10).

## I. Decision

* **REVERT** motion-consistency terms (M1–M3) and ambiguity / group-scoped
  terms (E3 / E4): no development gain, and test changes within noise.
* **KEEP AS EXPERIMENTAL** the deferral mechanism (`--defer-margin`). It is
  the only intervention that substantially reduces crowd identity confusions,
  but in its current form it costs too much coverage to be a default.
* **Final Phase-11 method: E5 = E0 = E2**, the class-specific tracker.

Answers to the acceptance questions:

1. **Is ambiguity correlated with real identity failures?** Moderately: AUC
   0.67–0.73; flagged associations are 6–8× more error-prone. The temporal gap
   is the clearest predictor by error rate (35–46 % at ≥ 4 frames), and
   38–50 % of errors are unambiguous.
2. **Does temporal motion consistency reduce pedestrian ID switches?** No.
   Devkit IDS −3 / −4 (noise), labelled wrong associations +3, switches at 0.3
   −4.
3. **Does crowd-aware association reduce neighbour swaps?** Motion-based: no
   (66 → 65). Deferral: yes (66 → 29).
4. **Better association quality at comparable recall?** No. Where recall is
   comparable (M3 / E3), identity quality is unchanged (IDF1 0.8115 →
   0.8120). Deferral's gains come with 6 points lower recall, and its IDF1
   falls.
5. **Fragmentation or false-positive regressions?**
   * M3 / E3: no (FRAG −2 / −3, FP −27 / −30).
   * Deferral: devkit pedestrian FRAG is about equal, but coverage loss
     dominates (recall −0.057, end-to-end event success −6 points).
6. **Better occlusion recovery?**
   * Conditional preservation: unchanged (90.2–90.8 %).
   * End-to-end: E3 +0.3 points; deferral −6.3 points.
7. **Is VRU AMOTA preserved across classes?** Yes for M3 / E3 / E4 (0.6804 →
   0.6805; bicycle and motorcycle untouched). No for deferral (0.6597).
8. **Is the runtime overhead justified?** E3 / E4 cost +0.1–0.3 ms but bring
   no measurable benefit. M3 costs +5.5 ms. Not justified.

## J. Completion status

**PASS**
