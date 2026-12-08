# Checkpoint 4 — Class-specific MOT and crowd-aware association

The goal is more reliable 3D VRU tracking, especially pedestrian identity in
dense scenes. BEVFusion stays frozen; there is no training.

## Progress

| Phase | Report | Status | Main finding |
|---|---|---|---|
| 10 — Class-specific MOT | [phase_10_class_specific_mot.md](phase_10_class_specific_mot.md) | **PASS** | C4 for pedestrians + C0 for the other classes (E2): val-23 VRU AMOTA **0.6804** (C0 0.6742, C4 0.6649), exact per class. mini_val 0.7223 (lower than C0); per-scene gain not significant |
| 11 — Crowd-aware association | [phase_11_crowd_aware_association.md](phase_11_crowd_aware_association.md) | **PASS** | Ambiguity predicts errors moderately (AUC 0.67–0.73); motion-consistency / ambiguity / group terms: no measurable gain (REVERT); deferral halves crowd swaps but costs −0.062 pedestrian AMOTA (KEEP AS EXPERIMENTAL); E5 = E2 |
| Final summary | [final_summary.md](final_summary.md) | done | |

## Current reference

* **E2 class-specific tracker:** `scripts/cp4_track_class_specific.py --route-json artifacts/checkpoint_4/phase_10/route_E2.json`.
* C0, C4 and H2 are kept as Checkpoint-3 references. They were re-run byte-identically
  (`results/checkpoint_4/phase_10/baseline_reproducibility.json`).

## Protocol

Same as Checkpoint 3:

* select on train-61;
* final comparison on val-23 / mini_val with fixed configurations (val-23 has
  been analysed heavily and is disclosed as non-pristine);
* official devkit for AMOTA;
* supplementary identity metrics at score ≥ 0.3 (py-motmetrics; not official).
