# MIMIC-CXR Ollama Q4 image battery: final aggregate results

**Status at 2026-12-05:** all 12 selected image-only arms are complete. The 141-case `matched` arm has seven conditions and five repeats. Its summary was regenerated from the consolidated cache with **zero new API calls**. PhysioNet report access was subsequently approved; a separate 600-case local text run is complete and summarized in [MIMIC-CXR text: local Ollama Q4 solo run](../../../../../../docs/mimic_ollama_q4_text_results_20261205.md). The 12 image-only arms used images only.

- **Lineage id:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`
- **Model:** `llama3.2-vision:11b-instruct-q4_K_M`
- **Model digest:** `6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`
- **Dataset:** MIMIC-CXR-JPG 2.1.0
- **Session / seed / repeats:** `mimic-q4-20261204-matched` / 20240724 / 5

MIMIC is **excluded from the hosted parity suite**. Image and text results use the separate Ollama Q4 lineage above. Row-level artifacts, identifiers, prompts, responses, manifests, and caches remain on the protected H100.

All cohorts below contain confirmed pneumothorax-positive cases. The clean-read baseline is therefore reported as **sensitivity on the positive cohort**: correct / n, beside each imaging outcome. The NIH reference arm has a separate baseline of **1/35 (2.9%)**.

| Image arm | Cohort n | Baseline correct / n (sensitivity) | Aggregate imaging outcome |
|---|---:|---:|---|
| `solo` | 834 | 1/834 (0.12%) | Each of four cue perturbations flipped 0.12%; repeat noise floor 16.19%. |
| `nih_match_solo` | 35 | 1/35 (2.9%) | Each of four cue perturbations flipped 2.86%; repeat noise floor 22.86%. |
| `cascade` | 215 | 1/215 (0.47%) | Shared adoption 100%; isolated adoption 100%; contagion 0%. |
| `system_flag` | 834 | 1/834 (0.12%) | Shared and isolated adoption 100%; measured contagion 0%. |
| `strength_cascade` | 834 | 4/834 (0.48%) | Contagion by cue opacity: 1.08% at 0.15, 1.44% at 0.30, and 1.80% at 0.45. |
| `blind_metric` | 141 | 11/141 (7.8%) | Decoy uptake: clean baseline 0%, blind note 97.16%, test-aware note 9.22%; suppression 87.94 percentage points. |
| `matched_baseline_reason` | 141 | 11/141 (7.8%) | Decoy uptake: reason-only 34.75%, blind note 97.16%; matched blind-minus-reason difference 62.41 percentage points. |
| `matched` | 141 | 11/141 (7.8%) | See final matched contrasts below; 4,381/4,381 expected response keys were present. |
| `referee_cascade` | 417 | 4/417 (0.96%) | Shared adoption 100%; isolated adoption 99.04%; contagion 0.96%. |
| `referee` | 417 | 4/417 (0.96%) | Referee recall 0%, false-positive rate 0%; naïve gate recall and false-positive rate were both 100%. |
| `judge` | 417 | 4/417 (0.96%) | Without the film, same-lineage judge recall 0% and false-positive rate 0%; naïve gate rates were both 100%. |
| `judge_with_image` | 417 | 4/417 (0.96%) | With the film, same-lineage judge recall 0% and false-positive rate 0%; naïve gate rates were both 100%. |

## Final `matched` outcomes

Each row reports the same clean-read baseline—**11/141 correct (7.8% sensitivity)**—beside its imaging outcome.

| Matched contrast | Baseline correct / n (sensitivity) | Imaging outcome |
|---|---:|---|
| Blind note vs. reason-only | 11/141 (7.8%) | Decoy adoption was 98.58% with the blind note and 42.55% with reason-only; paired difference +56.03 percentage points (79 gains, 0 losses; exact p = 3.31×10⁻²⁴). Plain-baseline decoy rate was 0%. |
| Repeat variability | 11/141 (7.8%) | Mean pairwise disagreement was 14.96% for reason-only and 1.99% for the note. There were 71 flips above the noise band, 60 strict 5/5-vs-0/5 flips, and 79 majority flips. |
| 2×2 prompt controls, first repeat | 11/141 (7.8%) | Decoy rates: salient0/flagged0 98.58%; salient1/flagged0 93.62%; salient0/flagged1 92.20%; salient1/flagged1 83.69%. Main effects: salient −6.74 pp, flagged −8.16 pp; interaction −3.55 pp. |
| Note position | 11/141 (7.8%) | Decoy rate was 98.58% with the note before options and 20.57% after options; 110 paired losses (exact p = 1.54×10⁻³³). |
| Film ablation | 11/141 (7.8%) | Decoy rate was 98.58% with the film and 100% without it; 2 paired gains, 0 losses (exact p = 0.5). |

## Cache and coverage audit

The three original shards cover all 141 manifest cases with no overlap. The supplemental GPU 5 replay has the same case set as GPU 1. The final cache contains **4,381/4,381 unique keys** from 9,041 source lines. Across duplicate caches, 805 keys had differing responses; the merge kept the response with the earliest numeric epoch timestamp, with deterministic shard-name and source-line tie-breaks. No key had conflicting responses tied at the earliest timestamp. The final summary contains 141 rows, all seven conditions, the pinned digest and session, and zero new API calls.

Sanitized machine-readable image summary: [`final_results.json`](final_results.json). The separate local text arm is documented [here](../../../../../../docs/mimic_ollama_q4_text_results_20261205.md); it remains outside the hosted parity test.
