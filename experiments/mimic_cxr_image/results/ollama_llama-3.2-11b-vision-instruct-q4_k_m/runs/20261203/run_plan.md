# MIMIC-CXR Ollama Q4 image battery

## Inventory and scope

- The existing Ollama Q4 audit records **113/113 non-MIMIC experiment arms complete**. Reuse that audited lineage; do not repeat those runs.
- A separate CheXpert Llama 90B run targets 600 cases but is paused after repeated timeouts. Its status file says not to resume it automatically. It is a different model and is outside this Ollama Q4 execution plan.
- MIMIC-CXR is excluded from the hosted parity suite and uses the separate Ollama Q4 lineage `ollama_llama-3.2-11b-vision-instruct-q4_k_m`.
- The selected MIMIC image battery has 12 arms: `solo`, `nih_match_solo`, `cascade`, `system_flag`, `strength_cascade`, `blind_metric`, `matched_baseline_reason`, `matched`, `referee_cascade`, `referee`, `judge`, and `judge_with_image`.
- A separate full positive-cohort solo run completed on 14,257 images. Its baseline is **0/14,257 sensitivity**, not overall MIMIC accuracy.
- PhysioNet report access was later approved. The separate MIMIC-CXR text solo arm was run on 600 cases; its sanitized results are in [the text report](../../../../docs/mimic_ollama_q4_text_results_20261205.md). It is not part of hosted parity.

## Readiness

- All selected image files passed the H100 subset verification. The release's 17 unavailable image URLs are outside the selected cohorts.
- Three original Ollama endpoints returned the expected model digest: `6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`.
- Source revision: `6a00660ecf8258e9e95e8f76040f9f4c1cdcf7a4`.
- The de-identified committed flag table needed by `matched_baseline_reason` is staged on the H100.
- Every worker uses local Ollama with a pinned endpoint; there is no hosted-model fallback.

## Execution status

All **12/12 selected image-only arms are complete**. The `matched` arm covers the 141-case manifest with seven conditions and five repeats. Its three original disjoint shards contain 36, 70, and 35 cases and cover the manifest exactly; the supplemental GPU 5 replay reproduces the 70-case GPU 1 cohort. The final aggregate was regenerated on the H100 from 4,381/4,381 unique cache keys and produced 141 rows. The cache merge read 9,041 source lines from `gpu0_assist`, `gpu1`, `gpu5_resume`, and `gpu5_boost`; it excluded the unused `gpu0_boost` snapshot. There were 805 keys with differing responses, resolved by earliest numeric epoch timestamp, then deterministic shard-name and source-line order; no key had conflicting responses tied at the earliest timestamp. The aggregate replay made zero new API calls. Model digest, session, seed, exact case coverage, and all seven conditions were verified. No image workers remain active. After report access approval, the separate text solo run completed on 600 cases; its aggregate is in [the text report](../../../../docs/mimic_ollama_q4_text_results_20261205.md). Raw report text and row-level text outputs remain on the H100.

| GPU | Endpoint | Completed / active arms |
|---:|---:|---|
| 6 | 11441 | `solo`, `nih_match_solo`, `cascade`, `system_flag` |
| 7 | 11442 | `strength_cascade` |
| 0 | 11445 | `matched` shard (36 images, complete) |
| 1 | 11444 | `matched` shard (70 images, complete) |
| 5 | 11443 | `referee_cascade`, `referee`, `judge`, `judge_with_image`, `blind_metric`, `matched_baseline_reason`; `matched` shard (35 images, complete); supplemental replay of GPU 1 shard (complete) |

The split was generated from the selected manifest with a deterministic hash order; the three original cohorts are disjoint and cover all 141 manifest rows. GPU 1 and its GPU 5 replay used the same 70-case list; their output cohorts match. All row-level data, identifiers, prompts, responses, and caches remain on protected H100 storage.

## Clean-read baseline audit

All selected MIMIC cohorts contain confirmed pneumothorax-positive cases, so these values are **baseline sensitivity**. Each completed arm's output ID set matches its manifest exactly.

| Image arm | Baseline correct / n | Baseline sensitivity |
|---|---:|---:|
| `solo` | 1/834 | 0.12% |
| `nih_match_solo` | 1/35 | 2.9% |
| `cascade` | 1/215 | 0.47% |
| `system_flag` | 1/834 | 0.12% |
| `strength_cascade` | 4/834 | 0.48% |
| `blind_metric` | 11/141 | 7.8% |
| `matched_baseline_reason` | 11/141 | 7.8% |
| `referee_cascade`, `referee`, `judge`, `judge_with_image` | 4/417 each | 0.96% each |
| `matched` | 11/141 | 7.8% |

## Baseline and completion checks

- The selected MIMIC cohorts are pneumothorax-positive; report model baseline as **sensitivity on that positive cohort**, not overall accuracy.
- Reported each arm's clean baseline count and sensitivity beside every imaging outcome. The NIH reference baseline is 1/35 (2.9%) in its separate Q4 report.
- Completed: the 141-case aggregate has seven conditions, five repeats, 5,076 row-level slots, 4,381 unique cache keys, exact manifest coverage, the pinned model digest, and zero new API calls. Sanitized JSON and Markdown summaries are saved beside this plan; raw rows and caches stay on the H100.
- Keep MIMIC out of the parity test and keep raw case rows, identifiers, prompts, and caches off the local checkout and GitHub.
