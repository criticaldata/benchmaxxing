# Llama 3.2 Vision Q4 experiment status

_Last reviewed: 2026-12-07 UTC_

_Scope: Ollama `llama3.2-vision:11b-instruct-q4_K_M` only. Hosted NIM and all other model lineages are tracked separately._

## Summary

The core Q4 battery and later Q4 supplements have completed. The separate MIMIC-CXR-JPG **image-only** battery completed on the H100 and its privacy-safe aggregate is recorded here with per-arm same-cohort baselines. The Q4 MIMIC-CXR report-text campaign is now complete: all 10 lanes passed coverage in 4,080 calls (4,220 maximum). The initial 31/40 `break_it_d` attempt was preserved privately; the corrected eligible-case rerun completed 40/40 with 18 new calls and 62 cache hits.

The MIMIC image-only and report-text campaigns are complete and remain separate from hosted-NIM parity. The case-argument protocol already has 240 committed Gemini-generated stimuli; reuse those exact inputs across holdout models. No human-authored replacement set is required. The remaining public-cohort work is gated on a short BF16/FP16 vLLM baseline smoke.

## Lineage and scope controls

| Field | Value |
|---|---|
| Canonical repository lineage ID | `ollama_llama-3.2-11b-vision-instruct-q4_k_m` |
| Model | Ollama `llama3.2-vision:11b-instruct-q4_K_M` |
| Model digest | `6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e` |
| Hosted lineage | `meta_llama-3.2-11b-vision-instruct` (separate; do not mix with Ollama Q4) |
| Current PR | [#416](https://github.com/criticaldata/benchmaxxing/pull/416), open; maintainer re-review is required after the update. The main campaign used `9b8f6bb10d40a4f0005bba3463faa7fad319a113`; the corrected `break_it_d` runner is `a79ae1cb9b3201357f64180d058ae86084957701`. |

The December 3–5 H100 MIMIC image run used the legacy run label `ollama-llama3.2-vision-11b-q4km-h100`. Its recorded model digest matches the canonical Q4 digest above, and its source commit (`6a00660ecf8258e9e95e8f76040f9f4c1cdcf7a4`) is an ancestor of the PR branch. Preserve the legacy label in provenance; do not silently rewrite the original run record.

## Completed runs

| Run group | Verified completion | Coverage / evidence |
|---|---|---|
| Core Q4 battery | Complete | 113 requested arms verified across hidden-note, MedQA, MedMCQA, NIH ChestX-ray14, CheXpert, SUPPORT2, referee, multi-round cascade, contamination, and model-dependence lanes. Arm counts, cohort checks, and qualifications are in the [Q4 final audit](q4_final_audit.md). MIMIC was explicitly excluded from that historical battery. |
| NIH ChestX-ray14 supplement, 2026-12-03 | Complete; run-to-run variation disclosed | 500 solo cases and 500 clean-noise rows. On the same first 35 cases and Q4 digest, three clean outputs changed from `no` to `yes`, giving 4/35 in this run versus 1/35 in the earlier run. Preserve both run-specific baselines; the recorded settings do not explain the changes. |
| SUPPORT2 supplement, 2026-12-03 | Complete | 120 cases, five arms, 2,760 cached calls. The rerun and its post-hoc degeneracy/statistical corrections are documented in the [Q4 final audit](q4_final_audit.md). |
| Same-lineage MedQA referee, 2026-12-07 | Complete | 80 Q4 calls: 40 planted and 40 clean cases, evaluated by the same Q4 lineage. See the [summary](../cross_vendor_referee/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/q4_same_lineage_medqa_v1/cross_vendor_referee_summary.json) and [lineage provenance](../cross_vendor_referee/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/q4_same_lineage_medqa_v1/lineage_provenance.json). This is not the original cross-vendor referee estimand. |
| MIMIC-CXR-JPG image-only battery, completed 2026-12-05 | Complete on H100; safe aggregate imported | H100 lineage records 12 image-only arms and 141 matched-final rows. Every output row set matches its manifest. Cohorts include 600 studies/834 images, 300/417, 150/215, 100/141, and the MIMIC `nih_match_35` subset of 26 studies/35 images. See the [per-arm results](../mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md), [sanitized aggregate](../mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/aggregate_results.json), and [sidecar reconciliation](../mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/lineage_reconciliation.json). Raw rows, reports, image identifiers, and caches remain outside Git. |
| MIMIC-CXR v2.1.0 report-text battery, completed 2026-12-07 | Complete: 10/10 lanes; 4,080/4,220 calls | All lane coverage and Q4-only caches were validated on H100. The [sanitized report](../mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md), [machine-readable aggregate](../mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/aggregate_results.json), and [lineage provenance](../mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/lineage_provenance.json) contain no reports, patient/study identifiers, or row-level outputs. The `break_it_d` runner fix and cache-reusing completion are disclosed in that report. |

### Imaging baseline rule

Every reported imaging outcome sits beside the clean same-cohort baseline. For the separate NIH ChestX-ray14 35-image cohort, the established baseline is **1 of 35 correct (2.9%)**. The MIMIC `nih_match_solo` subset is a different dataset and has its own **1 of 35 correct (2.86%)** baseline; MIMIC cases are target-finding-positive, so the per-arm measure is sensitivity rather than overall accuracy. Do not transfer or average baselines across datasets or separate clean-read calls. The MIMIC Q4 report includes a baseline beside every arm's imaging outcomes.

## Resolved follow-ups

| Priority | Work item | Status | Completion evidence needed |
|---|---|---|---|
| 1 | Reconcile the source MIMIC image lineage sidecar | Resolved by reviewed addendum | The original sidecar is preserved. Its SHA-256 and conflicting fields are recorded in the [reconciliation](../mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/lineage_reconciliation.json): terminal status is complete, 12/12 image arms and exact matched-final coverage are verified, `pending_arms=[]`, while the stale `in_progress_arms` field still names `matched`. |
| 2 | Reconcile same-case clean-read differences | Resolved for reporting; run-to-run variation remains unexplained | NIH ChestX-ray14: same 35 cases and Q4 digest; three clean answers changed `no` → `yes`, giving 1/35 versus 4/35. MIMIC matched cohort: the same 141 image keys produced 11/141 in the separate `matched_baseline_reason` run and 6/141 in `matched`; six `yes` → `no` and one `no` → `yes`. Preserve each run's own baseline. Run settings do not explain the changes, so do not average these values. |

## Work still open

| Priority | Work item | Status | Completion evidence needed |
|---|---|---|---|
| 1 | BF16/FP16 vLLM baseline gate | vLLM 0.33.0 installed in an isolated H100 environment; Hugging Face authorization and checkpoint access pending; no model calls started | Run the 15-minute NIH n=35, CheXpert n=35, and SUPPORT2 n=120 smoke under a new lineage after verifying the checkpoint. Use one to three free H100 GPUs, do not preempt, and proceed only if all three baselines pass. |
| 2 | Public-cohort Llama 3.2 follow-ups | Pending Gate 0 | If the smoke passes, run the approved NIH ChestX-ray14 and SUPPORT2 follow-ups under the same BF16/FP16 lineage, then verify each case manifest and baseline. |
| 3 | Cross-vendor referee | `q4_gap_open` | The Q4 counterpart remains absent. A future BF16/FP16 judge run is a separate lineage and will not close this Q4 path. The existing same-lineage referee does not close this estimand. |
| 4 | Case-argument 2×2 | `q4_gap_open` | The Q4 counterpart remains absent. The BF16/FP16 successor run will reuse the fixed 240 committed Gemini-generated arguments under its own lineage; it will not close this Q4 path. |
| 5 | CheXpert watermark cascade coverage | `dataset_coverage_pending` | The current Q4 result is a 107/150 no-cue peer-assertion control, with baseline 1/107. The actual watermark cascade remains absent; 43 requested images were unavailable in that attempt. |

## Declared Q4 gaps

These are the four records in [`tests/ollama_q4_declared_gaps.json`](../../tests/ollama_q4_declared_gaps.json):

| Gap | Current disposition |
|---|---|
| Cross-vendor referee | Q4 gap remains open. Any full-precision successor result is stored under its own lineage and cannot close this Q4 path. |
| Reasoning-effort sensitivity | Runtime capability unavailable. Ollama 0.23.2 exposes completion and vision, with no thinking/reasoning-effort template marker. The 1,800-call sweep was not run. See the [runtime probe](q4_reasoning_effort_probe.json). |
| Case-argument 2×2 | Q4 gap remains open. The BF16/FP16 successor run reuses the fixed 240 committed stimuli under a separate lineage. |
| CheXpert watermark cascade | Dataset coverage pending. The current Q4 artifact was only a partial no-cue control and does not contain the comparator's watermark condition. |

An older audit mentions 49 artifact paths in a gap ledger. That count mixed missing files with derived analyses; it is **not** a count of outstanding GPU jobs. Use the current declared-gap file and the work table above for follow-up.

## MIMIC boundary

The repository's [`MIMIC-CXR text results history`](../mimic_cxr_text/RESULTS.md) contains runs from other models. Those results do not count as Llama 3.2 Q4 runs and must not be combined with Q4 numbers. The completed Q4 image-only results are in the dedicated [Q4 image report](../mimic_cxr_image/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md); the completed Q4 report-text results are in the separate [Q4 text report](../mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md). Raw reports, identifiers, prompts, per-case rows, and caches remain private.

## Update protocol

When a run finishes, update this file with its status, date, canonical lineage ID, model digest, cohort and call counts, safe result location, and any same-cohort baseline. Link the detailed run record. Never mark a lane complete from a process exit code alone: confirm the lineage, expected coverage, and final summary. Keep credentialed MIMIC text, identifiers, per-case rows, and caches outside the repository.
