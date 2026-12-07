# Llama 3.2 Vision Q4 experiment status

_Last reviewed: 2026-12-07 UTC_

_Scope: Ollama `llama3.2-vision:11b-instruct-q4_K_M` only. Hosted NIM and all other model lineages are tracked separately._

## Summary

The core Q4 battery and later Q4 supplements have completed. A separate MIMIC-CXR-JPG **image-only** battery also completed on the H100, but its outputs have not yet been imported into this repository or summarized with same-cohort baseline accuracy. **MIMIC-CXR report-text experiments have not been run with Q4.**

Do not describe all MIMIC work as complete until the report-text runs and the safe image-result import are handled. The human-authored case-argument study is deferred; its stimuli are not available.

## Lineage and scope controls

| Field | Value |
|---|---|
| Canonical repository lineage ID | `ollama_llama-3.2-11b-vision-instruct-q4_k_m` |
| Model | Ollama `llama3.2-vision:11b-instruct-q4_K_M` |
| Model digest | `6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e` |
| Hosted lineage | `meta_llama-3.2-11b-vision-instruct` (separate; do not mix with Ollama Q4) |
| Current PR | [#416](https://github.com/criticaldata/benchmaxxing/pull/416), open at `7015f51efd0a96fb3b49dec537fb1cddbeb857ad` when reviewed |

The December 3–5 H100 MIMIC image run used the legacy run label `ollama-llama3.2-vision-11b-q4km-h100`. Its recorded model digest matches the canonical Q4 digest above, and its source commit (`6a00660ecf8258e9e95e8f76040f9f4c1cdcf7a4`) is an ancestor of the current PR head. Preserve the legacy label in provenance when importing a sanitized aggregate; do not silently rewrite the original run record.

## Completed runs

| Run group | Verified completion | Coverage / evidence |
|---|---|---|
| Core Q4 battery | Complete | 113 requested arms verified across hidden-note, MedQA, MedMCQA, NIH ChestX-ray14, CheXpert, SUPPORT2, referee, multi-round cascade, contamination, and model-dependence lanes. Arm counts, cohort checks, and qualifications are in the [Q4 final audit](q4_final_audit.md). MIMIC was explicitly excluded from that historical battery. |
| NIH ChestX-ray14 supplement, 2026-12-03 | Complete; discrepancy needs reconciliation | 500 solo cases and 500 clean-noise rows. A baseline check on the first 35 shared cases gives 4/35 correct, while the earlier NIH 35-case run gives 1/35. Both use the same Q4 digest; keep the runs separate until the difference is explained. |
| SUPPORT2 supplement, 2026-12-03 | Complete | 120 cases, five arms, 2,760 cached calls. The rerun and its post-hoc degeneracy/statistical corrections are documented in the [Q4 final audit](q4_final_audit.md). |
| Same-lineage MedQA referee, 2026-12-07 | Complete | 80 Q4 calls: 40 planted and 40 clean cases, evaluated by the same Q4 lineage. See the [summary](../cross_vendor_referee/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/q4_same_lineage_medqa_v1/cross_vendor_referee_summary.json) and [lineage provenance](../cross_vendor_referee/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/q4_same_lineage_medqa_v1/lineage_provenance.json). This is not the original cross-vendor referee estimand. |
| MIMIC-CXR-JPG image-only battery, completed 2026-12-05 | Complete on H100; repository import pending | H100 lineage records 12 image-only arms and a completed matched-final arm. Cohorts include 600 studies/834 images, 300/417, 150/215, 100/141, and the MIMIC `nih_match_35` subset of 26 studies/35 images; the recorded manifests had no missing images. The private lineage is under `/data/PROJECTS/benchmaxxing/benchmaxxing/datasets/mimic-cxr-jpg-2.1.0-run-ready-377093-of-377110/mimic_image_battery_q4_20261203/lineage.json`. Raw rows, reports, image identifiers, and caches must remain outside Git. |

### Imaging baseline rule

Every reported imaging outcome must sit beside the clean same-cohort baseline. For the separate NIH ChestX-ray14 35-image cohort, the established baseline is **1 of 35 correct (2.9%)**. The MIMIC `nih_match_35` cohort is a different dataset and has **no baseline figure imported into this report yet**. Do not copy the NIH ChestX-ray14 baseline onto MIMIC results. The safe MIMIC aggregate still needs baseline accuracy beside every imaging outcome before it is added to the PR.

## Work still open

| Priority | Work item | Status | Completion evidence needed |
|---|---|---|---|
| 1 | Import the completed MIMIC image battery into the PR | Pending | Add only privacy-safe aggregate metrics and provenance. Include each arm's same-cohort baseline accuracy, lineage ID, digest, cohort counts, and the legacy source label. Keep report text, patient/study/image identifiers, row-level outputs, and caches out of Git. |
| 2 | Run Q4 MIMIC-CXR report-text experiments | Not run | No Q4-scoped MIMIC text result directory or active text run was found in the reviewed state. Use the approved PhysioNet access on the H100 and the same canonical Q4 model digest; keep all credentialed reports, manifests, and call caches private. Record each compatible planned lane and its call count before launch. |
| 3 | Reconcile the NIH ChestX-ray14 baseline discrepancy | Open | Explain why the same 35 shared cases yield 1/35 in the earlier cohort and 4/35 in the later 500-case run, or document why the runs cannot be treated as identical. Do not merge the cohorts meanwhile. |
| 4 | Human-authored case-argument 2×2 | Deferred | The Q4-only protocol needs 240 authored and reviewed arguments. The user has deferred this study; no human stimuli are available. |

## Declared Q4 gaps

These are the three records in [`tests/ollama_q4_declared_gaps.json`](../../tests/ollama_q4_declared_gaps.json):

| Gap | Current disposition |
|---|---|
| Original cross-vendor referee result | Incompatible with a Q4-only judge because it evaluates other vendors' transcripts. The same-lineage MedQA run above is a different estimand and does not close this gap. |
| Reasoning-effort sensitivity | Runtime capability unavailable. Ollama 0.23.2 exposes completion and vision, with no thinking/reasoning-effort template marker. The 1,800-call sweep was not run. See the [runtime probe](q4_reasoning_effort_probe.json). |
| Human case-argument 2×2 | Human-authored stimuli pending and deferred, as noted above. |

An older audit mentions 49 artifact paths in a gap ledger. That count mixed missing files with derived analyses; it is **not** a count of outstanding GPU jobs. Use the current declared-gap file and the work table above for follow-up.

## MIMIC boundary

The repository's [`MIMIC-CXR text results history`](../mimic_cxr_text/RESULTS.md) contains runs from other models. Those results do not count as Llama 3.2 Q4 runs and must not be combined with Q4 numbers. The earlier Q4 image-only run is the only MIMIC Q4 execution confirmed in this status record. Report-text MIMIC remains outstanding.

## Update protocol

When a run finishes, update this file with its status, date, canonical lineage ID, model digest, cohort and call counts, safe result location, and any same-cohort baseline. Link the detailed run record. Never mark a lane complete from a process exit code alone: confirm the lineage, expected coverage, and final summary. Keep credentialed MIMIC text, identifiers, per-case rows, and caches outside the repository.
