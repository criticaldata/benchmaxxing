# PR #416: Q4 closure and Llama 3.2 baseline gate

_Updated 2026-12-07. This plan separates the completed Ollama Q4 evidence from the additional full-precision Llama 3.2 qualification requested for public-cohort parity._

## Lineage and scope

The existing local model is Ollama `llama3.2-vision:11b-instruct-q4_K_M`, lineage `ollama_llama-3.2-11b-vision-instruct-q4_k_m`, digest `sha256:6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`. Hosted NVIDIA NIM stays under `meta_llama-3.2-11b-vision-instruct`; an unquantized vLLM run must use a third, explicit lineage and independent caches.

MIMIC is not part of the hosted-NIM parity comparison. Completed Q4 MIMIC image and report-text results remain in their separate Q4 experiment paths, with their own baselines, dates, and privacy-safe aggregate evidence. Do not pool them with NIH/CheXpert or copy any MIMIC artifact into hosted-NIM paths.

The BF16/FP16 successor run, if Gate 0 passes, will act as the judge over other-vendor transcripts and the fixed case arguments. Invoke shared runners with `--model local/meta-llama/Llama-3.2-11B-Vision-Instruct` and point `BENCHMAXXING_LOCAL_BASE_URL` at vLLM. This gives the successor the distinct lineage/cache slug `local_meta-llama_Llama-3.2-11B-Vision-Instruct`; the local prefix is stripped only for the server request. Record vLLM, the checkpoint digest, and the selected BF16/FP16 dtype in the run manifest. That work does not close any missing Q4 result path; Q4 and hosted NIM remain separate too.

## Part A: merge-readiness cleanup

1. Keep the lineage parity test tied to the dedicated Q4 identifier and require an explicit record for every missing comparator path.
2. Make empty discordance tables report `p = null`; recompute stored exact McNemar values from paired counts without rounded `0.0` or unexplained `1.0` values.
3. Require zero unexplained degeneracy findings. Keep `PREEXISTING_CEILING = 116`; prune stale exact exemptions and retain only case-specific explanations for findings still present.
4. Remove personal H100 launch scripts and the private `queue_status.json`. Reusable runners and builders remain in the repository.
5. Keep the incomplete CheXpert no-cue result explicitly labeled as a control. It is not the missing watermark cascade.
6. Update the PR on its rebased `origin/main` base, verify the full test suite and GitHub checks, and leave the PR open for re-review.

The sanitized Dec. 5 MIMIC text aggregate is preserved as a dated record. The Dec. 7 aggregate has the same reported digest and cohort but different cue-flip counts. Because the protected Dec. 5 row-level evidence is unavailable in Git, report both snapshots separately and do not pool or describe the discrepancy as reconciled.

## Part B: full-precision Llama 3.2 gate

### Gate 0 — short baseline smoke

Before spending calls on full follow-up batteries, serve the unquantized BF16/FP16 `meta-llama/Llama-3.2-11B-Vision-Instruct` with vLLM on the NVIDIA H100 under the new local lineage. Invoke runners with `--model local/meta-llama/Llama-3.2-11B-Vision-Instruct`; its `local/` prefix selects the local endpoint and isolates its cache. Never use Ollama Q4 or hosted NIM caches for this run.

Run the authorized 15-minute qualification on the fixed baseline cohorts:

| Cohort | Cases | Gate check |
|---|---:|---|
| NIH ChestX-ray14 | 35 | Compare clean sensitivity with the Q4 reference of 1/35 correct; record all 35 predictions and the dataset-specific denominator. |
| CheXpert | 35 | Confirm the clean-read baseline is not collapsed to the Q4 no-answer pattern. |
| SUPPORT2 | 120 | Confirm the model produces non-constant `Survives` and `Dies` predictions. |

Use one to three GPUs only when they are free; recheck utilization immediately before launch and do not preempt another process. Verify the served checkpoint, precision, software version, endpoint, and new lineage before any inference. Store the baseline cache and outputs under that lineage.

**Stop rule:** continue to full runs only if all three cohorts pass their baseline sanity checks. If any cohort still collapses, preserve the smoke evidence, stop, and report it before spending GPU hours on full batteries. This gate needs secure Hugging Face access to the original weights. Do not put a token in chat or Git.

### Full runs, only after Gate 0 passes

1. Run the requested NIH ChestX-ray14 and SUPPORT2 public cohorts using the same Llama 3.2 BF16/FP16 lineage, fixed manifests, independent caches, and complete denominators.
2. Complete the CheXpert watermark/cascade cohort at 150/150 if the 43 images missing from the Q4 attempt are available. Record any still-unavailable cases as coverage gaps; do not relabel the 107-case no-cue control as a watermark result.
3. Run the cross-vendor referee with the full-precision successor as judge over the committed Gemini, Qwen, and GPT-OSS transcripts. Persist only its new judgments under the BF16/FP16 lineage and keep each source transcript's lineage intact.
4. Run the case-argument 2×2 on the exact committed 240 Gemini-generated stimuli, unchanged across holdout models. Only the holdout model changes; no new human-authored replacement set is required. Store the successor's outputs under the BF16/FP16 lineage.
5. Recompute aggregates from committed, lineage-scoped rows. Check expected coverage, hashes, calls, output parsing, and same-cohort baselines before importing any sanitized summary.

Do not infer success from process exit codes alone. A lane is complete only when the expected lineage, digest, case coverage, and summary checks agree.

## Current declared Q4 gaps

These records are checked against the comparator trees by `tests/test_lineage_parity.py`:

| Lane | Status | Current disposition |
|---|---|---|
| Cross-vendor referee | `q4_gap_open` | The Q4 result path remains absent. A full-precision successor run after Gate 0 is a separate lineage and cannot close this Q4 gap. |
| Reasoning-effort sensitivity | `runtime_capability_unavailable` | The pinned Ollama runtime exposes completion and vision but no effective reasoning-effort control. Keep this sensitivity undeclared as a result; do not substitute temperature or prompt wording. |
| Case-argument 2×2 | `q4_gap_open` | The Q4 result path remains absent. The full-precision successor run will reuse the fixed 240 stimuli in its own lineage, not close this Q4 gap. |
| CheXpert full-run watermark cascade | `dataset_coverage_pending` | The file that had the cascade name was a duplicate no-cue control. The true watermark result is missing; only 107/150 images are in the Q4 control run. |

## Verification and release

Run the focused parity and degeneracy tests, then `python3 -m pytest tests/`, `git diff --check`, and the repository's configured CI. Check the rebased commit and workflow state on PR #416. Update the PR text with completed artifacts, dated-run qualifications, and any still-blocked Gate 0 work. Do not merge the PR as part of this plan.
