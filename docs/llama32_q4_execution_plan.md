# Llama 3.2 Vision Q4 execution status

**Snapshot:** 2026-12-07
**Pull request:** [#416](https://github.com/criticaldata/benchmaxxing/pull/416)
**Ollama Q4 lineage:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`
**Hosted NIM lineage:** `meta_llama-3.2-11b-vision-instruct`

## Completed Q4 work

The existing result set is only the Ollama Llama 3.2 Vision 11B Q4_K_M lineage. It remains separate from hosted NIM and from any future full-precision vLLM run. The historical core audit covers 113 requested Q4 arms. Q4 follow-ups include the Dec. 3–7 NIH, CheXpert, SUPPORT2, and referee supplements; see the [Q4 run-status ledger](../experiments/model_metadata/llama32_q4_run_status.md) for coverage and qualifications.

The separate Q4 MIMIC-CXR-JPG image-only campaign completed 12 arms, and its sanitized report shows the same-run clean sensitivity next to each image outcome. The Q4 MIMIC-CXR report-text campaign completed 10/10 lanes in 4,080 calls against a 4,220-call maximum. MIMIC remains outside hosted-NIM parity and all MIMIC values remain separate from NIH/CheXpert.

The Dec. 5 MIMIC text snapshot reports 358/1,800 cue flips; the Dec. 7 aggregate reports 237/1,800. They name the same model digest and 600-case cohort, but the protected Dec. 5 row-level evidence is not committed. Preserve both dated runs and do not pool them or claim they are reconciled. See the [dated Dec. 5 report](mimic_ollama_q4_text_results_20261205.md) and [current Q4 text report](../experiments/mimic_cxr_text/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/RESULTS.md).

## Imaging baselines and coverage

Every Q4 imaging outcome is reported beside its own same-cohort clean baseline. The established NIH ChestX-ray14 reference is **1/35 correct (2.9%)**. The separate Dec. 3 clean run measured 4/35 on that 35-case subset; preserve that as a distinct run. The later NIH summaries use their own baselines: 3/80, 70/500, or 68/500 according to the arm's cohort and source read.

The Q4 CheXpert full-run artifact with `imaging_cascade` in its old filename was a duplicate of the `cue=none` peer-assertion control, not a watermark cascade. The misleading alias is removed. Its actual result is 107/150 images available, with a clean baseline of **1/107 (0.9%)** and observed shared adoption of 107/107. The missing 43 images remain a coverage gap for a future eligible run. The baseline and denominators are recorded in the [baseline manifest](../experiments/model_metadata/q4_image_baseline_accuracy.json).

MIMIC's positive-only image cohort reports sensitivity, not overall accuracy. Its `nih_match_solo` subset has its own **1/35 (2.86%)** baseline; it is a separate dataset and must never be substituted for the NIH 1/35 reference.

## Current parity gaps

The tested Q4 gap ledger has four entries:

| Gap | Status | Meaning |
|---|---|---|
| Cross-vendor referee | `q4_gap_open` | The Q4 counterpart remains absent. A BF16/FP16 successor judge run is a distinct lineage and will not close this Q4 gap. |
| Reasoning-effort sensitivity | `runtime_capability_unavailable` | The pinned Ollama runtime exposes no effective reasoning-effort control. |
| Case-argument 2×2 | `q4_gap_open` | The Q4 counterpart remains absent. The BF16/FP16 successor run will reuse the same 240 committed arguments under its own lineage. |
| CheXpert watermark cascade | `dataset_coverage_pending` | The true watermark arm is absent; the extant Q4 run is a partial no-cue control. |

## Required next gate: full-precision Llama 3.2

The attached PR review checklist asks for a short BF16/FP16 vLLM baseline smoke before the full follow-up campaign. Invoke the existing shared runners with `--model local/meta-llama/Llama-3.2-11B-Vision-Instruct` and `BENCHMAXXING_LOCAL_BASE_URL` pointed at vLLM's OpenAI-compatible endpoint. This creates the independent lineage/cache slug `local_meta-llama_Llama-3.2-11B-Vision-Instruct`; the request sent to vLLM uses the checkpoint id without the `local/` prefix. Run NIH n=35, CheXpert n=35, and SUPPORT2 n=120 on one to three free H100 GPUs. Verify the original checkpoint and served digest first. Do not preempt other GPU processes. Continue to full public-cohort runs only if all three baseline checks pass. If a baseline collapses, stop and report the smoke result before running more experiments.

The isolated H100 environment now has vLLM 0.33.0 installed at `/data/PROJECTS/benchmaxxing/_venvs/llama32-bf16-vllm`. The original checkpoint is not in the Hugging Face cache, and Hugging Face authorization is pending. No model calls have started. This gate remains incomplete until access to the original weights is verified. Never put credentials in this repository, a PR, or chat.

## Run records

- [Q4 image baseline manifest](../experiments/model_metadata/q4_image_baseline_accuracy.json)
- [Q4 declared-gap ledger](../tests/ollama_q4_declared_gaps.json)
- [Q4 experiment status and lineage evidence](../experiments/model_metadata/llama32_q4_run_status.md)
- [BF16/FP16 gate and execution plan](llama32_q4_gap_resolution_plan.md)
