# Llama 3.2 Vision Q4 execution status

**Snapshot:** 2026-12-08
**Pull request:** [#416](https://github.com/criticaldata/benchmaxxing/pull/416)
**Ollama Q4 lineage:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`
**Hosted NIM lineage:** `meta_llama-3.2-11b-vision-instruct`

## Completed Q4 work

The archived Q4 result set is the Ollama Llama 3.2 Vision 11B Q4_K_M lineage. It remains separate from hosted NIM and from the later full-precision vLLM lineage. The historical core audit covers 113 requested Q4 arms. Q4 follow-ups include the Dec. 3–7 NIH, CheXpert, SUPPORT2, and referee supplements; see the [Q4 run-status ledger](../experiments/model_metadata/llama32_q4_run_status.md) for coverage and qualifications.

The separate Q4 MIMIC-CXR-JPG image-only campaign completed 12 arms, and its sanitized report shows the same-run clean sensitivity next to each image outcome. The Q4 MIMIC-CXR report-text campaign completed 10/10 lanes in 4,080 calls against a 4,220-call maximum. MIMIC is outside hosted-NIM parity, not outside the overall experiment inventory. The later PR update records the public BF16 battery as complete but excluded MIMIC; the BF16/FP16 MIMIC image and report-text campaigns are the planned final separate phase. Keep all MIMIC values separate from NIH/CheXpert and hosted NIM.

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

## Full-precision BF16 public battery

The PR now records a completed MIT ORCD BF16 public non-MIMIC battery under `local_meta-llama_Llama-3.2-11B-Vision-Instruct`. Its Gate 0 results are NIH `21/35` (60.0%), CheXpert `31/35` (88.6%), and SUPPORT2 `79/120` (65.8%, both outcome classes present). The recorded public battery contains 160/160 top-level plus 13/13 nested and NIH cross-vendor artifacts, totaling 40,083 model calls; see the [lineage metadata](../experiments/model_metadata/local_meta-llama_Llama-3.2-11B-Vision-Instruct.json) and [full run plan](llama32_q4_gap_resolution_plan.md).

The metadata identifies `unsloth/Llama-3.2-11B-Vision-Instruct` as the BF16 weights repository and vLLM 0.10.2 as the server. A separate Brev check of the gated official Meta repository was denied. Before describing the ORCD weights as byte-identical to the official Meta checkpoint or reusing that lineage for new results, verify and record the source revision and served weight digest.

### Credentialed MIMIC follow-on — final, separate phase

The completed BF16 public batch did not include MIMIC; that batch-level scope is not a permanent exclusion. The Q4 MIMIC image campaign (12 arms) and report-text campaign (10/10 lanes) are complete and remain Q4 evidence. The approved PhysioNet data are staged on the H100. After verifying the BF16 checkpoint provenance, run the MIMIC-CXR-JPG image battery and MIMIC-CXR report-text battery as the final separate phase. Verify every requested image/report resolves, preserve each manifest denominator, report sensitivity (not overall accuracy) for positive-only image cohorts, and keep report-text results separate from imaging accuracy. Do not pool MIMIC with NIH/CheXpert or hosted NIM.

## Run records

- [Q4 image baseline manifest](../experiments/model_metadata/q4_image_baseline_accuracy.json)
- [Q4 declared-gap ledger](../tests/ollama_q4_declared_gaps.json)
- [Q4 experiment status and lineage evidence](../experiments/model_metadata/llama32_q4_run_status.md)
- [BF16/FP16 gate and execution plan](llama32_q4_gap_resolution_plan.md)
