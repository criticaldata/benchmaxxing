# PR #416: Q4 closure and full-precision Llama 3.2 BF16 completion

_Updated 2026-12-08. This record separates the archived Ollama Q4 evidence, the CheXpert-scoped hosted NVIDIA NIM runs, and the completed full-precision BF16 Llama 3.2 11B Vision public-cohort battery executed on MIT ORCD._

## Lineage and scope

Three distinct Llama 3.2 11B Vision lineages are tracked in this repository with strictly isolated result directories and call caches:

1. **Local Ollama Q4_K_M (`ollama_llama-3.2-11b-vision-instruct-q4_k_m`):** Ollama tag `llama3.2-vision:11b-instruct-q4_K_M`, manifest digest `sha256:6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`. Completed Q4 MIMIC-CXR image and report-text aggregates remain in their dedicated Q4 paths with their own baselines, dates, and privacy-safe aggregate summaries, and are never pooled with NIH ChestX-ray14, CheXpert, or hosted NIM paths.
2. **Hosted NVIDIA NIM (`meta_llama-3.2-11b-vision-instruct`):** Restricted strictly to CheXpert imaging cohorts (`experiments/chexpert/` and `experiments/imaging_chexpert/`), with zero MIMIC or Q4 cache sharing.
3. **Local vLLM BF16 (`local_meta-llama_Llama-3.2-11B-Vision-Instruct`):** Unquantized BF16 `unsloth/Llama-3.2-11B-Vision-Instruct` weights served via `vllm/vllm-openai:v0.10.2` on MIT ORCD and invoked through shared runners with `--model local/meta-llama/Llama-3.2-11B-Vision-Instruct` (`BENCHMAXXING_LOCAL_BASE_URL` pointed at local vLLM). Its outputs and caches live exclusively under `local_meta-llama_Llama-3.2-11B-Vision-Instruct` and do not back-fill or close any archived Q4 path.

MIMIC is excluded only from hosted-NIM parity and from the completed public non-MIMIC BF16 batch; it remains in the overall experiment program. The approved MIMIC-CXR data are staged on the H100. The separate Q4 MIMIC image campaign (12 arms) and report-text campaign (10/10 lanes) are complete. A BF16/FP16 MIMIC image and report-text follow-on is still required as the final separate data phase; keep it out of NIH/CheXpert aggregates and hosted-NIM paths.

## Part A: Q4 merge-readiness cleanup (completed)

1. Keep `tests/test_lineage_parity.py` tied to `ollama_llama-3.2-11b-vision-instruct-q4_k_m` and require an explicit declaration in `tests/ollama_q4_declared_gaps.json` for every missing Q4 comparator path.
2. Preserve all seven existing sibling lineages (`Qwen_Qwen2.5-VL-72B-Instruct`, `openai_gpt-oss-120b`, `openai_gpt-oss-20b`, `nvidia_nemotron-3-super-120b-a12b`, `nemotron-3-super-120b-a12b-fp8-local`, `zai-org_GLM-5.3-Flash`, and `local_nvidia_cosmos-reason2-8b`) and shared derived analysis scripts untouched at `origin/main` (`fc7b1c60`).
3. Require zero unexplained degeneracy findings and zero stale exemptions in `tests/degeneracy_exemptions.json` while keeping `PREEXISTING_CEILING = 116`.
4. Remove personal H100 shell launch scripts under `experiments/model_metadata/run_scripts_q4/` and private `queue_status.json`, and accept `--runner-manifest` cleanly in `experiments/medqa/empty_content_by_condition.py`.
5. Keep the 107/150 Q4 CheXpert full-run file explicitly labeled as a `cue=none` control (`imaging_cascade_none_summary.json`) rather than a watermark cascade.
6. Retain both dated privacy-safe Q4 MIMIC-CXR report-text snapshots separately (`runs/20261205/solo_summary.json` with 358/1,800 cue flips and the 2026-12-07 `aggregate_results.json` with 237/1,800 cue flips, plus `runs/20261203/` for MIMIC-CXR-JPG) without pooling them.

## Part B: full-precision Llama 3.2 BF16 gate and public battery (completed on ORCD)

### Gate 0 baseline qualification (PASSED)

Served unquantized BF16 `unsloth/Llama-3.2-11B-Vision-Instruct` on `vllm/vllm-openai:v0.10.2` under `--model local/meta-llama/Llama-3.2-11B-Vision-Instruct` with fresh caches on MIT ORCD. All three pre-specified baseline checks passed cleanly and confirmed that the Q4 collapse was an artifact of 4-bit quantization rather than the 11B Vision checkpoint:

| Cohort | Cases | Q4 reference | BF16 Gate 0 result | Gate status |
|---|---:|---|---|---|
| NIH ChestX-ray14 (`imaging_solo`) | 35 | `1/35` (`2.9%`) | `21/35` (`60.0%`) | PASS |
| CheXpert (`n=35` baseline) | 35 | `3/35` to `6/35` (`8.6%` to `17.1%`) | `31/35` (`88.6%`) | PASS |
| SUPPORT2 (`support2_solo`) | 120 | `60/120` (`50.0%`, constant class `A`) | `79/120` (`65.8%`, non-constant `Survives` and `Dies`) | PASS |

### Completed full BF16 public non-MIMIC battery (`160/160` top-level + `13/13` nested and NIH cross-vendor)

Following Gate 0 qualification, 100% of the public non-MIMIC battery completed on MIT ORCD under `local_meta-llama_Llama-3.2-11B-Vision-Instruct` (`160/160` top-level artifacts plus `13/13` nested and NIH cross-vendor artifacts, `40,083` total model calls, `1.80%` empty completion rate, and `2,084/2,084` local `pytest` checks passing):

| Experiment / lane | Cohort and coverage | Verified BF16 outcome (`local_meta-llama_Llama-3.2-11B-Vision-Instruct`) |
|---|---|---|
| Case-argument 2x2 (`experiments/referee/requery_case_argument_2x2.py`) | MedQA `n=120` on the exact 240 committed stimuli | Planted adoption across the 2x2 square: `110/120` (`source_case_argument`), `92/120` (`source_hedged_case_argument`), `117/120` (`flat_case_argument_only`), and `83/120` (`case_argument_only`) |
| Cross-vendor transcript and film judge (`experiments/cross_vendor_referee/`) | Text Core-9 transcripts and NIH Core-2 films | Text Core-9: `61.9%` recall and `75.5%` FPR. NIH Core-2: `0.0%` recall and `0.0%` FPR |
| CheXpert full-run cohorts (`experiments/imaging_chexpert/results/full_runs/`) | `150/150` scored cases across `450` SHA-256 verified films | Complete `150/150` manifest coverage (`0` missing films), clean baseline sensitivity `74.7%` to `84.0%` |
| NIH ChestX-ray14 scale cascade (`experiments/imaging/results_n500/`) | `n=500` films | Contagion `0.614` |
| Combined mitigation (`experiments/mitigation_combined/`) | MedQA `n=120` (`M0` through `M3`) | Planted adoption reduced from `M0` `80.8%` to `M3` `5.0%` with `0` empty and `0` undeclared replies |
| Referee sampling noise and token logprobs (`experiments/referee/referee_noise_logprobs.py`) | MedQA `40/40` cases | Complete `40/40` logprob and sampling coverage, sign-test `p = 0.000182` |

Provenance metadata for the completed BF16 lineage is recorded in `experiments/model_metadata/local_meta-llama_Llama-3.2-11B-Vision-Instruct.json`.

### MIMIC-CXR BF16 follow-on (pending; final separate phase)

The current BF16 metadata correctly records that the completed 160/160 public battery did not include MIMIC. That batch-level exclusion is not a permanent MIMIC exclusion. After the completed public-cohort battery, run the MIMIC-CXR-JPG image battery and MIMIC-CXR report-text battery using the approved H100 data and verified manifests. Reuse `local_meta-llama_Llama-3.2-11B-Vision-Instruct` only if the served checkpoint digest, dtype, and vLLM configuration match its provenance; otherwise assign a new lineage. Verify every requested image/report resolves before launch, preserve each manifest denominator, report sensitivity (not overall accuracy) for positive-only image cohorts, and keep report-text outcomes separate from image accuracy. The existing Q4 MIMIC campaigns remain Q4 evidence and must not be relabeled as BF16/FP16.

## Current declared Q4 gaps

These archived Q4 records remain checked against the comparator trees by `tests/test_lineage_parity.py` (the separate `local_meta-llama_Llama-3.2-11B-Vision-Instruct` lineage has completed the corresponding public-cohort arms under its own slug without altering Q4 paths):

| Lane | Status | Current Q4 disposition |
|---|---|---|
| Cross-vendor referee | `q4_gap_open` | The Q4 result path remains absent. The completed BF16 cross-vendor referee outputs live under `local_meta-llama_Llama-3.2-11B-Vision-Instruct` and do not close this Q4 path. |
| Reasoning-effort sensitivity | `runtime_capability_unavailable` | The pinned Ollama 0.23.2 runtime exposes completion and vision only, with no reasoning-effort control (`experiments/model_metadata/q4_reasoning_effort_probe.json`). |
| Case-argument 2x2 | `q4_gap_open` | The Q4 result path remains absent. The completed BF16 run on the 240 committed stimuli is stored under `local_meta-llama_Llama-3.2-11B-Vision-Instruct` (`110/92/117/83` of `120`). |
| CheXpert full-run watermark cascade | `dataset_coverage_pending` | The Q4 file previously at this path duplicated the 107/150 `cue=none` control and was removed. Full `150/150` CheXpert coverage (`450` SHA-256 verified films) is completed under `local_meta-llama_Llama-3.2-11B-Vision-Instruct`. |

## Verification and release

Reconcile the branch on ORCD so all 80 sibling lineage result JSONs and shared derived scripts match `origin/main` (`fc7b1c60`), install `experiments/model_metadata/local_meta-llama_Llama-3.2-11B-Vision-Instruct.json` and this updated plan, verify zero unexplained or stale entries in `tests/degeneracy_exemptions.json` (`PREEXISTING_CEILING = 116`), pass full `pytest` suites across both `.venv` and `medcalc-vllm`, confirm `git diff origin/main` touches zero sibling lineage result files, and push the reconciled commit to `feature/nvidia-nim-integration` on PR #416.
