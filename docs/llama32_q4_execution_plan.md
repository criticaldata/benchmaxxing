# Llama 3.2 Q4 execution and closure status

**Snapshot:** 2026-12-07 13:21 UTC
**PR:** [#416](https://github.com/criticaldata/benchmaxxing/pull/416)
**Q4 lineage:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`
**Hosted lineage:** `meta_llama-3.2-11b-vision-instruct` (separate results and cache identity)
## Scope and status

The Q4 work is **not fully complete**: the parity audit now has exactly three explicitly declared artifact gaps. All other artifacts currently required by the sibling-result parity check are present under the Ollama Q4 lineage. These three gaps require an incompatible cross-vendor protocol or runtime controls that the pinned Q4 endpoint does not provide. The parity ledger is tested against the current result trees so a newly missing eligible artifact cannot silently disappear from the audit.

Only Llama 3.2 Vision 11B Ollama Q4_K_M outputs count as Q4 answers or judgments. Hosted NIM Llama 3.2 outputs remain in their own lineage. No other model's responses are copied, relabeled, pooled, or used to fill a Q4 result. MIMIC-CXR remains outside this work and is not in the Q4 gap ledger.

## Completed execution

- The H100 Q4 follow-up outputs were copied into lineage-scoped result directories. The server-side data was not copied into the repository; there are no raw datasets or image files in this update.
- NIH n=80 follow-ups completed for the cascade, referee, legacy text-only judge, and film-visible judge; all 80 requested cases were scored in each arm.
- NIH n=500 follow-ups completed for blind metric, watermark cascade, matched baseline/reason, repeated reads, and patient-clustered analysis. The matched/repeat inference was split into 167/167/166-case shards. Their merged Q4 cache and 500 case IDs were checked; final keyless replay reproduced the results with zero additional model calls.
- CheXpert's requested n=150 Q4 cascade scored 107 films with available images. Its result is reported as 107/150 coverage, not as a completed 150-film experiment.
- Q4 referee noise/log-probability primary and independent `rerun1` sessions completed on the exact same 40-case MedQA cohort. Each output is model-scoped and records the Q4 serving tag and digest.
- The MedQA empty-content keyless replay now covers all 20/20 requested runners with zero model calls; an earlier 16/20 attempt is retained only as superseded provenance.
- Imaging baselines are stored with each arm. The established NIH reference remains 1/35 correct (2.9%). The Dec. 3 n=500 run (21/500) and the Dec. 7 n=500 follow-up (68/500 matched-reason; 70/500 cascade) remain separate. The n=35 subset's separate 4/35 baseline is not pooled with or substituted for 1/35.
- The three-gaps parity ledger and lineage checks pass locally. The gap closure manifest preserves its earlier 49→38 historical snapshot and records the current live count separately as three.

Detailed arm-level outcomes and exact same-cohort baseline accuracy are in [the imaging results report](ollama_q4_imaging_results.md). Artifact hashes, coverage counts, and run summaries are committed alongside their Q4 outputs.

## Current declared gaps

| Lane / artifact | Why a Q4 result is not supplied |
|---|---|
| `cross_vendor_referee/results/cross_vendor_referee_summary.json` | The registered design judges transcripts from other vendors. Replacing those transcripts with Q4-only transcripts changes it into a same-lineage study and changes the estimand. |
| `medqa/results/reasoning_effort_sensitivity_summary.json` | The requested arm varies `reasoning_effort`, a control the pinned Ollama Q4 serving interface does not expose. Prompt wording is not an equivalent control. |
| `referee/results/requery_case_argument_2x2_summary.json` | The specified arguments are GPT-OSS-generated stimuli. Replacing them with Q4-generated arguments changes the registered protocol and estimand. |

The gap ledger is `tests/ollama_q4_declared_gaps.json`. Each entry names the Q4 lineage, comparator tree that exposed the missing counterpart, and protocol/runtime reason. These paths remain open pending a protocol amendment or compatible serving control; no alternate model fills them.

## Validation and PR state

- Focused Q4 parity, referee noise/log-probability, paraphrase, and SUPPORT2 tests: 178 passed, 11 skipped; one pytest deprecation warning.
- Changed Python files passed `py_compile`; `git diff --check` is clean.
- The 30,275 cached rows under the Q4 result slug contain only the Q4 canonical model id or its served Ollama Q4 alias where a `model` field is recorded. Cache lineage fields do not conflict with the Q4 id.
- The current change set has 51 result paths, all under the Q4 result slug, and zero paths containing MIMIC. The new artifacts are JSON/JSONL summaries, rows and caches; no licensed datasets, images or credentials are added.
- Push this verified update to the PR head, then check the PR snapshot and workflow status. PR #416 must remain open for maintainer review; no merge is requested or performed.

## Run artifacts and lineage boundaries

- Q4 model metadata: `experiments/model_metadata/ollama_llama-3.2-11b-vision-instruct-q4_k_m.json`.
- Current Q4 result gap ledger: `tests/ollama_q4_declared_gaps.json`.
- Imaging same-cohort baselines: `experiments/model_metadata/q4_image_baseline_accuracy.json`.
- Historical 11-path closure snapshot and later MedQA replay: `experiments/model_metadata/q4_followup_gap_closure_manifest.json`.
- Historical 30-path Q4 artifact closure: `experiments/model_metadata/q4_gap_closure_manifest.json`.
