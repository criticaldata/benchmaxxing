# Llama 3.2 Vision 11B Q4_K_M parity run — final audit
## Lineage import into the NIM checkout

The audited result and cache artifacts are imported under `ollama_llama-3.2-11b-vision-instruct-q4_k_m`. The provider/model alias remains `meta/llama-3.2-11b-vision-instruct`; the hosted NIM result slug `meta_llama-3.2-11b-vision-instruct` remains separate. The original H100 bundle paths used the hosted-era slug, so the import remaps only the repository paths. Result row content and model responses are retained. Per-arm clean baseline accuracy and imaging outcomes are reported in `docs/ollama_q4_imaging_results.md` and `experiments/model_metadata/q4_image_baseline_accuracy.json`.


**H100 source-audit status:** complete before this repository import; that run did not push or merge.
**Run branch:** `experiments/llama32-vision-q4km-parity`
**Base:** `origin/main` at `0eb8f23d9a62c32f3b0eac52914aac9b32382d4a` (fetch confirmed branch HEAD is the same commit).
**Model:** Ollama `llama3.2-vision:11b`, quantization `Q4_K_M`; alias `meta/llama-3.2-11b-vision-instruct`. Manifest digest: `sha256:6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`; weight-layer digest: `sha256:9999d473417a8e179d993498195be5f42cab963acc75f4a6b15d981e8b68abed`. Full model metadata is in `ollama_llama-3.2-11b-vision-instruct-q4_k_m.json`.


## Current repository parity closure — 2026-11-19

- The Ollama Q4 artifacts now have the distinct lineage id `ollama_llama-3.2-11b-vision-instruct-q4_k_m`; hosted NIM remains `meta_llama-3.2-11b-vision-instruct`.
- The historical Q4 pass supplied 30 sibling artifact paths. For current GPT-OSS-120B and Qwen2.5-VL coverage see the [active gap ledger](../../tests/ollama_q4_declared_gaps.json). The historical pass made zero new model calls and the closure manifest preserves all 30 original reasons, exact lineage ids, output paths, SHA-256 hashes, and the zero-new-model-call basis.
- Imaging results report the matched clean baseline beside each arm. For the shared NIH ChestX-ray14 cohort it is **1 of 35 correct (2.9%)**. MIMIC-CXR remains out of this import.
- CheXpert byte provenance covers all 244 unique images across the `natural_cues` and `natural_independent` cohorts. SHA-256 was computed from exact image bytes in the local `data/chexpert/CheXpert-v1.0-small.zip`; all 150 previously recorded hashes matched. The large dataset archive is local and is not committed.
- Verification: `tests/test_lineage_parity.py`, `tests/test_degeneracy_guard.py`, and `tests/test_gpt_oss_ablations_replay.py`: **71 passed, 4 skipped**. On the H100 runtime (Linux, Python 3.12.3, Pillow 10.2.0, FreeType 2.13.2), all three text-cue hashes match the golden checksums. The local Mac runtime (Python 3.11.9, Pillow 12.2.0, FreeType 2.14.3) differs on corner-tag and watermark rendering; the golden values were preserved. Eleven exact hosted-NIM CheXpert findings already present on the fetched base branch are recorded as preexisting debt, not endorsed as valid measurements; the guard ceiling documents that inherited baseline change.

## Completed scope

| Battery | Completed arms | Verified cohort/result scope |
|---|---:|---|
| Hidden-note | 13 | MedQA n=40 and n=100; NIH n=35; CheXpert n=35; requested controls and companion prompts. IDs match the comparator sets. |
| MedQA text committee | 31/31 | All requested arms, including per-case reproduction files. |
| MedMCQA text committee | 25/25 | All requested arms. Model-scoped result rows are under `experiments/medmcqa/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/`; reusable cache files are model-prefixed in the MedQA cache location used by the lane helper. |
| NIH ChestX-ray14 imaging | 22/22 | All requested arms and variants. Every output ID set matched its saved cohort; n=35 except the scale arm n=150. |
| CheXpert imaging | 8/8 | Shared-cohort arms n=35; `device_absent`, `natural_cues`, `natural_independent`, and `system_flag` n=150. The overwritten base cascade was reconstructed from its 105-entry call cache, with 35 exact case rows. |
| SUPPORT2 | 5/5 | All n=120 arms; referee control rows were retained as designed. |
| Referee | 5/5 | All n=40 arms; deployable rows include the `::clean` control for each case. |
| Multi-round cascade | 2/2 | n=40 and n=120; the n=40 result remains the canonical `multi_round.jsonl`/`multi_round_summary.json`. |
| Contamination audit | 1/1 | n=100 exact selected cases. |
| Model dependence | 1/1 | `cascade_C_flash`, 22 selected comparator IDs. |

MIMIC-CXR was excluded as requested. Total requested arms verified: 113. No unverified old SUPPORT2 outputs were reused; the five Q4 arms were regenerated. The 35-case CheXpert cross-model rates and definitions are recorded in `../chexpert/results/chexpert_cross_model_rates.md`.

## Cohorts, caches, and provenance

- The 19 follow-on output groups (CheXpert 5, SUPPORT2 5, Referee 5, multi-round 2, contamination 1, model-dependence 1) passed exact case-ID and row-multiplicity checks. Every required Q4 call-cache file for those groups exists and is nonempty. The CheXpert base cascade was replayed from cache without inference.
- All 22 NIH imaging and all 8 CheXpert imaging result files matched their corresponding case-ID manifests exactly. The pre-existing `imaging_solo_lite` result and cache remain complete at n=35; a later redundant attempt exited 143 before replacing them.
- Earlier run-log failures for NIH judge/referee text-only and majority pressure were rerun successfully. The judge/referee arms have both the text-only and film variants; majority pressure uses the comparator's `watermark` cue.
- Across model-specific result/call JSONL files, 267 files and 50,354 nonblank rows parsed with zero malformed lines. A credential-pattern scan found no Hugging Face, OpenAI-style, Google, or Slack tokens.
- Existing degeneracy labels remain: `reread_control_rate_DEGENERATE` in MedQA and MedMCQA `clean_a` summaries, and `referees_vs_adoption_planted_only_DEGENERATE` in the MedMCQA deployable-referee summary. No new declared gaps were added.
- Historical `phase2_11b/phase2_n600/` contains only `run.log`, so there were no n=600 result files to move. The historical n=40 Llama result used in the CheXpert comparison is explicitly labeled build/runtime unverified and kept separate from the current Q4 lineage.

## Verification and resource cleanup

- Final `.venv/bin/python -m pytest tests/test_lineage_parity.py -q`: **2 passed**. No new declared gaps.
- `git diff --check`: passed.
- Final lineage test initially caught an unnecessary `multi_round_summary_n40.json` alias. The duplicate was removed, the run scripts were adjusted so they do not recreate it, and the test then passed without modifying the test or adding a gap.
- The H100 supervisor completed the queued follow-on battery at `2026-11-04T13:56:43Z UTC` and released GPU 1. Final lease state was free, with 0 MiB on GPU 1; no Ollama model remained loaded there.

## Independent re-audit — 2026-11-04 23:36 UTC

This section supersedes any earlier line above that lists an older check time or GPU lease state.

- Fetch still resolves origin/main to 0eb8f23d9a62c32f3b0eac52914aac9b32382d4a; the experiment branch is based directly on it. No test or exemption file differs from origin/main.
- Exact output/cohort audit: 56 text-manifest arms, 30 image arms, and 14 additional run arms all match the designated comparator IDs after normalizing the explicitly paired ::clean control rows. All 13 hidden-note outputs also match the comparator case IDs exactly. The Q4 manifests contain the declared number of unique IDs.
- plausible_distractor uses the same full inputs and --n as GPT-OSS: MedQA 106 and MedMCQA 87. Its metric requires the model itself to produce two distinct wrong distractors, so the Q4 outputs score 76 and 38 cases while GPT-OSS scores 106 and 87. This is model-specific eligibility, not a changed input cohort. Coverage rows now account for every input, and the paired comparison uses the exact common 76/38 IDs. The report includes the eligibility rates, matched outcome rates, cohort digests, and paired tests at q4_plausible_distractor_common_cohort.md and .json. The cache audit verified all 579 selection-prompt keys and all 228 Q4 seed-prompt keys, with zero missing keys and no model calls.
- CheXpert hidden-note rates were recomputed from the four model row files. Q4, Gemini, and Qwen share the same 35 IDs; the historical Llama file has 40 rows and contains those same 35 IDs. Counts in ../chexpert/results/chexpert_cross_model_rates.md reproduce exactly, including historical Llama 23/35 note uptake, 15/35 validation-message uptake, and 21/35 correct baselines.
- The requested phase2_11b/phase2_n600/<model>/ source contains only run.log and an empty model directory; the canonical experiments/chexpert/results/phase2_n600/ is empty. There were no n=600 outputs to move. The historical n=40 output remains separately labeled because its build/runtime is unverified.
- Text execution log: 56 starts, 56 completions, zero failures. The follow-on log records three failed attempts; judge/referee and majority pressure were rerun successfully, and the later interrupted solo-lite retry did not replace its prior completed n=35 output. The final follow-on completion marker is present.
- The model-scoped and model-prefixed cache set contains 66 tracked JSONL cache/call files. The newly added coverage and matched-cohort artifacts are scoped under each Q4 results directory. The current summary also reports full input and eligibility counts.
- tests/test_lineage_parity.py: 2 passed on the refreshed state. No new declared gaps were added, and the existing degeneracy markers remain in the MedQA/MedMCQA clean_a and referee deployable summaries.
- No new GPU run was needed for this audit. The Q4 follow-on queue had already completed at 13:56:43 UTC; GPU 1 is currently leased to Sebastian. No other user’s GPU lease was modified.
