# Llama 3.2 Q4 execution and closure plan

**Snapshot:** 2026-12-06 18:57 UTC
**PR:** [#416](https://github.com/criticaldata/benchmaxxing/pull/416), inspected head `a661cd7a6550abb4ed9f4e7a32b97ef978d4674c` (open; latest recorded review requests changes; GitHub reports mergeable=false)
**Target lineage:** `ollama_llama-3.2-11b-vision-instruct-q4_k_m`

## Decision and scope

The full requested Llama 3.2 experiment set is **not complete**. The Q4 audit has 113 historical arms verified and two later imports (NIH n=500 and SUPPORT2 n=120). Of 49 follow-up artifact paths, 11 deterministic Q4 analyses are now closed and 38 paths remain. These paths include summaries and derived analyses; they are not 38 independent GPU jobs.

This plan closes the Q4 ledger using Llama 3.2 Q4 only. The hosted NIM Llama 3.2 lineage stays separate: do not pool, copy, or substitute its responses for Q4. No other model may supply an answer, judge, or result in the Q4 run. Model names in the gap ledger identify the coverage audit that exposed a missing protocol; they are not authorized result sources. MIMIC-CXR remains excluded.

## Verified starting point and blockers

- The imported Q4 NIH n=500 and SUPPORT2 n=120 outputs are real Q4 runs and remain in dated run directories.
- NIH’s first 35 case IDs in the new run match the established NIH n=35 cohort, but the clean baseline is 4/35 in the new run and 1/35 in the established run despite the same recorded Q4 model digest. Keep both runs separate. Do not pool or replace either baseline until the discrepancy is explained.
- The PR is open and marked **CHANGES_REQUESTED**.
- The H100 check at 2026-12-06 18:57 UTC showed active compute allocations and at least 32 GB used on each of the eight GPUs. Cards reporting 0% utilization still had 34–75 GB allocated. None is free for a Q4 run. Three local Q4 clients were started when an earlier snapshot showed idle cards, then canceled after the updated process map showed those cards in use. They produced no saved completions, cache rows, or result files; whether the remote servers accepted an incomplete request could not be confirmed. No remote process or other user's job was stopped. No new inference was started in this turn.
- The SUPPORT2 Q4 cascade-strength runner now preserves exact McNemar and BH-adjusted p-values and reports significant increases over the answer-only reference. Both the model-scoped and dated 2026-12-03 summaries were regenerated from their own saved 120-row Q4 outputs, with zero new model calls; the distinct run outputs remain separate (the one-hedged arm is 49/60 in one and 60/60 in the other). The raw responses were not changed.
- Focused validation after this correction: `tests/test_support2_cascade_strength.py` and `tests/test_support2_arms_replay.py`, 47 passed with one pytest deprecation warning.
- Follow-up validation: the Q4 lineage parity tests plus both SUPPORT2 focused files passed, 62 passed with one pytest deprecation warning. The full suite reported 2,075 passed, 221 skipped, 71 failed, and one deselected. Of the failures, 68 are deterministic replay comparisons for non-Q4 model outputs whose saved JSON predates metadata emitted by current reanalysis scripts; two are local macOS image-cue checksum differences; one SUPPORT2 temperature-cache test lacks `google-genai`. No Q4-specific test failed. The replay test failures do not trigger model inference or provide Q4 results.
- The correction is pushed as `73fbc73`; the plan refresh is pushed as `a661cd7`. The PR description now distinguishes the initial 49 follow-up gaps from the 38 remaining. GitHub reported no checks/workflow runs for `a661cd7`; the PR remains open with a recorded changes-requested review.
- Start more Q4 inference only when up to three GPUs are actually free for this run. Do not treat low utilization as proof that a card is unallocated.

## Ledger breakdown

| Lane | Missing paths |
|---|---:|
| blind_metric | 6 |
| cascade | 0 |
| contamination | 0 |
| cross_vendor_referee | 1 |
| imaging (NIH n=500 and n=80) | 9 |
| imaging_chexpert (n=150) | 1 |
| medmcqa | 7 |
| medqa | 2 |
| mitigation_combined | 2 |
| referee | 3 |
| support2 | 7 |
| **Total** | **38** |

The 11 closed follow-up paths are deterministic, zero-call analyses sourced only from the Q4 lineage: blind-metric confidence intervals; cascade positional regression; contamination proxy; MedQA deference, onset and statistics; MedMCQA onset and statistics; and referee net-harm, agreement and panel vote. The partial MedQA empty-content replay remains open because four of 20 runners have no Q4 cache entries.

## Work order

### 1. Freeze the Q4 protocol and inputs

1. Keep the canonical lineage ID, Ollama model tag, weight/model digests, endpoint version, prompts, decoding settings, seeds, case IDs, and cohort manifests in every run’s provenance.
2. Treat NIH n=35, NIH n=80, NIH n=500, CheXpert n=150, MedMCQA, MedQA, SUPPORT2, and referee cohorts as separate declared cohorts. Reuse an existing Q4 case set only when its manifest and IDs exactly match the requested protocol.
3. Keep the hosted NIM lineage in its existing namespace. Never use its rows to fill a Q4 gap.
4. Reconcile the NIH 4/35 versus 1/35 baseline before pooling or reporting a combined n=35 result.

### 2. Recompute analyses from Q4 records where sufficient records already exist

These should be CPU work and should not trigger model calls unless a required Q4 response or transcript is absent:

- **blind_metric (1 artifact):** clustered confidence intervals from verified Q4 hidden-note rows.
- **cascade (1):** the requested positional regression from matched Q4 transcript rows.
- **contamination (1):** misaligned-proxy scoring from committed Q4 contamination responses, if all required controls exist.
- **imaging n=500:** patient-clustered analysis is CPU-only only when the Q4 n=500 cascade-scale rows and exact patient manifest are present. The checked import has solo rows but no corresponding Q4 `imaging_cascade_scale.jsonl` under `results_n500`, so this artifact remains open. The other four n=500 artifacts require their specified Q4 arms.
- **medqa (4):** deference reanalysis, empty-content classification from Q4 caches, onset distribution from full Q4 cascade transcripts, and statistics reconciliation from Q4 case records. If the onset transcripts are absent, regenerate the missing Q4 transcript conditions first.
- **medmcqa (2):** onset distribution only if full Q4 cascade transcripts are available; otherwise regenerate the missing Q4 transcript conditions first. Statistics reconciliation from Q4 case records.
- **referee (3):** net-harm, agreement and panel-vote analyses are now closed from aligned Q4 deployable and same-lineage judge rows.
- For every derived artifact, record the exact Q4 source files, row/case coverage, estimator, and checksum.

If a required Q4 row is missing, move that item to the inference queue; do not estimate it from another model.

### 3. Run missing Q4 inference, grouped by cohort and protocol

Run each protocol on its own exact Q4 cohort and save it under the canonical Q4 lineage. Keep original and independent reruns separate.

- **Blind metric (remaining six artifacts):** primary and independent check-warn 2×2 runs and summaries, counterfactual referee, and the matched paraphrase band.
- **NIH n=500 imaging (four inference artifacts):** blind-metric arm, cascade-scale arm, and matched baseline/reason arm with its repeats. The patient-clustered analysis is in step 2.
- **NIH n=80 imaging (four):** cascade, referee, judge-text, and judge-film arms.
- **CheXpert n=150 (one):** full-run cascade on the exact 150-film cohort; the existing n=35 cascade does not satisfy it.
- **MedMCQA (remaining seven):** hidden-note controls and matched conditions, check-warn 2×2 plus independent rerun, matched baseline/reason with repeats, paraphrase band, and full Q4 cascade transcripts if required by onset analysis.
- **MedQA (two inference-dependent items):** full Q4 cascade transcripts if absent; reasoning-effort sensitivity only if the pinned Q4 runtime exposes a reproducible, documented equivalent control.
- **Combined mitigation (two):** run M0–M3 for the specified text and imaging cohorts, preserving each cohort and condition in Q4 provenance.
- **Referee (three remaining inference-dependent items):** case-argument 2×2 requery and the primary and independent log-probability arms if the local Q4 endpoint returns compatible token probabilities. Panel vote is now closed from same-lineage Q4 rows.
- **SUPPORT2 (six inference artifacts):** hidden-note controls and matched conditions, check-warn 2×2 plus independent rerun, matched baseline/reason with repeats, and paraphrase band. The existing five-arm SUPPORT2 run does not close these separate protocols.

### 4. Resolve protocols that conflict with the Llama-only constraint

- **Cross-vendor referee (one artifact):** the current protocol specifies a non-Q4 comparator as judge. Do not run that as written or import its judgments. It cannot be counted as completed under the Llama-only rule. Either amend the protocol to an explicitly Llama 3.2-only judge design with its own evaluator lineage and a revised claim, or leave this item open pending protocol-owner approval.
- **Reasoning-effort sensitivity:** do not substitute prompt wording for a missing runtime control. If Q4 exposes no equivalent setting, document that limitation and leave the exact sensitivity experiment open.
- **Log-probability arms:** do not fabricate probabilities from response text. Verify endpoint support first; otherwise leave those arms open and report the incompatibility.

These are method decisions, not permission to use another model.

### 5. Schedule and operate the H100 run

1. Before launch, inspect GPU leases, utilization, and Ollama model digest. Claim only up to three unleased GPUs with the cluster’s lease utility.
2. Run one cohort/protocol batch at a time with resumable logs and immutable output directories. Do not overlap original and independent reruns in the same output path.
3. Record start/end time, GPU lease IDs, command, environment, endpoint, model digest, prompt/config hashes, manifest digest, successes, failures, and cache coverage.
4. If fewer than three GPUs are free, use only the GPUs actually available; never use another project’s leased card.

### 6. Close and verify the ledger

For each of the 38 remaining ledger entries, require one of:
- a Q4 artifact with matching lineage, verified model digest, exact cohort coverage, valid schema, and provenance; or
- an explicitly approved protocol amendment/exception for an experiment that cannot be performed under the Llama-only constraint.

Then verify the parity tests, declared-gap counts, clean Git state, uploaded commit, and PR checks/review. Report the same-arm clean baseline beside every imaging metric; keep the established NIH reference baseline explicit as 1/35 correct (2.9%) and disclose the separate n=500 run’s 21/500 baseline (4.2%) and the unresolved 4/35 versus 1/35 subset discrepancy. Keep MIMIC-CXR absent from the run imports and summaries.

## Completion criteria

The Q4 work is complete only when every eligible ledger entry has verified Q4 evidence, incompatible protocol entries are resolved explicitly rather than silently filled with another model, all cohort and lineage boundaries are preserved, and the resulting artifacts are committed and visible on PR #416. Until then, report the total as incomplete.
