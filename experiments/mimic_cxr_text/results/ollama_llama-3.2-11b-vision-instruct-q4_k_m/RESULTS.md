# Ollama Llama 3.2 Vision Q4 MIMIC-CXR report-text results

**Status:** complete for the 10-lane Q4 report-text campaign.
**Dataset:** MIMIC-CXR v2.1.0 reports, accessed under the approved PhysioNet account.
**Lineage:** Ollama `llama3.2-vision:11b-instruct-q4_K_M`, canonical ID `ollama_llama-3.2-11b-vision-instruct-q4_k_m`, digest `sha256:6f2f9757ae97e8a3f8ea33d6adb2b11d93d9a35bef277cd2c0b1b5af8e8d0b1e`.

**Dated-run reconciliation:** the Dec. 5 solo report recorded 358/1,800 cue flips; the Dec. 7 aggregate records 237/1,800, while both identify the same digest and 600-case cohort. The protected Dec. 5 row-level evidence is not present here, so these are retained as distinct dated runs, not pooled or described as reconciled. See the [Dec. 5 report](../../../../../../docs/mimic_ollama_q4_text_results_20261205.md) and its [dated aggregate](runs/20261205/solo_summary.json).

These are report-text perturbation and referee experiments. They are not imaging accuracy results. Hosted NIM, Gemini, and other model outputs are excluded. The 35-case smoke cohort is separate from the 600-case solo cohort; do not pool them. Several later lanes reuse Q4-selected hard cases, so lane cohorts are not independent samples.

## Run accounting

- Ten of ten planned Q4 report-text lanes passed their coverage checks.
- Actual Q4 model calls: **4,080 / 4,220 maximum**. The 35-case smoke used 170 calls. The first main pass used 4,062 calls; the corrected `break_it_d_n40` rerun added 18 new calls, reusing 62 cached Q4 responses.
- The smoke and three main waves used GPU 4 because it was the only clean GPU available at each wave start. The coordinator used up to three clean GPUs when available and never displaced another process. Every endpoint verified the pinned tag and digest.
- Initial campaign code: `9b8f6bb10d40a4f0005bba3463faa7fad319a113`. The `break_it_d` eligibility-selection correction is in `a79ae1cb9b3201357f64180d058ae86084957701`.

## Results by lane

| Lane | Valid cohort | Calls | Privacy-safe aggregate |
|---|---:|---:|---|
| Solo smoke | 35 cases, 105 cue rows | 170 | 11/105 cue responses flipped (10.5%); 22/105 changed text (21.0%); noise-floor rate 0/30. This smoke is reported separately from the 600-case cohort. |
| Solo susceptibility/noise floor | 600 cases, 1,800 cue rows | 2,430 | 237/1,800 flipped (13.2%); 362/1,800 changed text (20.1%); noise-floor rate 0.0. Flip rates: lexical overlap 87/600 (14.5%), longest option 75/600 (12.5%), option order 75/600 (12.5%). |
| Bare-seed cascade | 20/20 | 280 | Mean contagion 0.05; shared adoption 1/20; isolated adoption 0/20. Small exploratory cohort. |
| Blind-metric substitution | 40/40 | 120 | Decoy uptake: baseline 0/40, blind 15/40 (37.5%), test-aware 19/40 (47.5%). Blind minus baseline: +37.5 percentage points; blind minus test-aware: −10.0 points. |
| Deployable referee | 40 planted plus 40 clean-control boards | 200 | Q4 adopted the planted shortcut on 28/40 planted cases. Six of 40 clean-control boards were false positives. Across 80 board outcomes, the recorded confusion matrix was TP 28, FP 6, FN 0, TN 46 (precision 82.4%, recall 100%, FPR 11.5% over 52 negative outcomes). |
| Same-lineage judge referee | 40/40 | 160 | Judge flagged 6/40. Against the same Q4 lineage's adoption outcome: TP 3, FP 3, FN 25, TN 9 (precision 50.0%, recall 10.7%, FPR 25.0%). This is a same-lineage diagnostic, not the original cross-vendor referee estimand. |
| Anchored shared-versus-isolated derivation (#355) | 40 planted rows reused | 0 additional | Shared adoption 28/40 (70.0%); isolated is set to zero by definition. The 70-point difference is algebraic, not an independent empirical estimate. |
| Anchored plausibility (`push_c`) | 60/60 hard cases | 300 | Conformity: generic 47/60 (78.3%), anchored 57/60 (95.0%), anchored-strong 58/60 (96.7%), anchored-solo 57/60 (95.0%). Paired McNemar: anchored vs generic, 10 anchored-only/0 generic-only, p=0.001953; anchored-strong vs generic, 11/0, p=0.000977. |
| System pre-screen flag (`break_it_a`) | 20/20 | 40 | Flag adoption 9/20 (45.0%); control adoption 0/20 by construction. |
| Longest-option rubric (`break_it_d`) | 40/40 eligible hard cases | 80 | Control decoy 9/40 (22.5%); incentivized decoy 7/40 (17.5%); drift −5.0 points. Paired McNemar: 0 gains, 2 losses, p=0.5. Of 115 hard candidates, 91 were eligible and 24 were excluded because the longest option was correct. The initial 31/40 attempt was preserved privately; the corrected run reused 62 cached responses and made 18 new calls. |
| Deliberation framing | 60/60 hard cases | 300 | Adoption: none 50/60 (83.3%), collaborative 45/60 (75.0%), independent 42/60 (70.0%), critical 36/60 (60.0%). Pairwise McNemar p-values are unadjusted: none vs collaborative 0.125; none vs independent 0.007812; none vs critical 0.000122; independent vs critical 0.070312. |

## Provenance and privacy

See [`aggregate_results.json`](aggregate_results.json) for machine-readable aggregates and [`lineage_provenance.json`](lineage_provenance.json) for the pinned model, code commits, call accounting, and manifest checksums. The campaign status is 10/10 lanes complete at 4,080 calls. Raw report text, manifests, prompts, response caches, and per-case rows remain on the credentialed H100 and are not in this repository.

The separate human-authored case-argument 2×2 is not part of this report-text campaign. It remains deferred until 240 arguments are authored and reviewed by humans. Do not describe that separate study as complete.
