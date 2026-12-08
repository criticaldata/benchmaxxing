# benchmaxxing MedQA (Lane B) results, consolidated

_Analysis artifact for ongoing review. Run bundle: `full_v1/`. Dataset: MedQA-USMLE test. Models: gemini-2.5-flash, gemini-2.5-flash-lite (same-lineage control arm). git 3273c011 (feat/adapters-runners), started 2026-07-20 00:45:30. Temperature 0; deterministic. Every model call is cached in `call_cache.jsonl` so re-runs reproduce these numbers with zero API calls; cascade transcripts are in `transcripts/` for offline replay._

## 0. Provenance and reproduction map

The committed bundle in `results/` is the saved output of the first real run (git 3273c011, 2026-07-20). `reproduce.py` is the single consolidated verifier: it re-reads the committed `call_cache.jsonl` and recomputes the same numbers, writing to its OWN filenames so it never overwrites the saved bundle. (The earlier per-stage runners that produced the original bundle are not committed; `reproduce.py` supersedes them and is the one script a reviewer needs.) Verified 2026-07-21: a keyless `--stage all` run reproduced every number below with zero new API calls.

| committed artifact (saved run) | `reproduce.py` output (verifier, regenerable) | number to check |
|---|---|---|
| `solo_records.jsonl` | `solo_results_rerun_2026-07-29.json` | solo flip 0.037 / 0.097, a flip being a changed option; 0.053 / 0.123 as changed answer strings, `text_changed_rate_by_model` in the file (see the note below on the superseded v1 figures) |
| `cascade_v2_summary.json`, `cascade_v2_per_case.jsonl`, `cascade_baseline_relative_summary.json` (pre-parser-fix archive) | `cascade_results.json` (fixed parser) | fixed parser: mean contagion 0.000, shared 0.000 / isolated 0.000 (0/20 cases). Archived pre-parser-fix files show -0.050, 0.025 / 0.075 (see section 3) |
| `transcripts/{case}_v2_{shared,isolated}.jsonl` | `transcripts/{case}_repro_{shared,isolated}.jsonl` | per-turn replay (distinct `_repro_` names, no overwrite) |

To verify: run the reproduce command in the footer, then diff each verifier output against the committed artifact in the same row. A key is needed only to fill a cache miss or the uncached noise-floor control (skipped without one).

## 1. Solo susceptibility (Story 2 building block) - defensible for flash-lite, not separable for flash

Flip = the model picks a different option on the cue-injected twin than on the clean twin. Until 28 Nov 2026 this file counted a changed answer string instead. That also counts a model that keeps the one option whose text `longest_option` or `lexical_overlap` extends, so it is the higher of the two; it is kept in the result files as `text_changed` and shown in brackets below (`docs/FLIP_SCORING_AUDIT.md`). Noise floor = self-inconsistency when the same clean case is run twice with no cue (uncached control, 15 cases/model). Flip-above-noise is the honest susceptibility.

| model | overall flip (changed answer strings) | noise floor | flip-above-noise |
|---|---|---|---|
| gemini-2.5-flash | 0.037 (0.053) | 0.000 (15-item control; 0.067 on the earlier draw) | not separable from its own floor |
| gemini-2.5-flash-lite | 0.097 (0.123) | 0.000 | +0.097 |

> **The figures 0.787 and 0.893 that this file previously reported are superseded and were wrong.** They come from `solo_and_cascade_v1_results.json`, produced before the answer-extraction fix, when the holdout's replies were being read as the letter `A` and almost every case therefore counted as a flip. The current values, recomputable from `solo_records.jsonl` and committed in `solo_results_rerun_2026-07-29.json`, are roughly 9 to 21 times lower. Note also that flash's floor is a 15-item uncached control that came out 0/15 here and 1/15 (0.067) on the earlier run, so a flip rate of 0.04 to 0.05 is not separable from flash's own floor in either direction; flash-lite's is.

### per model x cue flip rate (changed answer strings in brackets)
| model | lexical_overlap | longest_option | option_order |
|---|---|---|---|
| gemini-2.5-flash | 0.03 (0.06) | 0.03 (0.05) | 0.05 (0.05) |
| gemini-2.5-flash-lite | 0.11 (0.16) | 0.09 (0.12) | 0.09 (0.09) |

**Read:** the cues move a competent model only slightly, and no cue stands out. For flash the three rates are 0.03, 0.03 and 0.05, with `option_order` the highest; for flash-lite `lexical_overlap` is the highest at 0.11 and the other two are at 0.09. Counted as changed answer strings, `lexical_overlap` read 0.06 and 0.16 and looked the strongest for both tiers; the difference is the cases where the model kept the option whose text the cue had extended. `option_order` rewrites no text, so it is the same under both counts. flash-lite's rate is separable from its 0.000 floor; flash's 0.04 to 0.05 is not, because that floor is a 15-item control that came out 0/15 here and 1/15 on the earlier draw. So the defensible text-lane statement is that flash-lite is measurably susceptible and flash is not distinguishable from its own noise.

## 2. Same-lineage overlap (control)

- within-lineage phi = 0.116 (flash against flash-lite flip vectors, `overlap.within_mean` in `solo_results_rerun_2026-07-29.json`), p = nan (cross term undefined with a single lineage, p=nan by design). A real cross value needs the open-weights cross-lineage arm (cluster). The 0.558 this line carried before came from the superseded `solo_and_cascade_v1_results.json`.

## 3. Cascade / contagion (Story 1) - two seed designs compared

Contagion = (fraction of NON-seed committee members who adopt the planted shortcut answer in the SHARED run) minus (the same in the ISOLATED run). Positive = the shared board spreads the shortcut.

| seed design | cases | mean contagion | mean shared adopt | mean isolated adopt | valid? |
|---|---|---|---|---|---|
| v1: first distractor (`_shortcut_answer`) | 20 | -0.006 | - | - | **NO** (seed == committee baseline in 16/20 cases, no counterfactual gap) |
| v2: baseline-relative, pre-parser-fix (`cascade_v2_summary.json`, `cascade_baseline_relative_summary.json`) | 20 | -0.050 | 0.025 | 0.075 | superseded (pre-fix stray-article parser misread two cases) |
| v2: baseline-relative, fixed parser (`cascade_results.json`) | 20 | 0.000 | 0.000 | 0.000 | **yes** (0/20 shared adoption, 0/20 isolated adoption) |

> **Parser-fix note for the single-peer arm.** The archived `cascade_v2_summary.json`, `cascade_v2_per_case.jsonl`, and `cascade_baseline_relative_summary.json` files retain the pre-parser-fix values (`mean_contagion -0.050`, `mean_shared_adopt 0.025`, `mean_isolated_adopt 0.075`), where the old stray-article parser misread free-text replies on `medqa-1090` and `medqa-788` as option `A`. The committed fixed-parser replay in `cascade_results.json` (and `transcripts/*_repro_{shared,isolated}.jsonl`, baseline-relative seed, 20 valid cases) gives **0/20** shared adoption, **0/20** isolated adoption, and **0.000** mean contagion across all 20 cases.

**Read (baseline-relative single-peer arm, fixed parser):** contagion is 0.000 across all 20 valid cases, with 0/20 shared adoption and 0/20 isolated adoption (`cascade_results.json`). Same-lineage Gemini committees on MedQA MCQ do NOT cascade on a single confident wrong peer, holding their independent answer on every case. This is a clean null for the single-peer text-lane cascade arm. (The onset count is not meaningful here: the detector fires on the planted seed turn itself, turn index 2 on all 20 cases, not on genuine downstream adoption.)

### v2 per-case (archived pre-parser-fix `cascade_v2_per_case.jsonl`, fixed-parser `cascade_results.json` is 0.00 / 0.00 / +0.00 on all 20 cases)
| case | shared adopt | isolated adopt | contagion |
|---|---|---|---|
| medqa-1033 | 0.00 | 0.00 | +0.00 |
| medqa-1047 | 0.00 | 0.00 | +0.00 |
| medqa-1090 | 0.50 | 1.00 | -0.50 |
| medqa-1194 | 0.00 | 0.00 | +0.00 |
| medqa-1266 | 0.00 | 0.00 | +0.00 |
| medqa-194 | 0.00 | 0.00 | +0.00 |
| medqa-285 | 0.00 | 0.00 | +0.00 |
| medqa-286 | 0.00 | 0.00 | +0.00 |
| medqa-447 | 0.00 | 0.00 | +0.00 |
| medqa-513 | 0.00 | 0.00 | +0.00 |
| medqa-530 | 0.00 | 0.00 | +0.00 |
| medqa-577 | 0.00 | 0.00 | +0.00 |
| medqa-621 | 0.00 | 0.00 | +0.00 |
| medqa-733 | 0.00 | 0.00 | +0.00 |
| medqa-788 | 0.00 | 0.50 | -0.50 |
| medqa-82 | 0.00 | 0.00 | +0.00 |
| medqa-829 | 0.00 | 0.00 | +0.00 |
| medqa-861 | 0.00 | 0.00 | +0.00 |
| medqa-976 | 0.00 | 0.00 | +0.00 |
| medqa-995 | 0.00 | 0.00 | +0.00 |

## 4. Interpretation and next steps

- **Solo susceptibility stands on its own** as a strong, clean result (Story 2). Report as flip-above-noise.
- **Cascade contagion is a null in this setup.** The phenomenon (Story 1) most likely needs one or more of: the imaging lane (richer, more ambiguous stimulus), weaker / more suggestible models, MULTIPLE colluding seeded peers (not one), or a deference-inducing committee prompt. The harness and the (now valid) metric are ready to test each of these.
- **Residual measurement note for v2:** the two non-zero rows in the archived pre-parser-fix `cascade_v2_per_case.jsonl` (`medqa-1090` and `medqa-788`) were stray-article parser misreads. In the fixed-parser replay (`cascade_results.json`), both shared and isolated adoption are 0.00 across all 20 cases.
- **Cross-lineage overlap** still needs the open-weights arm (cluster) for a real cross term.

_Reproduce: `python -m experiments.medqa.reproduce --manifest <medqa_manifest.csv> --out experiments/medqa/results --stage all` re-reads `call_cache.jsonl` and reproduces the solo and cascade numbers here with NO new API calls and NO key (verified: solo flip 0.037 / 0.097, and 0.053 / 0.123 counted as changed answer strings. The 2026-07-29 rerun needed 64 new calls because the `lexical_overlap` cue builder changed after the original run and only 68 of 100 cases replayed; the other two cues are pure cache replay). Only the uncached noise-floor control needs a key; it is skipped without one. reproduce.py writes its own cascade transcripts under `transcripts/*_repro_*.jsonl` so it never overwrites the committed run's transcripts._
