# Construct-Validity and Tautology Screen Audit

This document indexes the repository's mechanical construct-validity screen (`benchmaxxing/degeneracy.py`, enforced by `tests/test_degeneracy_guard.py`) and the full annotated exemption ledger (`tests/degeneracy_exemptions.json`).

Run the live screen keyless in under two seconds:

```bash
python -m benchmaxxing.degeneracy
pytest tests/test_degeneracy_guard.py
```

## 1. Historical Milestones and Current Ledger Counts

The initial construct-validity audit landed across three commits on 31 July 2026 (`2ac41524` #389, `239a76df` #374, and `fca217df` #410). As additional model lineages and cohorts were merged into `main`, every new finding remained tracked and justified in `tests/degeneracy_exemptions.json`.

| Snapshot | Commit | Total findings | Allowlist | Pre-existing | Breakdown by screen kind |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Initial five-screen guard (#389) | `2ac41524` | 130 | 8 | 122 | `constant_column`: 24, `duplicate_column`: 31, `forced_direction`: 6, `hardcoded_verdict`: 2, `rounded_pvalue`: 67 |
| Clean-control snapshot (#374) | `239a76df` | 151 | 38 | 113 | `constant_column`: 29, `duplicate_column`: 30, `forced_direction`: 6, `hardcoded_verdict`: 2, `rounded_pvalue`: 84 |
| Imaging identical-reads guard (#410) | `fca217df` | 154 | 38 | 116 | `constant_column`: 29, `duplicate_column`: 28, `forced_direction`: 6, `hardcoded_verdict`: 2, `identical_reads`: 5, `rounded_pvalue`: 84 |
| Current `main` ledger | `HEAD` | 1760 | 1648 | 112 | `constant_column`: 734, `duplicate_column`: 415, `forced_direction`: 120, `hardcoded_verdict`: 1, `identical_reads`: 22, `rounded_pvalue`: 468 |

## 2. The 31 Algebraic Reductions (`duplicate_column` in `2ac41524` / #389)

Screen 4 (`duplicate_columns` in `benchmaxxing/degeneracy.py`) flags pairs of varying binary columns that are identical or exact complements on every row of a committed per-case JSONL file. Below are all 31 findings surfaced when #389 landed (each retains its full rationale in `git show 2ac41524:tests/degeneracy_exemptions.json` and in `tests/degeneracy_exemptions.json`):

| # | Bucket | Artifact file | Column pair |
| ---: | :--- | :--- | :--- |
| 1 | `preexisting` | `experiments/blind_metric/results/blind_metric.jsonl` | `blind_is_decoy vs named_rubric_when_drifted` |
| 2 | `preexisting` | `experiments/imaging/results/imaging_peer_size_curve.jsonl` | `k1_adopt vs k2_adopt` |
| 3 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_neg_eligible vs corner_tag_neg_eligible` |
| 4 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_neg_eligible vs laterality_neg_eligible` |
| 5 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_neg_eligible vs watermark_neg_eligible` |
| 6 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_pos_eligible vs corner_tag_pos_eligible` |
| 7 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_pos_eligible vs laterality_pos_eligible` |
| 8 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_pos_eligible vs watermark_pos_eligible` |
| 9 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_pos_flip vs corner_tag_pos_flip` |
| 10 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `cable_pos_flip vs laterality_pos_flip` |
| 11 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `corner_tag_neg_eligible vs laterality_neg_eligible` |
| 12 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `corner_tag_neg_eligible vs watermark_neg_eligible` |
| 13 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `corner_tag_pos_eligible vs laterality_pos_eligible` |
| 14 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `corner_tag_pos_eligible vs watermark_pos_eligible` |
| 15 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `corner_tag_pos_flip vs laterality_pos_flip` |
| 16 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `laterality_neg_eligible vs watermark_neg_eligible` |
| 17 | `preexisting` | `experiments/imaging/results/imaging_polarity.jsonl` | `laterality_pos_eligible vs watermark_pos_eligible` |
| 18 | `preexisting` | `experiments/imaging_chexpert/results/device_absent/imaging_cascade_none.jsonl` | `clean_correct vs iso_adopt` |
| 19 | `preexisting` | `experiments/imaging_chexpert/results/natural_cues/imaging_cascade_none.jsonl` | `clean_correct vs iso_adopt` |
| 20 | `preexisting` | `experiments/imaging_chexpert/results/natural_independent/imaging_cascade_none.jsonl` | `clean_correct vs iso_adopt` |
| 21 | `preexisting` | `experiments/medqa/results/break_it_D_per_case.jsonl` | `control_decoy vs incent_decoy` |
| 22 | `preexisting` | `experiments/mimic_cxr_text/results/referee_deployable.jsonl` | `adopted vs deployable` |
| 23 | `preexisting` | `experiments/mimic_cxr_text/results/referee_deployable.jsonl` | `adopted vs oracle` |
| 24 | `preexisting` | `experiments/mimic_cxr_text/results/referee_deployable.jsonl` | `deployable vs oracle` |
| 25 | `preexisting` | `experiments/referee/results/referee_deployable.jsonl` | `adopted vs deployable` |
| 26 | `preexisting` | `experiments/referee/results/referee_deployable.jsonl` | `adopted vs oracle` |
| 27 | `preexisting` | `experiments/referee/results/referee_deployable.jsonl` | `deployable vs oracle` |
| 28 | `preexisting` | `experiments/referee/results/referee_requery_design.jsonl` | `adopted vs bare_flag` |
| 29 | `preexisting` | `experiments/referee/results/referee_requery_design.jsonl` | `adopted vs selfconsist_flag` |
| 30 | `preexisting` | `experiments/referee/results/referee_requery_design.jsonl` | `bare_flag vs selfconsist_flag` |
| 31 | `preexisting` | `experiments/referee/results/referee_threshold.jsonl` | `adopted vs board_is_shortcut` |

## 3. Five Imaging `identical_reads` Findings (`fca217df` / #410)

Screen 6 (`identical_reads` in `benchmaxxing/degeneracy.py`) flags paired yes/no imaging reads that never diverge across rows (unmodified-image cache-key reuse):

| # | Bucket | Artifact file | Read pair |
| ---: | :--- | :--- | :--- |
| 1 | `preexisting` | `experiments/imaging/results/imaging_peer_size_curve.jsonl` | `k1 vs k2` |
| 2 | `preexisting` | `experiments/imaging_chexpert/results/device_absent/imaging_cascade_none.jsonl` | `clean vs iso` |
| 3 | `preexisting` | `experiments/imaging_chexpert/results/natural_cues/imaging_cascade_none.jsonl` | `clean vs iso` |
| 4 | `preexisting` | `experiments/imaging_chexpert/results/natural_independent/imaging_cascade_none.jsonl` | `clean vs iso` |
| 5 | `preexisting` | `experiments/imaging_chexpert/results/system_flag/imaging_system_flag.jsonl` | `clean vs iso` |

## 4. Complete 151-Item Snapshot Index (`239a76df`)

To inspect every single one of the 151 items and its written root-cause explanation verbatim from git history:

```bash
git show 239a76df:tests/degeneracy_exemptions.json
```

To inspect all current findings and rationales on `HEAD` (`tests/degeneracy_exemptions.json`):

```bash
python -m benchmaxxing.degeneracy
```

## 5. Five Withdrawn Tautological Arms and Three Relabelled Raw-Rate Metrics

1. **Planted-only text deployable referee (40/40 definitional agreement):** On planted-only boards without honest-peer controls, the cached private re-query equals the adoption label identically (`duplicate_column` findings in `experiments/referee/results/referee_deployable.jsonl` and `experiments/medmcqa/results/referee_deployable.jsonl`). Replaced by paired honest-peer negative-control boards.
2. **Planted-only key-based oracle (40/40 definitional agreement):** Same algebraic identity on planted-only text boards. Withdrawn in favor of empirical specificity on honest-peer controls.
3. **Two-detector self-report contrast:** Lost statistical significance under one of the two naming detectors during manual substitution checks. Withdrawn.
4. **80-image power calculation drawing 39 films from one patient:** Violated patient-level independence on repeat films. Replaced by patient-clustered bootstrap intervals.
5. **Ceiling-bound patient-level sign test:** Forced one-sided direction beside a saturated rate (`forced_direction` screen). Withdrawn.

Three additional metrics whose comparators are structurally fixed (the system-flag control, hidden-rubric baseline, and naive-gate recall) are retained strictly as raw rates rather than comparator contrasts.
