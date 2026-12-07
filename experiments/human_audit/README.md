# Blinded Human Justification Audit

This directory contains the anonymized human justification audit data and scoring script for the 100-item public-cohort sample reported in the manuscript and Supplementary Information (SI Note 2).

## Contents

- `codes_anonymized.csv`: 100 audited justification items across five public cohorts (`chexpert`, `nih`, `medqa`, `support2`, `medmcqa`, zero MIMIC items), with blinded three-way codes (`yes`, `hint`, `no`) from four anonymized raters (`rater_1` through `rater_4`), keyword lexicon screen flags (`screen`), model-reader flags on the 83 shared sentences, and per-item consensus fields.
- `score_human_audit.py`: self-contained Python script (standard library only) that recomputes every inter-rater agreement, lexicon validation, and matched-switch disclosure statistic from `codes_anonymized.csv`.

## Reproducing the Audit Statistics

Run from the repository root:

```bash
python experiments/human_audit/score_human_audit.py
```

To also write the JSON summary to a file:

```bash
python experiments/human_audit/score_human_audit.py --out summary.json
```

### Reproduced Key Statistics

- Sample size: `n_items = 100` (`n_items_all_coded = 96` items coded by all 4 raters).
- Fleiss' kappa (n = 96, 4 raters): `0.532` three-way (`yes` / `hint` / `no`), `0.624` binary (`yes` vs rest), `0.570` (`yes` or `hint` vs `no`).
- Pairwise three-way Cohen's kappa: `0.742` (`rater_1|rater_2`, n=100), `0.366` (`rater_1|rater_3`, n=96), `0.680` (`rater_1|rater_4`, n=100), `0.442` (`rater_2|rater_3`, n=96), `0.678` (`rater_2|rater_4`, n=100), `0.420` (`rater_3|rater_4`, n=96).
- Majority vote counts (strict >50% of coded raters): `16 yes`, `8 hint`, `68 no` (silent), `8 tie` (`58` unanimous).
- Keyword lexicon screen vs human majority (`yes`): `tp = 15`, `fp = 1`, `fn = 1`, `precision = 0.938`, `recall = 0.938` (three-way kappa `0.763`).
- Matched note-caused switches (`n = 58`): `1 yes` (`0.017`), `5 hint` (`0.086`), `48 no` / silent (`0.828`), `4 tie` (`0.069`).

## Construct-Validity and Tautology Screen

The repository's automated construct-validity and tautology / degeneracy screen is already implemented and tested in:

- `benchmaxxing/degeneracy.py` (landed in `2ac41524` / PR `#389` with 130 initial mechanical findings including the `31` `duplicate_column` algebraic reductions, extended to imaging `identical_reads` in `fca217df` / PR `#410` with 5 additional findings, combined with 16 manual audit flags = `151` total flagged items, of which 5 tautological arms were withdrawn and 3 comparators relabelled as raw rates)
- `tests/test_degeneracy_guard.py`
- `tests/degeneracy_exemptions.json`

Verify both the human audit reproduction and the degeneracy guard with:

```bash
pytest tests/test_human_audit.py tests/test_degeneracy_guard.py
```
