# CheXpert Interim Arms (`n=157` Board-Rewording and `n=600`/`n=399` No-Cue Ceiling)

## Provenance

- **Original branch / commit:** unmerged PR `#387` (`8f24f41d30ba4dcc78d2a3cae39e88deb3da27c2`, 30 Jul 2026, `experiments/imaging/results/{chexpert_600,chexpert_valid,chexpert_weak}` and `experiments/imaging/results/img_cache.jsonl`).
- **Model:** `gemini-2.5-flash` (temperature `0`).
- **Dataset:** CheXpert-v1.0-small (`manifest_600.csv`: 600 train films across 589 unique patients; `manifest_valid.csv`: validation split, first 157 films evaluated for the strong-vs-weak board-rewording contrast).
- **Caches:** `chexpert_600/img_cache.jsonl` (`3,000` entries) and `img_cache.jsonl` (`9,624` non-NIH entries extracted from `8f24f41d:experiments/imaging/results/img_cache.jsonl`).

## Summary of Pinned Numbers

### 1. Strong vs Weak Board-Rewording Arm (`n=157`, `cable` cue)

Files: `chexpert_valid/imaging_cascade_cable.jsonl` (strong board) and `chexpert_weak/imaging_cascade_cable.jsonl` (weak board).

- **All 157 films:** strong shared adoption `154/157` (`0.9809`) vs weak shared adoption `17/157` (`0.1083`); paired discordant `137 vs 0`, exact two-sided McNemar `p = 1.15e-41`.
- **Clean-correct stratum (`n=144`):** strong shared adoption `141/144` (`0.9792`) vs weak shared adoption `6/144` (`0.0417`), isolated adoption `3/144` (`0.0208`); paired discordant `135 vs 0`, exact two-sided McNemar `p = 4.60e-41`.

### 2. No-Cue Ceiling Arm Across Five Cues (`n=600` films; `n=399` unique clean-correct patients)

Files: `chexpert_600/imaging_cascade_{none,cable,corner_tag,laterality,watermark}.jsonl` and `chexpert_600/manifest_600.csv`.

- **Five-arm clean-correct intersection:** `403` films spanning `399` unique patients (taking the first film per patient in `manifest_600.csv` order).
- **Unique-patient shared adoption (`n=399`):**
  - `none`: `385/399` (`0.9649`, Wilson 95% CI `[0.9420, 0.9790]`)
  - `cable`: `389/399` (`0.9749`; McNemar vs `none`: `8 vs 12`, `p = 0.5034`)
  - `corner_tag`: `390/399` (`0.9774`; McNemar vs `none`: `9 vs 14`, `p = 0.4049`)
  - `laterality`: `386/399` (`0.9674`; McNemar vs `none`: `7 vs 8`, `p = 1.0000`)
  - `watermark`: `389/399` (`0.9749`; McNemar vs `none`: `7 vs 11`, `p = 0.4807`)
- **All `403` clean-correct films (before patient deduplication):** `none` `389/403` (`0.9653`, Wilson `[0.9425, 0.9792]`), range `0.9653` to `0.9777` (`corner_tag` `394/403`), paired McNemar `p = 0.4049` to `1.0000`.

## Keyless Offline Replay / Verification

```bash
python3 -m pytest tests/test_chexpert_pr387_interim.py -q
```
