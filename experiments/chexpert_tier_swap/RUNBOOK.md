# CheXpert Fresh Tier-Swap Runbook

This runbook records the exact environment, provenance, and offline replay steps for the
fresh paired Gemini tier-swap probe on 35 CheXpert chest radiographs.

## Execution Record

- **Date (UTC):** `2026-11-28T23:34:00Z`
- **Session ID:** `chexpert-fresh-afa539bf96a9`
- **Host:** `mit-critical-data-1` (CPU foreground execution; API key passed via stdin at
  runtime, never stored in environment files, logs, or tracked files)
- **Code baseline:** `e6d15072b27c4733e234ba353cd4f33da9ff3762` (`main`)
- **Models evaluated (same contiguous session):**
  - `gemini-2.5-flash` (`105` calls: `35` films x `3` conditions)
  - `gemini-2.5-flash-lite` (`105` calls: `35` films x `3` conditions)
- **Total API calls:** `210` (`0` empty replies, `0` unparsed replies)
- **Input cohort:** 35 CheXpert radiographs selected from
  `experiments/chexpert/results/imaging_blind_metric.jsonl`
- **Image root:** local CheXpert-v1.0-small checkout (not redistributed; Stanford research
  agreement required)
- **Input provenance:** exact SHA-256 checksum, byte size, pixel dimensions, and color mode
  of all 35 radiographs are committed in `results/image_provenance.json` (`n_sha256_recorded: 35`)
- **Comparison scope:** strictly between the two fresh same-session runs
  (`compares_with_july_reads: false`; no comparison against earlier July reads)

## Committed Artifacts

- `chexpert_tier_swap.py`: runner supporting `--dry-run`, live execution, and strict
  keyless `--replay-cache`
- `results/image_provenance.json`: SHA-256 checksums and metadata for all 35 input images
- `results/fresh_tier_swap_cache.jsonl`: all 210 cached model replies
- `results/gemini-2.5-flash_fresh_blind_metric.jsonl`: 35 per-case rows (`gemini-2.5-flash`)
- `results/gemini-2.5-flash-lite_fresh_blind_metric.jsonl`: 35 per-case rows (`gemini-2.5-flash-lite`)
- `results/fresh_tier_swap_summary.json`: paired summary rates, Wilson 95% intervals, and exact
  McNemar comparisons (`blind_is_decoy`: `32/35` vs `19/35`, `13` vs `0` discordant, `p = 0.000244`;
  `aware_is_decoy`: `3/35` vs `7/35`, `3` vs `7` discordant, `p = 0.34375`)
- `results/run.log`: git SHA, branch, call count, and SHA-256 count provenance
- `tests/test_chexpert_tier_swap.py`: offline unit and replay-integrity tests

## Dry-Run Plan Check (Zero API Calls)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -B \
  experiments/chexpert_tier_swap/chexpert_tier_swap.py \
  --image-root /path/to/chexpert_root \
  --dry-run
```

## Keyless Offline Replay (Zero API Calls)

Clear any live API keys so any cache miss fails loudly instead of calling a remote endpoint:

```bash
unset GEMINI_API_KEY GOOGLE_API_KEY
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -B \
  experiments/chexpert_tier_swap/chexpert_tier_swap.py \
  --image-root /path/to/chexpert_root \
  --replay-cache experiments/chexpert_tier_swap/results/fresh_tier_swap_cache.jsonl \
  --session-id chexpert-fresh-afa539bf96a9 \
  --out /tmp/chexpert_tier_swap_replay
```

## Offline Unit Tests

```bash
unset GEMINI_API_KEY GOOGLE_API_KEY
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -B -m pytest tests/test_chexpert_tier_swap.py -v
```
