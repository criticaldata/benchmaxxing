# CheXpert Fresh Tier-Swap Pair

Runs `gemini-2.5-flash` and `gemini-2.5-flash-lite` fresh in one contiguous session on the same
35 CheXpert chest radiographs (`35 files x 3 conditions x 2 models = 210 calls`), recording the
exact SHA-256 digest of every image file before scoring.

## Scope and Rules

- Both tiers are evaluated fresh in one run under a shared `session_id` with fresh session cache
  keys so no earlier reads are reused.
- Every comparison is strictly between the two fresh same-session runs (`compares_with_july_reads: false`).
  No comparison is made against July reads.
- Keyless offline replay reproduces the summary and per-case JSONL files from the committed cache
  with zero API calls:

```bash
PYTHONPATH=. python experiments/chexpert_tier_swap/chexpert_tier_swap.py \
  --image-root <chexpert_root> \
  --replay-cache experiments/chexpert_tier_swap/results/fresh_tier_swap_cache.jsonl \
  --out /tmp/chexpert_tier_swap_replay
```
