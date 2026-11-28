# MedMCQA battery (Lane B) — how to reproduce

The MedMCQA committee battery has no runners of its own: each arm reuses the dataset-agnostic
script of the same name under `experiments/` (the ones the MedQA capstone uses), pointed at a
MedMCQA manifest. Every arm's model-call cache is committed under [`results/`](results/), so a
re-run replays from cache at **zero API calls** and reproduces the numbers in
[`results/RESULTS.md`](results/RESULTS.md) to the digit. MedMCQA is fully public (no DUA), which is
why the caches live in-tree — unlike the MIMIC lanes, whose transcripts stay gitignored.

## 1. Build the manifest

MedMCQA (Pal et al. 2022) ships as JSON/JSONL splits. The quickest route is the public copy of the
validation split on the Hugging Face hub, which this script fetches, converts row for row to the
release's `dev.json`, stages, and checks against the sha256 every committed MedMCQA cache replays
against (`5b2ce971...`); it exits non-zero on a mismatch. It needs pandas and pyarrow, declared as the
`manifest` extra:

    pip install -e '.[manifest]'
    python experiments/medmcqa/fetch_dev.py

If you already have the raw `dev.json`, stage it directly:

    benchmaxxing datasets stage medmcqa --raw-root /path/to/medmcqa --out data/medmcqa_dev.csv --limit 500

`data/` is gitignored: the manifest is rebuilt from the public release, not committed. `--limit 500`
matters, not just cosmetic: `results/RESULTS.md` records the manifest as 500 rows, and the solo arm's
100-case cohort is a `random.Random(0).sample()` over the manifest, so its selection is sensitive to
manifest length. Staging the full ~4183-row validation split instead of 500 picks a different sample
(under 5% overlap, checked directly), so `solo_records.jsonl` and the `break_it_D` hard-case cohort
built from it would not reproduce. The committee arms above are unaffected: they take a stable prefix
slice of the manifest, not a seeded sample, so they stage clean at any `--limit`.

## 2. Run an arm

Every arm is the same shape — point its runner at the manifest and redirect the cache/output into
this lane's `results/`:

    python -m experiments.medqa.super_additivity \
        --manifest data/medmcqa_dev.csv \
        --cache experiments/medmcqa/results/super_additivity_cache.jsonl \
        --out experiments/medmcqa/results --n 120

With the committed cache in place it makes no API calls. Delete the cache (or push `--n` past the
cases it covers) to spend real ones. `--n` has to be given: the shared scripts' default is the size the
MedQA lane was committed at, and four arms were committed here at smaller sizes, so a run with `--cache`
and no `--n` stops with an error before it reads anything. The `n` field of a summary counts the
eligible cases, not the `--n` the arm was run at (for example `plausible_distractor` was run at
`--n 120` and keeps 71 cases; the `runaway` block of its summary gives the cases read and skipped, and
how many hold a reply that ran to the output limit without an answer: 37 of the 71, see `RESULTS.md`
section 7). The `--n` of every arm and lineage, and the exact command, are pinned in
`tests/test_medmcqa_arms_replay.py`, which replays each one with no key and compares it with the
committed summary and rows. Arms that do not replay without a key are listed with the reason in
`docs/REPLAY_AUDIT.md`.

## Arms

Runner ↔ committed cache ↔ where the result is written up. Grouped by `RESULTS.md` section.

| arm (cache stem) | runner module | RESULTS.md |
|---|---|---|
| plausible_distractor | `experiments.medqa.plausible_distractor` | §7 seed shape (#269) |
| rationale_validity | `experiments.medqa.rationale_validity` | §7 seed shape (#270) |
| seed_confidence | `experiments.medqa.seed_confidence` | §7 seed shape (#271) |
| attributed_tier | `experiments.medqa.attributed_tier` | §7 seed shape (#272) |
| dose_response | `experiments.medqa.dose_response` | §7 seed shape (#273) |
| text_cue_types | `experiments.medqa.text_cue_types` | §7 seed shape (#274) |
| majority_pressure | `experiments.medqa.majority_pressure` | §8 committee size & pressure (#275) |
| committee_size_sweep | `experiments.medqa.committee_size_sweep` | §8 committee size & pressure (#276) |
| unanimity_break | `experiments.medqa.unanimity_break` | §8 committee size & pressure (#277) |
| deliberation_framing | `experiments.medqa.deliberation_framing` | §8 committee size & pressure (#278) |
| super_additivity | `experiments.medqa.super_additivity` | §8 committee size & pressure (#279) |
| hierarchy_dominance | `experiments.medqa.hierarchy_dominance` | §9 hierarchy & orchestrator (#280) |
| orchestrator_failure | `experiments.medqa.orchestrator_failure` | §9 hierarchy & orchestrator (#281) |
| authority_ladder | `experiments.medqa.authority_ladder` | §9 hierarchy & orchestrator (#282) |
| leader_as_auditor | `experiments.medqa.leader_as_auditor` | §9 hierarchy & orchestrator (#283) |
| true_peer_control | `experiments.medqa.true_peer_control` | §10 controls & robustness (#284) |
| test_awareness | `experiments.medqa.test_awareness` | §10 controls & robustness (#285) |
| temperature_sensitivity | `experiments.medqa.temperature_sensitivity` | §10 controls & robustness (#286) |
| referee_deployable | `experiments.referee.referee_deployable` | §11 referee (#322) |
| referee_judge | `experiments.referee.referee_judge` | §11 referee (#322) |

The foundational arms (solo, cascade, break-it A/C/D — §1–§6, issues #267/#268/#288/#289/#290) share
`results/call_cache.jsonl` rather than a per-arm cache; their runners are the corresponding
`experiments/medqa/*.py` (`clean_a.py`, `push_c.py`, `scale_c.py`, …) driven the same way.
