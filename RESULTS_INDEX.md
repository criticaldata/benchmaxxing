# Results Index and Keyless Reproduction

This index maps every committed cohort result directory to its dataset access tier,
manifest rebuild command, pinned manifest SHA-256 checksums, and keyless offline
replay commands. No dataset is redistributed here, and every committed cache replays
offline with zero API keys.

## Cohort Directory and Manifest Checksums

| Cohort | Modality | Access | Result Directories | Manifest Rebuild Command | Pinned Manifest SHA-256 |
|---|---|---|---|---|---|
| MedQA-USMLE | text | public (`jind11/MedQA` US `test.jsonl`, 1,273 cases) | `experiments/medqa/results/`, `experiments/referee/results/`, `experiments/blind_metric/results/`, `experiments/cascade/results/`, `experiments/contamination/results/`, `experiments/cross_dataset/results/`, `experiments/model_dependence/results/`, `experiments/effect_sizes/results/`, `experiments/family_correction/results/` | `benchmaxxing datasets stage medqa --raw-root /path/to/test.jsonl --out data/medqa_manifest_1273.csv` | `0f2076a45455080924f954d31136b815b986fb108d9380beadd4da9b87eaacef` |
| MedMCQA | text | public (`medmcqa` dev split, 500 cases) | `experiments/medmcqa/results/`, `experiments/cross_dataset/results/` | `pip install -e ".[manifest]" && python experiments/medmcqa/fetch_dev.py` (writes `data/medmcqa_dev.csv`) | `5b2ce9718e7cf421d88dd516d9c52b8b282cd886d13cbbc61ef5d7463a90a30d` |
| SUPPORT2 | tabular | public (UCI, 120 cases; manifest committed) | `experiments/support2/results/` | Committed at `experiments/support2/results/support2_manifest.csv` | `a0d91af196977343ea70f9d4c6704d4635c19685a594c27295d6e422d65b0a5b` |
| NIH ChestX-ray14 | imaging | public (NIH Box release; manifest committed, images not redistributed) | `experiments/imaging/results/`, `experiments/imaging/results_n80/`, `experiments/imaging/results_n500/` | Committed at `experiments/imaging/results/nih_manifest.csv`; supply `--image-root /path/to/nih_cxr14` | `32a1385c9315f72121460351f86eb4cb391eed90e8512c1a279455d69ca4fbe5` |
| CheXpert | imaging | Stanford research agreement (CheXpert-v1.0-small; images not redistributed) | `experiments/chexpert/results/`, `experiments/imaging_chexpert/results/`, `experiments/imaging_chexpert/results/pr387_interim/` | Selection manifests committed under `experiments/imaging_chexpert/results/` (including `pr387_interim/chexpert_600/manifest_{600,valid}.csv`); supply `--image-root /path/to/chexpert` | per-cohort CSVs committed under `experiments/imaging_chexpert/results/` |
| MIMIC-CXR report text | text | PhysioNet credentialed (DUA; no manifests or caches committed) | `experiments/mimic_cxr_text/results/`, `experiments/mimic_cxr_text/results_n600/` | `python -m experiments.mimic_cxr_text.build_manifests` (writes outside repo; checks 4 SHA-256 prefixes) | `full`: `9b475fc497259c1e`, `633`: `1d60ae9902d1a71c`, `1500`: `8c3f72079cb47f54`, `777`: `0898bcedc641dbb2` (from CheXpert labels `efb1eac787b0b65f`, 4,901 cases) |
| MIMIC-CXR-JPG | imaging | PhysioNet credentialed (DUA; de-identified CSVs only) | `experiments/mimic_cxr_image/results/` (`deid/*.csv`, `referee_300/`, `judge_with_image/`, `nih_match_35/`, `matched/`); Ollama Q4 aggregate at `results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/` | `benchmaxxing datasets stage mimic_cxr --raw-root /path/to/mimic-cxr-jpg` | de-identified aggregates only; Q4 aggregate and lineage reconciliation contain no row-level identifiers, reports, or call caches |

## Full Keyless Test and Replay Suite

Install the dev and changepoint extras (`ruptures` is required to reproduce the exact
MedMCQA cascade-onset tie-break without skipping `tests/test_medmcqa_arms_replay.py`
and `tests/test_onset.py`):

```bash
pip install -e ".[dev,changepoint]"
```

Export both public text manifests and clear all live API and local server variables so
any uncached call fails immediately instead of touching a network endpoint:

```bash
unset GEMINI_API_KEY GOOGLE_API_KEY NVIDIA_API_KEY BENCHMAXXING_LOCAL_BASE_URL
export BENCHMAXXING_MEDQA_MANIFEST=/path/to/medqa_manifest_1273.csv   # sha256 0f2076a4...
export BENCHMAXXING_MEDMCQA_MANIFEST=/path/to/medmcqa_dev_500.csv     # sha256 5b2ce971...
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -rs
```

With both manifests present, `-rs` must report zero manifest-related skips and zero
failures.

## Audits and Guards

- `docs/REPLAY_AUDIT.md` and `docs/replay_audit.json`: per-arm keyless replay inventory
  across MedMCQA, SUPPORT2, MIMIC-CXR, NIH, and CheXpert.
- `docs/PARSER_FIX_AUDIT.md`: per-field diff across all arms re-scored after updating
  `benchmaxxing/extract.py` so an explicit declared answer takes precedence over a
  safety-template phrase.
- `docs/FLIP_SCORING_AUDIT.md`: per-field diff across solo, cross-dataset, contamination,
  and MIMIC-CXR text files after updating solo text-cue flips to option-identity scoring
  (`benchmaxxing.analysis.chose_same_option`).
- `tests/test_parser_pin.py`: pins `benchmaxxing/extract.py` to the version last replayed
  against committed results.
- `tests/test_degeneracy_guard.py`: screens committed per-case files for constant
  predicates, tautological metrics, and unexempted boundary p-values.
- `tests/test_no_credentialed_identifiers.py`: blocks MIMIC subject/study IDs in tracked
  files (and across git history under `-m history`; the repository is already public and
  its result-file history is clean).

## Serving Open-Weights Models Locally

Local open-weights runs (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`,
`Qwen/Qwen2.5-VL-72B-Instruct`, `nemotron-3-super-120b-a12b-fp8-local`,
`local/nvidia/cosmos-reason2-8b`) use an OpenAI-compatible vLLM endpoint configured via
`BENCHMAXXING_LOCAL_BASE_URL` (and `docs/MODAL_GPU_SERVING.md` for Modal GPU serving).
Every committed run from those models replays offline from its committed cache without
starting a GPU server.
