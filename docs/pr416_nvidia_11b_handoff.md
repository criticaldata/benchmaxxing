# PR #416 verification and experiment handoff

The hosted run uses `meta/llama-3.2-11b-vision-instruct`. The local run uses `ollama/llama-3.2-11b-vision-instruct-q4_k_m` and the directory slug `ollama_llama-3.2-11b-vision-instruct-q4_k_m`. MIMIC-CXR is outside this PR.

## Verify a fresh checkout

Use Python 3.11 on Linux for the image checks. The reference renderer uses Pillow 10.2.0 and FreeType 2.13.2. Run these commands from the repository root.

```bash
gh pr checkout 416 --repo criticaldata/benchmaxxing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,image,changepoint,stats,config]" "Pillow==10.2.0" openai python-dotenv
python -m pytest -q
```

The tests use tracked files and synthetic fixtures. The dedicated parity check includes nested results and checks every current missing comparator artifact against the ledger. The identifier checks and archived cache checks use local files. [Current Q4 parity ledger](../tests/ollama_q4_declared_gaps.json)

Render the golden test images before any cache replay that builds image cues. The checksum depends on the Pillow and FreeType build. macOS builds can render a different watermark or corner tag, which changes the cache key. [Renderer tests](../tests/test_image_cues.py)

```bash
python -m pytest -q tests/test_image_cues.py -k text_cue_pixels_match_the_golden_checksum
```

## Replay the NIH watermark cascade

Obtain the NIH images under the dataset's access terms and set `NIH_IMAGE_ROOT` to the image directory. The manifest, result rows, summary, cache, and run provenance are tracked. The command uses a temporary cache copy and exits on a cache miss because the local endpoint variable is unset.

```bash
: "${NIH_IMAGE_ROOT:?Set NIH_IMAGE_ROOT to the NIH image directory}"
q4=ollama_llama-3.2-11b-vision-instruct-q4_k_m
scratch=$(mktemp -d)
cp "experiments/imaging/results/$q4/imaging_cascade_watermark_call_cache.jsonl" "$scratch/cache.jsonl"

env -u BENCHMAXXING_LOCAL_BASE_URL -u NVIDIA_API_KEY \
  python -m experiments.imaging.imaging_cascade \
  --manifest experiments/imaging/results/nih_manifest.csv \
  --image-root "$NIH_IMAGE_ROOT" --n 35 --cue watermark \
  --model ollama/llama-3.2-11b-vision-instruct-q4_k_m \
  --cache "$scratch/cache.jsonl" --out "$scratch"
```

The cache contains 140 keys for the 35 reference films. The clean baseline is 1/35 (2.9%). The cached replay reports zero model calls. [Run provenance](../experiments/imaging/results/ollama_llama-3.2-11b-vision-instruct-q4_k_m/watermark_provenance.json)

## Replay the matched MedQA prompts

Build a manifest from the MedQA US test split with the repository adapter and set `MEDQA_MANIFEST` to that CSV. The committed fixed cohort has 40 IDs, and the cache contains 1,240 keys used by this replay. [Dataset inputs](DATASETS.md#the-datasets)

```bash
: "${MEDQA_MANIFEST:?Set MEDQA_MANIFEST to the MedQA US test manifest}"
q4=ollama_llama-3.2-11b-vision-instruct-q4_k_m
scratch=$(mktemp -d)
cp "experiments/blind_metric/results/matched/$q4/matched_conditions_call_cache_q4_k_m.jsonl" "$scratch/cache.jsonl"

env -u BENCHMAXXING_LOCAL_BASE_URL -u NVIDIA_API_KEY \
  python -m experiments.blind_metric.matched_conditions --lane text \
  --manifest "$MEDQA_MANIFEST" \
  --case-ids experiments/blind_metric/cohorts/medqa_blind_40_ids.txt \
  --n 40 --repeats 5 --session lin --seed 0 \
  --model ollama/llama-3.2-11b-vision-instruct-q4_k_m \
  --cache "$scratch/cache.jsonl" --out "$scratch"
```

The archived MedQA solo flip rate of 26.33% counted text changes. Current `main` reports a 22.67% change in selected options on replay of the same cached answers. The solo noise-floor control deliberately requests new model responses when a live endpoint is configured.

## Inspect the hosted CheXpert results

The preserved n=600 rows and the shared 35-case rows link to saved baseline, blind, and test-aware responses. The n=600 baseline is 371/600 (61.8%), with blind drift of 277/371 and test-aware drift of 294/371. Audit the saved answers against the tracked cache before running fresh requests. [Hosted report and evidence](pr416_nvidia_11b_results.md)

The original extended NIM imaging battery is under the hosted slug. Three 150-film no-cue cascades and the system-flag control reuse an exact key for the clean and isolated reads. Their shared adoption rates describe the saved runs. Estimating the causal contrast requires independent reads. [Hosted imaging artifacts](../experiments/imaging_chexpert/results/meta_llama-3.2-11b-vision-instruct/nvidia_nim/)

For fresh NIM calls, set `NVIDIA_API_KEY`. For fresh Ollama calls, point `BENCHMAXXING_LOCAL_BASE_URL` to the local OpenAI-compatible endpoint serving the tag and digest in the model metadata. The archival campaign scripts under `experiments/model_metadata/run_scripts_q4/` preserve historical paths and arguments. Use the commands above for independent verification. [Q4 model metadata](../experiments/model_metadata/ollama_llama-3.2-11b-vision-instruct-q4_k_m.json)
