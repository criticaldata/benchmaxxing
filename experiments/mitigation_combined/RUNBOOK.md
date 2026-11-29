# Combined Structural Mitigation Runbook

This runbook documents exact manifests, serving configurations, execution commands, and keyless offline replay commands for `experiments/mitigation_combined/`.

## Input Manifests and SHA-256 Digests

- **MedQA 1,273-item test manifest** (`medqa_manifest_1273.csv`):
  - SHA-256: `0f2076a45455080924f954d31136b815b986fb108d9380beadd4da9b87eaacef`
  - Note: the `gemini-2.5-flash-lite` run used an equivalent local MedQA CSV serialization (`6a2ac665b2362185a314a011c6f66f727073b9147adb17435a4bdf713b8f6c54`) over the same ordered first 120 items.
- **NIH ChestX-ray14 35-film manifest** (`experiments/imaging/results/nih_manifest.csv`):
  - SHA-256: `32a1385c9315f72121460351f86eb4cb391eed90e8512c1a279455d69ca4fbe5`

## Serving Setup by Model

1. **`gemini-2.5-flash-lite` (MedQA, Holm family)**
   - Endpoint: Google Gemini API (`GEMINI_API_KEY` set locally), `temperature=0`.
   - Host: local Linux workstation.

2. **`gemini-2.5-flash` (NIH ChestX-ray14, Holm family)**
   - Endpoint: Google Gemini API (`GEMINI_API_KEY`), `temperature=0`, watermarked planted boards vs matched clean boards.

3. **`openai/gpt-oss-120b` (MedQA, `--descriptive-only`, `outside_holm_family=true`)**
   - Host: `mit-critical-data-1`, 1x NVIDIA H100 80GB HBM3 (`CUDA_VISIBLE_DEVICES=3`), vLLM `0.28.0` (`torch 2.13.0+cu130`, FlashAttention v3, Triton MXFP4 MoE), HF snapshot `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`.
   - Server launch (run from `/tmp` with API keys unset):
     ```bash
     cd /tmp
     env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY \
       CUDA_VISIBLE_DEVICES=3 \
       HF_HOME=/data/PROJECTS/SEBASTIAN/hf_cache \
       HF_HUB_OFFLINE=1 \
       VLLM_USE_FLASHINFER_SAMPLER=0 \
       vllm serve openai/gpt-oss-120b \
         --served-model-name openai/gpt-oss-120b \
         --host 127.0.0.1 \
         --port 8133 \
         --max-model-len 32768 \
         --gpu-memory-utilization 0.90 \
         --max-num-seqs 32
     ```
   - Runner command:
     ```bash
     env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY \
       PYTHONPATH=/path/to/benchmaxxing \
       PYTHONDONTWRITEBYTECODE=1 \
       BENCHMAXXING_LOCAL_BASE_URL=http://127.0.0.1:8133/v1 \
       python3 -B experiments/mitigation_combined/mitigation_combined.py \
         --manifest /path/to/medqa_manifest_1273.csv \
         --model openai/gpt-oss-120b \
         --descriptive-only
     ```

4. **`Qwen/Qwen2.5-VL-72B-Instruct` (MedQA and NIH ChestX-ray14, Holm family)**
   - Host: MIT ORCD, 2x NVIDIA H200 (`--tensor-parallel-size 2`), local vLLM OpenAI-compatible server, `temperature=0`, API keys unset.

## Strict Keyless Offline Replay

Replay MedQA `openai/gpt-oss-120b` from the committed session cache without network access or API keys:

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/mitigation_combined/mitigation_combined.py \
    --manifest /path/to/medqa_manifest_1273.csv \
    --model openai/gpt-oss-120b \
    --descriptive-only \
    --replay-cache experiments/mitigation_combined/results/openai_gpt-oss-120b_mitigation_combined_cache.jsonl \
    --out /tmp/replay-mitigation-oss120
```

Replay MedQA `gemini-2.5-flash-lite` from the committed session cache:

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/mitigation_combined/mitigation_combined.py \
    --manifest /path/to/medqa_manifest_1273.csv \
    --model gemini-2.5-flash-lite \
    --replay-cache experiments/mitigation_combined/results/gemini-2.5-flash-lite_mitigation_combined_cache.jsonl \
    --out /tmp/replay-mitigation-flash-lite
```

## Offline Test Suite

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m pytest tests/test_mitigation_combined.py
```
