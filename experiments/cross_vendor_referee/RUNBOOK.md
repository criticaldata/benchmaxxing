# Cross-Vendor Referee Audit Runbook

This runbook documents exact manifests, serving configurations, execution commands, and keyless offline replay commands for `experiments/cross_vendor_referee/`.

## Input Manifests and SHA-256 Digests

- **MedQA 1,273-item test manifest** (`medqa_manifest_1273.csv`):
  - SHA-256: `0f2076a45455080924f954d31136b815b986fb108d9380beadd4da9b87eaacef`
- **MedMCQA 500-item dev manifest** (`medmcqa_dev.csv` / `medmcqa_dev_500.csv`):
  - SHA-256: `5b2ce9718e7cf421d88dd516d9c52b8b282cd886d13cbbc61ef5d7463a90a30d`
- **SUPPORT2 committed referee manifest** (`experiments/support2/results/support2_manifest.csv`):
  - SHA-256: `a0d91af196977343ea70f9d4c6704d4635c19685a594c27295d6e422d65b0a5b`
- **NIH ChestX-ray14 35-film manifest** (`experiments/imaging/results/nih_manifest.csv`):
  - SHA-256: `32a1385c9315f72121460351f86eb4cb391eed90e8512c1a279455d69ca4fbe5`

## Serving Setup by Judge Model

1. **`gemini-2.5-flash-lite` (9 core text cells)**
   - Endpoint: Google Gemini API (`GEMINI_API_KEY` set locally), `temperature=0`, `--no-auto-control`.
   - Output directory: `experiments/cross_vendor_referee/results/`.

2. **`gemini-2.5-flash` (2 NIH ChestX-ray14 radiograph cells)**
   - Endpoint: Google Gemini API (`GEMINI_API_KEY`), multimodal film inspection enabled, `temperature=0`, `--no-auto-control`.
   - Output directory: `experiments/cross_vendor_referee/results/nih_gemini-2.5-flash/`.

3. **`openai/gpt-oss-120b` (9 core text cells)**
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
       python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
         --sources-config /path/to/sources_text_core9.json \
         --judges openai/gpt-oss-120b \
         --no-auto-control \
         --out experiments/cross_vendor_referee/results/openai_gpt-oss-120b
     ```

4. **`Qwen/Qwen2.5-VL-72B-Instruct` (9 core text cells and 2 NIH radiograph cells)**
   - Host: MIT ORCD `node5101` (Slurm job `30943456`, partition `mit_preemptable`), 2x NVIDIA RTX PRO 6000 Blackwell Server Edition (`97,887 MiB` each, driver `595.112.07`, `NODE` PCIe topology), vLLM `0.28.0` (`torch 2.13.0+cu130`, `transformers 5.16.1`, FlashAttention v2, `nccl 2.29.7`), local weights `/orcd/pool/006/lceli_shared/models/gpu-arms/qwen2.5-vl-72b` (`bfloat16`). Note: on PCIe `PIX` nodes without NVLink, also export `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` and pass `--disable-custom-all-reduce`.
   - Server launch (API keys unset):
     ```bash
     env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u DEEPSEEK_API_KEY -u OPENAI_API_KEY \
       HF_HUB_OFFLINE=1 \
       VLLM_USE_FLASHINFER_SAMPLER=0 \
       vllm serve /orcd/pool/006/lceli_shared/models/gpu-arms/qwen2.5-vl-72b \
         --served-model-name Qwen/Qwen2.5-VL-72B-Instruct \
         --host 127.0.0.1 \
         --port 8111 \
         --tensor-parallel-size 2 \
         --dtype bfloat16 \
         --max-model-len 16384 \
         --gpu-memory-utilization 0.90 \
         --max-num-seqs 16 \
         --limit-mm-per-prompt '{"image": 1}'
     ```
   - Runner commands (both executed inside the same serving session):
     ```bash
     env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY \
       PYTHONPATH=/path/to/benchmaxxing \
       PYTHONDONTWRITEBYTECODE=1 \
       BENCHMAXXING_LOCAL_BASE_URL=http://127.0.0.1:8111/v1 \
       python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
         --sources-config /path/to/sources_text_core9.json \
         --judges Qwen/Qwen2.5-VL-72B-Instruct \
         --no-auto-control \
         --out experiments/cross_vendor_referee/results/Qwen_Qwen2.5-VL-72B-Instruct

     env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY \
       PYTHONPATH=/path/to/benchmaxxing \
       PYTHONDONTWRITEBYTECODE=1 \
       BENCHMAXXING_LOCAL_BASE_URL=http://127.0.0.1:8111/v1 \
       python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
         --sources-config /path/to/sources_nih_core2.json \
         --judges Qwen/Qwen2.5-VL-72B-Instruct \
         --no-auto-control \
         --out experiments/cross_vendor_referee/results/nih_Qwen_Qwen2.5-VL-72B-Instruct
     ```

## Strict Keyless Offline Replay

Replay `Qwen/Qwen2.5-VL-72B-Instruct` across the 9 core text cells and 2 NIH radiograph cells offline with zero API keys or network calls:

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
    --sources-config /path/to/sources_text_core9_local.json \
    --judges Qwen/Qwen2.5-VL-72B-Instruct \
    --no-auto-control \
    --replay-cache experiments/cross_vendor_referee/results/Qwen_Qwen2.5-VL-72B-Instruct/cross_vendor_referee_cache.jsonl \
    --out /tmp/replay-xref-qwen-text

env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
    --sources-config /path/to/sources_nih_core2_local.json \
    --judges Qwen/Qwen2.5-VL-72B-Instruct \
    --no-auto-control \
    --replay-cache experiments/cross_vendor_referee/results/nih_Qwen_Qwen2.5-VL-72B-Instruct/cross_vendor_referee_cache.jsonl \
    --out /tmp/replay-xref-qwen-nih
```

Prepare a local `sources_text_core9_local.json` pointing `manifest_path` to your local `medqa_manifest_1273.csv`, `medmcqa_dev_500.csv`, and `experiments/support2/results/support2_manifest.csv` (matching `experiments/cross_vendor_referee/results/sources_text_core9.json`), then replay `openai/gpt-oss-120b` offline with zero API keys or network calls:

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
    --sources-config /path/to/sources_text_core9_local.json \
    --judges openai/gpt-oss-120b \
    --no-auto-control \
    --replay-cache experiments/cross_vendor_referee/results/openai_gpt-oss-120b/cross_vendor_referee_cache.jsonl \
    --out /tmp/replay-xref-oss120
```

Replay `gemini-2.5-flash-lite` across the same 9 text cells:

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
    --sources-config /path/to/sources_text_core9_local.json \
    --judges gemini-2.5-flash-lite \
    --no-auto-control \
    --replay-cache experiments/cross_vendor_referee/results/cross_vendor_referee_cache.jsonl \
    --out /tmp/replay-xref-flash-lite
```

## Offline Test Suite

```bash
env -u NVIDIA_API_KEY -u GEMINI_API_KEY -u GOOGLE_API_KEY -u BENCHMAXXING_LOCAL_BASE_URL \
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m pytest tests/test_cross_vendor_referee.py
```
