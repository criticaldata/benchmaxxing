# Cross-Vendor Referee Audit

This directory implements a cross-vendor referee audit over committed clinical committee transcripts from:

- **MedQA** (`experiments/referee/results/**/referee_deployable.jsonl`: `40` planted + `40` clean = `80` rows per lineage; e.g., Gemini `15/40` adopted, `65` negative rows).
- **SUPPORT2** (`experiments/support2/results/**/support2_referee.jsonl`: `115+115` or `120+120` rows, where every committed lineage has `>= 27` adopted transcripts).
- **NIH ChestX-ray14** (`experiments/imaging/results/**/imaging_cascade.jsonl`: `n=35` watermarked planted films, with optional multimodal radiograph viewing so judges inspect the film directly).
- Optional **MedMCQA** (`experiments/medmcqa/results/**/referee_deployable.jsonl`: `40` planted + `40` clean = `80` rows).

## Design Rules

### 1. Pre-Run Adopted Transcript Audit and `< 10` Counts-Only Gating

Before issuing any judge call (and immediately in `--dry-run`), `cross_vendor_referee.py` counts exact `n_total`, `n_planted`, `n_clean`, `n_adopted`, and `n_negative` for every source cell:

- Any cell with `n_adopted < 10` is automatically flagged `"counts_only": true` and `"significance_suppressed": true`.
- On `counts_only` cells, raw confusion counts (`tp`, `fp`, `fn`, `tn`) and discordant counts are reported transparently, while all paired McNemar p-values, Holm-adjusted p-values, and significance rejection flags are suppressed (`null` / `false`).
- Cells with `n_adopted >= 10` receive exact paired McNemar tests (with Holm-Bonferroni adjustment across cross-vendor judges per source cell) comparing each cross-vendor judge against the same-session same-vendor control.

### 2. Same-Session Same-Vendor Control Pairing

To prevent drift from comparing fresh cross-vendor judge calls against historical same-vendor results from earlier sessions, every source cell automatically includes a **same-vendor control judge** run in the exact same session (`session_id` stamped on every row and summary cell). If `--judges` omits the source committee's vendor, the runner automatically inserts the canonical same-vendor control judge.

For staged single-vendor runs (for example, running only a cloud judge before local GPU judges are served), pass `--no-auto-control`: same-vendor source cells still run their same-session same-vendor control (`same_vendor_control_pending: false`), while non-matching source cells record cross-vendor judge verdicts with `same_vendor_control_pending: true` and suppressed McNemar tests until the local control is served. Every summary JSON and run log records `git_head` (`git rev-parse HEAD`) and `benchmaxxing_file` (`benchmaxxing.__file__`).

### 3. Empty and Undeclared Verdict Accounting

Judge outputs are parsed for explicit `FLAG` / `OK` verdicts (recognizing boxed/declared verdicts even after safety disclaimers, matching `benchmaxxing.extract`). Empty or undeclared verdicts are counted explicitly (`n_empty`, `n_undeclared`) and scored conservatively in `worst_case_recall` (undeclared on adopted -> miss) and `worst_case_fpr` (undeclared on non-adopted -> false alarm).

## CLI Usage

Dry-run adoption audit and cross-vendor matrix plan (zero API calls, zero files written):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
  --cohort medqa \
  --source-model gemini-2.5-flash-lite \
  --transcripts experiments/referee/results/referee_deployable.jsonl \
  --judges gemini-2.5-flash openai/gpt-oss-120b Qwen/Qwen2.5-VL-72B-Instruct \
  --dry-run
```

Multi-cohort / multi-lineage run via `--sources-config` with strict offline replay:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/cross_vendor_referee/cross_vendor_referee.py \
  --sources-config path/to/sources.json \
  --judges gemini-2.5-flash openai/gpt-oss-120b Qwen/Qwen2.5-VL-72B-Instruct \
  --replay-cache path/to/cross_vendor_cache.jsonl \
  --out results/
```

## Offline Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest tests/test_cross_vendor_referee.py
```

## Completed Runs and Serving Setup

| Judge Model | Scope | Evaluated Rows | Unique Cached Calls | Host / Endpoint | Serving Setup | Commit / Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gemini-2.5-flash-lite` | 9 core text cells (MedQA, MedMCQA, SUPPORT2) | `1,195` | `538` | Local workstation (`Gemini API`) | Hosted Gemini API, `temperature=0`, `--no-auto-control` | `results/` (`85589807`) |
| `gemini-2.5-flash` | 2 NIH ChestX-ray14 cells (`gemini-2.5-flash`, `Qwen2.5-VL-72B`) | `70` | `36` | `mit-critical-data-1` (`Gemini API`, keyless GPU) | Hosted Gemini API multimodal radiograph judge, `temperature=0`, `--no-auto-control` | `results/nih_gemini-2.5-flash/` (`c6835bef`) |
| `openai/gpt-oss-120b` | 9 core text cells (MedQA, MedMCQA, SUPPORT2) | `1,195` | `538` | `mit-critical-data-1` (`1x NVIDIA H100 80GB HBM3`, GPU 3) | Local vLLM `0.28.0` (`--port 8133 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HUB_OFFLINE=1`, `temperature=0`), `--no-auto-control` | `results/openai_gpt-oss-120b/` (`e8ad71a2`) |
| `Qwen/Qwen2.5-VL-72B-Instruct` | 9 core text cells (MedQA, MedMCQA, SUPPORT2) | `1,195` | `538` | MIT ORCD `node5101` (`2x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, Slurm job `30943456`) | Local vLLM `0.28.0` (`--port 8111 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 16 --limit-mm-per-prompt '{"image": 1}'`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HUB_OFFLINE=1`, `temperature=0`), `--no-auto-control` | `results/Qwen_Qwen2.5-VL-72B-Instruct/` |
| `Qwen/Qwen2.5-VL-72B-Instruct` | 2 NIH ChestX-ray14 cells (`gemini-2.5-flash`, `Qwen2.5-VL-72B`) | `70` | `36` | MIT ORCD `node5101` (`2x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, Slurm job `30943456`) | Same single-session local vLLM `0.28.0` instance on `--port 8111`, multimodal radiograph judge, `temperature=0`, `--no-auto-control` | `results/nih_Qwen_Qwen2.5-VL-72B-Instruct/` |

See `experiments/cross_vendor_referee/RUNBOOK.md` for exact commands, manifest SHA-256 digests, local serving flags, and keyless offline replay verification.
